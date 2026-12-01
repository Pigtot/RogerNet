# ------------------------------------------------------------
# hf.py — download from Hugging Face dataset repos, the careful way.
#
# 1. discover(): ask the Hub for the repo's CURRENT commit hash (revision)
#    and the file tree (paths + sizes + LFS SHA-256) at exactly that commit.
# 2. make_plan(): pick the files we want -> exact list, bytes, URLs.
# 3. fetch(): download exactly those files, pinned to that revision,
#    into an explicit local_dir (the official client resumes partial
#    downloads), then hash each file and check the Hub's SHA-256.
#
# Pinning the revision matters: if the dataset is updated later, our
# clips and their labels still come from the same snapshot.
# ------------------------------------------------------------

from __future__ import annotations

import fnmatch
import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from rogernet.acquisition import budget, inventory
from rogernet.config import inventory_dir, project_root, settings


@dataclass
class PlannedFile:
    path: str                 # path inside the repo
    size: int                 # bytes reported by the Hub
    sha256: str | None        # LFS SHA-256 if the Hub provides it
    url: str                  # resolvable download URL at the pinned revision
    present: bool = False     # already on disk with the right size?


@dataclass
class Plan:
    source_id: str
    repo_id: str
    repo_type: str
    revision: str
    local_dir: str
    files: list[PlannedFile] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def new_bytes(self) -> int:
        return sum(f.size for f in self.files if not f.present)

    def save(self) -> Path:
        d = inventory_dir() / "plans"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{self.source_id}.json"
        data = asdict(self) | {"total_bytes": self.total_bytes, "new_bytes": self.new_bytes}
        p.write_text(json.dumps(data, indent=1))
        return p

    def summary(self) -> str:
        n_vid = sum(f.path.lower().endswith((".mp4", ".mov")) for f in self.files)
        return (
            f"[{self.source_id}] {self.repo_id}@{self.revision[:10]}: {len(self.files)} files "
            f"({n_vid} videos), {self.total_bytes / 1e6:.1f} MB total, "
            f"{self.new_bytes / 1e6:.1f} MB still to download -> {self.local_dir}"
        )


def discover(repo_id: str, repo_type: str = "dataset", revision: str | None = None):
    """Return (pinned_revision_sha, {path: RepoFile}) for the whole repo tree."""
    api = HfApi()
    info = api.repo_info(repo_id, repo_type=repo_type, revision=revision)
    sha = info.sha
    tree = {
        f.path: f
        for f in api.list_repo_tree(repo_id, repo_type=repo_type, revision=sha, recursive=True)
        if getattr(f, "size", None) is not None  # files only, not folders
    }
    return sha, tree


def _url(repo_id: str, repo_type: str, revision: str, path: str) -> str:
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}/resolve/{revision}/{path}"


def make_plan(
    source_id: str,
    repo_id: str,
    local_dir: str,
    *,
    repo_type: str = "dataset",
    allow_patterns: Iterable[str] | None = None,
    paths: Iterable[str] | None = None,
    revision: str | None = None,
    tree=None,
) -> Plan:
    """Build an exact download plan from glob patterns and/or explicit paths."""
    if tree is None:
        revision, tree = discover(repo_id, repo_type, revision)
    chosen: dict[str, object] = {}
    for pat in allow_patterns or []:
        for p, f in tree.items():
            if fnmatch.fnmatch(p, pat):
                chosen[p] = f
    missing = []
    for p in paths or []:
        if p in tree:
            chosen[p] = tree[p]
        else:
            missing.append(p)
    root = project_root() / local_dir
    plan = Plan(source_id, repo_id, repo_type, revision, local_dir)
    for p in sorted(chosen):
        f = chosen[p]
        lfs = getattr(f, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs else None
        local = root / p
        plan.files.append(
            PlannedFile(
                path=p,
                size=int(f.size),
                sha256=sha,
                url=_url(repo_id, repo_type, revision, p),
                present=local.exists() and local.stat().st_size == int(f.size),
            )
        )
    if missing:
        plan.notes.append(f"{len(missing)} requested paths are NOT in the repo, e.g. {missing[:3]}")
    return plan


def fetch(plan: Plan, *, budget_gb: float | None = None, dry_run: bool = False) -> list[Path]:
    """Download a plan (pinned revision), with bounded retries, then hash + inventory it."""
    chk = budget.check(plan.new_bytes, budget_gb)
    print(plan.summary())
    print("  " + chk.describe())
    if not chk.ok:
        raise RuntimeError("Plan exceeds the transfer budget; choose a smaller subset.")
    if dry_run:
        return []

    cfg = settings()["acquisition"]
    todo = [f.path for f in plan.files if not f.present]
    local_dir = project_root() / plan.local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, cfg["max_retries"] + 1):
        if not todo:
            break
        try:
            snapshot_download(
                repo_id=plan.repo_id,
                repo_type=plan.repo_type,
                revision=plan.revision,          # pinned: clips + labels from one snapshot
                allow_patterns=todo,             # exact paths only, never the whole repo
                local_dir=str(local_dir),
                max_workers=4,                   # modest parallelism; be polite
            )
            break
        except Exception as exc:  # network hiccup, rate limit, ...
            print(f"  attempt {attempt} failed: {exc!r}")
            if attempt == cfg["max_retries"]:
                raise
            time.sleep(cfg["retry_wait_s"] * attempt)

    # --- Hash + record every planned file (also the ones that were already present) ---
    inv = inventory.load()
    out, bad = [], []
    for f in plan.files:
        p = local_dir / f.path
        if not p.exists():
            bad.append(f"{f.path}: missing after download")
            continue
        rec = inventory.record_file(
            inv, p, source_id=plan.source_id, url=f.url, revision=plan.revision,
            expected_sha256=f.sha256,
            extra={"repo_id": plan.repo_id, "repo_path": f.path, "transferred": True},
        )
        if rec["bytes"] != f.size:
            bad.append(f"{f.path}: size {rec['bytes']} != Hub {f.size}")
        if rec["hash_ok"] is False:
            bad.append(f"{f.path}: SHA-256 mismatch")
        out.append(p)
    inventory.save(inv)
    if bad:
        raise RuntimeError("Integrity problems:\n  " + "\n  ".join(bad))
    print(f"  ok: {len(out)} files verified (size; SHA-256 where the Hub provides it)")
    return out
