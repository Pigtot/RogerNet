# ------------------------------------------------------------
# git_source.py — datasets that live in GitHub repositories.
#
# We do a shallow clone (latest commit only), record the exact commit
# hash, and inventory every data file. The GitHub API's repo "size"
# (compressed, KB) is used as the transfer estimate for the budget.
# ------------------------------------------------------------

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

from rogernet.acquisition import budget, inventory
from rogernet.config import project_root

SKIP_DIRS = {".git"}


def github_repo_size_bytes(repo_url: str) -> int:
    """Approximate transfer size from the GitHub API (repo size is reported in KB)."""
    owner_repo = repo_url.rstrip("/").split("github.com/")[1]
    with urllib.request.urlopen(f"https://api.github.com/repos/{owner_repo}", timeout=30) as r:
        return int(json.load(r)["size"]) * 1024


def fetch(source_id: str, repo_url: str, local_dir: str, *, budget_gb: float | None = None,
          dry_run: bool = False) -> list[Path]:
    dest = project_root() / local_dir
    est = 0 if dest.exists() else github_repo_size_bytes(repo_url)
    chk = budget.check(est, budget_gb)
    print(f"[{source_id}] {repo_url} -> {local_dir} (~{est / 1e6:.1f} MB transfer)")
    print("  " + chk.describe())
    if not chk.ok:
        raise RuntimeError("Over budget.")
    if dry_run:
        return []
    if not dest.exists():
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(dest)], check=True)
    commit = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()

    inv = inventory.load()
    out = []
    for p in sorted(dest.rglob("*")):
        if p.is_file() and not (SKIP_DIRS & set(p.relative_to(dest).parts)):
            rel_in_repo = p.relative_to(dest).as_posix()
            inventory.record_file(
                inv, p, source_id=source_id,
                url=f"{repo_url}/blob/{commit}/{rel_in_repo}", revision=commit,
                extra={"repo_path": rel_in_repo, "transferred": True},
            )
            out.append(p)
    inventory.save(inv)
    print(f"  ok: commit {commit[:10]}, {len(out)} files inventoried")
    return out
