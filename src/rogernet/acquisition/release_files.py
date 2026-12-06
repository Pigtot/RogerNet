# Acquire a few explicitly listed release files by Git blob ID or SHA-256.

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from rogernet.acquisition import budget, inventory
from rogernet.acquisition.http import atomic_stream_to
from rogernet.acquisition.plan import Plan, PlannedFile
from rogernet.config import project_root, settings


def _verified_chunks(chunks: Iterable[bytes], meta: dict):
    # Git IDs hash a header as well as the file contents. Check while streaming so a
    # response exceeding the planned size is interrupted before it reaches the destination.
    size = meta["size"]
    if "blob" in meta:
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        expected = meta["blob"]
    else:
        digest = hashlib.sha256()
        expected = meta["sha256"]
    total = 0
    for chunk in chunks:
        total += len(chunk)
        if total > size:
            raise ValueError("Remote file exceeds its pinned size")
        digest.update(chunk)
        yield chunk
    if total != size or digest.hexdigest() != expected:
        raise ValueError(
            f"Content differs from the pinned release. Received {total} bytes, digest {digest.hexdigest()}"
        )


def _matches(path: Path, meta: dict) -> bool:
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    with path.open("rb") as stream:
        try:
            for _ in _verified_chunks(iter(lambda: stream.read(1 << 20), b""), meta):
                pass
        except ValueError:
            return False
    return True


def fetch(source_id: str, source: dict, *, budget_gb: float | None, dry_run: bool) -> None:
    repo, revision = source["repo_id"], source["revision"]
    root = project_root() / source["local_dir"]
    plan = Plan(source_id, repo, "release-files", revision, source["local_dir"])
    for name, meta in source["files"].items():
        url = meta.get("url") or f"https://raw.githubusercontent.com/{repo}/{revision}/{name}"
        present = _matches(root / name, meta)
        plan.files.append(PlannedFile(name, meta["size"], meta.get("sha256"), url, present))
    plan.save()
    check = budget.check(plan.new_bytes, budget_gb)
    print(plan.summary())
    print(check.describe())
    if not check.ok:
        raise RuntimeError("Plan exceeds the transfer budget")
    if dry_run:
        return

    cfg = settings()["acquisition"]
    for file in plan.files:
        dest = root / file.path
        meta = source["files"][file.path]
        if not file.present:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as temp:
                stage = Path(temp) / "payload"
                for attempt in range(1, cfg["max_retries"] + 1):
                    try:
                        headers = {"If-Match": meta["etag"]} if "etag" in meta else {}
                        with requests.get(
                            file.url, headers=headers, stream=True, timeout=60
                        ) as response:
                            response.raise_for_status()
                            chunks = _verified_chunks(response.iter_content(1 << 20), meta)
                            atomic_stream_to(stage, chunks)
                        break
                    except requests.RequestException:
                        if attempt == cfg["max_retries"]:
                            raise
                        time.sleep(cfg["retry_wait_s"] * attempt)
                stage.replace(dest)
        records = inventory.load()
        inventory.record_file(
            records,
            dest,
            source_id=source_id,
            revision=revision,
            url=file.url,
            rehash=True,
            expected_sha256=file.sha256,
            extra={"repo_path": file.path, "git_blob_sha1": meta.get("blob"), "transferred": True},
        )
        inventory.save(records)
    print(f"Verified {len(plan.files)} release file(s) and recorded their SHA-256 hashes.")
