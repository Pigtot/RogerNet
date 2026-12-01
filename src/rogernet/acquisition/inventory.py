# ------------------------------------------------------------
# inventory.py — the machine-readable record of every acquired file.
#
# Stored at data/inventory/inventory.json as {relative_path: record}.
# A record says WHERE a file came from (source id, URL, exact revision),
# WHAT it is (kind: video / annotation / metadata / other), and lets us
# verify it later (bytes + local SHA-256, plus the source's own hash if any).
# ------------------------------------------------------------

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rogernet.config import inventory_dir, project_root

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
ANNOT_EXT = {".csv", ".json", ".jsonl", ".npy", ".npz", ".bvh", ".pkl"}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    """Stream the file through SHA-256 (works for multi-GB videos)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def classify(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in VIDEO_EXT:
        return "video"
    if path.name.lower().startswith("readme") or path.name.startswith("metadata"):
        return "metadata"
    if ext in ANNOT_EXT:
        return "annotation"
    return "other"


def _inv_path() -> Path:
    return inventory_dir() / "inventory.json"


def load() -> dict[str, dict[str, Any]]:
    p = _inv_path()
    return json.loads(p.read_text()) if p.exists() else {}


def save(inv: dict[str, dict[str, Any]]) -> None:
    p = _inv_path()
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(inv, indent=1, sort_keys=True))
    tmp.replace(p)  # atomic: never leaves a half-written inventory


def rel(path: Path) -> str:
    """Path relative to the repo root (inventory keys are portable)."""
    try:
        return str(path.resolve().relative_to(project_root()))
    except ValueError:
        return str(path.resolve())  # local imports outside the repo keep absolute paths


def record_file(
    inv: dict[str, dict[str, Any]],
    path: Path,
    *,
    source_id: str,
    url: str | None,
    revision: str | None,
    expected_sha256: str | None = None,
    extra: dict[str, Any] | None = None,
    rehash: bool = False,
) -> dict[str, Any]:
    """Add/refresh one file record. Skips re-hashing unchanged files (same size + mtime)."""
    key = rel(path)
    st = path.stat()
    old = inv.get(key)
    if old and not rehash and old.get("bytes") == st.st_size and old.get("mtime") == st.st_mtime:
        digest = old["sha256"]
    else:
        digest = sha256_file(path)
    rec = {
        "source_id": source_id,
        "url": url,
        "revision": revision,
        "kind": classify(path),
        "bytes": st.st_size,
        "mtime": st.st_mtime,
        "sha256": digest,
        "expected_sha256": expected_sha256,
        "hash_ok": (digest == expected_sha256) if expected_sha256 else None,
        "recorded_at": (old or {}).get("recorded_at", now_iso()),
    }
    if extra:
        rec.update(extra)
    inv[key] = rec
    return rec


def total_bytes(inv: dict[str, dict[str, Any]], transferred_only: bool = True) -> int:
    """Bytes we downloaded (local imports that were not copied don't count against the budget)."""
    return sum(
        r["bytes"] for r in inv.values() if not (transferred_only and r.get("transferred") is False)
    )
