# ------------------------------------------------------------
# http.py — download ONE explicitly listed URL whose use is permitted.
#
# Not a crawler: each call takes one URL plus a written permission basis
# (e.g. "owner emailed the file for private ML study, 2026-12-01").
# The file streams into "<name>.part" and is renamed only when complete
# (an atomic finish), so a crash never leaves a half file that looks done.
# ------------------------------------------------------------

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path

import requests

from rogernet.acquisition import budget, inventory
from rogernet.config import project_root, settings


def atomic_stream_to(dest: Path, chunks: Iterable[bytes]) -> int:
    """Write chunks to dest.part, then rename to dest. Returns bytes written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    n = 0
    try:
        with open(part, "wb") as fh:
            for c in chunks:
                fh.write(c)
                n += len(c)
        part.replace(dest)  # atomic on the same filesystem
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return n


def fetch(url: str, permission_basis: str, dest_name: str | None = None, *,
          expected_sha256: str | None = None, budget_gb: float | None = None,
          revision: str | None = None) -> Path:
    if not permission_basis.strip():
        raise PermissionError("A written permission basis is required for direct downloads.")
    cfg = settings()["acquisition"]
    # Open media archives ask automated clients to identify the project and give a contact URL.
    headers = {"User-Agent": "RogerNet/1.0 (https://github.com/Pigtot/RogerNet)"}
    head = requests.head(url, allow_redirects=True, timeout=30, headers=headers)
    size = int(head.headers.get("Content-Length", 0))
    chk = budget.check(size, budget_gb)
    print(f"[http] {url} ({size / 1e6:.1f} MB) — basis: {permission_basis}\n  {chk.describe()}")
    if not chk.ok:
        raise RuntimeError("Over budget.")
    dest = project_root() / "data" / "raw" / "http" / (dest_name or url.rstrip("/").split("/")[-1])
    for attempt in range(1, cfg["max_retries"] + 1):
        try:
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                r.raise_for_status()
                atomic_stream_to(dest, r.iter_content(1 << 20))
            break
        except requests.RequestException as exc:
            print(f"  attempt {attempt} failed: {exc!r}")
            if attempt == cfg["max_retries"]:
                raise
            time.sleep(cfg["retry_wait_s"] * attempt)
    inv = inventory.load()
    rec = inventory.record_file(inv, dest, source_id="http", url=url, revision=revision,
                                expected_sha256=expected_sha256,
                                extra={"permission_basis": permission_basis, "transferred": True})
    inventory.save(inv)
    if rec["hash_ok"] is False:
        raise RuntimeError("SHA-256 mismatch for " + url)
    return dest
