# ------------------------------------------------------------
# local.py — import your own MP4/MOV files (phone, club, college match).
#
# By default the file stays where it is: we only record its original
# path + SHA-256 in the inventory (transferred=False, so it doesn't use
# the download budget). Use copy=True to place a copy under data/raw/local/.
# ------------------------------------------------------------

from __future__ import annotations

import shutil
from pathlib import Path

from rogernet.acquisition import inventory
from rogernet.config import project_root

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}


def import_video(path: str | Path, *, note: str, copy: bool = False) -> Path:
    src = Path(path).expanduser().resolve()
    if not src.is_file() or src.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"Not a local MP4/MOV file: {src}")
    target = src
    if copy:
        target = project_root() / "data" / "raw" / "local" / src.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(src, target)
    inv = inventory.load()
    inventory.record_file(inv, target, source_id="local", url=None, revision=None,
                          extra={"original_path": str(src), "note": note, "transferred": False})
    inventory.save(inv)
    return target
