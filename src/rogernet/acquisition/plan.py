# Exact file lists, byte counts and pinned source versions for dataset acquisition.

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rogernet.config import inventory_dir


@dataclass
class PlannedFile:
    path: str  # path inside the repo
    size: int  # verified source byte count
    sha256: str | None  # upstream SHA-256 where available
    url: str  # download URL for the pinned file
    present: bool = False  # already available locally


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
