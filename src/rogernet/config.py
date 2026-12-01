# ------------------------------------------------------------
# config.py — find the project root and load YAML configs.
#
# Every path in the project is resolved relative to the repo root
# (the folder that contains pyproject.toml), so commands work no
# matter which directory you run them from.
# ------------------------------------------------------------

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


@lru_cache(maxsize=1)
def project_root() -> Path:
    """Walk up from this file until we find pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Could not find pyproject.toml above " + str(here))


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file (relative paths are relative to the project root)."""
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


def settings() -> dict[str, Any]:
    """Project-wide defaults from configs/default.yaml."""
    return load_yaml("configs/default.yaml")


def sources() -> dict[str, Any]:
    """The source manifest from configs/sources.yaml."""
    return load_yaml("configs/sources.yaml")


def data_root() -> Path:
    return project_root() / settings()["paths"]["data_root"]


def outputs_root() -> Path:
    return project_root() / settings()["paths"]["outputs_root"]


def inventory_dir() -> Path:
    """Machine-readable inventory of everything downloaded (git-ignored, under data/)."""
    d = data_root() / "inventory"
    d.mkdir(parents=True, exist_ok=True)
    return d
