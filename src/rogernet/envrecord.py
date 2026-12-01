# ------------------------------------------------------------
# envrecord.py — the exact environment record (brief: Phase 0).
#
# Saves machine, OS, Python, key package versions, PyTorch backends and
# external tool versions to docs/environment.json. Each experiment run
# also stores a copy, so results can always be traced to their setup.
# ------------------------------------------------------------

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata

from rogernet.acquisition.inventory import now_iso
from rogernet.config import project_root

PACKAGES = ["torch", "torchvision", "torchaudio", "mlx", "numpy", "scipy", "pandas", "scikit-learn",
            "matplotlib", "huggingface_hub", "yt-dlp", "PyYAML", "pytest", "ruff"]


def _cmd(args: list[str]) -> str | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20, check=False).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def collect() -> dict:
    import torch

    rec = {
        "recorded_at": now_iso(),
        "machine": {
            "chip": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "memory_bytes": int(_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
            "arch": platform.machine(),
            "os": platform.platform(),
            "macos": _cmd(["sw_vers", "-productVersion"]),
        },
        "python": {"version": sys.version.split()[0], "executable": sys.executable,
                   "native_arm64": platform.machine() == "arm64"},
        "packages": {},
        "torch": {
            "version": torch.__version__,
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "cuda_available": torch.cuda.is_available(),
            "default_dtype": str(torch.get_default_dtype()),
        },
        "tools": {
            "ffmpeg": (_cmd(["ffmpeg", "-version"]) or "").split("\n")[0] or None,
            "git": _cmd(["git", "--version"]),
            "deno": (_cmd(["deno", "--version"]) or "").split("\n")[0] or None,
        },
    }
    for p in PACKAGES:
        try:
            rec["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            rec["packages"][p] = None
    return rec


def write() -> dict:
    rec = collect()
    (project_root() / "docs" / "environment.json").write_text(json.dumps(rec, indent=1))
    return rec
