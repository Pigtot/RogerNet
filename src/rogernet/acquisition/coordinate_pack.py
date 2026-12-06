# Fetch the pinned ACE coordinate pack in batches and inventory only planned dataset files.
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from rogernet.acquisition import budget, inventory
from rogernet.acquisition.plan import Plan
from rogernet.config import project_root

SOURCE = "XSpaceCoderX/ACE-Trajectories_withTosses"
ARRAYS = ("Mint", "Mext", "r_img", "times", "hits", "start_serve")
ALLOWED = re.compile(r"data/trajectory_\d{4}/(?:info\.json|(?:" + "|".join(ARRAYS) + r")\.npy)")


def fetch(plan: Plan, *, budget_gb: float | None = None) -> None:
    if plan.repo_id != SOURCE or not re.fullmatch("[0-9a-f]{40}", plan.revision):
        raise ValueError("This transport requires a pinned ACE dataset revision")
    if any(f.path != "README.md" and not ALLOWED.fullmatch(f.path) for f in plan.files):
        raise ValueError("Only the planned coordinate arrays and metadata are allowed")
    check = budget.check(plan.new_bytes, budget_gb)
    if not check.ok:
        raise RuntimeError(check.describe())
    print(plan.summary(), check.describe(), flush=True)
    dest = project_root() / plan.local_dir
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        repo = Path(tmp)

        def git(*args, capture=False):
            return subprocess.run(
                ["git", "-C", str(repo), *args], check=True, capture_output=capture
            ).stdout

        git("init", "--bare", "--quiet")
        git("remote", "add", "origin", f"https://huggingface.co/datasets/{SOURCE}")
        git("fetch", "--quiet", "--depth=1", "origin", plan.revision)
        if git("rev-parse", "FETCH_HEAD", capture=True).decode().strip() != plan.revision:
            raise ValueError("Pinned commit mismatch")
        # The Hub's HTTPS resolver supports small LFS files even when the LFS batch
        # endpoint redirects to an unavailable CDN. Deduplicate common camera/time arrays.
        unique = {f.sha256: f for f in plan.files if f.sha256}
        verified = {}
        for f in plan.files:
            path = dest / f.path
            if f.sha256 and f.sha256 not in verified and path.is_file():
                content = path.read_bytes()
                if len(content) == f.size and hashlib.sha256(content).hexdigest() == f.sha256:
                    verified[f.sha256] = content

        def download(f):
            url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{plan.revision}/{f.path}"
            for attempt in range(4):
                try:
                    with urlopen(url, timeout=30) as response:
                        data = response.read(f.size + 1)
                    if len(data) != f.size or hashlib.sha256(data).hexdigest() != f.sha256:
                        raise ValueError(f"Invalid coordinate object for {f.path}")
                    return f.sha256, data
                except (TimeoutError, URLError):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(max_workers=4) as pool:
            todo = [f for h, f in unique.items() if h not in verified]
            for i, (digest, data) in enumerate(pool.map(download, todo), 1):
                verified[digest] = data
                if i % 100 == 0:
                    print(f"Verified {i}/{len(todo)} distinct coordinate blobs", flush=True)
        # Use one process for small Git metadata blobs. LFS objects are addressed by their verified digests.
        small = [f for f in plan.files if f.sha256 is None]
        payload = "".join(f"{plan.revision}:{f.path}\n" for f in small).encode()
        blobs = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            input=payload,
            capture_output=True,
            check=True,
        ).stdout
        index = 0
        text = {}
        for f in small:
            end = blobs.index(b"\n", index)
            oid, kind, n = blobs[index:end].split()
            if kind != b"blob" or int(n) != f.size:
                raise ValueError(f.path)
            content = blobs[end + 1 : end + 1 + f.size]
            index = end + 2 + f.size
            if (
                hashlib.sha1(b"blob " + str(f.size).encode() + b"\0" + content).hexdigest()
                != oid.decode()
            ):
                raise ValueError("Invalid metadata blob")
            text[f.path] = content
        records = inventory.load()
        for f in plan.files:
            h = f.sha256
            data = verified[h] if h else text[f.path]
            if len(data) != f.size or h and hashlib.sha256(data).hexdigest() != h:
                raise ValueError("Invalid bytes for " + f.path)
            file = dest / f.path
            file.parent.mkdir(parents=True, exist_ok=True)
            if not file.is_file() or file.read_bytes() != data:
                tmpfile = file.with_suffix(file.suffix + ".partial")
                tmpfile.write_bytes(data)
                tmpfile.replace(file)
            inventory.record_file(
                records,
                file,
                source_id=plan.source_id,
                url=f.url,
                revision=plan.revision,
                expected_sha256=h,
                extra={"repo_path": f.path, "transferred": True},
            )
        inventory.save(records)
    print(f"Verified and inventoried {len(plan.files)} files.", flush=True)
