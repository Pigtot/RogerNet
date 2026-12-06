# Read only event CSV members from a pinned public TrackNet archive using bounded HTTP ranges.
import argparse
import io
import json
import re
import zipfile

import requests

from rogernet.acquisition import budget, inventory
from rogernet.config import inventory_dir, project_root

REV = "a8b5668a7e9c7c406c8af675e5704ccb76da9d41"
URL = f"https://huggingface.co/datasets/oweng/tracknet_preprocessd_data/resolve/{REV}/tennis.zip"
SIZE = 2_567_321_277
ROOT = project_root() / "data/raw/tracknet-events"


class Ranges(io.RawIOBase):
    def __init__(self, transfer_limit=30_000_000):
        self.transfer_limit = transfer_limit
        self.pos = 0
        self.transferred = 0
        self.http = requests.Session()

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos if whence == 1 else SIZE) + off
        return self.pos

    def read(self, n=-1):
        n = min(n if n >= 0 else SIZE - self.pos, SIZE - self.pos)
        if n <= 0:
            return b""
        if not 0 <= self.pos < SIZE or n > 12_000_000 or self.transferred + n > self.transfer_limit:
            raise ValueError("Outside the label-only transfer limit.")
        start = self.pos
        end = start + n - 1
        for attempt in range(3):
            try:
                with self.http.get(
                    URL,
                    params={"range_id": f"{start}-{end}"},
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=25,
                ) as r:
                    r.raise_for_status()
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range", "").lower()
                        != f"bytes {start}-{end}/{SIZE}"
                    ):
                        raise ValueError("Server did not return the requested byte range.")
                    b = r.raw.read(n + 1)
                    if len(b) != n:
                        raise OSError("Truncated range.")
                    self.transferred += n
                    self.pos += n
                    return b
            except requests.RequestException:
                if attempt == 2:
                    raise
        raise RuntimeError("Range read failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["plan", "fetch"])
    a = p.parse_args()
    if not budget.check(30_000_000).ok:
        raise ValueError("Insufficient acquisition budget.")
    reader = Ranges()
    with zipfile.ZipFile(reader) as z:
        matches = []
        for entry in z.infolist():
            match = re.search(
                r"(?:^|/)(game\d+)/(clip\d+)/label\.csv$", entry.filename, flags=re.IGNORECASE
            )
            if match:
                if entry.file_size > 1_000_000:
                    raise ValueError("Unexpected label size.")
                matches.append((entry, "/".join(k.lower() for k in match.groups()) + ".csv"))
        if not matches:
            raise ValueError("No TrackNet label CSVs. Example filenames: " + str(z.namelist()[:10]))
        manifest = {
            "revision": REV,
            "url": URL,
            "total_uncompressed": sum(i.file_size for i, _ in matches),
            "files": [i.filename for i, _ in matches],
        }
        dest = inventory_dir() / "plans/tracknet-events.json"
        if a.stage == "plan":
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(manifest, indent=2) + "\n")
        else:
            if json.loads(dest.read_text()) != manifest:
                raise ValueError("Changed label plan.")
            for entry, name in matches:
                f = ROOT / name
                inv = inventory.load()
                existing = f.read_bytes() if f.exists() else None
                if existing is None or zipfile.crc32(existing) != entry.CRC:
                    data = z.read(entry)  # ZipFile checks the member CRC and uncompressed size.
                    f.parent.mkdir(parents=True, exist_ok=True)
                    temp = f.with_suffix(".part")
                    temp.write_bytes(data)
                    temp.replace(f)
                else:
                    record = inv.get(inventory.rel(f), {})
                    if record.get("revision") == REV and record.get(
                        "sha256"
                    ) == inventory.sha256_file(f):
                        continue
                # Recover if a prior fetch stopped between replacing the file and saving its record.
                inventory.record_file(
                    inv,
                    f,
                    source_id="tracknet-events",
                    url=URL + "#" + entry.filename,
                    revision=REV,
                )
                inventory.save(inv)
    print(
        a.stage,
        len(matches),
        "label files",
        manifest["total_uncompressed"],
        "bytes of CSV; HTTP range bytes",
        reader.transferred,
    )


if __name__ == "__main__":
    main()
