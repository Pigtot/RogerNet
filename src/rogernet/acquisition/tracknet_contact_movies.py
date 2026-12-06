# Acquire four predeclared held-out TrackNet clips for a private raw-pixel racket-contact test.
import argparse
import io
import json
import re
import struct
import zipfile
import zlib

from rogernet.acquisition import budget, inventory
from rogernet.acquisition.tracknet_events import REV, ROOT, URL, Ranges
from rogernet.config import inventory_dir

CAP = 130_000_000
NAMES = [(g, c) for g in (9, 10) for c in (1, 2)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["plan", "fetch"])
    p.add_argument("--panel", choices=["original", "additional"], default="original")
    a = p.parse_args()
    additional = a.panel == "additional"
    cap = 200_000_000 if additional else CAP
    names = [(g, c) for c in range(3, 7) for g in (9, 10)] if additional else NAMES
    r = Ranges(cap + 8_000_000)
    with zipfile.ZipFile(r) as z:
        members = sorted(z.infolist(), key=lambda x: x.header_offset)
        clips = []
        reserved = 0
        for g, c in names:
            prefix = f"tennis/Dataset/game{g}/Clip{c}/"
            matches = [
                (k, e)
                for k, e in enumerate(members)
                if re.fullmatch(re.escape(prefix) + r"\d+\.jpg", e.filename, flags=re.IGNORECASE)
            ]
            if not matches:
                raise ValueError(prefix)
            i, j = matches[0][0], matches[-1][0]
            if any(not m.filename.lower().startswith(prefix.lower()) for m in members[i : j + 1]):
                raise ValueError("Archive arrangement would include unrelated clips.")
            start = members[i].header_offset
            end = members[j + 1].header_offset if j + 1 < len(members) else z.start_dir
            if additional and reserved + end - start > cap:
                break
            reserved += end - start
            clips.append((g, c, start, end, [m for _, m in matches]))
        plan = {
            "revision": REV,
            "url": URL,
            "clips": [
                {"game": g, "clip": c, "frames": len(ms), "range": [lo, hi], "bytes": hi - lo}
                for g, c, lo, hi, ms in clips
            ],
        }
        cost = sum(hi - lo for _, _, lo, hi, _ in clips)
        if not clips or cost > cap or not budget.check(cost + 3_000_000).ok:
            raise ValueError(f"Clip plan exceeds budget: {cost}")
        doc = inventory_dir() / (
            "plans/tracknet-additional-movies.json"
            if additional
            else "plans/tracknet-contact-movies.json"
        )
        if a.stage == "plan":
            doc.write_text(json.dumps(plan, indent=2) + "\n")
            print(plan)
            return
        assert plan == json.loads(doc.read_text())
        for g, c, lo, hi, ms in clips:
            r.seek(lo)
            buf = io.BytesIO()
            while r.tell() < hi:
                buf.write(r.read(min(8_000_000, hi - r.tell())))
            records = []
            for m in ms:
                buf.seek(m.header_offset - lo)
                header = buf.read(30)
                if header[:4] != b"PK\x03\x04":
                    raise ValueError("Bad ZIP header")
                n, k = struct.unpack("<HH", header[26:30])
                if buf.read(n).decode() != m.filename:
                    raise ValueError("Wrong selected member")
                buf.read(k)
                packed = buf.read(m.compress_size)
                if m.compress_type == zipfile.ZIP_DEFLATED:
                    data = zlib.decompress(packed, -15)
                elif m.compress_type == zipfile.ZIP_STORED:
                    data = packed
                else:
                    raise ValueError("Unsupported compression")
                assert len(data) == m.file_size and zlib.crc32(data) == m.CRC
                f = ROOT / "video" / f"game{g}" / f"clip{c}" / m.filename.split("/")[-1]
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(f)
                records.append((m, f))
            inv = inventory.load()
            for m, f in records:
                inventory.record_file(
                    inv,
                    f,
                    source_id="tracknet-contact-movies",
                    url=URL + "#" + m.filename,
                    revision=REV,
                )
            inventory.save(inv)
            print(g, c, len(ms), flush=True)


if __name__ == "__main__":
    main()
