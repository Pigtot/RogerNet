# Freeze an unlabeled film panel without opening frames or looking at detector output.
import hashlib
import json

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root

ROOT = project_root()
SALT = b"RogerNet-broadcast-first-contact-panel-v1"


def main():
    base = ROOT / "data/raw/racketvision/tennis"
    groups = json.loads((base / "info/test.json").read_text())
    inv = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    probes = json.loads((ROOT / "data/inventory/probes.json").read_text())
    # The published test split has a single clip per source group in this release.
    choices = []
    seen = set()
    for group, clip in groups:
        path = base / "videos" / f"{group}_{clip}.mp4"
        name = str(path.relative_to(ROOT))
        rec, probe = inv[name], probes[name]
        if (
            not probe["decode_ok"]
            or probe["decode_errors"]
            or probe["scene_cuts_s"]
            or probe["width"] != 1920
            or probe["height"] != 1080
            or probe["duration_s"] < 4
            or not probe["frame_count_consistent"]
        ):
            continue
        if group in seen:
            raise ValueError("Unexpected repeated group in source split")
        seen.add(group)
        h = rec["sha256"]
        if probe["sha256"] != h:
            raise ValueError("Movie changed since video audit")
        choices.append(
            (
                hashlib.sha256(SALT + bytes.fromhex(h)).digest(),
                {
                    "group": group,
                    "file": name,
                    "sha256": h,
                    "revision": rec["revision"],
                    "seconds": probe["duration_s"],
                    "fps": probe["fps_from_median_dt"],
                },
            )
        )
    choices.sort(key=lambda r: r[0])
    rows = [r for _, r in choices[:8]]
    if len(rows) != 8 or len({r["sha256"] for r in rows}) != 8:
        raise ValueError("Eight distinct movies are required")
    for i, r in enumerate(rows):
        if sha256_file(ROOT / r["file"]) != r["sha256"]:
            raise ValueError("Wrong local copy")
        r["panel"] = "development" if i % 2 == 0 else "confirmation"
    study = {
        "selection": "Hash ordering of pinned, previously probed 1080p clips in the official RacketVision tennis test split. At least four seconds, no reported camera cuts, successful decode and consistent frame counts. Alternating assignments fixed before opening any images for this study.",
        "eligible_clips": len(choices),
        "source_sha256": sha256_file(base / "info/test.json"),
        "planned_review": "Mark the court on a preceding source frame and review each movie without model overlays. Register the first clearly visible ground contact after enough court footage for alignment, its floor position, frame, uncertainty and laterality; otherwise record why the contact could not be graded. Keep every reserved movie on the report. Do not change a label after viewing predictions. Compare identical issue times on both models at 0.40 s and 0.20 s with reviewed marks disabled. Count absent forecasts. Record conditional location/time errors and successes within 1 percent of the image diagonal and two source frames. Keep these thresholds separate from the nine ATP cases. Freeze any changes using development only.",
        "limits": "Unscored reservation. No new claim about accuracy. Official test groups have been used in earlier project-wide benchmarks. Different files and group IDs do not prove different players, matches or broadcast cameras.",
        "clips": rows,
    }
    p = ROOT / "docs/benchmarks/raw-contact-panel.json"
    if p.exists() and json.loads(p.read_text()) != study:
        raise ValueError(
            "The existing panel differs from this dataset. Preserve the frozen comparison."
        )
    p.write_text(json.dumps(study, indent=2) + "\n")
    print(f"Verified {len(rows)} selected clips among {len(choices)} eligible files.")


if __name__ == "__main__":
    main()
