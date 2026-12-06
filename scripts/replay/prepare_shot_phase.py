# Prepare only measured ball observations for native post-strike replay, keeping future labels separate.
import json

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root
from rogernet.experiments import racket_hits as rh

ROOT = project_root()
OUT = ROOT / "outputs/shot-phase"


def main():
    for folder in ("inputs", "native"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    parts = json.loads((ROOT / "outputs/player-ball-context/sources.json").read_text())["parts"]
    jobs = []

    def add(name, part, source, raw, seg):
        jobs.append(
            {
                "name": name,
                "part": part,
                "source": source,
                "raw": str(raw),
                "segmented": seg,
                "dest": str(OUT / "native" / f"{source}-{name}.json"),
                "sha": sha256_file(raw),
            }
        )

    for part, names in parts.items():
        for n in names:
            raw = (
                ROOT / "outputs/pan-tracking/raw"
                if part == "atp"
                else ROOT / "outputs/dense-openings/scans"
            ) / (n + ".detections.json")
            add(n, part, "atp" if part == "atp" else "rv", raw, True)
    for (g, c), (xy, _) in rh.load().items():
        name = f"game{g}-clip{c}"
        obs = [
            {"t": int(i) / 30, "x": float(xy[i, 0]), "y": float(xy[i, 1])}
            for i in np.flatnonzero(np.isfinite(xy).all(1))
        ]
        f = OUT / "inputs" / (name + ".json")
        f.write_text(
            json.dumps(
                {"observations": obs, "duration": len(xy) / 30, "cuts": [], "trackStarts": []}
            )
        )
        part = next(p for p, gs in rh.SPLIT.items() if g in gs)
        add(name, part, "coords", f, False)
    for panel in ("hit-consensus", "racket-hits"):
        for f in sorted((ROOT / f"outputs/{panel}/raw").glob("*.detections.json")):
            add(f.name.split(".")[0], "test", "tracknet", f, True)
    assert len(jobs) == 540
    (OUT / "jobs.json").write_text(json.dumps(jobs))
    for i in range(3):
        (OUT / f"jobs{i}.json").write_text(json.dumps(jobs[i::3]))
    print("Label-free native inputs", len(jobs))


if __name__ == "__main__":
    main()
