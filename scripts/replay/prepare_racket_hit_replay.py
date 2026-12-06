# Keep scoring labels separate from the observations passed into native before- and after-hit replays.
import json

import numpy as np

from rogernet.experiments.racket_hits import OUT, SPLIT, events, load, raw_inputs


def main():
    labels = load()
    clips = []
    for part, streams in (("official", labels), ("raw", raw_inputs(labels))):
        for (g, c), (xy, ev) in streams.items():
            if g not in SPLIT["test"]:
                continue
            if part == "raw":
                r = json.loads((OUT / "raw" / f"game{g}-clip{c}.detections.json").read_text())
                obs = r["observations"]
                cuts = r["cuts"]
                bounds = set(r["trackStarts"])
                last = -1
                for m in obs:
                    if int(m["t"] / 5) != last:
                        last = int(m["t"] / 5)
                        bounds.add(m["t"])
                starts = sorted(bounds)
            else:
                obs = [
                    {"t": i / 30, "x": float(p[0]), "y": float(p[1])}
                    for i, p in enumerate(xy)
                    if np.isfinite(p).all()
                ]
                cuts = []
                starts = []
            clips.append(
                {
                    "name": f"game{g}-clip{c}",
                    "part": part,
                    "observations": obs,
                    "hits": events(ev, 1),
                    "cuts": cuts,
                    "starts": starts,
                    "frames": len(xy),
                }
            )
    (OUT / "hit-replay-input.json").write_text(json.dumps(clips) + "\n")


if __name__ == "__main__":
    main()
