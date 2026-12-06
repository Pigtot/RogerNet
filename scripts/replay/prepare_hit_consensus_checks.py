# Pair frozen Python decision times with native replay inputs without feeding labels to the detector.
import math

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.experiments import hit_consensus as hc
from rogernet.experiments import racket_hits as base


def main():
    results = hc.read(hc.DOC / "hit-consensus-results.json")
    labels = base.load()
    clips = []
    for group, methods in results["panels"].items():
        for r in methods["candidate"]["clips"]:
            key = (r["game"], r["clip"])
            name = f"game{key[0]}-clip{key[1]}"
            xy, _ = labels[key]
            row = {
                "group": group,
                "name": name,
                "frames": len(xy),
                "expected": [[a["issue"], a["proposed"]] for a in r["decisions"]],
            }
            if group.endswith("raw"):
                panel = base.OUT if group == "original_raw" else hc.OUT
                video = panel / "movies" / (name + ".mov")
                scan = hc.read(panel / "raw" / (name + ".detections.json"))
                assert sha256_file(video) == scan["movieSHA256"]
                row.update(
                    movie=str(video),
                    observations=scan["observations"],
                    starts=sorted(
                        {
                            0,
                            len(xy),
                            *range(0, len(xy), 150),
                            *(
                                math.ceil(t * 30 - 1e-7)
                                for t in scan["cuts"] + scan["trackStarts"]
                                if t * 30 < len(xy)
                            ),
                        }
                    ),
                )
            else:
                row.update(
                    observations=[
                        {"t": i / 30, "x": float(x), "y": float(y)}
                        for i, (x, y) in enumerate(xy)
                        if np.isfinite([x, y]).all()
                    ],
                    starts=[0, len(xy)],
                )
            clips.append(row)
    hc.write(hc.OUT / "native-cases.json", clips)


if __name__ == "__main__":
    main()
