# Serialize the frozen research classifier for local, explicitly unconfirmed native hit-timing hints.
import json
import pickle
import struct

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.experiments.racket_hits import OUT


def main():
    freeze = json.loads((OUT / "hit-freeze.json").read_text())
    assert freeze["model"] == sha256_file(OUT / "events.pkl")
    with (OUT / "events.pkl").open("rb") as f:
        model = pickle.load(f)
    assert list(model.classes_) == [0, 1]
    dest = OUT / "ContactTiming.bin"
    roots = []
    nodes = []
    kind = np.dtype(
        [
            ("left", "<i4"),
            ("right", "<i4"),
            ("feature", "<i4"),
            ("threshold", "<f8"),
            ("prob", "<f8"),
        ]
    )
    offset = 0
    for est in model.estimators_:
        tree = est.tree_
        roots.append(offset)
        a = np.empty(tree.node_count, dtype=kind)
        for key, values in [("left", tree.children_left), ("right", tree.children_right)]:
            a[key] = np.where(values < 0, -1, offset + values)
        a["feature"] = tree.feature
        a["threshold"] = tree.threshold
        v = tree.value[:, 0]
        a["prob"] = v[:, 1] / v.sum(1)
        nodes.append(a.tobytes())
        offset += len(a)
    dest.write_bytes(
        b"RGHINT01"
        + struct.pack("<IIIId", 1, model.n_features_in_, len(roots), offset, freeze["threshold"])
        + np.array(roots, "<u4").tobytes()
        + b"".join(nodes)
    )
    print(sha256_file(dest), dest.stat().st_size)


if __name__ == "__main__":
    main()
