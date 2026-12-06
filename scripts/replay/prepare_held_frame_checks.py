# Register one raw-video hold per ATP clip using native issuance, before inspecting frame comparisons.
import json

from rogernet.data.dense_openings import OUT as DENSE
from rogernet.data.dense_openings import ROOT
from rogernet.video.probe import frame_times


def main():
    dest = ROOT / "outputs/player-ball-context"
    masks = {a["id"]: a["states"] for a in json.loads((DENSE / "native-masks.json").read_text())}
    req = []
    for raw in sorted((ROOT / "outputs/pan-tracking/raw").glob("*.detections.json")):
        name = raw.name.removesuffix(".detections.json")
        if name == "vina":
            continue
        r = json.loads(raw.read_text())
        pts = frame_times(ROOT / "outputs/Match Library" / (name + ".mp4"))
        cuts = r["cuts"]
        # Test the first eligible three-second rally after the first two seconds. Neither the future ball
        # position nor whether a later detection exists influences the chosen issue time.
        ts = next(
            (
                k / 12
                for k, s in enumerate(masks[name])
                if s == 2
                and 2 <= k / 12 < r["duration"] - 3
                and not any(k / 12 < c <= k / 12 + 3.05 for c in cuts)
            ),
            None,
        )
        if ts is None:
            raise ValueError(name)
        targets = {str(i): float(pts[pts >= ts + i - 0.000002][0]) for i in (1, 2)}
        req.append({"name": name, "source": ts, "frames": targets, "sha256": r["movieSHA256"]})
    assert len(req) == 10
    (dest / "held-requests.json").write_text(json.dumps(req, indent=2) + "\n")


if __name__ == "__main__":
    main()
