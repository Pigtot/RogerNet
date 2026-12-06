# Audit movie-only detections, common forecast targets, first contacts and independent court landmarks.
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate_shot_bounces import compare, digest, measure
from score_raw_forecasts import summarize as endpoints

from rogernet.evaluation.ball_tracking import grade_forecast_targets, match_observations, summarize
from rogernet.video.probe import frame_times

WORK = Path("outputs/pan-tracking")
OLD = Path("outputs/ball-heatmap/frozen-native-v1")
COURT = Path("outputs/court-axis")
DOC = Path("docs/benchmarks")
LIBRARY = Path("outputs/Match Library")
VINA = Path("outputs/pretrained/public-match-sample/MatchSample")
WH = np.array([1920, 1080])


def read(p):
    return json.loads(p.read_text())


def project(h, p, size=WH):
    q = np.asarray(h).reshape(3, 3) @ np.r_[np.asarray(p) / size, 1]
    return q[:2] / q[2] * size


def distribution(values):
    if not values:
        return {"points": 0}
    return {
        "points": len(values),
        "median_px": float(np.median(values)),
        "p90_px": float(np.percentile(values, 90)),
    }


def court():
    marks = read(DOC / "moving-court-marks.json")
    assert marks["movie_sha256"] == digest(VINA / "vina.mp4")
    frames = marks["frames"]
    rows = {r["frame"]: r for r in read(WORK / "features.json")}
    vision = {r["frame"]: r for r in read(WORK / "warps.json")}
    errors = defaultdict(list)
    covered = set()
    for row in frames[1:]:
        i = row["frame"]
        for k in row.keys() - {"frame"}:
            a, b = np.asarray(frames[0][k]), np.asarray(row[k])
            errors["static"].append(math.dist(a, b))
            if "h" in rows[i]:
                covered.add(i)
                errors["features"].append(math.dist(project(rows[i]["h"], a), b))
            for method in ["direct", "steps"]:
                if method in vision[i]:
                    h = np.asarray(vision[i][method]).reshape(3, 3)
                    u = h @ np.r_[a / 3, 1]
                    errors[method].append(math.dist(u[:2] / u[2] * 3, b))
    controls = read(DOC / "court-pan-confirmation.json")
    pairs = {(r["source"], r["target"]): r for r in read(WORK / "control-transforms.json")}
    secondary = defaultdict(list)
    for c in controls["clips"]:
        name = c["clip"]
        assert c["sha256"] == digest(LIBRARY / (name + ".mp4"))
        h = pairs[(name + "-7.png", name + "-9.png")].get("h")
        for p in c["points"]:
            secondary["static"].append(math.dist(p["source"], p["target"]))
            if h is not None:
                secondary["features"].append(math.dist(project(h, p["source"]), p["target"]))
    negative = [
        pairs[k]
        for k in [
            ("f0.png", "flat.png"),
            ("f0.png", "JRz7XyYkVyU-9.png"),
            ("FZVowjaH2Aw-7.png", "nrqXOFp1xJM-p2-9.png"),
        ]
    ]
    synthetic = pairs["f0.png", "synthetic.png"]
    return {
        "marks_sha256": digest(DOC / "moving-court-marks.json"),
        "confirmation_marks_sha256": digest(DOC / "court-pan-confirmation.json"),
        "rule": marks["rule"],
        "vina": {k: distribution(v) for k, v in errors.items()},
        "frames_covered": len(covered),
        "frames_labelled": sum(len(r) > 1 for r in frames[1:]),
        "confirmation": {k: distribution(v) for k, v in secondary.items()},
        "negative_controls": len(negative),
        "negatives_rejected": sum("h" not in r for r in negative),
        "synthetic_miss_at_640": float(
            math.dist(project(synthetic["h"], [100, 100], np.array([640, 360])), [111, 101])
        ),
    }


def score():
    split = {
        clip: name
        for name in ["development", "heldout"]
        for clip in read(WORK / name / "scores.json")["clips"]
    }
    marks = read(DOC / "real-bounce-marks.json")
    assert marks["court_sha256"] == digest(Path("configs/match_library/court_frames.json"))
    pts = frame_times(VINA / "vina.mp4")
    contacts = marks["events"] + [
        dict(
            e,
            clip="vina",
            split="vina",
            seconds=pts[e["frame"]],
            time_range_s=[pts[i] for i in e["time_range_frames"]],
        )
        for e in read(DOC / "camera-height-marks.json")["vina_contacts"]
    ]
    scores, tracks, bound, files = (
        defaultdict(lambda: [[], []]),
        defaultdict(lambda: [[], []]),
        defaultdict(list),
        {},
    )
    for name in [*split, "vina"]:
        v = name == "vina"
        lib = VINA if v else LIBRARY
        refpath = lib / (name + ".roger.json")
        ref = read(refpath)
        movie = lib / (name + ".mp4")
        moviehash = digest(movie)
        assert moviehash == ref["videoSHA256"]
        rawpaths = [
            (COURT / "raw" if v else OLD / "raw") / (name + ".detections.json"),
            WORK / "raw" / (name + ".detections.json"),
        ]
        ep = [
            (COURT / "raw-endpoints" if v else WORK / "endpoints-before")
            / (name + ".forecasts.json"),
            WORK / "endpoints-after" / (name + ".forecasts.json"),
        ]
        bps = [
            (COURT / ("build9-vina" if v else "build9-raw")) / (name + ".json"),
            WORK / "bounces" / (name + ".json"),
        ]
        reference_hash = digest(refpath)
        if not v:
            assert marks["movie_sha256"][name] == moviehash
        files[name] = {
            "movie_sha256": moviehash,
            "reference_sha256": reference_hash,
            "raw_sha256": [digest(p) for p in rawpaths],
            "forecast_sha256": [digest(p) for p in ep],
            "bounce_sha256": [digest(p) for p in bps],
        }
        issues = []
        models = None
        for i, (rawpath, e, bp) in enumerate(zip(rawpaths, ep, bps)):
            raw, fore, bounce = map(read, [rawpath, e, bp])
            assert raw["movieSHA256"] == fore["movieSHA256"] == bounce["movieSHA256"] == moviehash
            assert fore["rawSHA256"] == bounce["rawSHA256"] == digest(rawpath)
            assert models is None or models == fore["modelFilesSHA256"]
            models = fore["modelFilesSHA256"]
            if not v:
                info = read(([OLD, WORK][i]) / split[name] / "scores.json")["clips"][name]
                assert (
                    info["reference_sha256"] == reference_hash
                    and info["video_frames"] == fore["frameCount"]
                )
            assert fore["detectorSHA256"] == raw["executableSHA256"] and (
                raw["width"],
                raw["height"],
            ) == (1920, 1080)
            assert bounce["courtSHA256"] == (
                digest(COURT / "court-vina.json") if v else marks["court_sha256"]
            )
            issues.append({r["tick"]: r for r in bounce["issues"]})
            starts = set(raw["trackStarts"]) | set(raw["cuts"])
            chunks = {}
            for r in raw["observations"]:
                chunks.setdefault(int(r["t"] / raw["chunkSeconds"]), r["t"])
            starts.update(chunks.values())
            tracking = [
                r
                for r in match_observations(
                    ref["observations"],
                    raw["observations"],
                    ref["cuts"],
                    sorted(starts),
                    1920,
                    1080,
                )
                if r["policy"] == "exact_frame"
            ]
            for scope in ["vina"] if v else ["ten", split[name]]:
                tracks[scope][i].extend(tracking)
                for lead in [0.5, 3.0, 5.0]:
                    a = list(
                        grade_forecast_targets(
                            ref["observations"], ref["cuts"], fore["forecasts"], 1920, 1080, lead
                        )
                    )
                    scores[scope, lead][i].extend(dict(clip=name, **r) for r in a)
        assert read(bps[0])["executableSHA256"] == read(bps[1])["executableSHA256"]
        assert read(ep[0])["executableSHA256"] == read(ep[1])["executableSHA256"]
        for event in [r for r in contacts if r["clip"] == name]:
            for lead in marks["lead_s"]:
                tick = math.floor((event["seconds"] - lead) * 12 + 1e-9)
                values = [
                    measure(stream[tick], event, tick / 12)
                    if tick >= 0
                    else {"status": "no_earlier_frame"}
                    for stream in issues
                ]
                bound[event["split"], lead].append({"baseline": values[0], "candidate": values[1]})
    score_table = {}
    for (scope, lead), (a, b) in scores.items():
        assert [(r["clip"], r["target"]) for r in a] == [(r["clip"], r["target"]) for r in b]
        paired = [(x, y) for x, y in zip(a, b) if x["errors_px"] and y["errors_px"]]
        score_table[f"{scope}_{lead:g}"] = {
            "before": endpoints(a),
            "after": endpoints(b),
            "common_before": endpoints([x for x, _ in paired]),
            "common_after": endpoints([y for _, y in paired]),
        }
    parity = {}
    for name, mode, other in [
        ("vina", "production", WORK / "raw"),
        ("-wE27MoX2AM", "production", WORK / "raw"),
        ("vina", "unaligned", COURT / "raw"),
    ]:
        f = name + ".detections.json"
        check, expected = read(WORK / mode / f), read(other / f)
        for key in ["movieSHA256", "observations", "trackStarts", "cuts"]:
            assert check[key] == expected[key], (name, mode, key)
        parity[f"{mode}_{name}"] = len(check["observations"])
    return {
        "protocol": read(WORK / "protocol.json"),
        "files": files,
        "court": court(),
        "produced_stream_parity": parity,
        "tracking": {
            k: {m: summarize(rows) for m, rows in zip(["before", "after"], v)}
            for k, v in tracks.items()
        },
        "future": score_table,
        "bounces": {f"{k}_{l:g}": compare(v) for (k, l), v in bound.items()},
    }


if __name__ == "__main__":
    result = score()
    (DOC / "pan-tracking.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n"
    )
    print(json.dumps(result["court"], indent=2))
    for k in ["heldout_3", "heldout_5", "vina_3", "vina_5"]:
        print(
            k,
            [
                (
                    v["paired"],
                    v["eligible_visible_targets"],
                    round(v["methods"]["Transformer"]["mean_px"], 1),
                    round(v["methods"]["Repeat last detection"]["mean_px"], 1),
                )
                for v in result["future"][k].values()
            ],
        )
    print(
        "Bounces",
        {
            k: [
                (p["issued"], p["eligible"], round(p.get("mean_px", 0), 1), p["inside_both"])
                for p in v["all"].values()
            ]
            for k, v in result["bounces"].items()
        },
    )
