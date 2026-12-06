# Keep bounce marks outside native inference and score all predeclared issue ticks including failures.
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from evaluate_shot_bounces import compare, digest, measure
from score_pan_tracking import COURT, DOC, LIBRARY, VINA, WORK, read

from rogernet.video.probe import frame_times


def events_and_requests():
    marks = read(DOC / "real-bounce-marks.json")
    courts = read(Path("configs/match_library/court_frames.json"))["movies"]
    pts = frame_times(VINA / "vina.mp4")
    extra = [
        dict(
            e,
            clip="vina",
            split="vina",
            seconds=float(pts[e["frame"]]),
            time_range_s=[float(pts[i]) for i in e["time_range_frames"]],
        )
        for e in read(DOC / "camera-height-marks.json")["vina_contacts"]
    ]
    events = marks["events"] + extra
    requests = []
    for clip in [*marks["movie_sha256"], "vina"]:
        reference = 0 if clip == "vina" else 7
        court = (
            read(COURT / "court-vina.json")["movies"]["vina"] if clip == "vina" else courts[clip]
        )
        ticks = sorted(
            {
                math.floor((e["seconds"] - lead) * 12 + 1e-9)
                for e in events
                if e["clip"] == clip
                for lead in marks["lead_s"]
            }
            - set(range(-12, reference * 12))
        )
        if ticks:
            movie = (VINA if clip == "vina" else LIBRARY) / (clip + ".mp4")
            assert digest(movie) == read(WORK / "raw" / (clip + ".detections.json"))["movieSHA256"]
            requests.append(
                {
                    "movie": str(movie),
                    "raw": str(WORK / "raw" / (clip + ".detections.json")),
                    "court": court,
                    "referenceTime": reference,
                    "ticks": ticks,
                }
            )
    return events, requests


def score():
    events, requests = events_and_requests()
    request = WORK / "issue-requests.json"
    assert read(request) == requests
    raw = read(WORK / "camera-bounce-issues.json")
    issues = {}
    for req in requests:
        name = Path(req["movie"]).stem
        assert [r["tick"] for r in raw[name]] == req["ticks"]
        issues[name] = {r["tick"]: r for r in raw[name]}
        previous = {r["tick"]: r for r in read(WORK / "bounces" / (name + ".json"))["issues"]}
        for tick, r in issues[name].items():
            a, b = r["baseline"], previous[tick]
            assert a["status"] == b["status"]
            for k in ["contact", "x", "y"]:
                assert abs(a.get(k, 0) - b.get(k, 0)) < 0.001
    groups = defaultdict(list)
    for e in events:
        for lead in [0.4, 0.2]:
            tick = math.floor((e["seconds"] - lead) * 12 + 1e-9)
            r = issues[e["clip"]].get(tick)
            record = {}
            for m in ["baseline", "geometry", "stabilized"]:
                record[m] = measure(r[m], e, tick / 12) if r else {"status": "no_earlier_frame"}
            groups[e["split"], lead].append(
                dict(
                    clip=e["clip"],
                    tick=tick,
                    history_ready=r and r["historyReady"],
                    court_ready=r and r["cameraReady"],
                    **record,
                )
            )
    table = {}
    for (split, lead), g in groups.items():
        table[f"{split}_{lead}"] = {
            m: compare([{"baseline": r["baseline"], "candidate": r[m]} for r in g])
            for m in ["geometry", "stabilized"]
        }
    gate = table["check_0.4"]["stabilized"]
    a, b = gate["paired"].values()
    primary = groups["check", 0.4]
    no_lost = all(
        r["stabilized"]["status"] == "issued"
        for r in primary
        if r["baseline"]["status"] == "issued"
    )
    accept = (
        no_lost
        and b["issued"] > 0
        and b["mean_px"] <= a["mean_px"] * 0.9
        and b["mean_abs_ms"] <= a["mean_abs_ms"] + 10
        and table["check_0.2"]["stabilized"]["all"]["candidate"]["issued"]
        >= table["check_0.2"]["stabilized"]["all"]["baseline"]["issued"]
    )
    return {
        "protocol": read(DOC / "camera-bounce-protocol.json"),
        "input_sha256": digest(request),
        "issues_sha256": digest(WORK / "camera-bounce-issues.json"),
        "bin_sha256": digest(Path("build/pan-tracking/ReplayCameraBounces")),
        "passed": accept,
        "groups": table,
        "events": {f"{s}_{l}": v for (s, l), v in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        (WORK / "issue-requests.json").write_text(json.dumps(events_and_requests()[1], indent=2))
    else:
        d = score()
        (DOC / "camera-bounce-comparison.json").write_text(
            json.dumps(d, indent=2, allow_nan=False) + "\n"
        )
        for k, v in d["groups"].items():
            print(
                k,
                [
                    (
                        m,
                        [
                            (
                                x["issued"],
                                x["eligible"],
                                round(x.get("mean_px", 0), 1),
                                round(x.get("mean_abs_ms", 0), 1),
                                x["inside_both"],
                            )
                            for x in vs["all"].values()
                        ],
                    )
                    for m, vs in v.items()
                ],
            )
        print("passed for automated physics:", d["passed"])
