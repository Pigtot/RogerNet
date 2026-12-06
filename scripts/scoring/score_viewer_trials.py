# Record and score first attempts by real viewers of the local match demo, without identifying anyone.
import argparse
import json
import math
import re
from pathlib import Path

TASKS = ("observed_ball", "first_bounce", "far_player", "future_near_player", "check_target")
OUTCOMES = ("unassisted", "incorrect", "assisted", "skipped")


def register(folder, viewer):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", viewer):
        raise ValueError(
            "Use a short anonymous code containing letters, numbers, dashes or underscores."
        )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{viewer}.json"
    with path.open("x") as f:
        json.dump({"viewer": viewer, "first_attempts": dict.fromkeys(TASKS)}, f, indent=2)
        f.write("\n")
    return path


def interval(hits, total):
    """Wilson interval for each task, with one response per viewer."""
    if not total:
        return None
    z = 1.959963984540054
    p = hits / total
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / scale
    return [max(0, center - half), min(1, center + half)]


def score(folder):
    viewers = set()
    counts = {key: dict.fromkeys((*OUTCOMES, "pending"), 0) for key in TASKS}
    for file in sorted(folder.glob("*.json")):
        row = json.loads(file.read_text())
        viewer = row["viewer"]
        if viewer != file.stem or viewer in viewers or set(row["first_attempts"]) != set(TASKS):
            raise ValueError(f"{file.name} has a duplicate or mismatched viewer code or task set.")
        viewers.add(viewer)
        for key, outcome in row["first_attempts"].items():
            if outcome is not None and outcome not in OUTCOMES:
                raise ValueError(f"Unknown outcome in {file.name} for {key}.")
            counts[key][outcome or "pending"] += 1
    for data in counts.values():
        n = len(viewers) - data["pending"]
        data["completed"] = n
        data["first_attempt_rate"] = data["unassisted"] / n if n else None
        data["interval_95"] = interval(data["unassisted"], n)
    return {"registered_viewers": len(viewers), "tasks": counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "score"))
    p.add_argument("--folder", type=Path, default=Path("outputs/viewer-trials"))
    p.add_argument("--viewer", help="Anonymous code for one new, first-time viewer.")
    args = p.parse_args()
    if args.action == "register":
        if not args.viewer:
            p.error("register requires --viewer")
        print(register(args.folder, args.viewer))
    else:
        print(json.dumps(score(args.folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
