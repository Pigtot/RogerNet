# Select twelve evenly spaced full forecasts per local ATP clip and recover each frame duration from the movie.
import argparse
import json
from pathlib import Path

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root
from rogernet.video.probe import frame_times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = project_root()
    matches = []
    movies = sorted((args.app / "Contents/Resources/LocalStudy").glob("*.mp4"))
    for movie in movies:
        raw_path = root / "outputs/pan-tracking/raw" / (movie.stem + ".detections.json")
        replay_path = root / "outputs/player-ball-context/replay" / (movie.stem + ".json")
        raw = json.loads(raw_path.read_text())
        replay = json.loads(replay_path.read_text())
        assert sha256_file(movie) == raw["movieSHA256"] == replay["movieSHA256"]
        assert replay["rawSHA256"] == sha256_file(raw_path)
        stamps = np.asarray(frame_times(movie))
        usable = [r for r in replay["issues"] if stamps[0] <= r["tick"] / 12 < stamps[-1]]
        assert len(usable) >= 12
        selected = []
        for i in np.linspace(0, len(usable) - 1, 12).round().astype(int):
            issue = usable[i]
            t = issue["tick"] / 12
            idx = int(np.searchsorted(stamps, t, side="right")) - 1
            interval = float(stamps[idx + 1] - stamps[idx])
            selected.append({"time": t, "frameSeconds": interval, "ball": issue["xy"]})
        assert len({r["time"] for r in selected}) == 12
        matches.append({"name": movie.stem, "raw": str(raw_path), "cutoffs": selected})
    assert len(matches) == 10
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(json.dumps(matches, indent=2) + "\n")


if __name__ == "__main__":
    main()
