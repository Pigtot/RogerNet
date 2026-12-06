# Check that the viewer study distinguishes actual successes, assistance and missing evidence.
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "viewer_trials", Path(__file__).resolve().parents[1] / "scripts/scoring/score_viewer_trials.py"
)
viewer_trials = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer_trials)


def test_no_viewers_cannot_score(tmp_path):
    s = viewer_trials.score(tmp_path)
    assert s["registered_viewers"] == 0
    assert all(
        t["first_attempt_rate"] is None and t["interval_95"] is None for t in s["tasks"].values()
    )


def test_first_attempts_count_each_viewer_once(tmp_path):
    for code, outcomes in (
        ("v01", ["unassisted"] * 5),
        ("v02", ["assisted", None, "skipped", "incorrect", "unassisted"]),
    ):
        file = viewer_trials.register(tmp_path, code)
        row = json.loads(file.read_text())
        row["first_attempts"] = dict(zip(viewer_trials.TASKS, outcomes, strict=True))
        file.write_text(json.dumps(row))
    with pytest.raises(FileExistsError):
        viewer_trials.register(tmp_path, "v01")
    r = viewer_trials.score(tmp_path)["tasks"]
    assert [t["first_attempt_rate"] for t in r.values()] == [0.5, 1.0, 0.5, 0.5, 1.0]
    assert r["first_bounce"]["pending"] == r["first_bounce"]["completed"] == 1
    assert r["check_target"]["interval_95"][0] < 0.95
    with pytest.raises(ValueError):
        viewer_trials.register(tmp_path, "../invalid")
