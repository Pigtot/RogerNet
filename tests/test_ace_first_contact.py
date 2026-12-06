# Protect causal feature construction and keep all real first contacts in the score.
import json

import numpy as np
import pytest

from rogernet.acquisition.coordinate_pack import SOURCE, fetch
from rogernet.acquisition.plan import Plan, PlannedFile
from rogernet.data.ace_contacts import Sequence, prefix, target
from rogernet.experiments.ace_first_contact import PROTOCOL, event_rows, passes, score


def sequence():
    xy = np.column_stack((np.arange(75) + 80.0, np.arange(75) + 52.0))
    return Sequence(
        2, "2/9/7", 7, xy, None, np.array([19, 24]), np.array([19]), np.ones(75, dtype=bool)
    )


def test_input_cannot_see_later_marks_or_first_bounce():
    s = sequence()
    s.xy[8] = np.nan
    rows, anchor = prefix(s.xy, 11)
    s.xy[12:] = [0, 0]
    s.contacts[:] = 55
    other, anchor2 = prefix(s.xy, 11)
    np.testing.assert_array_equal(other, rows)
    np.testing.assert_array_equal(anchor, anchor2)
    assert rows[-4, 4] == 0 and rows[-1, 4] == 1
    assert prefix(s.xy, -1) is None
    s.xy[8:12] = np.nan
    assert prefix(s.xy, 11) is None


def test_negative_censoring_and_absent_endpoint():
    s = sequence()
    p, frames = target(s, 13)
    assert frames == 6
    np.testing.assert_array_equal(p, s.xy[19])
    assert target(s, 24) is False and target(s, 66) is None
    s.covered[25] = False
    assert target(s, 24) is None
    s.xy[19] = np.nan
    assert target(s, 15) is None


def test_joint_metric_coverage_and_rejected_candidate():
    s = sequence()
    xy = s.xy[19]
    prediction = {(s.key, 7): np.r_[xy + [9.0, 12.0], 0.4 + 2 / 30]}
    result, _ = score([s], prediction)
    assert result["warnings"]["12"]["joint_hits"] == 1
    assert result["warnings"]["6"]["issued"] == 0
    assert result["warnings"]["6"]["labeled"] == 1
    assert not passes(result, result, {"count": 0})
    prediction[s.key, 7][2] += 0.001
    assert not event_rows([s], prediction)[0]["hit"]
    s.xy[19] = np.nan
    assert score([s], prediction)[0]["warnings"]["12"]["labeled"] == 0


def test_split_integrity_and_file_selection():
    p = json.loads(PROTOCOL.read_text())
    groups = [set(p[s + "_games"]) for s in ("train", "validation", "test")]
    assert len(set.union(*groups)) == sum(map(len, groups)) == 10
    plan = Plan("ace", SOURCE, "dataset", "a" * 40, ".")
    plan.files = [PlannedFile("data/trajectory_0000/movie.mp4", 1, None, "")]
    with pytest.raises(ValueError, match="planned coordinate"):
        fetch(plan)
    plan.revision = "main"
    with pytest.raises(ValueError, match="pinned"):
        fetch(plan)


def test_pack_fetches_a_shared_object_once_and_verifies_each_path(tmp_path, monkeypatch):
    import hashlib
    import io
    import subprocess

    from rogernet.acquisition import coordinate_pack as pack

    origin = tmp_path / "origin"
    origin.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(origin), *args]).decode().strip()

    git("init", "--quiet")
    (origin / "README.md").write_text("Study\n")
    git("add", "README.md")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "-m",
        "fixture",
    )
    rev = git("rev-parse", "HEAD")
    directory = tmp_path / "copied"
    plan = Plan("ace", SOURCE, "dataset", rev, directory.name)
    payload = b"coordinate fixture"
    sha = hashlib.sha256(payload).hexdigest()
    paths = [f"data/trajectory_{i:04}/times.npy" for i in (0, 1)]
    plan.files = [
        PlannedFile("README.md", 6, None, "metadata"),
        *(PlannedFile(p, len(payload), sha, "coordinates") for p in paths),
    ]
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{origin.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", f"https://huggingface.co/datasets/{SOURCE}")
    monkeypatch.setattr(pack, "project_root", lambda: tmp_path)
    monkeypatch.setattr(pack.inventory, "load", dict)
    records = {}
    monkeypatch.setattr(pack.inventory, "save", records.update)
    monkeypatch.setattr(
        pack.budget,
        "check",
        lambda *args: type("Budget", (), {"ok": True, "describe": lambda self: "budget OK"})(),
    )
    opened = []

    def get(url, timeout):
        opened.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(pack, "urlopen", get)
    pack.fetch(plan)
    assert len(opened) == 1 and rev in opened[0]
    assert len(records) == 3 and all((directory / p).read_bytes() == payload for p in paths)
    assert all(r["revision"] == rev for r in records.values())
    pack.fetch(plan)
    assert len(opened) == 1
