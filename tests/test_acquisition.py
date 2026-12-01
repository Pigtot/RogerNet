# ------------------------------------------------------------
# test_acquisition.py — the safety rules of the downloader.
#
#   * a failed download never leaves a file that looks complete
#   * YouTube is refused unless YouTube reports a CC licence (or own upload)
#   * the budget refuses plans that would exceed it
#   * the RacketVision selector pairs each clip with ITS OWN labels
# ------------------------------------------------------------

from types import SimpleNamespace

import pytest

from rogernet.acquisition import budget, inventory, selectors
from rogernet.acquisition.http import atomic_stream_to
from rogernet.acquisition.youtube import permission_ok


def test_atomic_write_leaves_nothing_on_failure(tmp_path):
    dest = tmp_path / "clip.mp4"

    def broken():
        yield b"abc"
        raise ConnectionError("network dropped")

    with pytest.raises(ConnectionError):
        atomic_stream_to(dest, broken())
    assert not dest.exists()
    assert not (tmp_path / "clip.mp4.part").exists()
    assert atomic_stream_to(dest, iter([b"ab", b"cd"])) == 4
    assert dest.read_bytes() == b"abcd"


@pytest.mark.parametrize("lic,perm,ok", [
    ("Creative Commons Attribution license (reuse allowed)", "creative-commons", True),
    (None, "creative-commons", False),
    ("Standard YouTube License", "creative-commons", False),
    (None, "own-upload", True),
    ("Creative Commons Attribution license (reuse allowed)", "anything-else", False),
])
def test_youtube_permission_gate(lic, perm, ok):
    assert permission_ok({"license": lic}, perm)[0] is ok


def test_budget_refuses_over_limit(monkeypatch):
    monkeypatch.setattr(inventory, "load", lambda: {"a": {"bytes": 4_500_000_000}})
    assert budget.check(400_000_000, budget_gb=5).ok
    assert not budget.check(600_000_000, budget_gb=5).ok


def test_racketvision_selector_pairs_clip_with_own_labels():
    f = SimpleNamespace(size=1)
    tree = {p: f for p in [
        "tennis/videos/match1_000.mp4", "tennis/videos/match1_001.mp4", "tennis/videos/match2_000.mp4",
    ]}
    pats = selectors.racketvision_clip_patterns(tree, limit=2)
    # one clip per match first: match1_000 and match2_000, not match1_001
    assert "tennis/videos/match1_000.mp4" in pats and "tennis/videos/match2_000.mp4" in pats
    assert "tennis/videos/match1_001.mp4" not in pats
    assert "tennis/all/match1/csv/000_*" in pats
    assert "tennis/interp_ball/match2/000/*" in pats
    assert not any("match1/csv/001" in p for p in pats)
    assert not any("/racket/" in p for p in pats)          # default: racket labels come from COCO
    with_rk = selectors.racketvision_clip_patterns(tree, limit=2, racket_per_frame=True)
    assert "tennis/all/match1/racket/000/*" in with_rk
