# Check the past-only features, scoring clock and acquisition bounds used for racket hints.
import numpy as np
import pytest

from rogernet.acquisition.tracknet_events import Ranges
from rogernet.experiments.racket_hits import events, feature, score


def test_hint_uses_both_sides_of_a_past_contact_but_never_future_frames():
    t = np.arange(40)
    straight = np.column_stack((0.2 + t / 150, 0.3 + t / 300))
    turn = straight.copy()
    turn[21:] = 2 * straight[20] - straight[21:]
    a, baseline = feature(straight, 24)
    b, changed = feature(turn, 24)
    assert a.shape == b.shape == (102,)
    assert changed > baseline and not np.array_equal(a, b)
    turn[25:] = np.nan
    np.testing.assert_array_equal(feature(turn, 24)[0], b)
    turn[20:25] = np.nan
    assert feature(turn, 24) is None


def test_score_rejects_early_and_late_calls_merges_repeated_marks_and_counts_bounces():
    ev = np.zeros(110, dtype=int)
    ev[[18, 19, 46, 75]] = 1
    ev[99] = 2
    clips = {(9, 1): (np.zeros((len(ev), 2)), ev)}
    assert events(ev, 1) == [18, 46, 75]
    meta = np.array([[9, 1, t] for t in (18, 22, 50, 51, 84, 103)])
    result = score(clips, "test", meta, np.ones(len(meta)), 0.6)
    assert (result["contacts"], result["correct"], result["false"]) == (3, 1, 3)
    assert result["bounces"] == result["mistaken_bounces"] == 1
    assert result["delay_median_frames"] == 4


def test_byte_range_reader_rejects_full_archive_and_oversize_requests(monkeypatch):
    class FullArchive:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

    reader = Ranges(100)
    monkeypatch.setattr(reader.http, "get", lambda *a, **kw: FullArchive())
    with pytest.raises(ValueError, match="requested byte range"):
        reader.read(20)
    with pytest.raises(ValueError, match="transfer limit"):
        reader.read(101)
    assert reader.transferred == reader.tell() == 0
