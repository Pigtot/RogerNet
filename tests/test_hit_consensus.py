# Verify contact voting, decision time and event denominators on short, readable examples.
import numpy as np

from rogernet.experiments.hit_consensus import Rule, decisions, evaluate, grade, summarize


def test_consecutive_agreement_has_separate_decision_and_contact_clocks():
    p = np.full(32, np.nan)
    p[8:10] = [0.85, 0.80]
    p[11:13] = [0.9, 0.9]
    p[20:22] = [0.8, 0.8]
    rule = Rule(0.55, 2, 2)
    assert decisions(p[:9], rule) == []
    assert decisions(p[:10], rule) == [(9, 4)]
    assert decisions(p, rule) == [(9, 4), (21, 17)]
    assert decisions(p[:21], rule) == [(9, 4)]
    # Starting a fresh track between two votes prevents combining different objects.
    assert decisions(p[:9], rule) + decisions(p[9:11], rule) == []


def test_nan_is_no_vote_and_faint_consistent_motion_can_pass():
    p = np.full(25, np.nan)
    p[12:15] = [0.62, np.nan, 0.59]
    assert decisions(p, Rule(0.55, 2, 2)) == []
    assert decisions(p, Rule(0.55, 3, 2)) == [(14, 8)]
    assert decisions(p, Rule(0.6, 1, 1)) == [(12, 8)]


def test_actual_contact_must_precede_alert_and_misses_stay_in_denominator():
    ev = np.zeros(60, int)
    ev[[10, 21, 42]] = 1
    ev[53] = 2
    detail = grade(ev, [(10, 10), (26, 21), (50, 42), (56, 53)])
    s = summarize([detail])
    assert (s["correct"], s["false"], s["missed"], s["mistaken_bounces"]) == (1, 3, 2, 1)
    assert s["precision"] == 0.25 and s["median_delay_frames"] == 5


def test_carried_motion_without_a_new_ball_cannot_cast_second_vote():
    ev = np.zeros(20, int)
    ev[8] = 1
    probabilities = np.full(20, np.nan)
    probabilities[12:14] = 0.8
    observed = np.ones(20, bool)
    observed[13] = False
    inputs = {(9, 1): (ev, [(0, probabilities, observed)])}
    assert evaluate(inputs, Rule(0.55, 2, 2))["total"]["correct"] == 0
    observed[13] = True
    assert evaluate(inputs, Rule(0.55, 2, 2))["total"]["correct"] == 1
