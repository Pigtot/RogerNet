# ------------------------------------------------------------
# forecast_io.py — turn rollouts / model outputs into the saved forecast format, and build the
# plain-language explanations FROM THE SAVED NUMBERS (never from the truth, never invented).
# ------------------------------------------------------------

from __future__ import annotations

import subprocess

import numpy as np

from rogernet.config import project_root
from rogernet.rally.consistency import check_candidate
from rogernet.rally.schema import COURT_FRAME, PLAYER_INFO, SCHEMA, arr
from rogernet.rally.world import PLAYERS, Rally


def code_version() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=project_root(), capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or "no commit yet (working tree)"
    except Exception:  # noqa: BLE001 (best effort)
        return "unknown"


def observed_block(t: np.ndarray, obs: dict, c: int) -> dict:
    """What the forecaster saw: samples 0..c (times ≤ t0), NaN/None where nothing was detected."""
    return {"t": arr(t[: c + 1]), "ball": arr(obs["ball"][: c + 1]), "A": arr(obs["A"][: c + 1]),
            "B": arr(obs["B"][: c + 1])}


def last_observed(obs: dict, c: int) -> dict:
    out = {}
    for k in ("ball", *PLAYERS):
        m = obs[f"{k}_mask"][: c + 1]
        idx = np.where(m)[0]
        out[k] = obs[k][idx[-1]] if len(idx) else None
    return out


def candidate_from_rollout(cid: str, roll: Rally, rule: str, last_obs: dict, *, weight=None,
                           weight_kind="unweighted (procedural: no probabilities claimed)") -> dict:
    flags = check_candidate(roll.t, roll.ball, roll.players, roll.events, last_obs=last_obs, reach_m=1.45)
    return {"id": cid, "label": f"Scenario {cid}", "weight": weight, "weight_kind": weight_kind, "rule": rule,
            "t": arr(roll.t), "ball": arr(roll.ball), "A": arr(roll.players["A"]), "B": arr(roll.players["B"]),
            "events": roll.events, "end_reason": roll.end_reason,
            "n_future_contacts": sum(e["type"] == "contact" for e in roll.events), "flags": flags}


def truth_block(rally: Rally, t0: float, t_end: float) -> dict:
    m = (rally.t >= t0 - 1e-9) & (rally.t <= t_end + 1e-9)
    return {"t": arr(rally.t[m]), "ball": arr(rally.ball[m]), "A": arr(rally.players["A"][m]),
            "B": arr(rally.players["B"][m]),
            "events": [e for e in rally.events if t0 - 1e-9 <= e["t"] <= t_end + 1e-9],
            "provenance": "simulated (synthetic world truth)"}


def synthetic_quantities(sensor: dict, forecast_kind: str) -> dict:
    det_ball = f"detected (synthetic sensor: {sensor['ball_noise_m'] * 100:.0f} cm noise, " \
               f"{sensor['ball_dropout']:.0%} of frames missed)"
    det_pl = f"detected (synthetic sensor: {sensor['player_noise_m'] * 100:.0f} cm noise, " \
             f"{sensor['player_dropout']:.0%} of frames missed)"
    q = {"ball": {"frame": "court", "dims": ["x", "y", "z"], "units": "m",
                  "provenance": {"observed": det_ball, "forecast": f"predicted ({forecast_kind})",
                                 "truth": "simulated"}}}
    for k in PLAYERS:
        q[k] = {"frame": "court", "dims": ["x", "y"], "units": "m (ground position)",
                "provenance": {"observed": det_pl, "forecast": f"predicted ({forecast_kind})", "truth": "simulated"}}
    q["contacts_and_bounces"] = {"frame": "court", "units": "s, m",
                                 "provenance": {"observed": "detected (from the observed ball track, causal)",
                                                "forecast": "predicted", "truth": "simulated"}}
    q["racket"] = {"frame": "none", "provenance": {"all": "unavailable (not simulated)"}}
    q["body_pose"] = {"frame": "none", "provenance": {"all": "unavailable (players are ground points)"}}
    q["detection_confidence"] = {"frame": "none", "provenance": {"all": "unavailable (synthetic sensor has no score)"}}
    return q


def base_forecast(scenario_id: str, seed: int, t0: float, observed: dict, model: dict, inputs: dict,
                  quantities: dict, candidates: list[dict], display_rule: str, uncertainty: dict,
                  limitations: list[str], horizon: dict, data_label: str = "synthetic") -> dict:
    return {"schema": SCHEMA, "scenario_id": scenario_id, "data_label": data_label, "random_seed": seed,
            "cutoff_s": round(float(t0), 4), "coordinate_frames": {"court": COURT_FRAME}, "players": PLAYER_INFO,
            "quantities": quantities, "observed": observed, "model": model,
            "inputs": inputs, "candidates": candidates, "display_rule": display_rule, "uncertainty": uncertainty,
            "limitations": limitations, "horizon": horizon, "code_version": code_version()}


# ---------------------------------------------------------------- explanations from saved numbers


def _side_word(y: float) -> str:
    if abs(y) < 1.3:
        return "the middle"
    return "the +y side (top of the court picture)" if y > 0 else "the −y side (bottom of the court picture)"


def describe_candidate(fc: dict, cand: dict) -> str:
    """One or two sentences about a candidate, computed only from its saved events/paths."""
    ev = cand["events"]
    t = np.array(cand["t"], float)
    contacts = [e for e in ev if e["type"] == "contact"]
    end = [e for e in ev if e["type"] == "point_end"]
    parts = []
    if not contacts:
        if end:
            parts.append(f"In {cand['label']}, nobody hits the ball again: the point ends "
                         f"({end[0]['reason']}) at {end[0]['t']:.2f} s.")
        else:
            parts.append(f"In {cand['label']}, the ball is still in flight when the forecast stops.")
        return " ".join(parts)
    c0 = contacts[0]
    who = c0["player"]
    other = "B" if who == "A" else "A"
    nxt = [e for e in ev if e["type"] == "bounce" and e["t"] > c0["t"]]
    if nxt:
        by = nxt[0]["pos"][1]
        P = np.array([[np.nan, np.nan] if p is None else p for p in cand[other]], float)
        i0 = int(np.argmin(np.abs(t - c0["t"])))
        later = [e for e in contacts if e["player"] == other and e["t"] > c0["t"]]
        i1 = int(np.argmin(np.abs(t - (later[0]["t"] if later else t[-1]))))
        dy = P[i1, 1] - P[i0, 1]
        parts.append(f"In {cand['label']}, Player {who} hits at {c0['t']:.2f} s and the ball bounces at "
                     f"y = {by:+.1f} m ({_side_word(by)}); Player {other} moves {abs(dy):.1f} m toward "
                     f"{'+y' if dy > 0 else '−y'}" + (f" and returns it at {later[0]['t']:.2f} s." if later
                                                      else "."))
    else:
        parts.append(f"In {cand['label']}, Player {who} hits at {c0['t']:.2f} s.")
    parts.append(f"It contains {len(contacts)} predicted contact(s); "
                 + (f"the point ends ({end[0]['reason']}) at {end[0]['t']:.2f} s." if end else
                    f"it stops at {t[-1]:.2f} s ({cand.get('end_reason', '')})."))
    return " ".join(parts)
