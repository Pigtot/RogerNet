# ------------------------------------------------------------
# estimate.py — "what is happening right now?" from the observed prefix only (causal).
#
# Tennis picture: you paused the video at the cutoff t0. From the detections you have seen so
# far you work out: who hit the ball last, whether it has bounced since, where it is and how
# fast it is moving now, and where both players are and how they are moving.
#
# Steps (every input has time ≤ t0; nothing is smoothed across the cutoff):
#   1. events in the observed ball track: a CONTACT is a reversal of the along-court velocity,
#      a BOUNCE is a downward→upward velocity flip close to the ground.
#   2. ball state at t0: fit a drag+gravity flight to the detections since the last event
#      (Gauss–Newton on the 6 numbers r(t0), v(t0); the flight is integrated BACKWARD from t0
#      with the same equation as rally.flight). If the last event was a bounce with too few
#      points after it, fit before the bounce and apply the bounce reset map.
#   3. players: last detected position; velocity = straight-line fit over the last 0.2 s.
# The fit's residuals give a rough standard error for the ball velocity (reported, not hidden).
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rogernet.physics import BallParams
from rogernet.rally import court
from rogernet.rally.flight import RESTITUTION, TANGENTIAL_KEEP, fly, rk4
from rogernet.rally.world import PLAYERS, SIDE, PlayerModel, RallyState


@dataclass
class StateEstimate:
    state: RallyState | None
    ok: bool
    note: str
    diagnostics: dict = field(default_factory=dict)


def detect_events(t: np.ndarray, ball: np.ndarray, mask: np.ndarray, R: float) -> list[dict]:
    """Contacts and bounces visible in an observed ball track (uses only the given samples)."""
    idx = np.where(mask)[0]
    if len(idx) < 3:
        return []
    tv, pv = t[idx], ball[idx]
    vel = np.diff(pv, axis=0) / np.diff(tv)[:, None]            # velocity between detections
    events = []
    for j in range(1, len(vel)):
        a, b = vel[j - 1], vel[j]
        if a[0] * b[0] < 0 and abs(a[0]) > 3 and abs(b[0]) > 3:  # along-court direction reversed
            events.append({"type": "contact", "i": int(idx[j]), "t": float(tv[j])})
        elif a[2] < -0.5 and b[2] > 0.5 and pv[j, 2] < R + 0.25:  # downward → upward near the ground
            events.append({"type": "bounce", "i": int(idx[j]), "t": float(tv[j])})
    return events


def _backward_positions(r0: np.ndarray, v0: np.ndarray, taus: np.ndarray, p: BallParams, h: float = 0.005):
    """Positions at times τ ≤ 0 of flights that are at (r0, v0) at τ = 0. Batched over (N, 3)."""
    out = np.zeros((r0.shape[0], len(taus), 3))
    order = np.argsort(-taus)                                     # 0, -0.02, -0.04, ...
    r, v, tau = r0.copy(), v0.copy(), 0.0
    for j in order:
        while tau - taus[j] > 1e-9:
            step = min(h, tau - taus[j])
            r, v = rk4(r, v, -step, p.k_per_m, p.gravity_m_s2)
            tau -= step
        out[:, j] = r
    return out


def fit_flight(taus: np.ndarray, pts: np.ndarray, p: BallParams, iters: int = 6):
    """Gauss–Newton fit of (r(t0), v(t0)) to points at τ ≤ 0. Returns (r0, v0, rms, v_std)."""
    A = np.stack([np.ones_like(taus), taus, 0.5 * taus**2], 1)    # start: constant-acceleration fit
    coef, *_ = np.linalg.lstsq(A, pts, rcond=None)
    x = np.concatenate([coef[0], coef[1]])
    eps = np.array([1e-4] * 3 + [1e-3] * 3)
    for _ in range(iters):
        X = np.vstack([x, x + np.diag(eps)])                       # base + 6 perturbations
        P = _backward_positions(X[:, :3], X[:, 3:], taus, p)       # (7, n, 3)
        res = (pts - P[0]).ravel()
        J = ((P[1:] - P[0]) / eps[:, None, None]).reshape(6, -1).T
        dx, *_ = np.linalg.lstsq(J, res, rcond=None)
        x = x + dx
        if np.abs(dx).max() < 1e-6:
            break
    P0 = _backward_positions(x[None, :3], x[None, 3:], taus, p)[0]
    r = (pts - P0).ravel()
    dof = max(len(r) - 6, 1)
    s2 = float(r @ r) / dof
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
        v_std = np.sqrt(np.clip(np.diag(cov)[3:], 0, None))
    except np.linalg.LinAlgError:
        v_std = np.full(3, np.nan)
    return x[:3], x[3:], float(np.sqrt(np.mean(r**2))), v_std


def _player_state(t: np.ndarray, p: np.ndarray, m: np.ndarray, t0: float, window_s: float = 0.2):
    idx = np.where(m)[0]
    if len(idx) == 0:
        return None, None
    last = p[idx[-1]]
    recent = idx[t[idx] >= t0 - window_s]
    if len(recent) >= 2:
        A = np.stack([np.ones(len(recent)), t[recent] - t0], 1)
        coef, *_ = np.linalg.lstsq(A, p[recent], rcond=None)
        return coef[0], coef[1]                                   # position, velocity at t0
    return last, np.zeros(2)


def estimate_state(t: np.ndarray, obs: dict, c: int, params: BallParams = BallParams(),
                   pm: PlayerModel = PlayerModel(), max_fit_s: float = 0.30) -> StateEstimate:
    """Estimate the rally state at sample c (t0 = t[c]) using samples 0..c ONLY."""
    t = t[: c + 1]
    ball, bm = obs["ball"][: c + 1], obs["ball_mask"][: c + 1]
    t0 = float(t[-1])
    R = params.radius_m
    events = detect_events(t, ball, bm, R)
    contacts = [e for e in events if e["type"] == "contact"]
    last_ev = events[-1] if events else None
    start_i = last_ev["i"] if last_ev else 0
    seg = [i for i in np.where(bm)[0] if i >= start_i and t[i] >= t0 - max_fit_s]
    diag = {"events_seen": events, "fit_points": len(seg)}
    if len(seg) >= 4:
        r0, v0, rms, v_std = fit_flight(t[seg] - t0, ball[seg], params)
        note = f"drag+gravity fit to {len(seg)} detections since the last event"
    elif last_ev and last_ev["type"] == "bounce":
        pre = [i for i in np.where(bm)[0] if i < last_ev["i"] and t[i] >= last_ev["t"] - max_fit_s
               and (not contacts or i > contacts[-1]["i"])]
        if len(pre) < 4:
            return StateEstimate(None, False, "too few detections around the last bounce", diag)
        tb = t[pre][-1]
        rb, vb, rms, v_std = fit_flight(t[pre] - tb, ball[pre], params)
        path = fly(rb, vb, t0 - tb + 0.3, 0.005, params, max_bounces=1)
        if not path.events:
            return StateEstimate(None, False, "pre-bounce fit does not reach the ground", diag)
        imp = path.events[0]
        v_out = np.asarray(imp["vel_out"])
        rest = fly(np.asarray(imp["pos"]), v_out, max(t0 - tb - imp["t"], 0.0) + 0.01, 0.005, params,
                   max_bounces=1)
        k = int(np.argmin(np.abs(rest.t - (t0 - tb - imp["t"]))))
        r0, v0 = rest.pos[k], rest.vel[k]
        note = (f"fit before the bounce ({len(pre)} detections) + bounce reset map "
                f"(e={RESTITUTION}, horizontal x{TANGENTIAL_KEEP})")
    else:
        return StateEstimate(None, False, "ball just hit or not seen: too few detections to know its velocity", diag)
    if abs(v0[0]) < 1.0:
        return StateEstimate(None, False, "ball barely moving along the court: no rally flight to continue", diag)
    last_hitter = "A" if v0[0] > 0 else "B"
    bounced = int(any(e["type"] == "bounce" and e["i"] > (contacts[-1]["i"] if contacts else -1) for e in events))
    if bounced and (last_ev is not None):
        b_ev = [e for e in events if e["type"] == "bounce"][-1]
        bx, by = ball[b_ev["i"], :2]
        if not court.in_singles_half(bx, by, -SIDE[last_hitter]):
            return StateEstimate(None, False, "observed bounce was out: the point is already over", diag)
    players, pvel = {}, {}
    for k in PLAYERS:
        pp, vv = _player_state(t, obs[k][: c + 1], obs[f"{k}_mask"][: c + 1], t0)
        if pp is None:
            return StateEstimate(None, False, f"Player {k} never detected", diag)
        players[k], pvel[k] = pp, vv
    t_contact = contacts[-1]["t"] if contacts else 0.0
    react = max(0.0, pm.reaction_s - (t0 - t_contact))
    # the hitter recovers toward the middle of the possible replies (same rule as the simulator)
    pred = fly(r0, v0, 2.0, 0.02, params, max_bounces=1)
    by = pred.events[0]["pos"][1] if (pred.events and pred.events[0]["type"] == "bounce" and not bounced) else 0.0
    rec = {last_hitter: np.array([SIDE[last_hitter] * (court.BASELINE_X + pm.recover_depth_m), 0.45 * by])}
    st = RallyState(t0, r0, v0, bounced, last_hitter, players, pvel, react, rec)
    diag.update({"fit_rms_m": rms, "ball_velocity_std_m_s": np.asarray(v_std).tolist(),
                 "last_hitter": last_hitter, "bounces_since_contact": bounced,
                 "receiver_reaction_left_s": react})
    return StateEstimate(st, True, note, diag)
