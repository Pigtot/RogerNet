# ------------------------------------------------------------
# flight.py — piecewise ball flight between racket contacts.
#
# Tennis picture: after a hit the ball flies (gravity + air drag), may hit the net, bounces on
# the court (a sudden change of velocity), flies again, ... until a player hits it or the point ends.
#
# Model ("hybrid automaton": smooth flight modes joined by instant resets):
#   free flight   dr/dt = v,  dv/dt = g − k‖v‖v     (same equation and BallParams as
#                 rogernet.physics; spin = 0, wind = 0). RK4 in NumPy float64 because the
#                 simulator steps thousands of single rallies; tests check it matches
#                 rogernet.physics.rk4_rollout to 1e-9 m.
#   bounce        the ball is a SPHERE: impact when its centre reaches z = radius. Reset map
#                 v_z → −e·v_z (e = 0.75, from the ITF drop test: 254 cm → ~141 cm rebound),
#                 horizontal velocity × 0.65 (simple tangential damping; real friction also
#                 changes spin, which we do not model) [Choice/approximation].
#   net           if the centre crosses x = 0 lower than net height + radius, the flight STOPS
#                 there (net-cord dynamics are not modelled; recorded as a "net" event).
# The smooth flight equation is never applied across a bounce: each substep that contains an
# impact is split at the impact time.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rogernet.physics import BallParams
from rogernet.rally.court import net_height

RESTITUTION = 0.75
TANGENTIAL_KEEP = 0.65


def accel(v: np.ndarray, k: float, g: float) -> np.ndarray:
    """a(v) = g − k‖v‖v for (..., 3) velocities (m/s → m/s²)."""
    a = -k * np.linalg.norm(v, axis=-1, keepdims=True) * v
    a[..., 2] -= g
    return a


def rk4(r: np.ndarray, v: np.ndarray, h: float, k: float, g: float) -> tuple[np.ndarray, np.ndarray]:
    a1 = accel(v, k, g)
    v2 = v + 0.5 * h * a1
    a2 = accel(v2, k, g)
    v3 = v + 0.5 * h * a2
    a3 = accel(v3, k, g)
    v4 = v + h * a3
    a4 = accel(v4, k, g)
    return r + h / 6.0 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)


@dataclass
class FlightPath:
    """Ball samples every dt from t = 0 (the launch / current state) plus events in between."""
    t: np.ndarray                      # (M,) seconds since launch
    pos: np.ndarray                    # (M, 3) metres
    vel: np.ndarray                    # (M, 3) m/s
    events: list[dict] = field(default_factory=list)   # {"type": "bounce"|"net", "t", "pos", ...}
    end: str = "time"                  # why sampling stopped: "time" | "bounces" | "net"


def fly(r0, v0, t_max: float, dt: float, params: BallParams = BallParams(), *, max_bounces: int = 2,
        substeps: int = 4) -> FlightPath:
    """Fly one ball from (r0, v0) until `max_bounces` bounces, a net stop, or t_max."""
    k, g, R = params.k_per_m, params.gravity_m_s2, params.radius_m
    r, v = np.asarray(r0, float).copy(), np.asarray(v0, float).copy()
    h = dt / substeps
    ts, ps, vs, events = [0.0], [r.copy()], [v.copy()], []
    n_b, t, end = 0, 0.0, "time"
    n_out = int(round(t_max / dt))
    for i in range(1, n_out + 1):
        for _ in range(substeps):
            rn, vn = rk4(r, v, h, k, g)
            if r[0] * rn[0] < 0 or (rn[0] == 0.0 and r[0] != 0.0):      # crossed the net plane
                f = r[0] / (r[0] - rn[0])
                cross = r + f * (rn - r)
                if cross[2] - R < net_height(cross[1]):
                    events.append({"type": "net", "t": t + f * h, "pos": cross.tolist()})
                    r, v, end = cross, np.zeros(3), "net"
                    break
            if rn[2] < R and vn[2] < 0:                               # centre reached z = radius
                f = (r[2] - R) / (r[2] - rn[2])
                rr, vv = rk4(r, v, f * h, k, g)                       # fly exactly to the impact
                rr[2] = R
                v_out = np.array([TANGENTIAL_KEEP * vv[0], TANGENTIAL_KEEP * vv[1], -RESTITUTION * vv[2]])
                n_b += 1
                events.append({"type": "bounce", "t": t + f * h, "pos": rr.tolist(),
                               "vel_in": vv.tolist(), "vel_out": v_out.tolist()})
                if n_b >= max_bounces:
                    r, v, end = rr, v_out, "bounces"
                    break
                rn, vn = rk4(rr, v_out, (1 - f) * h, k, g)            # the rest of the substep
            r, v = rn, vn
            t += h
        if end != "time":
            # last sample = where the ball is when sampling stops (exact event time, not on the grid)
            ts.append(events[-1]["t"])
            ps.append(r.copy())
            vs.append(v.copy())
            break
        t = i * dt  # re-anchor to the grid (avoids float drift)
        ts.append(t)
        ps.append(r.copy())
        vs.append(v.copy())
    return FlightPath(np.array(ts), np.array(ps), np.array(vs), events, end)


def first_landing(r0: np.ndarray, v0: np.ndarray, params: BallParams = BallParams(), h: float = 0.005,
                  t_max: float = 4.0) -> dict[str, np.ndarray]:
    """Batched: where does each launch (N, 3) first reach the ground, and does it clear the net?

    Returns landing xy (N, 2), landing time (N,), net clearance (N,) = height of the centre above
    (net + radius) when crossing x = 0 (+inf if it never crosses before landing).
    """
    k, g, R = params.k_per_m, params.gravity_m_s2, params.radius_m
    r, v = np.array(r0, float), np.array(v0, float)
    N = len(r)
    land_xy = np.full((N, 2), np.nan)
    land_t = np.full(N, np.nan)
    clearance = np.full(N, np.inf)
    alive = np.ones(N, bool)
    t = 0.0
    for _ in range(int(t_max / h)):
        rn, vn = rk4(r, v, h, k, g)
        crossed = alive & (r[:, 0] * rn[:, 0] < 0)
        if crossed.any():
            f = r[crossed, 0] / (r[crossed, 0] - rn[crossed, 0])
            c = r[crossed] + f[:, None] * (rn[crossed] - r[crossed])
            clearance[crossed] = c[:, 2] - R - net_height(c[:, 1])
        landed = alive & (rn[:, 2] < R) & (vn[:, 2] < 0)
        if landed.any():
            f = (r[landed, 2] - R) / (r[landed, 2] - rn[landed, 2])
            land_xy[landed] = r[landed, :2] + f[:, None] * (rn[landed, :2] - r[landed, :2])
            land_t[landed] = t + f * h
            alive &= ~landed
        r, v = rn, vn
        t += h
        if not alive.any():
            break
    return {"xy": land_xy, "t": land_t, "net_clearance": clearance}


def solve_launch(contact: np.ndarray, target_xy: np.ndarray, speed: float, params: BallParams = BallParams(),
                 min_clearance: float = 0.15) -> np.ndarray | None:
    """Launch velocity (3,) with `speed` that lands at target_xy and clears the net by min_clearance.

    No spin and no wind → the flight stays in the vertical plane through the target, so the
    direction across the court is exact and only the elevation angle is solved (batched grid +
    linear interpolation). Returns None if no elevation works at this speed.
    """
    d = np.asarray(target_xy, float) - contact[:2]
    dist = float(np.linalg.norm(d))
    u = d / max(dist, 1e-9)
    el = np.radians(np.arange(-12.0, 40.0, 0.25))
    v0 = np.stack([speed * np.cos(el) * u[0], speed * np.cos(el) * u[1], speed * np.sin(el)], axis=1)
    land = first_landing(np.repeat(contact[None], len(el), 0), v0, params)
    reach = np.einsum("ij,j->i", land["xy"] - contact[:2], u)
    ok = (land["net_clearance"] >= min_clearance) & np.isfinite(reach)
    for i in range(len(el) - 1):   # first bracket (lowest elevation) where reach crosses dist
        if ok[i] and ok[i + 1] and reach[i] <= dist <= reach[i + 1]:
            f = (dist - reach[i]) / max(reach[i + 1] - reach[i], 1e-9)
            e = el[i] + f * (el[i + 1] - el[i])
            return np.array([speed * np.cos(e) * u[0], speed * np.cos(e) * u[1], speed * np.sin(e)])
    return None
