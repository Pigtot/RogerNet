# ------------------------------------------------------------
# world.py — a SYNTHETIC rally simulator: two players, one ball, real event structure.
#
# Tennis picture: Player A (near half, x < 0) hits; the ball flies and bounces on B's side;
# B reacts, runs to a spot beside the ball and hits back; A recovers toward the middle, then
# runs for B's shot; ... until a ball lands out, hits the net, or cannot be reached in time.
#
# What is simulated (all [Choice] values below, not measured from real tennis):
#   * ball: rogernet.rally.flight (drag + gravity, explicit bounce reset, net stop)
#   * players: points on the ground with a top speed and an acceleration limit; after the
#     opponent's contact they wait a reaction time, then run. Nothing clamps them to the court.
#   * a contact happens only if the receiver's body is within `reach_m` of the ball AND the ball
#     height is in the hitting range; then the ball position stays continuous and only its
#     velocity changes (racket impulse).
#   * shot choice: direction class (cross-court / down-the-line / middle), depth, pace, plus
#     execution noise, so balls can land out or hit the net. Volleys are EXCLUDED in v1
#     (receivers always let the ball bounce once); serves are excluded (rallies start with a
#     rally ball from A's baseline).
#
# The same `continue_rally` loop is used by the PROCEDURAL forecaster (procedural.py), starting
# from an ESTIMATED state instead of the true one.
# ------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from rogernet.physics import BallParams
from rogernet.rally import court
from rogernet.rally.flight import fly, solve_launch

PLAYERS = ("A", "B")
SIDE = {"A": -1, "B": +1}          # A defends x < 0, B defends x > 0
SHOT_CLASSES = ("cross-court", "down-the-line", "middle")


@dataclass(frozen=True)
class PlayerModel:
    max_speed_m_s: float = 6.5      # top running speed
    max_accel_m_s2: float = 14.0    # how fast speed can change
    reaction_s: float = 0.15        # delay after the opponent's contact before moving
    reach_m: float = 1.4            # max horizontal distance ball ↔ body centre at contact
    stance_m: float = 0.75          # body stands this far beside the ball when hitting
    contact_z_m: tuple[float, float] = (0.25, 1.6)   # hittable ball heights (centre)
    plan_margin_s: float = 0.08     # safety margin when deciding whether a ball is reachable
    recover_depth_m: float = 0.8    # recovery spot this far behind the baseline


@dataclass(frozen=True)
class ShotPolicy:
    probs: tuple[float, float, float] = (0.45, 0.25, 0.30)   # cross-court, down-the-line, middle
    depth_m: tuple[float, float] = (6.8, 10.8)                # |x| of the intended bounce
    wide_y_m: tuple[float, float] = (1.8, 3.6)                # |y| for cross-court / down-the-line
    middle_y_m: tuple[float, float] = (-1.2, 1.2)
    speed_m_s: tuple[float, float] = (20.0, 30.0)
    aim_sigma_deg: float = 1.2      # execution noise: direction across the court
    elev_sigma_deg: float = 0.5     # execution noise: launch angle
    speed_sigma_m_s: float = 1.0    # execution noise: pace


@dataclass(frozen=True)
class WorldConfig:
    fps: float = 50.0
    max_contacts: int = 14          # whole simulated rally (incl. the first ball)
    max_time_s: float = 16.0
    tail_s: float = 0.6             # keep sampling after the point ends (ball + players slowing)
    player: PlayerModel = PlayerModel()
    shot: ShotPolicy = ShotPolicy()
    ball: BallParams = BallParams()

    def as_dict(self) -> dict:
        return {"fps": self.fps, "max_contacts": self.max_contacts, "max_time_s": self.max_time_s,
                "tail_s": self.tail_s, "player": asdict(self.player), "shot": asdict(self.shot),
                "ball": self.ball.as_dict()}


@dataclass
class Rally:
    """Dense samples every 1/fps seconds plus a list of events (exact times)."""
    t: np.ndarray                         # (T,)
    ball: np.ndarray                      # (T, 3) metres
    ball_vel: np.ndarray                  # (T, 3) m/s
    players: dict[str, np.ndarray]        # "A"/"B" -> (T, 2) metres on the ground
    player_vel: dict[str, np.ndarray]     # "A"/"B" -> (T, 2) m/s
    events: list[dict] = field(default_factory=list)
    end_reason: str = ""
    winner: str | None = None


# ---------------------------------------------------------------- player kinematics


def travel_time(dist: float, pm: PlayerModel) -> float:
    """Time to run `dist` metres from standing, accelerating and braking at max_accel."""
    v, a = pm.max_speed_m_s, pm.max_accel_m_s2
    return 2 * np.sqrt(dist / a) if dist < v * v / a else dist / v + v / a


def step_player(p: np.ndarray, v: np.ndarray, target: np.ndarray | None, dt: float, pm: PlayerModel):
    """Move one player for dt toward target (None = slow to a stop). Speed/acceleration limited."""
    if target is None:
        desired = np.zeros(2)
    else:
        d = target - p
        dist = float(np.linalg.norm(d))
        speed = min(pm.max_speed_m_s, np.sqrt(2 * pm.max_accel_m_s2 * dist))
        desired = d / dist * speed if dist > 1e-6 else np.zeros(2)
    dv = desired - v
    n = float(np.linalg.norm(dv))
    if n > pm.max_accel_m_s2 * dt:
        dv *= pm.max_accel_m_s2 * dt / n
    v = v + dv
    return p + v * dt, v


# ---------------------------------------------------------------- shot choice


@dataclass
class ShotContext:
    """Everything known at a racket contact (passed to a shot chooser)."""
    t: float
    hitter: str
    contact: np.ndarray                  # (3,) ball centre at contact
    ball_vel_in: np.ndarray              # (3,) incoming ball velocity
    players: dict[str, np.ndarray]       # current ground positions
    player_vel: dict[str, np.ndarray]
    index: int                           # contact number in this rollout (0 = first)


def intended_target(hitter: str, contact_y: float, cls: str, rng: np.random.Generator, sp: ShotPolicy):
    """Intended bounce point (x, y) on the opponent's half for a shot class."""
    side = -SIDE[hitter]                                      # opponent's half
    x = side * rng.uniform(*sp.depth_m)
    s = np.sign(contact_y) if abs(contact_y) > 0.5 else rng.choice([-1.0, 1.0])
    if cls == "cross-court":
        y = -s * rng.uniform(*sp.wide_y_m)
    elif cls == "down-the-line":
        y = s * rng.uniform(*sp.wide_y_m)
    else:
        y = rng.uniform(*sp.middle_y_m)
    return np.array([x, y])


def policy_shot(ctx: ShotContext, rng: np.random.Generator, cfg: WorldConfig, cls: str | None = None,
                noise: bool = True) -> tuple[np.ndarray | None, dict]:
    """The simulator's shot policy → (launch velocity or None, description)."""
    sp = cfg.shot
    cls = cls or SHOT_CLASSES[int(rng.choice(3, p=sp.probs))]
    tgt = intended_target(ctx.hitter, float(ctx.contact[1]), cls, rng, sp)
    speed = rng.uniform(*sp.speed_m_s)
    v0 = None
    for s in (speed, speed - 4, speed - 8, 14.0):              # slow down until a launch exists
        v0 = solve_launch(ctx.contact, tgt, s, cfg.ball)
        if v0 is not None:
            break
    info = {"shot_class": cls, "intended_bounce_xy": tgt.round(3).tolist()}
    if v0 is None:
        return None, info
    if noise:   # execution error: rotate across the court, change angle and pace a little
        sp_ = np.linalg.norm(v0) + rng.normal(0, sp.speed_sigma_m_s)
        az = np.arctan2(v0[1], v0[0]) + np.radians(rng.normal(0, sp.aim_sigma_deg))
        el = np.arcsin(v0[2] / np.linalg.norm(v0)) + np.radians(rng.normal(0, sp.elev_sigma_deg))
        v0 = sp_ * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return v0, info


ShotChooser = Callable[[ShotContext], tuple[np.ndarray | None, dict]]


# ---------------------------------------------------------------- the rally loop


@dataclass
class RallyState:
    """Everything needed to continue a rally from time t."""
    t: float
    ball_pos: np.ndarray
    ball_vel: np.ndarray
    bounces_since_contact: int
    last_hitter: str                      # who hit the ball currently in flight
    players: dict[str, np.ndarray]
    player_vel: dict[str, np.ndarray]
    reaction_left_s: float                # receiver's remaining reaction delay
    recover_to: dict[str, np.ndarray] | None = None


def _plan_intercept(path, st: RallyState, receiver: str, cfg: WorldConfig):
    """Earliest reachable contact sample on the receiver's side after the first bounce.

    Returns (index or None, body target). If nothing is reachable, the body target is the
    best-effort spot (smallest time deficit): the receiver still chases the ball.
    """
    pm = cfg.player
    side = SIDE[receiver]
    bounce_ts = [e["t"] for e in path.events if e["type"] == "bounce"]
    need_bounce = st.bounces_since_contact == 0
    t_first = bounce_ts[0] if (need_bounce and bounce_ts) else (-np.inf if not need_bounce else np.inf)
    lo, hi = pm.contact_z_m
    p0 = st.players[receiver]
    best = (np.inf, None)
    for j in range(1, len(path.t)):
        if path.t[j] <= t_first + 1e-9:
            continue
        if len(bounce_ts) > (1 if need_bounce else 0) and path.t[j] >= bounce_ts[1 if need_bounce else 0]:
            break                                              # second bounce: too late
        b = path.pos[j]
        if side * b[0] <= 0 or not (lo <= b[2] <= hi):
            continue
        off = pm.stance_m if p0[1] >= b[1] else -pm.stance_m    # stand on the side you come from
        body = np.array([b[0] + side * 0.3, b[1] + off])
        need = st.reaction_left_s + travel_time(float(np.linalg.norm(body - p0)), pm) + pm.plan_margin_s
        if need <= path.t[j]:
            return j, body
        if need - path.t[j] < best[0]:
            best = (need - path.t[j], body)
    return None, best[1]


def continue_rally(st: RallyState, cfg: WorldConfig, choose: ShotChooser, *, max_contacts: int,
                   horizon_s: float, record_from: float | None = None) -> Rally:
    """Roll the rally forward from state `st` for at most `max_contacts` NEW contacts / horizon_s.

    Returns dense samples on the 1/fps grid starting at st.t (inclusive) plus events.
    """
    dt = 1.0 / cfg.fps
    pm = cfg.player
    t_stop = st.t + horizon_s
    T, BALL, BV = [st.t], [st.ball_pos.copy()], [st.ball_vel.copy()]
    P = {k: [st.players[k].copy()] for k in PLAYERS}
    PV = {k: [st.player_vel[k].copy()] for k in PLAYERS}
    pos = {k: st.players[k].copy() for k in PLAYERS}
    vel = {k: st.player_vel[k].copy() for k in PLAYERS}
    recover = dict(st.recover_to or {})
    events: list[dict] = []
    r, v, nb, hitter, react = st.ball_pos.copy(), st.ball_vel.copy(), st.bounces_since_contact, \
        st.last_hitter, st.reaction_left_s
    t, contacts, end_reason, winner = st.t, 0, "", None

    def advance(path, j_end: int, targets: dict, react_left: float):
        """Append samples path[1..j_end] while moving players toward their targets."""
        nonlocal t
        for j in range(1, j_end + 1):
            if path.end != "time" and j == len(path.t) - 1 and abs(path.t[j] / dt - round(path.t[j] / dt)) > 1e-6:
                continue           # off-grid end-of-flight sample: the timeline stays on the 1/fps grid
            for k in PLAYERS:
                active = targets.get(k) is not None and (k != targets.get("_receiver") or
                                                         path.t[j] > react_left)
                pos[k], vel[k] = step_player(pos[k], vel[k], targets.get(k) if active else None, dt, pm)
                P[k].append(pos[k].copy())
                PV[k].append(vel[k].copy())
            T.append(t + path.t[j])
            BALL.append(path.pos[j].copy())
            BV.append(path.vel[j].copy())
        t = T[-1]

    while True:
        receiver = "B" if hitter == "A" else "A"
        path = fly(r, v, 3.0, dt, cfg.ball, max_bounces=2 - nb)   # full flight: needed to plan
        # point-ending outcomes of this flight (decided by physics, never forced)
        bounces = [e for e in path.events if e["type"] == "bounce"]
        net = [e for e in path.events if e["type"] == "net"]
        end_ev = None
        if net and (not bounces or net[0]["t"] < bounces[0]["t"]):
            end_ev = {"reason": "net", "t": net[0]["t"], "winner": receiver}
        elif nb == 0 and bounces and not court.in_singles_half(*bounces[0]["pos"][:2], SIDE[receiver]):
            end_ev = {"reason": "out", "t": bounces[0]["t"], "winner": receiver}
        j_hit, body = _plan_intercept(path, RallyState(t, r, v, nb, hitter, pos, vel, react), receiver, cfg)
        if end_ev is not None:
            j_hit = None            # out / net: no contact (the receiver may still move toward it)
        if end_ev is None and j_hit is None:
            bt = [e["t"] for e in bounces]
            t_end = bt[1 - nb] if len(bt) > 1 - nb else path.t[-1]
            end_ev = {"reason": "unreachable", "t": t_end, "winner": hitter}
        if end_ev is None and contacts >= max_contacts:
            end_ev = {"reason": "contact limit", "t": float(path.t[j_hit]), "winner": None, "stop": True}
        targets = {receiver: body, hitter: recover.get(hitter), "_receiver": receiver}
        if end_ev is not None:
            # record events up to the end, keep sampling the ball for a short tail
            stop = end_ev.get("stop", False)
            t_end_abs = t + end_ev["t"]
            in_horizon = t_end_abs <= t_stop + 1e-9
            t_rec = min(end_ev["t"] + (0.0 if stop or not in_horizon else cfg.tail_s), t_stop - t
                        if not in_horizon else np.inf)
            for e in path.events:
                if e["t"] <= t_rec + 1e-9:
                    events.append({**e, "t": t + e["t"]})
            j_last = int(np.searchsorted(path.t, t_rec + 1e-9, side="right")) - 1
            advance(path, max(j_last, 0), targets, react)
            if stop:
                end_reason = "contact limit"
            elif not in_horizon:
                end_reason = "time limit"
            else:
                events.append({"type": "point_end", "t": t_end_abs, "reason": end_ev["reason"],
                               "winner": end_ev["winner"]})
                end_reason, winner = end_ev["reason"], end_ev["winner"]
            break
        if t + path.t[j_hit] > t_stop:                           # horizon reached mid-flight
            j_last = int(np.searchsorted(path.t, t_stop - t, side="right")) - 1
            for e in path.events:
                if e["t"] <= path.t[j_last]:
                    events.append({**e, "t": t + e["t"]})
            advance(path, max(j_last, 0), targets, react)
            end_reason = "time limit"
            break
        for e in path.events:
            if e["t"] < path.t[j_hit]:
                events.append({**e, "t": t + e["t"]})
        advance(path, j_hit, targets, react)
        # ---- racket contact: position continuous, velocity replaced
        c = path.pos[j_hit].copy()
        reach = float(np.linalg.norm(c[:2] - pos[receiver]))
        ctx = ShotContext(t, receiver, c, path.vel[j_hit].copy(), {k: pos[k].copy() for k in PLAYERS},
                          {k: vel[k].copy() for k in PLAYERS}, contacts)
        if reach > pm.reach_m:                                    # arrived late: no contact
            events.append({"type": "point_end", "t": t, "reason": "late", "winner": hitter})
            end_reason, winner = "late", hitter
            break
        v0, info = choose(ctx)
        events.append({"type": "contact", "t": t, "pos": c.tolist(), "player": receiver,
                       "reach_m": round(reach, 3), "vel_in": path.vel[j_hit].tolist(),
                       "vel_out": None if v0 is None else np.asarray(v0).tolist(), **info})
        contacts += 1
        if v0 is None:
            events.append({"type": "point_end", "t": t, "reason": "no feasible shot", "winner": hitter})
            end_reason, winner = "no feasible shot", hitter
            break
        tgt = np.asarray(info.get("intended_bounce_xy", [0.0, 0.0]))
        recover[receiver] = np.array([SIDE[receiver] * (court.BASELINE_X + pm.recover_depth_m),
                                      0.45 * tgt[1]])
        r, v, nb, hitter, react = c, np.asarray(v0, float), 0, receiver, pm.reaction_s
        if t >= t_stop - 1e-9:
            end_reason = "time limit"
            break
    BV[0] = st.ball_vel.copy()
    return Rally(np.array(T), np.array(BALL), np.array(BV), {k: np.array(P[k]) for k in PLAYERS},
                 {k: np.array(PV[k]) for k in PLAYERS}, events, end_reason, winner)


# ---------------------------------------------------------------- whole simulated rallies


def simulate_rally(cfg: WorldConfig, rng: np.random.Generator) -> Rally:
    """One synthetic rally from A's first ball until the point ends (+ a short tail)."""
    pm = cfg.player
    a0 = np.array([-(court.BASELINE_X + 0.5), rng.uniform(-2.0, 2.0)])
    b0 = np.array([court.BASELINE_X + 0.5, rng.uniform(-1.5, 1.5)])
    contact = np.array([a0[0] + 0.3, a0[1] + rng.choice([-1, 1]) * pm.stance_m, rng.uniform(0.7, 1.1)])
    ctx = ShotContext(0.0, "A", contact, np.zeros(3), {"A": a0, "B": b0}, {"A": np.zeros(2), "B": np.zeros(2)}, 0)
    choose = lambda c: policy_shot(c, rng, cfg)  # noqa: E731
    v0, info = choose(ctx)
    while v0 is None:                       # (practically never) resample the first ball
        v0, info = choose(ctx)
    first = {"type": "contact", "t": 0.0, "pos": contact.tolist(), "player": "A", "reach_m":
             round(float(np.linalg.norm(contact[:2] - a0)), 3), "vel_in": [0.0, 0.0, 0.0],
             "vel_out": v0.tolist(), **info}
    rec = {"A": np.array([-(court.BASELINE_X + pm.recover_depth_m), 0.45 * info["intended_bounce_xy"][1]])}
    st = RallyState(0.0, contact, v0, 0, "A", {"A": a0, "B": b0}, {"A": np.zeros(2), "B": np.zeros(2)},
                    pm.reaction_s, rec)
    out = continue_rally(st, cfg, choose, max_contacts=cfg.max_contacts - 1, horizon_s=cfg.max_time_s)
    out.events.insert(0, first)
    return out
