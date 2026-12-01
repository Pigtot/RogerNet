# ------------------------------------------------------------
# animate.py — Milestone A: PROCEDURAL stick-figure players + rackets for a SYNTHETIC rally.
#
# What this is: hand-written animation rules (NOT a learned model, NOT measured motion) that turn
# a simulated rally from rogernet.rally.world (ball path, two ground positions, contact events)
# into two articulated 17-joint skeletons holding rackets. Its job is to give the renderer, the
# metrics and the later learned models a complete, physically checkable test scene.
#
# Tennis picture → rules [all Choice, illustrative]:
#   * root (pelvis): the simulator's ground path; height = standing height − athletic knee bend
#     − extra crouch for low contacts.
#   * facing: toward the opponent, turning a little toward the ball.
#   * each racket contact gets a stroke: forehand if the ball is on the dominant-hand side,
#     else backhand. Key moments: unit turn (−0.55 s), backswing top (−0.30 s), racket drop
#     (−0.12 s), CONTACT (0), follow-through (+0.22 s), finish (+0.45 s), back to ready (+0.85 s).
#     Shoulders turn up to 75° (hips half as much); the trunk leans toward low/far balls.
#   * the racket-head centre follows a smooth curve through those keys; at contact the key is the
#     real ball position (strings face the outgoing ball direction). The hand is then placed by
#     two-bone inverse kinematics (IK) from the shoulder; the racket is re-attached FROM the hand,
#     so if the arm cannot reach, the racket misses the ball and the metrics show the miss.
#   * free hand: on the racket throat in the ready position, on the handle for two-handed
#     backhands, pointing at the ball during the forehand turn, catching the racket at the finish.
#   * feet: a step planner keeps each foot PLANTED until the body moves too far from it, then
#     swings it to where the body will be (it may look ahead in the known simulated path: this is
#     offline animation of a finished rally, not a forecast). Legs use IK, so a foot that cannot
#     stay planted slides — and foot sliding is measured, not hidden.
#   * head: looks toward the ball (a Vid2Player3D-style kinematic constraint).
# All bone lengths are exact by construction (IK and fixed-length chains); metrics.py checks it.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from rogernet.rally.world import SIDE, Rally
from rogernet.skeleton.body import J, BodyModel, two_bone_ik, unit, yaw_frame
from rogernet.skeleton.racket import RacketModel, frame_from_6d

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class PlayerStyle:
    handedness: str = "right"            # "right" | "left"
    backhand: str = "one-handed"         # "one-handed" | "two-handed"

    @property
    def dom(self) -> int:
        """Lateral sign of the racket hand in the body frame (left axis): right hand = −1."""
        return -1 if self.handedness == "right" else 1


@dataclass(frozen=True)
class AnimConfig:
    fps: float = 50.0
    styles: dict = field(default_factory=lambda: {
        "A": PlayerStyle("right", "one-handed"), "B": PlayerStyle("left", "two-handed")})
    body: BodyModel = BodyModel()
    racket: RacketModel = RacketModel()
    knee_bend_m: float = 0.08            # pelvis lower than straight-leg standing
    stance_half_w_m: float = 0.20        # feet this far either side of the pelvis
    step_trigger_m: float = 0.22         # a planted foot lifts when it is this far from "home"
    max_turn_deg: float = 75.0           # shoulder turn at the top of the backswing
    max_lean_deg: float = 35.0
    ball_track_gain: float = 0.35        # how much the facing direction turns toward the ball

    def as_dict(self) -> dict:
        d = asdict(self)
        d["styles"] = {k: asdict(v) for k, v in self.styles.items()}
        return d


# Stroke key times (seconds relative to contact) and body-frame shapes [Choice].
# Vectors are (forward, left·s, up) where s = +1 if the ball is on the player's left, −1 right;
# head positions are relative to the pelvis ground point.
KEY_T = {"turn": -0.55, "top": -0.30, "drop": -0.12, "contact": 0.0, "follow": 0.22, "finish": 0.45,
         "ready": 0.85}
TURN = {"turn": 0.85, "top": 1.0, "drop": 0.6, "contact": -0.05, "follow": -0.55, "finish": -0.7, "ready": 0.0}


def _key_shape(name: str, s: int, cz: float):
    """(head centre, shaft dir, string normal) in body coordinates for one stroke key."""
    if name == "turn":
        return (-0.05, 0.70 * s, 1.50), (-0.2, 0.6 * s, 0.75), (0.3, 0.0, -1.0)
    if name == "top":
        return (-0.55, 0.85 * s, 1.35), (-0.6, 0.45 * s, 0.55), (0.2, 0.0, -1.0)
    if name == "drop":
        return (-0.40, 0.95 * s, max(cz - 0.35, 0.25)), (-0.65, 0.55 * s, -0.5), (0.8, 0.0, 0.0)
    if name == "follow":
        return (0.35, -0.20 * s, 1.65), (0.35, -0.5 * s, 0.8), (0.3, -0.8 * s, 0.0)
    if name == "finish":
        return (-0.25, -0.60 * s, 1.45), (-0.6, -0.5 * s, 0.6), (0.0, -0.3 * s, 1.0)
    raise KeyError(name)


def _ready_shape(dom: int):
    return (0.55, 0.05 * dom, 1.20), (0.75, -0.15 * dom, 0.65), (0.0, -dom * 1.0, 0.1)


def _free_hand(name: str, s: int, dom: int, forehand: bool):
    """Free (non-racket) hand target relative to the thorax, body coordinates; None = on racket."""
    if forehand and name in ("turn", "top", "drop"):
        return (0.45, 0.35 * s, 0.0)          # points across toward the ball
    if forehand and name in ("contact", "follow"):
        return (0.20, -0.30 * s, -0.25)       # pulled in to the chest
    if not forehand and name in ("drop", "contact", "follow"):
        return (-0.25, -0.45 * s, -0.20)      # one-handed backhand: arm goes back for balance
    return None


@dataclass
class Stroke:
    player: str
    t: float
    side: int               # +1 ball on the player's left, −1 on the right
    kind: str               # "forehand" | "backhand"
    hands: int              # 1 or 2
    contact: np.ndarray     # ball centre at contact
    vel_out: np.ndarray | None
    lean_rad: float = 0.0
    lean_axis: np.ndarray = field(default_factory=lambda: np.zeros(3))
    crouch_m: float = 0.0

    def as_dict(self) -> dict:
        return {"player": self.player, "t": self.t, "side": "left" if self.side > 0 else "right",
                "kind": self.kind, "hands": self.hands, "contact": self.contact.tolist(),
                "lean_deg": float(np.degrees(self.lean_rad)), "crouch_m": self.crouch_m}


def _bump(t: np.ndarray, tc: float, half_w: float) -> np.ndarray:
    """Smooth 0→1→0 window centred on tc (raised cosine)."""
    x = np.clip((t - tc) / half_w, -1, 1)
    return 0.5 * (1 + np.cos(np.pi * x))


def _rodrigues(axis: np.ndarray, ang: float) -> np.ndarray:
    if abs(ang) < 1e-9 or np.linalg.norm(axis) < 1e-9:
        return np.eye(3)
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average (offline animation only), edges padded."""
    if n <= 1:
        return x
    pad = np.concatenate([np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)])
    ker = np.ones(2 * n + 1) / (2 * n + 1)
    return np.convolve(pad, ker, mode="same")[n:-n]


# ---------------------------------------------------------------- resampling the rally


def resample(rally: Rally, fps: float) -> dict:
    """The simulator's samples on an exact 1/fps grid (its last sample can be off-grid)."""
    t = np.arange(0.0, rally.t[-1] + 1e-9, 1.0 / fps)
    out = {"t": t, "ball": np.stack([np.interp(t, rally.t, rally.ball[:, i]) for i in range(3)], -1)}
    for k in ("A", "B"):
        out[k] = np.stack([np.interp(t, rally.t, rally.players[k][:, i]) for i in range(2)], -1)
        out[k + "_vel"] = np.stack([np.interp(t, rally.t, rally.player_vel[k][:, i]) for i in range(2)], -1)
    return out


# ---------------------------------------------------------------- torso (pelvis → head, shoulders)


class Torso:
    """Per-frame pelvis/torso of one player; shoulders can be queried for any lean/crouch."""

    def __init__(self, t, root_xy, base_yaw, turn, crouch, lean_vec, bm: BodyModel, cfg: AnimConfig, ball):
        self.t, self.bm = t, bm
        self.root_xy, self.base_yaw = root_xy, base_yaw
        self.pelvis_yaw = base_yaw + 0.5 * turn
        self.thorax_yaw = base_yaw + turn
        speed = np.linalg.norm(np.gradient(root_xy, t, axis=0), axis=1)
        self.pelvis_z = bm.pelvis_stand_z - cfg.knee_bend_m - 0.04 * np.clip(speed / 6.0, 0, 1) - crouch
        self.lean_vec = lean_vec
        self.ball = ball

    def at(self, i: int) -> dict[str, np.ndarray]:
        bm = self.bm
        pel = np.array([*self.root_xy[i], self.pelvis_z[i]])
        lv = self.lean_vec[i]
        Rl = _rodrigues(lv, float(np.linalg.norm(lv)))
        Fp, Ft = yaw_frame(self.pelvis_yaw[i]), yaw_frame(self.thorax_yaw[i])
        P = {"pelvis": pel,
             "r_hip": pel - bm.m("hip_half_w") * Fp[:, 1], "l_hip": pel + bm.m("hip_half_w") * Fp[:, 1]}
        P["spine"] = pel + Rl @ (bm.m("spine") * UP)
        P["thorax"] = P["spine"] + Rl @ (bm.m("upper_torso") * UP)
        left_t = Rl @ Ft[:, 1]
        P["l_shoulder"] = P["thorax"] + bm.m("shoulder_half_w") * left_t
        P["r_shoulder"] = P["thorax"] - bm.m("shoulder_half_w") * left_t
        g = self.ball[i] - P["thorax"]
        g[2] = 0.0
        g = unit(g) if np.linalg.norm(g) > 1e-6 else Fp[:, 0]
        neck_dir = unit(Rl @ UP + 0.30 * g)
        P["nose"] = P["thorax"] + bm.m("neck") * neck_dir
        P["head"] = P["nose"] + bm.m("head") * unit(Rl @ UP - 0.20 * g)
        P["_Ft"] = Rl @ Ft
        P["_Fb"] = yaw_frame(self.base_yaw[i])
        return P


def _shoulder_with(torso: Torso, i: int, lean_axis, lean, crouch_extra, side: str) -> np.ndarray:
    """Dominant shoulder position if lean/crouch were applied at frame i (used to choose them)."""
    bm = torso.bm
    pel = np.array([*torso.root_xy[i], torso.pelvis_z[i] - crouch_extra])
    Rl = _rodrigues(lean_axis, lean)
    th = pel + Rl @ ((bm.m("spine") + bm.m("upper_torso")) * UP)
    left_t = Rl @ yaw_frame(torso.thorax_yaw[i])[:, 1]
    return th + (1 if side == "l" else -1) * bm.m("shoulder_half_w") * left_t


# ---------------------------------------------------------------- the main entry point


def animate(rally: Rally, cfg: AnimConfig = AnimConfig()) -> dict:
    """Simulated rally → dict of arrays (joints, rackets, feet, ball) + stroke list. See motion_io."""
    bm, rm = cfg.body, cfg.racket
    S = resample(rally, cfg.fps)
    t, ball = S["t"], S["ball"]
    T = len(t)
    contacts = [e for e in rally.events if e["type"] == "contact"]
    out = {"t": t, "ball": ball, "players": {}, "strokes": []}

    for k in ("A", "B"):
        st = cfg.styles[k]
        dom = st.dom
        dom_s, free_s = ("r", "l") if st.handedness == "right" else ("l", "r")
        root_xy = S[k]
        base0 = 0.0 if SIDE[k] < 0 else np.pi
        d = ball[:, :2] - root_xy
        rel = np.angle(np.exp(1j * (np.arctan2(d[:, 1], d[:, 0]) - base0)))
        base_yaw = base0 + np.clip(cfg.ball_track_gain * rel, -0.5, 0.5)
        base_yaw = _smooth(base_yaw, int(0.1 * cfg.fps))

        # ---- strokes of this player
        strokes = []
        for e in contacts:
            if e["player"] != k:
                continue
            tc = float(e["t"])
            i = int(np.clip(round(tc * cfg.fps), 0, T - 1))
            c = np.asarray(e["pos"], float)
            lat = float(np.dot(c[:2] - root_xy[i], yaw_frame(base_yaw[i])[:2, 1]))
            s = 1 if lat > 0 else -1
            fh = s == dom
            hands = 2 if (not fh and st.backhand == "two-handed") else 1
            strokes.append(Stroke(k, tc, s, "forehand" if fh else "backhand", hands, c,
                                  None if e.get("vel_out") is None else np.asarray(e["vel_out"], float)))

        # ---- shoulder turn (yaw offset) over time: keys per stroke, linear between, smoothed
        turn_t, turn_v = [t[0] - 1.0], [0.0]
        for sk in strokes:
            for name, rt in KEY_T.items():
                turn_t.append(sk.t + rt)
                turn_v.append(TURN[name] * np.radians(cfg.max_turn_deg) * sk.side * (1.15 if sk.kind == "backhand" else 1))
        turn_t.append(t[-1] + 1.0)
        turn_v.append(0.0)
        order = np.argsort(turn_t, kind="stable")
        turn = _smooth(np.interp(t, np.asarray(turn_t)[order], np.asarray(turn_v)[order]), int(0.04 * cfg.fps))

        torso = Torso(t, root_xy, base_yaw, turn, np.zeros(T), np.zeros((T, 3)), bm, cfg, ball)

        # ---- crouch + lean chosen per stroke so the racket can reach the ball (declared search)
        crouch = np.zeros(T)
        lean_vec = np.zeros((T, 3))
        for sk in strokes:
            i = int(np.clip(round(sk.t * cfg.fps), 0, T - 1))
            sk.crouch_m = float(np.clip((0.95 - sk.contact[2]) * 0.45, 0.0, 0.28))
            to_ball = sk.contact[:2] - root_xy[i]
            axis = np.cross(UP, unit(np.array([*to_ball, 0.0]))) if np.linalg.norm(to_ball) > 1e-6 else np.zeros(3)
            best = (np.inf, 0.0)
            for lean in np.radians(np.arange(0.0, cfg.max_lean_deg + 1e-6, 2.5)):
                sh = _shoulder_with(torso, i, axis, lean, sk.crouch_m, dom_s)
                need = np.linalg.norm(sk.contact - sh) - rm.head_centre_m - 0.97 * bm.arm_len
                if need <= 0:
                    best = (0.0, lean)
                    break
                if need < best[0]:
                    best = (need, lean)
            sk.lean_rad, sk.lean_axis = float(best[1]), axis
            w = _bump(t, sk.t, 0.40)
            crouch += sk.crouch_m * w
            lean_vec += np.outer(w * sk.lean_rad, axis)
        torso = Torso(t, root_xy, base_yaw, turn, crouch, lean_vec, bm, cfg, ball)
        frames = [torso.at(i) for i in range(T)]

        # ---- racket keyframes (world) → smooth head-centre path + orientation
        keys = []          # (time, head centre, shaft, normal, on-racket weight, two-hand weight, free target or None)

        def body_key(tk, shape, ft=None, w_on=1.0, w_two=0.0, frame_i=None):
            j = int(np.clip(round(tk * cfg.fps), 0, T - 1)) if frame_i is None else frame_i
            Fb = frames[j]["_Fb"]
            base = np.array([*root_xy[j], 0.0])
            h, a, n = (np.asarray(v, float) for v in shape)
            keys.append((tk, base + Fb @ h, Fb @ unit(a), Fb @ unit(n), w_on, w_two,
                         None if ft is None else np.asarray(ft, float)))

        body_key(t[0] - 0.5, _ready_shape(dom), frame_i=0)
        for si, sk in enumerate(strokes):
            prev_end = strokes[si - 1].t + KEY_T["ready"] if si else -np.inf
            nxt = strokes[si + 1].t + KEY_T["turn"] if si + 1 < len(strokes) else np.inf
            two = 1.0 if sk.hands == 2 else 0.0
            fh = sk.kind == "forehand"
            for name, rt in KEY_T.items():
                tk = sk.t + rt
                if tk <= prev_end + 0.05 or (name == "ready" and tk >= nxt - 0.05):
                    continue
                if name == "ready":
                    body_key(tk, _ready_shape(dom))
                    continue
                ft = None if sk.hands == 2 else _free_hand(name, sk.side, dom, fh)
                w_on = 1.0 if ft is None else 0.0
                if name == "contact":
                    j = int(np.clip(round(sk.t * cfg.fps), 0, T - 1))
                    sh = frames[j][f"{dom_s}_shoulder"]
                    a = unit(sk.contact - sh)
                    a[2] = np.clip(a[2], -0.6, 0.3)
                    a = unit(a)
                    vo = sk.vel_out if sk.vel_out is not None else frames[j]["_Fb"][:, 0]
                    n = unit(vo - np.dot(vo, a) * a)
                    h = sk.contact - 0.0335 * n           # strings touch the ball's back surface
                    keys.append((tk, h, a, n, w_on, two,
                                 None if ft is None else np.asarray(ft, float)))
                    continue
                body_key(tk, _key_shape(name, sk.side, float(sk.contact[2])), ft, w_on, two)
        if not strokes or strokes[-1].t + KEY_T["ready"] < t[-1]:
            body_key(t[-1] + 0.5, _ready_shape(dom), frame_i=T - 1)
        keys.sort(key=lambda x: x[0])
        kt = np.array([x[0] for x in keys])
        keep = np.concatenate([[True], np.diff(kt) > 1e-3])
        keys = [x for x, m in zip(keys, keep, strict=True) if m]
        kt = np.array([x[0] for x in keys])
        if len(keys) == 1:
            keys.append((kt[0] + 1e3, *keys[0][1:]))
            kt = np.array([x[0] for x in keys])
        H = PchipInterpolator(kt, np.stack([x[1] for x in keys]), axis=0, extrapolate=True)(t)
        A = PchipInterpolator(kt, np.stack([x[2] for x in keys]), axis=0, extrapolate=True)(t)
        N = PchipInterpolator(kt, np.stack([x[3] for x in keys]), axis=0, extrapolate=True)(t)
        w_on = np.clip(np.interp(t, kt, [x[4] for x in keys]), 0, 1)
        w_two = np.clip(np.interp(t, kt, [x[5] for x in keys]), 0, 1)
        # free-hand target (thorax-relative, body coords): None keys mean "on racket" → hold last
        fts, last = [], np.array([0.25, 0.0, -0.2])
        for x in keys:
            last = x[6] if x[6] is not None else last
            fts.append(last)
        FT = np.stack([np.interp(t, kt, np.stack(fts)[:, c]) for c in range(3)], -1)

        # ---- arms (IK), racket attached to the actual hand
        R = frame_from_6d(A, N)                                   # (T, 3, 3) columns a, n, b
        joints = np.zeros((T, 17, 3))
        butt = np.zeros((T, 3))
        reach_short = np.zeros(T)
        grip2_err = np.full(T, np.nan)
        for i in range(T):
            P = frames[i]
            a = R[i, :, 0]
            w_tgt = H[i] - rm.head_centre_m * a
            out_dir = P["_Ft"][:, 1] * dom
            pole = unit(-UP + 0.6 * out_dir - 0.2 * P["_Ft"][:, 0])
            el, wr, short = two_bone_ik(P[f"{dom_s}_shoulder"], w_tgt, bm.m("upper_arm"), bm.m("forearm"), pole)
            P[f"{dom_s}_elbow"], P[f"{dom_s}_wrist"] = el, wr
            reach_short[i] = short
            butt[i] = wr
            on_pt = wr + (rm.grip2_m * w_two[i] + rm.throat_m * (1 - w_two[i])) * a
            free_pt = P["thorax"] + P["_Fb"] @ FT[i]
            tgt = w_on[i] * on_pt + (1 - w_on[i]) * free_pt
            pole2 = unit(-UP - 0.6 * out_dir - 0.2 * P["_Ft"][:, 0])
            el2, wr2, _ = two_bone_ik(P[f"{free_s}_shoulder"], tgt, bm.m("upper_arm"), bm.m("forearm"), pole2)
            P[f"{free_s}_elbow"], P[f"{free_s}_wrist"] = el2, wr2
            if w_on[i] > 0.99:
                grip2_err[i] = float(np.linalg.norm(wr2 - on_pt))
            for name in ("pelvis", "r_hip", "l_hip", "spine", "thorax", "nose", "head", "l_shoulder",
                         "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"):
                joints[i, J[name]] = P[name]
        head_c = butt + rm.head_centre_m * R[:, :, 0]

        # ---- feet: step planner + leg IK
        feet, planted = _feet(t, root_xy, torso.pelvis_yaw, cfg)
        for i in range(T):
            Fp = yaw_frame(torso.pelvis_yaw[i])
            for side_name, fi in (("r", 0), ("l", 1)):
                hip = joints[i, J[f"{side_name}_hip"]]
                kn, an, _ = two_bone_ik(hip, feet[i, fi], bm.m("thigh"), bm.m("shank"), unit(Fp[:, 0] + 0.1 * UP))
                joints[i, J[f"{side_name}_knee"]], joints[i, J[f"{side_name}_ankle"]] = kn, an

        out["players"][k] = {
            "joints": joints, "root": joints[:, J["pelvis"]].copy(), "pelvis_yaw": torso.pelvis_yaw,
            "thorax_yaw": torso.thorax_yaw, "racket_butt": butt, "racket_R": R, "racket_head": head_c,
            "racket_head_key": H, "foot_target": feet, "foot_planted": planted, "reach_shortfall": reach_short,
            "grip2_error": grip2_err, "two_hand_weight": w_two, "style": asdict(st)}
        out["strokes"] += [sk.as_dict() for sk in strokes]
    out["strokes"].sort(key=lambda s: s["t"])
    return out


def _feet(t: np.ndarray, root_xy: np.ndarray, yaw: np.ndarray, cfg: AnimConfig) -> tuple[np.ndarray, np.ndarray]:
    """Ankle targets (T, 2, 3) for right/left foot and planted flags (T, 2)."""
    bm = cfg.body
    T = len(t)
    vel = np.gradient(root_xy, t, axis=0)

    def home(i: int, fi: int) -> np.ndarray:
        i = int(np.clip(i, 0, T - 1))
        lat = (-1 if fi == 0 else 1) * cfg.stance_half_w_m
        return root_xy[i] + yaw_frame(yaw[i])[:2, 1] * lat

    pos = np.stack([home(0, 0), home(0, 1)])
    swing = [None, None]                        # (start i, end i, from xy, to xy)
    out = np.zeros((T, 2, 3))
    planted = np.zeros((T, 2), bool)
    dt = t[1] - t[0] if T > 1 else 0.02
    for i in range(T):
        for fi in (0, 1):
            sw = swing[fi]
            if sw is not None and i >= sw[1]:
                pos[fi] = sw[3]
                swing[fi] = None
        errs = [np.linalg.norm(pos[fi] - home(i, fi)) if swing[fi] is None else -1.0 for fi in (0, 1)]
        fi = int(np.argmax(errs))
        other_planted = swing[1 - fi] is None
        if errs[fi] > cfg.step_trigger_m and (other_planted or errs[fi] > 2 * cfg.step_trigger_m):
            sp = float(np.linalg.norm(vel[i]))
            dur = float(np.clip(0.30 - 0.022 * sp, 0.14, 0.30))
            n = max(2, int(round(dur / dt)))
            land = home(i + n, fi) + vel[min(i + n, T - 1)] * dur * 0.5
            swing[fi] = (i, i + n, pos[fi].copy(), land)
        for fj in (0, 1):
            sw = swing[fj]
            if sw is None:
                out[i, fj] = [*pos[fj], bm.m("ankle_h")]
                planted[i, fj] = True
            else:
                u = (i - sw[0]) / (sw[1] - sw[0])
                e = u * u * (3 - 2 * u)
                xy = sw[2] + (sw[3] - sw[2]) * e
                out[i, fj] = [*xy, bm.m("ankle_h") + 0.10 * np.sin(np.pi * u)]
    return out, planted
