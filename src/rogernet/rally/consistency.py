# ------------------------------------------------------------
# consistency.py — does a predicted rally make physical and tennis sense? FLAG, never repair.
#
# Checks (each returns a list of flags {"check", "t", "detail"}):
#   ball_teleport       the ball moves faster than 80 m/s between samples (no tennis ball does)
#   start_jump          the forecast starts far from the last observation (> 1 m ball, > 0.5 m player)
#   player_speed        a player runs faster than the limit (default 9 m/s ≈ elite sprint + margin)
#   player_accel        a player's speed changes faster than 25 m/s² (default)
#   contact_reach       at a racket contact, the hitter's body centre is more than reach_m away
#   contact_side        a player hits the ball on the opponent's half
#   contact_height      contact height outside the hittable range
#   event_order         contacts not alternating, two bounces before a contact, events after the
#                       point ended, or times going backwards
# The forecast file stores these flags next to the candidate; figures show them.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np

from rogernet.rally.world import SIDE


def check_candidate(t: np.ndarray, ball: np.ndarray, players: dict[str, np.ndarray], events: list[dict], *,
                    last_obs: dict | None = None, reach_m: float = 1.4, max_speed: float = 9.0,
                    max_accel: float = 25.0, contact_z: tuple[float, float] = (0.2, 3.2)) -> list[dict]:
    flags: list[dict] = []
    t = np.asarray(t, float)
    dt = np.diff(t)
    ok = dt > 1e-6
    if ball is not None and len(ball) > 1:
        sp = np.linalg.norm(np.diff(ball, axis=0), axis=1)[ok] / dt[ok]
        for i in np.where(sp > 80.0)[0][:5]:
            flags.append({"check": "ball_teleport", "t": float(t[1:][ok][i]), "detail": f"{sp[i]:.0f} m/s"})
    for k, p in players.items():
        if p is None or len(p) < 3:
            continue
        v = np.diff(p, axis=0)[ok] / dt[ok, None]
        s = np.linalg.norm(v, axis=1)
        for i in np.where(s > max_speed)[0][:3]:
            flags.append({"check": "player_speed", "t": float(t[1:][ok][i]), "detail": f"Player {k} {s[i]:.1f} m/s"})
        a = np.linalg.norm(np.diff(v, axis=0), axis=1) / dt[ok][1:]
        for i in np.where(a > max_accel)[0][:3]:
            flags.append({"check": "player_accel", "t": float(t[1:][ok][i + 1]),
                          "detail": f"Player {k} {a[i]:.0f} m/s²"})
    if last_obs is not None:
        if ball is not None and last_obs.get("ball") is not None and len(ball):
            d = float(np.linalg.norm(ball[0] - last_obs["ball"]))
            if d > 1.0:
                flags.append({"check": "start_jump", "t": float(t[0]), "detail": f"ball {d:.2f} m from last detection"})
        for k in players:
            if last_obs.get(k) is not None and players[k] is not None and len(players[k]):
                d = float(np.linalg.norm(players[k][0] - last_obs[k]))
                if d > 0.5:
                    flags.append({"check": "start_jump", "t": float(t[0]), "detail": f"Player {k} {d:.2f} m"})
    # ---- events
    last_t, last_hitter, bounces, ended = -np.inf, None, 0, False
    for e in sorted(events, key=lambda e: e["t"]):
        if e["t"] < last_t - 1e-9:
            flags.append({"check": "event_order", "t": e["t"], "detail": "time goes backwards"})
        last_t = e["t"]
        if ended and e["type"] in ("contact",):
            flags.append({"check": "event_order", "t": e["t"], "detail": "contact after the point ended"})
        if e["type"] == "bounce":
            bounces += 1
        elif e["type"] == "contact":
            who = e.get("player")
            if last_hitter is not None and who == last_hitter:
                flags.append({"check": "event_order", "t": e["t"], "detail": f"Player {who} hit twice in a row"})
            if last_hitter is not None and bounces > 1:
                flags.append({"check": "event_order", "t": e["t"], "detail": "two bounces before the contact"})
            c = np.asarray(e["pos"], float)
            if who in players and players[who] is not None and len(players[who]):
                i = int(np.argmin(np.abs(t - e["t"])))
                d = float(np.linalg.norm(players[who][i] - c[:2]))
                if d > reach_m:
                    flags.append({"check": "contact_reach", "t": e["t"],
                                  "detail": f"Player {who} body {d:.2f} m from the ball (reach {reach_m} m)"})
            if who in SIDE and SIDE[who] * c[0] < 0:
                flags.append({"check": "contact_side", "t": e["t"], "detail": f"Player {who} hits on the other half"})
            if not (contact_z[0] <= c[2] <= contact_z[1]):
                flags.append({"check": "contact_height", "t": e["t"], "detail": f"z = {c[2]:.2f} m"})
            last_hitter, bounces = who, 0
        elif e["type"] == "point_end":
            ended = True
    return flags
