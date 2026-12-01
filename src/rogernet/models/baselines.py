# ------------------------------------------------------------
# baselines.py — simple guesses every fancy model must beat.
#
# All of them see EXACTLY the same input as the neural models: the noisy,
# gappy prefix (positions + visibility mask + times ≤ t0). None of them
# peeks at future observations. Output: (windows, horizons, coordinate dimensions).
#
#   last_position       "the ball stays where I last saw it"
#   constant_velocity   straight line through the last K detections
#   kalman_gravity      Kalman filter (a classic tracker) with gravity but NO drag;
#                       skips missing frames naturally
#   fitted_ode          fit the start state of a drag+gravity flight to the prefix
#                       (least squares), then fly it forward. Drag constant k is
#                       estimated from TRAINING data (fit_drag_k), not given for free.
#   oracle              TRUE state at t0 + TRUE physics → a pipeline check, not a competitor
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
import torch

from rogernet.data.windows import last_visible
from rogernet.physics import BallParams, acceleration, rk4_rollout

G = np.array([0.0, 0.0, -9.81])


def last_position(w: dict, H: int) -> np.ndarray:
    lv = last_visible(w["prefix_obs"], w["prefix_mask"])
    return np.repeat(lv[:, None, :], H, axis=1)


def _weighted_poly_fit(t: np.ndarray, y: np.ndarray, wts: np.ndarray, deg: int) -> np.ndarray:
    """Per-window weighted least squares y ≈ Σ c_j t^j. t,(W,P) y,(W,P) wts,(W,P) → coeffs (W,deg+1)."""
    X = np.stack([t**j for j in range(deg + 1)], axis=-1)            # (W,P,D)
    Xw = X * wts[..., None]
    A = np.einsum("wpi,wpj->wij", Xw, X) + 1e-9 * np.eye(deg + 1)
    b = np.einsum("wpi,wp->wi", Xw, np.nan_to_num(y))
    return np.linalg.solve(A, b[..., None])[..., 0]


def constant_velocity(w: dict, K: int = 5) -> np.ndarray:
    m = w["prefix_mask"].astype(float)
    rank_from_end = np.cumsum(m[:, ::-1], axis=1)[:, ::-1]           # 1 = most recent visible
    wts = m * (rank_from_end <= K)
    out = []
    for ax in range(w["prefix_obs"].shape[-1]):
        c = _weighted_poly_fit(w["prefix_t"], w["prefix_obs"][..., ax], wts, 1)
        out.append(c[:, :1] + c[:, 1:2] * w["future_t"])
    return np.stack(out, axis=-1)


def kalman_gravity(w: dict, fps: float, q: float = 50.0, r: float = 0.03) -> np.ndarray:
    """Linear Kalman filter, state [pos, vel], white-noise acceleration q (m²/s³), meas. noise r (m)."""
    dt = 1.0 / fps
    W, P, _ = w["prefix_obs"].shape
    H = w["future_t"].shape[1]
    I3 = np.eye(3)
    F = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
    B = np.concatenate([0.5 * dt**2 * G, dt * G])                    # gravity as a known input
    Q = q * np.block([[dt**3 / 3 * I3, dt**2 / 2 * I3], [dt**2 / 2 * I3, dt * I3]])
    Hm = np.hstack([I3, np.zeros((3, 3))])
    R = r**2 * I3
    first = np.argmax(w["prefix_mask"], axis=1)
    x = np.zeros((W, 6))
    x[:, :3] = w["prefix_obs"][np.arange(W), first]
    Pc = np.tile(np.diag([r**2] * 3 + [30.0**2] * 3), (W, 1, 1))  # unknown velocity: very uncertain
    for i in range(P):
        started = i > first
        # predict (only after the filter has started at the first detection)
        xp = x @ F.T + B
        Pp = F @ Pc @ F.T + Q
        x = np.where(started[:, None], xp, x)
        Pc = np.where(started[:, None, None], Pp, Pc)
        # update where this frame was detected (and the filter has started)
        seen = w["prefix_mask"][:, i] & started
        if seen.any():
            z = np.nan_to_num(w["prefix_obs"][:, i])
            S = Hm @ Pc @ Hm.T + R
            K = Pc @ Hm.T @ np.linalg.inv(S)
            innov = z - x[:, :3]
            xu = x + np.einsum("wij,wj->wi", K, innov)
            Pu = (np.eye(6) - K @ Hm) @ Pc
            x = np.where(seen[:, None], xu, x)
            Pc = np.where(seen[:, None, None], Pu, Pc)
    preds = []
    for _ in range(H):
        x = x @ F.T + B
        preds.append(x[:, :3])
    return np.stack(preds, axis=1)


# ---------------------------------------------------------------- fitted ODE (drag + gravity)


def _gravity_poly_init(w: dict) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form start guess at the first prefix time: x,y linear; z linear + known −g t²/2."""
    t = w["prefix_t"] - w["prefix_t"][:, :1]                           # time since prefix start
    m = w["prefix_mask"].astype(float)
    r0, v0 = np.zeros((len(t), 3)), np.zeros((len(t), 3))
    for ax in range(3):
        y = w["prefix_obs"][..., ax] - (0.5 * G[2] * t**2 if ax == 2 else 0.0)
        c = _weighted_poly_fit(t, y, m, 1)
        r0[:, ax], v0[:, ax] = c[:, 0], c[:, 1]
    return r0, v0


def _fit_states(obs: torch.Tensor, mask: torch.Tensor, n_steps: int, dt: float, params: BallParams,
                r0: torch.Tensor, v0: torch.Tensor, log_k: torch.Tensor | None, max_iter: int = 200,
                k_value: float | None = None):
    """Least-squares fit of start states (and optionally a shared, learnable log k) to samples 0..n_steps.

    If log_k is None the drag constant is fixed at k_value (or the true params value if k_value is None).
    """
    r = r0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    variables = [r, v] + ([log_k] if log_k is not None else [])
    k_fixed = torch.tensor(params.k_per_m if k_value is None else k_value, dtype=obs.dtype)
    opt = torch.optim.LBFGS(variables, lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-12, tolerance_change=1e-15, history_size=50)
    m = mask.to(obs.dtype)

    def closure():
        opt.zero_grad()
        k = log_k.exp() if log_k is not None else k_fixed
        pos, _ = rk4_rollout(r, v, dt, n_steps, lambda vv: acceleration(vv, params, k=k), substeps=2)
        res = (pos - torch.nan_to_num(obs)) * m[..., None]
        loss = (res**2).sum() / m.sum().clamp_min(1)
        loss.backward()
        return loss

    opt.step(closure)
    return r.detach(), v.detach()


def fit_drag_k(w_train: dict, fps: float, params: BallParams, n_windows: int = 400, seed: int = 0) -> float:
    """Estimate the drag constant k from TRAINING windows (prefix + noisy future observations)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(w_train["traj_id"]), size=min(n_windows, len(w_train["traj_id"])), replace=False)
    obs = np.concatenate([w_train["prefix_obs"][idx], w_train["future_obs"][idx]], axis=1)
    mask = np.concatenate([w_train["prefix_mask"][idx], w_train["future_mask"][idx]], axis=1)
    sub = {"prefix_obs": obs, "prefix_mask": mask,
           "prefix_t": np.concatenate([w_train["prefix_t"][idx], w_train["future_t"][idx]], axis=1)}
    r0, v0 = _gravity_poly_init(sub)
    log_k = torch.tensor(np.log(0.01), dtype=torch.float64, requires_grad=True)  # start far from truth
    T = obs.shape[1]
    _fit_states(torch.tensor(obs), torch.tensor(mask), T - 1, 1.0 / fps, params,
                torch.tensor(r0), torch.tensor(v0), log_k, max_iter=400)
    return float(log_k.detach().exp())


def fitted_ode(w: dict, fps: float, params: BallParams, k: float, chunk: int = 2048) -> np.ndarray:
    """Fit start state to the prefix with drag constant k, then roll forward to the future times."""
    P = w["prefix_obs"].shape[1]
    H = w["future_t"].shape[1]
    p_k = params  # k is passed explicitly to acceleration()
    out = []
    for s in range(0, len(w["traj_id"]), chunk):
        sl = slice(s, s + chunk)
        sub = {key: w[key][sl] for key in ("prefix_obs", "prefix_mask", "prefix_t")}
        r0, v0 = _gravity_poly_init(sub)
        obs = torch.tensor(sub["prefix_obs"])
        mask = torch.tensor(sub["prefix_mask"])
        kk = torch.tensor(k, dtype=torch.float64)
        r, v = _fit_states(obs, mask, P - 1, 1.0 / fps, p_k, torch.tensor(r0), torch.tensor(v0),
                           None, max_iter=200, k_value=k)
        with torch.no_grad():
            pos, _ = rk4_rollout(r, v, 1.0 / fps, P - 1 + H, lambda vv, kk=kk: acceleration(vv, p_k, k=kk),
                                 substeps=2)
        out.append(pos[:, P:].numpy())
    return np.concatenate(out, axis=0)


def oracle(w: dict, fps: float, params: BallParams) -> np.ndarray:
    """TRUE state at t0 + TRUE physics. Should be ~0 error: checks the evaluation pipeline."""
    s = torch.tensor(w["state_t0"])
    H = w["future_t"].shape[1]
    with torch.no_grad():
        pos, _ = rk4_rollout(s[:, :3], s[:, 3:], 1.0 / fps, H, lambda v: acceleration(v, params), substeps=8)
    return pos[:, 1:].numpy()
