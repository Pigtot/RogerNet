# ------------------------------------------------------------
# two_knob.py — "two knobs" physics-informed regression (a teaching experiment).
#
# Tennis setup: we know where the ball left the racket and the DIRECTION it
# went (say, from a good camera), but not how FAST it was hit or how much the
# air slows it (drag coefficient Cd). We watch a short noisy piece of the
# flight and turn the two knobs until the simulated flight matches.
#
#   knob 1: launch speed s (m/s)        knob 2: drag coefficient Cd (no unit)
#   model : RK4 flight with gravity + quadratic drag, start point + direction known
#   loss  : mean squared distance (m²) between simulated and observed positions
#
# We map the loss for every knob setting (the "loss surface"), then follow
# gradient descent downhill from a deliberately bad start and record its path.
# Repeating with a SHORT and a LONG observed piece shows identifiability:
# from a short piece, "a bit faster with more drag" and "a bit slower with less
# drag" look almost the same → a long flat valley; more data sharpens it.
#
# Label: physics-informed regression. Not a neural network, transformer or PINN.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from rogernet.physics import BallParams, acceleration, rk4_rollout


@dataclass(frozen=True)
class TwoKnobConfig:
    seed: int = 20261201
    fps: float = 50.0
    r0: tuple[float, float, float] = (-11.0, 0.5, 1.0)   # contact point (m), known
    elevation_deg: float = 8.0                           # launch direction, known
    azimuth_deg: float = 3.0
    true_speed: float = 28.0                             # hidden truth (m/s)
    true_cd: float = 0.55                                # hidden truth
    noise_m: float = 0.03                                # sensor noise σ (m)
    prefixes_s: tuple[float, ...] = (0.16, 0.48)         # short vs long observed piece
    future_s: float = 0.40                               # evaluate the forecast this far past the piece
    start: tuple[float, float] = (21.0, 1.25)            # deliberately bad start (s, Cd)
    steps: int = 3000
    grid_speed: tuple[float, float, int] = (19.0, 36.0, 121)
    grid_cd: tuple[float, float, int] = (0.0, 1.4, 121)


def _direction(cfg: TwoKnobConfig) -> torch.Tensor:
    el, az = math.radians(cfg.elevation_deg), math.radians(cfg.azimuth_deg)
    return torch.tensor([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
                        dtype=torch.float64)


def _flight(speed: torch.Tensor, cd: torch.Tensor, n_steps: int, cfg: TwoKnobConfig,
            params: BallParams) -> torch.Tensor:
    """Positions (..., n_steps+1, 3) for batched speed/cd tensors of identical shape."""
    k = params.air_density_kg_m3 * params.area_m2 * cd / (2 * params.mass_kg)
    r0 = torch.tensor(cfg.r0, dtype=torch.float64).expand(*speed.shape, 3)
    v0 = speed[..., None] * _direction(cfg)
    pos, _ = rk4_rollout(r0, v0, 1.0 / cfg.fps, n_steps, lambda v: acceleration(v, params, k=k), substeps=4)
    return pos


def run(out_dir: Path, cfg: TwoKnobConfig | None = None, params: BallParams | None = None) -> dict:
    cfg = cfg or TwoKnobConfig()
    params = params or BallParams()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    n_future = round(cfg.future_s * cfg.fps)
    n_max = round(max(cfg.prefixes_s) * cfg.fps)
    truth = _flight(torch.tensor(cfg.true_speed, dtype=torch.float64),
                    torch.tensor(cfg.true_cd, dtype=torch.float64), n_max + n_future, cfg, params)
    noisy = truth + torch.tensor(rng.normal(0, cfg.noise_m, size=truth.shape))
    t = np.arange(truth.shape[0]) / cfg.fps

    # --- observations (one noisy flight; the evaluation part uses the CLEAN truth) ---
    with open(out_dir / "observations.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "x_true", "y_true", "z_true", "x_obs", "y_obs", "z_obs"])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.4f}", *(f"{v:.5f}" for v in truth[i].tolist()),
                        *(f"{v:.5f}" for v in noisy[i].tolist())])

    gs = np.linspace(*cfg.grid_speed[:2], cfg.grid_speed[2])
    gc = np.linspace(*cfg.grid_cd[:2], cfg.grid_cd[2])
    S, C = np.meshgrid(gs, gc, indexing="xy")  # rows = Cd, cols = speed
    summary = {"config": asdict(cfg), "label": "physics-informed regression (NOT a neural network/PINN)",
               "loss_unit": "m^2", "prefixes": {}}
    surf_rows, path_rows = [], []
    for pre in cfg.prefixes_s:
        n_obs = round(pre * cfg.fps)  # samples 0..n_obs observed (n_obs+1 points)
        obs = noisy[: n_obs + 1]

        def loss_fn(speed, cd, obs=obs, n_obs=n_obs):
            pos = _flight(speed, cd, n_obs, cfg, params)
            return ((pos - obs) ** 2).sum(-1).mean(-1)

        # --- full loss surface on the grid (one batched simulation) ---
        with torch.no_grad():
            L = loss_fn(torch.tensor(S), torch.tensor(C)).numpy()
        for i in range(L.shape[0]):
            for j in range(L.shape[1]):
                surf_rows.append([pre, f"{S[i, j]:.4f}", f"{C[i, j]:.4f}", f"{L[i, j]:.8g}"])

        # --- gradient descent on dimensionless knobs q = (s / 10 m/s, Cd) ---
        def loss_q(q):
            return loss_fn(q[0] * 10.0, q[1])

        # step size from the curvature at the best fit of the OBSERVED data only
        q_best = torch.tensor([cfg.start[0] / 10.0, cfg.start[1]], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([q_best], lr=1, max_iter=500, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-14, tolerance_change=1e-16)

        def closure(opt=opt, q_best=q_best, loss_q=loss_q):
            opt.zero_grad()
            v = loss_q(q_best)
            v.backward()
            return v

        opt.step(closure)
        hess = torch.autograd.functional.hessian(loss_q, q_best.detach())
        lam_max = float(torch.linalg.eigvalsh(hess).max())
        lam_min = float(torch.linalg.eigvalsh(hess).min())
        lr = 0.9 / lam_max
        q = torch.tensor([cfg.start[0] / 10.0, cfg.start[1]], dtype=torch.float64, requires_grad=True)
        for step in range(cfg.steps + 1):
            lv = loss_q(q)
            (g,) = torch.autograd.grad(lv, q)
            qd, lvd = q.detach(), lv.detach()
            path_rows.append([pre, step, f"{float(qd[0]) * 10:.6f}", f"{float(qd[1]):.6f}", f"{float(lvd):.8g}",
                              f"{float(g[0]):.6g}", f"{float(g[1]):.6g}"])
            with torch.no_grad():
                q -= lr * g
        s_fit, cd_fit = float(q.detach()[0]) * 10, float(q.detach()[1])

        # --- forecast the next future_s seconds from the fitted knobs, compare to CLEAN truth ---
        with torch.no_grad():
            pos_fit = _flight(torch.tensor(s_fit, dtype=torch.float64), torch.tensor(cd_fit, dtype=torch.float64),
                              n_obs + n_future, cfg, params)
        fut = slice(n_obs + 1, n_obs + n_future + 1)
        err = (pos_fit[fut] - truth[fut]).norm(dim=-1).numpy()
        np.savetxt(out_dir / f"forecast_prefix{pre:.2f}.csv",
                   np.column_stack([t[: n_obs + n_future + 1], pos_fit.numpy()]), delimiter=",",
                   header="t_s,x_fit,y_fit,z_fit", comments="")
        summary["prefixes"][f"{pre:.2f}"] = {
            "observed_points": n_obs + 1, "fitted_speed": s_fit, "fitted_cd": cd_fit,
            "lbfgs_speed": float(q_best.detach()[0]) * 10, "lbfgs_cd": float(q_best.detach()[1]),
            "hessian_eigen_min_max": [lam_min, lam_max],
            "condition_number": lam_max / max(lam_min, 1e-30),
            "learning_rate": lr, "final_loss_m2": float(lv.detach()),
            "future_rmse_m": float(np.sqrt((err**2).mean())), "future_error_at_end_m": float(err[-1]),
        }
    with open(out_dir / "loss_surface.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prefix_s", "speed_m_s", "cd", "loss_m2"])
        w.writerows(surf_rows)
    with open(out_dir / "optimizer_path.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prefix_s", "step", "speed_m_s", "cd", "loss_m2", "grad_q_speed", "grad_q_cd"])
        w.writerows(path_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
