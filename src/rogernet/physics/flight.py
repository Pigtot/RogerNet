# ------------------------------------------------------------
# flight.py — what pushes on a flying ball.
#
# Tennis first: a hard flat drive slows down noticeably before it lands
# (air resistance), and topspin makes it dip sooner (Magnus effect).
#
# Equations (brief), with u = v − wind (velocity relative to the air):
#   dr/dt = v
#   dv/dt = g − k ‖u‖ u + a_Magnus(u, ω),     k = ρ A Cd / (2 m)
#
#   * gravity g = (0, 0, −9.81) m/s²
#   * drag points exactly opposite to u and grows with speed² → it can only
#     REMOVE mechanical energy (tested in tests/test_physics.py)
#   * Magnus (OFF in Phase 1; documented approximation for later ablations):
#       a_M = (ρ A C_L / (2 m)) ‖u‖² (ω̂ × û),  C_L = 0.6 · S,  S = r‖ω‖/‖u‖ (spin ratio)
#     [Published approx: Cross 2020 via OpenHawk docs]. Topspin → pushes the ball down.
#
# All functions are plain torch ops: batched (..., 3), differentiable, CPU or MPS.
# ------------------------------------------------------------

from __future__ import annotations

import torch

from rogernet.physics.constants import BallParams


def drag_k(params: BallParams) -> float:
    return params.k_per_m


def magnus_acceleration(u: torch.Tensor, omega: torch.Tensor, params: BallParams,
                        cl_per_spin_ratio: float = 0.6) -> torch.Tensor:
    """Lift from spin. u, omega: (..., 3) in m/s and rad/s. Returns m/s²."""
    speed = u.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    spin = omega.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    spin_ratio = params.radius_m * spin / speed
    cl = cl_per_spin_ratio * spin_ratio
    coef = params.air_density_kg_m3 * params.area_m2 * cl / (2 * params.mass_kg)
    direction = torch.cross(omega / spin, u / speed, dim=-1)  # ω̂ × û
    return coef * speed**2 * direction


def acceleration(v: torch.Tensor, params: BallParams, *, k: torch.Tensor | float | None = None,
                 wind: torch.Tensor | None = None, omega: torch.Tensor | None = None) -> torch.Tensor:
    """a(v) for free flight. `k` may be a tensor (e.g. a learnable/per-sample drag constant)."""
    u = v if wind is None else v - wind
    kk = params.k_per_m if k is None else k
    if isinstance(kk, torch.Tensor) and kk.dim() > 0:
        kk = kk.unsqueeze(-1)  # (B,) -> (B, 1) to broadcast over xyz
    a = -kk * u.norm(dim=-1, keepdim=True) * u
    a = a + torch.tensor([0.0, 0.0, -params.gravity_m_s2], dtype=v.dtype, device=v.device)
    if omega is not None:
        a = a + magnus_acceleration(u, omega, params)
    return a
