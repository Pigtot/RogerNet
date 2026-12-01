# ------------------------------------------------------------
# integrate.py — step the ball forward in time with RK4.
#
# "Integrating" = turning "how fast things change" (the ODE) into "where
# the ball is later". RK4 (4th-order Runge–Kutta) samples the slope 4 times
# per step and averages them; its error shrinks like dt⁴, so halving the
# step makes the error ~16× smaller (checked in tests).
#
# rk4_rollout returns positions/velocities at every OUTPUT step; `substeps`
# splits each output step into smaller internal steps for accuracy.
# Differentiable (autograd flows through), batched over leading dims.
# ------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable

import torch

AccelFn = Callable[[torch.Tensor], torch.Tensor]


def rk4_step(r: torch.Tensor, v: torch.Tensor, dt: float, accel: AccelFn):
    """One RK4 step for dr/dt = v, dv/dt = accel(v)."""
    a1 = accel(v)
    v2 = v + 0.5 * dt * a1
    a2 = accel(v2)
    v3 = v + 0.5 * dt * a2
    a3 = accel(v3)
    v4 = v + dt * a3
    a4 = accel(v4)
    r_next = r + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
    v_next = v + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
    return r_next, v_next


def rk4_rollout(r0: torch.Tensor, v0: torch.Tensor, dt: float, n_steps: int, accel: AccelFn,
                substeps: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions/velocities at t = 0, dt, …, n_steps·dt. Shapes (..., n_steps+1, 3)."""
    h = dt / substeps
    rs, vs = [r0], [v0]
    r, v = r0, v0
    for _ in range(n_steps):
        for _ in range(substeps):
            r, v = rk4_step(r, v, h, accel)
        rs.append(r)
        vs.append(v)
    return torch.stack(rs, dim=-2), torch.stack(vs, dim=-2)
