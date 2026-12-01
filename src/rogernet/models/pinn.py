# ------------------------------------------------------------
# pinn.py — a conditional physics-informed neural network (PINN), comparison #3 in the brief.
#
# Tennis picture: the network watches 0.4 s of the ball, writes a short "summary note" c
# about this particular shot, and then becomes a smooth formula f(c, t) that answers
# "where is the ball, and how fast is it moving, at ANY time t?". The physics loss checks
# that formula against Newton's law for a flying ball (gravity + air drag).
#
# Pieces:
#   context  c = transformer encoder of the observed prefix (same encoder as the plain
#               transformer, so the comparison isolates the head + physics loss)
#   head     f(c, τ) -> (r̂, v̂): a tanh MLP (smooth, so time derivatives exist everywhere)
#   τ        normalised time: τ = t / T, with t in seconds after t0 and T = forecast horizon
#
# Units and the chain rule (written out once, used everywhere below):
#   r = anchor + s ⊙ r̂          s = per-axis target scale (m, from TRAINING data only)
#   v = (s / T) ⊙ v̂             so one unit of v̂ moves one unit of r̂ per unit of τ
#   t = T τ  →  d/dt = (1/T) d/dτ
#   dr/dt − v      = (s/T)  ⊙ (dr̂/dτ − v̂)                 = (s/T)  ⊙ res_r
#   dv/dt − a(v)   = (s/T²) ⊙ (dv̂/dτ − a(v) T²/s)          = (s/T²) ⊙ res_v
#   a(v) = g − k‖v‖v (gravity + quadratic drag, no wind/spin; k fitted on TRAINING windows)
# The loss uses the dimensionless res_r, res_v; figures convert back to m/s and m/s².
#
# The context c is computed ONCE per window and does not depend on τ, so d/dτ holds c fixed
# (the brief's requirement). We get d/dτ by FORWARD-MODE propagation through the MLP by hand
# (each layer carries its value and its τ-derivative). That uses only ordinary ops, so it runs
# on MPS without double-backward, and the parameter gradients flow through the derivatives.
# tests/test_pinn.py checks it against autograd in float64 on the CPU.
#
# Scope: FREE FLIGHT only. Synthetic windows never contain a bounce or racket hit (flights
# stop when the ball touches the ground), so the smooth flight residual is never applied
# through an impact.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from rogernet.models.transformer import TransformerForecaster


@dataclass(frozen=True)
class PhysicsScales:
    """Everything needed to turn normalised outputs into metres, m/s and m/s²."""
    target_scale: tuple[float, float, float]   # s (m), per axis, fitted on training windows
    pos_scale: tuple[float, float, float]      # input feature scale (m), for the prefix-fit loss
    prefix_s: float                            # prefix length (s): input time feature = t / prefix_s
    horizon_s: float                           # T (s)
    k_per_m: float                             # drag constant used by the physics loss (1/m)
    gravity_m_s2: float = 9.81


class ConditionalPINN(TransformerForecaster):
    """Transformer context encoder + continuous-time tanh head f(c, τ) -> (r̂, v̂)."""

    def __init__(self, horizon_steps: int, d_model: int = 64, heads: int = 4, layers: int = 2,
                 ff: int = 128, dropout: float = 0.0, context_dim: int = 32, head_width: int = 128,
                 head_layers: int = 3):
        super().__init__(horizon_steps, d_model, heads, layers, ff, dropout)
        del self.head  # the discrete multi-horizon head is replaced by the continuous one
        self.context = nn.Linear(d_model, context_dim)
        self.field_in = nn.Linear(context_dim + 1, head_width)  # last input column = τ
        self.field_hidden = nn.ModuleList(nn.Linear(head_width, head_width) for _ in range(head_layers - 1))
        self.field_out = nn.Linear(head_width, 6)               # (r̂ xyz, v̂ xyz)

    def context_of(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return torch.tanh(self.context(self.encode(x, mask)))   # (B, C)

    def field(self, c: torch.Tensor, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Outputs and their exact τ-derivatives. c (B, C), tau (B, Q) -> two tensors (B, Q, 6)."""
        W = self.field_in.weight                                   # (width, C+1)
        z = (c @ W[:, :-1].T + self.field_in.bias)[:, None, :] + tau[..., None] * W[:, -1]   # (B, Q, width)
        dz = W[:, -1].expand_as(z)                                 # dz/dτ: only the τ column depends on τ
        h = torch.tanh(z)
        dh = (1 - h * h) * dz                                      # chain rule through tanh
        for lin in self.field_hidden:
            z = lin(h)
            dz = dh @ lin.weight.T                                 # a linear layer passes derivatives through W
            h = torch.tanh(z)
            dh = (1 - h * h) * dz
        return self.field_out(h), dh @ self.field_out.weight.T

    def future_taus(self, n: int, device: torch.device) -> torch.Tensor:
        return torch.arange(1, self.H + 1, device=device, dtype=torch.float32).expand(n, -1) / self.H

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Same interface as the other forecasters: normalised future positions (B, H, 3)."""
        c = self.context_of(x, mask)
        out, _ = self.field(c, self.future_taus(len(x), x.device))
        return out[..., :3]


# ---------------------------------------------------------------- physics residuals


def normalised_residuals(out: torch.Tensor, dout: torch.Tensor, sc: PhysicsScales
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """Dimensionless ODE residuals (res_r, res_v), each (..., 3). See the chain rule in the header."""
    s = out.new_tensor(sc.target_scale)
    T = sc.horizon_s
    r_dot, v_hat, v_dot = dout[..., :3], out[..., 3:], dout[..., 3:]
    v = v_hat * (s / T)                                                   # m/s
    g = out.new_tensor([0.0, 0.0, -sc.gravity_m_s2])
    a = g - sc.k_per_m * v.norm(dim=-1, keepdim=True) * v                 # m/s², gravity + drag
    return r_dot - v_hat, v_dot - a * (T * T) / s


def physical_residuals(res_r: torch.Tensor, res_v: torch.Tensor, sc: PhysicsScales
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Back to physical units: (dr/dt − v in m/s, dv/dt − a in m/s²)."""
    s = res_r.new_tensor(sc.target_scale)
    T = sc.horizon_s
    return res_r * s / T, res_v * s / (T * T)


def prefix_taus(x: torch.Tensor, sc: PhysicsScales) -> torch.Tensor:
    """τ of each prefix frame (≤ 0) from the input time feature (t / prefix_s)."""
    return x[..., 4] * (sc.prefix_s / sc.horizon_s)


# ---------------------------------------------------------------- losses


@dataclass(frozen=True)
class PINNLossConfig:
    n_collocation: int = 16      # random query times per window per training step (prefix + future)
    eval_grid: int = 24          # fixed, evenly spaced query times for validation / landscapes


def pinn_terms(model: ConditionalPINN, batch: dict[str, torch.Tensor], sc: PhysicsScales,
               lc: PINNLossConfig, train: bool) -> dict[str, torch.Tensor]:
    """The three UNWEIGHTED loss terms (all dimensionless mean squares):

    data    future positions vs the noisy observed future (same as the plain transformer's loss)
    prefix  the curve must pass through the observed prefix detections ("initial condition":
            the anchor frame is one of them). Inputs only — available at t0.
    physics mean of res_r² and res_v² at collocation times spanning prefix + future
    """
    x, mask = batch["x"], batch["mask"]
    B = len(x)
    c = model.context_of(x, mask)
    tau_f = model.future_taus(B, x.device)                               # (B, H)
    tau_p = prefix_taus(x, sc)                                           # (B, P)
    tau_min = float(tau_p[0, 0]) if B else -1.0
    if train:
        tau_c = tau_min + (1 - tau_min) * torch.rand(B, lc.n_collocation, device=x.device)
    else:
        tau_c = torch.linspace(tau_min, 1.0, lc.eval_grid, device=x.device).expand(B, -1)
    H, P = tau_f.shape[1], tau_p.shape[1]
    out, dout = model.field(c, torch.cat([tau_f, tau_p, tau_c], dim=1))
    # data term (identical definition to training.train.masked_mse)
    m = batch["y_mask"].unsqueeze(-1).to(out.dtype)
    data = ((out[:, :H, :3] - batch["y"]) ** 2 * m).sum() / (m.sum() * 3).clamp_min(1.0)
    # prefix term: observed prefix positions relative to the anchor, converted to target units
    ratio = x.new_tensor(sc.pos_scale) / x.new_tensor(sc.target_scale)
    obs_p = x[..., :3] * ratio
    mp = mask.unsqueeze(-1).to(out.dtype)
    prefix = ((out[:, H:H + P, :3] - obs_p) ** 2 * mp).sum() / (mp.sum() * 3).clamp_min(1.0)
    # physics term at the collocation times
    res_r, res_v = normalised_residuals(out[:, H + P:], dout[:, H + P:], sc)
    physics = 0.5 * ((res_r ** 2).mean() + (res_v ** 2).mean())
    return {"data": data, "prefix": prefix, "physics": physics}


def residual_field(model: ConditionalPINN, x: torch.Tensor, mask: torch.Tensor, tau: torch.Tensor,
                   sc: PhysicsScales) -> dict[str, torch.Tensor]:
    """Physical residuals and positions on a τ grid, for figures. tau (Q,) shared by all windows."""
    with torch.no_grad():
        c = model.context_of(x, mask)
        out, dout = model.field(c, tau.expand(len(x), -1))
        res_r, res_v = normalised_residuals(out, dout, sc)
        rr, rv = physical_residuals(res_r, res_v, sc)
    s = out.new_tensor(sc.target_scale)
    return {"res_r_m_s": rr, "res_v_m_s2": rv, "pos_rel_m": out[..., :3] * s,
            "vel_m_s": out[..., 3:] * s / sc.horizon_s}
