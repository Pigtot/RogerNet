# ------------------------------------------------------------
# test_diagnostics.py — the PINN and the training diagnostics measure what they claim.
#
#   * the PINN's hand-written time derivatives equal autograd's (CPU, float64)
#   * the physics residual is 0 for an exact gravity-only flight and +9.81 m/s² (up) for a
#     motion that "forgets" gravity: checks units, chain rule and sign
#   * the instrumented loop takes EXACTLY the same optimiser step as a plain loop
#     (per-term gradients re-assembled correctly, clipping applied, post-clip norm measured)
#   * the loss-landscape plane really contains the initial weights at α = −1
#   * a full PINN loss backward + optimiser step runs on MPS (if present) with finite gradients
# ------------------------------------------------------------

import numpy as np
import pytest
import torch

from rogernet.evaluation import landscape
from rogernet.models.pinn import (
    ConditionalPINN,
    PhysicsScales,
    PINNLossConfig,
    normalised_residuals,
    physical_residuals,
    pinn_terms,
)
from rogernet.training.diagnostics import DiagConfig, flat_params, snapshot_steps, train_diagnosed
from rogernet.training.train import masked_mse

H, P = 25, 20
SC = PhysicsScales((2.7, 0.67, 0.63), (2.6, 0.57, 0.46), 0.4, 0.5, 0.0, 9.81)   # k = 0: gravity only


def _batch(n=32, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, P, 5, generator=g, dtype=dtype)
    x[..., 4] = torch.arange(-P + 1, 1, dtype=dtype) * 0.02 / 0.4      # time feature = t / prefix_s
    mask = torch.rand(n, P, generator=g) > 0.1
    mask[:, -1] = True
    x[..., :3] *= mask[..., None]
    return {"x": x, "mask": mask, "y": torch.randn(n, H, 3, generator=g, dtype=dtype),
            "y_mask": torch.rand(n, H, generator=g) > 0.1, "y_true": torch.randn(n, H, 3, generator=g, dtype=dtype),
            "anchor": torch.zeros(n, 3, dtype=torch.float64)}


def test_pinn_time_derivative_matches_autograd():
    torch.manual_seed(0)
    m = ConditionalPINN(H).double()
    c = torch.randn(5, 32, dtype=torch.float64)
    tau = torch.rand(5, 9, dtype=torch.float64, requires_grad=True)
    out, dout = m.field(c, tau)
    ref = torch.stack([torch.autograd.grad(out[..., k].sum(), tau, retain_graph=True)[0] for k in range(6)], -1)
    assert torch.allclose(dout, ref, atol=1e-12)


def test_physics_residual_units_and_sign():
    T, s = SC.horizon_s, torch.tensor(SC.target_scale, dtype=torch.float64)
    g = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float64)
    t = torch.linspace(-0.4, 0.5, 11, dtype=torch.float64)[:, None]
    v0 = torch.tensor([25.0, 1.0, 3.0], dtype=torch.float64)
    r = v0 * t + 0.5 * g * t**2                                          # exact gravity-only flight
    v = v0 + g * t
    out = torch.cat([r / s, v * T / s], -1)                              # r̂, v̂ (chain rule in models/pinn.py)
    dout = torch.cat([v * T / s, g.expand_as(v) * T * T / s], -1)        # dr̂/dτ, dv̂/dτ
    rr, rv = physical_residuals(*normalised_residuals(out, dout, SC), SC)
    assert rr.abs().max() < 1e-12 and rv.abs().max() < 1e-12
    dout_nog = dout.clone()
    dout_nog[..., 3:] = 0                                                # velocity never changes: "forgot gravity"
    _, rv = physical_residuals(*normalised_residuals(out, dout_nog, SC), SC)
    assert torch.allclose(rv, torch.tensor([0.0, 0.0, 9.81], dtype=torch.float64).expand_as(rv), atol=1e-12)


def test_snapshot_steps_include_quarters():
    s = snapshot_steps(1001, 7)
    for f in (0, 0.25, 0.5, 0.75, 1.0):
        assert round(1001 * f) in s


def test_instrumented_step_equals_plain_step(tmp_path):
    lc, w = PINNLossConfig(), {"data": 1.0, "prefix": 0.5, "physics": 2.0}

    def loss_fn(m, b, train):
        return pinn_terms(m, b, SC, lc, train)

    b = _batch(64)
    cfg = DiagConfig(epochs=1, batch_size=64, lr=1e-3, grad_clip=0.05, device="cpu", patience=9, n_snapshots=2)
    torch.manual_seed(3)
    m1 = ConditionalPINN(H)
    m2 = ConditionalPINN(H)
    m2.load_state_dict(m1.state_dict())
    train_diagnosed(m1, loss_fn, w, b, b, cfg, tmp_path, "pinn", seed=7, target_scale=list(SC.target_scale))
    snap = np.load(tmp_path / "checkpoints" / "pinn_snapshots.npz")
    after_instrumented = torch.tensor(snap["theta"][-1])
    # plain reference: identical RNG use (seed, one permutation, then the loss's random collocation times)
    torch.manual_seed(7)
    gen = torch.Generator().manual_seed(7)
    idx = torch.randperm(64, generator=gen)
    opt = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=cfg.weight_decay)
    L = loss_fn(m2, {k: v[idx] for k, v in b.items()}, True)
    total = sum(w[k] * L[k] for k in w)
    opt.zero_grad()
    total.backward()
    pre = torch.nn.utils.clip_grad_norm_(m2.parameters(), cfg.grad_clip)
    opt.step()
    assert torch.allclose(after_instrumented, flat_params(m2), atol=1e-6)
    row = (tmp_path / "logs" / "pinn_steps.csv").read_text().splitlines()
    head, vals = row[0].split(","), row[1].split(",")
    rec = dict(zip(head, vals, strict=True))
    assert float(rec["grad_norm_pre_clip"]) == pytest.approx(float(pre), rel=1e-4)
    assert float(rec["grad_norm_post_clip"]) == pytest.approx(cfg.grad_clip, rel=1e-4)   # it was clipped
    assert rec["clipped"] == "1"


def test_single_term_model_logs_plain_loss(tmp_path):
    from rogernet.models.transformer import TransformerForecaster

    def plain(m, b, train):
        return {"data": masked_mse(m(b["x"], b["mask"]), b["y"], b["y_mask"])}

    b = _batch(128)
    cfg = DiagConfig(epochs=2, batch_size=64, device="cpu", patience=9, n_snapshots=4)
    torch.manual_seed(0)
    info = train_diagnosed(TransformerForecaster(H), plain, {"data": 1.0}, b, b, cfg, tmp_path, "tr", 0,
                           list(SC.target_scale))
    assert info["steps"] == 4
    d = np.load(tmp_path / "logs" / "tr_modules.npz")
    assert d["gpre"].shape == (4, len(d["modules"]))
    assert (d["upd"] > 0).all()                                          # every layer actually moved


def test_landscape_plane_contains_initial_weights():
    torch.manual_seed(0)
    m = ConditionalPINN(H)
    a = flat_params(m).numpy().astype(np.float64)
    b = a + np.random.default_rng(0).normal(0, 0.01, a.shape)
    d1, d2, info = landscape.directions(m, a, b, seed=0)
    assert abs(d1 @ d2) < 1e-8 * (d1 @ d1)
    assert np.linalg.norm(d2) == pytest.approx(np.linalg.norm(d1))
    alpha, beta, off = landscape.project(a[None], b, d1, d2)[0]
    assert alpha == pytest.approx(-1.0) and abs(beta) < 1e-9 and off < 1e-9


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_pinn_backward_and_step_on_mps():
    dev = torch.device("mps")
    m = ConditionalPINN(H).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    b = {k: v.to(dev) for k, v in _batch(32).items() if k != "anchor"}
    L = pinn_terms(m, b, SC, PINNLossConfig(), True)
    (L["data"] + L["prefix"] + L["physics"]).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
