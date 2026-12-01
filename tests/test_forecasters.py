# ------------------------------------------------------------
# test_forecasters.py — baselines and networks behave as physics says they should.
#
#   * fitted-physics baseline recovers a clean flight almost exactly
#   * the drag constant is recovered from (noisy) training windows
#   * the Kalman filter with gravity is exact on drag-free, noise-free flights
#   * both networks train one step on CPU (and MPS if present) with finite gradients
#   * the oracle check really is ~0 error
# ------------------------------------------------------------

import numpy as np
import pytest
import torch

from rogernet.data.synthetic import REGIMES, SensorModel, observe, simulate
from rogernet.data.windows import WindowSpec, make_windows
from rogernet.models import baselines as B
from rogernet.models.features import Normalizer, to_tensors
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster
from rogernet.physics import BallParams
from rogernet.training.train import masked_mse

FPS = 50.0


def _windows(params, sensor, n=30, seed=0):
    rng = np.random.default_rng(seed)
    ts = simulate(n, REGIMES["groundstroke"], params, rng, min_duration_s=1.0)
    obs, mask = observe(ts, sensor, rng)
    return make_windows(ts.pos, ts.vel, obs, mask, ts.length, ts.ids, FPS, WindowSpec())


def test_fitted_physics_recovers_clean_flight():
    p = BallParams()
    w = _windows(p, SensorModel(noise_m=0.0, dropout=0.0))
    pred = B.fitted_ode(w, FPS, p, p.k_per_m)
    err = np.linalg.norm(pred - w["future_true"], axis=-1)
    assert err.max() < 0.01   # < 1 cm after 0.5 s with the right physics


def test_drag_constant_recovered_from_noisy_training_windows():
    p = BallParams()
    w = _windows(p, SensorModel(), n=80, seed=3)
    k = B.fit_drag_k(w, FPS, p, n_windows=150)
    assert k == pytest.approx(p.k_per_m, rel=0.05)


def test_kalman_exact_without_drag_or_noise():
    p = BallParams(drag_coefficient=0.0)
    w = _windows(p, SensorModel(noise_m=0.0, dropout=0.0))
    pred = B.kalman_gravity(w, FPS, q=1e-6, r=1e-4)
    assert np.abs(pred - w["future_true"]).max() < 0.02


def test_oracle_is_a_pipeline_check():
    p = BallParams()
    w = _windows(p, SensorModel())
    assert np.abs(B.oracle(w, FPS, p) - w["future_true"]).max() < 1e-6


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
@pytest.mark.parametrize("cls", [GRUForecaster, TransformerForecaster])
def test_one_training_step_has_finite_gradients(device, cls):
    p = BallParams()
    w = _windows(p, SensorModel(), n=10)
    t = to_tensors(w, Normalizer.fit(w, 0.4))
    model = cls(25).to(device)
    loss = masked_mse(model(t["x"][:16].to(device), t["mask"][:16].to(device)), t["y"][:16].to(device),
                      t["y_mask"][:16].to(device))
    loss.backward()
    grads = [q.grad for q in model.parameters() if q.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)


def test_racket_cross_attention_ignores_unavailable_input():
    torch.manual_seed(0)
    model = TransformerForecaster(2, d_model=16, layers=1, position_dims=2,
                                  input_features=19, racket_cross_attention=True).eval()
    control = TransformerForecaster(2, d_model=16, layers=1, position_dims=2).eval()
    control.load_state_dict({key: value for key, value in model.state_dict().items()
                             if not key.startswith("racket_")})
    ball = torch.randn(2, 6, 4)
    racket = torch.zeros(2, 6, 5, 3)
    racket[1, 2, 2] = torch.tensor([1.0, -0.5, 1.0])
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[:, 3] = False

    pred = model(torch.cat([ball, racket.flatten(-2)], dim=-1), mask)
    ball_only = control(ball, mask)
    torch.testing.assert_close(pred[0], ball_only[0])
    assert not torch.allclose(pred[1], ball_only[1])

    # Even large coordinate values have no influence unless their keypoint and frame are visible.
    racket[..., :2][racket[..., 2] == 0] = 10_000
    racket[:, 3, :, 2] = 1
    changed = model(torch.cat([ball, racket.flatten(-2)], dim=-1), mask)
    torch.testing.assert_close(pred, changed)

    pred.square().mean().backward()
    for param in model.racket_attention.parameters():
        assert torch.isfinite(param.grad).all()
    assert model.racket_embed.weight.grad.abs().sum() > 0
