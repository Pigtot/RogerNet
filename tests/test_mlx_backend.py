# ------------------------------------------------------------
# test_mlx_backend.py — the MLX backend must compute the SAME model as PyTorch.
#
#   * weights copied from PyTorch → identical forecasts (MLX CPU: ~1e-6; MLX GPU in full
#     float32: ~1e-5). The GPU bound would FAIL if reduced-precision TF32 were switched on
#     by accident (measured ~3e-3), so precision regressions are caught too.
#   * a hidden (missing) frame cannot change the transformer's forecast
#   * attention rows sum to 1 and give zero weight to missing frames
#   * a short MLX training run lowers validation loss, writes the usual logs, and the
#     saved checkpoint reproduces the trained model's forecasts
# ------------------------------------------------------------

import csv

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from rogernet.models.mlx_models import MLXGRUForecaster, MLXTransformerForecaster, load_from_torch
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster


def _rows(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


PAIRS = [(TransformerForecaster, MLXTransformerForecaster), (GRUForecaster, MLXGRUForecaster)]


def _inputs(seed=0, b=8, features=5):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((b, 20, features)).astype(np.float32)
    mask = rng.random((b, 20)) > 0.2
    mask[:, -1] = True
    return x, mask


@pytest.mark.parametrize(("device", "tol"), [("cpu", 1e-5), ("gpu", 1e-4)])
@pytest.mark.parametrize(("torch_cls", "mlx_cls"), PAIRS)
@pytest.mark.parametrize(("position_dims", "input_features"), [(2, None), (3, None), (2, 19)])
def test_same_forecasts_as_pytorch(device, tol, torch_cls, mlx_cls, position_dims, input_features):
    old = mx.default_device()
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    try:
        torch.manual_seed(0)
        t = torch_cls(25, position_dims=position_dims, input_features=input_features).eval()
        m = mlx_cls(25, position_dims=position_dims, input_features=input_features)
        load_from_torch(m, t)
        x, mask = _inputs(features=input_features or position_dims + 2)
        with torch.no_grad():
            ref = t(torch.tensor(x), torch.tensor(mask)).numpy()
        out = np.array(m(mx.array(x), mx.array(mask)))
        assert np.abs(out - ref).max() < tol
    finally:
        mx.set_default_device(old)


@pytest.mark.parametrize(("device", "tol"), [("cpu", 1e-5), ("gpu", 1e-4)])
def test_racket_cross_attention_matches_pytorch(device, tol):
    old = mx.default_device()
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    try:
        opts = {"position_dims": 2, "input_features": 19, "racket_cross_attention": True}
        torch.manual_seed(0)
        t = TransformerForecaster(2, **opts).eval()
        m = MLXTransformerForecaster(2, **opts)
        load_from_torch(m, t)
        x, mask = _inputs(features=19)
        x[..., 6::3] = x[..., 6::3] > 0
        x[0, :, 4:] = 0  # this window has no visible racket anywhere
        with torch.no_grad():
            ref = t(torch.tensor(x), torch.tensor(mask)).numpy()
        out = np.array(m(mx.array(x), mx.array(mask)))
        assert np.abs(out - ref).max() < tol
    finally:
        mx.set_default_device(old)


def test_missing_frames_cannot_change_the_forecast():
    m = MLXTransformerForecaster(25)
    x, mask = _inputs()
    x2 = x.copy()
    x2[~mask] = 123.0                       # garbage in frames marked missing
    a = np.array(m(mx.array(x), mx.array(mask)))
    b = np.array(m(mx.array(x2), mx.array(mask)))
    assert np.allclose(a, b, atol=1e-5)


def test_attention_rows_sum_to_one_and_ignore_missing():
    m = MLXTransformerForecaster(25)
    x, mask = _inputs()
    for w in m.attention_weights(mx.array(x), mx.array(mask)):
        assert np.allclose(w.sum(-1), 1.0, atol=1e-5)
        missing_keys = ~np.concatenate([np.ones((len(mask), 1), bool), mask], axis=1)
        for i in range(len(mask)):
            assert w[i][:, :, missing_keys[i]].max() < 1e-6


def test_short_mlx_training_run(tmp_path):
    from rogernet.data.synthetic import REGIMES, SensorModel, observe, simulate
    from rogernet.data.windows import WindowSpec, make_windows
    from rogernet.models.features import Normalizer, to_tensors
    from rogernet.physics import BallParams
    from rogernet.training import train_mlx
    from rogernet.training.train import TrainConfig

    rng = np.random.default_rng(0)
    ts = simulate(80, REGIMES["groundstroke"], BallParams(), rng, min_duration_s=1.0)
    obs, mask = observe(ts, SensorModel(), rng)
    w = make_windows(ts.pos, ts.vel, obs, mask, ts.length, ts.ids, 50.0, WindowSpec())
    norm = Normalizer.fit(w, 0.4)
    t = to_tensors(w, norm)
    mx.random.seed(0)
    model = MLXTransformerForecaster(25)
    info = train_mlx.train_model(model, t, t, TrainConfig(epochs=4, patience=99, log_every=7), tmp_path, "m", 0)
    rows = _rows(tmp_path / "logs" / "m_epochs.csv")
    assert float(rows[-1]["val_loss"]) < float(rows[0]["val_loss"])
    steps = _rows(tmp_path / "logs" / "m_steps.csv")
    assert len(steps) == info["steps"] and all(float(r["grad_norm"]) > 0 for r in steps)
    pred = train_mlx.predict_metres(model, t, norm)
    again = MLXTransformerForecaster(25)
    again.load_weights(str(tmp_path / "checkpoints" / "m.safetensors"))
    assert np.allclose(train_mlx.predict_metres(again, t, norm), pred, atol=1e-6)
