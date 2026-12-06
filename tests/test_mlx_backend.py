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


def test_video_heatmap_matches_pytorch():
    from rogernet.models.ball_heatmap import BallHeatmap, mlx_heatmap

    torch.manual_seed(17)
    ref = BallHeatmap().eval()
    model = mlx_heatmap()
    for name, layer in ref.named_children():
        target = getattr(model, name)
        target.weight = mx.array(layer.weight.detach().numpy().transpose(0, 2, 3, 1))
        target.bias = mx.array(layer.bias.detach().numpy())
    rgb_motion = np.random.default_rng(17).normal(size=(2, 47, 50, 5)).astype(np.float32)
    with torch.no_grad():
        expected = ref(torch.from_numpy(rgb_motion).permute(0, 3, 1, 2)).numpy()
    np.testing.assert_allclose(np.array(model(mx.array(rgb_motion))), expected, atol=1e-5)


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
@pytest.mark.parametrize("ball_features", [4, 6])
def test_racket_cross_attention_matches_pytorch(device, tol, ball_features):
    old = mx.default_device()
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    try:
        opts = {"position_dims": 2, "ball_features": ball_features, "input_features": ball_features + 15,
                "racket_cross_attention": True}
        torch.manual_seed(0)
        t = TransformerForecaster(2, **opts).eval()
        m = MLXTransformerForecaster(2, **opts)
        load_from_torch(m, t)
        x, mask = _inputs(features=ball_features + 15)
        x[..., ball_features + 2::3] = x[..., ball_features + 2::3] > 0
        x[0, :, ball_features:] = 0  # this window has no visible racket anywhere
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


def test_match_pinn_transfers_frozen_physics_field_to_both_backends():
    from rogernet.models.match_pinn import MatchPINN
    from rogernet.models.mlx_match_pinn import MLXMatchPINN
    from rogernet.models.pinn import ConditionalPINN

    torch.manual_seed(17)
    prior = ConditionalPINN(25, d_model=16, heads=2, layers=1, ff=24, context_dim=9, head_width=24)
    adapter = MatchPINN(prior)
    x = torch.rand(4, 8, 4)
    # Compare with the exact smooth, time-differentiable field used during M3 training.
    context = adapter.image_context(x.flatten(1))
    field, _ = prior.field(context, adapter.tau.reshape(1, 4).expand(len(x), -1))
    expected = adapter.endpoints(field.flatten(1)).reshape(-1, 7, 2)
    actual = adapter(x)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert adapter.image_context[0].weight.grad is not None
    assert all(p.grad is None for p in prior.field_out.parameters())
    mlx = MLXMatchPINN(adapter)
    np.testing.assert_allclose(np.array(mlx(mx.array(x.numpy()))), actual.detach().numpy(), atol=2e-5)


@pytest.mark.parametrize("readout", ["cls", "ordered", "cls_mlp"])
@pytest.mark.parametrize("motion", [True, False])
@pytest.mark.parametrize("features", [4, 6])
def test_optional_forecast_readout_parity(readout, motion, features):
    options = {"d_model": 32, "ff": 64, "layers": 1, "position_dims": 2, "ball_features": features,
                   "readout": readout, "prefix_steps": 8, "local_motion": motion}
    torch.manual_seed(0)
    ref = TransformerForecaster(2, **options).eval()
    mlx = MLXTransformerForecaster(2, **options)
    load_from_torch(mlx, ref)
    x, mask = _inputs(b=5, features=features)
    x, mask = x[:, -8:].copy(), mask[:, -8:].copy()
    x[..., -1] = np.linspace(-1, 0, 8)
    x[..., -2] = mask
    with torch.no_grad():
        expected = ref(torch.tensor(x), torch.tensor(mask)).numpy()
    actual = np.array(mlx(mx.array(x), mx.array(mask)))
    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=5e-5)
    x[~mask] = 47.0
    np.testing.assert_allclose(np.array(mlx(mx.array(x), mx.array(mask))), expected,
                               atol=5e-5, rtol=5e-5)


def test_local_motion_uses_the_previous_visible_mark_only():
    ref = TransformerForecaster(2, local_motion=True, position_dims=2, input_features=4)
    # The gap over the missing mark is 0.4 prefix lengths, starting from the last visible mark.
    x = torch.tensor([[[0., 0., 1., -1.], [4., 2., 1., -0.8], [99., 88., 0., -0.7],
                       [6., 1., 1., -0.4], [11., 3., 1., 0.]]])
    mask = x[..., 2] > 0
    features = ref._motion(x, mask)
    torch.testing.assert_close(features[0, 0], torch.zeros(4))
    torch.testing.assert_close(features[0, 2], torch.zeros(4))
    torch.testing.assert_close(features[0, 3], torch.tensor([1., -0.5, 0.4, 1.]))
    x[:, -1] = -123.
    torch.testing.assert_close(ref._motion(x, mask)[:, :-1], features[:, :-1])


def test_screen_pose_transformer_backend_and_fixed_export_agree():
    from rogernet.experiments.player_pose import NativePose
    from rogernet.models.mlx_player_pose import MLXPlayerPoseTransformer
    from rogernet.models.player_pose import PlayerPoseTransformer

    torch.manual_seed(39)
    model = PlayerPoseTransformer().eval()
    # Exercise attention and the learned residual head independently of the zero-output initialization.
    torch.nn.init.normal_(model.readout.weight, std=0.1)
    observed = torch.randn(3, 15, 18)
    twin = MLXPlayerPoseTransformer()
    twin.load_weights([(name, mx.array(v.numpy())) for name, v in model.state_dict().items()])
    with torch.no_grad():
        expected = model(observed).numpy()
        fixed = NativePose(model)(observed[:1]).numpy()
    np.testing.assert_allclose(np.asarray(twin(mx.array(observed.numpy()))), expected, atol=1e-5)
    np.testing.assert_allclose(fixed, expected[:1], atol=1e-6)
