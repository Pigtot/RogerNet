# Check that the two reference implementations give the same forecast on an irregular prefix.
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("family", ["iTransformer", "TSMixer"])
def test_forecast_baseline_backends_agree(family):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from rogernet.models.mlx_time_series import MLXInvertedTransformer, MLXTSMixer
    from rogernet.models.time_series import InvertedTransformer, TSMixer

    torch.manual_seed(7)
    options = {"prefix_steps": 8, "input_features": 4, "position_dims": 2}
    if family == "TSMixer":
        options.update(width=13, layers=2)
        reference, other = TSMixer(2, **options), MLXTSMixer(2, **options)
    else:
        options.update(d_model=16, heads=4, ff=32)
        reference, other = InvertedTransformer(2, **options), MLXInvertedTransformer(2, **options)

    # PyTorch packs attention's query, key and value into a single matrix.
    weights = {}
    for name, tensor in reference.state_dict().items():
        if name.startswith("block.self_attn.in_proj_"):
            kind = name.split("in_proj_")[-1]
            for part, chunk in zip(("query", "key", "value"), tensor.chunk(3), strict=True):
                weights[f"block.attention.{part}_proj.{kind}"] = mx.array(chunk.numpy())
        else:
            name = name.replace("block.self_attn.", "block.attention.")
            name = name.replace("block.norm", "block.ln")
            weights[name] = mx.array(tensor.numpy())
    other.load_weights(list(weights.items()), strict=True)

    x = torch.rand(3, 8, 4)
    keep = x[..., 0] > 0.3
    x[..., :2] *= keep[..., None]
    x[..., 2] = keep.float()
    with torch.no_grad():
        expected = reference.eval()(x, keep).numpy()
    actual = np.asarray(other(mx.array(x.numpy()), mx.array(keep.numpy())))
    assert expected.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=5e-5)


def test_published_intervals_from_group_totals():
    """Audit both score tables without the videos, forecasts or checkpoints."""
    import pandas as pd

    from rogernet.config import load_yaml, project_root

    root = project_root() / "docs/benchmarks"
    config = load_yaml("configs/forecast_benchmark.yaml")
    totals = pd.read_csv(root / "group_totals.csv")
    scores = pd.read_csv(root / "scores.csv").set_index(["horizon_s", "method"])
    paired = pd.read_csv(root / "paired.csv").set_index(["horizon_s", "comparator"])
    # A partial rerun can have plausible means even if a model, seed or horizon is missing.
    methods = set(config["models"]) | {"Last position", "Constant velocity"}
    horizons = config["window"]["horizons_s"]
    assert set(scores.index) == {(h, m) for h in horizons for m in methods}
    assert set(paired.index) == {(h, m) for h in horizons for m in methods - {"RogerNet"}}
    assert scores.index.is_unique and paired.index.is_unique
    assert not totals.duplicated(["horizon_s", "group", "method", "seed"]).any()
    expected_fits = {(m, str(s)) for m in config["models"] for s in config["seeds"]}
    expected_fits.update({("Last position", "fixed"), ("Constant velocity", "fixed")})
    for _, group in totals.groupby(["horizon_s", "group"]):
        assert set(zip(group.method, group.seed, strict=True)) == expected_fits
    for horizon, subset in totals.groupby("horizon_s"):
        # Each seed and model scored the same number of labels in each clip group.
        assert subset.groupby("group").n_targets.nunique().eq(1).all()
        counts = subset.groupby("group").n_targets.first().to_numpy()
        sums = subset.pivot_table(
            index="group", columns="method", values="sum_error_px", aggfunc="mean"
        )
        assert not sums.isna().any().any()
        rng = np.random.default_rng(config["bootstrap"]["seed"])
        draws = rng.integers(len(counts), size=(config["bootstrap"]["draws"], len(counts)))
        for method in sums:
            row = scores.loc[horizon, method]
            assert row.n_targets == counts.sum() and row.n_groups == len(counts)
            values = sums[method].to_numpy()
            for kind in ("score", "delta"):
                if kind == "delta":
                    if method == "RogerNet":
                        continue
                    row = paired.loc[horizon, method]
                    values = sums["RogerNet"].to_numpy() - values
                measured = row.mean_error_px if kind == "score" else row.mean_delta_px
                assert np.isclose(measured, values.sum() / counts.sum(), atol=2e-5)
                intervals = np.percentile(values[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])
                np.testing.assert_allclose(intervals, [row.ci_low_px, row.ci_high_px], atol=2e-5)
