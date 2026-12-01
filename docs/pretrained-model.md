# Pretrained ball forecaster

Give the transformer a few time-stamped ball positions from a tennis broadcast, and it predicts where the ball will appear next in the image. You can try it with the invented positions below. Use an Apple Silicon Mac with Metal available and [RogerNet's Python environment](../AGENTS.md#environment).

## Download and try it

From the project root, download the model asset from the GitHub release tagged `model-v1`. The archive contains one MLX checkpoint, the network settings, the scaling factors for coordinates, and the source name and image dimensions. [GitHub release page](https://github.com/Pigtot/RogerNet/releases/tag/model-v1)

```bash
mkdir -p outputs/pretrained
gh release download model-v1 --repo Pigtot/RogerNet \
  --pattern rogernet-ball-transformer-v1.zip --dir outputs/pretrained
printf '%s  %s\n' \
  b1f0310ff98db3f28d2767533a25e73c5fd8e68f33216f19ac74e2599da234e6 \
  outputs/pretrained/rogernet-ball-transformer-v1.zip | shasum -a 256 -c - && \
  unzip -q outputs/pretrained/rogernet-ball-transformer-v1.zip -d outputs/pretrained/model-v1
```

Each sample below contains the time in seconds, the horizontal fraction of the image measured from the left, and the vertical fraction measured from the top. Supply samples in time order. The example stops the clock at 1.00 seconds and asks for the point at 1.20 seconds.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from rogernet.match_view.short_horizon import load_short_horizon

model = load_short_horizon(Path("outputs/pretrained/model-v1"))
if model is None:
    raise RuntimeError("This checkpoint requires MLX and a Metal device.")
size = (1920, 1080)
samples = [(0.40, 0.41, 0.57), (0.64, 0.46, 0.52),
           (0.84, 0.50, 0.49), (1.00, 0.54, 0.47)]
xy = model.predict(cutoff_s=1.0, ball_samples=samples, image_size=size)
print(tuple((xy * size).round().astype(int).tolist()))
PY
```

The example gives about **(1093, 478) pixels**. The built-in reader returns normalized image coordinates for the 0.2-second forecast. It uses up to eight recent labels from a one-second window and needs at least two visible positions. Pass `scene_start_s` after a camera cut. The reader returns `None` when less than one second has elapsed in the scene, the image size differs, or too few labels are available. [Inference code](../src/rogernet/match_view/short_horizon.py)

## What was trained and measured

The checkpoint comes from the ball-only M2 run `20261130-234523-591320_seed1`, training seed 1. It has 8,932 learned parameters. The validation score selected the 23rd training epoch (logged as index 22). The network learned from sparse manual ball labels on RacketVision tennis revision `85157ca21faa2abca96d837dd2b963738029bcc8`. It learned to predict image positions at two future times. [Training configuration](../configs/m2_racketvision.yaml) · [Experiment guide](forecast-experiments.md)

| Time ahead | Mean distance error | Scored / eligible windows |
|---|---:|---:|
| 0.2 s | 85.5 pixels | 1,662 / 2,941 |
| 0.5 s | 142.2 pixels | 2,010 / 2,941 |

These figures come from 43 held-out clips grouped by the provided match IDs. Each score compares a prediction with a visible human label within 60 milliseconds of the requested time. The original broadcast identities remain unverified. This test measures ball position in 1920 × 1080 images. It provides no depth or landing-distance measurement. [Data and scoring details](acquisition-report.md)

The checkpoint's SHA-256 is `82300ba83d76107f26fdfdaaadc451d69a218ad7c238a5442d07105f8c0c7e93`.

## Reproduce the figures

Figure 1 follows the released model from its input features through the transformer to its two outputs. The diagram can be drawn from a fresh checkout. [Algorithm PDF](diagrams/ball-forecast-algorithm.pdf) · [Feature encoding](../src/rogernet/models/features.py) · [Transformer implementation](../src/rogernet/models/mlx_models.py)

```bash
.venv/bin/python docs/diagrams/draw_algorithm.py
```

Figure 2 uses saved predictions and human ball marks from the run above. Of the 954 test windows with a visible target near both forecast times, the script selects the first clip by ID and its earliest eligible cutoff. The choice is independent of forecast error. Circles show input positions in time order, open squares show predictions, and crosses show the human marks used for scoring. [Held-out forecast PDF](diagrams/heldout-ball-forecast.pdf) · [Selection and plotting code](diagrams/plot_heldout.py)

```bash
.venv/bin/python docs/diagrams/plot_heldout.py
```

To generate the same type of figure from a new run, first prepare the [pinned RacketVision release](forecast-experiments.md#m0--which-observations-can-we-trust), then run the commands below. The plotting script prints the clip, cutoff, label times and pixel errors so you can check the figure against that run.

```bash
.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --backend mlx --seed 1
.venv/bin/python docs/diagrams/plot_heldout.py --run-dir runs/m2_racketvision/latest
```
