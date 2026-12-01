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

The same training run also produced a GRU with 3,716 learned parameters. On the four marks above, its guesses are (1109, 484) and (1160, 509) pixels, while the transformer gives (1093, 478) and (1129, 496). You can edit the marks and compare both sets of predictions. [Run the notebook](https://colab.research.google.com/github/Pigtot/RogerNet/blob/main/docs/demos/notebooks/tennis_forecasts.ipynb) · [Companion GRU weights](https://github.com/Pigtot/RogerNet/releases/tag/compare-v1) · [Watch both models on real footage](demos/atp/)

## What was trained and measured

The checkpoint comes from the ball-only M2 run `20261130-234523-591320_seed1`, training seed 1. It has 8,932 learned parameters. The validation score selected the 23rd training epoch (logged as index 22). The network learned from sparse manual ball labels on RacketVision tennis revision `85157ca21faa2abca96d837dd2b963738029bcc8`. It learned to predict image positions at two future times. [Training configuration](../configs/m2_racketvision.yaml) · [Experiment guide](forecast-experiments.md)

| Time ahead | Mean distance error | Scored / eligible windows |
|---|---:|---:|
| 0.2 s | 85.5 pixels | 1,662 / 2,941 |
| 0.5 s | 142.2 pixels | 2,010 / 2,941 |

These figures come from 43 held-out clips grouped by the provided match IDs. Each score compares a prediction with a visible human label within 60 milliseconds of the requested time. The original broadcast identities remain unverified. This test measures ball position in 1920 × 1080 images. It provides no depth or landing-distance measurement. [Data and scoring details](acquisition-report.md)

The checkpoint's SHA-256 is `82300ba83d76107f26fdfdaaadc451d69a218ad7c238a5442d07105f8c0c7e93`.

## How a prediction is made

The model expresses each past mark as a distance from the last visible ball. It keeps four values per row — horizontal change, vertical change, visibility and time. A transformer layer with four attention heads learns which past marks to weigh together. Its output gives two offsets from the last visible ball, one for each requested time. The model adds the offsets back to the last position to get the two image coordinates. [Feature encoding](../src/rogernet/models/features.py) · [Transformer implementation](../src/rogernet/models/mlx_models.py)

## Reproduce the figures

The training curve uses all 25 rows of the original epoch log. The held-out example pairs the checkpoint’s saved predictions with the human marks used to score them. To redraw both figures from the small files supplied here, run the command below. [Figures, original values and extraction details](figures/)

```sh
.venv/bin/python -m rogernet.plotting.release_figures
```

## Try the revised forecaster after training

The benchmark trains both the released architecture (RogerNet v1) and the revised architecture (RogerNet v2). To try v2 on the sample above, use the directory printed by the benchmark command as `run_dir`. Each seed gives a separately trained set of weights. The loader reads the settings and scaling factors from that run. [Training command and measured errors](benchmarks/)

```python
model = load_short_horizon(run_dir, seed=1)
for lead in (0.2, 0.5):
    xy = model.predict(1.0, samples, size, horizon_s=lead)
    print(lead, (xy * size).round().astype(int).tolist())
```
