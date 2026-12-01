# Ball forecasting experiments

Pause a tennis rally halfway through a shot. Given the ball positions seen so far, where will the ball be half a second later? RogerNet asks that question in two settings. In a simulation, every future position is known in metres. In match footage, a person marked the ball in only some frames, so the available answers are points in the camera image, measured in pixels.

The commands below run from the project root using the [project's Python environment](../AGENTS.md#environment). M1 and M3 generate their own data. M2 uses the complete RacketVision tennis release prepared in M0. Each training run writes its settings, split, scores and figures to a dated local folder under `runs/`. The `latest` link opens the newest completed run for that experiment.

## M0 · Which observations can we trust?

The acquisition tools record the source version and a digital fingerprint for each file. They check whether the videos decode, when each frame appeared and where the camera cuts. The recorded RacketVision release has 431 playable clips and 21,544 manual ball labels. Invisible labels use a missing-value flag so their stored coordinates of (0, 0) cannot become a ball at the corner of the screen. [Acquisition report](acquisition-report.md) · [Source manifest and terms](../configs/sources.yaml)

To prepare the same release for M2, install FFmpeg (including `ffprobe`) and run the following. The plan prints the transfer size before the fetch. Keep the broadcast clips and extracted frames local.

```bash
rv_revision=85157ca21faa2abca96d837dd2b963738029bcc8
.venv/bin/python -m rogernet acquire plan racketvision-tennis --revision "$rv_revision"
.venv/bin/python -m rogernet acquire fetch racketvision-tennis --revision "$rv_revision"
.venv/bin/python -m rogernet probe --source racketvision-tennis --scenes
.venv/bin/python -m rogernet audit
.venv/bin/python -m rogernet report
```

## M1 · Can a model follow a simulated shot?

Each method sees 0.4 seconds of noisy 3D positions with some observations missing. The test uses whole flights set aside before training. Separate trials increase the noise and missing observations, or introduce high, slow lobs. A GRU is a network that updates its memory as each observation arrives. A transformer learns how much weight to give different observations. Both compete with simple rules such as continuing at the last estimated speed and direction. [Experiment settings](../configs/m1_synthetic.yaml) · [Illustrated M1 guide](guide/tennis-forecast-lab.pdf)

In the saved MLX run (data seed 0), the fitted gravity-and-drag model missed the ball by **5.9 cm** on average at the half-second mark on 450 held-out flights under ordinary sensor noise. The transformer's error was **9.5–12.1 cm** across three training seeds. The simulator used the same flight equation as the fitted model, which gives that model an advantage here.

```bash
.venv/bin/python -m rogernet run configs/m1_synthetic.yaml --seed 0
```

Open `runs/m1_synthetic/latest/data/metrics.csv`. The figures use **FDE** for the distance error at the requested final time and **ADE** for the average distance error across the path up to that time. The numbers above are FDE. To see how different combinations of starting speed and drag can fit the same observations, open `figures/m1_fig04_loss_surface.png` in that run.

## M2 · Where will the ball appear in a broadcast?

For the five-network comparison on this split, see the original and revised RogerNet, the other three networks and the recorded training losses. [Three-seed network benchmark](benchmarks/)

Here the model sees up to one second of past human labels and their times. It forecasts two points in the image. A point counts toward the score only if a visible human label falls within 60 milliseconds of its requested time. The split keeps supplied match IDs apart, though the identity of the original broadcasts is unverified. Some shots may cross a bounce or racket contact. [Experiment settings](../configs/m2_racketvision.yaml) · [How the reader selects labels](../src/rogernet/data/racketvision.py)

| Time ahead | Scored / eligible test windows | Mean distance error, ball-only transformer | Mean distance error, constant velocity |
|---|---:|---:|---:|
| 0.2 s | 1,662 / 2,941 | 83–86 pixels | 129 pixels |
| 0.5 s | 2,010 / 2,941 | 142 pixels | 312 pixels |

Numbers are rounded from two MLX runs (seeds 0 and 1) on the same 43 held-out clips. The range shows how the result changed between training runs. The racket experiments repeat the comparison with earlier racket marks available or hidden. Across both horizons, the model that weighs racket observations separately showed no clear gain from the marks themselves. Its paired 95% uncertainty intervals on all scored windows included zero. [Recorded comparisons](PLAN.md#m2-real-broadcast-video-racketvision)

```bash
.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --seed 0
.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --seed 0 --racket-ablation
.venv/bin/python -m rogernet run configs/m2_racketvision.yaml --seed 0 --cross-attention
```

Open `runs/m2_racketvision/latest/figures/heldout_forecasts.png` for scored examples. The racket comparisons write `data/racket_effect.csv` under `runs/m2_racketvision_racket/latest/` and `data/fusion_effect.csv` under `runs/m2_racketvision_fusion/latest/`.

To watch a training run on macOS, add `--live` to an M2 command. The experiment refreshes a PNG after each epoch. Open it in a second terminal with `swift scripts/live_preview.swift outputs/live/m2_racketvision.png`. To redraw the final figures later, run `.venv/bin/python -m rogernet plot runs/m2_racketvision_fusion/latest` for the cross-attention experiment.

A separate [longer-horizon configuration](../configs/m2_racketvision_long.yaml) asks for seven image positions from 0.2 to 5 seconds ahead. Run `.venv/bin/python -m rogernet run configs/m2_racketvision_long.yaml` and read `runs/m2_racketvision_long/latest/data/metrics.csv` for the error and label count at each time. Requiring room for five future seconds changes which parts of each clip qualify, so the table above describes only the shorter experiment.

## M3 · What changes when a network learns the flight equation?

A physics-informed neural network (PINN) predicts position and velocity at any chosen time. During training it pays a penalty when its motion disagrees with gravity and drag. The experiment also trains the same network with the penalty switched off. On the ordinary synthetic test flights, the average distance error along the half-second path was **7.6 cm** with the penalty and **7.9 cm** without, averaged over three training seeds. The fitted physics baseline reached **4.2 cm**. These scores cover free flight. The roadmap's separate model that learns a starting state and feeds it to a physics solver is still a future comparison for M3. [Experiment and scope](../src/rogernet/experiments/m3_diagnostics.py) · [Settings](../configs/m3_diagnostics.yaml)

```bash
.venv/bin/python -m rogernet run configs/m3_diagnostics.yaml --seed 0
```

M3 uses PyTorch to compute how the predictions change with time. Start with `runs/m3_diagnostics/latest/figures/diagnostics_booklet.pdf` to see where each model misses the ball and where it disagrees with the physics. The underlying numbers are in `data/metrics.csv` and `data/physics_disagreement.csv` in that run.
