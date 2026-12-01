# RogerNet | Tennis Forecast Lab

Pause a tennis rally as the ball crosses the net. From the positions you’ve already seen, where would you put the ball a fifth of a second later? RogerNet tests that question in real match footage and in a simulator where the full flight is known. It also explores what happens when a player can choose between several returns.

## The trained ball forecaster

<img src="docs/diagrams/ball-forecast-algorithm.png" width="410" alt="Past ball marks are encoded by position, visibility and time. A transformer with four attention heads predicts two offsets from the last visible ball position.">

**Fig. 1. Ball forecasting algorithm.** Given the last second of human ball marks, the released transformer predicts two positions in the camera image. Both predictions use the same observations through the cutoff. [Vector PDF](docs/diagrams/ball-forecast-algorithm.pdf) · [Model and inference code](docs/pretrained-model.md)

<img src="docs/diagrams/heldout-ball-forecast.png" width="455" alt="Five observed ball positions and two model forecasts plotted against later human labels. Each dotted segment connects a forecast to the label used to score it.">

**Fig. 2. One forecast on a held-out match.** At 1.12 s in RacketVision clip `match100_000`, the model had seen five ball marks. Its 0.20 s and 0.50 s forecasts missed the later human marks by **37.6 pixels** and **55.4 pixels**, respectively. The marks fell 0.16 s and 0.56 s after the cutoff, both within the scoring tolerance of 0.06 s. [Vector PDF](docs/diagrams/heldout-ball-forecast.pdf) · [Sample selection and reproduction](docs/pretrained-model.md#reproduce-the-figures)

Across the 43 held-out clips, this checkpoint averaged **85.5 pixels** of error near 0.20 s on 1,662 scored windows and **142.2 pixels** near 0.50 s on 2,010. There were 2,941 eligible windows at each horizon. [Results and baseline comparisons](docs/forecast-experiments.md#m2--where-will-the-ball-appear-in-a-broadcast)

## Choose an experiment

| If you want to… | Start here |
| --- | --- |
| **Try the trained model** on a few invented ball positions | [Pretrained ball forecaster](docs/pretrained-model.md) · Load the weights and get a forecast without downloading match footage. |
| **See whether physics helps** predict a ball in flight | [Illustrated guide (PDF)](docs/guide/tennis-forecast-lab.pdf) · Follow a simulated shot from the first noisy observations to the final error. |
| **Compare predictions with human ball marks** in held-out matches | [Ball forecasting experiments](docs/forecast-experiments.md) · Reproduce the real-video comparison, including how often a target could be scored. |
| **Explore player motion or a possible return** | [Players, rackets and rally replay](docs/motion-and-replay.md) · Try a synthetic swing, compare several rally continuations, or inspect a local match frame. |

## Run a first experiment

From the repository root on an Apple Silicon Mac with Homebrew Python 3.12, create the environment once. If `.venv/` is already set up, skip to the second command block.

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install -e .
```

```bash
.venv/bin/python -m rogernet smoke
.venv/bin/python -m rogernet run configs/m1_smoke.yaml --backend torch --device cpu
```

The first command checks that a tiny model learns. The second generates its own flights, trains the models briefly and draws the results. Open `runs/m1_smoke/latest/figures/m1_fig01_timeline.png` to compare an observed flight with its forecast. The full experiments and their measured results are in the [forecasting guide](docs/forecast-experiments.md).

## Where the work lives

| Location | Purpose |
| --- | --- |
| [Experiment settings](configs/) and [runners](src/rogernet/experiments/) | Choose the observations, model and scoring rules for each comparison. |
| [Data readers](src/rogernet/data/), [models](src/rogernet/models/) and [ball physics](src/rogernet/physics/) | Turn past observations into inputs and compute a forecast. |
| [Training](src/rogernet/training/), [evaluation](src/rogernet/evaluation/) and [figures](src/rogernet/plotting/) | Fit the model, measure its errors and draw the saved numbers. |
| [Rally](src/rogernet/rally/), [skeleton](src/rogernet/skeleton/) and [replay](src/rogernet/match_view/) | Generate simulated exchanges, illustrate a swing and view an actual clip locally. |
| [Tests](tests/) | Check behavior, including whether changing future observations can alter a forecast input. Run `.venv/bin/pytest`. |

For personal, non-commercial study. Raw datasets and broadcast frames stay on the machine that acquired them. On that machine, `data/` holds the inventory and source files, `runs/` holds experiment results, and `outputs/` holds previews. [Data sources and terms](configs/sources.yaml) · [Acquisition report](docs/acquisition-report.md)

[Project brief](docs/project-brief.txt) · [Research roadmap](docs/PLAN.md) · [Mac benchmarks](docs/benchmark.md) · [Contributor guide](AGENTS.md)
