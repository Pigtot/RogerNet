# RogerNet | Tennis Forecast Lab

Pause a tennis rally as the ball crosses the net. From the positions you’ve already seen, where would you put the ball a fifth of a second later? RogerNet tests that question in real match footage and in a simulator where the full flight is known. It also explores what happens when a player can choose between several returns.

![Four RogerNet experiments connect simulated flights, human ball labels, simulated rallies and estimated player poses to the question each can answer.](docs/diagrams/project-map.png)

Each row starts with the evidence available to that experiment. A simulated flight has a known path through space. In a broadcast, human labels locate the ball in the picture, while software estimates the players’ poses. [Printable project map](docs/diagrams/project-map.pdf)

## Choose an experiment

| If you want to… | Start here |
| --- | --- |
| **Try the trained model** on a few invented ball positions | [Pretrained ball forecaster](docs/pretrained-model.md) · Load the weights and get a forecast without downloading match footage. |
| **See whether physics helps** predict a ball in flight | [Illustrated guide (PDF)](docs/guide/tennis-forecast-lab.pdf) · Follow a simulated shot from the first noisy observations to the final error. |
| **Compare predictions with human ball marks** in held-out matches | [Ball forecasting experiments](docs/forecast-experiments.md) · Reproduce the real-video comparison, including how often a target could be scored. |
| **Explore player motion or a possible return** | [Players, rackets and rally replay](docs/motion-and-replay.md) · Try a synthetic swing, compare several rally continuations, or inspect a local match frame. |

## How a real forecast earns a score

![Timeline showing past observations, the forecast cutoff and two guesses. A human mark near 0.2 seconds supports scoring the first guess. The second has no nearby mark.](docs/diagrams/forecast-cutoff.png)

Imagine a person marks the ball 0.22 seconds after you pause. That mark falls within the experiment’s 0.06-second allowance for the 0.20-second guess, so its distance from the guess counts. If no mark falls near 0.50 seconds, that guess has no score. [Printable timeline](docs/diagrams/forecast-cutoff.pdf)

In two runs on the same held-out clips, the ball-only transformer missed by **83–86 pixels** on average near 0.2 seconds. Extending the ball’s last estimated speed and direction missed by **129 pixels**. A human mark supported scoring 1,662 of 2,941 eligible windows at that horizon. [Experiment settings, results and coverage](docs/forecast-experiments.md#m2--where-will-the-ball-appear-in-a-broadcast)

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
