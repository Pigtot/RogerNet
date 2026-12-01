# RogerNet · Tennis ball forecasting

Pause a tennis clip. Given the ball marks from the last second, where will the ball appear **0.2 or 0.5 seconds later**? RogerNet learns from positions that people marked in match footage. It predicts two points in the camera image. The project also includes a tennis simulator for experiments where the ball’s full path is known.

[Watch the demos](docs/demos/) · [Try the released model](docs/pretrained-model.md) · [Reproduce the benchmark](docs/benchmarks/)

## Watch a forecast arrive

[![A recording of the released model predicting the next ball mark as a simulated track arrives.](docs/demos/ball-forecast.gif)](docs/demos/ball-forecast.mp4)

The recording feeds the trained model one invented ball mark at a time. Watch its forecast first, then see where the next mark lands. A second clip shows simulated players moving and hitting the ball. [Forecast video](docs/demos/ball-forecast.mp4) · [Simulated rally video](docs/demos/simulated-rally.mp4) · [Recording commands and coordinates](docs/demos/)

## Which model came closest on match footage?

We trained four networks three times each. Every network saw the same past ball positions, visibility flags and times. We scored their guesses on the same 43 held-out RacketVision clip groups. Each number is the average distance from a forecast to a human ball mark in a 1920 × 1080 image. **Fewer pixels means a closer guess.**

| Method | 0.2 s ahead | 0.5 s ahead |
| :--- | ---: | ---: |
| **RogerNet transformer** | **85.2 px** | **143.7 px** |
| GRU | 89.3 px | 141.9 px |
| iTransformer adaptation | 83.8 px | 140.4 px |
| TSMixer adaptation | 82.7 px | 136.1 px |
| Keep the ball moving at its recent speed and direction | 129.2 px | 312.1 px |
| Keep the ball at its last position | 135.6 px | 244.3 px |

**RogerNet beat the GRU by 4.1 pixels at 0.2 seconds.** Resampling whole clip groups gave a 95% interval of 2.0 to 6.0 pixels for that advantage. **TSMixer had the lowest mean error at both times**, beating RogerNet by 2.5 and 7.6 pixels. These comparisons apply to the tested network sizes and training settings.

Of 2,941 eligible forecast moments, 1,662 had a visible mark within 0.06 seconds of the short target and 2,010 had one near the longer target. The split kept the dataset’s match IDs apart. The original broadcast identities have yet to be independently verified. [Comparison plot, settings and per-seed scores](docs/benchmarks/) · [Source and scoring rules](docs/forecast-experiments.md)

## What did training look like?

<img src="docs/figures/training-loss.png" width="460" alt="The training loss falls across 25 passes. The validation loss reaches its minimum on pass 23, then rises by the final pass.">

**Fig. 1. Training the released transformer.** Loss is a mistake score. Each epoch is one pass through the training examples. After each pass the model also predicted examples set aside for validation. Epoch 23 had the lowest validation loss, so its weights became `model-v1`. The benchmark table averages three runs, including this checkpoint. [Vector PDF](docs/figures/training-loss.pdf) · [Original log values](docs/figures/data/transformer_epochs.csv)

<img src="docs/figures/heldout-ball-forecast.png" width="460" alt="Five observed ball positions and two forecasts. Dotted lines connect each forecast to the later human mark used to score it.">

**Fig. 2. One held-out forecast.** At 1.12 seconds in clip `match100_000`, the model had seen five ball marks. Its forecasts missed the next scoring marks by 37.6 and 55.4 pixels. The example uses the earliest eligible moment in the first clip with marks at both times. [Vector PDF](docs/figures/heldout-ball-forecast.pdf) · [Coordinates, exact times and plotting commands](docs/figures/)

## Run a first experiment

From the repository root on an Apple Silicon Mac with Homebrew Python 3.12, install the environment once.

```sh
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install -e .
```

This short experiment generates its own tennis shots, trains the models and draws their forecasts.

```sh
.venv/bin/python -m rogernet run configs/m1_smoke.yaml --backend torch --device cpu
```

Open `runs/m1_smoke/latest/figures/m1_fig01_timeline.png` to see where observations end and a prediction begins. For a local match replay, prepare the RacketVision data and run `.venv/bin/python -m rogernet match-view`. [Download and check the data](docs/forecast-experiments.md#m0--which-observations-can-we-trust) · [Replay controls](docs/motion-and-replay.md#read-a-real-match-frame)

## Find your way around

| To… | Open |
| --- | --- |
| Run or change an experiment | [Settings](configs/) · [Experiment runners](src/rogernet/experiments/) |
| Trace a ball mark from input to score | [Data readers](src/rogernet/data/) · [Models](src/rogernet/models/) · [Training](src/rogernet/training/) · [Evaluation](src/rogernet/evaluation/) |
| Rebuild a plot or watch a demo | [Figure code](src/rogernet/plotting/) · [Figure data](docs/figures/) · [Recorded demos](docs/demos/) |
| Explore ball physics or player movement | [Illustrated physics experiment (PDF)](docs/guide/tennis-forecast-lab.pdf) · [Player motion and replay](docs/motion-and-replay.md) |
| Check the implementation | [Tests](tests/) · [Contributor guide](AGENTS.md) · [Mac hardware benchmarks](docs/benchmark.md) |

For personal, non-commercial study. Downloaded datasets, broadcast frames and full experiment runs stay local. [Data sources and terms](configs/sources.yaml) · [Acquisition report](docs/acquisition-report.md) · [Research plan](docs/PLAN.md)
