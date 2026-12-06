# RogerNet · Tennis ball forecasting

Pause a tennis clip. Given the ball marks from the last second, where will the ball appear **0.2 or 0.5 seconds later**? RogerNet learns from positions that people marked in match footage. It predicts two points in the camera image. The project also includes a tennis simulator for experiments where the ball’s full path is known.

[Open RogerNet Studio for Mac](macos/RogerNet/) · [Open the interactive Colab](https://colab.research.google.com/github/Pigtot/RogerNet/blob/main/docs/demos/notebooks/tennis_forecasts.ipynb) · [Watch real players on court](docs/demos/atp/) · [Explore 13 network diagrams](docs/networks/) · [Print the atlas (PDF)](docs/networks/network-atlas.pdf)

## Watch a forecast on a real court

[![Juan Mónaco and Carlos Berlocq at the 2012 Viña del Mar final, with the ball marks and two RogerNet forecasts drawn over the court.](docs/demos/atp/vina.gif)](docs/demos/atp/vina.mp4)

The translucent ball ribbon starts at the latest observation and passes through the transformer's two predicted positions. The square marks +0.20 seconds and the diamond marks +0.50 seconds. The side graph compares the transformer and GRU on the same observations. Short paths at the players’ feet show where their recent movement would carry them. [Viña del Mar final (MP4)](docs/demos/atp/vina.mp4) · [Novak Djokovic at the 2012 US Open (MP4)](docs/demos/atp/djokovic.mp4) · [Source footage, creators, licences and coordinates](docs/demos/atp/)

Try moving the last ball mark yourself, then run the cell again to see where the transformer and GRU put the ball. A second notebook experiment lets you change launch speed, angle and spin and see the simulated flight in 3D. [Run in Colab](https://colab.research.google.com/github/Pigtot/RogerNet/blob/main/docs/demos/notebooks/tennis_forecasts.ipynb) · [View the notebook on GitHub](docs/demos/notebooks/tennis_forecasts.ipynb)

[Watch the demos](docs/demos/) · [Try v1 or a trained v2](docs/pretrained-model.md) · [Reproduce the benchmark](docs/benchmarks/)

## Which model came closest on match footage?

We trained five networks three times each. Every network saw the same past ball positions, visibility flags and times. The table gives the average distance from each forecast to a human ball mark on 43 held-out clip groups. **Fewer pixels means a closer guess.**

| Method | 0.2 s ahead (px) | 0.5 s ahead (px) |
| :--- | ---: | ---: |
| RogerNet v2 | 78.9 | 131.4 |
| RogerNet v1 | 85.2 | 143.7 |
| TSMixer adaptation | 82.7 | 136.1 |
| iTransformer adaptation | 83.8 | 140.4 |
| GRU | 89.3 | 141.9 |
| Constant velocity | 129.2 | 312.1 |
| Last position | 135.6 | 244.3 |

RogerNet v2 cut the original model’s error by **6.3 pixels at 0.2 seconds** and **12.3 pixels at 0.5 seconds**. Against TSMixer the reductions were 3.8 and 4.7 pixels. Of 2,941 eligible moments, 1,662 had a human mark close enough to score at 0.2 seconds and 2,010 at 0.5 seconds. [Scores, uncertainty intervals and reproduction](docs/benchmarks/)

<img src="docs/benchmarks/network-comparison.png" width="460" alt="Error difference between RogerNet v2 and each other network at two forecast times. Negative values favor v2.">

**Fig. 1. Comparing the same forecasts.** Each horizontal bar shows how the difference varies when whole clip groups are resampled. [Print figure](docs/benchmarks/network-comparison.pdf) · [Paired differences](docs/benchmarks/paired.csv)

## Why did the forecast improve?

TSMixer could give a mark a different weight depending on its place in the sequence. Shuffling visible marks while keeping their timestamps increased TSMixer’s validation error even when it trained on shuffled marks. RogerNet v1 used timestamps to combine all marks into a single summary. V2 keeps the marks in order after attention and measures motion between successive visible marks. Both changes helped when tested separately. [Shuffle experiment](docs/benchmarks/diagnosis/) · [Model changes and validation results](docs/benchmarks/readout/)

<img src="docs/benchmarks/benchmark-training-loss.png" width="460" alt="Actual training and validation loss for RogerNet v2, v1 and TSMixer through each pass over the data, using seed 1.">

**Fig. 2. Training the three models.** Loss measures how far the predicted coordinates are from the marked ones after scaling. Lower is better. The validation curve uses separate clips to select the weights for each model. [Print figure](docs/benchmarks/benchmark-training-loss.pdf) · [Recorded loss values](docs/benchmarks/epochs.csv)

<img src="docs/benchmarks/heldout-ball-forecast.png" width="460" alt="Past ball positions and the scored forecasts for two future times in held-out clip match100_000.">

**Fig. 3. One held-out prediction.** At 1.12 seconds in clip `match100_000`, both models had seen five ball marks. On this example, v1 came closer at both times. Its errors were 37.6 and 55.4 pixels, compared with 47.9 and 73.2 for v2. We kept the example from the first release, selected by clip name and time. [Print figure](docs/benchmarks/heldout-ball-forecast.pdf) · [Coordinates and label times](docs/benchmarks/forecast-example.json) · [Original v1 figures](docs/figures/)

## Watch a forecast arrive

[![A recording of the released model predicting the next ball mark as a simulated track arrives.](docs/demos/ball-forecast.gif)](docs/demos/ball-forecast.mp4)

The recording feeds the released v1 model one invented ball mark at a time. Watch its forecast first, then see where the next mark lands. A second clip shows simulated players moving and hitting the ball. [Forecast video](docs/demos/ball-forecast.mp4) · [Simulated rally video](docs/demos/simulated-rally.mp4) · [Recording commands and coordinates](docs/demos/)

## Explore a saved forecast in 3D

<img src="docs/figures/trajectory-demo/flight-3d.png" width="460" alt="The ball’s observed 3D path ends at a diamond. Forecast dots progress from purple to yellow over the next half second on a simulated court.">

This shot comes from a saved test run on simulated tennis flights. The Viridis scale goes from early (purple) to late (yellow). A companion heatmap shows the difference from the simulator’s true path along each axis, with blue for negative error and red for positive error. [3D flight, signed errors and 45 data rows](docs/figures/trajectory-demo/)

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

[Scripts by task](scripts/README.md) groups replay preparation, scoring and figures. [Retired experiments](src/rogernet/experiments/retired/README.md) explains three approaches that missed their targets. The [Studio research branch](https://github.com/Pigtot/RogerNet/tree/codex/rogernet-studio-research) contains the native replay tools used by the newer studies. It has different playback controls, so the released scoring-frame workflow stays here on main. Private recordings, trained weights and generated study reports stay outside the source checkout. Tests that compare against those local reports run when the files are present.

| To… | Open |
| --- | --- |
| Run or change an experiment | [Settings](configs/) · [Experiment runners](src/rogernet/experiments/) |
| Trace a ball mark from input to score | [Data readers](src/rogernet/data/) · [Models](src/rogernet/models/) · [Training](src/rogernet/training/) · [Evaluation](src/rogernet/evaluation/) |
| Rebuild a plot or watch a demo | [Figure code](src/rogernet/plotting/) · [Figure data](docs/figures/) · [Recorded demos](docs/demos/) |
| Explore ball physics or player movement | [Illustrated physics experiment (PDF)](docs/guide/tennis-forecast-lab.pdf) · [Player motion and replay](docs/motion-and-replay.md) |
| Check the implementation | [Tests](tests/) · [Contributor guide](AGENTS.md) · [Mac hardware benchmarks](docs/benchmark.md) |

For personal, non-commercial study. Downloaded datasets, broadcast frames and full experiment runs stay local. [Data sources and terms](configs/sources.yaml) · [Acquisition report](docs/acquisition-report.md) · [Research plan](docs/PLAN.md)
