# Figures from the forecasting experiments

The training-loss and held-out image figures follow one transformer from training to a prediction in a held-out tennis clip. Both use the run that produced the public `model-v1` weights. [Checkpoint and settings](../pretrained-model.md) · [RacketVision data source](../../configs/sources.yaml)

The gallery also includes a simulated 3D test flight and the thirteen network schematics. [3D flight and signed errors](trajectory-demo/) · [Network diagrams](../networks/) · [Print all 13 diagrams (PDF)](../networks/network-atlas.pdf)

## How did forecast loss change?

<img src="training-loss.png" width="460" alt="Over 25 epochs, training loss fell from 0.706 to 0.342. Validation loss fluctuated and reached its lowest value of 0.361 at epoch 23.">

**Figure 1.** Loss is a mistake score. Each epoch is one pass through 22,955 training windows, where each window gives the model up to one second of past ball marks. After each pass, the trainer checked 2,518 separate validation windows and saved the weights with the lowest validation loss, shown by the open square. [Vector PDF](training-loss.pdf) · [Original epoch log](data/transformer_epochs.csv)

The trainer scored the 0.2 s and 0.5 s forecasts wherever a human ball mark was available. It divided each horizontal and vertical error by the corresponding scale learned from training data, then squared the errors and averaged them. This gives a unitless score. The solid line shows the mean of the batch losses during each pass. The dashed line scores all visible validation targets with the weights at the end of that pass. [Loss and logging code](../../src/rogernet/training/train_mlx.py)

## Where did the ball appear?

<img src="heldout-ball-forecast.png" width="460" alt="Five past ball marks lead to two forecasts. The short forecast misses its later mark by 37.6 pixels, and the longer forecast misses by 55.4 pixels.">

**Figure 2.** At 1.12 s in clip `match100_000`, the model had seen the five marks shown as circles. Each dotted line joins a forecast square to the cross used to score it. The axes show a crop of the 1920 × 1080 image coordinate system, with vertical position increasing toward the bottom of the image. [Vector PDF](heldout-ball-forecast.pdf) · [Coordinates, times and source hashes](data/run.json)

| Requested time after cutoff | Time of scoring mark | Distance from forecast to mark |
| ---: | ---: | ---: |
| 0.20 s | 0.16 s | 37.6 px |
| 0.50 s | 0.56 s | 55.4 px |

The test split contained 954 windows with a visible mark within 0.06 s of each requested time. The example uses the first clip in alphabetical order and the earliest qualifying window in that clip. Across all 43 held-out clips, the model averaged 85.5 px on 1,662 scored windows near 0.2 s and 142.2 px on 2,010 near 0.5 s. The dataset supplied the match IDs used for splitting. [Test protocol and comparison models](../forecast-experiments.md)

## How far did a forecast miss in three dimensions?

<img src="trajectory-demo/flight-3d.png" width="460" alt="A half-second of predicted 3D positions changes from purple to yellow above a simulated singles court.">

This saved M1 test example follows one simulated flight. Grey dots show the noisy observations available to the transformer. Viridis colours show elapsed forecast time from purple to yellow. The distance along and across the court and the ball’s height are in metres. [Vector PDF](trajectory-demo/flight-3d.pdf) · [Source run and coordinates](trajectory-demo/)

<img src="trajectory-demo/signed-errors.png" width="460" alt="A blue-to-red heatmap shows predicted minus true position along three axes over 25 future times.">

The companion Coolwarm heatmap subtracts the simulator’s true position from the forecast. Blue is negative and red is positive, with zero at the centre. At half a second, this forecast went 17.3 cm too far downcourt and 2.0 cm too high. [Vector PDF](trajectory-demo/signed-errors.pdf) · [45 timestamped rows](trajectory-demo/flight.csv)

## Redraw the figures

From the repository root, the following command reads the small CSV and JSON files in this folder and writes the training-loss and held-out-image figures. It requires the project Python environment. All ball positions come from the saved numerical records.

```sh
.venv/bin/python -m rogernet.plotting.release_figures
```

To repeat the extraction on the machine that holds the original run, use the command below. It writes the figures and their source data under the run's `figures/publication/` folder. The exporter checks the test split membership before copying coordinates. The JSON includes SHA-256 hashes of the original prediction archive, epoch log and released checkpoint, so a reader with the run can check each file. [Extraction and plotting code](../../src/rogernet/plotting/release_figures.py)

```sh
.venv/bin/python -m rogernet.plotting.release_figures \
  --from-run runs/m2_racketvision/20261130-234523-591320_seed1
```
