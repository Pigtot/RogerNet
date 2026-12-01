# How close are the forecasts to the next ball mark?

At a pause in a tennis clip, a model sees the ball marks from the past second. It gets two guesses, one for where the ball will appear 0.2 seconds later and one for 0.5 seconds later. We measure the straight-line distance in pixels from each guess to a later human mark. A smaller distance is better.

**TSMixer had the lowest average error at both times.** At 0.2 seconds, RogerNet beat the GRU by 4.1 pixels and constant velocity by 43.9 pixels. At 0.5 seconds, TSMixer beat RogerNet by 7.6 pixels. These comparisons use the same 43 held-out RacketVision clip groups.

| Method | Learned weights and biases | Error near 0.2 s (px) | Error near 0.5 s (px) |
| --- | ---: | ---: | ---: |
| TSMixer adaptation | 8,386 | **82.7** | **136.1** |
| iTransformer adaptation | 9,090 | 83.8 | 140.4 |
| RogerNet ball transformer | 8,932 | 85.2 | 143.7 |
| GRU | 3,716 | 89.3 | 141.9 |
| Constant velocity | 0 | 129.2 | 312.1 |
| Last position | 0 | 135.6 | 244.3 |

Each score gives equal weight to each scored forecast window. For a learned model, we calculated the distance from each prediction to its label and then averaged those distances across three training runs. Seeds 0, 1 and 2 change the starting weights and the order of training examples. The two simple rules give the same answer in every run. [Scores and intervals](scores.csv) · [Individual runs](per_seed.csv)

## How much did the difference vary across clips?

We subtracted the other method’s error from RogerNet’s error on each **same** window. Negative values favor RogerNet. To see how the mix of clips affects the result, we sampled 43 clip groups with replacement, keeping all of each chosen group’s windows together. We repeated this 10,000 times. The ranges below contain the middle 95% of those estimates. A range that crosses zero leaves the order uncertain.

<img src="network-comparison.png" width="435" alt="Paired pixel errors for the three neural competitors. At 0.2 seconds RogerNet beats the GRU. At 0.5 seconds TSMixer leads RogerNet by 7.6 pixels. The table below gives each interval.">

**Figure 1.** Each dot gives RogerNet’s mean error minus the other network’s mean error. The bars give the 95% range across resampled clip groups. [Vector PDF](network-comparison.pdf) · [Plotting code](../../src/rogernet/plotting/network_benchmark.py)

| RogerNet minus comparator (px) | Near 0.2 s, mean [95% interval] | Near 0.5 s, mean [95% interval] |
| --- | ---: | ---: |
| TSMixer adaptation | +2.5 [+0.2, +4.7] | +7.6 [+4.7, +10.3] |
| iTransformer adaptation | +1.4 [−1.1, +3.8] | +3.3 [+0.6, +5.8] |
| GRU | −4.1 [−6.0, −2.0] | +1.8 [−0.9, +4.3] |
| Constant velocity | −43.9 [−51.2, −36.2] | −168.4 [−186.3, −150.0] |
| Last position | −50.4 [−59.3, −40.9] | −100.6 [−118.0, −82.0] |

Each interval describes one comparison on these clip groups, with the three training runs fixed. The intervals use a separate 95% range for each comparison. Neighboring windows can share frames. Different clip IDs may also come from the same original broadcast. Performance on a new event or camera is still an open question. The project has used this test split in earlier experiments. [Paired results](paired.csv) · [Error sums and label counts by group](group_totals.csv)

## What each method saw

The publisher split the clips into 350 training groups, 38 validation groups and 43 test groups. Each input contains up to eight annotated rows from one second of play. We required at least two visible marks. Every network received four values at each row — the horizontal and vertical offsets from the last visible ball, a visibility flag and the time relative to the pause. Scaling factors came from the training data. The input ended at the pause.

A test window counted toward coverage if it had enough past marks and stayed in one camera shot through the forecast period. We scored a time only if a visible human mark fell within 0.06 seconds of it. At 0.2 seconds that gave **1,662 of 2,941 windows (56.5%)**. At 0.5 seconds it gave **2,010 of 2,941 (68.3%)**. Labels kept their actual frame times. Each clip was 1,920 × 1,080 pixels. [Split counts and data revision](protocol.json) · [Dataset release](https://huggingface.co/datasets/linfeng302/RacketVision/tree/85157ca21faa2abca96d837dd2b963738029bcc8)

- **RogerNet** uses the four-feature model-v1 architecture. Its attention layer learns how strongly earlier visible marks should influence a forecast. **GRU** stands for gated recurrent unit. It updates a small memory as it reads each row. We retrained both models for this comparison. [RogerNet implementation](../../src/rogernet/models/transformer.py) · [GRU implementation](../../src/rogernet/models/rnn.py)
- **iTransformer** treats one feature’s history as a single input to attention. A feature can then use another feature’s history. We used one attention layer with four heads, a width of 32 and a feed-forward width of 64. This tennis version adds a learned label for each of the four input features, uses the project's training-set scaling and predicts two times from the x and y outputs. [Original paper](https://arxiv.org/abs/2310.06625) · [Authors’ implementation](https://github.com/thuml/iTransformer/blob/main/model/iTransformer.py)
- **TSMixer** first combines values from different times and then combines features within each row. Our implementation follows the Time-Series Library’s residual time and feature mixing blocks. We used four blocks of width 80 and took the x and y outputs at the two forecast times. Both adapted networks are trained from scratch. The Time-Series Library includes both families. [TSMixer paper](https://research.google/pubs/tsmixer-an-all-mlp-architecture-for-time-series-forecasting/) · [Reference mixing blocks](https://github.com/thuml/Time-Series-Library/blob/main/models/TSMixer.py) · [Library model list](https://github.com/thuml/Time-Series-Library)
- **Last position** repeats the last visible ball location. **Constant velocity** extends a straight line fit to recent visible locations and their timestamps. The validation set chose two recent marks from the choices two, three and five. [Baseline code](../../src/rogernet/models/baselines.py)

## Training budget and reproduction

Each network used 22,955 training windows with at least one future mark. Training used batches of 128 windows, AdamW with learning rate 0.001 and at most 25 passes through the training data. We kept the weights with the lowest validation loss on 2,518 windows and stopped after six passes without improvement. Loss is the squared difference between a predicted and labeled coordinate, measured after scaling the coordinates. Validation loss averages over labeled targets. Training loss in the log averages the recorded batch losses for that pass. Only the final scoring step converts predictions back to pixels.

Each model family had one fixed configuration under this training budget. The original time-series papers also study other data, inputs and settings. The numbers above measure the compact versions here on sparse tennis marks. [Training settings](../../configs/forecast_benchmark.yaml) · [Learning curves as numbers](epochs.csv) · [Weights, selected epochs and device](training.csv)

First prepare the complete pinned RacketVision tennis release and run the scene-cut probe using the acquisition steps in the forecasting guide. Then run from the repository root. The reported experiment used Python 3.12.16, MLX 0.32.5 in full float32, and an Apple M5 Max. [Data setup](../forecast-experiments.md#m0--which-observations-can-we-trust)

```bash
.venv/bin/python -m rogernet run configs/forecast_benchmark.yaml
```

The command prints a new folder under `runs/forecast_benchmark/`. It contains the exact split IDs, settings, scale factors, environment, weights, per-step logs, test predictions, labels and score tables. Add `--backend torch` to run the PyTorch implementation. Backend-specific starting weights and batch order can change the resulting scores.

To redraw the comparison figure from the published paired differences, run the command below. To draw the same figure from a new run, use `python -m rogernet plot` with the run directory printed by training.

```sh
.venv/bin/python -m rogernet.plotting.network_benchmark
```

To check every published mean and interval using only the small tables included here, run the following from the repository root.

```bash
.venv/bin/pytest -q tests/test_forecast_benchmark.py::test_published_intervals_from_group_totals
```
