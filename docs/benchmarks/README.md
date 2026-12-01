# How close are the forecasts to the next ball mark?

For the two ball-and-racket specialists, see the [paired half-second checkpoint comparison](half-second/).

At a pause in a tennis clip, a model sees the ball marks from the past second. It gets two guesses, one for where the ball will appear 0.2 seconds later and one for 0.5 seconds later. We measure the straight-line distance in pixels from each guess to a later human mark. A smaller distance is better.

**RogerNet v2 averaged 78.9 pixels at 0.2 seconds and 131.4 pixels at 0.5 seconds.** The table compares all five networks and two simple rules on the same 43 held-out groups. RogerNet v2 had the lowest mean error at both times and led TSMixer in each of the three training seeds. The old models reproduced their original predictions on every test window. [Original benchmark](https://github.com/Pigtot/RogerNet/tree/f980dd5831d42cbc665d8155835caf65ad80976c/docs/benchmarks)

| Method | Learned weights and biases | Near 0.2 s (px) | Near 0.5 s (px) |
| --- | ---: | ---: | ---: |
| RogerNet v2 | 10,248 | 78.9 | 131.4 |
| RogerNet v1 | 8,932 | 85.2 | 143.7 |
| TSMixer adaptation | 8,386 | 82.7 | 136.1 |
| iTransformer adaptation | 9,090 | 83.8 | 140.4 |
| GRU | 3,716 | 89.3 | 141.9 |
| Constant velocity | 0 | 129.2 | 312.1 |
| Last position | 0 | 135.6 | 244.3 |

Each score gives equal weight to each scored forecast window. For a learned model, we calculated the distance from each prediction to its label and then averaged those distances across three training runs. Seeds 0, 1 and 2 change the starting weights and the order of training examples. The two simple rules give the same answer in every run. [Scores and intervals](scores.csv) · [Individual runs](per_seed.csv)

## Why did TSMixer beat the first RogerNet?

The two models could use time in different ways. RogerNet v1 combined all visible marks into one summary. If we shuffled complete rows and kept each timestamp with its ball position, its forecasts stayed within 0.001 pixels of the originals. TSMixer could learn a different weight for each place in the sequence. To test whether that helped, we trained it again with the visible marks shuffled in **both training and validation**. It still received every position and timestamp. Its validation error rose by **6.9 pixels at 0.2 seconds and 11.7 pixels at 0.5 seconds**. The paired 95% intervals for those increases were 5.5–8.4 and 9.2–14.1 pixels. The two original models were nearly tied at 0.2 seconds on validation. TSMixer led by 5.9 pixels at 0.5 seconds. This experiment supports chronological order as one reason for TSMixer’s advantage in this task. [Controlled experiment and results](diagnosis/)

RogerNet v2 keeps one place for each of the eight past rows after attention. It also computes how far the ball moved horizontally and vertically per unit of time since its previous visible mark. All of these values come from the original four inputs. On validation clips, changing the readout alone brought the half-second error from 138.8 to 133.1 pixels. Adding only the motion calculation gave 130.0 pixels. Using both gave 125.8 pixels. Giving v1 a larger prediction layer gave 137.3 pixels. We selected the design with both changes using the validation scores, then froze it before the test rerun. [Selection rule, model sizes and all three seeds](readout/)

## How much did the difference vary across clips?

We subtracted the other method’s error from RogerNet’s error on each **same** window. Negative values favor RogerNet. To see how the mix of clips affects the result, we sampled 43 clip groups with replacement, keeping all of each chosen group’s windows together. We repeated this 10,000 times. The ranges below contain the middle 95% of those estimates. A range that crosses zero leaves the order uncertain.

<img src="network-comparison.png" width="460" alt="Paired error differences between RogerNet v2 and four other networks, with one interval at each forecast time. The values are in the table below.">

**Figure 1.** A point to the left of zero favors v2. The horizontal bar is the 95% interval for the difference after resampling clip groups. V2’s advantage over TSMixer was 3.8 pixels (2.4–5.2) at 0.2 seconds and 4.7 pixels (3.0–6.4) at 0.5 seconds. [Vector PDF](network-comparison.pdf) · [Plotting code](../../src/rogernet/plotting/network_benchmark.py)

| RogerNet v2 minus comparator (px) | Near 0.2 s, mean [95% interval] | Near 0.5 s, mean [95% interval] |
| --- | ---: | ---: |
| RogerNet v1 | −6.3 [−8.6, −4.2] | −12.3 [−14.9, −9.4] |
| TSMixer adaptation | −3.8 [−5.2, −2.4] | −4.7 [−6.4, −3.0] |
| iTransformer adaptation | −5.0 [−6.7, −3.2] | −9.0 [−11.2, −6.8] |
| GRU | −10.4 [−12.5, −8.1] | −10.5 [−12.6, −8.5] |
| Constant velocity | −50.3 [−57.8, −42.2] | −180.6 [−199.0, −161.9] |
| Last position | −56.7 [−65.6, −47.2] | −112.8 [−130.9, −93.7] |

Each interval describes one comparison on these clip groups, with the three training runs fixed. The intervals use a separate 95% range for each comparison. Neighboring windows can share frames. Different clip IDs may also come from the same original broadcast. Performance on a new event or camera is still an open question. The original comparison on this test split prompted the redesign. The validation study used only training and validation clips. This rerun measures progress on a previously used test split. [Paired results](paired.csv) · [Error sums and label counts by group](group_totals.csv)

## What happened during training?

<img src="benchmark-training-loss.png" width="460" alt="Recorded training and validation losses for seed 1 of RogerNet v2, RogerNet v1 and TSMixer on a shared scale.">

**Figure 2.** Loss is a mistake score computed after the coordinates are scaled. Every point comes from a recorded training epoch, one pass through the training data. The solid curve follows training and the dashed curve follows validation. [Vector PDF](benchmark-training-loss.pdf) · [All epochs and seeds](epochs.csv)

## What each method saw

The publisher split the clips into 350 training groups, 38 validation groups and 43 test groups. Each input contains up to eight annotated rows from one second of play. We required at least two visible marks. Every network received four values at each row — the horizontal and vertical offsets from the last visible ball, a visibility flag and the time relative to the pause. Scaling factors came from the training data. The input ended at the pause.

A test window counted toward coverage if it had enough past marks and stayed in one camera shot through the forecast period. We scored a time only if a visible human mark fell within 0.06 seconds of it. At 0.2 seconds that gave **1,662 of 2,941 windows (56.5%)**. At 0.5 seconds it gave **2,010 of 2,941 (68.3%)**. Labels kept their actual frame times. Each clip was 1,920 × 1,080 pixels. [Split counts and data revision](protocol.json) · [Dataset release](https://huggingface.co/datasets/linfeng302/RacketVision/tree/85157ca21faa2abca96d837dd2b963738029bcc8)

- **RogerNet v1 and v2** use one attention layer with four heads to combine information from visible marks. V1 reads a single summary vector. V2 reads the ordered marks and includes motion measured from past positions. **GRU** stands for gated recurrent unit. It updates a small memory as it reads each row. [RogerNet implementation](../../src/rogernet/models/transformer.py) · [GRU implementation](../../src/rogernet/models/rnn.py)
- **iTransformer** treats one feature’s history as a single input to attention. A feature can then use another feature’s history. We used one attention layer with four heads, a width of 32 and a feed-forward width of 64. This tennis version adds a learned label for each of the four input features, uses the project's training-set scaling and predicts two times from the x and y outputs. [Original paper](https://arxiv.org/abs/2310.06625) · [Authors’ implementation](https://github.com/thuml/iTransformer/blob/main/model/iTransformer.py)
- **TSMixer** first combines values from different times and then combines features within each row. Our implementation follows the Time-Series Library’s residual time and feature mixing blocks. We used four blocks of width 80 and took the x and y outputs at the two forecast times. Both adapted networks are trained from scratch. The Time-Series Library includes both families. [TSMixer paper](https://research.google/pubs/tsmixer-an-all-mlp-architecture-for-time-series-forecasting/) · [Reference mixing blocks](https://github.com/thuml/Time-Series-Library/blob/main/models/TSMixer.py) · [Library model list](https://github.com/thuml/Time-Series-Library)
- **Last position** repeats the last visible ball location. **Constant velocity** extends a straight line fit to recent visible locations and their timestamps. The validation set chose two recent marks from the choices two, three and five. [Baseline code](../../src/rogernet/models/baselines.py)

## Training budget and reproduction

Each network used 22,955 training windows with at least one future mark. Training used batches of 128 windows, AdamW with learning rate 0.001 and at most 25 passes through the training data. We kept the weights with the lowest validation loss on 2,518 windows and stopped after six passes without improvement. Loss is the squared difference between a predicted and labeled coordinate, measured after scaling the coordinates. Validation loss averages over labeled targets. Training loss in the log averages the recorded batch losses for that pass. We converted the predictions back to pixels to score their distance from the human marks.

The four original networks kept their published configurations. RogerNet v2 also had a separate validation study to select its design. The per-fit training budget stayed the same. V2 has 10,248 learned parameters, compared with 8,932 in v1 and 8,386 in TSMixer. The original time-series papers also study other data, inputs and settings. The numbers above measure the compact versions here on sparse tennis marks. [Training settings](../../configs/forecast_benchmark.yaml) · [Learning curves as numbers](epochs.csv) · [Weights, selected epochs and device](training.csv)

First prepare the complete pinned RacketVision tennis release and run the scene-cut probe using the acquisition steps in the forecasting guide. Then run from the repository root. The reported experiment used Python 3.12.16, MLX 0.32.5 in full float32, and an Apple M5 Max. [Data setup](../forecast-experiments.md#m0--which-observations-can-we-trust)

```bash
.venv/bin/python -m rogernet run configs/forecast_benchmark.yaml
```

The command prints a new folder under `runs/forecast_benchmark/`. It contains the exact split IDs, settings, scale factors, environment, weights, per-step logs, test predictions, labels and score tables. Add `--backend torch` to run the PyTorch implementation. Backend-specific starting weights and batch order can change the resulting scores.

To redraw the figures from the compact tables and example coordinates, run the command below. To extract the example and draw the figures in a new run, pass `--from-run` and the run directory printed by training. The example uses the first clip by name and its earliest cutoff with scoring marks at both horizons. [Saved example and provenance](forecast-example.json) · [Try the trained v2 model](../pretrained-model.md#try-the-revised-forecaster-after-training)

```sh
.venv/bin/python -m rogernet.plotting.network_benchmark
```

To check every published mean and interval using only the small tables included here, run the following from the repository root.

```bash
.venv/bin/pytest -q tests/test_forecast_benchmark.py::test_published_intervals_from_group_totals
```
