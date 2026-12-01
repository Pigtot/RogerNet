# Why did ordered ball marks help TSMixer?

Pause a rally and write down the last six ball positions and their times. Then rearrange those six entries. **TSMixer learned more accurate forecasts when it could count on the marks arriving in time order.** RogerNet v1 used the time attached to each mark. Changing their order barely moved its predictions.

## Keep the marks, change their order

We scored the same 1,520 validation targets near 0.2 seconds and 1,795 near 0.5 seconds, from 38 supplied match groups. Each number is the mean distance from a forecast to the later human mark, in pixels. We averaged errors across three training seeds.

| Network | Order during training | Order during validation | Error near 0.2 s (px) | Error near 0.5 s (px) |
| --- | --- | --- | ---: | ---: |
| RogerNet v1 | Time order | Time order | 80.9 | 138.8 |
| RogerNet v1 | Time order | Shuffled | 80.9 | 138.8 |
| TSMixer | Time order | Time order | 81.0 | 132.9 |
| TSMixer | Time order | Shuffled | 189.9 | 316.9 |
| TSMixer | Shuffled | Shuffled | 87.9 | 144.7 |

**Retraining matters.** TSMixer recovered much of its accuracy when it learned on shuffled inputs. Even with that practice, its error increased by **6.9 px** near 0.2 s (95% interval 5.5 to 8.4) and **11.7 px** near 0.5 s (9.2 to 14.1), compared with normal training. On the original, ordered validation inputs, the two models were close at 0.2 s. At 0.5 s TSMixer led v1 by 5.9 px (2.9 to 8.6). [Validation scores](validation.csv) · [Paired differences and intervals](paired.csv) · [Scores for each seed](per_seed.csv)

The experiment shuffles only visible rows within each input window. Their time, position and visibility travel together. The last observed position still sets the starting point for each forecast. We keep missing rows, future labels, training examples, starting weights for each seed and training settings fixed across the two TSMixer training conditions. Training uses 22,955 windows. Each window gets one random order that stays fixed across passes and seeds. Training and validation use separate random streams. [Selected training passes and losses](shuffled_training.csv)

## Which time cues did the original networks use?

RogerNet v1 uses one learned summary token to combine the visible rows. Its attention can use each mark’s timestamp. Moving a complete row leaves the summary unchanged apart from rounding in the computer’s calculations. Shuffling rows moved its forecasts by at most **0.0003 px** on the scored examples. TSMixer learns different weights for different row positions. When we gave every visible mark the same timestamp while keeping the original row order, v1's error at 0.5 s rose from 138.8 to 284.5 px. TSMixer’s rose from 132.9 to 146.6 px. This artificial input helps identify which cues the fitted models use. [RogerNet attention](../../../src/rogernet/models/mlx_models.py) · [TSMixer time mixing](../../../src/rogernet/models/mlx_time_series.py)

We also changed only the timestamps on missing rows to the padding value (the start of the one-second window). RogerNet v1 skips those rows, and its forecasts stayed identical. TSMixer reads the full array, and its 0.5 s error rose by 3.0 px (1.8 to 4.3). Access to row order is one measured advantage under this training budget. The architectures also differ in how they handle missing rows and combine coordinates.

As a separate check on ordinary, ordered inputs, we used the last three visible marks to measure a turn in the image. On 259 targets near 0.5 s where the direction changed by more than 90°, TSMixer averaged 12.0 px less error than v1. On 1,515 targets with smaller turns or exactly 90°, its lead was 5.1 px. A turn in the image can have several causes. The other 21 targets had fewer than three marks. [Counts, mean errors and intervals by turn](turns.csv)

## How to reproduce the comparison

The intervals come from 10,000 draws of whole validation match groups, keeping predictions paired on the same targets. They describe variation across those groups with these three training seeds and this shuffle fixed. We used validation loss to select training checkpoints, so these scores describe model development. Held-out benchmark scores are reported separately. [Benchmark results and scoring rules](../README.md)

With the Python environment and pinned RacketVision data ready, run the full MLX benchmark. Replace the example timestamp below with the run folder it prints. Both the original four-model run and the newer benchmark with a model named `RogerNet v1` are supported. The diagnostic reads the saved settings, scaling factors and validation-selected weights. It opens only the training and validation clips, then writes new checkpoints, per-step logs and the five small tables above. [Environment setup](../../../README.md#run-a-first-experiment) · [Benchmark data setup](../../forecast-experiments.md#m0--which-observations-can-we-trust) · [Diagnostic source](../../../src/rogernet/experiments/slot_order.py)

```bash
.venv/bin/python -m rogernet run configs/forecast_benchmark.yaml --backend mlx
.venv/bin/python -m rogernet.experiments.slot_order --run runs/forecast_benchmark/20261201-012956-724055
```

The published tables use source run `20261201-012956-724055` on RacketVision revision `85157ca21faa2abca96d837dd2b963738029bcc8`. The data checks recover the saved training scale factors and validation loss for each of the six original checkpoints before comparing predictions.
