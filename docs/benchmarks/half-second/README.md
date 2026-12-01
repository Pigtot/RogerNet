# Which half-second forecaster should we use?

The recommended default is the **epoch 47 Transformer**. It already has a locally verified Core ML export. Both frozen checkpoints cleared the 0.15 loss target on the same held-out forecasts, and the difference between them was small compared with the variation across matches.

| Training cutoff spacing | Selected epoch | Validation loss | Test loss | Mean test miss |
| --- | ---: | ---: | ---: | ---: |
| 65 ms | 47 | 0.14003 | 0.14570 | 104.88 px |
| 120 ms | 52 | 0.13557 | 0.14671 | 106.11 px |

Each model saw up to eight annotated rows from the preceding second, including ball marks, available racket keypoints and elapsed time. Each made a single forecast for 0.5 seconds ahead. The training runs used the same seed (42), architecture and optimizer. The 65 ms grid provided 31,180 training windows and the 120 ms grid provided 17,454 before horizontal reflection. We selected the checkpoint for each run by its half-second validation loss.

## How close were the predictions?

We scored 863 validation cutoffs from 38 supplied match IDs and 993 test cutoffs from 43 IDs. Both models were evaluated on the original seven-horizon cutoff grid, which required five seconds of the same camera shot to remain. At 993 of the 1,411 eligible test cutoffs there was a visible manual ball mark within 60 ms of the requested time. For each scored prediction, we divided horizontal and vertical pixel errors by the original training scales (266.21 and 243.22 pixels), squared them and averaged across both coordinates and all forecasts. The pixel miss is the straight-line distance between predicted and labeled positions.

Epoch 52 scored **0.00101 higher in loss** and missed by **1.24 more pixels** on average. We paired forecasts by clip and cutoff frame, verified the scoring coordinates matched, and resampled whole match IDs 50,000 times. The 95% interval for epoch 52 minus epoch 47 was **−0.00817 to +0.01101** in loss and **−1.98 to +4.71 pixels** in mean miss. Epoch 47 had lower loss on 21 match IDs and epoch 52 on 22. Neither checkpoint showed a consistent advantage across matches. These intervals describe variation across match IDs for the two fixed checkpoints. [Paired test results](paired_heldout.json)

The repository's five-network benchmark uses ball-only inputs, three training seeds and 2,010 scored half-second test cases. Its leaderboard answers a different comparison. [Five-network benchmark](../README.md)

## What helped during training?

The earlier seven-horizon run scored 0.17943 on the same half-second validation cases. The specialist reached 0.14003. In a controlled comparison with identical starting weights and training examples, switching from seven active targets to one moved loss from 0.14794 to 0.13976. Adding late-rally windows at the 120 ms spacing moved loss from 0.14218 to 0.13557. Increasing sampling frequency after that added 13,726 windows but only 171 distinct manual target marks.

<img src="half_second_ablation.png" width="390" alt="Paired reductions in validation loss. The full recipe improved loss by 0.0394. Uncertainty intervals for each individual change cross zero.">

**Figure 1.** Points to the right of zero indicate lower validation loss after the change. Lines give 95% intervals from resampling 38 match IDs. The top row compares two complete recipes with different seeds. The other rows compare individual changes with their own controls and use one seed per pair. The individual intervals include zero. [Print figure](half_second_ablation.pdf) · [Numbers and controls](paired_effects.csv)

## Reproduce the comparison

With the verified RacketVision tennis data, inventory and video probes present, run from the repository root. Each command below trains a new model in its own directory. The live runner records the per-epoch losses and writes a static 3D loss-surface figure after every epoch.

```bash
.venv/bin/python scripts/live_descent.py runs/half_second_65ms --training-stride 0.065
.venv/bin/python scripts/live_descent.py runs/half_second_120ms --training-stride 0.12
.venv/bin/python scripts/compare_half_second.py runs/half_second_65ms runs/half_second_120ms
```

On macOS, double-click `scripts/live_descent.command` to open the default training run in Terminal with the native figure viewer. [Training recipe](../../../src/rogernet/experiments/half_second.py) · [Checkpoint comparison](../../../scripts/compare_half_second.py)
