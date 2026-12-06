# Fine-tuning the three longest ball forecasts

RogerNet kept the current weights. Fine-tuning the position Transformer reduced the mean miss from **230.45 to 229.25 pixels** on 38 validation match groups. The gain of **0.52%** fell below the required 2%. This experiment stopped before opening the official test predictions or labels. All shorter forecasts and the released models remain unchanged.

| Lead | Visible validation targets | Current miss | Best fine-tuned blend |
| --- | ---: | ---: | ---: |
| 3 seconds | 678 | 226.18 px | 223.93 px |
| 4 seconds | 696 | 225.78 px | 225.44 px |
| 5 seconds | 665 | 239.40 px | 238.37 px |

Each score measures straight-line distance to the human ball mark at 1920 × 1080. The summary weights the three leads equally. These are endpoint forecasts from observed human marks. They do not measure detection or the entire path between endpoints.

## What changed during training

The experiment started from the app’s trained position checkpoint and used the most recent second of recorded ball history. Of 11,458 prefixes from 350 training groups, 10,133 had a visible target at one or more of these leads. Missing targets contributed no loss. No training group appeared in validation.

Three 32-epoch CPU runs updated the Transformer weights directly using masked Euclidean distance, AdamW and moving averages of the weights. Two runs also reflected the court horizontally. We compared 480 combinations of checkpoint, reflection and blending on validation. The best averaged the original forecast and epoch 25 of the unreflected run with learning rate 0.00015. Reloading its frozen weights reproduced each validation mean within 0.001 px. The starting checkpoint and deployed Core ML outputs differed by at most 0.00025 px per coordinate on these leads.

Advancement required at least 2% lower mean error, a lower three-second miss and no lead more than 2% worse. None qualified. Any qualifying choice would have needed to repeat those gains on the official test. Selection on these same validation groups can make even the small observed gain look optimistic.

[Training and gated scoring](../../src/rogernet/experiments/retired/ball_tail_finetune.py)

## Reproduce

Use the original position checkpoint and the train and validation prefix files from the [native replay preparation](long-ball-calibration.md). Only its `prepare` step and native executable are needed. Supply a new output directory.

```sh
nice -n 15 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -m rogernet.experiments.retired.ball_tail_finetune select \
  --cache outputs/ball-rally-context --out outputs/replay-ball-finetune
.venv/bin/pytest -q tests/test_ball_tail_finetune.py
```

A later stability study trained on paired histories and qualified a private model for steadier updates. The accuracy rejection above applies to the single-history experiment.
