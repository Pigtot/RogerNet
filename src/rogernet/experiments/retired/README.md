# Retired ball experiments

These candidates fell short of the improvement required to replace the existing model. Each report summarizes the measured results and gives the command to reproduce them. The modules now run under `rogernet.experiments.retired`.

| Trial | Why the existing model stayed |
| --- | --- |
| [Extra rally history](../../../../docs/benchmarks/long-ball-calibration.md) | Mean error fell by 0.58% on test matches. The target was 2%. |
| [Fine-tuning long forecasts](../../../../docs/benchmarks/long-ball-finetune.md) | Validation error fell by 0.52%. The trial stopped before testing. |
| [Training with interpolated marks](../../../../docs/benchmarks/interpolated-transformer.md) | Filling a missing past mark helped reconstruct the past. Half-second forecast error changed from 103.09 to 103.03 pixels on validation. |

Active studies use [shared checkpoint loading and scoring](../long_ball.py). Keep new dependencies out of this folder so the old comparisons remain reproducible.
