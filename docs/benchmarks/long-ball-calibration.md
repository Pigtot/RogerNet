# Testing extra rally history at three to five seconds

RogerNet kept its current long-range model. The strongest challenger trimmed the average miss by 2.17% on validation and 0.58% on the separate test. Before scoring, we required at least 2% on both splits, a smaller miss at three seconds and at most a 2% increase at any of the three leads. Full candidate grid, hashes and test scores are stored locally.

| Seconds ahead | Visible test targets | Current model | Challenger | 95% interval for change in mean miss |
|---|---:|---:|---:|---:|
| 3 | 741 | 246.6 px | 246.1 px | −7.6 to +7.9 px |
| 4 | 760 | 255.7 px | 254.0 px | −8.9 to +5.7 px |
| 5 | 734 | 247.4 px | 245.2 px | −8.0 to +3.5 px |

All errors use 1920×1080 image coordinates. Negative changes favor the challenger. Resampling the 43 test match groups 10,000 times gave an equal-lead mean difference interval from −7.01 to +4.50 pixels. The result is compatible with a small gain or loss.

## What the challenger saw

The experiment replayed the app’s seven real Core ML outputs, including the half-second specialist, on 11,458 prefixes from 350 RacketVision training groups. Human ball marks at and before the cutoff supplied the inputs. A later visible mark supplied each scored target. These tests isolate forecasting with measured histories.

The first family tried to correct errors using up to one second of motion and all seven forecasts. Its best validation mean was 228.28 pixels, against 230.45 for the shipped model. The second family added up to five seconds of same-shot history, including past reversals and similar earlier movement. Among 38 disjoint validation groups, the best combination used 75% of a boosted-tree location and 25% of RogerNet’s original location. It averaged 225.45 pixels.

Only this frozen combination entered the test. The test groups were disjoint from the training and validation groups. Earlier RogerNet studies have reported results on this same official split. No further model choice used these test results.

## Reproduce on the project Mac

Start with the inventoried RacketVision release and the matching compiled app models. The program refuses the test step after a failed validation gate. [Native output exporter](https://github.com/Pigtot/RogerNet/tree/codex/rogernet-studio-research/macos/RogerNet/Tools/export_ball_prefix_predictions.swift) · [Selection and paired scoring](../../src/rogernet/experiments/retired/ball_tail_calibration.py)

```sh
for study in one-second rally; do
  out="outputs/reproduce-long-ball/$study"
  mkdir -p "$out"
  xcrun swiftc -O macos/RogerNet/RogerNet/Inference/BallForecaster.swift \
    macos/RogerNet/Tools/export_ball_prefix_predictions.swift -o "$out/export-prefixes"
  .venv/bin/python -m rogernet.experiments.retired.ball_tail_calibration prepare --work "$out"
  if [ "$study" = rally ]; then
    .venv/bin/python -m rogernet.experiments.retired.ball_tail_calibration context --work "$out"
  fi
  .venv/bin/python -m rogernet.experiments.retired.ball_tail_calibration select --work "$out"
done
.venv/bin/python -m rogernet.experiments.retired.ball_tail_calibration prepare-test --work outputs/reproduce-long-ball/rally
.venv/bin/python -m rogernet.experiments.retired.ball_tail_calibration test --work outputs/reproduce-long-ball/rally
```

A [separate Transformer fine-tuning experiment](long-ball-finetune.md) updated the learned weights directly and stopped at validation.
