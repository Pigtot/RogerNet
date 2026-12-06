# Does interpolating earlier marks help the ball Transformer?

An interpolated past mark helped reconstruct where the ball had been. Training the Transformer on those estimates did little to improve where it said the ball would go. The local app therefore keeps its existing half-second specialist. The first-flight solver uses that specialist’s prediction as one clue about a shot.

## What we hid

We used the official RacketVision split and the 863 fixed validation forecasts used for the shipping ball-only specialist. In each one-second observation history we hid one interior visible mark, when available. Its two immediate neighbors had to be visible, strictly ordered, and already observed before the forecast. We estimated the hidden position using the fraction of elapsed time between its neighbors. The first and last measured positions never moved. We supplied no later ball or racket information. Actual future marks remained the scoring targets.

With a total neighbor-to-neighbor span of at most 0.30 seconds there were **zero eligible examples** in both the training and validation sets. The annotation times showed that two successive intervals generally span 0.36–0.40 seconds. Before using forecast errors to choose any setting, we repeated the experiment with a 0.40-second maximum. This limit is specific to the sparse reviewed data. Within the 863 validation histories, 820 qualified. The hidden point was **39.7 pixels** from the interpolated position on average, compared with **107.3 pixels** from repeating the earlier mark. The 95th percentile interpolation error was 114.9 pixels. Nearby windows can reuse a mark. These results describe overlapping forecast histories, not 820 separate rallies.

## What we trained

We fine-tuned the output layer of the same ball-only Transformer twice. The control saw unmodified histories. The candidate also practiced on the reconstructed histories. Both began from the shipping checkpoint, kept the encoder fixed, used identical update order, seed and learning rate, and chose the epoch with the lowest validation distance on original inputs. Training used 8,545 forecasts, of which 8,248 supported reconstruction. The app would continue to supply measured inputs at inference. A candidate needed at least 2% improvement in both clean validation distance and normalized squared error and could not worsen distance on reconstructed inputs. It also had to improve on the unmodified training control.

| Half-second estimate | Mean miss on original input (863) | Normalized squared error | Mean miss on reconstructed input (820) |
|---|---:|---:|---:|
| Shipping specialist | 103.09 px | 0.14705 | 121.71 px |
| Fine-tune on original input | 102.97 px | 0.14723 | 124.69 px |
| Fine-tune with interpolated input | 103.03 px | 0.14721 | 121.95 px |

The small change on original inputs missed the acceptance criterion. Neither candidate was installed. This experiment did not open test labels. It tests half-second image positions, not contact timing, landing accuracy, or three-second rally paths. [Training and reconstruction](../../src/rogernet/experiments/retired/interpolated_half.py)

Reproduce on the project Mac with a fresh output directory.

```sh
nice -n 15 .venv/bin/python -m rogernet.experiments.retired.interpolated_half --max-gap 0.4 --out runs/interpolated_half/repeat
.venv/bin/pytest -q tests/test_interpolated_half.py
```
