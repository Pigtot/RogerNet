# Rally Continuation: status and commands

The rally code lives in `src/rogernet/rally/` and the tests in `tests/test_rally.py`.
The forecasts and the scientific figures can both be reproduced from local files.

## Milestones
| # | What | Command | Status |
|---|---|---|---|
| R1 | One coherent synthetic continuation (A, B, ball, cutoff), saved before rendering | `.venv/bin/python -m rogernet rally demo --k 1 --seed 0` | done |
| R2 | 3 unweighted sampled continuations (procedural, event-based, ≤3 contacts, 3 s), renderer: overview, storyboards, 3D, held-out comparison, PDF | `.venv/bin/python -m rogernet rally demo --k 3 --seed 0` | done |
| R3 | Learned joint transformer (K=3 and K=1, trained in MLX, evaluated in PyTorch on MPS) vs GRU, constant velocity and procedural baselines; NLL, calibration, contact split, input-removal test | `.venv/bin/python -m rogernet rally train configs/rally_joint.yaml --seed 0` | full run saved in `runs/rally_joint/latest/` |
| R4 | Learned shot model (MLX mixture density network) + physics + running model across ≤3 future contacts; open-loop vs updated forecasts; next-contact timing/location; point-end outcomes | `.venv/bin/python -m rogernet rally multishot --seed 0` | full run saved in `runs/rally_multishot/latest/` |
| — | Re-render the three-scenario demo | `.venv/bin/python -m rogernet rally render runs/rally_demo/latest_k3/forecast.json --truth runs/rally_demo/latest_k3/truth.json` | done |

## Contract
`forecast.json` is saved first (schema `rogernet.rally_forecast/v1`: cutoff, timestamps, player identities, court frame and units, provenance for every quantity, candidates, weights or "unweighted", seed, checkpoint and hash, consistency flags). `truth.json` is written afterwards and carries the forecast's SHA-256. The renderer reads only these two files, and its PNG output is byte-for-byte reproducible (tested).

## Measured on this Mac
- In the full R3 run, the three-scenario MLX transformer averaged 4.9 s per epoch across 60
  epochs with 2,100 training rallies. All three networks together took about 26 minutes.
- The GRU at batch 256 runs at 10.1k examples/s on MPS and 5.9k on CPU.
- The full R4 run took 105 s. On the held-out synthetic contacts, the learned model assigned a
  better average score to the true outgoing velocity than a single bell-curve reference
  (negative log-likelihood 5.78 versus 6.78 nats per contact, where lower is better).

## Real match replay

`.venv/bin/python -m rogernet match-view` plays a local RacketVision clip. From `--at`
onward, the viewer refreshes its forecast as observations arrive. A shot may already be
in flight when the first forecast appears. Use `--snapshot` to save one example.

| Part of the picture | Where the numbers come from |
| --- | --- |
| Ball marker and trail | A filled marker is a human annotation on this exact frame. An outline marks an estimate from image motion or recent ball velocity. |
| Sticks or schematic characters | Apple Vision joints estimated from the current video frame. A second crop helps resolve the far player. Near/far assignment assumes a wide singles view from behind a baseline. |
| Rotatable 3D figures | Each player's own body-relative pose estimate. Their spacing in this panel is for display. The single camera gives no verified court location or ball height. |
| Short forecast | Estimated ball position 0.2 seconds ahead. The side panel identifies whether it came from the trained ball model or recent velocity. |
| Two-second line, when available | The tracker looks up a similar ball path from a different training match and places it at the current ball position. A trained +0.2-second estimate can help choose the example. The solid and dashed segments show the portions before and after a change in direction. The labels mark future times in seconds. The player's actual choice of return and the moment of racket contact remain unknown. |

Each replay uses only the current and earlier observations when issuing a forecast. Camera cuts
clear the overlay. The full-clip pose cache contains independent same-frame detections keyed to
the video hash, timestamps and detector version. The program reads them in playback order.

On the 250-frame example `match100_000`, both players had 2D detections on 231 frames and
both had 3D estimates on 180. Preparing the clip took 53 seconds on this Mac. Those figures
measure how often poses were available. To score ball paths on held-out match clips, run
`.venv/bin/python -m rogernet match-view --evaluate`. Open `outputs/match_view/trajectory_metrics.json`
for the average error in pixels at 0.5, 1.0, 1.5 and 2.0 seconds. At each horizon, the
comparison uses frames with an issued path and a visible human mark within 0.06 seconds of
the target time. The same frames are used to score a guess that the ball stays at its last
position. M2 reports the 0.2- and 0.5-second model comparisons separately. [Two-second scoring method](../src/rogernet/match_view/evaluate.py)

### Code map

The `match_view/` package brings together the verified clip reader (`source.py`), Vision
worker (`pose.py`, `pose.swift`), pose cache (`cache.py`), ball tracker (`ball.py`), and per-frame forecasts (`session.py`).
`short_horizon.py` loads the saved ball checkpoint. `trajectory.py` retrieves the longer timed path.
`playback.py` and `render.py` handle the native window and overlays. The synthetic court
experiments remain in `rally/` and `skeleton/`.

### Toward a learned return

The viewer can overlay the pose at the current frame. Learning the receiver's reply or future
joint motion needs pairs of verified contacts, ball labels and player identities on the same clips,
with whole matches held out for scoring. A court-registered 3D ball path also needs calibrated
geometry. The research paper on simulated tennis characters is a reference for a later animation stage.

## Synthetic experiment limits

The R1–R4 experiments above use simulated ground positions for players. The procedural baseline
shares the simulator's rules. Volleys, serves, spin and net-cord continuations are excluded.
