# ------------------------------------------------------------
# rogernet.data — turning trajectories into honest training examples.
#
#   synthetic.py -> simulated 3D tennis shots with known truth (+ noisy, gappy "sensor" copies)
#   splits.py    -> split WHOLE trajectories into train/val/test BEFORE cutting windows
#   windows.py   -> causal windows: past (prefix, ≤ t0) vs future (targets, > t0)
# Real-data adapters (RacketVision, …) arrive in Phase 2.
# ------------------------------------------------------------
