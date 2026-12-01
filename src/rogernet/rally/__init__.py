# ------------------------------------------------------------
# rogernet.rally — "Rally Continuation": given the first part of a rally, forecast how
# BOTH players and the ball move after the observation cutoff.
#
#   court.py       court lines, net height, in/out checks (metres, court frame)
#   flight.py      piecewise ball flight: physics free flight + explicit bounce + net stop
#   world.py       synthetic rally simulator (two players, shots, contacts, bounces, point end)
#   sensor.py      noisy, gappy "camera" copy of a simulated rally (+ provenance)
#   schema.py      the SAVED forecast file (JSON) — rendering reads only this
#   estimate.py    current-state estimate from the observed prefix (causal)
#   procedural.py  procedural event-based continuation: K scenarios (labelled baseline)
#   consistency.py flags teleporting balls, impossible running, unreachable contacts, bad event order
#   windows.py     causal (prefix -> future) windows with both players + ball
#   nets_mlx.py    joint transformer / shot model in MLX (Apple GPU)  — training backend
#   nets_torch.py  the SAME networks in PyTorch (MPS/CPU) + GRU baseline — weights are portable
#   train.py       training loops (MLX or PyTorch) with honest logs + validation checkpointing
#   evaluate.py    per-agent errors by horizon, joint best-of-K, NLL, calibration, contact metrics
#   render.py      deterministic static figures from a saved forecast (PNG + PDF)
#   report.py      readable PDF with plain-language explanations for every figure
#   experiment.py  the `python -m rogernet rally ...` commands
#
# Coordinates: court frame, metres. Origin = centre of the net on the ground, x along the court
# (baselines at ±11.885), y across, z up. Player A defends the near half (x < 0), B the far half.
# ------------------------------------------------------------
