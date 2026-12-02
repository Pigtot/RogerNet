# ------------------------------------------------------------
# rogernet.motion — learned HUMAN PLAYER motion forecasting ("the player transformer").
#
# Tennis question: you watched a player's body for the last second. Where will every joint be
# 0.2, 0.5 and 1.0 seconds from now (mid-swing, follow-through, recovery)?
#
#   bvh.py         Biovision (BVH) motion-capture reader + forward kinematics
#   mocap.py       Tennis-MoCap → the project's 17-joint body (metres, z up) + a data audit
#   windows.py     causal (past → future) windows, people-held-out folds, body-centred frames
#   nets.py        player transformer + GRU in PyTorch (MPS/CPU); nets_mlx.py = same transformer in MLX
#   baselines.py   zero velocity, constant velocity, nearest-neighbour motion matching
#   train.py       MLX / PyTorch training with honest logs and validation checkpoints
#   evaluate.py    joint error (MPJPE) by horizon, joint, stroke, player; root path separately
#   plots.py       static figures + PDF report
#   experiment.py  `python -m rogernet motion train configs/motion_mocap.yaml`
#
# Data: Tennis-MoCap (CC BY-SA 3.0) — MEASURED marker motion capture of league players in a lab,
# no ball and no opponent. It teaches body dynamics of strokes; it is not match play.
# ------------------------------------------------------------
