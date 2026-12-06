# RogerNet model families. Keep imports in the callers so CPU tools can run without MLX.
#
# Ball paths: baselines, rnn, transformer, time_series and their MLX implementations.
# Physics: pinn for synthetic flight and match_pinn for camera observations.
# Tracking: ball_heatmap locates the ball. player_pose predicts joint positions.
# Input preparation and training-only normalization live in features.
# The joint rally and next-shot models live in rogernet.rally.
