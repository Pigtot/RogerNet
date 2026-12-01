# ------------------------------------------------------------
# rogernet.models — forecasters.
#
#   baselines.py   -> last position, constant velocity, Kalman (gravity), fitted ODE, oracle
#   features.py    -> turn windows into tensors; normalisation fitted on TRAINING data only
#   rnn.py         -> small GRU forecaster
#   transformer.py -> small transformer forecaster (one compact frame embedding + [CLS] token)
#
# Every neural model maps a prefix (B, P, F) to future displacements (B, H, 3)
# relative to the last detected position, predicting ALL horizons at once ("direct").
# ------------------------------------------------------------
