# ------------------------------------------------------------
# rogernet.physics — how a tennis ball flies (metres, seconds, z up).
#
#   constants.py -> BallParams: mass, radius, air density, Cd, g (with sources)
#   flight.py    -> acceleration a(v) = gravity + drag (+ optional Magnus)
#   integrate.py -> RK4 time-stepping in PyTorch (differentiable, batched)
#
# Scope (Phase 1): FREE FLIGHT ONLY. No bounce, no racket contact, no net.
# The ball is a SPHERE: flight ends when its centre reaches z = radius.
# ------------------------------------------------------------

from rogernet.physics.constants import BallParams
from rogernet.physics.flight import acceleration, drag_k, magnus_acceleration
from rogernet.physics.integrate import rk4_rollout

__all__ = ["BallParams", "acceleration", "drag_k", "magnus_acceleration", "rk4_rollout"]
