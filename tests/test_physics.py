# ------------------------------------------------------------
# test_physics.py — does the simulator obey physics we can check by hand?
#
#   * no air (Cd = 0): matches the textbook parabola r0 + v0 t + ½ g t²
#   * drag only ever REMOVES mechanical energy, and slows horizontal motion
#   * units/time: halving the step barely changes the answer (RK4 converges)
#   * generated flights never go below the ground (centre ≥ radius)
#   * Magnus sign: topspin on a ball moving +x pushes it DOWN
# ------------------------------------------------------------

import numpy as np
import pytest
import torch

from rogernet.data.synthetic import REGIMES, mechanical_energy, simulate
from rogernet.physics import BallParams, acceleration, magnus_acceleration, rk4_rollout


def _roll(params, r0, v0, dt, n, substeps=1):
    return rk4_rollout(torch.tensor(r0, dtype=torch.float64), torch.tensor(v0, dtype=torch.float64), dt, n,
                       lambda v: acceleration(v, params), substeps=substeps)


def test_no_air_matches_textbook_parabola():
    p = BallParams(drag_coefficient=0.0)
    r0, v0 = np.array([-11.0, 0.3, 1.0]), np.array([25.0, 1.0, 4.0])
    pos, vel = _roll(p, r0, v0, 0.02, 50)
    t = np.arange(51)[:, None] * 0.02
    g = np.array([0.0, 0.0, -9.81])
    np.testing.assert_allclose(pos.numpy(), r0 + v0 * t + 0.5 * g * t**2, atol=1e-10)
    np.testing.assert_allclose(vel.numpy(), v0 + g * t, atol=1e-10)


def test_drag_only_removes_energy_and_slows_the_ball():
    p = BallParams()
    pos, vel = _roll(p, [-11.0, 0.0, 1.0], [30.0, 0.0, 6.0], 0.01, 100, substeps=2)
    e = mechanical_energy(pos.numpy(), vel.numpy(), p)
    assert np.all(np.diff(e) < 0), "mechanical energy must strictly decrease with drag"
    assert np.all(np.diff(vel.numpy()[:, 0]) < 0), "horizontal speed must fall (no wind)"
    # energy loss rate equals drag power: dE/dt = -m k |v|^3 (checked at the start)
    de_dt = (e[1] - e[0]) / 0.01
    v = np.linalg.norm(vel.numpy()[0])
    assert de_dt == pytest.approx(-p.mass_kg * p.k_per_m * v**3, rel=0.02)


def test_step_size_convergence_means_consistent_time_units():
    p = BallParams()
    a, _ = _roll(p, [-11.0, 0.0, 1.0], [30.0, 2.0, 6.0], 0.02, 40, substeps=1)
    b, _ = _roll(p, [-11.0, 0.0, 1.0], [30.0, 2.0, 6.0], 0.02, 40, substeps=2)
    c, _ = _roll(p, [-11.0, 0.0, 1.0], [30.0, 2.0, 6.0], 0.02, 40, substeps=4)
    e1 = float((a - c).abs().max())
    e2 = float((b - c).abs().max())
    assert e1 < 1e-5 and e2 < e1 / 8   # RK4: halving dt cuts error ~16x


def test_generated_flights_never_go_below_ground():
    p = BallParams()
    ts = simulate(100, REGIMES["groundstroke"], p, np.random.default_rng(1), min_duration_s=0.5)
    z = ts.pos[:, :, 2]
    assert np.nanmin(z) >= p.radius_m
    for n in range(len(ts.length)):  # valid samples are contiguous, then NaN
        assert not np.isnan(ts.pos[n, : ts.length[n]]).any()
        assert np.isnan(ts.pos[n, ts.length[n]:]).all()


def test_magnus_topspin_pushes_down_and_backspin_lifts():
    p = BallParams()
    v = torch.tensor([[25.0, 0.0, 0.0]], dtype=torch.float64)
    top = magnus_acceleration(v, torch.tensor([[0.0, 200.0, 0.0]], dtype=torch.float64), p)
    back = magnus_acceleration(v, torch.tensor([[0.0, -200.0, 0.0]], dtype=torch.float64), p)
    assert float(top[0, 2]) < 0 < float(back[0, 2])
    assert float(top[0, 0]) == pytest.approx(0.0, abs=1e-12)   # lift is perpendicular to velocity
