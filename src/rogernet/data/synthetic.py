# ------------------------------------------------------------
# synthetic.py — a "virtual tennis court" that hits thousands of balls.
#
# Each shot starts near one baseline with a random launch (speed, height,
# angles) and flies under gravity + quadratic drag until the ball's CENTRE
# reaches z = radius (it touches the ground; we stop there — no bounce in
# Phase 1). Because we simulate, we know the TRUE path exactly.
#
# A fake "sensor" then copies the path at 50 frames/s, adds random
# measurement noise (σ metres) and randomly drops frames (missed
# detections). Models only ever see the sensor copy; truth is for scoring.
#
# Court frame (metres): origin = centre of the net on the ground,
# x along the court (baselines at ±11.885), y across (singles sidelines ±4.115),
# z up. Shots go from the near side (x < 0) toward the far side (+x).
# ------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from rogernet.physics import BallParams, acceleration, rk4_rollout


@dataclass(frozen=True)
class Regime:
    """Ranges for random launches (uniform). Angles in degrees."""
    name: str
    x0: tuple[float, float] = (-12.5, -9.0)
    y0: tuple[float, float] = (-4.0, 4.0)
    z0: tuple[float, float] = (0.4, 1.6)
    speed: tuple[float, float] = (15.0, 35.0)
    elevation_deg: tuple[float, float] = (2.0, 18.0)
    azimuth_deg: tuple[float, float] = (-12.0, 12.0)


REGIMES = {
    # training/validation/test distribution: groundstroke-like drives
    "groundstroke": Regime("groundstroke"),
    # CHANGED initial-condition regime (only for evaluation): slower, much steeper lobs
    "lob": Regime("lob", speed=(12.0, 20.0), elevation_deg=(25.0, 40.0)),
}


@dataclass
class TrajectorySet:
    """Clean simulated paths sampled at `fps`. Ragged lengths are stored with `length`."""
    regime: str
    fps: float
    pos: np.ndarray        # (N, T, 3) metres, NaN after the end
    vel: np.ndarray        # (N, T, 3) m/s
    length: np.ndarray     # (N,) number of valid samples
    launch: np.ndarray     # (N, 6) r0, v0
    ids: np.ndarray        # (N,) global trajectory ids
    params: dict = field(default_factory=dict)

    @property
    def dt(self) -> float:
        return 1.0 / self.fps


def sample_launches(n: int, regime: Regime, rng: np.random.Generator) -> np.ndarray:
    u = lambda lo_hi: rng.uniform(*lo_hi, size=n)
    x0, y0, z0 = u(regime.x0), u(regime.y0), u(regime.z0)
    s = u(regime.speed)
    el = np.radians(u(regime.elevation_deg))
    az = np.radians(u(regime.azimuth_deg))
    v = np.stack([s * np.cos(el) * np.cos(az), s * np.cos(el) * np.sin(az), s * np.sin(el)], axis=1)
    return np.concatenate([np.stack([x0, y0, z0], axis=1), v], axis=1)


def simulate(n: int, regime: Regime, params: BallParams, rng: np.random.Generator, *, fps: float = 50.0,
             substeps: int = 8, max_time_s: float = 3.0, min_duration_s: float = 0.0,
             id_offset: int = 0) -> TrajectorySet:
    """Simulate free flights; keep only those lasting ≥ min_duration_s. Float64 on CPU (reference)."""
    steps = round(max_time_s * fps)
    chunks = []  # simulate in batches until enough flights are long enough (rejection sampling)
    for _ in range(50):
        launches = sample_launches(max(64, n), regime, rng)
        r0 = torch.tensor(launches[:, :3], dtype=torch.float64)
        v0 = torch.tensor(launches[:, 3:], dtype=torch.float64)
        pos, vel = rk4_rollout(r0, v0, 1.0 / fps, steps, lambda v: acceleration(v, params), substeps=substeps)
        pos, vel = pos.numpy(), vel.numpy()
        # flight ends at the first sample where the centre would be below z = radius (ball touches ground)
        below = pos[:, :, 2] < params.radius_m
        fb = np.where(below.any(axis=1), below.argmax(axis=1), pos.shape[1])
        ok = fb / fps >= min_duration_s
        chunks.append((launches[ok], pos[ok], vel[ok], fb[ok]))
        if sum(len(c[0]) for c in chunks) >= n:
            break
    else:
        raise RuntimeError("could not simulate enough long-enough flights; widen the regime")
    launches = np.concatenate([c[0] for c in chunks])[:n]
    pos = np.concatenate([c[1] for c in chunks])[:n]
    vel = np.concatenate([c[2] for c in chunks])[:n]
    first_below = np.concatenate([c[3] for c in chunks])[:n]
    keep = np.arange(n)
    T = int(first_below[keep].max())
    P = np.full((n, T, 3), np.nan)
    V = np.full((n, T, 3), np.nan)
    for j, i in enumerate(keep):
        L = first_below[i]
        P[j, :L], V[j, :L] = pos[i, :L], vel[i, :L]
    return TrajectorySet(regime.name, fps, P, V, first_below.astype(int), launches,
                         np.arange(id_offset, id_offset + n), {"ball": params.as_dict(),
                                                                "regime": asdict(regime)})


@dataclass(frozen=True)
class SensorModel:
    """How the fake camera/tracker corrupts the truth."""
    noise_m: float = 0.03       # σ of independent Gaussian noise per axis (3 cm)
    dropout: float = 0.10       # probability that a frame's detection is missing


def observe(ts: TrajectorySet, sensor: SensorModel, rng: np.random.Generator):
    """Noisy, gappy copy: returns (obs (N,T,3), mask (N,T) bool). Missing → NaN, never (0,0,0)."""
    obs = ts.pos + rng.normal(0.0, sensor.noise_m, size=ts.pos.shape)
    valid = ~np.isnan(ts.pos[:, :, 0])
    mask = valid & (rng.random(valid.shape) >= sensor.dropout)
    obs[~mask] = np.nan
    return obs, mask


def mechanical_energy(pos: np.ndarray, vel: np.ndarray, params: BallParams) -> np.ndarray:
    """Kinetic + potential energy per sample (J). Used by tests: drag must never increase it."""
    return params.mass_kg * (0.5 * (vel**2).sum(-1) + params.gravity_m_s2 * pos[..., 2])


def flight_time_s(ts: TrajectorySet) -> np.ndarray:
    return ts.length / ts.fps


__all__ = ["REGIMES", "Regime", "SensorModel", "TrajectorySet", "flight_time_s", "math",
           "mechanical_energy", "observe", "sample_launches", "simulate"]
