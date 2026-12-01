# ------------------------------------------------------------
# constants.py — the numbers that describe a tennis ball in air.
#
# Units: SI everywhere (kg, m, s). Sources:
#   mass 56.0–59.4 g, diameter 6.54–6.86 cm  -> ITF Rules of Tennis, Appendix I
#   air density 1.2 kg/m^3 (sea level, ~20 °C) -> standard atmosphere
#   Cd ≈ 0.50–0.55 for a new ball over playing speeds
#        -> Goodwill et al. 2004 wind tunnel (≈0.51); Cross & Lindsey trajectory fits (0.49–0.52);
#           OpenHawk uses 0.55 (citing Cross 2020). We pick 0.55 as the SIMULATOR's truth: [Choice]
#   g = 9.81 m/s^2 downward.
# ------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BallParams:
    mass_kg: float = 0.057
    radius_m: float = 0.0335
    air_density_kg_m3: float = 1.21
    drag_coefficient: float = 0.55
    gravity_m_s2: float = 9.81

    @property
    def area_m2(self) -> float:
        """Cross-section the air 'sees': A = π r²."""
        return math.pi * self.radius_m**2

    @property
    def k_per_m(self) -> float:
        """Drag constant k = ρ A Cd / (2 m) in 1/m, so drag acceleration = -k |u| u."""
        return self.air_density_kg_m3 * self.area_m2 * self.drag_coefficient / (2 * self.mass_kg)

    def with_cd(self, cd: float) -> BallParams:
        return BallParams(**{**asdict(self), "drag_coefficient": cd})

    def as_dict(self) -> dict:
        return {**asdict(self), "k_per_m": self.k_per_m}
