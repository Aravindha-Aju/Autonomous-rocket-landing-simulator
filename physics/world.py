"""
World model: gravity field and exponential atmosphere.
"""
import numpy as np
from config import PhysicsConfig


class World:
    def __init__(self, cfg: PhysicsConfig):
        self.cfg = cfg
        self.g_vector = np.array([0.0, -cfg.gravity], dtype=np.float64)

    def air_density(self, altitude: float) -> float:
        """Exponential atmosphere model."""
        if altitude < 0:
            return self.cfg.air_density_sea_level
        return self.cfg.air_density_sea_level * np.exp(-altitude / self.cfg.atmosphere_scale_height)

    def wind(self, altitude: float, rng: np.random.Generator) -> np.ndarray:
        """Simple wind perturbation (zero if wind_max == 0)."""
        if self.cfg.wind_max <= 0:
            return np.zeros(2)
        # horizontal-only, altitude-decaying gust
        mag = self.cfg.wind_max * np.exp(-altitude / (2 * self.cfg.atmosphere_scale_height))
        return np.array([rng.uniform(-mag, mag), 0.0])