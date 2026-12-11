"""Configuration for the Santa seismic velocity models."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a SantaSeismicSynthetic velocity model.

    Defaults give a 3000 m x 2000 m model sampled every 10 m: a shallow
    water layer with a flat waterbottom at 300 m depth, and a linear
    velocity gradient below the waterbottom. Velocities are in m/s and
    depths/distances in metres, following the Marmousi convention of a
    1500 m/s water layer over sediments reaching several km/s at depth.
    """

    nx: int = 300
    nz: int = 200
    dx: float = 10.0
    dz: float = 10.0
    water_depth: float = 300.0
    water_velocity: float = 1500.0
    wb_velocity: float = 1650.0
    bottom_velocity: float = 4000.0
    velocity_min: float = 1500.0
    velocity_max: float = 5500.0
    santa_cell_samples: int = 4
    santa_top_depth: float = 680.0

    def __post_init__(self) -> None:
        """Validate the configuration, raising ``ValueError`` if inconsistent."""
        if self.nx <= 0 or self.nz <= 0:
            msg = "nx and nz must be positive"
            raise ValueError(msg)
        if self.dx <= 0 or self.dz <= 0:
            msg = "dx and dz must be positive"
            raise ValueError(msg)
        if not 0.0 < self.water_depth < self.total_depth:
            msg = "water_depth must lie between the surface and the model bottom"
            raise ValueError(msg)
        if not self.velocity_min <= self.water_velocity <= self.velocity_max:
            msg = "water_velocity must lie within [velocity_min, velocity_max]"
            raise ValueError(msg)
        if not self.velocity_min <= self.wb_velocity <= self.bottom_velocity:
            msg = "velocities must satisfy velocity_min <= wb_velocity <= bottom_velocity"
            raise ValueError(msg)
        if self.bottom_velocity > self.velocity_max:
            msg = "bottom_velocity must not exceed velocity_max"
            raise ValueError(msg)
        if self.santa_cell_samples <= 0:
            msg = "santa_cell_samples must be positive"
            raise ValueError(msg)
        cell = self.santa_cell_samples * self.dz
        if self.santa_top_depth < self.water_depth:
            msg = "santa_top_depth must be at or below the waterbottom"
            raise ValueError(msg)
        if self.santa_top_depth % cell != 0.0:
            msg = "santa_top_depth must align with the Santa cell size"
            raise ValueError(msg)

    @property
    def x(self) -> NDArray[np.float64]:
        """Horizontal coordinates in metres, shape ``(nx,)``."""
        return np.arange(self.nx, dtype=np.float64) * self.dx

    @property
    def depth(self) -> NDArray[np.float64]:
        """Depth coordinates in metres, shape ``(nz,)``."""
        return np.arange(self.nz, dtype=np.float64) * self.dz

    @property
    def width(self) -> float:
        """Model width in metres."""
        return self.nx * self.dx

    @property
    def total_depth(self) -> float:
        """Model depth extent in metres (``nz * dz``)."""
        return self.nz * self.dz
