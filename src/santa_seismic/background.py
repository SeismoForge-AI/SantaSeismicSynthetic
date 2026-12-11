"""Background (water + 1D gradient) velocity model builder."""

import numpy as np
from numpy.typing import NDArray

from santa_seismic.config import ModelConfig


def build_background_vp(config: ModelConfig) -> NDArray[np.float32]:
    """Build the background Vp model for ``config``.

    Above ``water_depth`` the velocity is the constant water velocity
    (flat waterbottom, as in Marmousi). Below it, velocity increases
    linearly from ``wb_velocity`` at the waterbottom to
    ``bottom_velocity`` at the deepest sample.

    Args:
        config: Model configuration.

    Returns:
        Velocity array of shape ``(nz, nx)`` in m/s, dtype float32.
    """
    depth = config.depth
    profile = np.full(config.nz, config.water_velocity, dtype=np.float64)
    below = depth >= config.water_depth
    span = depth[-1] - config.water_depth
    gradient = (
        config.wb_velocity
        + (config.bottom_velocity - config.wb_velocity) * (depth[below] - config.water_depth) / span
    )
    profile[below] = gradient
    model = np.tile(profile[:, np.newaxis], (1, config.nx))
    return model.astype(np.float32)
