import numpy as np

from santa_seismic.background import build_background_vp
from santa_seismic.config import ModelConfig


def test_background_shape_and_dtype() -> None:
    config = ModelConfig()
    vp = build_background_vp(config)
    assert vp.shape == (config.nz, config.nx)
    assert vp.dtype == np.float32


def test_water_layer_is_flat_1500() -> None:
    config = ModelConfig()
    vp = build_background_vp(config)
    water_rows = config.depth < config.water_depth
    assert np.all(vp[water_rows] == config.water_velocity)
    assert config.water_velocity == 1500.0


def test_gradient_endpoints_and_monotonicity() -> None:
    config = ModelConfig()
    vp = build_background_vp(config)
    wb_row = int(config.water_depth / config.dz)
    assert np.allclose(vp[wb_row], config.wb_velocity)
    assert np.allclose(vp[-1], config.bottom_velocity)
    below = vp[wb_row:]
    assert np.all(np.diff(below, axis=0) >= 0)
    # 1D gradient: constant across x within each row.
    assert np.all(below == below[:, :1])


def test_custom_config_gradient() -> None:
    config = ModelConfig(
        nx=10,
        nz=20,
        water_depth=50.0,
        wb_velocity=1800.0,
        bottom_velocity=3000.0,
    )
    vp = build_background_vp(config)
    assert vp.shape == (20, 10)
    assert np.all(vp[:5] == 1500.0)
    assert np.allclose(vp[5], 1800.0)
    assert np.allclose(vp[-1], 3000.0)
