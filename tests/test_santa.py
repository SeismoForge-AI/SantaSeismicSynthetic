import numpy as np
import pytest

from santa_seismic.config import ModelConfig
from santa_seismic.model import build_models
from santa_seismic.santa import CLASS_LABELS
from santa_seismic.santa import SANTA_ART
from santa_seismic.santa import SANTA_CLASSES
from santa_seismic.santa import rasterise_labels
from santa_seismic.santa import validate_art


def test_art_is_rectangular_with_known_symbols() -> None:
    rows, cols = validate_art(SANTA_ART)
    assert (rows, cols) == (28, 24)
    assert set("".join(SANTA_ART)) <= {".", *SANTA_CLASSES}
    # Every class is actually used in the picture.
    assert set("".join(SANTA_ART)) - {"."} == set(SANTA_CLASSES)


def test_validate_art_rejects_ragged_and_unknown() -> None:
    with pytest.raises(ValueError, match="same length"):
        validate_art(("..", "..."))
    with pytest.raises(ValueError, match="unknown"):
        validate_art(("X.", ".."))
    with pytest.raises(ValueError, match="empty"):
        validate_art(())


def test_santa_below_waterbottom_and_centred() -> None:
    config = ModelConfig()
    labels = rasterise_labels(config)
    rows, cols = np.where(labels > 0)
    assert rows.min() * config.dz >= config.water_depth
    assert rows.min() * config.dz == config.santa_top_depth
    art = np.array([list(row) for row in SANTA_ART])
    pixel_cols = np.where((art != ".").any(axis=0))[0]
    block_width = validate_art(SANTA_ART)[1] * config.santa_cell_samples
    block_left = (config.nx - block_width) // 2
    cell = config.santa_cell_samples
    assert cols.min() == block_left + pixel_cols.min() * cell
    assert cols.max() == block_left + (pixel_cols.max() + 1) * cell - 1
    assert rows.max() * config.dz < config.total_depth
    assert set(np.unique(labels).tolist()) <= {0, *CLASS_LABELS.values()}


def test_anomaly_takes_exact_class_offsets() -> None:
    models = build_models()
    unique = set(np.round(models.anomaly_vp.ravel()).astype(int).tolist())
    expected = {0} | {int(cls.velocity_offset) for cls in SANTA_CLASSES.values()}
    assert unique == expected
    for symbol, cls in SANTA_CLASSES.items():
        mask = models.labels == CLASS_LABELS[symbol]
        assert np.any(mask)
        np.testing.assert_allclose(models.anomaly_vp[mask], cls.velocity_offset, atol=1e-2)
    assert np.all(models.anomaly_vp[models.labels == 0] == 0)


def test_santa_velocities_within_clip_range() -> None:
    config = ModelConfig()
    models = build_models(config)
    assert models.santa_vp.min() >= config.velocity_min
    assert models.santa_vp.max() <= config.velocity_max


def test_config_rejects_bad_santa_placement() -> None:
    with pytest.raises(ValueError, match="waterbottom"):
        ModelConfig(santa_top_depth=200.0)
    with pytest.raises(ValueError, match="align"):
        ModelConfig(santa_top_depth=500.0)
    with pytest.raises(ValueError):
        ModelConfig(water_depth=5000.0)
