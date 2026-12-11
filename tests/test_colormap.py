import numpy as np
import pytest
from matplotlib.colors import to_rgba

from santa_seismic.colormap import santa_cmap
from santa_seismic.colormap import santa_cmap_smooth
from santa_seismic.colormap import santa_norm
from santa_seismic.colormap import santa_rgba
from santa_seismic.colormap import santa_smooth_norm
from santa_seismic.colormap import santa_tick_labels
from santa_seismic.model import build_models
from santa_seismic.santa import CLASS_LABELS
from santa_seismic.santa import SANTA_CLASSES


def test_anomaly_cmap_has_one_colour_per_class_plus_background() -> None:
    cmap = santa_cmap()
    assert len(SANTA_CLASSES) + 1 == cmap.N
    colours = np.asarray(cmap(np.arange(cmap.N)))
    # Suit red and beard white are present as pure class colours.
    for symbol in ("R", "W"):
        expected = np.array(to_rgba(SANTA_CLASSES[symbol].color))
        assert np.any(np.all(np.isclose(colours, expected), axis=1))


def test_norm_puts_each_offset_in_its_own_bin() -> None:
    norm = santa_norm()
    positions, labels = santa_tick_labels()
    assert len(labels) == len(SANTA_CLASSES) + 1
    mapped = [int(norm(v)) for v in positions]
    assert mapped == list(range(len(positions)))
    assert any("Suit" in label for label in labels)
    assert any("buckle" in label for label in labels)


def test_santa_rgba_pure_class_colours_on_santa() -> None:
    models = build_models()
    rgba = santa_rgba(models.santa_vp, models.labels)
    assert rgba.shape == (*models.santa_vp.shape, 4)
    assert rgba.min() >= 0.0 and rgba.max() <= 1.0
    for symbol, cls in SANTA_CLASSES.items():
        mask = models.labels == CLASS_LABELS[symbol]
        expected = np.array(to_rgba(cls.color), dtype=np.float32)
        np.testing.assert_allclose(
            rgba[mask], np.broadcast_to(expected, rgba[mask].shape), atol=1e-6
        )


def test_santa_rgba_shape_mismatch_raises() -> None:
    models = build_models()
    with pytest.raises(ValueError, match="same shape"):
        santa_rgba(models.santa_vp, models.labels.T.copy())


def _gaussian_smooth(field: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth ``field`` (reflect-padded FFT filter) for tests."""
    pad = int(4 * sigma) + 1
    padded = np.pad(field, pad, mode="reflect")
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.fftfreq(padded.shape[1])[None, :]
    transfer = np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
    smoothed = np.real(np.fft.ifft2(np.fft.fft2(padded) * transfer))
    return smoothed[pad:-pad, pad:-pad].astype(np.float32)


def test_smooth_cmap_pure_at_class_anchors() -> None:
    for damping in (1.0, 0.7):
        cmap = santa_cmap_smooth(damping)
        norm = santa_smooth_norm(damping)
        for symbol, cls in SANTA_CLASSES.items():
            colour = np.asarray(cmap(norm(cls.velocity_offset * damping)))
            np.testing.assert_allclose(colour, to_rgba(cls.color), atol=1e-6)
            assert symbol in CLASS_LABELS


def test_smooth_cmap_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="damping"):
        santa_cmap_smooth(0.0)
    with pytest.raises(ValueError, match="damping"):
        santa_smooth_norm(-0.5)
    with pytest.raises(ValueError, match="transition"):
        santa_cmap_smooth(1.0, transition_m_s=300.0)


def test_smoothed_recovery_keeps_beard_white_and_suit_red() -> None:
    models = build_models()
    # Interior beard / suit sample points (labels verified before use).
    beard_rc = (122, 148)
    suit_rc = (146, 124)
    assert models.labels[beard_rc] == CLASS_LABELS["W"]
    assert models.labels[suit_rc] == CLASS_LABELS["R"]

    damping = 0.7
    recovered = _gaussian_smooth(models.anomaly_vp, sigma=4.0) * damping
    cmap = santa_cmap_smooth(damping)
    norm = santa_smooth_norm(damping)

    beard_colour = np.asarray(cmap(norm(float(recovered[beard_rc]))))
    assert beard_colour.min() > 0.9  # still white, not belt-black
    suit_colour = np.asarray(cmap(norm(float(recovered[suit_rc]))))
    assert suit_colour[0] > 0.6  # red channel dominant
    assert suit_colour[0] > suit_colour[1] + 0.3
