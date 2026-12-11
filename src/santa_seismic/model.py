"""Assemble the background and Santa velocity models."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from santa_seismic.background import build_background_vp
from santa_seismic.config import ModelConfig
from santa_seismic.santa import apply_santa
from santa_seismic.santa import rasterise_labels


@dataclass(frozen=True)
class VelocityModels:
    """The background/Santa model pair and derived fields.

    Attributes:
        background_vp: Background velocity (water + gradient), shape ``(nz, nx)``.
        santa_vp: Santa-model velocity (background + Santa anomalies).
        labels: Santa class label per sample; 0 is background.
        anomaly_vp: ``santa_vp - background_vp`` in m/s (0 off-Santa).
        config: Configuration the models were built with.
    """

    background_vp: NDArray[np.float32]
    santa_vp: NDArray[np.float32]
    labels: NDArray[np.int8]
    anomaly_vp: NDArray[np.float32]
    config: ModelConfig


def build_models(config: ModelConfig | None = None) -> VelocityModels:
    """Build the background and Santa velocity models.

    Args:
        config: Model configuration; defaults to :class:`ModelConfig` defaults.

    Returns:
        A :class:`VelocityModels` with background velocity, Santa velocity,
        Santa labels, and the Santa anomaly (Santa minus background).
    """
    cfg = ModelConfig() if config is None else config
    background = build_background_vp(cfg)
    labels = rasterise_labels(cfg)
    santa = apply_santa(background, labels, cfg)
    anomaly = (santa - background).astype(np.float32)
    return VelocityModels(
        background_vp=background,
        santa_vp=santa,
        labels=labels,
        anomaly_vp=anomaly,
        config=cfg,
    )
