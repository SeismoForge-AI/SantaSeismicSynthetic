"""Synthetic Marmousi-style seismic velocity models with a Santa anomaly."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version

from santa_seismic.config import ModelConfig
from santa_seismic.model import VelocityModels
from santa_seismic.model import build_models

try:
    __version__ = version("santa-seismic-synthetic")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = ["ModelConfig", "VelocityModels", "__version__", "build_models"]
