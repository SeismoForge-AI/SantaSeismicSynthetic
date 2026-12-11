"""Read and write the velocity models in MDIO format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr
from numpy.typing import NDArray

try:
    import mdio as _mdio
except ImportError as exc:  # pragma: no cover
    msg = (
        "The MDIO extra is not installed. "
        "Install with: uv pip install -e '.[mdio]' "
        "(requires Python >=3.12)."
    )
    raise ImportError(msg) from exc

from santa_seismic.config import ModelConfig
from santa_seismic.santa import SANTA_CLASSES


def write_mdio(
    path: str | Path,
    velocity_vp: NDArray[np.float32],
    config: ModelConfig,
    labels: NDArray[np.int8] | None = None,
    *,
    model_name: str = "santa",
    overwrite: bool = True,
) -> Path:
    """Write a velocity model to MDIO (Zarr) at ``path``.

    The dataset holds ``velocity`` (float32, m/s) on ``(depth, x)``
    coordinates in metres and, when ``labels`` is given, the Santa class
    label grid. Attributes record the grid, water layer, gradient and —
    for the Santa model — the class offsets/colours as JSON.

    Args:
        path: Output MDIO path (a directory).
        velocity_vp: Velocity array of shape ``(nz, nx)`` in m/s.
        config: Model configuration the velocity was built with.
        labels: Optional Santa label array of the same shape.
        model_name: Human-readable model name stored in the attributes.
        overwrite: If True replace an existing dataset, else fail if present.

    Returns:
        The output path.
    """
    if velocity_vp.shape != (config.nz, config.nx):
        msg = f"velocity shape {velocity_vp.shape} != (nz, nx) = {(config.nz, config.nx)}"
        raise ValueError(msg)
    data_vars: dict[str, tuple[list[str], NDArray[np.floating]]] = {
        "velocity": (["depth", "x"], velocity_vp.astype(np.float32)),
    }
    if labels is not None:
        if labels.shape != velocity_vp.shape:
            msg = "labels and velocity_vp must have the same shape"
            raise ValueError(msg)
        data_vars["labels"] = (["depth", "x"], labels.astype(np.int8))

    attrs: dict[str, str | float] = {
        "model_name": model_name,
        "description": (
            "Synthetic Marmousi-style P-wave velocity model "
            "(SantaSeismicSynthetic), velocity in m/s on a regular "
            "(depth, x) grid in metres."
        ),
        "units": "m/s",
        "dx_m": float(config.dx),
        "dz_m": float(config.dz),
        "water_depth_m": float(config.water_depth),
        "water_velocity_m_s": float(config.water_velocity),
        "wb_velocity_m_s": float(config.wb_velocity),
        "bottom_velocity_m_s": float(config.bottom_velocity),
    }
    if labels is not None:
        attrs["santa_classes_json"] = json.dumps(
            {
                symbol: {
                    "name": cls.name,
                    "velocity_offset_m_s": cls.velocity_offset,
                    "color": cls.color,
                }
                for symbol, cls in SANTA_CLASSES.items()
            }
        )

    dataset = xr.Dataset(
        data_vars=data_vars,
        coords={"depth": config.depth, "x": config.x},
        attrs=attrs,
    )
    mode: Literal["w", "w-"] = "w" if overwrite else "w-"
    _mdio.to_mdio(dataset, Path(path), mode=mode)
    return Path(path)


def read_mdio(path: str | Path) -> xr.Dataset:
    """Read an MDIO velocity model written by :func:`write_mdio`.

    Args:
        path: MDIO dataset path.

    Returns:
        The dataset with ``velocity`` (and ``labels`` for the Santa model)
        on ``(depth, x)`` coordinates.
    """
    result: xr.Dataset = _mdio.open_mdio(Path(path))
    return result.load()
