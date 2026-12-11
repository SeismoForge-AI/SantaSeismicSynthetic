import json
from pathlib import Path

import numpy as np
import pytest

from santa_seismic.mdio_io import read_mdio
from santa_seismic.mdio_io import write_mdio
from santa_seismic.model import build_models


def test_mdio_background_roundtrip(tmp_path: Path) -> None:
    models = build_models()
    path = tmp_path / "background.mdio"
    write_mdio(path, models.background_vp, models.config, model_name="background")
    ds = read_mdio(path)
    assert ds["velocity"].shape == (models.config.nz, models.config.nx)
    np.testing.assert_array_equal(ds["velocity"].values, models.background_vp)
    np.testing.assert_array_equal(ds["depth"].values, models.config.depth)
    np.testing.assert_array_equal(ds["x"].values, models.config.x)
    assert ds.attrs["model_name"] == "background"
    assert ds.attrs["units"] == "m/s"
    assert "labels" not in ds.data_vars


def test_mdio_santa_roundtrip_with_labels(tmp_path: Path) -> None:
    models = build_models()
    path = tmp_path / "santa.mdio"
    write_mdio(
        path,
        models.santa_vp,
        models.config,
        labels=models.labels,
        model_name="santa",
    )
    ds = read_mdio(path)
    np.testing.assert_array_equal(ds["velocity"].values, models.santa_vp)
    np.testing.assert_array_equal(ds["labels"].values, models.labels)
    classes = json.loads(ds.attrs["santa_classes_json"])
    assert set(classes) == {"R", "W", "S", "N", "K", "G"}
    assert classes["R"]["velocity_offset_m_s"] == 400.0
    assert classes["W"]["velocity_offset_m_s"] == -500.0
    assert classes["G"]["velocity_offset_m_s"] == 500.0
    assert classes["G"]["color"] == "#e8a812"


def test_mdio_overwrite_guard_and_shape_check(tmp_path: Path) -> None:
    models = build_models()
    path = tmp_path / "santa.mdio"
    write_mdio(path, models.santa_vp, models.config)
    with pytest.raises(FileExistsError):
        write_mdio(path, models.santa_vp, models.config, overwrite=False)
    with pytest.raises(ValueError, match="shape"):
        write_mdio(tmp_path / "bad.mdio", models.santa_vp.T.copy(), models.config)
