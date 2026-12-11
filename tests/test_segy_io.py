from pathlib import Path

import numpy as np
import pytest
from segy import SegyFile

from santa_seismic.model import build_models
from santa_seismic.segy_io import write_segy


def test_segy_roundtrip_geometry_and_samples(tmp_path: Path) -> None:
    models = build_models()
    path = tmp_path / "santa.segy"
    write_segy(path, models.santa_vp, models.config)
    sf = SegyFile(str(path))
    assert sf.num_traces == models.config.nx
    assert sf.samples_per_trace == models.config.nz
    samples = np.asarray(sf.sample[:])
    # One trace per x column: samples are the transposed velocity model.
    assert samples.shape == (models.config.nx, models.config.nz)
    np.testing.assert_allclose(samples.T, models.santa_vp, rtol=1e-5)
    mid = models.config.nx // 2
    header = sf.header[mid]
    assert int(header["cdp_x"]) == int(models.config.x[mid])
    assert int(header["samples_per_trace"]) == models.config.nz
    assert int(header["sample_interval"]) == int(models.config.dz * 1000)
    assert int(header["trace_seq_num_line"]) == mid + 1


def test_segy_overwrite_guard_and_shape_check(tmp_path: Path) -> None:
    models = build_models()
    path = tmp_path / "background.segy"
    write_segy(path, models.background_vp, models.config, overwrite=False)
    with pytest.raises(FileExistsError):
        write_segy(path, models.background_vp, models.config, overwrite=False)
    with pytest.raises(ValueError, match="shape"):
        write_segy(tmp_path / "bad.segy", models.background_vp.T.copy(), models.config)
