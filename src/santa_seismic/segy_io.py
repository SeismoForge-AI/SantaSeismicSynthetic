"""Write the velocity models as SEG-Y (the historic tape format).

SEG-Y has no concept of a 2D model, so the model is stored as one trace
per ``x`` column: trace ``i`` holds column ``i`` of the velocity array,
samples run over depth (sample ``j`` is depth ``j * dz``), and the trace
header ``cdp_x`` holds the column's x coordinate in metres. This is the
layout most FWI codes expect when reading a velocity SEG-Y. The header
``sample_interval`` stores ``round(dz_m * 1000)`` microseconds so ``dz``
can be recovered as ``dt / 1000`` metres; the textual header documents
the full geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

try:
    from segy import SegyFactory
    from segy.schema import Endianness
    from segy.schema import ScalarType
    from segy.schema import SegyStandard
    from segy.schema import TextHeaderEncoding
    from segy.standards import get_segy_standard
except ImportError as exc:  # pragma: no cover
    msg = "The SEG-Y extra is not installed. Install with: uv pip install -e '.[segy]'."
    raise ImportError(msg) from exc

from santa_seismic.config import ModelConfig


def build_segy_spec() -> object:
    """Return a writable REV1 SEG-Y spec (big-endian IEEE float32)."""
    spec = get_segy_standard(SegyStandard.REV1)
    spec.endianness = Endianness.BIG
    spec.trace.data.format = ScalarType.FLOAT32
    if spec.text_header.encoding == TextHeaderEncoding.INFERRED:
        spec.set_text_header_encoding(TextHeaderEncoding.EBCDIC)
    return spec


def write_segy(
    path: str | Path,
    velocity_vp: NDArray[np.float32],
    config: ModelConfig,
    *,
    model_name: str = "santa",
    overwrite: bool = True,
) -> Path:
    """Write a velocity model as SEG-Y, one trace per ``x`` column.

    Trace headers carry ``cdp_x``/``group_coord_x`` (x in metres),
    ``samples_per_trace = nz``, ``sample_interval = round(dz*1000)`` µs,
    artefactual trace sequence numbers, and metric coordinate units.

    Args:
        path: Output SEG-Y path.
        velocity_vp: Velocity array of shape ``(nz, nx)`` in m/s.
        config: Model configuration the velocity was built with.
        model_name: Human-readable model name for the textual header.
        overwrite: If False, fail when ``path`` already exists.

    Returns:
        The output path.
    """
    out = Path(path)
    if out.exists() and not overwrite:
        msg = f"Output '{out.as_posix()}' exists. Set `overwrite=True` if intended."
        raise FileExistsError(msg)
    if velocity_vp.shape != (config.nz, config.nx):
        msg = f"velocity shape {velocity_vp.shape} != (nz, nx) = {(config.nz, config.nx)}"
        raise ValueError(msg)
    out.parent.mkdir(parents=True, exist_ok=True)

    dt_us = int(round(config.dz * 1000.0))
    factory = SegyFactory(
        build_segy_spec(),  # type: ignore[arg-type]
        sample_interval=dt_us,
        samples_per_trace=config.nz,
    )
    headers = factory.create_trace_header_template(config.nx)
    seq = np.arange(1, config.nx + 1, dtype=np.int32)
    x_int = np.round(config.x).astype(np.int32)
    headers["trace_seq_num_line"] = seq
    headers["trace_seq_num_reel"] = seq
    headers["cdp_x"] = x_int
    headers["group_coord_x"] = x_int
    headers["coordinate_scalar"] = 1
    headers["coordinate_unit"] = 1  # metres
    headers["samples_per_trace"] = config.nz
    headers["sample_interval"] = dt_us
    headers["trace_id_code"] = 1  # seismic data
    headers["data_use"] = 1  # production

    lines = [
        f"C01 SEG-Y velocity model written by SantaSeismicSynthetic ({model_name})",
        "C02 Marmousi-style synthetic: water layer + 1D gradient background,",
        "C03 optionally with a blocky Santa anomaly (see santa model).",
        "C04 One trace per x column; samples run over depth.",
        f"C05 Traces (nx): {config.nx}  Samples/trace (nz): {config.nz}",
        f"C06 dx (m): {config.dx}  dz (m): {config.dz}",
        "C07 cdp_x / group_coord_x header: x coordinate of the column (m).",
        "C08 Sample j is at depth j*dz (m); velocity values in m/s.",
        f"C09 Sample interval header (us): {dt_us} (= dz*1000; dz = dt/1000 m)",
        f"C10 Water depth (m): {config.water_depth}  Water velocity (m/s): {config.water_velocity}",
        f"C11 Gradient: {config.wb_velocity} m/s at waterbottom to "
        f"{config.bottom_velocity} m/s at model bottom",
        "C12 Format: SEG-Y REV1, big-endian IEEE float32",
    ]
    while len(lines) < 39:
        lines.append(f"C{len(lines) + 1:02}")
    lines.append("C40 END TEXTUAL HEADER")
    text = "\n".join(line[:80].ljust(80) for line in lines)

    samples = np.ascontiguousarray(velocity_vp.T, dtype=np.float32)
    with out.open("wb") as fp:
        fp.write(factory.create_textual_header(text))
        fp.write(factory.create_binary_header(update={"measurement_system_code": 1}))
        fp.write(factory.create_traces(headers, samples))
    return out
