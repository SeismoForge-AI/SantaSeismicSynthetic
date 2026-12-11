"""Blocky pixel-art Santa embedded in the background velocity model.

Santa is defined as a small character grid. Each character is a body part
with its own velocity offset (m/s, relative to the local background) and
display colour, so the same Santa can be plotted as a velocity model, as a
discrete anomaly, or in full Santa colours. Offsets are of Marmousi-scale
magnitude (a few hundred m/s), making each part a genuine anomaly to
recover from bandlimited seismic data, while the 40 m cells keep the
figure blocky enough to survive low-resolution inversion.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from santa_seismic.config import ModelConfig

#: Label id reserved for the background (no Santa).
BACKGROUND_LABEL = 0


@dataclass(frozen=True)
class SantaClass:
    """One Santa body-part class: velocity offset and display colour.

    Attributes:
        name: Human-readable part name (used in colourbar labels).
        velocity_offset: Offset in m/s added to the local background velocity.
        color: Display colour as a hex string (used by the Santa colourbar).
    """

    name: str
    velocity_offset: float
    color: str


#: Santa body-part classes, keyed by pixel-art symbol.
SANTA_CLASSES: dict[str, SantaClass] = {
    "R": SantaClass("Suit and hat", 400.0, "#c1272d"),
    "W": SantaClass("Beard, hair and trim", -500.0, "#ffffff"),
    "S": SantaClass("Skin", 150.0, "#f2c29b"),
    "N": SantaClass("Nose and cheeks", 300.0, "#e2604d"),
    "K": SantaClass("Belt, boots and eyes", -250.0, "#26221f"),
    "G": SantaClass("Belt buckle", 500.0, "#e8a812"),
}

#: Label id per Santa symbol (background is label 0).
CLASS_LABELS: dict[str, int] = {symbol: index + 1 for index, symbol in enumerate(SANTA_CLASSES)}

#: Pixel art for Santa: 24 columns x 28 rows. ``.`` is background.
SANTA_ART: tuple[str, ...] = (
    "....................WW..",
    "...................RWW..",
    "............RRRRRRRR....",
    "...........RRRRRRRR.....",
    "..........RRRRRRRRR.....",
    ".......WWWWWWWWWWWW.....",
    "......WSSWWSSWWSSW......",
    "......WSSKSSSSKSSW......",
    "......WSNSSNNSSNSW......",
    "......WSSSSNNSSSSW......",
    "......WSWWWWWWWWSW......",
    "......WWWWWWWWWWWW......",
    "......WWWWWWWWWWWW......",
    ".......WWWWWWWWWW.......",
    "...RRRRWWWWWWWWWWRRRR...",
    "...RRRRRWWWWWWWWRRRRR...",
    "...RRRRRRWWWWWWRRRRRR...",
    "...RRRRRRRWWWWRRRRRRR...",
    "...RRRRRRRRWWRRRRRRRR...",
    "...RRRRRRRRWWRRRRRRRR...",
    "..SRRRRRRRRWWRRRRRRRRS..",
    "..SRRRRRRRRWWRRRRRRRRS..",
    "...RRRKKKKKGGKKKKKRRR...",
    "...RRRKKKKKGGKKKKKRRR...",
    "...RRRRRRRRRRRRRRRRRR...",
    "...WWWWWWWWWWWWWWWWWW...",
    ".....RRRRR....RRRRR.....",
    "....KKKKKKK..KKKKKKK....",
)


def validate_art(art: tuple[str, ...]) -> tuple[int, int]:
    """Validate Santa pixel art, returning ``(n_rows, n_cols)``.

    Args:
        art: Rows of the pixel-art character grid.

    Returns:
        Tuple of ``(rows, columns)``.

    Raises:
        ValueError: If the art is empty, ragged, or uses unknown symbols.
    """
    if not art:
        msg = "Santa art must not be empty"
        raise ValueError(msg)
    n_cols = len(art[0])
    allowed = {".", *SANTA_CLASSES}
    for row in art:
        if len(row) != n_cols:
            msg = "Santa art rows must all have the same length"
            raise ValueError(msg)
        unknown = set(row) - allowed
        if unknown:
            msg = f"Santa art uses unknown symbols: {sorted(unknown)}"
            raise ValueError(msg)
    return len(art), n_cols


def rasterise_labels(
    config: ModelConfig,
    art: tuple[str, ...] = SANTA_ART,
) -> NDArray[np.int8]:
    """Rasterise Santa pixel art onto the full model grid as label ids.

    Each art cell becomes a ``config.santa_cell_samples`` square block.
    Santa is centred horizontally with its top at ``config.santa_top_depth``.

    Args:
        config: Model configuration.
        art: Pixel-art rows (defaults to :data:`SANTA_ART`).

    Returns:
        Label array of shape ``(nz, nx)``; 0 is background, Santa classes
        use the ids in :data:`CLASS_LABELS`.

    Raises:
        ValueError: If the art does not fit inside the model below the
            waterbottom.
    """
    art_rows, art_cols = validate_art(art)
    cell = config.santa_cell_samples
    top = int(round(config.santa_top_depth / config.dz))
    block_rows = art_rows * cell
    block_cols = art_cols * cell
    if top < 0 or top + block_rows > config.nz or block_cols > config.nx:
        msg = "Santa does not fit inside the model at the configured placement"
        raise ValueError(msg)
    if config.santa_top_depth < config.water_depth:
        msg = "Santa must sit entirely at or below the waterbottom"
        raise ValueError(msg)

    small = np.zeros((art_rows, art_cols), dtype=np.int8)
    for symbol, label in CLASS_LABELS.items():
        small[np.array([list(row) for row in art]) == symbol] = label
    block = np.repeat(np.repeat(small, cell, axis=0), cell, axis=1)

    labels = np.zeros((config.nz, config.nx), dtype=np.int8)
    left = (config.nx - block_cols) // 2
    labels[top : top + block_rows, left : left + block_cols] = block
    return labels


def class_offset_by_label() -> NDArray[np.float32]:
    """Return velocity offset (m/s) per label id, background first."""
    offsets = np.zeros(len(CLASS_LABELS) + 1, dtype=np.float32)
    for symbol, label in CLASS_LABELS.items():
        offsets[label] = SANTA_CLASSES[symbol].velocity_offset
    return offsets


def apply_santa(
    background_vp: NDArray[np.float32],
    labels: NDArray[np.int8],
    config: ModelConfig,
) -> NDArray[np.float32]:
    """Add Santa velocity anomalies to the background model.

    Args:
        background_vp: Background velocity, shape ``(nz, nx)``.
        labels: Santa label array, same shape (see :func:`rasterise_labels`).
        config: Model configuration (for the velocity clip range).

    Returns:
        Santa-model velocity in m/s, clipped to
        ``[config.velocity_min, config.velocity_max]``.
    """
    offsets = class_offset_by_label()
    santa_vp = background_vp + offsets[labels]
    clipped: NDArray[np.float32] = np.clip(
        santa_vp, config.velocity_min, config.velocity_max
    ).astype(np.float32)
    return clipped
