"""Santa colour schemes: exact, smoothed-recovery, and full-colour views.

Three renderings make Santa recognisable, depending on what you have:

- :func:`santa_cmap` / :func:`santa_norm` colour the *exact anomaly* field
  (Santa minus background) with discrete bins: every class offset gets its
  class colour and the zero anomaly gets a neutral sediment colour. Use
  for the truth model.
- :func:`santa_cmap_smooth` / :func:`santa_smooth_norm` colour a *recovered*
  anomaly. FWI recovery is smoothed and amplitude-damped, so exact-offset
  bins mislead (a damped beard can land in the belt's bin and turn black).
  The smooth colourmap has a pure-colour plateau at each offset with a
  short blend zone between classes (soft, anti-aliased edges under blur),
  and ``damping`` rescales every anchor to the recovered amplitude range
  so the class hues survive.
- :func:`santa_rgba` colours the *velocity* model itself by Santa label:
  Santa pixels take their pure class colours (red suit, white beard, gold
  buckle...) while background pixels are shaded by velocity from water
  blue down to sediment tan, so the water layer and gradient still show.
"""

import numpy as np
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import ListedColormap
from matplotlib.colors import Normalize
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from numpy.typing import NDArray

from santa_seismic.santa import BACKGROUND_LABEL
from santa_seismic.santa import CLASS_LABELS
from santa_seismic.santa import SANTA_CLASSES

#: Colour for the zero anomaly / background in the anomaly colourbar.
BACKGROUND_ANOMALY_COLOR = "#d6c9a8"

#: Background velocity shading ramp (water blue to deep sediment tan).
_BACKGROUND_RAMP = LinearSegmentedColormap.from_list(
    "santa_background",
    ["#8fc3d9", "#a8c8c4", "#c9c39f", "#b09a72"],
)


def _offset_colour_pairs() -> list[tuple[float, str, str]]:
    """Return ``(offset, colour, label)`` sorted by offset, background included."""
    pairs = [(0.0, BACKGROUND_ANOMALY_COLOR, "Background (0 m/s)")]
    for _symbol, cls in SANTA_CLASSES.items():
        sign = "+" if cls.velocity_offset >= 0 else ""
        label = f"{cls.name} ({sign}{cls.velocity_offset:.0f} m/s)"
        pairs.append((cls.velocity_offset, cls.color, label))
    return sorted(pairs, key=lambda item: item[0])


def santa_cmap() -> ListedColormap:
    """Discrete colourmap for the Santa anomaly field.

    Colours are ordered by ascending velocity offset, from the most
    negative offset (white beard) through the neutral background to the
    most positive (gold buckle). Pair with :func:`santa_norm`.

    Returns:
        A :class:`~matplotlib.colors.ListedColormap` with one colour per
        Santa class plus background.
    """
    colours = [colour for _, colour, _ in _offset_colour_pairs()]
    return ListedColormap(colours, name="santa_anomaly")


def santa_norm(vmin: float | None = None, vmax: float | None = None) -> BoundaryNorm:
    """Boundary normalisation matching :func:`santa_cmap` bins.

    Bins are centred on the class offsets, so each exact offset value
    lands in its own colour. Outer edges extend half a bin beyond the
    extreme offsets (optionally clipped to ``vmin``/``vmax``).

    Args:
        vmin: Optional clip for the lowest bin edge.
        vmax: Optional clip for the highest bin edge.

    Returns:
        A :class:`~matplotlib.colors.BoundaryNorm`.
    """
    offsets = np.array([offset for offset, _, _ in _offset_colour_pairs()])
    midpoints = 0.5 * (offsets[:-1] + offsets[1:])
    low = offsets[0] - 0.5 * (offsets[1] - offsets[0])
    high = offsets[-1] + 0.5 * (offsets[-1] - offsets[-2])
    edges = np.concatenate(([low], midpoints, [high]))
    if vmin is not None:
        edges[0] = max(float(edges[0]), float(vmin))
    if vmax is not None:
        edges[-1] = min(float(edges[-1]), float(vmax))
    return BoundaryNorm(edges, ncolors=len(offsets))


#: Anomaly limits (m/s) spanned by the smooth colourmap at ``damping=1``.
ANOMALY_VMIN = -600.0
ANOMALY_VMAX = 600.0


def _validate_damping(damping: float) -> None:
    """Raise ``ValueError`` unless ``damping`` is positive."""
    if damping <= 0:
        msg = "damping must be positive"
        raise ValueError(msg)


def santa_cmap_smooth(
    damping: float = 1.0,
    *,
    transition_m_s: float = 60.0,
) -> LinearSegmentedColormap:
    """Smooth (soft-discrete) colourmap for a recovered anomaly field.

    An FWI recovery of Santa is a smoothed, amplitude-damped version of
    the truth anomaly, so values fall *between* the class offsets and
    rarely reach them. This colourmap keeps a pure-colour plateau around
    each class offset and blends colours over ``transition_m_s`` (full
    width, at truth scale) centred on the midpoint between neighbouring
    offsets. Blurred edges therefore look anti-aliased instead of
    stepping through the wrong bin, and interiors keep their class hue.

    Set ``damping`` to the estimated recovered/truth amplitude ratio
    (e.g. 0.7 if recovery returns ~70% of the anomaly amplitude, roughly
    the ratio of robust recovered-anomaly extremes to the truth offsets).
    Every anchor and the colour limits then scale by ``damping``, so a
    damped beard lands back on the white plateau instead of the belt's
    black bin. Pair with :func:`santa_smooth_norm` using the same value.

    Args:
        damping: Recovered/truth amplitude ratio anchors are scaled by.
        transition_m_s: Blend width in m/s at truth scale (scaled by
            ``damping`` internally); must be narrower than the smallest
            class-offset spacing (100 m/s).

    Returns:
        A :class:`~matplotlib.colors.LinearSegmentedColormap` spanning
        :data:`ANOMALY_VMIN`.. :data:`ANOMALY_VMAX` times ``damping``.

    Raises:
        ValueError: If ``damping`` is not positive or ``transition_m_s``
            is not in ``(0, 100)``.
    """
    _validate_damping(damping)
    pairs = _offset_colour_pairs()
    offsets = np.array([offset for offset, _, _ in pairs]) * damping
    colours = [colour for _, colour, _ in pairs]
    min_gap = float(np.min(np.diff(offsets)))
    if not 0.0 < transition_m_s * damping < min_gap:
        msg = "transition_m_s must be positive and narrower than the class spacing"
        raise ValueError(msg)
    half = 0.5 * transition_m_s * damping
    vmin = ANOMALY_VMIN * damping
    vmax = ANOMALY_VMAX * damping
    stop_offsets: list[float] = [vmin]
    stop_colours: list[str] = [colours[0]]
    for index, (offset, colour) in enumerate(zip(offsets, colours, strict=True)):
        stop_offsets.append(float(offset))
        stop_colours.append(colour)
        if index < len(offsets) - 1:
            midpoint = 0.5 * (float(offset) + float(offsets[index + 1]))
            stop_offsets += [midpoint - half, midpoint + half]
            stop_colours += [colour, colours[index + 1]]
    stop_offsets.append(vmax)
    stop_colours.append(colours[-1])
    stops = [
        ((offset - vmin) / (vmax - vmin), colour)
        for offset, colour in zip(stop_offsets, stop_colours, strict=True)
    ]
    return LinearSegmentedColormap.from_list("santa_smooth", stops)


def santa_smooth_norm(damping: float = 1.0) -> Normalize:
    """Normalisation matching :func:`santa_cmap_smooth`.

    Args:
        damping: Same damping used for :func:`santa_cmap_smooth`.

    Returns:
        A :class:`~matplotlib.colors.Normalize` spanning
        :data:`ANOMALY_VMIN`.. :data:`ANOMALY_VMAX` times ``damping``.

    Raises:
        ValueError: If ``damping`` is not positive.
    """
    _validate_damping(damping)
    return Normalize(vmin=ANOMALY_VMIN * damping, vmax=ANOMALY_VMAX * damping)


def santa_tick_labels() -> tuple[NDArray[np.float64], list[str]]:
    """Colourbar tick positions (offsets) and labels for the anomaly plot.

    Returns:
        Tuple of tick positions in m/s and human-readable tick labels,
        one per Santa class plus background, ordered by offset.
    """
    pairs = _offset_colour_pairs()
    positions = np.array([offset for offset, _, _ in pairs], dtype=np.float64)
    labels = [label for _, _, label in pairs]
    return positions, labels


def colour_by_label() -> list[str]:
    """Return display hex colours indexed by label id (background first)."""
    inverse = {label: symbol for symbol, label in CLASS_LABELS.items()}
    colours = [BACKGROUND_ANOMALY_COLOR]
    for label in sorted(inverse):
        colours.append(SANTA_CLASSES[inverse[label]].color)
    return colours


def santa_rgba(
    velocity_vp: NDArray[np.float32],
    labels: NDArray[np.int8],
    vmin: float = 1500.0,
    vmax: float = 4000.0,
) -> NDArray[np.float32]:
    """Build an RGBA image of the Santa model in full Santa colours.

    Background pixels (label 0) are shaded by velocity through a
    water-blue to sediment-tan ramp between ``vmin`` and ``vmax``; Santa
    pixels take their pure class colours.

    Args:
        velocity_vp: Santa-model velocity in m/s, shape ``(nz, nx)``.
        labels: Santa label array of the same shape (0 = background).
        vmin: Velocity mapped to the top of the background ramp.
        vmax: Velocity mapped to the bottom of the background ramp.

    Returns:
        RGBA array of shape ``(nz, nx, 4)``, dtype float32, values in [0, 1].

    Raises:
        ValueError: If ``velocity_vp`` and ``labels`` shapes differ.
    """
    if velocity_vp.shape != labels.shape:
        msg = "velocity_vp and labels must have the same shape"
        raise ValueError(msg)
    scaled = np.clip((velocity_vp - vmin) / (vmax - vmin), 0.0, 1.0)
    rgba: NDArray[np.float32] = _BACKGROUND_RAMP(scaled).astype(np.float32)
    for symbol, label in CLASS_LABELS.items():
        mask = labels == label
        if np.any(mask):
            rgba[mask] = np.array(to_rgba(SANTA_CLASSES[symbol].color), dtype=np.float32)
    rgba[labels == BACKGROUND_LABEL] = _BACKGROUND_RAMP(scaled[labels == BACKGROUND_LABEL])
    return rgba.astype(np.float32)


def santa_colorbar_patches() -> list[Patch]:
    """Legend patches naming each Santa class colour and its offset.

    Returns:
        A list of :class:`~matplotlib.patches.Patch` handles (background
        first, then classes in symbol order) suitable for a legend.
    """
    patches = [Patch(facecolor=BACKGROUND_ANOMALY_COLOR, label="Background (0 m/s)")]
    for _symbol, cls in SANTA_CLASSES.items():
        sign = "+" if cls.velocity_offset >= 0 else ""
        label = f"{cls.name} ({sign}{cls.velocity_offset:.0f} m/s)"
        patches.append(Patch(facecolor=cls.color, edgecolor="#333333", label=label))
    return patches
