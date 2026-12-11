# SantaSeismicSynthetic

Very synthetic 2D seismic velocity models for testing inversion workflows
(such as full-waveform inversion, FWI), in the spirit of the Marmousi model:
a shallow water layer with a flat waterbottom over a simple 1D velocity
gradient, with — in the "Santa" model — a blocky picture of Santa embedded
as velocity anomalies of Marmousi-scale magnitude. The objective is to
recover Santa from bandlimited seismic data.

Two models are provided, both stored in [MDIO](https://mdio.dev) format
(and exportable to SEG-Y for users who cannot use MDIO):

- **background** — water layer + 1D gradient only. Use as the starting model.
- **santa** — the same background with Santa added. Use as the truth model.

## Quickstart

```bash
uv sync --extra mdio --extra segy
uv run santa-seismic build          # writes data/background.mdio, data/santa.mdio
```

Then open `notebooks/explore_santa_models.ipynb`: it reads the MDIO models,
plots them (including a colour scheme that makes Santa actually look like
Santa), and finishes by writing both models out as SEG-Y.

## Installation

```bash
uv add santa-seismic-synthetic
# or, from a checkout:
uv sync --extra mdio --extra segy
```

The `mdio` extra pulls in `multidimio`; the `segy` extra pulls in `segy`.
Python >= 3.12 is required (multidimio does not support older versions).

## The models

- Acoustic P-wave velocity (`velocity`, m/s) on a regular grid:
  300 x 200 samples at 10 m spacing (3000 m x 2000 m domain).
- Water: flat 1500 m/s from the surface to a 300 m deep flat waterbottom.
- Below the waterbottom: linear gradient from 1650 m/s to 4000 m/s at
  2000 m depth (Marmousi velocities span roughly 1500-5500 m/s).
- Santa: a 24 x 28 blocky pixel-art figure, each cell 40 m, centred in the
  model and entirely below the waterbottom. Each part carries a fixed
  velocity offset relative to the local background:

  - suit / hat (`R`): +400 m/s, shown red
  - beard / hair / trim (`W`): -500 m/s, shown white
  - skin (`S`): +150 m/s, shown peach
  - nose / cheeks (`N`): +300 m/s, shown rosy red-pink
  - belt / boots / eyes (`K`): -250 m/s, shown near-black
  - belt buckle (`G`): +500 m/s, shown gold

Recovered models will be smoothed and amplitude-damped, so Santa will
not sit exactly on these offsets. For a recovered anomaly, plot with
`santa_cmap_smooth(damping)` / `santa_smooth_norm(damping)` from
`santa_seismic.colormap`, with `damping` set to the estimated
recovered/truth amplitude ratio: the smooth colourmap keeps a
pure-colour plateau at each class offset with soft blends between, and
the scaled anchors keep the beard white and the suit red after
smoothing. See section 4 of the notebook for a demonstration.

## Development

```bash
uv sync --extra mdio --extra segy
uv run pytest
uv run ruff check .
uv run mypy src tests
```

## License

Apache-2.0

## Credits

Created by [SeismoForge AI](https://seismoforge.ai) and developed by
[Mark Roberts](https://github.com/GeoMarky). Project setup follows the
[segd](https://github.com/seismoforge/segd) template.
