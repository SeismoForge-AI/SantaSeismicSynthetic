"""Command-line interface for building the Santa seismic models."""

from pathlib import Path
from typing import Annotated

import typer

from santa_seismic.model import build_models

app = typer.Typer(help="Build the SantaSeismicSynthetic velocity models.")


@app.callback()
def _main() -> None:
    """SantaSeismicSynthetic command-line interface."""


@app.command()
def build(
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory to write background.mdio and santa.mdio into."),
    ] = Path("data"),
    overwrite: Annotated[
        bool,
        typer.Option(help="Overwrite existing MDIO datasets."),
    ] = False,
) -> None:
    """Build the background and Santa models and write them as MDIO."""
    from santa_seismic.mdio_io import write_mdio  # noqa: PLC0415

    models = build_models()
    targets = [
        (
            output_dir / "background.mdio",
            models.background_vp,
            None,
            "background",
        ),
        (output_dir / "santa.mdio", models.santa_vp, models.labels, "santa"),
    ]
    for path, velocity, labels, name in targets:
        if path.exists() and not overwrite:
            typer.echo(
                f"{path} already exists; pass --overwrite to replace it.",
                err=True,
            )
            raise typer.Exit(code=1)
        write_mdio(path, velocity, models.config, labels, model_name=name, overwrite=overwrite)
        typer.echo(f"Wrote {path}")


if __name__ == "__main__":
    app()
