from pathlib import Path

from typer.testing import CliRunner

from santa_seismic.cli import app


def test_cli_build_writes_both_models(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["build", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "background.mdio").exists()
    assert (tmp_path / "santa.mdio").exists()


def test_cli_refuses_overwrite_without_flag(tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["build", "--output-dir", str(tmp_path)]).exit_code == 0
    refused = runner.invoke(app, ["build", "--output-dir", str(tmp_path)])
    assert refused.exit_code != 0
    forced = runner.invoke(app, ["build", "--output-dir", str(tmp_path), "--overwrite"])
    assert forced.exit_code == 0, forced.output
