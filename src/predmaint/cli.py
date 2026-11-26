"""Command line entry point: `predmaint <command>`."""

import typer

from predmaint.config import settings

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def download() -> None:
    """Download the SCANIA Component X dataset (about 1.65 GB) and verify every file."""
    from predmaint.data.download import download_all

    paths = download_all(settings.raw_dir)
    typer.echo(f"{len(paths)} files verified in {settings.raw_dir}")


@app.command()
def prepare() -> None:
    """Validate the raw CSVs against their data contracts and write them as Parquet."""
    from predmaint.data.prepare import prepare_all

    for name, rows in prepare_all(settings.raw_dir, settings.processed_dir).items():
        typer.echo(f"{name}: {rows:,} rows")


@app.command()
def features() -> None:
    """Build the training, validation and test feature tables from the validated Parquet files."""
    from predmaint.features.datasets import build_all

    for name, rows in build_all(settings.processed_dir, settings.data_dir / "features").items():
        typer.echo(f"{name}: {rows:,} rows")


if __name__ == "__main__":
    app()
