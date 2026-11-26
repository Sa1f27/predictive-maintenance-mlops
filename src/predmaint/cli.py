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


@app.command()
def train() -> None:
    """Train and compare every model, register the best in MLflow and promote it if it beats the champion."""
    from predmaint.models.train import train_all

    outcome = train_all()
    for r in sorted(outcome.reports, key=lambda r: r.validation_cost):
        typer.echo(
            f"{r.model:28} validation {r.validation_cost:>8,.0f}  test {r.test_cost:>8,.0f}  "
            f"saving {r.test_saving:.0%} [{r.test_saving_low:.0%}, {r.test_saving_high:.0%}]  C {r.c_index:.3f}"
        )
    typer.echo(f"best: {outcome.best}, registered as version {outcome.version} ({outcome.alias})")


@app.command()
def ablation() -> None:
    """Retrain the champion model on age only, age plus specification, and all features, and compare."""
    from predmaint.models import ablation as study
    from predmaint.models.data import load

    table = study.run(load(settings.data_dir / "features"))
    out = settings.data_dir / "reports" / "ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out)
    for row in table.iter_rows(named=True):
        typer.echo(
            f"{row['features']:24} C {row['c_index']:.3f}  AUC@48 {row['auc_48']:.3f}  "
            f"validation {row['validation_cost']:>8,.0f}  saving {row['test_saving']:.0%} "
            f"[{row['test_saving_low']:.0%}, {row['test_saving_high']:.0%}]"
        )


if __name__ == "__main__":
    app()
