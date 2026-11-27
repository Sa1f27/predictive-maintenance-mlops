"""Command line entry point: `predmaint <command>`."""

from typing import Any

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
    """Train and compare every model and register the best in MLflow as the challenger (the first as champion)."""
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


@app.command()
def export(alias: str = "champion") -> None:
    """Export the registered model with this alias as a serving bundle in data/serving."""
    from predmaint.serving.predictor import export_bundle

    dest = export_bundle(settings.data_dir / "serving" / alias, alias)
    typer.echo(f"exported {alias} (version {(dest / 'version.txt').read_text().strip()}) to {dest}")


@app.command()
def skew() -> None:
    """How far the validation and test trucks sit from the training reference (PSI per feature and on the output)."""
    import polars as pl

    from predmaint.monitoring.drift import SIGNIFICANT
    from predmaint.monitoring.skew import split_skew
    from predmaint.serving.predictor import Predictor

    table = split_skew(Predictor.from_dir(settings.data_dir / "serving" / "champion"), settings.data_dir / "features")
    out = settings.data_dir / "reports" / "split_skew.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out)
    for split in ("validation", "test"):
        shifted = table.filter(pl.col(f"psi_{split}") >= SIGNIFICANT).height
        typer.echo(f"{split}: {shifted} of {table.height} variables shifted significantly (PSI >= {SIGNIFICANT})")
    for row in table.head(12).iter_rows(named=True):
        typer.echo(f"  {row['variable']:22s} test {row['psi_test']:6.2f}   validation {row['psi_validation']:6.2f}")
    typer.echo(f"written to {out}")


@app.command()
def ask(question: str) -> None:
    """Ask the maintenance copilot about the live fleet (needs the platform running and an LLM key in .env)."""
    import asyncio

    from predmaint.copilot.agent import Copilot, default_client

    answer = asyncio.run(Copilot(default_client()).ask(question))
    for call in answer.calls:
        typer.echo(f"  [{call.name}({', '.join(f'{k}={v}' for k, v in call.arguments.items())})]")
    typer.echo(answer.text)


@app.command()
def mcp(transport: str = "stdio", port: int = 8020) -> None:
    """Serve the fleet tools over the Model Context Protocol (stdio for desktop clients, or streamable-http)."""
    from predmaint.copilot import mcp_server

    mcp_server.run(transport, port)


@app.command("onnx-eval")
def onnx_eval() -> None:
    """Compare the champion under ONNX Runtime with LightGBM: alert parity and latency (needs `--group onnx`)."""
    from predmaint.models.onnx_eval import evaluate

    r = evaluate()
    typer.echo(f"validation trucks: {r.rows}")
    typer.echo(f"largest window probability gap: {r.max_prob_gap:.2e}")
    typer.echo(f"same cost-optimal alert: {r.alert_agreement:.2%}")
    typer.echo(
        f"40-truck batch, 4 hazard intervals: LightGBM {r.lightgbm_ms_batch:.1f} ms, ONNX {r.onnx_ms_batch:.1f} ms"
    )
    typer.echo(f"all {r.rows} trucks: LightGBM {r.lightgbm_ms_all:.0f} ms, ONNX {r.onnx_ms_all:.0f} ms")


@app.command()
def promote(dry_run: bool = False) -> None:
    """Promote the challenger if it passes the gate: lower validation cost, enough shadow evidence, workshop load."""
    from predmaint.models import promotion

    evidence = promotion.gather()
    decision = promotion.decide(evidence)
    typer.echo(f"challenger version {evidence.challenger} against champion version {evidence.champion}")
    for reason in decision.reasons:
        typer.echo(f"  - {reason}")
    if not decision.promote:
        typer.echo("not promoted")
        raise typer.Exit(1)
    if dry_run:
        typer.echo("passes the gate (dry run: nothing changed)")
        return
    promotion.promote(evidence)
    typer.echo(f"promoted: version {evidence.challenger} is champion, {evidence.champion} kept as previous")


@app.command()
def rollback() -> None:
    """Put the previous champion back in service; serving reloads it within seconds."""
    from predmaint.models import promotion

    typer.echo(f"champion is version {promotion.rollback()} again")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8010) -> None:
    """Run the API (and the Unified Namespace consumer when PREDMAINT_MQTT_HOST is set)."""
    import asyncio
    import logging
    import sys

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings.api_port = port  # the copilot reads the API it runs in over loopback
    server = uvicorn.Server(uvicorn.Config("predmaint.serving.api:app", host=host, port=port, log_level="info"))
    # psycopg's async driver needs the selector loop; it is the default everywhere but Windows.
    factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    asyncio.run(server.serve(), loop_factory=factory)


def _run_async(coro: Any) -> None:
    """Run with the selector loop on Windows: aiomqtt and psycopg need socket readers the default loop lacks."""
    import asyncio
    import logging
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None)


@app.command()
def simulate(
    *,
    trucks: int = 40,
    interval: float = 1.0,
    drift_after: int | None = None,
    drift_sensor: str = "666_0",
    drift_factor: float = 1.5,
    stagger: int = 0,
) -> None:
    """
    Run the fleet simulator: an OPC UA server replaying held-out test trucks. With --drift-after N, from tick N on
    one counter is recalibrated across the fleet (it counts --drift-factor times faster), for drift monitoring.
    With --stagger N, trucks come online at random over the first N ticks, so the fleet holds every age.
    """
    from predmaint.edge import simulator

    drift = simulator.Drift(drift_sensor, drift_factor, drift_after) if drift_after is not None else None
    _run_async(simulator.run(trucks, interval, drift, stagger))


@app.command()
def gateway(opcua: str = "opc.tcp://localhost:4840/predmaint/", mqtt_host: str = "localhost") -> None:
    """Run the edge gateway: OPC UA to Sparkplug B on the Unified Namespace."""
    from predmaint.edge import gateway as edge

    _run_async(edge.run(opcua, mqtt_host))


if __name__ == "__main__":
    app()
