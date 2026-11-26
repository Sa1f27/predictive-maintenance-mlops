"""
The platform: store a readout, score the truck, store the prediction, tell listeners.
REST and the Unified Namespace consumer both go through `ingest`, so there is one path into the system.

Two models can be live. The champion's assessments drive alerts, the fleet view and the digital twin. A challenger,
when one is exported, is scored in shadow on the very same feature rows and its assessments are stored under its own
role, which is the evidence `predmaint promote` needs. Both are reloaded from their bundles without a restart when
a new version is exported, and the champion's inputs and outputs feed the drift monitor.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import aiomqtt
import polars as pl

from predmaint.monitoring import metrics
from predmaint.monitoring.drift import DriftMonitor
from predmaint.serving.predictor import Predictor, Score
from predmaint.serving.store import Store
from predmaint.uns import sparkplug

log = logging.getLogger(__name__)

Listener = Callable[[Score, str], Awaitable[None]]
WINDOW_LABELS = ("none", "24-48", "12-24", "6-12", "0-6")  # alert classes 0..4


def _bundle_version(bundle: Path) -> str | None:
    version = bundle / "version.txt"
    return version.read_text().strip() if version.exists() else None


class Platform:
    """
    Readouts are stored as they arrive, in order. Scoring is micro-batched: every vehicle that changed during a short
    window is scored together, which shares the fixed cost of feature building across the batch (about 7 ms per
    truck in a batch of 40 against 190 ms alone). A vehicle with several new readouts in one window is scored once,
    on its latest state, which is what live monitoring needs.
    """

    def __init__(
        self,
        store: Store,
        predictor: Predictor,
        challenger: Predictor | None = None,
        window_s: float = 0.25,
        max_batch: int = 512,
    ) -> None:
        self.store = store
        self.window_s = window_s
        self.max_batch = max_batch
        self.listeners: list[Listener] = []
        self.sequence_gaps = 0
        self.duplicates = 0
        self.scored = 0
        self.predictor = predictor
        self.challenger: Predictor | None = None
        self.monitor: DriftMonitor | None = None
        self._set_champion(predictor)
        self._set_challenger(challenger)
        self._last_seq: dict[str, int] = {}
        self._pending: dict[int, list[asyncio.Future[Score]]] = {}
        self._wake = asyncio.Event()
        self._latest_alert: dict[int, int] = {}
        self._shadow = [0, 0, 0.0]  # assessments, alert agreements, summed absolute risk gap

    # models

    def _set_champion(self, predictor: Predictor) -> None:
        metrics.MODEL.clear()
        self.predictor = predictor
        self.monitor = DriftMonitor(predictor.reference) if predictor.reference else None
        metrics.MODEL.labels("champion", predictor.version).set(1)
        if self.challenger:
            metrics.MODEL.labels("challenger", self.challenger.version).set(1)

    def _set_challenger(self, challenger: Predictor | None) -> None:
        self.challenger = challenger
        self._shadow = [0, 0, 0.0]
        metrics.SHADOW_AGREEMENT.set(float("nan"))
        metrics.SHADOW_RISK_GAP.set(float("nan"))
        self._set_champion(self.predictor)  # refresh the model info labels

    async def watch_models(self, serving_dir: Path, interval_s: float = 5.0) -> None:
        """Hot reload: when an exported bundle's version changes, load it and swap it in between batches."""
        while True:
            await asyncio.sleep(interval_s)
            try:
                champion = _bundle_version(serving_dir / "champion")
                if champion and champion != self.predictor.version:
                    loaded = await asyncio.to_thread(Predictor.from_dir, serving_dir / "champion")
                    log.info("champion reloaded: version %s replaces %s", loaded.version, self.predictor.version)
                    self._set_champion(loaded)
                challenger = _bundle_version(serving_dir / "challenger")
                current = self.challenger.version if self.challenger else None
                if challenger == self.predictor.version:
                    challenger = None  # a challenger that has been promoted is no longer a challenger
                if challenger != current:
                    shadow = (
                        await asyncio.to_thread(Predictor.from_dir, serving_dir / "challenger") if challenger else None
                    )
                    log.info("challenger now %s (was %s)", challenger, current)
                    self._set_challenger(shadow)
            except Exception:
                log.exception("model reload failed; keeping the models in service")

    # ingest

    @property
    def queued(self) -> int:
        return len(self._pending)

    async def register(self, vehicle_id: int, specs: dict[str, str]) -> None:
        await self.store.upsert_vehicle(vehicle_id, specs)

    async def ingest(
        self, vehicle_id: int, time_step: float, values: dict[str, float | None], wait: bool = True
    ) -> Score | None:
        """
        Store a readout and queue the vehicle for scoring. With `wait`, return its score once the batch is done.
        A repeated delivery returns None and changes nothing.
        """
        if not await self.store.add_readout(vehicle_id, time_step, values):
            self.duplicates += 1
            metrics.DUPLICATES.inc()
            return None
        metrics.READOUTS.inc()
        future: asyncio.Future[Score] = asyncio.get_running_loop().create_future()
        self._pending.setdefault(vehicle_id, []).append(future)
        metrics.QUEUE.set(len(self._pending))
        self._wake.set()
        return await future if wait else None

    # scoring

    async def run_scorer(self) -> None:
        """The batch loop: wait for work, let a window's worth of readouts arrive, score them together."""
        while True:
            await self._wake.wait()
            await asyncio.sleep(self.window_s)
            self._wake.clear()
            batch = dict(list(self._pending.items())[: self.max_batch])
            for vehicle_id in batch:
                del self._pending[vehicle_id]
            metrics.QUEUE.set(len(self._pending))
            if self._pending:
                self._wake.set()
            try:
                await self._score_batch(batch)
            except Exception as exc:
                log.exception("scoring a batch of %s vehicles failed", len(batch))
                for futures in batch.values():
                    for f in futures:
                        if not f.done():
                            f.set_exception(exc)

    def _assess(self, table: pl.DataFrame) -> tuple[list[Score], list[Score]]:
        """Both models on the same feature rows; runs in a worker thread."""
        champion = self.predictor.assess(table)
        shadow = self.challenger.assess(table, explain=False) if self.challenger else []
        return champion, shadow

    async def _score_batch(self, batch: dict[int, list[asyncio.Future[Score]]]) -> None:
        started = time.perf_counter()
        readouts, specs = await self.store.histories(list(batch))
        known = set(specs["vehicle_id"].to_list())
        for vehicle_id in set(batch) - known:  # readouts arrived before the truck's specification
            for f in batch.pop(vehicle_id):
                f.set_exception(LookupError(f"vehicle {vehicle_id} has no specification yet"))
        if not batch:
            return
        predictor, challenger = self.predictor, self.challenger  # a reload mid-batch must not mix versions
        table = await asyncio.to_thread(predictor.features, readouts, specs)
        scores, shadow = await asyncio.to_thread(self._assess, table)
        await self.store.add_predictions(scores, predictor.version)
        if challenger and shadow:
            await self.store.add_predictions(shadow, challenger.version, role="challenger")
        self._record(table, scores, shadow, started)

        for score in scores:
            for f in batch.get(score.vehicle_id, []):
                if not f.done():
                    f.set_result(score)
            for listener in self.listeners:
                try:
                    await listener(score, predictor.version)
                except Exception:
                    log.exception("listener failed for vehicle %s", score.vehicle_id)

    def _record(self, table: pl.DataFrame, scores: list[Score], shadow: list[Score], started: float) -> None:
        self.scored += len(scores)
        metrics.SCORED.labels("champion").inc(len(scores))
        metrics.BATCH_SIZE.observe(len(scores))
        metrics.BATCH_SECONDS.observe(time.perf_counter() - started)
        for s in scores:
            metrics.RISK.observe(s.risk_48)
            self._latest_alert[s.vehicle_id] = s.alert_window
        for window, label in enumerate(WINDOW_LABELS):
            metrics.FLEET_ALERTS.labels(label).set(sum(a == window for a in self._latest_alert.values()))

        if shadow:
            metrics.SCORED.labels("challenger").inc(len(shadow))
            for c, s in zip(scores, shadow, strict=True):
                self._shadow[0] += 1
                self._shadow[1] += int(c.alert_window == s.alert_window)
                self._shadow[2] += abs(c.risk_48 - s.risk_48)
            metrics.SHADOW_AGREEMENT.set(self._shadow[1] / self._shadow[0])
            metrics.SHADOW_RISK_GAP.set(self._shadow[2] / self._shadow[0])

        if self.monitor:
            self.monitor.observe(table.sort("vehicle_id"), [s.risk_48 for s in scores])

    async def run_drift(self, interval_s: float = 10.0) -> None:
        """Refresh the drift gauges. PSI over a few thousand rows costs milliseconds, so a fixed cadence is fine."""
        while True:
            await asyncio.sleep(interval_s)
            if not self.monitor:
                continue
            status = await asyncio.to_thread(self.monitor.status)
            metrics.DRIFT_SAMPLES.set(status.samples)
            metrics.DRIFT_SHARE.set(status.drift_share)
            metrics.PREDICTION_PSI.set(status.prediction_psi)
            metrics.DRIFT_DETECTED.set(1 if status.status == "drift" else 0)
            metrics.FEATURE_SHIFT.set(1 if status.status == "feature shift" else 0)
            for feature, value in status.features:
                metrics.FEATURE_PSI.labels(feature).set(value)

    # unified namespace

    def _check_sequence(self, node: str, seq: int) -> None:
        last = self._last_seq.get(node)
        if last is not None and seq != (last + 1) % 256:
            self.sequence_gaps += 1
            metrics.SEQUENCE_GAPS.inc()
            log.warning("sparkplug sequence gap on %s: %s after %s", node, seq, last)
        self._last_seq[node] = seq

    async def handle(self, message: sparkplug.Message) -> None:
        if message.kind == "NBIRTH":  # a (re)started edge node begins a new sequence at 0
            self._last_seq[message.node] = message.seq
            return
        self._check_sequence(message.node, message.seq)
        if message.device is None:
            return
        vehicle_id = sparkplug.vehicle_of(message.device)
        if message.kind == "DBIRTH":
            specs = {k.removeprefix("Properties/"): str(v) for k, v in message.metrics.items()}
            await self.register(vehicle_id, specs)
        elif message.kind == "DDATA":
            time_step = float(message.metrics["Readout/time_step"])
            values: dict[str, float | None] = {
                k.removeprefix("Readout/"): float(v)
                for k, v in message.metrics.items()
                if k != "Readout/time_step" and isinstance(v, int | float)
            }
            await self.ingest(vehicle_id, time_step, values, wait=False)

    async def consume(self, host: str, port: int) -> None:
        """Subscribe to the fleet's Sparkplug B namespace and ingest every message. Reconnects if the broker drops."""
        while True:
            try:
                async with aiomqtt.Client(host, port, identifier="predmaint-platform") as client:
                    await client.subscribe(f"{sparkplug.NAMESPACE}/{sparkplug.GROUP}/#", qos=1)
                    log.info("subscribed to the unified namespace at %s:%s", host, port)
                    async for msg in client.messages:
                        if not isinstance(msg.payload, bytes | bytearray):
                            continue
                        parsed = sparkplug.parse(str(msg.topic), bytes(msg.payload))
                        if parsed is not None:
                            try:
                                await self.handle(parsed)
                            except Exception:
                                log.exception("could not ingest %s", msg.topic)
            except aiomqtt.MqttError as exc:
                log.warning("broker unavailable (%s); retrying in 3 s", exc)
                await asyncio.sleep(3)
