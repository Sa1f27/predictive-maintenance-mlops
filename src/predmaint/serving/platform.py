"""
The platform: store a readout, score the truck with the champion, store the prediction, tell listeners.
REST and the Unified Namespace consumer both go through `ingest`, so there is one path into the system.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

import aiomqtt

from predmaint.serving.predictor import Predictor, Score
from predmaint.serving.store import Store
from predmaint.uns import sparkplug

log = logging.getLogger(__name__)

Listener = Callable[[Score, str], Awaitable[None]]


class Platform:
    """
    Readouts are stored as they arrive, in order. Scoring is micro-batched: every vehicle that changed during a short
    window is scored together, which shares the fixed cost of feature building across the batch (about 7 ms per
    truck in a batch of 40 against 190 ms alone). A vehicle with several new readouts in one window is scored once,
    on its latest state, which is what live monitoring needs.
    """

    def __init__(self, store: Store, predictor: Predictor, window_s: float = 0.25, max_batch: int = 512) -> None:
        self.store = store
        self.predictor = predictor
        self.window_s = window_s
        self.max_batch = max_batch
        self.listeners: list[Listener] = []
        self.sequence_gaps = 0
        self.duplicates = 0
        self.scored = 0
        self._last_seq: dict[str, int] = {}
        self._pending: dict[int, list[asyncio.Future[Score]]] = {}
        self._wake = asyncio.Event()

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
            return None
        future: asyncio.Future[Score] = asyncio.get_running_loop().create_future()
        self._pending.setdefault(vehicle_id, []).append(future)
        self._wake.set()
        return await future if wait else None

    async def run_scorer(self) -> None:
        """The batch loop: wait for work, let a window's worth of readouts arrive, score them together."""
        while True:
            await self._wake.wait()
            await asyncio.sleep(self.window_s)
            self._wake.clear()
            batch = dict(list(self._pending.items())[: self.max_batch])
            for vehicle_id in batch:
                del self._pending[vehicle_id]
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

    async def _score_batch(self, batch: dict[int, list[asyncio.Future[Score]]]) -> None:
        readouts, specs = await self.store.histories(list(batch))
        known = set(specs["vehicle_id"].to_list())
        for vehicle_id in set(batch) - known:  # readouts arrived before the truck's specification
            for f in batch.pop(vehicle_id):
                f.set_exception(LookupError(f"vehicle {vehicle_id} has no specification yet"))
        if not batch:
            return
        scores = await asyncio.to_thread(self.predictor.score, readouts, specs)
        await self.store.add_predictions(scores, self.predictor.version)
        self.scored += len(scores)
        for score in scores:
            for f in batch.get(score.vehicle_id, []):
                if not f.done():
                    f.set_result(score)
            for listener in self.listeners:
                try:
                    await listener(score, self.predictor.version)
                except Exception:
                    log.exception("listener failed for vehicle %s", score.vehicle_id)

    def _check_sequence(self, node: str, seq: int) -> None:
        last = self._last_seq.get(node)
        if last is not None and seq != (last + 1) % 256:
            self.sequence_gaps += 1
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
