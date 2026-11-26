"""
A fleet of trucks as an OPC UA server (IEC 62541), replaying real held-out test trucks readout by readout.

Address space:
    Objects/Fleet/Truck_<id>
        Specification/Spec_0 .. Spec_7   properties
        Counters/<variable>              Double
        Histograms/<variable>            Double[] (one value per bin)
        TimeStep                         Double, written last so a reader always sees a complete readout

The source data has rare gaps; a cumulative counter's last known value is written instead, which is exactly what the
feature pipeline would fill in, so scores match the offline ones.

Staggered start: with `stagger`, each truck comes online at a random tick within that many ticks, so the live fleet
holds trucks of every age, as a real one does, instead of a whole fleet that was born at the same moment.

Drift scenario: from a given tick, one counter is recalibrated fleet-wide, as after a firmware update that changes
its unit or sampling. It keeps counting up from where it was, only faster, which is what a real recalibration of a
cumulative counter looks like and what the drift monitor has to notice.
"""

import asyncio
import logging
import random
from dataclasses import dataclass

import polars as pl
from asyncua import Node, Server, ua

from predmaint.config import settings
from predmaint.data.schema import COUNTER_COLUMNS, HISTOGRAM_COLUMNS, SENSOR_COLUMNS, SPEC_COLUMNS

log = logging.getLogger(__name__)

NAMESPACE = "urn:predmaint:scania-fleet"
ENDPOINT = "opc.tcp://0.0.0.0:4840/predmaint/"


def pick_trucks(count: int, seed: int = 42) -> list[int]:
    """Half trucks that fail within 24 steps of their last readout, half healthy, so the live fleet has both."""
    labels = pl.read_parquet(settings.processed_dir / "test_targets.parquet")
    rng = random.Random(seed)
    failing = labels.filter(pl.col("class_label") >= 2)["vehicle_id"].to_list()
    healthy = labels.filter(pl.col("class_label") == 0)["vehicle_id"].to_list()
    half = count // 2
    return sorted(rng.sample(failing, min(half, len(failing))) + rng.sample(healthy, count - half))


def load_histories(vehicle_ids: list[int]) -> dict[int, pl.DataFrame]:
    readouts = (
        pl.read_parquet(settings.processed_dir / "test_readouts.parquet")
        .filter(pl.col("vehicle_id").is_in(vehicle_ids))
        .sort("vehicle_id", "time_step")
        .with_columns(pl.col(SENSOR_COLUMNS).forward_fill().over("vehicle_id").fill_null(0.0))
    )
    return {int(vid[0]): frame for vid, frame in readouts.group_by("vehicle_id", maintain_order=True)}


@dataclass(frozen=True)
class Drift:
    sensor: str
    factor: float
    after_tick: int


class Truck:
    def __init__(self, vehicle_id: int, history: pl.DataFrame) -> None:
        self.vehicle_id = vehicle_id
        self.rows = history.to_dicts()
        self.position = 0
        self.counters: dict[str, Node] = {}
        self.histograms: dict[str, Node] = {}
        self.time_step: Node | None = None
        self._drift_base: float | None = None

    async def build(self, fleet: Node, idx: int, specs: dict[str, str]) -> None:
        obj = await fleet.add_object(idx, f"Truck_{self.vehicle_id}")
        spec_folder = await obj.add_folder(idx, "Specification")
        for name in SPEC_COLUMNS:
            await spec_folder.add_property(idx, name, specs[name])
        counters = await obj.add_folder(idx, "Counters")
        for col in COUNTER_COLUMNS:
            self.counters[col] = await counters.add_variable(idx, col.removesuffix("_0"), 0.0)
        histograms = await obj.add_folder(idx, "Histograms")
        for var, bins in HISTOGRAM_COLUMNS.items():
            self.histograms[var] = await histograms.add_variable(
                idx, var, [0.0] * len(bins), varianttype=ua.VariantType.Double
            )
        self.time_step = await obj.add_variable(idx, "TimeStep", -1.0)

    @property
    def done(self) -> bool:
        return self.position >= len(self.rows)

    def _drifted(self, row: dict[str, float], drift: Drift | None, tick: int) -> dict[str, float]:
        if drift is None or tick < drift.after_tick:
            return row
        raw = float(row[drift.sensor])
        if self._drift_base is None:
            self._drift_base = raw
        return {**row, drift.sensor: self._drift_base + drift.factor * (raw - self._drift_base)}

    async def advance(self, server: Server, drift: Drift | None = None, tick: int = 0) -> None:
        """
        Publish the next readout: values first, the time step last. Writes go straight to the server's address space
        (no client service round trip), which keeps a tick of a large fleet in milliseconds.
        """
        assert self.time_step is not None
        row = self._drifted(self.rows[self.position], drift, tick)

        async def write(node: Node, value: float | list[float]) -> None:
            kind = ua.VariantType.Double
            await server.write_attribute_value(node.nodeid, ua.DataValue(ua.Variant(value, kind)))

        for col, node in self.counters.items():
            await write(node, float(row[col]))
        for var, node in self.histograms.items():
            await write(node, [float(row[c]) for c in HISTOGRAM_COLUMNS[var]])
        await write(self.time_step, float(row["time_step"]))
        self.position += 1


def _watched(server: Server) -> int:
    """Data-change monitored items across all client subscriptions (asyncua keeps no public count of these)."""
    subscriptions = server.iserver.subscription_service.subscriptions.values()
    return sum(len(sub.monitored_item_srv._monitored_items) for sub in subscriptions)


async def run(
    count: int = 40,
    interval_s: float = 1.0,
    drift: Drift | None = None,
    stagger: int = 0,
    wait_for_subscriber: bool = True,
) -> None:
    ids = pick_trucks(count)
    histories = load_histories(ids)
    specs = pl.read_parquet(settings.processed_dir / "test_specifications.parquet").filter(
        pl.col("vehicle_id").is_in(ids)
    )
    spec_of = {r["vehicle_id"]: {c: r[c] for c in SPEC_COLUMNS} for r in specs.to_dicts()}

    server = Server()
    await server.init()
    server.set_endpoint(ENDPOINT)
    server.set_server_name("SCANIA fleet simulator")
    idx = await server.register_namespace(NAMESPACE)
    fleet = await server.nodes.objects.add_object(idx, "Fleet")
    trucks = [Truck(vid, histories[vid]) for vid in ids]
    rng = random.Random(7)
    starts = {t.vehicle_id: rng.randrange(stagger) if stagger > 0 else 0 for t in trucks}
    for truck in trucks:
        await truck.build(fleet, idx, spec_of[truck.vehicle_id])

    loop = asyncio.get_running_loop()
    async with server:
        log.info("OPC UA server at %s with %s trucks", ENDPOINT, len(trucks))
        if wait_for_subscriber:
            # Replay starts once a client watches every truck, so the first readouts are not lost to a gateway that
            # connected a moment later: a truck's history then starts where it really starts.
            log.info("waiting for a client to subscribe to all %s trucks", len(trucks))
            while _watched(server) < len(trucks):
                await asyncio.sleep(0.2)
            log.info("subscribed; replay starts")
        next_tick = loop.time()
        finished = False
        tick = 0
        while True:
            if drift and tick == drift.after_tick:
                log.warning("drift: %s now counts %.2fx faster on every truck", drift.sensor, drift.factor)
            for truck in (t for t in trucks if not t.done and starts[t.vehicle_id] <= tick):
                await truck.advance(server, drift, tick)
            tick += 1
            if all(t.done for t in trucks) and not finished:
                finished = True
                log.info("every truck has reached its last readout; holding the final state")
            # Fixed rate: the next tick is due one interval after this one started, however long the writes took.
            next_tick += interval_s
            lag = loop.time() - next_tick
            if lag > 0:
                log.warning("tick ran %.0f ms over the %.1f s interval", lag * 1000, interval_s)
                next_tick = loop.time()
            await asyncio.sleep(max(0.0, next_tick - loop.time()))
