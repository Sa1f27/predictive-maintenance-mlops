"""
The edge gateway: OPC UA at the machine, Sparkplug B on MQTT towards the Unified Namespace.

On start it announces itself (NBIRTH, with NDEATH as its MQTT last will) and every truck (DBIRTH with the truck's
specification). It then subscribes to each truck's TimeStep; when one changes, it reads that truck's counters and
histograms in one call and publishes them as DDATA. Every payload carries the next sequence number.
"""

import asyncio
import logging
from typing import Any

import aiomqtt
from asyncua import Client, Node

from predmaint.data.schema import COUNTER_COLUMNS, HISTOGRAM_COLUMNS, SPEC_COLUMNS
from predmaint.edge.simulator import NAMESPACE
from predmaint.uns import sparkplug

log = logging.getLogger(__name__)

NODE = "gateway-1"


class TruckNodes:
    def __init__(self, vehicle_id: int, counters: list[Node], histograms: list[Node]) -> None:
        self.vehicle_id = vehicle_id
        self.counters = counters
        self.histograms = histograms


class _Changes:
    """asyncua calls this on every data change; hand the node over to the publishing task."""

    def __init__(self, queue: asyncio.Queue[tuple[Node, float]]) -> None:
        self.queue = queue

    def datachange_notification(self, node: Node, value: Any, data: Any) -> None:
        if isinstance(value, float) and value >= 0:
            self.queue.put_nowait((node, value))


async def discover(client: Client) -> tuple[dict[str, TruckNodes], dict[int, dict[str, str]], list[Node]]:
    idx = await client.get_namespace_index(NAMESPACE)
    fleet = await client.nodes.objects.get_child(f"{idx}:Fleet")
    by_time_node: dict[str, TruckNodes] = {}
    specs: dict[int, dict[str, str]] = {}
    time_nodes: list[Node] = []
    for truck in await fleet.get_children():
        name = (await truck.read_browse_name()).Name
        vehicle_id = int(name.removeprefix("Truck_"))
        spec_folder = await truck.get_child(f"{idx}:Specification")
        specs[vehicle_id] = {
            c: str(await (await spec_folder.get_child(f"{idx}:{c}")).read_value()) for c in SPEC_COLUMNS
        }
        counters = [
            await truck.get_child([f"{idx}:Counters", f"{idx}:{c.removesuffix('_0')}"]) for c in COUNTER_COLUMNS
        ]
        histograms = [await truck.get_child([f"{idx}:Histograms", f"{idx}:{v}"]) for v in HISTOGRAM_COLUMNS]
        time_node = await truck.get_child(f"{idx}:TimeStep")
        by_time_node[time_node.nodeid.to_string()] = TruckNodes(vehicle_id, counters, histograms)
        time_nodes.append(time_node)
    return by_time_node, specs, time_nodes


RETRY_S = 3.0


async def run(opcua_url: str, mqtt_host: str, mqtt_port: int = 1883) -> None:
    """
    Bridge until stopped. If the broker or the OPC UA server goes away, start a new session after a short wait: a new
    session announces itself again (NBIRTH, DBIRTH), which is how Sparkplug B consumers resynchronise.
    """
    while True:
        try:
            await _session(opcua_url, mqtt_host, mqtt_port)
        except (aiomqtt.MqttError, OSError, TimeoutError) as exc:
            log.warning("session lost (%s: %s); reconnecting in %.0f s", type(exc).__name__, exc, RETRY_S)
            await asyncio.sleep(RETRY_S)


async def _session(opcua_url: str, mqtt_host: str, mqtt_port: int) -> None:
    seq = 0

    def next_seq() -> int:
        nonlocal seq
        seq = (seq + 1) % 256
        return seq

    death = aiomqtt.Will(sparkplug.topic("NDEATH", NODE), sparkplug.node_birth(0), qos=1)
    async with (
        Client(url=opcua_url) as opc,
        aiomqtt.Client(mqtt_host, mqtt_port, identifier=f"predmaint-{NODE}", will=death) as mqtt,
    ):
        trucks, specs, time_nodes = await discover(opc)
        await mqtt.publish(sparkplug.topic("NBIRTH", NODE), sparkplug.node_birth(0), qos=1)
        for vehicle_id, spec in specs.items():
            device = sparkplug.device_name(vehicle_id)
            await mqtt.publish(sparkplug.topic("DBIRTH", NODE, device), sparkplug.birth(next_seq(), spec), qos=1)
        log.info("bridging %s trucks from %s to mqtt://%s:%s", len(trucks), opcua_url, mqtt_host, mqtt_port)

        queue: asyncio.Queue[tuple[Node, float]] = asyncio.Queue()
        subscription = await opc.create_subscription(200, _Changes(queue))
        await subscription.subscribe_data_change(time_nodes)

        per_truck = len(COUNTER_COLUMNS) + len(HISTOGRAM_COLUMNS)
        skipped = 0
        while True:
            # Every truck that changed since the last cycle is read in one OPC UA call: one round trip per batch
            # instead of one per truck, which is what keeps a whole fleet in real time.
            changed = [await queue.get()]
            while not queue.empty():
                changed.append(queue.get_nowait())
            # A read returns current values, so a truck that changed twice before this read only has its newest
            # readout available. Publishing the older time step with newer values would be wrong data: keep the
            # newest and count the skipped one, so any loss is measured rather than silent.
            latest: dict[str, tuple[TruckNodes, float]] = {}
            for node, time_step in changed:
                key = node.nodeid.to_string()
                if key in latest:
                    skipped += 1
                    log.warning(
                        "truck %s changed twice before one read; %s readouts skipped so far",
                        trucks[key].vehicle_id,
                        skipped,
                    )
                latest[key] = (trucks[key], time_step)
            batch = list(latest.values())
            values = await opc.read_values([n for truck, _ in batch for n in (*truck.counters, *truck.histograms)])
            for i, (truck, time_step) in enumerate(batch):
                chunk = values[i * per_truck : (i + 1) * per_truck]
                readout: dict[str, float | None] = dict(
                    zip(COUNTER_COLUMNS, chunk[: len(COUNTER_COLUMNS)], strict=True)
                )
                for bins, hist in zip(HISTOGRAM_COLUMNS.values(), chunk[len(COUNTER_COLUMNS) :], strict=True):
                    readout |= dict(zip(bins, hist, strict=True))
                device = sparkplug.device_name(truck.vehicle_id)
                payload = sparkplug.data(next_seq(), time_step, readout)
                await mqtt.publish(sparkplug.topic("DDATA", NODE, device), payload, qos=1)
