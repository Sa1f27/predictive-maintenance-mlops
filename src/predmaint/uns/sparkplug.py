"""
Sparkplug B for the fleet. Topic namespace: spBv1.0/<group>/<message type>/<edge node>/<device>.

- NBIRTH / NDEATH: the gateway comes online / goes offline (NDEATH is its MQTT last will).
- DBIRTH: a truck comes online, announcing its static specification once.
- DDATA: a new readout: the time step and the 105 counter and histogram values.

Every payload carries a sequence number (0 to 255, wrapping) so a consumer can detect lost messages.
"""

import re
import time
from dataclasses import dataclass

from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS
from predmaint.uns import sparkplug_b_pb2 as pb

NAMESPACE = "spBv1.0"
GROUP = "scania-fleet"

# Sparkplug B datatype codes (Eclipse Tahu specification).
INT64 = 4
DOUBLE = 10
STRING = 12

TOPIC = re.compile(rf"^{NAMESPACE}/(?P<group>[^/]+)/(?P<kind>[A-Z]+)/(?P<node>[^/]+)(?:/(?P<device>[^/]+))?$")


def topic(kind: str, node: str, device: str | None = None) -> str:
    return f"{NAMESPACE}/{GROUP}/{kind}/{node}" + (f"/{device}" if device else "")


def device_name(vehicle_id: int) -> str:
    return f"truck-{vehicle_id}"


def vehicle_of(device: str) -> int:
    return int(device.removeprefix("truck-"))


@dataclass(frozen=True)
class Message:
    kind: str
    node: str
    device: str | None
    seq: int
    metrics: dict[str, float | int | str]


def _payload(seq: int) -> pb.Payload:
    payload = pb.Payload()
    payload.timestamp = int(time.time() * 1000)
    payload.seq = seq % 256
    return payload


def birth(seq: int, specs: dict[str, str]) -> bytes:
    payload = _payload(seq)
    for name in SPEC_COLUMNS:
        m = payload.metrics.add()
        m.name, m.datatype, m.string_value = f"Properties/{name}", STRING, specs[name]
    return bytes(payload.SerializeToString())


def data(seq: int, time_step: float, values: dict[str, float | None]) -> bytes:
    payload = _payload(seq)
    m = payload.metrics.add()
    m.name, m.datatype, m.double_value = "Readout/time_step", DOUBLE, time_step
    for name in SENSOR_COLUMNS:
        m = payload.metrics.add()
        m.name, m.datatype = f"Readout/{name}", DOUBLE
        value = values.get(name)
        if value is None:
            m.is_null = True
        else:
            m.double_value = value
    return bytes(payload.SerializeToString())


def node_birth(seq: int) -> bytes:
    payload = _payload(seq)
    m = payload.metrics.add()
    m.name, m.datatype, m.long_value = "bdSeq", INT64, 0
    return bytes(payload.SerializeToString())


def parse(topic_name: str, raw: bytes) -> Message | None:
    """Decode any Sparkplug B message on our group. Returns None for topics that are not ours."""
    match = TOPIC.match(topic_name)
    if not match or match["group"] != GROUP:
        return None
    payload = pb.Payload.FromString(raw)
    metrics: dict[str, float | int | str] = {}
    for m in payload.metrics:
        if m.is_null:
            continue
        field = m.WhichOneof("value")
        if field in ("double_value", "float_value", "long_value", "int_value", "string_value"):
            metrics[m.name] = getattr(m, field)
    return Message(match["kind"], match["node"], match["device"], payload.seq, metrics)
