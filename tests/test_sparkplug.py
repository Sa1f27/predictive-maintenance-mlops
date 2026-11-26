import pytest

from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS
from predmaint.uns import sparkplug


def test_topics_follow_the_sparkplug_namespace() -> None:
    t = sparkplug.topic("DDATA", "gateway-1", sparkplug.device_name(42))
    assert t == "spBv1.0/scania-fleet/DDATA/gateway-1/truck-42"
    assert sparkplug.vehicle_of("truck-42") == 42


def test_data_round_trip_keeps_values_and_gaps() -> None:
    values: dict[str, float | None] = dict.fromkeys(SENSOR_COLUMNS, 1.5)
    values["171_0"] = None  # a missing reading travels as a Sparkplug null
    raw = sparkplug.data(seq=257, time_step=12.4, values=values)
    msg = sparkplug.parse("spBv1.0/scania-fleet/DDATA/gateway-1/truck-7", raw)
    assert msg is not None
    assert (msg.kind, msg.node, msg.device, msg.seq) == ("DDATA", "gateway-1", "truck-7", 1)  # seq wraps at 256
    assert msg.metrics["Readout/time_step"] == pytest.approx(12.4)
    assert "Readout/171_0" not in msg.metrics
    assert msg.metrics["Readout/666_0"] == pytest.approx(1.5)


def test_birth_carries_the_specification() -> None:
    specs = {c: f"Cat{i}" for i, c in enumerate(SPEC_COLUMNS)}
    msg = sparkplug.parse("spBv1.0/scania-fleet/DBIRTH/gateway-1/truck-7", sparkplug.birth(0, specs))
    assert msg is not None
    assert msg.metrics["Properties/Spec_3"] == "Cat3"


def test_other_groups_and_namespaces_are_ignored() -> None:
    raw = sparkplug.node_birth(0)
    assert sparkplug.parse("spBv1.0/other-plant/NBIRTH/gw", raw) is None
    assert sparkplug.parse("factory/line1/temperature", raw) is None
