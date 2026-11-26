from pathlib import Path

import pytest

from predmaint.serving import decisions, upload

SAMPLES = Path(__file__).resolve().parents[1] / "frontend" / "public" / "samples"
READOUTS = (SAMPLES / "test_operational_readouts_sample.csv").read_bytes()
SPECS = (SAMPLES / "test_specifications_sample.csv").read_bytes()


def _with_text_value(csv: bytes) -> bytes:
    header, first, *rest = csv.split(b"\n")
    cells = first.split(b",")
    cells[2] = b"broken"  # the first sensor value of the first readout
    return b"\n".join([header, b",".join(cells), *rest])


def test_the_published_format_parses() -> None:
    readouts, specs = upload.parse(READOUTS, SPECS)
    assert readouts["vehicle_id"].n_unique() == specs.height == 12
    assert readouts.width == 107  # vehicle_id, time_step and the 105 sensors


@pytest.mark.parametrize(
    ("readouts", "specs", "message"),
    [
        (b"", SPECS, "empty"),
        (b"vehicle_id,time_step\n1,2\n", SPECS, "missing columns"),
        (READOUTS, b"vehicle_id,Spec_0\n1,Cat0\n", "missing columns"),
        (READOUTS, SPECS.split(b"\n")[0] + b"\n", "no specification"),
        (_with_text_value(READOUTS), SPECS, "number"),
    ],
)
def test_bad_uploads_get_a_readable_reason(readouts: bytes, specs: bytes, message: str) -> None:
    with pytest.raises(upload.UploadError, match=message):
        upload.parse(readouts, specs)


def test_explain_picks_the_cheapest_decision() -> None:
    out = decisions.explain([0.3, 0.1, 0.1, 0.2, 0.3])
    costs = [d["expected_cost"] for d in out["decisions"]]
    assert out["recommended_window"] == costs.index(min(costs)) == 4
    assert out["expected_saving_against_no_action"] == pytest.approx(costs[0] - costs[4])


def test_plan_never_fills_slots_with_trucks_that_save_nothing() -> None:
    fleet = [
        {"vehicle_id": 1, "window_probs": [0.2, 0.2, 0.2, 0.2, 0.2], "risk_48": 0.8, "alert_window": 4},
        {"vehicle_id": 2, "window_probs": [1.0, 0, 0, 0, 0], "risk_48": 0.0, "alert_window": 0},
        {"vehicle_id": 3, "window_probs": None, "risk_48": None, "alert_window": None},  # not yet scored
    ]
    out = decisions.plan(fleet, slots=5)
    assert [p["vehicle_id"] for p in out["plan"]] == [1]
    assert out["expected_saving_left_uncovered"] == 0
