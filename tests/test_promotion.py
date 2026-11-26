from dataclasses import replace

from predmaint.models.promotion import MIN_SHADOW, Evidence, decide

GOOD = Evidence(
    champion="1",
    challenger="2",
    champion_cost=40_000,
    challenger_cost=38_000,
    shadow_assessments=MIN_SHADOW,
    alert_agreement=0.9,
    alert_rate_change=0.01,
)


def test_a_better_proven_challenger_is_promoted() -> None:
    assert decide(GOOD).promote


def test_each_gate_blocks_on_its_own() -> None:
    assert not decide(replace(GOOD, challenger_cost=40_000)).promote  # equal is not better
    assert not decide(replace(GOOD, shadow_assessments=MIN_SHADOW - 1)).promote
    assert not decide(replace(GOOD, alert_rate_change=0.08)).promote  # many more trucks sent to the workshop
    assert not decide(replace(GOOD, alert_rate_change=None)).promote


def test_fewer_alerts_is_not_blocked_and_reasons_are_given() -> None:
    decision = decide(replace(GOOD, alert_rate_change=-0.2))
    assert decision.promote
    assert any("validation cost" in r for r in decision.reasons)
    assert [c.name for c in decision.checks] == ["cost", "shadow", "workshop load", "agreement"]
