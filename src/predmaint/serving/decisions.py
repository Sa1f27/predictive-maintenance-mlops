"""
Decisions in the planner's terms, shared by the API, the copilot and the dashboard so they can never disagree.

An alert for window k means "plan for a failure within that window". Under SCANIA's cost matrix a missed failure
costs 200 to 500 and an unnecessary or early check 7 to 10, so the cheapest decision for a truck with a moderate
risk is often the earliest window, which in practice means "send it to the workshop now".
"""

from typing import Any

import numpy as np

from predmaint.models.costs import COST

WINDOWS = (
    "no failure expected within 48 steps",
    "failure in 24 to 48 steps",
    "failure in 12 to 24 steps",
    "failure in 6 to 12 steps",
    "failure within 6 steps",
)
ACTIONS = (
    "no action",
    "plan a workshop visit within 24 to 48 steps",
    "plan a workshop visit within 12 to 24 steps",
    "book a workshop visit within 6 to 12 steps",
    "send to the workshop now",
)


def expected_costs(probs: list[float]) -> list[float]:
    """Expected cost of each decision (column of the cost matrix) given the window probabilities."""
    return [float(c) for c in np.asarray(probs, dtype=np.float64) @ COST]


def explain(probs: list[float]) -> dict[str, Any]:
    costs = expected_costs(probs)
    order = sorted(range(len(costs)), key=costs.__getitem__)
    return {
        "decisions": [
            {"window": k, "action": ACTIONS[k], "expected_cost": round(costs[k], 2)} for k in range(len(costs))
        ],
        "recommended": ACTIONS[order[0]],
        "recommended_window": order[0],
        "runner_up": ACTIONS[order[1]],
        "margin_over_runner_up": round(costs[order[1]] - costs[order[0]], 2),
        "expected_saving_against_no_action": round(costs[0] - costs[order[0]], 2),
    }


def plan(fleet: list[dict[str, Any]], slots: int) -> dict[str, Any]:
    """Fill workshop slots with the trucks where acting now saves the most expected cost against doing nothing."""
    candidates = []
    for truck in fleet:
        if not truck.get("window_probs"):
            continue
        costs = expected_costs(truck["window_probs"])
        saving = costs[0] - min(costs)
        if saving > 0:
            candidates.append((saving, truck))
    candidates.sort(key=lambda c: -c[0])
    slots = max(0, slots)
    chosen, left = candidates[:slots], candidates[slots:]
    return {
        "slots": slots,
        "trucks_worth_acting_on": len(candidates),
        "plan": [
            {
                "vehicle_id": t["vehicle_id"],
                "expected_saving": round(s, 1),
                "risk_within_48_steps": round(float(t["risk_48"]), 3),
                "recommended_action": ACTIONS[t["alert_window"]],
                "alert_window": t["alert_window"],
            }
            for s, t in chosen
        ],
        "expected_saving_planned": round(sum(s for s, _ in chosen), 1),
        "expected_saving_left_uncovered": round(sum(s for s, _ in left), 1),
        "unit": "SCANIA cost units: an unnecessary check costs 7 to 10, a missed failure 200 to 500",
    }
