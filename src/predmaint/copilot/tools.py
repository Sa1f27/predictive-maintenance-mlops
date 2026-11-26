"""
The copilot's tools: deterministic, read-only questions about the live fleet, answered from the platform API.

They are defined once and served twice: to the built-in copilot agent, and as an MCP server for any MCP client.
Every number an answer contains comes from one of these tools; the language model only chooses which to call and
puts the results into words.

The decision vocabulary follows SCANIA's cost matrix. An alert for window k means "plan for a failure within that
window". Because a missed failure costs 200 to 500 and an unnecessary check 7 to 10, the cheapest decision for a
truck with a moderate risk is often the earliest window, which in practice means "send it to the workshop now";
`explain_decision` shows that arithmetic for any truck.
"""

import inspect
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import create_model

from predmaint.config import settings
from predmaint.serving.decisions import ACTIONS, WINDOWS, explain, plan

STEP_NOTE = "A time step is SCANIA's anonymised unit of operating time; readouts arrive every few steps."


def describe_feature(name: str) -> str:
    """Plain words for a model feature. SCANIA anonymises sensors, so only their kind and number are known."""
    if name in {"age", "n_readouts"}:
        return {"age": "operating age in time steps", "n_readouts": "number of readouts so far"}[name]
    if name.startswith("Spec_"):
        return f"truck specification {name.removeprefix('Spec_')} (anonymised category)"
    kind, _, rest = name.partition("_")
    sensor = f"{'counter' if kind[0] == 'c' else 'load histogram'} {kind[1:]}"
    parts = {
        "rate": "lifetime growth rate",
        "rate_recent": "growth rate over the last 5 readouts",
        "accel": "recent growth relative to lifetime growth",
        "life_mean": "lifetime average load bin",
        "life_spread": "lifetime spread of load",
        "life_top_share": "lifetime share of the highest load bins",
        "recent_mean": "recent average load bin",
        "recent_spread": "recent spread of load",
        "recent_top_share": "recent share of the highest load bins",
        "mean_shift": "shift of recent load above the lifetime pattern",
    }
    return f"{sensor}: {parts.get(rest, rest.replace('_', ' '))}"


class FleetTools:
    """Read-only access to the platform. One instance holds one HTTP client."""

    def __init__(self, base_url: str | None = None, client: httpx.AsyncClient | None = None) -> None:
        self.client = client or httpx.AsyncClient(base_url=base_url or settings.platform_url, timeout=15)

    async def _get(self, path: str) -> Any:
        response = await self.client.get(path)
        if response.status_code == httpx.codes.NOT_FOUND:
            return None
        response.raise_for_status()
        return response.json()

    async def fleet_overview(self, top: int = 10) -> dict[str, Any]:
        """
        The whole fleet at a glance: how many trucks are at each recommended action, and the riskiest trucks
        with their probability of failing within 48 steps. Start here for any fleet-level question.
        """
        fleet = [t for t in await self._get("/fleet") if t.get("risk_48") is not None]
        counts = {action: 0 for action in ACTIONS}
        for truck in fleet:
            counts[ACTIONS[truck["alert_window"]]] += 1
        return {
            "trucks_assessed": len(fleet),
            "trucks_by_recommended_action": counts,
            "riskiest": [
                {
                    "vehicle_id": t["vehicle_id"],
                    "risk_within_48_steps": round(t["risk_48"], 3),
                    "recommended_action": ACTIONS[t["alert_window"]],
                    "time_step": t["time_step"],
                }
                for t in fleet[: max(1, min(top, 50))]
            ],
            "model_version": fleet[0]["model_version"] if fleet else None,
        }

    async def truck_status(self, vehicle_id: int) -> dict[str, Any]:
        """
        One truck in detail: latest risk, recommended action, the 90% conformal set of failure windows, the five
        features that drive its risk most, its specification and how its risk developed over recent readouts.
        """
        truck = await self._get(f"/vehicles/{vehicle_id}")
        if truck is None or not truck["predictions"]:
            return {"vehicle_id": vehicle_id, "error": "this truck is unknown or has not been assessed yet"}
        latest = truck["predictions"][-1]
        trend = truck["predictions"][-10:]
        return {
            "vehicle_id": vehicle_id,
            "time_step": latest["time_step"],
            "risk_within_48_steps": round(latest["risk_48"], 3),
            "recommended_action": ACTIONS[latest["alert_window"]],
            "window_probabilities": {w: round(p, 3) for w, p in zip(WINDOWS, latest["window_probs"], strict=True)},
            "likely_windows_90pct": [WINDOWS[k] for k in latest["window_set"]],
            "drivers": [
                {
                    "feature": d["feature"],
                    "meaning": describe_feature(d["feature"]),
                    "value": d["value"],
                    "pushes_risk": "up" if d["contribution"] > 0 else "down",
                    "strength": round(abs(d["contribution"]), 3),
                }
                for d in latest["drivers"]
            ],
            "risk_trend": [{"time_step": p["time_step"], "risk": round(p["risk_48"], 3)} for p in trend],
            "specification": truck["specs"],
            "model_version": latest["model_version"],
            "note": STEP_NOTE,
        }

    async def explain_decision(self, vehicle_id: int) -> dict[str, Any]:
        """
        Why a truck got its recommendation: the expected maintenance cost of every possible decision under
        SCANIA's cost matrix (missed failure 200 to 500, unnecessary check 7 to 10), given the model's
        probabilities. The recommendation is the cheapest one.
        """
        truck = await self._get(f"/vehicles/{vehicle_id}")
        if truck is None or not truck["predictions"]:
            return {"vehicle_id": vehicle_id, "error": "this truck is unknown or has not been assessed yet"}
        out = explain(truck["predictions"][-1]["window_probs"])
        return {
            "vehicle_id": vehicle_id,
            "expected_cost_by_decision": {d["action"]: d["expected_cost"] for d in out["decisions"]},
            **{k: out[k] for k in ("recommended", "runner_up", "margin_over_runner_up")},
            "expected_saving_against_no_action": out["expected_saving_against_no_action"],
            "cost_matrix_rule": "missed or late failure 200 to 500; unnecessary or early check 7 to 10",
        }

    async def plan_workshop(self, slots: int) -> dict[str, Any]:
        """
        Fill a number of workshop slots with the trucks where acting now saves the most expected cost against
        doing nothing, and say what is left uncovered. Use for capacity planning questions.
        """
        return plan(await self._get("/fleet"), slots)

    async def drift_status(self) -> dict[str, Any]:
        """
        Whether the data the model sees has moved away from what it was trained on, and which features moved
        most. "feature shift" means check sensors and data; "drift" means the model is a retraining candidate.
        """
        verdict = await self._get("/monitoring/drift")
        if verdict is None:
            return {"error": "drift monitoring is not available"}
        verdict["top_features"] = [
            {**f, "meaning": describe_feature(f["feature"])} for f in verdict.get("top_features", [])[:8]
        ]
        return dict(verdict)

    async def model_status(self) -> dict[str, Any]:
        """
        Which model versions are serving: the champion that makes decisions and, if one is running in shadow,
        the challenger with how often it agrees with the champion.
        """
        return dict(await self._get("/models"))


ToolFn = Callable[..., Awaitable[dict[str, Any]]]


def registry(tools: FleetTools) -> dict[str, ToolFn]:
    return {
        name: getattr(tools, name)
        for name in (
            "fleet_overview",
            "truck_status",
            "explain_decision",
            "plan_workshop",
            "drift_status",
            "model_status",
        )
    }


def openai_spec(fn: ToolFn) -> dict[str, Any]:
    """An OpenAI-compatible function spec from the method's signature and docstring."""
    fields: dict[str, Any] = {}
    for name, param in inspect.signature(fn).parameters.items():
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[name] = (param.annotation, default)
    schema = create_model(f"{fn.__name__}_args", **fields).model_json_schema()
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": " ".join((inspect.getdoc(fn) or "").split()),
            "parameters": schema,
        },
    }
