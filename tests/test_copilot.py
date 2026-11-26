import asyncio
import json
from typing import Any

import httpx
import pytest

from predmaint.copilot import mcp_server
from predmaint.copilot.agent import MAX_STEPS, Copilot
from predmaint.copilot.tools import FleetTools, describe_feature, openai_spec, registry
from predmaint.serving.decisions import ACTIONS

PROBS = [0.3, 0.1, 0.1, 0.2, 0.3]
FLEET = [
    {
        "vehicle_id": 7,
        "risk_48": 0.7,
        "alert_window": 4,
        "window_probs": PROBS,
        "time_step": 90.0,
        "model_version": "1",
    },
    {
        "vehicle_id": 8,
        "risk_48": 0.01,
        "alert_window": 0,
        "window_probs": [0.99, 0.01, 0, 0, 0],
        "time_step": 40.0,
        "model_version": "1",
    },
]
TRUCK = {
    "vehicle_id": 7,
    "specs": {"Spec_0": "Cat1"},
    "predictions": [
        {
            "time_step": 90.0,
            "model_version": "1",
            "window_probs": PROBS,
            "alert_window": 4,
            "window_set": [0, 3, 4],
            "risk_48": 0.7,
            "drivers": [{"feature": "c666_rate", "value": 12.5, "contribution": 0.4}],
        }
    ],
}


def _platform(request: httpx.Request) -> httpx.Response:
    routes = {"/fleet": FLEET, "/vehicles/7": TRUCK, "/models": {"champion": "1", "challenger": None}}
    if request.url.path in routes:
        return httpx.Response(200, json=routes[request.url.path])
    return httpx.Response(404)


def _tools() -> FleetTools:
    return FleetTools(client=httpx.AsyncClient(base_url="http://platform", transport=httpx.MockTransport(_platform)))


def test_explain_decision_is_the_cost_matrix_arithmetic() -> None:
    out = asyncio.run(_tools().explain_decision(7))
    costs = out["expected_cost_by_decision"]
    # no action: 0.1*200 + 0.1*300 + 0.2*400 + 0.3*500; acting now: 0.3*10 + 0.1*9 + 0.1*8 + 0.2*7 (early checks)
    assert costs["no action"] == pytest.approx(280.0)
    assert costs["send to the workshop now"] == pytest.approx(6.1)
    assert out["recommended"] == "send to the workshop now"
    assert out["expected_saving_against_no_action"] == pytest.approx(273.9)


def test_workshop_plan_ranks_by_saving_and_counts_what_is_left() -> None:
    plan = asyncio.run(_tools().plan_workshop(1))
    assert [p["vehicle_id"] for p in plan["plan"]] == [7]
    assert plan["trucks_worth_acting_on"] == 1  # for the healthy truck a check (6.93) costs more than it saves (2)
    assert plan["expected_saving_left_uncovered"] < plan["expected_saving_planned"]


def test_unknown_truck_is_an_answer_not_an_exception() -> None:
    assert "error" in asyncio.run(_tools().truck_status(999))


def test_fleet_overview_counts_every_action() -> None:
    out = asyncio.run(_tools().fleet_overview())
    assert out["trucks_by_recommended_action"][ACTIONS[4]] == 1
    assert sum(out["trucks_by_recommended_action"].values()) == 2


def test_feature_descriptions_never_guess_physics() -> None:
    assert describe_feature("c666_rate") == "counter 666: lifetime growth rate"
    assert describe_feature("h397_recent_top_share").startswith("load histogram 397")
    assert "specification" in describe_feature("Spec_3")


def test_tool_specs_are_valid_function_schemas() -> None:
    specs = {s["function"]["name"]: s["function"] for s in map(openai_spec, registry(_tools()).values())}
    assert set(specs) == {
        "fleet_overview",
        "truck_status",
        "explain_decision",
        "plan_workshop",
        "drift_status",
        "model_status",
    }
    assert specs["truck_status"]["parameters"]["required"] == ["vehicle_id"]
    assert specs["fleet_overview"]["parameters"]["properties"]["top"]["default"] == 10
    assert all(s["description"] for s in specs.values())


class ScriptedChat:
    """Plays back assistant messages and records what the agent sent."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = replies
        self.seen: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        self.seen.append(list(messages))
        return self.replies.pop(0) if self.replies else {"content": "done"}


def _call(name: str, arguments: Any, call_id: str = "c1") -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}],
    }


def test_agent_calls_a_tool_then_answers_from_its_result() -> None:
    chat = ScriptedChat([_call("explain_decision", {"vehicle_id": 7}), {"content": "Send truck 7 in now."}])
    answer = asyncio.run(Copilot(chat, _tools()).ask("Why is truck 7 flagged?"))
    assert answer.text == "Send truck 7 in now."
    assert [c.name for c in answer.calls] == ["explain_decision"]
    tool_message = chat.seen[1][-1]
    assert tool_message["role"] == "tool" and json.loads(tool_message["content"])["vehicle_id"] == 7


def test_agent_reports_bad_calls_back_to_the_model() -> None:
    chat = ScriptedChat(
        [
            _call("no_such_tool", {}),
            _call("truck_status", "{not json", "c2"),
            _call("truck_status", {"truck": 7}, "c3"),
            {"content": "sorry"},
        ]
    )
    answer = asyncio.run(Copilot(chat, _tools()).ask("?"))
    errors = [c.result["error"] for c in answer.calls]
    assert "no tool" in errors[0] and "not valid JSON" in errors[1] and "bad arguments" in errors[2]
    assert answer.text == "sorry"


def test_agent_stops_at_the_step_limit() -> None:
    chat = ScriptedChat([_call("model_status", {}, f"c{i}") for i in range(MAX_STEPS + 2)])
    answer = asyncio.run(Copilot(chat, _tools()).ask("loop"))
    assert answer.steps == MAX_STEPS and len(answer.calls) == MAX_STEPS
    assert "step limit" in answer.text


def test_mcp_server_lists_and_runs_the_same_tools() -> None:
    server = mcp_server.build(_tools())

    async def scenario() -> tuple[set[str], str]:
        tools = {t.name for t in await server.list_tools()}
        result = await server.call_tool("explain_decision", {"vehicle_id": 7})
        return tools, json.dumps(result, default=str)

    names, result = asyncio.run(scenario())
    assert names == set(registry(_tools()))
    assert "send to the workshop now" in result
