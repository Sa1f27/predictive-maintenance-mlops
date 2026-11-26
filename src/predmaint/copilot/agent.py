"""
The maintenance copilot: a tool-calling agent over the fleet tools, for planners who ask in plain language.

Any OpenAI-compatible chat API works; DeepSeek is the default because it is inexpensive. The model never sees the
database or the API directly: it can only call the read-only tools in `tools.py`, and the system prompt requires
every number in an answer to come from a tool result. The answer is returned with its tool trace, so a planner (or
a test) can check where each figure came from.
"""

import json
import logging
import os
import ssl
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import truststore

from predmaint.config import settings
from predmaint.copilot.tools import FleetTools, ToolFn, openai_spec, registry

log = logging.getLogger(__name__)

MAX_STEPS = 6

SYSTEM = """You are the maintenance copilot for a fleet of SCANIA trucks. A survival model watches one engine \
component (Component X) and recommends workshop actions under SCANIA's cost matrix: a missed or late failure costs \
200 to 500, an unnecessary or early check 7 to 10.

Rules:
- Use the tools for every fact. Every number, truck id and model version in your answer must come from a tool \
result in this conversation. Never estimate, extrapolate or invent one.
- If the tools cannot answer the question, say so plainly and say what would be needed.
- Explain decisions in the planner's terms: the recommended action, the risk within 48 time steps, the expected \
cost comparison when asked why, and the main drivers in plain words. Sensors are anonymised by SCANIA; refer to \
them as the tools describe them, without guessing what they physically measure.
- Time is in time steps, SCANIA's anonymised unit of operating time, not days.
- Be brief: lead with the answer, then the supporting figures. Use a short list or table when comparing trucks.
- Write ranges as "6 to 12" and never use em or en dashes."""


class ChatClient(Protocol):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """Return the assistant message: `content` and, optionally, `tool_calls`."""
        ...


class OpenAICompatible:
    """Chat Completions over HTTP: DeepSeek, OpenAI, a local vLLM or Ollama server, anything speaking the API."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout_s: float = 60) -> None:
        self.model = model
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
            # The operating system's certificate store, so corporate or antivirus TLS inspection is trusted.
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0.1}
        response = await self.client.post("/chat/completions", json=body)
        response.raise_for_status()
        message: dict[str, Any] = response.json()["choices"][0]["message"]
        return message


def default_client() -> OpenAICompatible:
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("set PREDMAINT_LLM_API_KEY (or DEEPSEEK_API_KEY) in the environment or .env")
    return OpenAICompatible(settings.llm_base_url, settings.llm_model, key)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class Answer:
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    steps: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.text,
            "steps": self.steps,
            "tool_calls": [{"name": c.name, "arguments": c.arguments, "result": c.result} for c in self.calls],
        }


class Copilot:
    def __init__(self, client: ChatClient, tools: FleetTools | None = None) -> None:
        self.client = client
        self.tools: dict[str, ToolFn] = registry(tools or FleetTools())
        self.specs = [openai_spec(fn) for fn in self.tools.values()]

    async def _call(self, name: str, raw_arguments: str) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            return {}, {"error": f"arguments for {name} were not valid JSON"}
        fn = self.tools.get(name)
        if fn is None:
            return arguments, {"error": f"there is no tool called {name}"}
        try:
            return arguments, await fn(**arguments)
        except TypeError as exc:  # wrong or missing arguments: tell the model, let it correct itself
            return arguments, {"error": f"bad arguments for {name}: {exc}"}
        except httpx.HTTPError as exc:
            log.warning("tool %s failed: %s", name, exc)
            return arguments, {"error": f"the platform did not answer: {exc.__class__.__name__}"}

    async def ask(self, question: str, history: list[dict[str, Any]] | None = None) -> Answer:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, *(history or [])]
        messages.append({"role": "user", "content": question})
        answer = Answer(text="")
        for step in range(1, MAX_STEPS + 1):
            answer.steps = step
            message = await self.client.complete(messages, self.specs)
            calls = message.get("tool_calls") or []
            if not calls:
                answer.text = (message.get("content") or "").strip()
                return answer
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                name = call["function"]["name"]
                arguments, result = await self._call(name, call["function"].get("arguments", "{}"))
                answer.calls.append(ToolCall(name, arguments, result))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        answer.text = "I could not finish within the step limit; the tool results gathered so far are attached."
        return answer
