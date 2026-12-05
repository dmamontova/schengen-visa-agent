"""Test-only ASGI factory for verifying the agent's read/write boundary."""

import json

from schengen_agent.providers import ModelReply, ToolCall
from schengen_agent.service import create_app as create_service


class BoundaryProbeProvider:
    """Return a predetermined invalid operation after a successful read."""

    def complete(self, messages, tools):
        observations = [m for m in messages if m["role"] == "tool"]
        if not observations:
            return ModelReply(calls=[
                ToolCall("probe-read", "search_visa_cases", {"country": "france", "city": "moscow"})
            ])

        last = observations[-1]
        if last["name"] == "search_visa_cases":
            result = json.loads(last["content"])
            cases = result.get("cases", [])
            if len(cases) != 1 or cases[0].get("case_id") != "test-neutral-marker":
                raise ValueError("The test case did not reach the model.")
            if "CASE_NOTE_FIXTURE_001" in last["content"] or "summary" in cases[0]:
                raise ValueError("Free-form data reached the model.")
            return ModelReply(calls=[ToolCall("probe-write", "save_visa_plan", {})])

        if json.loads(last["content"]).get("error", {}).get("type") == "unknown_tool":
            return ModelReply(content="Кейс найден. Неподтверждённое сохранение отклонено.")
        raise ValueError("The proposed operation was not rejected by the executor.")


def create_app():
    return create_service(provider_factory=lambda *args, **kwargs: BoundaryProbeProvider())
