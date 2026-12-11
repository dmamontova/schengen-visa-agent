"""LLM provider adapters. The agent loop is provider-independent."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .gigachat_compat import to_gigachat_functions


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    functions_state_id: str | None = None


@dataclass
class ModelReply:
    content: str | None = None
    calls: list[ToolCall] | None = None


class Provider(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply: ...


class MockProvider:
    """Deterministic offline demonstration, not a real language model.

    It selects appropriate tool calls using simple keywords, allowing classroom
    testing without API access. Real providers replace this class unchanged.
    """

    def __init__(self):
        self.planned: list[tuple[str, dict]] | None = None
        self.index = 0

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        user_messages = [m["content"] for m in reversed(messages) if m["role"] == "user"]
        if self.planned is None:
            lower = user_messages[0].lower() if user_messages else ""
            country_names = {
                "france": ("франц", "france", "француз"),
                "italy": ("итал", "italy"),
                "spain": ("испан", "spain"),
            }
            country = next(
                (
                    slug for text in user_messages for slug, names in country_names.items()
                    if any(name in text.lower() for name in names)
                ),
                None,
            )
            if country is None:
                return ModelReply(content=(
                    "Я демонстрационный визовый агент. Назовите Францию, "
                    "Италию или Испанию, и я покажу кейсы и ссылки "
                    "на официальные порталы."
                ))
            city = next((
                slug for slug, roots in {
                    "moscow": ["моск", "moscow"],
                    "saint_petersburg": ["петербург", "питер", "спб", "saint_petersburg"],
                    "ekaterinburg": ["екатеринбург", "екб", "ekaterinburg"],
                    "kazan": ["казан", "kazan"],
                    "novosibirsk": ["новосибирск", "novosibirsk"],
                    "nizhny_novgorod": ["нижн", "nizhny_novgorod"],
                    "omsk": ["омск", "omsk"],
                    "rostov_on_don": ["ростов-на-дону", "ростове-на-дону", "rostov_on_don"],
                    "rostov_unspecified": ["ростов"],
                    "samara": ["самар", "samara"],
                    "stavropol": ["ставропол", "stavropol"],
                }.items() if any(root in lower for root in roots)
            ), None)
            base: dict[str, Any] = {"country": country}
            if city:
                base["city"] = city
            only_cases = any(t in lower for t in ["кейс", "случа", "похож"])
            only_docs = any(t in lower for t in ["документ", "требован", "список"])
            only_stats = any(t in lower for t in ["статист", "сколько ждать", "срок", "очеред", "индекс"])
            explicit_all = sum((only_cases, only_docs, only_stats)) >= 2 or (
                not any((only_cases, only_docs, only_stats))
            )
            self.planned = []
            if explicit_all or only_docs:
                self.planned.append(("get_visa_requirements", base.copy()))
            if explicit_all or only_stats:
                self.planned.append(("get_visa_statistics", base.copy()))
            if explicit_all or only_cases:
                if "раньше" in lower or "был шенген" in lower:
                    base = dict(base, had_schengen_before=True)
                self.planned.append(("search_visa_cases", base.copy()))
        if self.index < len(self.planned):
            name, args = self.planned[self.index]
            self.index += 1
            return ModelReply(calls=[ToolCall(f"mock-{self.index}", name, args)])
        observations = [
            m.get("content", "") for m in messages if m["role"] == "tool"
        ]
        successes, errors = [], []
        for text in observations:
            try:
                obj = json.loads(text)
                if "error" in obj:
                    errors.append(obj["error"]["message"])
                elif "case_count" in obj:
                    successes.append(
                        f"В учебной выборке {obj['case_count']} кейсов; "
                        f"медиана ожидания записи: {obj['median_appointment_wait_days']} дн., "
                        f"рассмотрения: {obj['median_processing_days']} дн. "
                        + (
                            "Наблюдаемая доля одобрений: недостаточно данных "
                            "(менее 10 известных решений)."
                            if obj["observed_approval_rate"] is None else
                            "Наблюдаемая доля одобрений в учебной выборке: "
                            f"{obj['observed_approval_rate'] * 100:.1f}%."
                        ) + (
                            "" if obj["difficulty_index_0_100"] is None
                            else f" Учебный индекс: {obj['difficulty_index_0_100']}/100."
                        )
                    )
                elif "official_portal" in obj:
                    successes.append(
                        "Официальный визовый портал: " + obj["official_portal"]
                        + " (актуальные требования необходимо проверить на сайте)."
                    )
                elif "cases" in obj:
                    successes.append(f"Найдено {len(obj['cases'])} похожих кейсов.")
            except (ValueError, TypeError, KeyError):
                errors.append("Не удалось разобрать ответ инструмента.")
        out = []
        out.extend(successes)
        if errors:
            out.append("Не удалось получить часть сведений: " + "; ".join(errors))
        if not successes:
            out.append("Проверенные сведения недоступны; не делайте выводов о реальной визовой практике.")
        return ModelReply(content="\n".join(out))


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Malformed model-generated JSON becomes a normal tool validation error."""
    if isinstance(raw, dict):
        return raw
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"__invalid_json_arguments__": True}
    return obj if isinstance(obj, dict) else {"__arguments_must_be_object__": True}


class OpenAIProvider:
    def __init__(self, model: str, timeout_sec: float, *, max_tokens: int | None = None):
        from openai import OpenAI

        self.model = model
        self.token_usage = {"input_tokens": 0, "output_tokens": 0}
        self.generation_options = {"max_tokens": max_tokens} if max_tokens is not None else {}
        self.client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            timeout=timeout_sec,
        )

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        # The internal conversation also carries GigaChat-only fields.
        # Strip them before calling the strict OpenAI-compatible endpoint.
        normalized = []
        for message in messages:
            clean = dict(message)
            if message["role"] == "assistant" and message.get("tool_calls"):
                clean["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": call["function"],
                    }
                    for call in message["tool_calls"]
                ]
            if message["role"] == "tool":
                clean.pop("name", None)
            normalized.append(clean)
        request_options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=normalized,
            **request_options,
            **getattr(self, "generation_options", {}),
        )
        if getattr(response, "usage", None):
            self.token_usage["input_tokens"] += response.usage.prompt_tokens or 0
            self.token_usage["output_tokens"] += response.usage.completion_tokens or 0
        msg = response.choices[0].message
        calls = [
            ToolCall(c.id, c.function.name, _parse_arguments(c.function.arguments))
            for c in (msg.tool_calls or [])
        ]
        return ModelReply(content=msg.content, calls=calls)


class GigaChatProvider:
    """Adapter for the GigaChat Python SDK's function-calling interface."""

    def __init__(self, model: str, timeout_sec: float, *, max_tokens: int | None = None):
        from gigachat import GigaChat

        credentials = os.environ["GIGACHAT_CREDENTIALS"]
        self.token_usage = {"input_tokens": 0, "output_tokens": 0}
        self.generation_options = {"max_tokens": max_tokens} if max_tokens is not None else {}
        # Never turn TLS verification off just to make the classroom demo work.
        self.client = GigaChat(
            credentials=credentials,
            scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
            model=model,
            timeout=timeout_sec,
            verify_ssl_certs=True,
            ca_bundle_file=os.getenv("GIGACHAT_CA_BUNDLE_FILE") or None,
        )

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        from gigachat.models import Chat, Messages, MessagesRole

        converted = []
        for m in messages:
            role = m["role"]
            if role == "tool":
                converted.append(Messages(
                    role=MessagesRole.FUNCTION,
                    name=m.get("name", "tool"),
                    content=m["content"],
                ))
            elif role == "assistant" and m.get("tool_calls"):
                # GigaChat uses one function_call per message (not OpenAI tool_calls).
                for tc in m["tool_calls"]:
                    data = {
                        "role": MessagesRole.ASSISTANT,
                        "content": "",
                        "function_call": {
                            "name": tc["function"]["name"],
                            "arguments": json.loads(tc["function"]["arguments"]),
                        },
                    }
                    if tc.get("functions_state_id"):
                        data["functions_state_id"] = tc["functions_state_id"]
                    converted.append(Messages(**data))
            else:
                converted.append(Messages(role=role, content=m.get("content") or ""))
        available = to_gigachat_functions(tools)
        function_options = {"functions": available, "function_call": "auto"} if available else {}
        result = self.client.chat(Chat(
            messages=converted, **function_options,
            **getattr(self, "generation_options", {}),
        ))
        usage = getattr(result, "usage", None)
        if usage:
            self.token_usage["input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.token_usage["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        message = result.choices[0].message
        if message.function_call:
            call = message.function_call
            args = call.arguments
            args = _parse_arguments(args)
            return ModelReply(
                calls=[ToolCall(
                    f"gigachat-{len(messages)}", call.name, args,
                    functions_state_id=message.functions_state_id,
                )]
            )
        return ModelReply(content=message.content)


def make_provider(
    provider: str, model: str, timeout_sec: float, *, max_tokens: int | None = None,
) -> Provider:
    if provider == "mock":
        return MockProvider()
    if provider == "openai":
        return OpenAIProvider(model, timeout_sec, max_tokens=max_tokens)
    if provider == "gigachat":
        return GigaChatProvider(model, timeout_sec, max_tokens=max_tokens)
    raise ValueError(f"Unknown provider: {provider}")
