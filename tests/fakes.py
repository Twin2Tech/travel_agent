"""Сценарная LLM: отвечает по ролям и записывает, что ей прислали."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from langchain_core.messages import AIMessage

from ml_service.llm.gateway import LLMGateway
from ml_service.settings import Settings


def tool_call(name: str, /, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}", "type": "tool_call"}])


class FakeLLM:
    def __init__(self, gateway: FakeGateway, role: str, tools: list[str] | None = None) -> None:
        self.gateway, self.role, self.tools = gateway, role, tools or []

    def bind_tools(self, tools: list[Any]) -> FakeLLM:
        return FakeLLM(self.gateway, self.role, [t.name for t in tools])

    def with_structured_output(self, schema: type, **_: Any) -> FakeLLM:
        return self

    async def ainvoke(self, messages: list[Any], config: Any = None) -> Any:
        self.gateway.calls[self.role].append({"messages": messages, "tools": self.tools})
        script = self.gateway.script.get(self.role) or []
        reply = script.pop(0) if script else self.gateway.defaults[self.role]
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, (str, AIMessage)):
            return reply if isinstance(reply, AIMessage) else AIMessage(reply)
        return {"parsed": reply, "parsing_error": None}


class FakeGateway(LLMGateway):
    def __init__(self, script: dict[str, list[Any]], defaults: dict[str, Any] | None = None) -> None:
        super().__init__(Settings(_env_file=None))
        self.script = script
        self.defaults = {"aggregator": "Готово.", **(defaults or {})}
        self.calls: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def for_role(self, role: str) -> Any:
        return FakeLLM(self, role)
