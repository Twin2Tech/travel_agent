"""Клиент Yandex AI Studio в формате LangChain: обычный ответ, вызов инструментов и строгая схема."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

_URL = "https://ai.api.cloud.yandex.net/v1/chat/completions"


class YandexChat(BaseChatModel):
    api_key: str
    folder_id: str
    model: str = "yandexgpt"
    temperature: float = 0.2
    timeout: float = 120

    @property
    def _llm_type(self) -> str:
        return "yandex-ai-studio"

    def bind_tools(
        self, tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool], *, tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=formatted, tool_choice=tool_choice or "auto", **kwargs)

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        tool = convert_to_openai_tool(schema)
        name = tool["function"]["name"]
        bound = self.bind(tools=[tool], tool_choice=name)

        def parse(message: AIMessage) -> dict[str, Any] | BaseModel:
            raw_args = (message.tool_calls[0]["args"] if message.tool_calls else None)
            error: Exception | None = None
            parsed: Any = None
            try:
                if not isinstance(raw_args, dict):
                    raise ValueError("модель не вернула аргументы схемы")
                if isinstance(schema, type) and issubclass(schema, BaseModel):
                    parsed = schema.model_validate(raw_args)
                else:
                    parsed = raw_args
            except Exception as exc:
                error = exc
                if not include_raw:
                    raise
            if include_raw:
                return {"raw": message, "parsed": parsed, "parsing_error": error}
            return parsed

        return bound | RunnableLambda(parse)

    def _generate(
        self, messages: list[BaseMessage], stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": f"gpt://{self.folder_id}/{self.model}",
            "messages": [_encode(message) for message in messages],
            "temperature": self.temperature,
        }
        if tools := kwargs.get("tools"):
            payload["tools"] = tools
            choice = kwargs.get("tool_choice") or "auto"
            if choice not in ("auto", "none"):
                payload["tool_choice"] = {"type": "function", "function": {"name": choice}}
            else:
                payload["tool_choice"] = choice
        try:
            response = httpx.post(
                _URL, json=payload, timeout=self.timeout,
                headers={"Authorization": f"Api-Key {self.api_key}", "x-folder-id": self.folder_id},
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError("Yandex AI Studio недоступна") from exc
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            raw = function.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({
                "name": function.get("name") or "", "args": args,
                "id": call.get("id") or function.get("name"),
            })
        ai = AIMessage(content=message.get("content") or "", tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=ai)])


def _encode(message: BaseMessage) -> dict[str, Any]:
    if isinstance(message, ToolMessage):
        return {"role": "tool", "content": str(message.content), "tool_call_id": message.tool_call_id}
    role = {"human": "user", "ai": "assistant", "system": "system"}.get(message.type, "user")
    payload: dict[str, Any] = {"role": role, "content": str(message.content or "")}
    if isinstance(message, AIMessage) and message.tool_calls:
        payload["tool_calls"] = [{
            "id": call.get("id") or call["name"], "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False)},
        } for call in message.tool_calls]
    return payload
