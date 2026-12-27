"""Один ход диалога: история → гарды → MCP-тулы → граф → сохранение ответа.

Не зависит от транспорта: сейчас его вызывает HTTP, так же его вызвал бы consumer очереди.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from typing import Any

import structlog
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from ml_service.core.logging import get_logger
from ml_service.core.tracing import langfuse_handlers
from ml_service.graph.render import shown_refs
from ml_service.graph.state import Domain, SubAgentOutput
from ml_service.guards.chain import GuardChain
from ml_service.history import HistoryRepository, to_langchain
from ml_service.settings import Settings
from ml_service.tools.domains import PLAN_TOOLS
from ml_service.tools.mcp_client import load_tools

log = get_logger("pipeline")


class AssistantResult(BaseModel):
    message_id: str
    text: str
    widgets: list[dict[str, Any]] = Field(default_factory=list)


class Pipeline:
    def __init__(
        self, *, settings: Settings, graph: CompiledStateGraph, history: HistoryRepository, guards: GuardChain
    ) -> None:
        self._settings = settings
        self._graph = graph
        self._history = history
        self._guards = guards
        # Два сообщения одного пользователя не должны менять одну поездку одновременно.
        self._locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def run_once(
        self, *, user_id: int, text: str, message_id: str, timezone_offset: int = 3
    ) -> AssistantResult:
        async with self._locks[user_id]:
            structlog.contextvars.clear_contextvars()
            structlog.contextvars.bind_contextvars(user_id=user_id, message_id=message_id)
            return await self._run(user_id, text, message_id, timezone_offset)

    async def _run(self, user_id: int, text: str, message_id: str, timezone_offset: int) -> AssistantResult:
        # id ответа выводится из id вопроса: повтор запроса вернёт готовый ответ и не создаст вторую поездку.
        user_key = f"{user_id}:{message_id}"
        answer_id = str(uuid.uuid5(uuid.NAMESPACE_URL, user_key))
        if done := await self._history.get(answer_id):
            return AssistantResult(message_id=answer_id, text=done.content, widgets=done.widgets)

        started = time.perf_counter()
        history = to_langchain(
            await self._history.recent(user_id, self._settings.history_context_limit, exclude=user_key)
        )
        if decision := await self._guards.evaluate(text, history):
            await self._save(user_id, user_key, decision.history_content, answer_id, decision.reply)
            return AssistantResult(message_id=answer_id, text=decision.reply)

        tools = await load_tools(self._settings, user_id=user_id, timezone_offset=timezone_offset)
        config: RunnableConfig = {
            "configurable": {
                "tools": tools, "timezone_offset": timezone_offset,
                "preference_review_enabled": self._settings.preference_review_enabled,
            },
            "callbacks": langfuse_handlers(),
            "metadata": {"langfuse_user_id": str(user_id), "langfuse_session_id": str(user_id)},
            "run_name": "assistant_request",
            "recursion_limit": 25,
        }
        final = await self._graph.ainvoke({"user_text": text, "history": history}, config=config)
        outputs = final.get("subagent_outputs") or {}
        widgets = plan_widgets(outputs)
        await self._save(user_id, user_key, text, answer_id, final["answer"], widgets, shown_refs(outputs))
        log.info(
            "pipeline_completed", intents=final.get("intents"), domains=list(outputs),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return AssistantResult(message_id=answer_id, text=final["answer"], widgets=widgets)

    async def _save(
        self, user_id: int, user_key: str, question: str, answer_id: str, answer: str,
        widgets: list[dict[str, Any]] | None = None, refs: str = "",
    ) -> None:
        await self._history.append(user_id=user_id, message_id=user_key, role="user", content=question)
        await self._history.append(
            user_id=user_id, message_id=answer_id, role="assistant", content=answer, widgets=widgets, refs=refs
        )


def plan_widgets(outputs: dict[Domain, SubAgentOutput]) -> list[dict[str, Any]]:
    """Карточка плана для интерфейса — из ответа бэкенда, минуя текст модели."""
    for result in reversed((outputs.get("planner") or {}).get("results") or []):
        if not result["ok"]:
            continue
        if result["op"] in PLAN_TOOLS:
            return [{"type": "trip_plan", "trip": result["data"]["trip"]}]
        if result["op"] == "trip_delete":
            return [{"type": "trip_plan", "trip": None}]
    return []
