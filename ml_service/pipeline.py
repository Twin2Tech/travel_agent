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

from ml_service import fast_path
from ml_service.core.logging import get_logger
from ml_service.core.tracing import langfuse_handlers
from ml_service.graph.render import render_output, rub, shown_refs
from ml_service.graph.state import Domain, SubAgentOutput
from ml_service.graph.subagents.base import _execute
from ml_service.guards.chain import GuardChain
from ml_service.history import HistoryRepository, to_langchain
from ml_service.settings import Settings
from ml_service.tools.domains import PLAN_TOOLS
from ml_service.tools.mcp_client import load_tools

log = get_logger("pipeline")


class TripNotFound(Exception):
    pass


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
        command = fast_path.parse(text, history) if self._settings.fast_path_enabled else None
        tools = None
        if command is not None:
            tools = await load_tools(self._settings, user_id=user_id, timezone_offset=timezone_offset,
                                     request_id=message_id)
            output = await fast_path.execute(command, tools, {"configurable": {"tools": tools}})
            if output is not None:
                return await self._direct(user_id, user_key, text, answer_id, output, started)

        if decision := await self._guards.evaluate(text, history):
            await self._save(user_id, user_key, decision.history_content, answer_id, decision.reply)
            return AssistantResult(message_id=answer_id, text=decision.reply)

        tools = tools or await load_tools(self._settings, user_id=user_id, timezone_offset=timezone_offset,
                                          request_id=message_id)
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

    async def run_action(
        self, *, user_id: int, message_id: str, command: fast_path.Command, trip_id: int, revision: int,
        timezone_offset: int = 3,
    ) -> AssistantResult:
        """Кнопка интерфейса: прямое обращение к core без LLM."""
        async with self._locks[user_id]:
            user_key = f"{user_id}:{message_id}"
            answer_id = str(uuid.uuid5(uuid.NAMESPACE_URL, user_key))
            if done := await self._history.get(answer_id):
                return AssistantResult(message_id=answer_id, text=done.content, widgets=done.widgets)
            started = time.perf_counter()
            tools = await load_tools(self._settings, user_id=user_id, timezone_offset=timezone_offset,
                                     request_id=message_id)
            output = await fast_path.execute(command, tools, {"configurable": {"tools": tools}},
                                             trip_id=trip_id, revision=revision)
            if output is None:
                raise TripNotFound(trip_id)
            return await self._direct(user_id, user_key, command.label, answer_id, output, started)

    async def recheck_offer(self, *, user_id: int, message_id: str, offer_id: int) -> AssistantResult:
        async with self._locks[user_id]:
            user_key = f"{user_id}:{message_id}"
            answer_id = str(uuid.uuid5(uuid.NAMESPACE_URL, user_key))
            if done := await self._history.get(answer_id):
                return AssistantResult(message_id=answer_id, text=done.content, widgets=done.widgets)
            tools = await self.tools_for(user_id)
            result = await _execute(tools, "offer_recheck", {"offer_id": offer_id}, "recheck", {}, [])
            output = SubAgentOutput(domain="tours", operation="read", summary_ru="", results=[result],
                                    ok=result["ok"], error=None, needs_clarification=False)
            outputs: dict[Domain, SubAgentOutput] = {"tours": output}
            answer, widgets = render_output(output), plan_widgets(outputs)
            await self._save(user_id, user_key, "Перепроверить тур", answer_id, answer, widgets, shown_refs(outputs))
            return AssistantResult(message_id=answer_id, text=answer, widgets=widgets)

    async def tools_for(self, user_id: int) -> dict[str, Any]:
        return await load_tools(self._settings, user_id=user_id, timezone_offset=3)

    async def _direct(
        self, user_id: int, user_key: str, question: str, answer_id: str, output: SubAgentOutput, started: float
    ) -> AssistantResult:
        outputs: dict[Domain, SubAgentOutput] = {"planner": output}
        answer = render_output(output)
        result = output["results"][0]
        if result["ok"] and result["op"] == "trip_preview":
            notes = [f"Внимание: {n['message']}" for n in result["data"].get("notices") or []]
            answer = "\n".join(["Вот что получится. Сохранённый план пока не изменён.", *notes])
            # Карточки показывают варианты пользователю, а модели на следующем ходу нужны их цены.
            summary = "; ".join(
                f"вариант {o['number']} за {rub(o['plan']['total'])}" for o in result["data"]["preview"]["options"]
            )
            answer += f"\n{summary[0].upper()}{summary[1:]}."
        widgets = plan_widgets(outputs)
        await self._save(user_id, user_key, question, answer_id, answer, widgets, shown_refs(outputs))
        log.info("fast_path_completed", tool=output["results"][0]["op"], ok=output["ok"],
                 duration_ms=int((time.perf_counter() - started) * 1000))
        return AssistantResult(message_id=answer_id, text=answer, widgets=widgets)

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
    widgets: list[dict[str, Any]] = []
    for result in reversed((outputs.get("planner") or {}).get("results") or []):
        if not result["ok"]:
            continue
        if result["op"] == "trip_preview" and not widgets:
            widgets.append({"type": "trip_preview", "preview": result["data"]["preview"]})
            continue
        if result["op"] in PLAN_TOOLS:
            return [{"type": "trip_plan", "trip": result["data"]["trip"]}, *widgets]
        if result["op"] == "trip_delete":
            return [{"type": "trip_plan", "trip": None}]
    for result in reversed((outputs.get("tours") or {}).get("results") or []):
        data = result.get("data") or {}
        if result["ok"] and (offers := data.get("offers") or ([data["offer"]] if data.get("offer") else [])):
            widgets.append({"type": "offers", "offers": offers})
            break
    return widgets
