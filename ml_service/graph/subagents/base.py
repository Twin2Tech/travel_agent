"""Цикл tool-calling субагента с типизированным результатом.

Итерации ограничены, ошибки тулов возвращаются модели как ToolMessage, а ответы
бэкенда сохраняются в results без пересказа — на них опираются агрегатор и валидатор.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from ml_service.core.logging import get_logger
from ml_service.graph.state import Domain, Operation, SubAgentOutput, ToolResult
from ml_service.llm.gateway import LLMGateway
from ml_service.tools.domains import WRITE_TOOLS
from ml_service.tools.mcp_client import call_tool

log = get_logger("subagent")
MAX_ITERS = 6


async def run_subagent_loop(
    *, domain: Domain, operation: Operation, gateway: LLMGateway, tools: list[BaseTool], system_prompt: str,
    user_prompt: str, config: RunnableConfig, precheck: Callable[[str, dict[str, Any]], str | None] | None = None,
    on_finish: Callable[[list[ToolResult]], str | None] | None = None,
    on_result: Callable[[ToolResult], None] | None = None,
) -> SubAgentOutput:
    by_name = {tool.name: tool for tool in tools}
    llm = gateway.for_role(f"subagent:{domain}")
    bound = llm.bind_tools(tools) if tools else llm
    messages: list[BaseMessage] = [SystemMessage(system_prompt), HumanMessage(user_prompt)]
    results: list[ToolResult] = []
    summary, error = "", None

    for iteration in range(MAX_ITERS):
        try:
            ai: AIMessage = await gateway.invoke(bound, messages, config)
        except Exception as exc:
            log.exception("subagent_llm_failed", domain=domain, error_type=type(exc).__name__)
            error = type(exc).__name__
            break
        messages.append(ai)
        if not ai.tool_calls:
            # Один раз напоминаем о несделанном; настаивать дальше нельзя — модель могла задать нужный вопрос.
            if on_finish and (reminder := on_finish(results)):
                on_finish = None
                log.info("subagent_reminder", domain=domain, reminder=reminder)
                messages.append(HumanMessage(reminder))
                continue
            summary = ai.text.strip()
            break
        for n, call in enumerate(ai.tool_calls):
            call_id = call.get("id") or f"{domain}-{iteration}-{n}"
            # Отклонённый до вызова запрос в results не попадает: дальше модель спрашивает недостающее у пользователя.
            args = call.get("args") or {}
            if precheck and (problem := precheck(call["name"], args)):
                log.info("subagent_precheck", domain=domain, tool=call["name"], problem=problem)
                messages.append(ToolMessage(
                    json.dumps({"error": problem}, ensure_ascii=False), tool_call_id=call_id, name=call["name"]
                ))
                continue
            result = await _execute(by_name, call["name"], args, call_id, config, results)
            repeated = not result["ok"] and any(
                r["op"] == result["op"] and r["args"] == result["args"] and not r["ok"] for r in results
            )
            if repeated:  # модель зациклилась на отклонённом вызове: причина отказа уже есть в results
                log.warning("subagent_repeated_refusal", domain=domain, tool=result["op"])
                return _finalize(domain, operation, summary, results, error)
            results.append(result)
            if on_result:
                on_result(result)
            log.info("subagent_tool", domain=domain, tool=result["op"], ok=result["ok"], reason=result.get("reason"))
            # GigaChat принимает результат функции только как JSON.
            payload = result.get("data") or {"error": result.get("reason")}
            messages.append(ToolMessage(json.dumps(payload, ensure_ascii=False), tool_call_id=call_id, name=result["op"]))
    else:
        error = "iter_exhausted"

    return _finalize(domain, operation, summary, results, error)


async def _execute(
    by_name: dict[str, BaseTool], name: str, args: dict[str, Any], call_id: str, config: RunnableConfig,
    previous: list[ToolResult],
) -> ToolResult:
    if name not in by_name:
        return ToolResult(op=name, ok=False, args=args, reason=f"Инструмент недоступен. Доступны: {sorted(by_name)}")
    # Повтор успешной записи с теми же аргументами создал бы вторую поездку.
    if name in WRITE_TOOLS:
        for done in previous:
            if done["op"] == name and done["ok"] and done["args"] == args:
                return ToolResult(op=name, ok=False, args=args, reason="Это уже выполнено, не повторяй.")
    try:
        data = await call_tool(by_name[name], args, call_id=call_id, config=config)
    except Exception as exc:
        log.warning("subagent_tool_failed", tool=name, error_type=type(exc).__name__, error=str(exc))
        return ToolResult(op=name, ok=False, args=args, reason=f"Ошибка вызова: {exc}")
    refused = data.get("applied") is False or any(n["severity"] == "error" for n in data.get("notices") or [])
    return ToolResult(op=name, ok=not refused, args=args, data=data)


def _finalize(
    domain: Domain, operation: Operation, summary: str, results: list[ToolResult], error: str | None
) -> SubAgentOutput:
    # Технические промахи, которые модель сама исправила следующим вызовом, пользователю не нужны.
    succeeded = {r["op"] for r in results if r["ok"]}
    kept = [r for r in results if r["ok"] or (r["op"] not in succeeded and r.get("data"))]
    if not kept and not error and results:
        error = "tool_failed"
    writes = [r for r in kept if r["op"] in WRITE_TOOLS]
    # Субагент вправе не писать, если спрашивает недостающее, но это не должно выглядеть как успех.
    clarification = not error and operation not in ("read", "preview") and not writes and bool(summary)
    return SubAgentOutput(
        domain=domain, operation=operation, summary_ru=summary, results=kept, error=error,
        ok=error is None and all(r["ok"] for r in kept) and bool(kept or summary), needs_clarification=clarification,
    )
