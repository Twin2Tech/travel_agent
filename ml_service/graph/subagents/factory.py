"""Фабрика узлов-субагентов: инфраструктура общая, отличаются промпт и набор тулов."""
from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ml_service.core.logging import get_logger
from ml_service.graph.prompting import format_context, format_history, today_line, turn_envelope
from ml_service.graph.requirements import required_params
from ml_service.graph.state import Domain, GraphState, SubAgentOutput, ToolResult
from ml_service.graph.subagents.base import run_subagent_loop
from ml_service.graph.subagents.prompts import ADVISOR_RESEARCH, COMMON, DOMAIN_PROMPTS, PLANNER_PREVIEW, PLANNER_UPDATE
from ml_service.llm.gateway import LLMGateway
from ml_service.tools.domains import REVISIONED_TOOLS, WRITE_TOOLS, allowed_tools

log = get_logger("subagent")

# Разговорные названия, которые модель приводит к полному имени города.
_CITY_SLANG = {"моск": ("мск",), "санк": ("питер", "петерб", "спб"), "екат": ("екб",), "мине": ("минвод", "кмв")}


def origin_problem(state: GraphState, tool: str, args: dict[str, Any]) -> str | None:
    """Не дать спланировать поездку из города, который никто не называл: модель любит подставлять Москву."""
    origin = str(args.get("origin") or "").strip().lower()
    if tool not in ("trip_plan_create", "trip_plan_options") or not origin:
        return None
    known = " ".join((
        state.get("user_text") or "", format_history(state.get("history") or []), format_context(state.get("context"))
    )).lower()
    root = origin[:4]
    if any(form in known for form in (root, *_CITY_SLANG.get(root, ()))):
        return None
    return "Пользователь не называл город вылета. Не вызывай инструменты, а спроси, откуда он поедет."


def fill_priority(state: GraphState, tool: str, args: dict[str, Any]) -> None:
    """«Отель оставь, билеты подешевле»: модель часто передаёт только keep, а такой вызов ничего не меняет."""
    if tool not in ("trip_plan_update", "trip_preview") or not args.get("keep") or args.keys() - {"keep", "trip_id"}:
        return
    text = (state.get("user_text") or "").lower()
    if any(word in text for word in ("дешев", "эконом")):
        args["priority"] = "cheap"
    elif any(word in text for word in ("получше", "комфорт")):
        args["priority"] = "comfort"


def fill_requirements(state: GraphState, tool: str, args: dict[str, Any]) -> None:
    """Добавить в вызов явные требования, которые модель забыла передать."""
    if tool not in ("trip_plan_create", "trip_plan_options", "trip_plan_update", "trip_preview"):
        return
    update = tool in ("trip_plan_update", "trip_preview")
    for name, value in required_params(state, args, update=update).items():
        if args.get(name) is None:
            log.info("requirement_filled", tool=tool, param=name, value=value)
            args[name] = value


def unsaved_requirements(state: GraphState, results: list[ToolResult]) -> str | None:
    """«Поедем на поезде», когда в плане и так поезд: без записи условие потеряется при следующем изменении."""
    if not (state.get("context") or {}).get("trip") or any(r["op"] in WRITE_TOOLS for r in results):
        return None
    missing = required_params(state, {}, update=True)
    if not missing:
        return None
    return (
        f"Условие пользователя ещё не сохранено в поездке: {missing}. Даже если план ему уже соответствует, вызови "
        "trip_plan_update с этими параметрами, иначе при следующем изменении оно потеряется."
    )


def make_subagent_node(domain: Domain, gateway: LLMGateway):
    async def node(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        operation = state["routes"][domain]
        available = config["configurable"]["tools"]
        names = allowed_tools(domain, operation)
        tools = [available[name] for name in names if name in available]
        if names and not tools and domain != "advisor":
            output = SubAgentOutput(domain=domain, operation=operation, results=[], ok=False, error="no_tools")
            return {"subagent_outputs": {domain: output}}

        prompt = DOMAIN_PROMPTS[domain]
        if domain == "planner" and operation in ("update", "mixed"):
            prompt += PLANNER_UPDATE
        if domain == "planner" and operation == "preview":
            prompt += PLANNER_PREVIEW
        if domain == "advisor" and tools:
            prompt += ADVISOR_RESEARCH
        trip = (state.get("context") or {}).get("trip")
        seen = {"revision": trip["revision"] if trip else None}

        def track(result: ToolResult) -> None:
            changed = (result.get("data") or {}).get("trip")
            if trip and result["ok"] and changed and changed["id"] == trip["id"]:
                seen["revision"] = changed["revision"]
        # replace, а не format: в данных пользователя могут встретиться фигурные скобки.
        common = COMMON.replace("{today}", today_line(config)).replace("{context}", format_context(state.get("context")))

        def precheck(tool: str, args: dict[str, Any]) -> str | None:
            fill_requirements(state, tool, args)
            fill_priority(state, tool, args)
            if tool in REVISIONED_TOOLS:
                args.pop("expected_revision", None)
                if trip and args.get("trip_id") in (None, trip["id"]):
                    args["expected_revision"] = seen["revision"]
            return origin_problem(state, tool, args)

        output = await run_subagent_loop(
            domain=domain, operation=operation, gateway=gateway, tools=tools, system_prompt=f"{prompt}\n{common}",
            user_prompt=turn_envelope(state), config=config,
            precheck=precheck, on_result=track,
            on_finish=(lambda results: unsaved_requirements(state, results))
            if domain == "planner" and operation == "update" else None,
        )
        log.info("subagent_completed", domain=domain, operation=operation, ok=output["ok"], error=output["error"])
        return {"subagent_outputs": {domain: output}}

    node.__name__ = f"{domain}_node"
    return node
