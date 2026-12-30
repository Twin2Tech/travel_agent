"""Быстрый путь: однозначные команды и кнопки интерфейса выполняются без LLM.

Распознаётся только сообщение целиком. Всё остальное уходит в обычный граф.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from ml_service.graph.state import SubAgentOutput, ToolResult
from ml_service.graph.subagents.base import _execute
from ml_service.tools.domains import REVISIONED_TOOLS, WRITE_TOOLS
from ml_service.tools.mcp_client import call_tool


@dataclass
class Command:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    shift_days: int = 0
    label: str = ""


_ORDINALS = {"первый": 1, "второй": 2, "третий": 3, "1": 1, "2": 2, "3": 3}
_SIMPLE: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (r"(?:верни|верните)(?:\s+(?:как\s+было|назад|обратно|предыдущий\s+вариант))?|отмени(?:\s+изменение)?|откати",
     "trip_rollback", {}),
    (r"(?:сделай\s+|давай\s+)?(?:подешевле|дешевле)", "trip_plan_update", {"priority": "cheap"}),
    (r"(?:сделай\s+|давай\s+)?(?:покомфортнее|комфортнее|получше)", "trip_plan_update", {"priority": "comfort"}),
    (r"(?:покажи|что\s+у\s+нас\s+по)\s+(?:план|плану|поездке|поездку)", "trip_get", {}),
    (r"отель\s+оставь|оставь\s+отель|закрепи\s+отель", "trip_plan_update", {"keep": ["hotel"]}),
    (r"отель\s+можно\s+менять|открепи\s+отель", "trip_plan_update", {"release": ["hotel"]}),
)
_BUDGET = re.compile(r"(?:бюджет|поставь\s+бюджет|сделай\s+бюджет)\s+(\d[\d\s]*?)\s*(тыс\w*|к)?\s*(?:₽|руб\w*)?")
_SHIFT = re.compile(r"(?:сдвинь|перенеси)(?:\s+поездку)?\s+на\s+(\d+|неделю)\s*(день|дня|дней|недел\w*)?"
                     r"(?:\s+(позже|раньше|вперёд|вперед|назад))?")
_APPLY = re.compile(r"(?:давай|примени|применяй|беру|выбираю)(?:\s+(первый|второй|третий|[123]))?(?:\s+вариант)?")


def parse(text: str, history: list[BaseMessage]) -> Command | None:
    raw = " ".join(text.lower().split()).strip(" .!")
    hypothetical = raw.startswith("а если ")
    body = raw.removeprefix("а если ").rstrip("?").strip()
    if not hypothetical and raw.endswith("?") and not raw.startswith(("покажи", "что у нас")):
        return None

    command: Command | None = None
    for pattern, tool, args in _SIMPLE:
        if re.fullmatch(pattern, body):
            command = Command(tool, dict(args))
            break
    if command is None and (m := _BUDGET.fullmatch(body)):
        value = int(m[1].replace(" ", "")) * (1000 if m[2] else 1)
        if value >= 1000:
            command = Command("trip_plan_update", {"budget": value})
    if command is None and (m := _SHIFT.fullmatch(body)):
        unit = m[2] or ""
        if m[1] == "неделю":
            days = 7
        elif unit:
            days = int(m[1]) * (7 if unit.startswith("недел") else 1)
        else:
            return None
        if m[3] in ("раньше", "назад"):
            days = -days
        command = Command("trip_plan_update", shift_days=days)
    if command is None and not hypothetical and (m := _APPLY.fullmatch(body)):
        last = history[-1].content if history and isinstance(history[-1].content, str) else ""
        found = re.search(r"предпросмотр preview_id=(\d+)", last)
        if found:
            command = Command("trip_preview_apply", {"preview_id": int(found[1]), "option": _ORDINALS[m[1] or "1"]})
    if command is None:
        return None
    if hypothetical:
        if command.tool != "trip_plan_update" or "keep" in command.args:
            return None
        command.tool = "trip_preview"
    return command


ACTIONS: dict[str, Command] = {
    "cheaper": Command("trip_preview", {"priority": "cheap"}, label="Показать вариант подешевле"),
    "comfort": Command("trip_preview", {"priority": "comfort"}, label="Показать вариант покомфортнее"),
    "later": Command("trip_preview", shift_days=1, label="Показать вариант на день позже"),
    "rollback": Command("trip_rollback", label="Отменить последнее изменение"),
    "pin_hotel": Command("trip_plan_update", {"keep": ["hotel"]}, label="Закрепить отель"),
    "unpin_hotel": Command("trip_plan_update", {"release": ["hotel"]}, label="Открепить отель"),
}


async def execute(
    command: Command, tools: dict[str, BaseTool], config: RunnableConfig, *,
    trip_id: int | None = None, revision: int | None = None,
) -> SubAgentOutput | None:
    """Выполнить команду. None — поездки нет, и сообщение лучше отдать обычному графу."""
    current = (await call_tool(tools["trip_get"], {"trip_id": trip_id} if trip_id else {},
                               call_id="fast-context", config=config)).get("trip")
    if current is None:
        return None
    args = dict(command.args)
    if command.shift_days:
        start = date.fromisoformat(current["params"]["date_from"]) + timedelta(days=command.shift_days)
        args["date_from"] = start.isoformat()
    if command.tool != "trip_preview_apply":
        args["trip_id"] = current["id"]
    if command.tool in REVISIONED_TOOLS:
        args["expected_revision"] = revision if revision is not None else current["revision"]
    result: ToolResult = await _execute(tools, command.tool, args, "fast-call", config, [])
    operation = "update" if command.tool in WRITE_TOOLS else "preview" if command.tool == "trip_preview" else "read"
    return SubAgentOutput(
        domain="planner", operation=operation, summary_ru="", results=[result], ok=result["ok"],
        error=None if result.get("data") else "tool_failed", needs_clarification=False,
    )
