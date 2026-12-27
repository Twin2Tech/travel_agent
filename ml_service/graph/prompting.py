"""Общие куски промптов: дата, граница «сообщение / история», контекст группы и поездки."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig

from ml_service.graph.render import render_trip
from ml_service.graph.state import GraphState, UserContext

_WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")


def today_line(config: RunnableConfig) -> str:
    offset = (config.get("configurable") or {}).get("timezone_offset", 3)
    now = datetime.now(UTC) + timedelta(hours=offset)
    today = now.date()
    # Дни недели модель считает ненадёжно, поэтому выходные даём готовыми.
    friday = today + timedelta(days=(4 - today.weekday()) % 7)
    weekends = "; ".join(
        f"{start.isoformat()} — {(start + timedelta(days=2)).isoformat()}"
        for start in (friday, friday + timedelta(days=7))
    )
    return f"Сегодня {today.isoformat()}, {_WEEKDAYS[today.weekday()]}. Ближайшие выходные (пт — вс): {weekends}."


def format_history(messages: list[BaseMessage], limit: int = 6) -> str:
    lines = [
        f"- {'ассистент' if isinstance(m, AIMessage) else 'пользователь'}: {m.content}" for m in messages[-limit:]
    ]
    return "\n".join(lines) or "(истории нет)"


def turn_envelope(state: GraphState) -> str:
    """Текущее сообщение — источник задач, история — только справка для ссылок."""
    return (
        f"<dialogue_history read_only=\"true\">\n{format_history(state.get('history') or [])}\n</dialogue_history>\n\n"
        f"<latest_message>\n{state['user_text'].strip() or '(пусто)'}\n</latest_message>\n\n"
        "Выполняй только то, о чём просит <latest_message>. История нужна, чтобы понять ссылки («этот отель», "
        "«второй вариант») и ответы на твои уточняющие вопросы; уже выполненное из неё не повторяй."
    )


def format_group(group: dict[str, Any] | None) -> str:
    if group is None:
        return "Данные группы сейчас недоступны."
    lines = []
    for t in group.get("travelers") or []:
        age = f"{t['age']} лет" if t.get("age") is not None else "возраст не указан"
        relation = f", {t['relation']}" if t.get("relation") else ""
        lines.append(f"- [traveler_id={t['id']}] {t['name']}{relation}, {age}")
        lines += [f"    • [comment_id={c['id']}] {c['text']}" for c in t.get("comments") or []]
    if not lines:
        lines.append("Путешественников пока нет.")
    if common := group.get("group_comments"):
        lines.append("Предпочтения всей группы:")
        lines += [f"    • [comment_id={c['id']}] {c['text']}" for c in common]
    return "\n".join(lines)


def format_context(context: UserContext | None) -> str:
    context = context or {}
    trip = context.get("trip")
    return (
        f"<group>\n{format_group(context.get('group'))}\n</group>\n\n"
        f"<current_trip>\n{render_trip(trip, with_ids=True) if trip else 'Сохранённой поездки нет.'}\n</current_trip>"
    )
