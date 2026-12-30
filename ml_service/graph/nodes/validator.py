"""Детерминированная проверка ответа перед отправкой.

Ловит то, что можно проверить точно: выдуманные суммы, ложные «сохранил» и
«забронировал», замолчанный отказ, утечку служебных деталей. Первый провал —
повторная генерация, второй — ответ, собранный из фактов без LLM.
"""
from __future__ import annotations

import re
from typing import Any

from ml_service.core.logging import get_logger
from ml_service.graph.nodes.aggregator import plain_answer, status_of
from ml_service.graph.nodes.preference_review import actual_context, changed_trip
from ml_service.graph.prompting import format_context, format_history
from ml_service.graph.render import render_output
from ml_service.graph.state import GraphState
from ml_service.tools.domains import RESEARCH_TOOLS, all_tool_names

log = get_logger("validator")

_SPACES = " \u00a0\u202f"
_NUMBER = rf"\d{{1,3}}(?:[{_SPACES}]\d{{3}})+|\d+"
_PRICE_RE = re.compile(rf"({_NUMBER})[{_SPACES}]*(тыс\w*\.?|млн\.?)?[{_SPACES}]*(?:₽|руб)", re.IGNORECASE)
_NUMBER_RE = re.compile(_NUMBER)
_MONTHS = ("янв", "фев", "мар", "апр", "ма", "июн", "июл", "авг", "сен", "окт", "ноя", "дек")
_MONTH = r"(янв|фев|мар|апр|ма[йя]|июн|июл|авг|сен|окт|ноя|дек)[а-я]*"
_DATE_NUM_RE = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{2})(?:\.20\d\d)?(?![\d.]*\d)")
_DATE_ISO_RE = re.compile(r"20\d\d-(\d\d)-(\d\d)")
_DATE_WORD_RE = re.compile(
    rf"(?:(\d{{1,2}})(?:-?го)?\s*(?:по|до|и|[-–—])\s*)?(\d{{1,2}})(?:-?го)?\s+{_MONTH}", re.IGNORECASE
)
_URL_RE = re.compile(r"https?://\S+")
_LEAK_RE = re.compile(
    r"\b(?:traveler_|comment_|trip_|ref_|preview_|offer_)?id\s*[=:]?\s*\d|\"\w+\"\s*:|subagent|tool_call",
    re.IGNORECASE,
)
_WRITE_RE = re.compile(
    r"(?<!не )(?<!чтобы я )\b(?:сохранил|записал|добавил|обновил|удалил|изменил|перепланировал)[аи]?\b", re.IGNORECASE
)
_BOOKING_RE = re.compile(
    r"(?<!не )\b(?:(?:забронировал|купил|оплатил|оформил|заказал)[аи]?|(?:забронирован|заказан|куплен|оплачен)[аоы]?)\b",
    re.IGNORECASE,
)
_CONTACT_RE = re.compile(
    r"(?<!не )\b(?:уточнил[аи]?|уточню|уточним|свяжусь|связал(?:ся|ась|ись)|позвонил[аи]?|позвоню)\b", re.IGNORECASE
)
_REFUSAL_RE = re.compile(
    r"\bне\s+(?:\w+\s+)?(?:получ|удал|уда[её]т|наш|уклад|хват|подход|измен|сохран|выполн|найд|существ)|\bнет\b|"
    r"невозможн|нельзя|превыш|к сожалению|недостаточно",
    re.IGNORECASE,
)


def validate(state: GraphState) -> list[str]:
    answer = (state.get("answer") or "").strip()
    if not answer:
        return ["empty"]
    outputs = (state.get("subagent_outputs") or {}).values()
    statuses = [status_of(output) for output in outputs]
    reasons = []
    plain = _URL_RE.sub(" ", answer)
    if _LEAK_RE.search(plain) or any(name in plain for name in (*all_tool_names(), *RESEARCH_TOOLS)):
        reasons.append("internal_leak")
    if not _prices(plain) <= _known_prices(state):
        reasons.append("unsupported_price")
    # В советах даты бывают любыми, а в плане и поиске — только из данных или из разговора.
    if statuses and "advisor" not in (state.get("subagent_outputs") or {}) and not _dates(plain) <= _known_dates(state):
        reasons.append("unsupported_date")
    # Прошлые записи пользователь мог обсуждать и в чтении, поэтому правило — только для ходов с агентами.
    if statuses and not any(s.startswith("сохранено") for s in statuses) and _WRITE_RE.search(answer):
        reasons.append("false_write_claim")
    if _BOOKING_RE.search(answer):
        reasons.append("false_booking_claim")
    if _CONTACT_RE.search(answer):
        reasons.append("false_contact_claim")
    if (trip := changed_trip(state)) and trip["plan"]["total"] not in _prices(answer):
        reasons.append("stale_plan")
    if any(s in ("отказ", "ошибка") for s in statuses) and not _REFUSAL_RE.search(answer):
        reasons.append("missing_refusal")
    if (minimum := _refused_minimum(state)) and minimum not in _prices(answer):
        reasons.append("missing_minimum")
    return reasons


def _refused_minimum(state: GraphState) -> int | None:
    """Самый дешёвый возможный вариант из отказа по бюджету: без него непонятно, на что соглашаться."""
    for output in (state.get("subagent_outputs") or {}).values():
        results = output.get("results") or []
        if results and status_of(output) == "отказ" and not results[-1]["ok"]:
            return (results[-1].get("data") or {}).get("cheapest_total")
    return None


async def validator(state: GraphState) -> dict[str, Any]:
    reasons = validate(state)
    if not reasons:
        return {"validation_reasons": []}
    unknown = sorted(_prices(state.get("answer") or "") - _known_prices(state))
    unknown_dates = sorted(_dates(state.get("answer") or "") - _known_dates(state))
    log.warning(
        "validator_failed", reasons=reasons, unknown_prices=unknown,
        unknown_dates=unknown_dates,
        regen_attempted=state.get("regen_attempted"),
    )
    if not state.get("regen_attempted"):
        return {"validation_reasons": reasons}
    return {"validation_reasons": [], "answer": plain_answer(state)}


def _to_int(raw: str) -> int:
    return int(re.sub(rf"[{_SPACES}]", "", raw))


def _prices(text: str) -> set[int]:
    scale = {"т": 1_000, "м": 1_000_000}
    return {_to_int(m[1]) * (scale[m[2][0].lower()] if m[2] else 1) for m in _PRICE_RE.finditer(text)}


def _dates(text: str) -> set[tuple[int, int]]:
    """Пары (день, месяц) из «12.03», «2027-03-12», «12 марта» и «с 12 по 14 марта»."""
    found = {(int(m[1]), int(m[2])) for m in _DATE_NUM_RE.finditer(text) if 1 <= int(m[2]) <= 12 and 1 <= int(m[1]) <= 31}
    found |= {(int(m[2]), int(m[1])) for m in _DATE_ISO_RE.finditer(text)}
    for m in _DATE_WORD_RE.finditer(text):
        word = m[3].lower()
        month = 5 if word in ("май", "мая") else _MONTHS.index(word) + 1
        found |= {(int(day), month) for day in (m[1], m[2]) if day}
    return found


def _known_dates(state: GraphState) -> set[tuple[int, int]]:
    outputs = (state.get("subagent_outputs") or {}).values()
    texts = [render_output(o) for o in outputs]
    texts += [str(r.get("args") or "") for o in outputs for r in o.get("results") or []]
    texts += [format_context(state.get("context")), format_context(actual_context(state))]
    texts += [format_history(state.get("history") or []), state.get("user_text") or ""]
    return _dates("\n".join(texts))


def _known_prices(state: GraphState) -> set[int]:
    """Суммы, которые ответ вправе называть: цены бэкенда и числа из слов пользователя."""
    outputs = state.get("subagent_outputs") or {}
    backend = "\n".join([*(render_output(o) for o in outputs.values()), format_context(state.get("context")),
                         format_context(actual_context(state))])
    dialogue = format_history(state.get("history") or []) + "\n" + (state.get("user_text") or "")
    # Из диалога берём и числа без «₽» («бюджет 150000», «150 тысяч»), но не мелкие вроде дат и возраста.
    spoken = {n for m in _NUMBER_RE.finditer(dialogue) if (n := _to_int(m[0])) >= 1000}
    short = {int(m[1]) * 1000 for m in re.finditer(r"(\d+)\s*(?:тыс|к\b|т\.\s?р)", dialogue, re.IGNORECASE)}
    return _prices(backend) | _prices(dialogue) | spoken | short
