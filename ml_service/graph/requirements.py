"""Страховка от потерянных требований.

Модель переводит слова в параметры плана, но иногда забывает явное условие. Однозначные
формулировки распознаём здесь: значение, которое модель передала сама, не меняем.
"""
from __future__ import annotations

import re
from typing import Any

from ml_service.graph.state import GraphState

_NEGATIVE = (
    r"(?<!не )(?<!\w)(?:не(?! против| бо[ия]| важн)|без|боюсь|боится|боязнь|страх|тяжело|плохо|уста[её]т|устаю|"
    r"избега\w*|ненавид\w*)(?!\w)"
)
_NIGHT = r"ночн\w*\s+(?:авиа)?(?:рейс|перел|вылет|поезд|дорог|самол)"
# Параметр → как о нём говорят в предпочтении и какое значение он получает.
_PREFERENCES: tuple[tuple[str, Any, re.Pattern[str]], ...] = (
    ("no_night", True, re.compile(rf"{_NEGATIVE}[^.;,]*{_NIGHT}")),
    ("direct_only", True, re.compile(rf"{_NEGATIVE}[^.;,]*пересад")),
    ("transport", "train", re.compile(
        r"(?<!не )(?:боюсь|боится|боязнь|страх|ненавид\w*|не люб\w+|не перенос\w+)\s+(?:\w+\s+)?(?:лета|самол|пол[её]т)|"
        r"(?<!\w)не лета(?:ет|ю)|аэрофоб"
    )),
)
# «Не люблю самолёты с пересадкой» и «не летаю ночью» — не отказ от самолётов вообще.
_PARTIAL_FEAR = re.compile(r"ноч|пересад|долг|час")
_SUBJECT = {"no_night": r"ноч", "direct_only": r"пересад", "transport": r"самол|лета|лете|поезд"}
_WAIVER = r"(?:можно|готов\w*|соглас\w*|не против|неважно|не важно|разреш\w*)"


def from_preference(text: str) -> dict[str, Any]:
    text = text.lower()
    found = {name: value for name, value, pattern in _PREFERENCES if pattern.search(text)}
    if "transport" in found and _PARTIAL_FEAR.search(text):
        del found["transport"]
    return found


def from_message(text: str) -> dict[str, Any]:
    """Условия, прямо названные в сообщении. Вопросы, отрицания и просьбы об одной дороге оставляем модели."""
    text = text.lower()
    if "?" in text:
        return {}
    found: dict[str, Any] = {}
    if re.search(r"без ночн", text):
        found["no_night"] = True
    if re.search(r"(?:без|убери|убрать) пересад", text):
        found["direct_only"] = True
    if not re.search(r"(?<!\w)(?:не|или|туда|обратно|билет\w*|покажи\w*|найди\w*|сколько|как\w+)(?!\w)", text):
        train = re.search(r"(?:на|только|лучше)\s+поезд|(?<!\w)поездом(?!\w)", text)
        plane = re.search(r"(?:на|только|лучше)\s+самол|(?<!\w)самол[её]том(?!\w)", text)
        if bool(train) != bool(plane):
            found["transport"] = "train" if train else "avia"
    return found


def _waived(name: str, text: str) -> bool:
    subject = _SUBJECT[name]
    return bool(re.search(rf"{_WAIVER}[^.;,!?]*(?:{subject})|(?:{subject})[^.;,!?]*{_WAIVER}", text.lower()))


def required_params(state: GraphState, args: dict[str, Any], *, update: bool) -> dict[str, Any]:
    """Параметры, которые обязаны попасть в план.

    Новая поездка учитывает предпочтения всех, кто едет. При изменении — только то, что появилось сейчас:
    от старого предпочтения пользователь мог уже отказаться ради этой поездки.
    """
    context, text = state.get("context") or {}, state.get("user_text") or ""
    trip, group = context.get("trip"), context.get("group") or {}
    travelers = group.get("travelers") or []
    before = set(trip["params"]["traveler_ids"]) if update and trip else set()
    if args.get("traveler_ids"):
        going = set(args["traveler_ids"])
    elif args.get("adults") or args.get("children"):
        going = set()
    else:
        going = before if update else {t["id"] for t in travelers}

    fresh = _added_now(state)
    comments = [c["text"] for t in travelers if t["id"] in going
                for c in t["comments"] if not update or t["id"] not in before or c["text"] in fresh]
    comments += [c["text"] for c in group.get("group_comments") or [] if not update or c["text"] in fresh]
    found: dict[str, Any] = {}
    for comment in comments:
        found |= {name: value for name, value in from_preference(comment).items() if not _waived(name, text)}
    found |= from_message(text)  # сказанное сейчас важнее общего предпочтения
    if update and trip:
        found = {name: value for name, value in found.items() if trip["params"].get(name) != value}
    return found


def _added_now(state: GraphState) -> set[str]:
    """Тексты предпочтений, записанных агентом «Группа» на этом ходу."""
    output = (state.get("subagent_outputs") or {}).get("travelers") or {}
    texts: set[str] = set()
    for result in output.get("results") or []:
        data = result.get("data") or {}
        if result["ok"] and result["op"] == "traveler_create":
            texts.update(data.get("comments") or [])
        elif result["ok"] and "comment" in data:
            texts.add(data["comment"]["text"])
    return texts


_HYPOTHETICAL = re.compile(
    r"(?<!\w)(?:а\s+если|что\s+(?:будет|изменится),?\s+если|как\s+изменится|если\s+бы|сколько\s+(?:будет|выйдет|стоит),?\s+если)"
    r"|(?<!\w)(?:пока|ничего|но)\s+не\s+(?:меняй|изменяй|сохраняй|применяй)(?!\w)"
    r"|(?<!\w)не\s+(?:сохраняй|применяй)(?!\w)|предпросмотр"
)


def is_hypothetical(text: str) -> bool:
    """Вопрос «а если…» не должен менять сохранённую поездку, даже если модель приняла его за правку."""
    return bool(_HYPOTHETICAL.search(text.lower()))
