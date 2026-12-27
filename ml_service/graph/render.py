"""Детерминированный текст из ответов бэкенда.

Из него агрегатор берёт факты, валидатор — допустимые суммы, а при сбое LLM
этот же текст уходит пользователю напрямую.
"""
from __future__ import annotations

from typing import Any

from ml_service.graph.state import Domain, SubAgentOutput, ToolResult

DOMAIN_RU: dict[Domain, str] = {
    "travelers": "Группа и предпочтения", "transport": "Билеты", "hotels": "Отели", "tours": "Туры",
    "planner": "План поездки", "advisor": "Совет",
}


_PINNED_RU = {"outbound": "билет туда", "return": "билет обратно", "hotel": "отель"}


def rub(value: int) -> str:
    return f"{value:,}".replace(",", " ") + " ₽"


def ru_date(iso: str) -> str:
    return ".".join(reversed(iso.split("-")))


def _ticket(t: dict[str, Any], ref: str = "") -> str:
    transfers = "без пересадок" if not t["transfers"] else f"пересадок: {t['transfers']}"
    baggage = "багаж включён" if t["baggage"] else "без багажа"
    night = ", ночной рейс" if t.get("night") else ""
    return (
        f"{ref}{t['transport']} {t['carrier']} {t['number']}, {t['origin']} → {t['destination']}, "
        f"{t['depart_at']} – {t['arrive_at']} (в пути {t['duration']}), "
        f"{transfers}, {baggage}{night} — {rub(t['price_total'])}"
    )


def _hotel(h: dict[str, Any], ref: str = "") -> str:
    price = f" — {rub(h['price_total'])}" if "price_total" in h else ""
    check_in = f"заезд {ru_date(h['check_in'])}, " if h.get("check_in") else ""
    return (
        f"{ref}{h['name']}, {h['stars']}★, рейтинг {h['rating']}, питание: {h['meal']}, до центра {h['center_km']} км, "
        f"{', '.join(h['amenities'])}; {check_in}ночей: {h['nights']}, номеров: {h['rooms']}{price}"
    )


def _per_person(t: dict[str, Any]) -> str:
    if "price_adult" not in t:
        return ""
    return f" (взрослый {rub(t['price_adult'])}, ребёнок {rub(t['price_child'])})"


def _tour(t: dict[str, Any], ref: str = "") -> str:
    if t["kind"] == "excursion":
        return f"{ref}{t['destination']}: {t['title']} — {rub(t['price_total'])} за всю группу{_per_person(t)}"
    night = ", ночной вылет" if t["night_flight"] else ""
    return (
        f"{ref}{t['title']} из города {t['origin']}, вылет {ru_date(t['start_date'])}{night}, {t['stars']}★, "
        f"рейтинг {t['rating']}, питание: {t['meal']} — {rub(t['price_total'])} за всю группу"
    )


def render_plan(plan: dict[str, Any], *, with_ids: bool = False) -> str:
    def ref(item: dict[str, Any]) -> str:
        return f"[id={item['id']}] " if with_ids else ""

    party = plan["party"]
    people = ", ".join(
        f"{word} {party[key]}"
        for key, word in (("adults", "взрослых"), ("children", "детей"), ("infants", "младенцев")) if party[key]
    )
    lines = [
        f"{plan['origin']} → {plan['destination']}, {ru_date(plan['date_from'])} — {ru_date(plan['date_to'])}; {people}"
    ]
    if plan["type"] == "package":
        night = " (вылет ночной)" if plan["package"]["night_flight"] else ""
        lines.append(f"- Пакетный тур: {plan['package']['title']}{night} — {rub(plan['package']['price_total'])}")
        lines.append(f"- Отель в пакете: {_hotel(plan['hotel'], ref(plan['hotel']))}")
    else:
        lines.append(f"- Туда: {_ticket(plan['outbound'], ref(plan['outbound']))}")
        lines.append(f"- Обратно: {_ticket(plan['return'], ref(plan['return']))}")
        lines.append(f"- Отель: {_hotel(plan['hotel'], ref(plan['hotel']))}")
    total = f"- Итого: {rub(plan['total'])}, на человека {rub(plan['per_person'])}"
    if plan.get("budget") is not None:
        left = plan["budget_left"]
        tail = f"остаётся {rub(left)}" if left >= 0 else f"превышен на {rub(-left)}"
        total += f"; бюджет {rub(plan['budget'])}, {tail}"
    return "\n".join([*lines, total])


def render_trip(trip: dict[str, Any], *, with_ids: bool = False) -> str:
    head = f"[trip_id={trip['id']}] " if with_ids else ""
    who = f"\nЕдут: {', '.join(trip['travelers'])}" if trip.get("travelers") else ""
    if pinned := trip["params"].get("pinned"):
        who += f"\nЗакреплено по просьбе пользователя: {', '.join(_PINNED_RU[kind] for kind in pinned)}"
    text = f"{head}{trip['title']} (версия {trip['revision']}){who}\n{render_plan(trip['plan'], with_ids=with_ids)}"
    if with_ids:
        # Действующие требования нужны планировщику, чтобы менять их, а не задавать заново.
        active = {k: v for k, v in trip["params"].items() if v not in (None, 0, False, [], "any", "none")}
        text += f"\nПараметры: {active}"
    return text


def _changes(changes: dict[str, Any]) -> list[str]:
    lines = [f"- {c['what']}: было «{c['before']}», стало «{c['after']}»" for c in changes["items"]]
    delta = changes["total_difference"]
    if delta:
        word = "дороже" if delta > 0 else "дешевле"
        lines.append(f"- стоимость: было {rub(changes['total_before'])}, стало {rub(changes['total_after'])}, "
                     f"{word} на {rub(abs(delta))}")
    return ["Что изменилось:", *lines] if lines else ["План остался прежним: он уже подходит под новые условия."]


def _difference(alternative: dict[str, Any]) -> str:
    # Разницу даём готовой: иначе модель считает её сама, и валидатор бракует неизвестную сумму.
    delta = alternative.get("difference")
    return f" ({'дороже' if delta > 0 else 'дешевле'} на {rub(abs(delta))})" if delta else ""


def render_result(result: ToolResult) -> str:
    """Факты одного вызова тула."""
    data = result.get("data") or {}
    lines: list[str] = []
    if "trip" in data:
        lines.append(render_trip(data["trip"]))
    if "changes" in data:
        lines += _changes(data["changes"])
    if data.get("alternatives"):
        lines.append("Альтернативы:")
        lines += [
            f"- {a['hotel']}, {a['stars']}★, рейтинг {a['rating']}, {ru_date(a['date_from'])} — {ru_date(a['date_to'])}, "
            f"{'пакетный тур, ' if a['type'] == 'package' else ''}итого {rub(a['total'])}{_difference(a)}"
            for a in data["alternatives"]
        ]
    for i, option in enumerate(data.get("options") or [], start=1):
        lines.append(f"Вариант {i}. {render_plan(option)}")
    for key, one in (("tickets", _ticket), ("hotels", _hotel), ("tours", _tour)):
        if key in data:
            shown = [f"{i}. {one(item)}" for i, item in enumerate(data[key], start=1)]
            lines += [f"Найдено вариантов: {data['found']}", *shown] if shown else ["Ничего не найдено."]
    if "trips" in data:
        lines += [
            f"- {t['title']}, {ru_date(t['date_from'])} — {ru_date(t['date_to'])}, {rub(t['total'])}" for t in data["trips"]
        ] or ["Сохранённых поездок нет."]
    if "travelers" in data:
        for t in data["travelers"]:
            age = f", {t['age']} лет" if t.get("age") is not None else ""
            comments = "; ".join(c["text"] for c in t["comments"])
            lines.append(f"- {t['name']}{age}{': ' + comments if comments else ''}")
        lines += [f"- для всех: {c['text']}" for c in data.get("group_comments") or []]
    if "traveler" in data:
        comments = "; ".join(data.get("comments") or [])
        lines.append(f"Сохранён путешественник: {data['traveler']['name']}{'. ' + comments if comments else ''}")
    if "comment" in data:
        lines.append(f"Сохранено предпочтение: {data['comment']['text']}")
    if "deleted" in data:
        lines.append(f"Удалено: {data['deleted']}")
    for n in data.get("notices") or []:
        lines.append(f"{'Отказ' if n['severity'] == 'error' else 'Внимание'}: {n['message']}")
    if not data and not result.get("ok"):
        lines.append("Операция не выполнена из-за технической ошибки.")
    return "\n".join(lines)


def render_output(output: SubAgentOutput) -> str:
    return "\n\n".join(text for r in output.get("results") or [] if (text := render_result(r)))


def shown_refs(outputs: dict[Domain, SubAgentOutput]) -> str:
    """Ссылки на показанные варианты: по ним следующий ход поймёт «возьми второй отель»."""
    refs = []
    for output in outputs.values():
        for result in output.get("results") or []:
            data = result.get("data") or {}
            refs += [
                f"билет «{t['carrier']} {t['number']} {t['depart_at']}, {t['origin']} → {t['destination']}» id={t['id']}"
                for t in data.get("tickets") or []
            ]
            refs += [f"отель «{h['name']}» id={h['id']}" for h in data.get("hotels") or []]
            refs += [f"отель «{a['hotel']}» id={a['hotel_id']}" for a in data.get("alternatives") or []]
            refs += [f"отель «{o['hotel']['name']}» id={o['hotel']['id']}" for o in data.get("options") or []]
    return "; ".join(dict.fromkeys(refs))
