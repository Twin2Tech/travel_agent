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


_MEAL_RU = {"none": "без питания", "breakfast": "завтрак", "half_board": "полупансион", "all_inclusive": "всё включено"}
_STATUS_RU = {"synthetic": "демо-цена", "found": "цена из поиска, не перепроверена", "rechecked": "цена перепроверена"}


def _offer(o: dict[str, Any]) -> str:
    rating = f", рейтинг {o['rating']}" if o.get("rating") else ""
    meal = _MEAL_RU.get(o.get("meal") or "", "питание неизвестно")
    parts = [
        f"{o['hotel']}, {o['stars']}★{rating}, {meal}; {o['origin']} → {o['destination']}, "
        f"вылет {ru_date(o['start_date'])}, "
        f"ночей: {o['nights']} — {rub(o['total'])} за группу ({_STATUS_RU[o['price_status']]})"
    ]
    if o.get("operator"):
        parts.append(f"туроператор {o['operator']}")
    if o.get("included"):
        parts.append("включено: " + ", ".join(o["included"]))
    for s in o.get("surcharges") or []:
        parts.append(f"доплата {s['name']}: {rub(s['amount'])}" if s.get("amount") is not None
                     else f"доплата {s['name']} не учтена в итоге")
    unknown = [k for k, v in (o.get("checks") or {}).items() if v == "unknown"]
    failed = [k for k, v in (o.get("checks") or {}).items() if v == "fail"]
    if unknown:
        parts.append("не проверено: " + ", ".join(unknown))
    if failed:
        parts.append("не соответствует: " + ", ".join(failed))
    if o.get("link"):
        parts.append(f"ссылка: {o['link']}")
    return "; ".join(parts)


def _research(data: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if w := data.get("weather"):
        lines.append(f"Погода, {w['city']}: днём около {w['day_c']} °C, ночью около {w['night_c']} °C, "
                     f"дней с осадками {w['rainy_days']} из {w['days']}. {w['note']}")
    if g := data.get("guide"):
        lines.append(f"Путеводитель, {g['city']}: {g['text'][:600]}")
    if c := data.get("currency"):
        lines.append(f"Курс на {c['date']}: за 1 {c['code']} в рублях {c['rub_per_unit']}")
    if "places" in data:
        lines += [f"- {p['name']}, {p['address']} {p['url']}" for p in data["places"]] or ["Мест не найдено."]
    if "web_results" in data:
        lines += [f"- {r['title']}: {r['snippet']} {r['url']}" for r in data["web_results"]] or ["Поиск ничего не дал."]
    if lines and (src := data.get("source")) and isinstance(src, dict):
        lines.append(f"Источник: {src['name']} {src['url']}".rstrip() + f", проверено {src['checked_at'][:10]}")
    return lines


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
    if preview := data.get("preview"):
        lines.append("Предпросмотр. Сохранённый план не изменён.")
        for option in preview["options"]:
            lines.append(f"Вариант {option['number']}. {render_plan(option['plan'])}")
            lines += _changes(option["changes"])
    if "offers" in data:
        lines += [f"{i}. {_offer(o)}" for i, o in enumerate(data["offers"], start=1)] or ["Подходящих туров не найдено."]
    if offer := data.get("offer"):
        lines.append(f"Перепроверенный тур: {_offer(offer)}")
        lines += [f"- {c}" for c in data.get("offer_changes") or []] or ["Цена и условия не изменились."]
    if "price_hints" in data:
        lines.append(f"Ориентировочные цены {data['route']} ({data['source']}):")
        lines += [f"- {ru_date(h['date'])}: около {rub(h['price'])}, {h['airline']}" for h in data["price_hints"]] or [
            "Данных за этот месяц нет."
        ]
    lines += _research(data)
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
            if preview := data.get("preview"):
                refs += [f"предпросмотр preview_id={preview['id']} вариант {o['number']} «{o['plan']['hotel']['name']}»"
                         for o in preview["options"]]
            refs += [f"тур {i} «{o['hotel']}» offer_id={o['id']}" for i, o in enumerate(data.get("offers") or [], start=1)]
    return "; ".join(dict.fromkeys(refs))
