"""Поездки: создание плана, перепланирование под изменения, откат.

План всегда пересчитывается целиком из `TripParams`, поэтому любое изменение
(бюджет, даты, состав, требования) проходит одним и тем же путём, а пользователь
получает разницу «было → стало». При отказе сохранённый план не меняется.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.db import Traveler, Trip, TripRevision
from core_service.schemas import BusinessError, ItemKind, Party, TripParams, notice, rub
from core_service.services import optimizer as opt
from core_service.services import travelers as travelers_service
from core_service.services.catalog import load_candidates, require_city

MAX_NIGHTS = 30
ALTERNATIVES = 2

_KIND_RU = {"outbound": "билет туда", "return": "билет обратно", "hotel": "отель"}
_PARAM_RU = {
    "origin": "город вылета", "destination": "направление", "date_from": "дата начала", "date_to": "дата окончания",
    "budget": "бюджет", "traveler_ids": "состав группы", "adults": "взрослых", "children": "детей",
    "priority": "приоритет", "flex_days": "гибкость дат", "transport": "транспорт", "direct_only": "только без пересадок",
    "no_night": "без ночных рейсов", "baggage": "багаж включён", "hotel_min_stars": "минимум звёзд",
    "hotel_min_rating": "минимальный рейтинг", "hotel_max_center_km": "до центра, км", "meal": "питание",
    "amenities": "удобства",
}
# Что можно ослабить, если под ограничения ничего не нашлось.
_RELAXATIONS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("сдвинуть даты в пределах 3 дней", {"flex_days": 3}),
    ("разрешить пересадки", {"direct_only": False}),
    ("разрешить ночные рейсы", {"no_night": False}),
    ("разрешить любой транспорт", {"transport": "any"}),
    ("искать билеты без багажа", {"baggage": False}),
    ("снизить требования к классу и расположению отеля",
     {"hotel_min_stars": 0, "hotel_min_rating": 0, "hotel_max_center_km": 0}),
    ("отказаться от обязательного питания", {"meal": "none"}),
    ("отказаться от обязательных удобств отеля", {"amenities": []}),
)


async def options(db: AsyncSession, user_id: int, raw: dict[str, Any], today: date) -> dict[str, Any]:
    """Лучшие варианты без сохранения."""
    params = make_params(raw, today)
    party, params.traveler_ids = await _party(db, user_id, params)
    variants = await _feasible(db, params, party, today)
    return {"options": [opt.variant_view(v, params, party) for v in opt.distinct_by_hotel(variants, 3)]}


async def create(db: AsyncSession, user_id: int, raw: dict[str, Any], today: date) -> dict[str, Any]:
    params = make_params(raw, today)
    party, params.traveler_ids = await _party(db, user_id, params)
    notices = []
    if not params.traveler_ids and not params.adults:
        notices.append(notice("warning", "PARTY_ASSUMED", "Состав группы не задан, расчёт сделан на одного взрослого."))
    variants = await _feasible(db, params, party, today)
    trip = Trip(
        user_id=user_id, title=_title(params), params=params.model_dump(mode="json"),
        plan=opt.variant_view(variants[0], params, party),
    )
    db.add(trip)
    await db.flush()
    return {
        "trip": await view(db, trip), "alternatives": _alternatives(variants, params, party), "notices": notices,
    }


async def update(
    db: AsyncSession, user_id: int, trip_id: int | None, patch: dict[str, Any], keep: list[ItemKind], today: date
) -> dict[str, Any]:
    trip = await get(db, user_id, trip_id)
    if not patch:
        raise BusinessError("NOTHING_TO_CHANGE", (
            "Не указано, что изменить в поездке: keep только закрепляет позиции. "
            "Чтобы удешевить остальное, нужен ещё priority=cheap."
            if keep else "Не указано, что изменить в поездке."
        ))
    old = TripParams.model_validate(trip.params)
    notices: list[dict[str, str]] = []

    merged = trip.params | patch
    if "date_from" in patch and "date_to" not in patch:  # сдвиг начала сохраняет длительность
        merged["date_to"] = patch["date_from"] + timedelta(days=old.nights)
    if "traveler_ids" not in patch:
        if patch.get("adults") or patch.get("children"):
            merged["traveler_ids"] = []  # состав задан числом — профили больше не используются
        else:
            alive = await _existing_ids(db, user_id, old.traveler_ids)
            if len(alive) < len(old.traveler_ids):
                notices.append(notice("warning", "TRAVELER_GONE", "Удалённые из группы путешественники убраны из поездки."))
            merged["traveler_ids"] = alive
    params = make_params(merged, today)
    party, params.traveler_ids = await _party(db, user_id, params)

    locked, lock_notices = _locks(trip.plan, old, params, keep)
    notices += lock_notices
    variants = await _feasible(db, params, party, today, locked=locked, current=trip.plan["refs"])
    return await _apply(db, trip, params, variants, party, notices)


async def replace_item(
    db: AsyncSession, user_id: int, trip_id: int | None, kind: ItemKind, ref_id: int, today: date
) -> dict[str, Any]:
    """Поставить в план конкретный билет или отель, выбранный пользователем."""
    trip = await get(db, user_id, trip_id)
    params = TripParams.model_validate(trip.params)
    params.traveler_ids = await _existing_ids(db, user_id, params.traveler_ids)
    party, params.traveler_ids = await _party(db, user_id, params)
    locked = {k: ref for k, ref in trip.plan["refs"].items() if k != "tour" and ref is not None}
    locked[kind] = ref_id
    variants = await _variants(db, params, party, today, locked=locked, current=trip.plan["refs"])
    if not variants:
        raise BusinessError(
            "ITEM_NOT_SUITABLE",
            f"Не получилось поставить этот вариант ({_KIND_RU[kind]}): он не подходит по маршруту, датам поездки "
            "или вместимости. План не изменён.",
        )
    notices = []
    over = variants[0].total - params.budget if params.budget is not None else 0
    if over > 0:
        notices.append(notice("warning", "BUDGET_EXCEEDED", f"С этим вариантом план выходит за бюджет на {rub(over)}."))
    return await _apply(db, trip, params, variants, party, notices)


async def rollback(db: AsyncSession, user_id: int, trip_id: int | None) -> dict[str, Any]:
    """Вернуть план, который был до последнего изменения."""
    trip = await get(db, user_id, trip_id)
    snapshot = await db.scalar(
        select(TripRevision).where(TripRevision.trip_id == trip.id).order_by(TripRevision.revision.desc()).limit(1)
    )
    if snapshot is None:
        raise BusinessError("NO_PREVIOUS_VERSION", "У этой поездки ещё нет предыдущих версий.")
    before_params, before_plan = trip.params, trip.plan
    trip.params, trip.plan, trip.revision = snapshot.params, snapshot.plan, snapshot.revision
    trip.title = _title(TripParams.model_validate(trip.params))
    # Снимок израсходован: повторный откат уходит ещё на шаг назад, а не прыгает туда-обратно.
    await db.delete(snapshot)
    await db.flush()
    return {
        "trip": await view(db, trip), "changes": diff(before_params, before_plan, trip.params, trip.plan), "notices": [],
    }


async def get(db: AsyncSession, user_id: int, trip_id: int | None) -> Trip:
    query = select(Trip).where(Trip.user_id == user_id)
    query = query.where(Trip.id == trip_id) if trip_id else query.order_by(Trip.updated_at.desc(), Trip.id.desc())
    trip = await db.scalar(query.limit(1))
    if trip is None:
        raise BusinessError(
            "TRIP_NOT_FOUND", f"Поездка с id {trip_id} не найдена." if trip_id else "Сохранённых поездок пока нет."
        )
    return trip


async def list_trips(db: AsyncSession, user_id: int) -> list[dict[str, Any]]:
    trips = await db.scalars(select(Trip).where(Trip.user_id == user_id).order_by(Trip.updated_at.desc()).limit(20))
    return [
        {"id": t.id, "title": t.title, "date_from": t.plan["date_from"], "date_to": t.plan["date_to"],
         "total": t.plan["total"], "revision": t.revision}
        for t in trips
    ]


async def delete(db: AsyncSession, user_id: int, trip_id: int) -> str:
    trip = await get(db, user_id, trip_id)
    await db.delete(trip)
    return trip.title


async def view(db: AsyncSession, trip: Trip) -> dict[str, Any]:
    return {
        "id": trip.id, "title": trip.title, "revision": trip.revision,
        "travelers": await travelers_service.names(db, trip.params["traveler_ids"]),
        "params": trip.params, "plan": trip.plan,
    }


# --- Внутреннее -----------------------------------------------------------------


def make_params(raw: dict[str, Any], today: date) -> TripParams:
    try:
        params = TripParams.model_validate(raw)
    except ValidationError as exc:
        fields = ", ".join(str(e["loc"][0]) for e in exc.errors())
        raise BusinessError("BAD_PARAMS", f"Некорректные параметры поездки: {fields}.") from exc
    params.origin = require_city(params.origin)
    params.destination = require_city(params.destination)
    if params.origin == params.destination:
        raise BusinessError("SAME_CITY", "Город отправления и направление совпадают.")
    if params.date_from < today:
        raise BusinessError("DATE_IN_PAST", "Дата начала поездки уже прошла.")
    if not 1 <= params.nights <= MAX_NIGHTS:
        raise BusinessError("BAD_DURATION", f"Поездка должна длиться от 1 до {MAX_NIGHTS} ночей.")
    if params.budget is not None and params.budget <= 0:
        raise BusinessError("BAD_BUDGET", "Бюджет должен быть больше нуля.")
    if not 0 <= params.flex_days <= 3:
        raise BusinessError("BAD_FLEX", "Даты можно сдвигать не больше чем на 3 дня.")
    if params.adults < 0 or params.children < 0 or params.adults + params.children > travelers_service.MAX_TRAVELERS:
        raise BusinessError("BAD_PARTY", "Некорректный состав группы.")
    return params


async def _party(db: AsyncSession, user_id: int, params: TripParams) -> tuple[Party, list[int]]:
    return await travelers_service.resolve_party(
        db, user_id, traveler_ids=params.traveler_ids, adults=params.adults, children=params.children,
        on=params.date_from,
    )


async def _existing_ids(db: AsyncSession, user_id: int, ids: list[int]) -> list[int]:
    return list(await db.scalars(
        select(Traveler.id).where(Traveler.user_id == user_id, Traveler.id.in_(ids)).order_by(Traveler.id)
    ))


async def _variants(
    db: AsyncSession, params: TripParams, party: Party, today: date,
    locked: dict[str, int] | None = None, current: dict[str, int | None] | None = None,
) -> list[opt.Variant]:
    tickets, hotels, packages = await load_candidates(db, params, today)
    return opt.build_variants(
        params=params, party=party, tickets=tickets, hotels=hotels, packages=packages, locked=locked, current=current
    )


async def _feasible(
    db: AsyncSession, params: TripParams, party: Party, today: date,
    locked: dict[str, int] | None = None, current: dict[str, int | None] | None = None,
) -> list[opt.Variant]:
    """Варианты в рамках бюджета либо отказ с конкретными подсказками, что ослабить."""
    variants = await _variants(db, params, party, today, locked, current)
    fitting = _within_budget(variants, params)
    if fitting:
        return fitting

    suggestions = await _suggest(db, params, party, today, locked)
    if variants:
        cheapest = min(v.total for v in variants)
        code = "BUDGET_EXCEEDED"
        message = (
            f"В бюджет {rub(params.budget or 0)} не укладывается ни один вариант: "
            f"самый дешёвый под эти условия стоит {rub(cheapest)}."
        )
    else:
        cheapest, code = None, "NO_OPTIONS"
        message = "Под эти условия нет ни одного варианта с билетами и отелем на эти даты."
    if suggestions:
        message += " Что поможет: " + "; ".join(f"{s['change']} — от {rub(s['total'])}" for s in suggestions) + "."
    if locked:
        message += " Можно также не закреплять текущие позиции плана."
    raise BusinessError(code, message, cheapest_total=cheapest, suggestions=suggestions)


async def _suggest(
    db: AsyncSession, params: TripParams, party: Party, today: date, locked: dict[str, int] | None
) -> list[dict[str, Any]]:
    found = []
    for label, patch in _RELAXATIONS:
        relaxed = params.model_copy(update=patch)
        if relaxed == params:
            continue
        fitting = _within_budget(await _variants(db, relaxed, party, today, locked), relaxed)
        if fitting:
            found.append({"change": label, "total": min(v.total for v in fitting)})
    return sorted(found, key=lambda s: s["total"])[:3]


def _within_budget(variants: list[opt.Variant], params: TripParams) -> list[opt.Variant]:
    return [v for v in variants if params.budget is None or v.total <= params.budget]


def _locks(
    plan: dict[str, Any], old: TripParams, new: TripParams, keep: list[ItemKind]
) -> tuple[dict[str, int], list[dict[str, str]]]:
    route_same = (old.origin, old.destination) == (new.origin, new.destination)
    dates_same = (old.date_from, old.date_to) == (new.date_from, new.date_to)
    locked, notices = {}, []
    for kind in keep:
        ref = plan["refs"].get(kind)
        possible = old.destination == new.destination if kind == "hotel" else route_same and dates_same
        if ref is not None and possible:
            locked[kind] = ref
        else:
            notices.append(notice(
                "warning", "KEEP_IMPOSSIBLE", f"Сохранить {_KIND_RU[kind]} нельзя: изменились маршрут, даты или тип плана."
            ))
    return locked, notices


async def _apply(
    db: AsyncSession, trip: Trip, params: TripParams, variants: list[opt.Variant], party: Party,
    notices: list[dict[str, str]],
) -> dict[str, Any]:
    old_params, old_plan = trip.params, trip.plan
    db.add(TripRevision(trip_id=trip.id, revision=trip.revision, params=old_params, plan=old_plan))
    trip.params = params.model_dump(mode="json")
    trip.plan = opt.variant_view(variants[0], params, party)
    trip.title = _title(params)
    trip.revision += 1
    await db.flush()
    return {
        "trip": await view(db, trip),
        "changes": diff(old_params, old_plan, trip.params, trip.plan),
        "alternatives": _alternatives(variants, params, party),
        "notices": notices,
    }


def _alternatives(variants: list[opt.Variant], params: TripParams, party: Party) -> list[dict[str, Any]]:
    return [
        {
            "type": "package" if v.tour else "custom", "hotel_id": v.hotel.id, "hotel": v.hotel.name,
            "stars": v.hotel.stars, "rating": v.hotel.rating, "date_from": v.date_from.isoformat(),
            "date_to": v.date_to.isoformat(), "total": v.total, "difference": v.total - variants[0].total,
        }
        for v in opt.distinct_by_hotel(variants, ALTERNATIVES + 1)[1:]
    ]


def diff(
    old_params: dict[str, Any], old_plan: dict[str, Any], new_params: dict[str, Any], new_plan: dict[str, Any]
) -> dict[str, Any]:
    """Человекочитаемая разница двух версий плана."""
    items = [
        {"what": label, "before": before, "after": after}
        for label, pick in (
            ("билет туда", lambda p: _ticket_label(p.get("outbound"))),
            ("билет обратно", lambda p: _ticket_label(p.get("return"))),
            ("отель", lambda p: p["hotel"]["name"]),
            ("тип", lambda p: "пакетный тур" if p["type"] == "package" else "билеты и отель отдельно"),
            ("даты", lambda p: f"{p['date_from']} — {p['date_to']}"),
        )
        if (before := pick(old_plan)) != (after := pick(new_plan))
    ]
    return {
        "params": [
            {"what": _PARAM_RU[k], "before": old_params.get(k), "after": v}
            for k, v in new_params.items() if old_params.get(k) != v
        ],
        "items": items,
        "total_before": old_plan["total"], "total_after": new_plan["total"],
        "total_difference": new_plan["total"] - old_plan["total"],
    }


def _ticket_label(ticket: dict[str, Any] | None) -> str | None:
    return f"{ticket['carrier']} {ticket['number']}, {ticket['depart_at']}" if ticket else None


def _title(params: TripParams) -> str:
    return f"{params.origin} → {params.destination}, {params.date_from:%d.%m}–{params.date_to:%d.%m.%Y}"
