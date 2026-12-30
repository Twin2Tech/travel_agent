"""Поездки: создание плана, перепланирование под изменения, откат.

План всегда пересчитывается целиком из `TripParams`, поэтому любое изменение
(бюджет, даты, состав, требования) проходит одним и тем же путём, а пользователь
получает разницу «было → стало». При отказе сохранённый план не меняется.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from pydantic import ValidationError
from sqlalchemy import delete as sql_delete
from sqlalchemy import select
from sqlalchemy import update as sql_update
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.db import Traveler, Trip, TripPreview, TripRevision, utcnow
from core_service.schemas import BusinessError, ItemKind, Party, TripParams, notice, rub
from core_service.services import optimizer as opt
from core_service.services import travelers as travelers_service
from core_service.services.catalog import load_candidates, require_city

MAX_NIGHTS = 30
ALTERNATIVES = 2
PREVIEW_TTL = timedelta(hours=2)

_KIND_RU = {"outbound": "билет туда", "return": "билет обратно", "hotel": "отель"}
_PARAM_RU = {
    "origin": "город вылета", "destination": "направление", "date_from": "дата начала", "date_to": "дата окончания",
    "budget": "бюджет", "traveler_ids": "состав группы", "adults": "взрослых", "children": "детей",
    "priority": "приоритет", "flex_days": "гибкость дат", "transport": "транспорт", "direct_only": "только без пересадок",
    "no_night": "без ночных рейсов", "baggage": "багаж включён", "hotel_min_stars": "минимум звёзд",
    "hotel_min_rating": "минимальный рейтинг", "hotel_max_center_km": "до центра, км", "meal": "питание",
    "amenities": "удобства", "preferred_amenities": "желательные удобства", "pinned": "закреплено", "guests": "без профиля",
}
# Новые требования к позиции снимают её прежнее закрепление: иначе они ни на что не повлияют.
_HOTEL_PARAMS = ("hotel_min_stars", "hotel_min_rating", "hotel_max_center_km", "meal", "amenities")
_TICKET_PARAMS = ("transport", "direct_only", "no_night", "baggage")
_ITEM_PARAMS: dict[ItemKind, tuple[str, ...]] = {
    "outbound": _TICKET_PARAMS, "return": _TICKET_PARAMS, "hotel": _HOTEL_PARAMS,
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


def check_revision(trip: Trip, expected: int | None) -> None:
    if expected is not None and trip.revision != expected:
        raise BusinessError(
            "STALE_REVISION", "План уже изменился после того, как вы его видели. Посмотрите актуальную версию и повторите."
        )


async def update(
    db: AsyncSession, user_id: int, trip_id: int | None, patch: dict[str, Any], keep: list[ItemKind], today: date,
    release: list[ItemKind] | None = None, expected_revision: int | None = None,
) -> dict[str, Any]:
    """`keep` закрепляет позиции и для следующих изменений, `release` снимает закрепление."""
    trip = await get(db, user_id, trip_id)
    check_revision(trip, expected_revision)
    old = TripParams.model_validate(trip.params)
    if not patch and not set(release or []) & set(old.pinned):
        return await _pin_only(db, trip, old, keep)
    change = await _prepare(db, user_id, trip, old, patch, keep, today, release)
    return await _apply(db, trip, change.params, change.variants, change.party, change.notices)


async def preview(
    db: AsyncSession, user_id: int, trip_id: int | None, patch: dict[str, Any], keep: list[ItemKind], today: date,
    release: list[ItemKind] | None = None,
) -> dict[str, Any]:
    """Показать, что будет после изменения, не трогая поездку."""
    trip = await get(db, user_id, trip_id)
    old = TripParams.model_validate(trip.params)
    if not patch and not set(release or []) & set(old.pinned):
        raise BusinessError("NOTHING_TO_CHANGE", "Не указано, что изменить в поездке.")
    change = await _prepare(db, user_id, trip, old, patch, keep, today, release)
    params = change.params.model_dump(mode="json")
    options = [opt.variant_view(v, change.params, change.party) for v in opt.distinct_by_hotel(change.variants, 3)]
    await db.execute(sql_delete(TripPreview).where(TripPreview.trip_id == trip.id))
    row = TripPreview(
        user_id=user_id, trip_id=trip.id, base_revision=trip.revision, base_updated_at=_stamp(trip.updated_at),
        params=params, options=options,
    )
    db.add(row)
    await db.flush()
    return {
        "preview": {
            "id": row.id, "trip_id": trip.id, "base_revision": trip.revision,
            "options": [
                {"number": n, "plan": plan, "changes": diff(trip.params, trip.plan, params, plan)}
                for n, plan in enumerate(options, start=1)
            ],
        },
        "notices": change.notices,
    }


async def apply_preview(db: AsyncSession, user_id: int, preview_id: int, option: int, today: date) -> dict[str, Any]:
    """Применить выбранный вариант предпросмотра, если поездка и цена с тех пор не изменились."""
    row = await db.scalar(select(TripPreview).where(TripPreview.id == preview_id, TripPreview.user_id == user_id))
    if row is None:
        raise BusinessError("PREVIEW_NOT_FOUND", "Этот предпросмотр не найден или устарел. Запросите его заново.")
    if not 1 <= option <= len(row.options):
        raise BusinessError("BAD_OPTION", f"В предпросмотре варианты с 1 по {len(row.options)}.")
    trip = await get(db, user_id, row.trip_id)
    if trip.revision != row.base_revision or _stamp(trip.updated_at) != row.base_updated_at:
        raise BusinessError("STALE_REVISION", "План изменился после предпросмотра. Запросите предпросмотр заново.")
    if utcnow() - _aware(row.created_at) > PREVIEW_TTL:
        raise BusinessError("PREVIEW_EXPIRED", "Предпросмотр устарел. Запросите его заново.")
    chosen = row.options[option - 1]
    params = TripParams.model_validate(row.params)
    party, ids = await _party(db, user_id, params)
    if party.model_dump() != chosen["party"] or ids != params.traveler_ids:
        raise BusinessError("PREVIEW_EXPIRED", "Состав группы изменился после предпросмотра. Запросите его заново.")
    locked = {k: ref for k, ref in chosen["refs"].items() if k != "tour" and ref is not None}
    variants = await _variants(db, params, party, today, locked=locked)
    same = [v for v in variants if v.refs() == chosen["refs"] and v.date_from.isoformat() == chosen["date_from"]]
    if not same:
        raise BusinessError("OFFER_GONE", "Выбранный вариант больше недоступен. План не изменён.")
    if same[0].total != chosen["total"]:
        raise BusinessError(
            "PRICE_CHANGED",
            f"Цена варианта изменилась: было {rub(chosen['total'])}, стало {rub(same[0].total)}. План не изменён.",
        )
    await db.delete(row)
    return await _apply(db, trip, params, same[:1], party, [])


@dataclass
class _Change:
    params: TripParams
    party: Party
    variants: list[opt.Variant]
    notices: list[dict[str, str]]


async def _prepare(
    db: AsyncSession, user_id: int, trip: Trip, old: TripParams, patch: dict[str, Any], keep: list[ItemKind],
    today: date, release: list[ItemKind] | None,
) -> _Change:
    notices: list[dict[str, str]] = []
    pinned = [kind for kind in _KIND_RU if kind in keep or (kind in old.pinned and kind not in (release or []))]
    for kind in [k for k in pinned if k not in keep]:
        if any(name in patch and patch[name] != trip.params.get(name) for name in _ITEM_PARAMS[kind]):
            pinned.remove(kind)
            notices.append(notice(
                "warning", "PIN_RELEASED",
                f"Закрепление снято ({_KIND_RU[kind]}): к этой позиции появились новые требования.",
            ))

    merged = trip.params | patch
    if "date_from" in patch and "date_to" not in patch:  # сдвиг начала сохраняет длительность
        merged["date_to"] = patch["date_from"] + timedelta(days=old.nights)
    if "traveler_ids" in patch:
        merged["guests"] = 0
    else:
        if patch.get("adults") or patch.get("children"):
            merged["traveler_ids"] = []  # состав задан числом — профили больше не используются
        else:
            alive = await _existing_ids(db, user_id, old.traveler_ids)
            if len(alive) < len(old.traveler_ids):
                notices.append(notice("warning", "TRAVELER_GONE", "Удалённые из группы путешественники убраны из поездки."))
            merged["traveler_ids"] = alive
    params = make_params(merged, today)
    party, params.traveler_ids = await _party(db, user_id, params)

    if params.traveler_ids:
        # «Нас двое», а профиль завели одному: второй по-прежнему едет, иначе цена молча уменьшится.
        missing = old.adults - party.adults if not old.traveler_ids and not old.children else 0
        if missing > 0:
            params.guests = missing
            party.adults += missing
            notices.append(notice("warning", "GUESTS_KEPT", (
                f"Расчёт по-прежнему на {party.total} чел., профили есть не у всех. Если едет меньше людей, скажите."
            )))
        params.adults = params.children = 0

    locked, lock_notices = _locks(trip.plan, old, params, pinned)
    params.pinned = list(locked)
    notices += lock_notices
    variants = await _feasible(db, params, party, today, locked=locked, current=trip.plan["refs"])
    _check_pin_conflicts(variants[0], params, party, patch, keep, locked)
    return _Change(params, party, variants, notices)


def _check_pin_conflicts(
    variant: opt.Variant, params: TripParams, party: Party, patch: dict[str, Any], keep: list[ItemKind],
    locked: dict[str, int],
) -> None:
    """«Отель оставь и сделай 5 звёзд»: если закреплённая позиция не отвечает новому требованию, отказываем."""
    for kind in keep:
        if kind not in locked or not any(name in patch for name in _ITEM_PARAMS[kind]):
            continue
        if kind == "hotel":
            fits = opt.hotel_ok(variant.hotel, params)
        else:
            ticket = variant.outbound if kind == "outbound" else variant.back
            fits = ticket is None or opt.ticket_ok(ticket, params, party)
        if not fits:
            raise BusinessError(
                "PIN_CONFLICT",
                f"Закреплённая позиция ({_KIND_RU[kind]}) не отвечает новому требованию. План не изменён: "
                "откажитесь от требования или разрешите заменить эту позицию.",
            )


async def _pin_only(db: AsyncSession, trip: Trip, params: TripParams, keep: list[ItemKind]) -> dict[str, Any]:
    """«Отель оставь» без других правок: запоминаем закрепление, план не пересчитываем."""
    if not set(keep) - set(params.pinned):
        raise BusinessError("NOTHING_TO_CHANGE", "Не указано, что изменить в поездке.")
    locked, notices = _locks(trip.plan, params, params, [k for k in _KIND_RU if k in keep or k in params.pinned])
    if list(locked) == params.pinned:
        raise BusinessError("KEEP_IMPOSSIBLE", "Закрепить нечего: билеты входят в пакетный тур и отдельно не выбираются.")
    old_params = trip.params
    await _claim(db, trip)
    db.add(TripRevision(trip_id=trip.id, revision=trip.revision, params=old_params, plan=trip.plan))
    params.pinned = list(locked)
    trip.params = params.model_dump(mode="json")
    trip.revision += 1
    await db.flush()
    return {
        "trip": await view(db, trip), "changes": diff(old_params, trip.plan, trip.params, trip.plan), "notices": notices,
    }


async def replace_item(
    db: AsyncSession, user_id: int, trip_id: int | None, kind: ItemKind, ref_id: int, today: date,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Поставить в план конкретный билет или отель, выбранный пользователем."""
    trip = await get(db, user_id, trip_id)
    check_revision(trip, expected_revision)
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


async def rollback(
    db: AsyncSession, user_id: int, trip_id: int | None, expected_revision: int | None = None
) -> dict[str, Any]:
    """Вернуть план, который был до последнего изменения."""
    trip = await get(db, user_id, trip_id)
    check_revision(trip, expected_revision)
    snapshot = await db.scalar(
        select(TripRevision).where(TripRevision.trip_id == trip.id).order_by(TripRevision.revision.desc()).limit(1)
    )
    if snapshot is None:
        raise BusinessError("NO_PREVIOUS_VERSION", "У этой поездки ещё нет предыдущих версий.")
    before_params, before_plan = trip.params, trip.plan
    await _claim(db, trip)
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
    guests = trip.params.get("guests")
    return {
        "id": trip.id, "title": trip.title, "revision": trip.revision,
        "travelers": [
            *await travelers_service.names(db, trip.params["traveler_ids"]),
            *([f"ещё {guests} без профиля"] if guests else []),
        ],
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
    party, ids = await travelers_service.resolve_party(
        db, user_id, traveler_ids=params.traveler_ids, adults=params.adults, children=params.children,
        on=params.date_from,
    )
    if params.traveler_ids:
        party.adults += params.guests
    else:
        params.guests = 0
    return party, ids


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
        message = (
            f"Под эти условия нет ни одного варианта с билетами и отелем на {params.date_from:%d.%m.%Y} — "
            f"{params.date_to:%d.%m.%Y}."
        )
    if suggestions:
        message += " Что поможет: " + "; ".join(f"{s['change']} — от {rub(s['total'])}" for s in suggestions) + "."
    raise BusinessError(code, message, cheapest_total=cheapest, suggestions=suggestions)


async def _suggest(
    db: AsyncSession, params: TripParams, party: Party, today: date, locked: dict[str, int] | None
) -> list[dict[str, Any]]:
    found = []
    if locked:
        fitting = _within_budget(await _variants(db, params, party, today), params)
        if fitting:
            names = ", ".join(_KIND_RU[kind] for kind in locked)
            found.append({"change": f"не закреплять: {names}", "total": min(v.total for v in fitting)})
    for label, patch in _RELAXATIONS:
        relaxed = params.model_copy(update=patch)
        if relaxed == params:
            continue
        fitting = _within_budget(await _variants(db, relaxed, party, today, locked), relaxed)
        if fitting:
            best = min(fitting, key=lambda v: v.total)
            if "flex_days" in patch:
                label = f"сдвинуть даты на {best.date_from:%d.%m.%Y} — {best.date_to:%d.%m.%Y}"
            found.append({"change": label, "total": best.total})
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
    await _claim(db, trip)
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


async def _claim(db: AsyncSession, trip: Trip) -> None:
    """Занять ревизию: параллельная правка той же версии получит отказ, а не затрёт изменения."""
    seen = trip.updated_at
    now = utcnow()
    result = await db.execute(
        sql_update(Trip).where(Trip.id == trip.id, Trip.revision == trip.revision, Trip.updated_at == seen)
        .values(updated_at=now).execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        raise BusinessError("STALE_REVISION", "План изменился одновременно с этой правкой. Повторите изменение.")
    trip.updated_at = now


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _stamp(value: datetime) -> str:
    return _aware(value).astimezone(UTC).isoformat()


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
            for k, v in new_params.items() if old_params.get(k, v) != v
        ],
        "items": items,
        "total_before": old_plan["total"], "total_after": new_plan["total"],
        "total_difference": new_plan["total"] - old_plan["total"],
    }


def _ticket_label(ticket: dict[str, Any] | None) -> str | None:
    return f"{ticket['carrier']} {ticket['number']}, {ticket['depart_at']}" if ticket else None


def _title(params: TripParams) -> str:
    return f"{params.origin} → {params.destination}, {params.date_from:%d.%m}–{params.date_to:%d.%m.%Y}"
