"""Поиск билетов, отелей и туров с ценами на всю группу."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.cities import CITIES, normalize_city
from core_service.db import Hotel, Ticket, Tour
from core_service.schemas import MEAL_RU, BusinessError, Party, TripParams
from core_service.services import optimizer as opt

SEARCH_LIMIT = 6


def require_city(raw: str) -> str:
    city = normalize_city(raw)
    if city is None:
        raise BusinessError(
            "CITY_NOT_FOUND", f"Города «{raw}» нет в каталоге. Доступны: {', '.join(CITIES)}."
        )
    return city


def day_range(start: date, end: date) -> tuple[datetime, datetime]:
    return datetime.combine(start, time.min), datetime.combine(end + timedelta(days=1), time.min)


async def tickets_between(db: AsyncSession, a: str, b: str, start: date, end: date) -> list[Ticket]:
    lo, hi = day_range(start, end)
    return list(await db.scalars(
        select(Ticket).where(
            Ticket.origin == a, Ticket.destination == b, Ticket.depart_at >= lo, Ticket.depart_at < hi
        ).order_by(Ticket.depart_at)
    ))


async def search_tickets(
    db: AsyncSession, *, origin: str, destination: str, day: date, params: TripParams, party: Party,
    max_price: int, sort: str, today: date,
) -> dict[str, Any]:
    start = max(today, day - timedelta(days=params.flex_days))
    rows = await tickets_between(db, origin, destination, start, day + timedelta(days=params.flex_days))
    found = [t for t in rows if opt.ticket_ok(t, params, party)]
    if max_price:
        found = [t for t in found if opt.ticket_total(t, party) <= max_price]
    keys = {
        "price": lambda t: opt.ticket_total(t, party),
        "duration": lambda t: t.duration_min,
        "depart": lambda t: t.depart_at,
    }
    found.sort(key=keys[sort])
    return {
        "found": len(found), "party": party.model_dump(),
        "tickets": [opt.ticket_view(t, party) for t in found[:SEARCH_LIMIT]],
    }


async def search_hotels(
    db: AsyncSession, *, city: str, nights: int, params: TripParams, party: Party, max_total: int, sort: str,
) -> dict[str, Any]:
    rows = await db.scalars(select(Hotel).where(Hotel.city == city))
    found = [
        h for h in rows
        if opt.hotel_ok(h, params) and h.rooms_left >= opt.rooms_needed(h, party)
        and (not max_total or opt.hotel_total(h, party, nights) <= max_total)
    ]
    keys = {
        "price": lambda h: opt.hotel_total(h, party, nights),
        "rating": lambda h: -h.rating,
        "center": lambda h: h.center_km,
    }
    found.sort(key=keys[sort])
    return {
        "found": len(found), "party": party.model_dump(),
        "hotels": [opt.hotel_view(h, party, nights) for h in found[:SEARCH_LIMIT]],
    }


async def search_tours(
    db: AsyncSession, *, kind: str, destination: str | None, origin: str | None, start: date | None,
    end: date | None, nights: int, max_total: int, party: Party, today: date,
) -> dict[str, Any]:
    query = select(Tour, Hotel).outerjoin(Hotel, Tour.hotel_id == Hotel.id).where(
        Tour.kind == kind, Tour.seats_left >= party.seats
    )
    if destination:
        query = query.where(Tour.destination == destination)
    if kind == "package":
        query = query.where(Tour.start_date >= max(start or today, today))
        if end:
            query = query.where(Tour.start_date <= end)
        if origin:
            query = query.where(Tour.origin == origin)
        if nights:
            query = query.where(Tour.nights == nights)
    rows = (await db.execute(query)).all()
    priced = sorted(((opt.tour_total(t, party), t, h) for t, h in rows), key=lambda row: (row[0], row[1].id))
    if max_total:
        priced = [row for row in priced if row[0] <= max_total]
    tours = []
    for total, tour, hotel in priced[:SEARCH_LIMIT]:
        view: dict[str, Any] = {
            "id": tour.id, "kind": tour.kind, "title": tour.title, "destination": tour.destination,
            "price_adult": tour.price_adult, "price_child": tour.price_child, "price_total": total,
        }
        if tour.kind == "package":
            view |= {
                "origin": tour.origin, "start_date": tour.start_date.isoformat(), "nights": tour.nights,
                "night_flight": tour.night_flight, "hotel": hotel.name, "stars": hotel.stars,
                "rating": hotel.rating, "meal": MEAL_RU[hotel.meal], "amenities": list(hotel.amenities),
            }
        tours.append(view)
    return {"found": len(priced), "party": party.model_dump(), "tours": tours}


async def load_candidates(
    db: AsyncSession, params: TripParams, today: date
) -> tuple[list[Ticket], list[Hotel], list[Tour]]:
    """Сырьё для оптимизатора с запасом на гибкие даты."""
    flex = timedelta(days=params.flex_days)
    first = max(today, params.date_from - flex)
    out = await tickets_between(db, params.origin, params.destination, first, params.date_from + flex)
    back = await tickets_between(db, params.destination, params.origin, params.date_to - flex, params.date_to + flex)
    hotels = list(await db.scalars(select(Hotel).where(Hotel.city == params.destination)))
    packages = list(await db.scalars(select(Tour).where(
        Tour.kind == "package", Tour.origin == params.origin, Tour.destination == params.destination,
        Tour.nights == params.nights, Tour.start_date >= first, Tour.start_date <= params.date_from + flex,
    )))
    return out + back, hotels, packages
