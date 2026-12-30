"""Подбор оптимальной связки «билеты + отель» или пакетного тура.

Чистый детерминированный код без БД и LLM: модель переводит пожелания в параметры,
а перебор вариантов, расчёт сумм и выбор лучшего — здесь.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from core_service.db import Hotel, Ticket, Tour
from core_service.schemas import MEAL_LEVEL, MEAL_RU, Party, TripParams

CHILD_TICKET_FACTOR = 0.75
INFANT_TICKET_FACTOR = 0.1
NIGHT_HOURS = range(0, 6)
# Лёгкое предпочтение уже выбранных позиций: мелкая правка не должна перетряхивать весь план.
STABILITY_BONUS = 0.03
SOFT_BONUS = 0.08

_PRICE_WEIGHT = {"cheap": 0.85, "balanced": 0.5, "comfort": 0.15}


@dataclass
class Variant:
    outbound: Ticket | None
    back: Ticket | None
    hotel: Hotel
    tour: Tour | None
    date_from: Any
    date_to: Any
    total: int
    quality: float
    score: float = 0.0
    items: list[dict[str, Any]] = field(default_factory=list)

    def refs(self) -> dict[str, int | None]:
        return {
            "outbound": self.outbound.id if self.outbound else None,
            "return": self.back.id if self.back else None,
            "hotel": self.hotel.id,
            "tour": self.tour.id if self.tour else None,
        }


def ticket_total(ticket: Ticket, party: Party) -> int:
    return round(
        ticket.price * (party.adults + party.children * CHILD_TICKET_FACTOR + party.infants * INFANT_TICKET_FACTOR)
    )


def rooms_needed(hotel: Hotel, party: Party) -> int:
    # Младенцы спят в кроватке и места в номере не занимают.
    return max(1, math.ceil(party.seats / hotel.room_capacity))


def hotel_total(hotel: Hotel, party: Party, nights: int) -> int:
    return hotel.price_per_night * nights * rooms_needed(hotel, party)


def tour_total(tour: Tour, party: Party) -> int:
    return tour.price_adult * party.adults + tour.price_child * party.children


def check_in_date(outbound: Ticket) -> date:
    """День заселения. При прибытии среди ночи номер нужен сразу, поэтому оплачиваются сутки с предыдущего дня."""
    arrive = outbound.arrive_at
    return arrive.date() - timedelta(days=arrive.hour in NIGHT_HOURS)


def stay_nights(outbound: Ticket, back: Ticket) -> int:
    return (back.depart_at.date() - check_in_date(outbound)).days


def is_night(ticket: Ticket) -> bool:
    """Отправление или прибытие с 00:00 до 06:00, а для самолёта — и весь перелёт через ночь.

    Поезд, который просто едет ночью, ночным не считается: в нём спят.
    """
    if ticket.depart_at.hour in NIGHT_HOURS or ticket.arrive_at.hour in NIGHT_HOURS:
        return True
    return ticket.transport == "avia" and ticket.arrive_at.date() > ticket.depart_at.date()


def ticket_ok(ticket: Ticket, params: TripParams, party: Party) -> bool:
    return (
        ticket.seats_left >= party.seats
        and params.transport in ("any", ticket.transport)
        and not (params.direct_only and ticket.transfers)
        and not (params.no_night and is_night(ticket))
        and (ticket.baggage or not params.baggage)
    )


def hotel_ok(hotel: Hotel, params: TripParams) -> bool:
    return (
        hotel.stars >= params.hotel_min_stars
        and hotel.rating >= params.hotel_min_rating
        and (not params.hotel_max_center_km or hotel.center_km <= params.hotel_max_center_km)
        and MEAL_LEVEL[hotel.meal] >= MEAL_LEVEL[params.meal]
        and set(params.amenities) <= set(hotel.amenities)
    )


def ticket_quality(t: Ticket) -> float:
    return (
        0.3 * (t.transfers == 0)
        + 0.15 * (not is_night(t))
        + 0.1 * t.baggage
        + 0.45 * (1 - min(t.duration_min / 960, 1))
    )


def hotel_quality(h: Hotel) -> float:
    return 0.5 * h.stars / 5 + 0.5 * h.rating / 10


def build_variants(
    *,
    params: TripParams,
    party: Party,
    tickets: Iterable[Ticket],
    hotels: Iterable[Hotel],
    packages: Iterable[Tour],
    locked: dict[str, int] | None = None,
    current: dict[str, int | None] | None = None,
) -> list[Variant]:
    """Все допустимые варианты, лучший первым. Бюджет здесь не отсекает — это делает вызывающий.

    `locked` — позиции, которые обязаны остаться (фильтры параметров на них не действуют,
    но вместимость проверяется); `current` — refs текущего плана для бонуса стабильности.
    """
    locked = locked or {}
    locked_tickets = {locked.get("outbound"), locked.get("return")}
    tickets = [
        t for t in tickets
        if t.seats_left >= party.seats and (t.id in locked_tickets or ticket_ok(t, params, party))
    ]
    hotels = {
        h.id: h for h in hotels
        if (h.id == locked["hotel"] if "hotel" in locked else hotel_ok(h, params))
    }
    variants: list[Variant] = []

    for shift in range(-params.flex_days, params.flex_days + 1):
        start, end = params.date_from + timedelta(days=shift), params.date_to + timedelta(days=shift)
        nights = params.nights
        out = _leg(tickets, params.origin, params.destination, start, locked.get("outbound"))
        back = _leg(tickets, params.destination, params.origin, end, locked.get("return"))
        rooms_ok = [h for h in hotels.values() if h.rooms_left >= rooms_needed(h, party)]
        for o in out:
            for b in back:
                # Отель нужен с прибытия: ночь в поезде или самолёте не оплачиваем.
                hotel_nights = stay_nights(o, b)
                if hotel_nights < 1:
                    continue
                tickets_sum = ticket_total(o, party) + ticket_total(b, party)
                tickets_q = (ticket_quality(o) + ticket_quality(b)) / 2
                for h in rooms_ok:
                    variants.append(Variant(
                        o, b, h, None, start, end,
                        total=tickets_sum + hotel_total(h, party, hotel_nights),
                        quality=0.45 * tickets_q + 0.55 * hotel_quality(h),
                    ))
        # В пакете рейсы заранее не выбрать, поэтому при закреплённых билетах,
        # поезде или обязательном багаже пакеты не предлагаем.
        if locked.keys() & {"outbound", "return"} or params.transport == "train" or params.baggage:
            continue
        for tour in packages:
            hotel = hotels.get(tour.hotel_id)
            if (
                hotel is None or tour.start_date != start or tour.nights != nights
                or tour.origin != params.origin or tour.destination != params.destination
                or tour.seats_left < party.seats or (params.no_night and tour.night_flight)
            ):
                continue
            flights_q = 0.8 - 0.2 * tour.night_flight
            variants.append(Variant(
                None, None, hotel, tour, start, end, total=tour_total(tour, party),
                quality=0.45 * flights_q + 0.55 * hotel_quality(hotel),
            ))

    _score(variants, params, current or {})
    return sorted(variants, key=lambda v: (-v.score, v.total))


def _leg(tickets: list[Ticket], origin: str, dest: str, day: Any, locked_id: int | None) -> list[Ticket]:
    return [
        t for t in tickets
        if t.origin == origin and t.destination == dest and t.depart_at.date() == day
        and (locked_id is None or t.id == locked_id)
    ]


def _score(variants: list[Variant], params: TripParams, current: dict[str, int | None]) -> None:
    if not variants:
        return
    price_scale = max(v.total for v in variants) or 1
    weight = _PRICE_WEIGHT[params.priority]
    for v in variants:
        kept = sum(1 for kind, ref in v.refs().items() if ref is not None and current.get(kind) == ref)
        v.score = weight * (1 - v.total / price_scale) + (1 - weight) * v.quality + STABILITY_BONUS * kept
        if params.preferred_amenities:
            met = len(set(params.preferred_amenities) & set(v.hotel.amenities))
            v.score += SOFT_BONUS * met / len(params.preferred_amenities)


def distinct_by_hotel(variants: list[Variant], limit: int) -> list[Variant]:
    """Альтернативы с разными отелями: три одинаковых варианта с разным рейсом — не выбор."""
    seen: set[int] = set()
    result = []
    for v in variants:
        if v.hotel.id not in seen:
            seen.add(v.hotel.id)
            result.append(v)
        if len(result) == limit:
            break
    return result


# --- Представление -------------------------------------------------------------


def ticket_view(t: Ticket, party: Party) -> dict[str, Any]:
    return {
        "id": t.id,
        "transport": "поезд" if t.transport == "train" else "самолёт",
        "carrier": t.carrier, "number": t.number, "origin": t.origin, "destination": t.destination,
        "depart_at": t.depart_at.strftime("%d.%m.%Y %H:%M"), "arrive_at": t.arrive_at.strftime("%d.%m.%Y %H:%M"),
        "duration": f"{t.duration_min // 60} ч {t.duration_min % 60} мин", "transfers": t.transfers,
        "night": is_night(t), "baggage": t.baggage, "seats_left": t.seats_left,
        "price_adult": t.price, "price_total": ticket_total(t, party),
    }


def hotel_view(h: Hotel, party: Party, nights: int) -> dict[str, Any]:
    return {
        "id": h.id, "name": h.name, "city": h.city, "stars": h.stars, "rating": h.rating,
        "meal": MEAL_RU[h.meal], "center_km": h.center_km, "amenities": list(h.amenities),
        "nights": nights, "rooms": rooms_needed(h, party), "price_per_night": h.price_per_night,
        "price_total": hotel_total(h, party, nights),
    }


def variant_view(v: Variant, params: TripParams, party: Party) -> dict[str, Any]:
    nights = (v.date_to - v.date_from).days
    view: dict[str, Any] = {
        "type": "package" if v.tour else "custom",
        "origin": params.origin, "destination": params.destination,
        "date_from": v.date_from.isoformat(), "date_to": v.date_to.isoformat(), "nights": nights,
        "party": party.model_dump(), "refs": v.refs(),
        "hotel": hotel_view(v.hotel, party, nights if v.tour else stay_nights(v.outbound, v.back)),
        "total": v.total, "per_person": round(v.total / party.total),
        "budget": params.budget,
        "budget_left": params.budget - v.total if params.budget is not None else None,
    }
    if v.tour:
        # Цена отеля уже внутри пакета — отдельную сумму не показываем, чтобы её не сложили дважды.
        view["hotel"].pop("price_total")
        view["hotel"].pop("price_per_night")
        view["package"] = {
            "id": v.tour.id, "title": v.tour.title, "night_flight": v.tour.night_flight, "price_total": v.total,
        }
    else:
        view["hotel"]["check_in"] = check_in_date(v.outbound).isoformat()
        view["outbound"] = ticket_view(v.outbound, party)
        view["return"] = ticket_view(v.back, party)
    return view
