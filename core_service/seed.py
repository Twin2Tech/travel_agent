"""Синтетический каталог: билеты, отели, туры.

Данные вымышленные, но детерминированные: цена конкретного рейса на конкретную
дату не меняется между запусками. Расписание достраивается вперёд при каждом
старте, поэтому каталог не «протухает», а уже выданные id не переиспользуются.
"""
from __future__ import annotations

import math
import random
from datetime import date, datetime, time, timedelta

from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.cities import CITIES, City
from core_service.db import Hotel, PreferenceComment, Sessions, Ticket, Tour, Traveler

_AIRLINES = (("Северный Ветер Авиа", "SV"), ("ЮгАэро", "UG"), ("Небосвод", "NB"), ("Волга Эйр", "VE"))
_HOTEL_NAMES = ("Парк-отель", "Гранд", "Панорама", "Уют", "Меридиан", "Ривьера", "Старый город", "Аврора", "Резиденция")
_STARS = (2, 3, 3, 4, 4, 4, 5, 5, 3)
_PACKAGE_CITIES = ("Сочи", "Калининград", "Стамбул", "Анталья", "Дубай")
_PACKAGE_NIGHTS = (5, 7, 10)
_EXCURSIONS: dict[str, tuple[str, ...]] = {
    "Москва": ("Прогулка по Красной площади и Китай-городу", "Теплоход по Москве-реке"),
    "Санкт-Петербург": ("Реки и каналы на теплоходе", "Поездка в Петергоф"),
    "Казань": ("Обзорная по Казанскому кремлю", "Поездка в Свияжск"),
    "Екатеринбург": ("Граница Европы и Азии", "Конструктивизм Екатеринбурга"),
    "Сочи": ("Красная Поляна на день", "Олимпийский парк с детьми"),
    "Калининград": ("Куршская коса на день", "Форты и старый Кёнигсберг"),
    "Минеральные Воды": ("Приэльбрусье на день", "Кисловодск и нарзанная галерея"),
    "Стамбул": ("Исторический центр Султанахмет", "Прогулка по Босфору"),
    "Анталья": ("Водопады Дюден и старый город", "Античный Аспендос"),
    "Дубай": ("Сафари по пустыне", "Старый Дубай и рынки"),
    "Ереван": ("Гарни и Гегард", "Озеро Севан"),
}


def distance_km(a: City, b: City) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def _round(value: float, step: int = 10) -> int:
    return int(round(value / step) * step)


def _day_factor(day: date) -> float:
    season = 1.25 if day.month in (6, 7, 8) or (day.month, day.day) >= (12, 25) or (day.month, day.day) <= (1, 10) else 1
    return season * (1.12 if day.weekday() in (4, 6) else 1)


def _routes() -> list[tuple[City, City]]:
    hubs = [c for c in CITIES.values() if c.hub]
    pairs = {(h.name, c.name) for h in hubs for c in CITIES.values() if h != c}
    pairs |= {(b, a) for a, b in pairs}
    return [(CITIES[a], CITIES[b]) for a, b in sorted(pairs)]


def _tickets_for(origin: City, dest: City, day: date) -> list[dict]:
    rng = random.Random(f"{origin.name}|{dest.name}|{day}")
    km = distance_km(origin, dest)
    base = (2200 + km * 2.7) * _day_factor(day)
    rows = []

    def add(transport: str, carrier: str, number: str, hour: int, duration: int, transfers: int,
            baggage: bool, price: float) -> None:
        depart = datetime.combine(day, time(hour, rng.randrange(0, 60, 5)))
        shift = timedelta(hours=dest.utc_offset - origin.utc_offset)
        rows.append({
            "transport": transport, "carrier": carrier, "number": number, "origin": origin.name,
            "destination": dest.name, "depart_at": depart, "arrive_at": depart + timedelta(minutes=duration) + shift,
            "duration_min": duration, "transfers": transfers, "baggage": baggage,
            "price": _round(price), "seats_left": rng.randint(2, 40),
        })

    fly = int(40 + km / 13)
    # (час от, час до, пересадки, множитель цены): ночью и с пересадкой дешевле.
    for lo, hi, transfers, factor in ((1, 4, 0, 0.72), (7, 10, 0, 1.05), (12, 15, 1, 0.8), (17, 21, 0, 1.1)):
        carrier, code = rng.choice(_AIRLINES)
        baggage = rng.random() < 0.6
        price = base * factor * rng.uniform(0.85, 1.2) * (1.12 if baggage else 1)
        add("avia", carrier, f"{code}-{rng.randint(100, 999)}", rng.randint(lo, hi), fly + transfers * 170,
            transfers, baggage, price)
    if origin.rail and dest.rail and km < 2200:
        add("train", "Железные дороги", f"{rng.randint(10, 199)}А", rng.randint(8, 21), int(km * 1.25 / 75 * 60), 0,
            True, (900 + km * 1.9) * _day_factor(day) * rng.uniform(0.9, 1.1))
    return rows


def _hotels() -> list[dict]:
    rows = []
    for city in CITIES.values():
        rng = random.Random(f"hotels|{city.name}")
        for name, stars in zip(_HOTEL_NAMES, _STARS, strict=True):
            amenities = {"wifi"}
            for amenity, chance in (("парковка", 0.6), ("бассейн", 0.18 * stars), ("спа", 0.15 * stars),
                                    ("детский клуб", 0.13 * stars), ("можно с животными", 0.3),
                                    ("безбарьерная среда", 0.4), ("тихий район", 0.4)):
                if rng.random() < chance:
                    amenities.add(amenity)
            if city.sea and rng.random() < 0.55:
                amenities.add("рядом с пляжем")
            meals = ("none", "breakfast") if stars < 4 else ("breakfast", "half_board", "all_inclusive")
            meal = rng.choice(meals)
            meal_factor = {"none": 1, "breakfast": 1.1, "half_board": 1.25, "all_inclusive": 1.5}[meal]
            rows.append({
                "city": city.name, "name": f"{name} {city.name}", "stars": stars,
                "rating": round(min(9.8, 6.3 + stars * 0.5 + rng.uniform(-0.3, 1.0)), 1),
                "price_per_night": _round(1100 * stars**1.35 * city.price_level * meal_factor * rng.uniform(0.8, 1.2), 50),
                "room_capacity": rng.choice((2, 3, 3, 4)), "rooms_left": rng.randint(1, 12), "meal": meal,
                "center_km": round(rng.uniform(0.3, 9), 1), "amenities": sorted(amenities),
            })
    return rows


def _packages_for(day: date, hotels: list[Hotel]) -> list[dict]:
    rows = []
    for hub in (c for c in CITIES.values() if c.hub):
        for city_name in _PACKAGE_CITIES:
            city = CITIES[city_name]
            for nights in _PACKAGE_NIGHTS:
                rng = random.Random(f"package|{hub.name}|{city_name}|{day}|{nights}")
                hotel = rng.choice([h for h in hotels if h.city == city_name and h.stars >= 3])
                flights = 2 * (2200 + distance_km(hub, city) * 2.7) * _day_factor(day)
                adult = (flights + hotel.price_per_night * nights / 2) * rng.uniform(0.82, 1.0)
                rows.append({
                    "kind": "package", "title": f"{city_name}, {nights} ночей: перелёт + {hotel.name}",
                    "origin": hub.name, "destination": city_name, "start_date": day, "nights": nights,
                    "hotel_id": hotel.id, "night_flight": rng.random() < 0.4, "price_adult": _round(adult),
                    "price_child": _round(adult * 0.75), "seats_left": rng.randint(2, 20),
                })
    return rows


def _excursions() -> list[dict]:
    rows = []
    for city, titles in _EXCURSIONS.items():
        for title in titles:
            price = _round(random.Random(title).uniform(1200, 5500), 50)
            rows.append({
                "kind": "excursion", "title": title, "origin": None, "destination": city, "start_date": None,
                "nights": 0, "hotel_id": None, "night_flight": False, "price_adult": price,
                "price_child": _round(price * 0.6, 50), "seats_left": 20,
            })
    return rows


def _missing_days(last: date | None, today: date, horizon: int) -> list[date]:
    start = max(today, last + timedelta(days=1)) if last else today
    return [start + timedelta(days=i) for i in range((today + timedelta(days=horizon) - start).days + 1)]


async def ensure_catalog(sessions: Sessions, *, today: date, horizon: int) -> None:
    """Создать каталог с нуля или достроить расписание до горизонта."""
    async with sessions.begin() as db:
        if not await db.scalar(select(func.count(Hotel.id))):
            await db.execute(insert(Hotel), _hotels())
            await db.execute(insert(Tour), _excursions())
        hotels = list(await db.scalars(select(Hotel).order_by(Hotel.id)))

        last_ticket = await db.scalar(select(func.max(Ticket.depart_at)))
        days = _missing_days(last_ticket.date() if last_ticket else None, today, horizon)
        rows = [row for day in days for a, b in _routes() for row in _tickets_for(a, b, day)]
        await _bulk_insert(db, Ticket, rows)

        last_tour = await db.scalar(select(func.max(Tour.start_date)))
        days = _missing_days(last_tour, today, horizon)
        await _bulk_insert(db, Tour, [row for day in days for row in _packages_for(day, hotels)])


async def _bulk_insert(db: AsyncSession, model: type, rows: list[dict]) -> None:
    for i in range(0, len(rows), 5000):
        await db.execute(insert(model), rows[i : i + 5000])


async def ensure_demo_travelers(sessions: Sessions, *, user_id: int = 1) -> None:
    async with sessions.begin() as db:
        if await db.scalar(select(func.count(Traveler.id)).where(Traveler.user_id == user_id)):
            return
        for name, relation, birth, comments in (
            ("Анна", "я", date(1991, 4, 12), ["Не переношу ночные перелёты", "Люблю отели с бассейном"]),
            ("Игорь", "муж", date(1989, 9, 3), ["Высокий, тяжело сидеть в самолёте больше 5 часов"]),
            ("Миша", "сын", date(2019, 6, 20), ["Аллергия на орехи", "Быстро устаёт от пересадок"]),
        ):
            traveler = Traveler(user_id=user_id, name=name, relation=relation, birth_date=birth)
            db.add(traveler)
            await db.flush()
            db.add_all(PreferenceComment(user_id=user_id, traveler_id=traveler.id, text=t) for t in comments)
        db.add(PreferenceComment(user_id=user_id, text="Обычно вылетаем из Москвы"))
