"""Планирование и перепланирование на реальной (временной) БД."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from conftest import START, TODAY
from sqlalchemy import func, select

from core_service.cities import normalize_city
from core_service.db import Ticket, Traveler, Trip
from core_service.schemas import BusinessError
from core_service.seed import ensure_catalog
from core_service.services import travelers, trips

USER = 1
BASE = {
    "origin": "Москва", "destination": "Сочи", "date_from": START, "date_to": START + timedelta(days=5),
}


async def make(sessions, **extra):
    async with sessions.begin() as db:
        return await trips.create(db, USER, BASE | extra, TODAY)


async def change(sessions, patch, keep=(), user=USER):
    async with sessions.begin() as db:
        return await trips.update(db, user, None, patch, list(keep), TODAY)


def total_of_parts(plan):
    if plan["type"] == "package":
        return plan["package"]["price_total"]
    return plan["outbound"]["price_total"] + plan["return"]["price_total"] + plan["hotel"]["price_total"]


async def test_plan_covers_whole_group_and_sums_up(sessions):
    result = await make(sessions, transport="train")
    plan = result["trip"]["plan"]
    assert result["trip"]["travelers"] == ["Анна", "Игорь", "Миша"]
    assert plan["party"] == {"adults": 2, "children": 1, "infants": 0}
    assert plan["type"] == "custom"
    assert plan["total"] == total_of_parts(plan)
    assert plan["nights"] == 5


async def test_hotel_is_paid_from_arrival_not_departure(sessions):
    plan = (await make(sessions, transport="train", origin="Санкт-Петербург"))["trip"]["plan"]
    arrive = datetime.strptime(plan["outbound"]["arrive_at"], "%d.%m.%Y %H:%M").date()
    assert arrive > START  # ночь в поезде
    hotel = plan["hotel"]
    assert hotel["nights"] == (START + timedelta(days=5) - arrive).days
    assert hotel["price_total"] == hotel["price_per_night"] * hotel["nights"] * hotel["rooms"]


async def test_constraints_are_respected(sessions):
    plan = (await make(sessions, direct_only=True, no_night=True, baggage=True, hotel_min_stars=4))["trip"]["plan"]
    for leg in (plan["outbound"], plan["return"]):
        assert leg["transfers"] == 0 and leg["baggage"] and not leg["night_departure"]
    assert plan["hotel"]["stars"] >= 4


async def test_cheap_priority_is_not_more_expensive_than_comfort(sessions):
    async with sessions() as db:
        cheap = (await trips.options(db, USER, BASE | {"priority": "cheap"}, TODAY))["options"][0]
        comfort = (await trips.options(db, USER, BASE | {"priority": "comfort"}, TODAY))["options"][0]
        assert await db.scalar(select(func.count(Trip.id))) == 0  # варианты ничего не сохраняют
    assert cheap["total"] < comfort["total"]
    assert cheap["hotel"]["stars"] <= comfort["hotel"]["stars"]


async def test_budget_cut_replans_within_new_budget(sessions):
    before = (await make(sessions, priority="comfort"))["trip"]["plan"]["total"]
    budget = int(before * 0.7)
    result = await change(sessions, {"budget": budget})
    plan = result["trip"]["plan"]
    assert plan["total"] <= budget and plan["budget_left"] == budget - plan["total"]
    assert result["changes"]["total_before"] == before
    assert result["changes"]["total_difference"] == plan["total"] - before
    assert result["trip"]["revision"] == 2


async def test_impossible_budget_keeps_plan_and_names_real_minimum(sessions):
    created = await make(sessions, hotel_min_stars=5)
    with pytest.raises(BusinessError) as err:
        await change(sessions, {"budget": 1000})
    assert err.value.code == "BUDGET_EXCEEDED"
    minimum = err.value.extra["cheapest_total"]
    async with sessions() as db:
        assert (await trips.get(db, USER, None)).plan == created["trip"]["plan"]
    # Названный минимум действительно достижим.
    assert (await change(sessions, {"budget": minimum}))["trip"]["plan"]["total"] == minimum


async def test_suggestions_are_achievable(sessions):
    with pytest.raises(BusinessError) as err:
        await make(sessions, hotel_min_stars=5, budget=70_000)
    suggestions = err.value.extra["suggestions"]
    assert suggestions
    assert all(s["total"] <= 70_000 for s in suggestions)


async def test_date_shift_keeps_duration(sessions):
    await make(sessions)
    plan = (await change(sessions, {"date_from": START + timedelta(days=3)}))["trip"]["plan"]
    assert plan["date_from"] == (START + timedelta(days=3)).isoformat()
    assert plan["nights"] == 5


async def test_keep_hotel_while_changing_transport(sessions):
    hotel = (await make(sessions, transport="avia", baggage=True))["trip"]["plan"]["hotel"]["id"]
    plan = (await change(sessions, {"transport": "train"}, keep=["hotel"]))["trip"]["plan"]
    assert plan["hotel"]["id"] == hotel
    assert plan["outbound"]["transport"] == "поезд"


async def test_keep_ticket_with_new_dates_is_reported(sessions):
    await make(sessions, baggage=True)
    result = await change(sessions, {"date_from": START + timedelta(days=1)}, keep=["outbound"])
    assert [n["code"] for n in result["notices"]] == ["KEEP_IMPOSSIBLE"]


async def test_party_change_reprices(sessions):
    before = await make(sessions, transport="train")
    async with sessions() as db:
        ids = list(await db.scalars(select(Traveler.id).where(Traveler.user_id == USER).order_by(Traveler.id)))
    after = await change(sessions, {"traveler_ids": ids[:2]}, keep=["outbound", "return", "hotel"])
    assert after["trip"]["plan"]["party"]["children"] == 0
    assert after["trip"]["plan"]["total"] < before["trip"]["plan"]["total"]


async def test_deleted_traveler_leaves_trip_on_next_change(sessions):
    result = await make(sessions)
    async with sessions.begin() as db:
        await travelers.delete(db, USER, result["trip"]["params"]["traveler_ids"][-1])
    after = await change(sessions, {"priority": "cheap"})
    assert after["trip"]["travelers"] == ["Анна", "Игорь"]
    assert "TRAVELER_GONE" in [n["code"] for n in after["notices"]]


async def test_replace_hotel_with_users_choice(sessions):
    created = await make(sessions, baggage=True)
    choice = created["alternatives"][0]["hotel_id"]
    async with sessions.begin() as db:
        result = await trips.replace_item(db, USER, None, "hotel", choice, TODAY)
    plan = result["trip"]["plan"]
    assert plan["hotel"]["id"] == choice
    assert plan["outbound"]["id"] == created["trip"]["plan"]["outbound"]["id"]
    assert [i["what"] for i in result["changes"]["items"]] == ["отель"]


async def test_replace_with_ticket_of_other_route_is_rejected(sessions):
    await make(sessions, baggage=True)
    async with sessions.begin() as db:
        alien = await db.scalar(select(Ticket.id).where(Ticket.origin == "Казань").limit(1))
        with pytest.raises(BusinessError, match="не подходит"):
            await trips.replace_item(db, USER, None, "outbound", alien, TODAY)


async def test_rollback_goes_back_step_by_step(sessions):
    first = await make(sessions)
    second = await change(sessions, {"hotel_min_stars": 5})
    await change(sessions, {"priority": "cheap"})

    async def undo():
        async with sessions.begin() as db:
            return (await trips.rollback(db, USER, None))["trip"]

    assert (await undo())["plan"] == second["trip"]["plan"]
    assert (await undo())["plan"] == first["trip"]["plan"]
    with pytest.raises(BusinessError, match="предыдущих версий"):
        await undo()


async def test_other_user_cannot_touch_trip_or_travelers(sessions):
    created = await make(sessions)
    async with sessions.begin() as db:
        with pytest.raises(BusinessError):
            await trips.get(db, 2, created["trip"]["id"])
        with pytest.raises(BusinessError):
            await travelers.delete(db, 2, created["trip"]["params"]["traveler_ids"][0])
        with pytest.raises(BusinessError):
            await trips.create(db, 2, BASE | {"traveler_ids": [1]}, TODAY)


@pytest.mark.parametrize(("patch", "code"), [
    ({"destination": "Атлантида"}, "CITY_NOT_FOUND"),
    ({"destination": "мск"}, "SAME_CITY"),
    ({"date_from": TODAY - timedelta(days=1)}, "DATE_IN_PAST"),
    ({"date_to": START}, "BAD_DURATION"),
    ({"budget": 0}, "BAD_BUDGET"),
    ({"adults": 0, "children": 2}, "ADULT_REQUIRED"),
])
async def test_bad_input_is_refused(sessions, patch, code):
    with pytest.raises(BusinessError) as err:
        await make(sessions, **patch)
    assert err.value.code == code


def test_city_aliases():
    assert normalize_city(" Питер ") == "Санкт-Петербург"
    assert normalize_city("санкт петербург") == "Санкт-Петербург"
    assert normalize_city("Нарния") is None


async def test_catalog_extends_without_duplicates(sessions):
    async def stats():
        async with sessions() as db:
            return (await db.execute(select(func.count(Ticket.id), func.max(Ticket.depart_at)))).one()

    count, _ = await stats()
    await ensure_catalog(sessions, today=TODAY, horizon=40)
    assert (await stats())[0] == count
    await ensure_catalog(sessions, today=TODAY + timedelta(days=2), horizon=40)
    new_count, last = await stats()
    assert new_count > count
    assert last.date() == (datetime.combine(TODAY, datetime.min.time()) + timedelta(days=42)).date()
