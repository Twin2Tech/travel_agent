from __future__ import annotations

import pytest

from ml_service.graph.nodes.validator import validate
from ml_service.graph.state import intents_to_routes
from ml_service.graph.subagents.factory import origin_problem

HOTEL = {
    "id": 7, "name": "Уют Сочи", "stars": 4, "rating": 8.1, "meal": "завтрак", "center_km": 1.2, "amenities": ["wifi"],
    "nights": 5, "rooms": 1, "price_total": 45_500,
}


def state(answer, *, op="hotel_search", ok=True, data=None, text="Отель до 60 тысяч"):
    data = data or {"found": 1, "hotels": [HOTEL]}
    output = {"operation": "read", "ok": ok, "error": None, "summary_ru": "",
              "results": [{"op": op, "ok": ok, "args": {}, "data": data}]}
    return {"answer": answer, "user_text": text, "subagent_outputs": {"hotels": output}}


@pytest.mark.parametrize("answer", [
    "Уют Сочи — 45 500 ₽", "Уют Сочи — 45\u00a0500 руб.", "Укладываемся в 60 000 ₽", "Это меньше 60 тыс. ₽",
    "Я ничего не забронировал, цена 45500 ₽", "Хотите, чтобы я сохранил план?",
    "Уточните у отеля меню без орехов", "Номер ещё не забронирован",
])
def test_correct_answers_pass(answer):
    assert validate(state(answer)) == []


@pytest.mark.parametrize(("answer", "reason"), [
    ("", "empty"),
    ("Уют Сочи — 44 000 ₽", "unsupported_price"),
    ("Уют Сочи — 46 тыс. ₽", "unsupported_price"),
    ("Уют Сочи (id=7)", "internal_leak"),
    ("Вызвал hotel_search", "internal_leak"),
    ("Я сохранил отель в план", "false_write_claim"),
    ("Я забронировал отель", "false_booking_claim"),
    ("Номер забронирован на 5 ночей", "false_booking_claim"),
    ("Я уточнил у отеля насчёт питания", "false_contact_claim"),
])
def test_wrong_answers_are_caught(answer, reason):
    assert reason in validate(state(answer))


def test_silent_refusal_is_caught():
    data = {"applied": False, "notices": [{"severity": "error", "code": "X", "message": "Города нет."}]}
    assert validate(state("Отличный выбор!", ok=False, data=data)) == ["missing_refusal"]
    assert validate(state("К сожалению, такого города нет.", ok=False, data=data)) == []


def test_mixed_operations_of_one_domain():
    assert intents_to_routes(["trip_query", "trip_update", "small_talk"]) == {"planner": "mixed"}
    assert intents_to_routes(["small_talk"]) == {}


@pytest.mark.parametrize(("answer", "ok"), [
    ("Нашёл отель с 12 по 14 марта", True), ("Нашёл отель на 12.03–14.03.2027", True),
    ("Рейтинг 8.1, до центра 1.2 км", True),
    ("Нашёл отель с 19 по 21 марта", False), ("Нашёл отель на 19.03.2027", False), ("Нашёл отель на 12 мая", False),
])
def test_dates_come_from_facts(answer, ok):
    checked = validate(state(answer, text="Отель с 12 по 14 марта"))
    assert ("unsupported_date" not in checked) is ok


@pytest.mark.parametrize(("text", "allowed"), [
    ("Нас двое, хотим в Казань", False), ("Из Москвы в Казань", True), ("Казань из мск", True),
])
def test_origin_must_be_named(text, allowed):
    problem = origin_problem({"user_text": text}, "trip_plan_create", {"origin": "Москва"})
    assert (problem is None) is allowed
