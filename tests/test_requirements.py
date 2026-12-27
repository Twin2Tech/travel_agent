from __future__ import annotations

import pytest

from ml_service.graph.requirements import from_message, from_preference, required_params


@pytest.mark.parametrize(("text", "expected"), [
    ("не переносит ночные рейсы", {"no_night": True}),
    ("Не переношу ночные перелёты", {"no_night": True}),
    ("Быстро устаёт от пересадок", {"direct_only": True}),
    ("боюсь летать", {"transport": "train"}),
    ("Не любит самолёты", {"transport": "train"}),
    ("не любит самолёты с пересадками", {"direct_only": True}),
    ("Не против ночных рейсов", {}), ("Не боится летать", {}), ("Не любит ночную жизнь", {}),
    ("Высокий, тяжело сидеть в самолёте больше 5 часов", {}), ("Аллергия на орехи", {}),
])
def test_preferences(text, expected):
    assert from_preference(text) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("Мы поедем на поезде", {"transport": "train"}), ("Давай самолётом", {"transport": "avia"}),
    ("Убери пересадки, и без ночных рейсов", {"direct_only": True, "no_night": True}),
    ("Не хочу на поезде", {}), ("А на поезде сколько выйдет?", {}), ("Обратно на поезде", {}),
    ("Поездом или самолётом", {}), ("Удали поездку", {}), ("Покажи билеты на поезд", {}),
])
def test_message(text, expected):
    assert from_message(text) == expected


def state(text="Пересчитай", trip_ids=None, added=None):
    travelers = [
        {"id": 1, "name": "Я", "comments": [{"id": 1, "text": "Боюсь летать"}]},
        {"id": 2, "name": "Оля", "comments": [{"id": 2, "text": "Не переносит ночные рейсы"}]},
    ]
    trip = {"params": {"traveler_ids": trip_ids, "no_night": False, "transport": "any"}} if trip_ids is not None else None
    results = [{"op": "preference_add", "ok": True, "data": {"comment": {"text": added}}}] if added else []
    return {
        "user_text": text, "context": {"group": {"travelers": travelers, "group_comments": []}, "trip": trip},
        "subagent_outputs": {"travelers": {"results": results}},
    }


def test_new_trip_uses_preferences_of_those_who_go():
    assert required_params(state(), {}, update=False) == {"transport": "train", "no_night": True}
    assert required_params(state(), {"traveler_ids": [2]}, update=False) == {"no_night": True}
    assert required_params(state(), {"adults": 2}, update=False) == {}
    assert required_params(state("Можно и ночной рейс"), {"traveler_ids": [2]}, update=False) == {}


def test_change_uses_only_new_preferences():
    assert required_params(state(trip_ids=[1, 2]), {}, update=True) == {}
    assert required_params(state(trip_ids=[1]), {"traveler_ids": [1, 2]}, update=True) == {"no_night": True}
    assert required_params(state(trip_ids=[1, 2], added="Боюсь летать"), {}, update=True) == {"transport": "train"}
