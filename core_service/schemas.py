"""Доменные типы и контракт ответов пишущих операций."""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

Transport = Literal["any", "avia", "train"]
Meal = Literal["none", "breakfast", "half_board", "all_inclusive"]
Priority = Literal["cheap", "balanced", "comfort"]
Amenity = Literal[
    "wifi", "парковка", "бассейн", "спа", "детский клуб", "можно с животными",
    "безбарьерная среда", "тихий район", "рядом с пляжем",
]
ItemKind = Literal["outbound", "return", "hotel"]

MEAL_LEVEL: dict[str, int] = {"none": 0, "breakfast": 1, "half_board": 2, "all_inclusive": 3}
MEAL_RU = {"none": "без питания", "breakfast": "завтрак", "half_board": "полупансион", "all_inclusive": "всё включено"}


class TripParams(BaseModel):
    """Всё, что пользователь задал про поездку. План — производная от этих параметров."""

    origin: str
    destination: str
    date_from: date
    date_to: date
    budget: int | None = None
    traveler_ids: list[int] = Field(default_factory=list)
    # Используются, только когда состав задан числом, без профилей путешественников.
    adults: int = 0
    children: int = 0
    guests: int = 0  # взрослые без профиля, которые едут вместе с traveler_ids
    priority: Priority = "balanced"
    flex_days: int = 0
    transport: Transport = "any"
    direct_only: bool = False
    no_night: bool = False
    baggage: bool = False
    hotel_min_stars: int = 0
    hotel_min_rating: float = 0
    hotel_max_center_km: float = 0  # 0 — без ограничения
    meal: Meal = "none"  # минимальный уровень питания
    amenities: list[Amenity] = Field(default_factory=list)
    preferred_amenities: list[Amenity] = Field(default_factory=list)  # желательно, но не обязательно
    pinned: list[ItemKind] = Field(default_factory=list)  # «отель оставь»: действует и при следующих изменениях

    @property
    def nights(self) -> int:
        return (self.date_to - self.date_from).days


class Party(BaseModel):
    adults: int = 1
    children: int = 0  # 2–11 лет
    infants: int = 0  # младше 2 лет: без места в самолёте

    @property
    def seats(self) -> int:
        return self.adults + self.children

    @property
    def total(self) -> int:
        return self.adults + self.children + self.infants


class BusinessError(Exception):
    """Отказ по бизнес-правилу: превращается в applied=false + notice, а не в исключение тула."""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra


def notice(severity: Literal["warning", "error"], code: str, message: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "message": message}


def rub(value: int) -> str:
    return f"{value:,}".replace(",", " ") + " ₽"
