"""Общий вид предложения поставщика и проверка требований с тремя исходами."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

from core_service.schemas import MEAL_LEVEL, Party

Check = Literal["ok", "fail", "unknown"]


class ProviderError(Exception):
    """Поставщик недоступен или ответил ошибкой."""


class OfferGone(Exception):
    """Предложения больше нет."""


@dataclass
class OfferQuery:
    origin: str
    destination: str
    date_from: date
    date_to: date  # последний допустимый день вылета
    nights: int
    party: Party
    child_ages: list[int]
    budget: int | None = None
    min_stars: int = 0
    meal: str = "none"
    no_night: bool = False
    baggage: bool = False

    def dump(self) -> dict[str, Any]:
        data = asdict(self)
        data |= {"date_from": self.date_from.isoformat(), "date_to": self.date_to.isoformat(),
                 "party": self.party.model_dump()}
        return data

    @classmethod
    def load(cls, data: dict[str, Any]) -> OfferQuery:
        return cls(**(data | {
            "date_from": date.fromisoformat(data["date_from"]), "date_to": date.fromisoformat(data["date_to"]),
            "party": Party(**data["party"]),
        }))


@dataclass
class OfferData:
    external_id: str
    title: str
    hotel: str
    stars: int
    rating: float | None
    meal: str | None
    origin: str
    destination: str
    start_date: str
    nights: int
    price: int
    operator: str = ""
    room: str = ""
    included: list[str] = field(default_factory=list)
    surcharges: list[dict[str, Any]] = field(default_factory=list)
    night_flight: bool | None = None
    baggage: bool | None = None
    link: str | None = None
    price_status: Literal["synthetic", "found", "rechecked"] = "found"

    @property
    def total(self) -> int:
        return self.price + sum(s["amount"] for s in self.surcharges if s.get("amount") is not None)

    def dump(self) -> dict[str, Any]:
        return asdict(self) | {"total": self.total}


class OfferProvider(Protocol):
    name: str

    async def search(self, query: OfferQuery) -> tuple[list[OfferData], bool]:
        """Предложения и признак того, что поиск завершился полностью."""

    async def recheck(self, query: OfferQuery, offer: OfferData) -> OfferData:
        """Актуальная цена и условия либо OfferGone."""


def _known(value: bool | None) -> Check:
    return "unknown" if value is None else "ok" if value else "fail"


def check_offer(offer: OfferData, query: OfferQuery) -> dict[str, Check]:
    checks: dict[str, Check] = {}
    if query.budget is not None:
        checks["бюджет"] = _known(offer.total <= query.budget)
    if query.min_stars:
        checks["звёзды"] = _known(offer.stars >= query.min_stars) if offer.stars else "unknown"
    if query.meal != "none":
        checks["питание"] = "unknown" if offer.meal is None else _known(MEAL_LEVEL[offer.meal] >= MEAL_LEVEL[query.meal])
    if query.no_night:
        checks["без ночных рейсов"] = "unknown" if offer.night_flight is None else _known(not offer.night_flight)
    if query.baggage:
        checks["багаж"] = _known(offer.baggage)
    return checks


def verdict(checks: dict[str, Check]) -> Check:
    values = set(checks.values())
    return "fail" if "fail" in values else "unknown" if "unknown" in values else "ok"
