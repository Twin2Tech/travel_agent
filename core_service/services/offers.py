"""Поиск и перепроверка предложений поставщика.

Обращения к поставщику идут вне транзакции БД: сначала читаем группу, затем ждём сеть,
затем коротко сохраняем снимки.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from sqlalchemy import delete, select

from core_service.cities import normalize_city
from core_service.db import Offer, Sessions, Traveler, utcnow
from core_service.providers.aviasales import AviasalesPrices
from core_service.providers.base import OfferData, OfferGone, OfferProvider, OfferQuery, ProviderError, check_offer, verdict
from core_service.schemas import BusinessError, notice, rub
from core_service.services import travelers
from core_service.services.catalog import require_city

LIMIT = 5
KEEP = timedelta(days=1)
_COMPARED = {"meal": "питание", "room": "номер", "included": "что включено", "start_date": "дата вылета",
             "night_flight": "ночной рейс", "baggage": "багаж"}


def _view(row: Offer, query: OfferQuery) -> dict[str, Any]:
    offer = _load(row.data)
    checks = check_offer(offer, query)
    data = {k: v for k, v in offer.dump().items() if k != "external_id"}
    return data | {
        "id": row.id, "source": row.provider, "observed_at": row.observed_at.isoformat(timespec="minutes"),
        "checks": checks, "verdict": verdict(checks),
    }


def _load(data: dict[str, Any]) -> OfferData:
    return OfferData(**{k: v for k, v in data.items() if k != "total"})


class OfferService:
    def __init__(self, sessions: Sessions, provider: OfferProvider, prices: AviasalesPrices | None = None) -> None:
        self._sessions, self.provider, self._prices = sessions, provider, prices

    async def search(
        self, user_id: int, today: date, *, origin: str, destination: str, date_from: date, date_to: date,
        nights: int, traveler_ids: list[int], adults: int, children: int, **filters: Any,
    ) -> dict[str, Any]:
        if date_from < today:
            raise BusinessError("DATE_IN_PAST", "Дата вылета уже прошла.")
        if not 0 <= (date_to - date_from).days <= 14:
            raise BusinessError("BAD_RANGE", "Диапазон дат вылета должен быть от 0 до 14 дней.")
        if not 1 <= nights <= 30:
            raise BusinessError("BAD_DURATION", "Тур должен длиться от 1 до 30 ночей.")
        async with self._sessions() as db:
            party, ids = await travelers.resolve_party(
                db, user_id, traveler_ids=traveler_ids, adults=adults, children=children, on=date_from
            )
            births = list(await db.scalars(select(Traveler.birth_date).where(Traveler.id.in_(ids)))) if ids else []
        ages = sorted(a for b in births if b and (a := travelers.age_on(b, date_from)) < 12)
        if not ids:
            ages = [7] * party.children
        query = OfferQuery(
            origin=normalize_city(origin) or origin.strip(), destination=normalize_city(destination) or destination.strip(),
            date_from=date_from, date_to=date_to, nights=nights, party=party, child_ages=ages, **filters,
        )
        try:
            found, complete = await self.provider.search(query)
        except ProviderError as exc:
            raise BusinessError("PROVIDER_UNAVAILABLE", f"Поставщик туров сейчас недоступен ({exc}).") from exc

        ranked, hotels = [], set()
        for offer in sorted(found, key=lambda o: (verdict(check_offer(o, query)) != "ok", o.total)):
            if verdict(check_offer(offer, query)) == "fail" or offer.hotel in hotels:
                continue
            hotels.add(offer.hotel)
            ranked.append(offer)
            if len(ranked) == LIMIT:
                break
        now = utcnow()
        rows = [Offer(user_id=user_id, provider=self.provider.name, external_id=o.external_id, query=query.dump(),
                      data=o.dump(), observed_at=now) for o in ranked]
        async with self._sessions.begin() as db:
            await db.execute(delete(Offer).where(Offer.observed_at < now - KEEP))
            db.add_all(rows)
        notices = []
        if not complete:
            notices.append(notice("warning", "PARTIAL_SEARCH",
                               "Поиск завершён не полностью: показаны найденные к этому моменту туры."))
        if not ids and party.children:
            notices.append(notice("warning", "AGE_ASSUMED", "Возраст детей не указан, расчёт сделан на ребёнка 7 лет."))
        if self.provider.name == "synthetic":
            notices.append(notice("warning", "SYNTHETIC_DATA", "Это демонстрационные туры: внешний поставщик не подключён."))
        return {"offers": [_view(r, query) for r in rows], "complete": complete, "party": party.model_dump(),
                "notices": notices}

    async def recheck(self, user_id: int, offer_id: int) -> dict[str, Any]:
        async with self._sessions() as db:
            row = await db.scalar(select(Offer).where(Offer.id == offer_id, Offer.user_id == user_id))
        if row is None or row.provider != self.provider.name:
            raise BusinessError("OFFER_NOT_FOUND", "Это предложение не найдено или устарело. Повторите поиск.")
        query, before = OfferQuery.load(row.query), _load(row.data)
        try:
            after = await self.provider.recheck(query, before)
        except OfferGone as exc:
            async with self._sessions.begin() as db:
                await db.execute(delete(Offer).where(Offer.id == offer_id))
            raise BusinessError("OFFER_GONE", "Этого тура больше нет у поставщика.") from exc
        except ProviderError as exc:
            raise BusinessError("PROVIDER_UNAVAILABLE", f"Не удалось перепроверить тур ({exc}).") from exc
        after.link = after.link or before.link
        changes = []
        if after.total != before.total:
            changes.append(f"цена: было {rub(before.total)}, стало {rub(after.total)}")
        for name, label in _COMPARED.items():
            old, new = getattr(before, name), getattr(after, name)
            if old is not None and old != new:
                changes.append(f"изменилось условие: {label}")
        async with self._sessions.begin() as db:
            stored = await db.get(Offer, offer_id)
            if stored is None:
                raise BusinessError("OFFER_NOT_FOUND", "Это предложение устарело. Повторите поиск.")
            stored.data, stored.observed_at = after.dump(), utcnow()
        return {"offer": _view(stored, query), "offer_changes": changes, "previous_total": before.total, "notices": []}

    async def flight_prices(self, origin: str, destination: str, month: date) -> dict[str, Any]:
        if self._prices is None:
            raise BusinessError("SOURCE_DISABLED", "Источник ориентировочных цен на авиабилеты не подключён.")
        a, b = require_city(origin), require_city(destination)
        try:
            rows = await self._prices.month(a, b, month)
        except ProviderError as exc:
            raise BusinessError("PROVIDER_UNAVAILABLE", str(exc)) from exc
        return {
            "price_hints": rows, "route": f"{a} → {b}", "source": "Aviasales Data API",
            "notices": [notice("warning", "INDICATIVE_PRICE",
                               "Это ориентировочные цены за одного взрослого из прошлых поисков; "
                               "наличие мест не подтверждено.")],
        }
