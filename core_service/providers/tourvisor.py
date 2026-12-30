"""Адаптер поискового шлюза Tourvisor (https://api.tourvisor.ru/search/docs)."""
from __future__ import annotations

import asyncio
import time
from datetime import date
from typing import Any

import httpx

from core_service.providers.base import OfferData, OfferGone, OfferQuery, ProviderError

_MEALS = {"RO": "none", "OB": "none", "BO": "none", "BB": "breakfast", "HB": "half_board", "FB": "half_board",
          "AI": "all_inclusive", "UAI": "all_inclusive", "UALL": "all_inclusive", "AL": "all_inclusive"}
_FLAGS = {"noFlight": "перелёт", "noInsurance": "страховка", "noMeal": "питание", "noTransfer": "трансфер"}


def _meal(raw: dict[str, Any] | None) -> str | None:
    code = str((raw or {}).get("name") or "").upper().replace(" ", "")
    return _MEALS.get(code)


def _hour(point: dict[str, Any] | None) -> int | None:
    raw = str((point or {}).get("time") or "")
    head = raw.split(":")[0]
    return int(head) if head.isdigit() else None


def _rating(raw: Any) -> float | None:
    # Tourvisor оценивает по пятибалльной шкале, в проекте шкала десятибалльная.
    return round(float(raw) * 2, 1) if raw else None


def _day(raw: str) -> str:
    raw = raw[:10]
    if "." in raw:
        d, m, y = raw.split(".")
        return date(int(y), int(m), int(d)).isoformat()
    return date.fromisoformat(raw).isoformat()


class TourvisorProvider:
    name = "tourvisor"

    def __init__(
        self, token: str, *, base_url: str = "https://api.tourvisor.ru/search/api/v1", wait_seconds: float = 15,
        poll_seconds: float = 1.5, client: httpx.AsyncClient | None = None,
    ) -> None:
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=10)
        self._client.headers["Authorization"] = f"Bearer {token}"
        self._wait, self._poll = wait_seconds, poll_seconds
        self._dicts: dict[str, Any] = {}

    async def close(self) -> None:
        await self._client.aclose()

    async def _get(self, path: str, **params: Any) -> Any:
        clean = {k: (str(v).lower() if isinstance(v, bool) else v) for k, v in params.items() if v not in (None, [])}
        try:
            response = await self._client.get(path, params=clean)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Tourvisor недоступен: {type(exc).__name__}") from exc
        if response.status_code == 404:
            raise OfferGone(path)
        if response.status_code >= 400:
            raise ProviderError(f"Tourvisor ответил {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError("Tourvisor вернул не JSON") from exc

    async def _dict(self, path: str) -> list[dict[str, Any]]:
        if path not in self._dicts:
            self._dicts[path] = await self._get(path) or []
        return self._dicts[path]

    @staticmethod
    def _find(rows: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
        key = name.casefold().replace("ё", "е")
        return next((r for r in rows if str(r.get("name", "")).casefold().replace("ё", "е") == key), None)

    async def search(self, query: OfferQuery) -> tuple[list[OfferData], bool]:
        if len(query.child_ages) > 3:
            raise ProviderError("Tourvisor ищет туры не больше чем с тремя детьми")
        try:
            departure = self._find(await self._dict("/departures"), query.origin)
            region = self._find(await self._dict("/regions"), query.destination)
            country = None if region else self._find(await self._dict("/countries"), query.destination)
            if departure is None or (region is None and country is None):
                return [], True
            meal_id = None
            if query.meal != "none":
                meal_id = next((m["id"] for m in await self._dict("/meals") if _meal(m) == query.meal), None)
            started = await self._get(
                "/tours/search", departureId=departure["id"],
                countryId=region["countryId"] if region else country["id"],
                regionIds=[region["id"]] if region else None,
                dateFrom=query.date_from.isoformat(), dateTo=query.date_to.isoformat(),
                nightsFrom=query.nights, nightsTo=query.nights, adults=query.party.adults, childs=query.child_ages,
                meal=meal_id, hotelCategory=query.min_stars or None, priceTo=query.budget, currency="RUB",
                onlyCharter=False,
            )
            search_id = started["searchId"]
            deadline, complete = time.monotonic() + self._wait, False
            while time.monotonic() < deadline:
                status = await self._get(f"/tours/search/{search_id}/status", operatorStatus=False)
                if (status.get("progress") or 0) >= 100:
                    complete = True
                    break
                await asyncio.sleep(self._poll)
            hotels = await self._get(f"/tours/search/{search_id}", limit=25) or []
        except (OfferGone, KeyError, TypeError) as exc:
            raise ProviderError("Неожиданный ответ Tourvisor") from exc
        offers = []
        for hotel in hotels:
            offers += [self._offer(query, hotel, tour) for tour in hotel.get("tours") or [] if tour.get("price")]
        return offers, complete

    @staticmethod
    def _offer(query: OfferQuery, hotel: dict[str, Any], tour: dict[str, Any]) -> OfferData:
        operator = tour.get("operator") or {}
        fuel = tour.get("fuelCharge") or 0
        return OfferData(
            external_id=str(tour["id"]), title=tour.get("name") or hotel.get("name", ""), hotel=hotel.get("name", ""),
            stars=int(hotel.get("category") or 0), rating=_rating(hotel.get("rating")), meal=_meal(tour.get("meal")),
            origin=query.origin, destination=(hotel.get("region") or {}).get("name") or query.destination,
            start_date=_day(tour["date"]), nights=int(tour.get("nights") or query.nights), price=int(tour["price"]),
            operator=operator.get("russianName") or operator.get("name") or "",
            room=", ".join(x for x in (tour.get("roomType"), tour.get("placement")) if x),
            included=["перелёт", "проживание"],
            surcharges=[{"name": "топливный сбор", "amount": int(fuel)}] if fuel else [],
            link=tour.get("operatorLink") or None,
        )

    async def recheck(self, query: OfferQuery, offer: OfferData) -> OfferData:
        tour = await self._get(f"/tours/{offer.external_id}", currency="RUB")
        if not tour or not tour.get("price"):
            raise OfferGone(offer.external_id)
        fresh = self._offer(query, tour.get("hotel") or {}, tour)
        details = await self._get(f"/tours/{offer.external_id}/flights", currency="RUB") or {}
        if details.get("error"):
            raise ProviderError("Tourvisor не смог актуализировать тур")
        sets = details.get("flights") or []
        chosen = next((s for s in sets if s.get("isDefault")), sets[0] if sets else None)
        if chosen:
            legs = [*(chosen.get("forward") or []), *(chosen.get("backward") or [])]
            if any(leg.get("noPlaces") for leg in legs):
                raise OfferGone(offer.external_id)
            price = chosen.get("price") or {}
            if price.get("value") and price.get("currency", "RUB") == "RUB":
                fresh.price = round(price["value"])
            hours = [_hour(leg.get(side)) for leg in legs for side in ("departure", "arrival")]
            if hours and None not in hours:
                fresh.night_flight = any(h < 6 for h in hours)
            bags = [leg.get("baggage") for leg in legs]
            if bags and None not in bags:
                fresh.baggage = all(b > 0 for b in bags)
            fuel = chosen.get("fuelCharge") or {}
            fresh.surcharges = []
            if fuel.get("value"):
                fresh.surcharges.append(_surcharge("топливный сбор", fuel.get("value"), fuel.get("currency")))
        info = details.get("info") or {}
        flags = info.get("flags") or {}
        if flags:
            fresh.included = ["проживание", *(label for key, label in _FLAGS.items() if flags.get(key) is False)]
        fresh.surcharges += [
            _surcharge(s.get("name") or "доплата", s.get("amount"), s.get("currency")) for s in info.get("surcharges") or []
        ]
        fresh.price_status = "rechecked"
        return fresh


def _surcharge(name: str, amount: Any, currency: str | None) -> dict[str, Any]:
    if amount is not None and (currency or "RUB") == "RUB":
        return {"name": name, "amount": round(amount)}
    return {"name": f"{name} ({amount} {currency})", "amount": None}
