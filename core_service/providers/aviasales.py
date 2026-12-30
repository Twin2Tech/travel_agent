"""Ориентировочные цены авиабилетов из Aviasales Data API (кэш прошлых поисков)."""
from __future__ import annotations

from datetime import date
from typing import Any

import httpx

from core_service.providers.base import ProviderError

IATA = {
    "Москва": "MOW", "Санкт-Петербург": "LED", "Казань": "KZN", "Екатеринбург": "SVX", "Сочи": "AER",
    "Калининград": "KGD", "Минеральные Воды": "MRV", "Стамбул": "IST", "Анталья": "AYT", "Дубай": "DXB",
    "Ереван": "EVN",
}


class AviasalesPrices:
    def __init__(self, token: str, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(base_url="https://api.travelpayouts.com", timeout=8)
        self._client.headers["X-Access-Token"] = token

    async def close(self) -> None:
        await self._client.aclose()

    async def month(self, origin: str, destination: str, month: date) -> list[dict[str, Any]]:
        try:
            response = await self._client.get("/aviasales/v3/prices_for_dates", params={
                "origin": IATA[origin], "destination": IATA[destination], "departure_at": f"{month:%Y-%m}",
                "one_way": "true", "sorting": "price", "currency": "rub", "limit": 5, "market": "ru",
            })
            response.raise_for_status()
            rows = response.json().get("data") or []
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError("Aviasales Data API недоступен") from exc
        return [
            {
                "date": str(r.get("departure_at", ""))[:10], "price": int(r["price"]), "airline": r.get("airline", ""),
                "transfers": r.get("transfers", 0),
                "link": f"https://www.aviasales.ru{r['link']}" if r.get("link") else None,
            }
            for r in rows if r.get("price")
        ]
