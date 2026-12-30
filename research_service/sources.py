"""Справочные онлайн-источники. Каждый ответ несёт источник и время получения."""
from __future__ import annotations

import base64
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx

from core_service.cities import CITIES, normalize_city

USER_AGENT = "travel-agent/0.2 (educational travel planner)"
_SECTIONS = {
    "overview": ("Понять", "Районы"), "sights": ("Достопримечательности", "Чем заняться"),
    "transport": ("Как добраться", "Транспорт"), "food": ("Еда",), "safety": ("Меры предосторожности",),
}
# Red AI ищет сайты и организации в этих странах. России, Турции и ОАЭ в индексе нет.
_REDAI_PLACES = (
    ("великобритания", "gb"), ("англия", "gb"), ("лондон", "gb"), ("united kingdom", "gb"), ("london", "gb"),
    ("испания", "es"), ("барселона", "es"), ("мадрид", "es"), ("spain", "es"), ("barcelona", "es"), ("madrid", "es"),
    ("италия", "it"), ("рим", "it"), ("милан", "it"), ("italy", "it"), ("rome", "it"), ("milan", "it"),
    ("франция", "fr"), ("париж", "fr"), ("france", "fr"), ("paris", "fr"),
    ("германия", "de"), ("берлин", "de"), ("germany", "de"), ("berlin", "de"),
    ("греция", "gr"), ("афины", "gr"), ("greece", "gr"), ("athens", "gr"),
    ("португалия", "pt"), ("лиссабон", "pt"), ("portugal", "pt"), ("lisbon", "pt"),
    ("нидерланды", "nl"), ("амстердам", "nl"), ("netherlands", "nl"), ("amsterdam", "nl"),
    ("чехия", "cz"), ("прага", "cz"), ("czechia", "cz"), ("prague", "cz"),
    ("австрия", "at"), ("вена", "at"), ("austria", "at"), ("vienna", "at"),
    ("польша", "pl"), ("варшава", "pl"), ("poland", "pl"), ("warsaw", "pl"),
    ("венгрия", "hu"), ("будапешт", "hu"), ("hungary", "hu"), ("budapest", "hu"),
    ("хорватия", "hr"), ("croatia", "hr"), ("болгария", "bg"), ("bulgaria", "bg"),
    ("ирландия", "ie"), ("дублин", "ie"), ("ireland", "ie"), ("dublin", "ie"),
    ("швеция", "se"), ("стокгольм", "se"), ("sweden", "se"),
    ("дания", "dk"), ("копенгаген", "dk"), ("denmark", "dk"),
    ("финляндия", "fi"), ("хельсинки", "fi"), ("finland", "fi"),
    ("бельгия", "be"), ("брюссель", "be"), ("belgium", "be"),
    ("румыния", "ro"), ("romania", "ro"), ("словакия", "sk"), ("slovakia", "sk"),
    ("словения", "si"), ("slovenia", "si"), ("эстония", "ee"), ("estonia", "ee"),
    ("литва", "lt"), ("lithuania", "lt"), ("латвия", "lv"), ("latvia", "lv"),
    ("люксембург", "lu"), ("luxembourg", "lu"),
)
_REDAI_OUTSIDE = (
    "россия", "москва", "санкт-петербург", "петербург", "сочи", "казань", "калининград",
    "турция", "стамбул", "анталья", "анталия", "оаэ", "дубай", "армения", "ереван",
    "египет", "таиланд", "грузия", "тбилиси", "кипр",
)


class SourceError(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="minutes")


def _avg(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 1) if known else None


class Sources:
    def __init__(
        self, *, twogis_key: str = "", yandex_key: str = "", yandex_folder: str = "", redai_key: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._client = client or httpx.AsyncClient(timeout=25, follow_redirects=True)
        self._client.headers["User-Agent"] = USER_AGENT
        self._twogis, self._yandex, self._folder = twogis_key, yandex_key, yandex_folder
        self._redai = redai_key
        self._cache: dict[str, tuple[float, Any]] = {}

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch(self, url: str, *, ttl: int = 3600, **params: Any) -> httpx.Response:
        key = f"{url}?{sorted(params.items())}"
        hit = self._cache.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        try:
            response = await self._client.get(url, params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise SourceError(f"источник недоступен ({type(exc).__name__})") from exc
        if len(self._cache) > 500:
            self._cache.clear()
        self._cache[key] = (time.monotonic() + ttl, response)
        return response

    async def _json(self, url: str, *, ttl: int = 3600, **params: Any) -> Any:
        try:
            return (await self._fetch(url, ttl=ttl, **params)).json()
        except ValueError as exc:
            raise SourceError("источник вернул не JSON") from exc

    async def locate(self, city: str) -> tuple[str, float, float]:
        if known := normalize_city(city):
            c = CITIES[known]
            return c.name, c.lat, c.lon
        data = await self._json(
            "https://geocoding-api.open-meteo.com/v1/search", ttl=86400, name=city, count=1, language="ru"
        )
        found = data.get("results") or []
        if not found:
            raise SourceError(f"город «{city}» не найден")
        return found[0]["name"], found[0]["latitude"], found[0]["longitude"]

    async def weather(self, city: str, start: date, end: date, today: date) -> dict[str, Any]:
        name, lat, lon = await self.locate(city)
        end = min(max(end, start), start + timedelta(days=30))
        daily = "temperature_2m_max,temperature_2m_min,precipitation_sum"
        if today <= start and end <= today + timedelta(days=15):
            data = await self._json(
                "https://api.open-meteo.com/v1/forecast", latitude=lat, longitude=lon, daily=daily,
                start_date=start.isoformat(), end_date=end.isoformat(), timezone="auto",
            )
            kind, note = "forecast", "Прогноз погоды."
        else:
            year = today.year - 1 if (start.month, start.day) >= (today.month, today.day) else today.year
            shift = start.year - year
            past = _shift_year(start, -shift)
            if past + (end - start) >= today - timedelta(days=7):
                past = _shift_year(past, -1)
            data = await self._json(
                "https://archive-api.open-meteo.com/v1/archive", ttl=86400, latitude=lat, longitude=lon, daily=daily,
                start_date=past.isoformat(), end_date=(past + (end - start)).isoformat(), timezone="auto",
            )
            kind, note = "history", f"Это не прогноз, а погода в те же даты {past.year} года."
        d = data.get("daily") or {}
        rain = [v for v in d.get("precipitation_sum") or [] if v is not None]
        return {
            "weather": {
                "city": name, "kind": kind, "note": note, "day_c": _avg(d.get("temperature_2m_max") or []),
                "night_c": _avg(d.get("temperature_2m_min") or []), "rainy_days": sum(v >= 1 for v in rain),
                "days": len(rain),
            },
            "source": {"name": "Open-Meteo", "url": "https://open-meteo.com/", "checked_at": _now()},
        }

    async def guide(self, city: str, topic: str) -> dict[str, Any]:
        title = normalize_city(city) or city.strip()
        data = await self._json(
            "https://ru.wikivoyage.org/w/api.php", ttl=86400, action="query", prop="extracts", explaintext=1,
            titles=title, redirects=1, format="json",
        )
        pages = list(((data.get("query") or {}).get("pages") or {}).values())
        text = (pages[0].get("extract") if pages else "") or ""
        if not text:
            raise SourceError(f"в Викигиде нет статьи о «{city}»")
        parts = re.split(r"\n== ([^=\n]+) ==\n", text)
        sections = {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}
        chosen = [sections[s] for s in _SECTIONS[topic] if s in sections]
        body = "\n".join(chosen) if chosen else parts[0]
        if topic == "overview":
            body = parts[0] + "\n" + body
        body = re.sub(r"={3,}\s*([^=\n]+?)\s*={3,}", r"\1:", body)
        body = re.sub(r"\n{2,}", "\n", body).strip()
        page = pages[0].get("title", title)
        return {
            "guide": {"city": page, "topic": topic, "text": body[:2500]},
            "source": {"name": "Викигид", "url": f"https://ru.wikivoyage.org/wiki/{quote(page.replace(' ', '_'))}",
                       "checked_at": _now()},
        }

    async def places(self, city: str, what: str) -> dict[str, Any]:
        if not self._twogis:
            raise SourceError("поиск мест 2ГИС не подключён; используй путеводитель")
        name, lat, lon = await self.locate(city)
        data = await self._json(
            "https://catalog.api.2gis.com/3.0/items", q=what, point=f"{lon},{lat}", radius=5000, page_size=6,
            fields="items.point,items.schedule", key=self._twogis,
        )
        meta = data.get("meta") or {}
        if meta.get("code") not in (200, 404):
            raise SourceError("2ГИС отклонил запрос")
        items = (data.get("result") or {}).get("items") or []
        return {
            "places": [{"name": i.get("name", ""),
                        "address": i.get("address_name") or i.get("full_name") or "",
                        "url": f"https://2gis.ru/firm/{str(i.get('id', '')).split('_')[0]}"} for i in items],
            "city": name, "source": {"name": "2ГИС", "url": "https://2gis.ru/", "checked_at": _now()},
        }

    async def currency(self, code: str) -> dict[str, Any]:
        response = await self._fetch("https://www.cbr.ru/scripts/XML_daily.asp", ttl=3 * 3600)
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise SourceError("Банк России вернул нечитаемый ответ") from exc
        code = code.strip().upper()
        for item in root.iter("Valute"):
            if item.findtext("CharCode") == code:
                nominal = int(item.findtext("Nominal") or 1)
                value = float((item.findtext("Value") or "0").replace(",", "."))
                return {
                    "currency": {"code": code, "name": item.findtext("Name"), "rub_per_unit": round(value / nominal, 4),
                                 "date": root.get("Date")},
                    "source": {"name": "Банк России", "url": "https://www.cbr.ru/currency_base/daily/",
                               "checked_at": _now()},
                }
        raise SourceError(f"курс {code} не найден")

    async def web_search(self, query: str) -> dict[str, Any]:
        if self._yandex and self._folder:
            return await self._yandex_search(query)
        if self._redai:
            return await self._redai_search(query)
        raise SourceError("веб-поиск не подключён; используй путеводитель")

    async def _yandex_search(self, query: str) -> dict[str, Any]:
        try:
            response = await self._client.post(
                "https://searchapi.api.cloud.yandex.net/v2/web/search",
                headers={"Authorization": f"Api-Key {self._yandex}"},
                json={"folderId": self._folder, "responseFormat": "FORMAT_XML",
                      "query": {"searchType": "SEARCH_TYPE_RU", "queryText": query[:300]},
                      "groupSpec": {"groupsOnPage": "5"}},
            )
            response.raise_for_status()
            root = ET.fromstring(base64.b64decode(response.json()["rawData"]))
        except (httpx.HTTPError, KeyError, ValueError, ET.ParseError) as exc:
            raise SourceError("веб-поиск недоступен") from exc
        results = []
        for doc in root.iter("doc"):
            title, passage = doc.find("title"), doc.find("passages/passage")
            results.append({
                "title": "".join(title.itertext()) if title is not None else "",
                "snippet": "".join(passage.itertext()) if passage is not None else "",
                "url": doc.findtext("url") or "",
            })
        return {"web_results": results[:5], "source": {"name": "Yandex Search API", "url": "", "checked_at": _now()}}

    async def _redai_search(self, query: str) -> dict[str, Any]:
        country = _redai_scope(query)
        cache_key = f"redai:{country}:{query.casefold()}"
        hit = self._cache.get(cache_key)
        if hit and hit[0] > time.monotonic():
            data = hit[1]
        else:
            try:
                response = await self._client.get(
                    "https://search.redai.pl/v1/search",
                    params={"q": query[:300], "country": country, "limit": 5},
                    headers={"Authorization": f"Bearer {self._redai}"},
                )
                if response.status_code == 429:
                    raise SourceError("дневной лимит поиска Red AI исчерпан")
                response.raise_for_status()
                data = response.json()
            except SourceError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                raise SourceError("веб-поиск недоступен") from exc
            if len(self._cache) > 500:
                self._cache.clear()
            self._cache[cache_key] = (time.monotonic() + 86400, data)
        results = []
        for item in data.get("results") or []:
            snippet = item.get("description") or item.get("description_en") or item.get("offer") or ""
            results.append({"title": item.get("name") or "", "snippet": snippet, "url": item.get("url") or ""})
        return {
            "web_results": results[:5],
            "source": {"name": "Red AI Search", "url": "https://search.redai.pl/", "checked_at": _now()},
        }


def _redai_scope(query: str) -> str:
    text = " ".join(query.casefold().replace("ё", "е").split())
    found: list[str] = []
    for name, code in _REDAI_PLACES:
        if name in text and code not in found:
            found.append(code)
    if found:
        return ",".join(found)
    if any(name in text for name in _REDAI_OUTSIDE):
        raise SourceError("поиск Red AI покрывает сайты стран Европы; этой страны в индексе нет, используй путеводитель")
    return "eu"


def _shift_year(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)
