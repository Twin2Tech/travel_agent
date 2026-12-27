"""Справочник городов: координаты нужны генератору расписания, алиасы — поиску."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    name: str
    lat: float
    lon: float
    utc_offset: int
    sea: bool = False
    rail: bool = False  # есть железнодорожное сообщение внутри каталога
    hub: bool = False  # отсюда можно начать поездку
    price_level: float = 1.0
    aliases: tuple[str, ...] = ()


CITIES: dict[str, City] = {
    city.name: city
    for city in (
        City("Москва", 55.75, 37.62, 3, rail=True, hub=True, price_level=1.3, aliases=("мск",)),
        City("Санкт-Петербург", 59.94, 30.31, 3, rail=True, hub=True, price_level=1.2,
             aliases=("питер", "спб", "петербург", "санкт петербург")),
        City("Казань", 55.79, 49.12, 3, rail=True, hub=True),
        City("Екатеринбург", 56.84, 60.61, 5, rail=True, hub=True, aliases=("екб",)),
        City("Сочи", 43.59, 39.73, 3, sea=True, rail=True, price_level=1.2, aliases=("адлер",)),
        City("Калининград", 54.71, 20.51, 2, sea=True),
        City("Минеральные Воды", 44.21, 43.14, 3, rail=True, price_level=0.9, aliases=("минводы", "мин воды")),
        City("Стамбул", 41.01, 28.98, 3, sea=True, price_level=1.2),
        City("Анталья", 36.90, 30.70, 3, sea=True, price_level=1.3, aliases=("анталия",)),
        City("Дубай", 25.20, 55.27, 4, sea=True, price_level=1.8),
        City("Ереван", 40.18, 44.51, 4, price_level=0.9),
    )
}

_LOOKUP = {
    key.casefold().replace("ё", "е"): city.name
    for city in CITIES.values()
    for key in (city.name, *city.aliases)
}


def normalize_city(raw: str) -> str | None:
    """Каноничное имя города либо None, если его нет в каталоге."""
    key = " ".join(raw.casefold().replace("ё", "е").split())
    return _LOOKUP.get(key) or _LOOKUP.get(key.replace("-", " "))
