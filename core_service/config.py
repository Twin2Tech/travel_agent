"""Настройки core-сервиса."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class CoreSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    core_database_url: str = "sqlite+aiosqlite:///./data/core.db"
    # На сколько дней вперёд держать расписание билетов и пакетных туров.
    catalog_horizon_days: int = 120
    # Завести пользователю 1 демо-семью, если у него ещё нет путешественников.
    seed_demo_travelers: bool = True
    # Общий секрет ML и core. Пусто — локальный режим без авторизации.
    auth_secret: str = ""
    # JWT-токен поискового шлюза Tourvisor. Пусто — туры берутся из синтетического каталога.
    tourvisor_token: str = ""
    tourvisor_wait_seconds: float = 15
    # Токен Travelpayouts для ориентировочных цен Aviasales Data API.
    travelpayouts_token: str = ""


@lru_cache
def get_settings() -> CoreSettings:
    return CoreSettings()
