"""Настройки ML-сервиса."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "travel-ml-service"
    environment: str = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    # --- GigaChat ---
    gigachat_credentials: str = ""
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat-2-Max"
    gigachat_base_url: str = ""
    gigachat_auth_url: str = ""
    gigachat_verify_ssl: bool = True
    gigachat_ca_bundle_file: str = ""  # корневой сертификат НУЦ Минцифры
    gigachat_timeout_seconds: float = 120
    gigachat_max_concurrent: int = 4
    # Пустая модель роли — базовая gigachat_model.
    gigachat_classifier_model: str = ""
    gigachat_aggregator_model: str = ""
    # Маршрутизации, тулам и проверкам нужна стабильность, живому тексту — вариативность.
    gigachat_strict_temperature: float = 0.1
    gigachat_text_temperature: float = 0.7
    # Если ключа GigaChat нет, чат идёт в Yandex AI Studio тем же ключом, что и поиск.
    yandex_search_api_key: str = ""
    yandex_search_folder_id: str = ""
    yandex_model: str = "yandexgpt"

    # --- Core ---
    mcp_base_url: str = "http://127.0.0.1:8100/mcp/"
    mcp_request_timeout_seconds: float = 45
    # Справочный MCP-сервер travel-research. Пусто — советчик работает без внешних источников.
    research_mcp_url: str = ""
    # Тот же секрет, что у core. Пусто — локальный режим без авторизации.
    auth_secret: str = ""
    # Простые команды («подешевле», «верни как было») выполняются без вызовов LLM.
    fast_path_enabled: bool = True

    # --- Локальная история ---
    history_database_url: str = "sqlite+aiosqlite:///./data/history.db"
    history_context_limit: int = 8

    # --- Проверки ---
    injection_guard_enabled: bool = True
    preference_review_enabled: bool = True

    # --- Langfuse (extra `langfuse`) ---
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
