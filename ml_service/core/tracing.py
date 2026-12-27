"""Необязательный Langfuse-трейсинг: при выключенном флаге сервис работает как без него."""
from __future__ import annotations

from typing import Any

from ml_service.core.logging import get_logger
from ml_service.settings import Settings

log = get_logger("tracing")
_client: Any | None = None


def configure_langfuse(settings: Settings) -> None:
    global _client
    if not settings.langfuse_enabled:
        return
    if not (settings.langfuse_public_key and settings.langfuse_secret_key and settings.langfuse_base_url):
        log.error("langfuse_disabled_incomplete_config")
        return
    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url, environment=settings.environment,
        )
    except Exception as exc:
        log.warning("langfuse_init_failed", error=str(exc))


def langfuse_handlers() -> list[Any]:
    if _client is None:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def shutdown_langfuse() -> None:
    if _client is not None:
        _client.shutdown()
