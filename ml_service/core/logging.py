"""structlog: читаемый вывод локально, JSON в контейнере. Контекст запроса — через contextvars."""
from __future__ import annotations

import logging
import re
import sys
from typing import Any

import structlog

from ml_service.settings import Settings

_SECRET_RE = re.compile(r"((?:sig|token|key|api_key|credentials)=)[^&\s'\"]+", re.IGNORECASE)


def redact(_: Any, __: str, event: dict[str, Any]) -> dict[str, Any]:
    """Не выпускать подписи и ключи из адресов в логи."""
    for name, value in event.items():
        if isinstance(value, str) and "=" in value:
            event[name] = _SECRET_RE.sub(r"\1***", value)
    return event


def configure_logging(settings: Settings) -> None:
    shared: list[Any] = [
        redact,
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    renderer = (
        structlog.processors.JSONRenderer(ensure_ascii=False) if settings.log_json
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )
    tail = [structlog.processors.format_exc_info, renderer] if settings.log_json else [renderer]
    handler = logging.StreamHandler()
    handler.setFormatter(structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *tail],
    ))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level.upper())
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Журнал доступа uvicorn пишет query-строку целиком, вместе с подписью MCP.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def get_logger(name: str) -> Any:
    return structlog.stdlib.get_logger(name)
