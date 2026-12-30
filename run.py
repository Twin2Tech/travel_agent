"""Локальный запуск всех сервисов одной командой: `uv run python run.py`."""
from __future__ import annotations

import asyncio
import contextlib

import uvicorn

from core_service.main import create_app as create_core
from ml_service.main import create_app as create_ml
from ml_service.settings import get_settings
from research_service.main import create_app as create_research


async def main() -> None:
    settings = get_settings()
    if not settings.research_mcp_url:
        settings = settings.model_copy(update={"research_mcp_url": "http://127.0.0.1:8200/mcp/"})
    servers = [
        uvicorn.Server(uvicorn.Config(create_core(), host="127.0.0.1", port=8100, log_config=None)),
        uvicorn.Server(uvicorn.Config(create_research(), host="127.0.0.1", port=8200, log_config=None)),
        uvicorn.Server(uvicorn.Config(create_ml(settings), host="127.0.0.1", port=8000, log_config=None)),
    ]
    print("Чат: http://127.0.0.1:8000  (Ctrl+C — остановить)")
    tasks = [asyncio.create_task(server.serve()) for server in servers]
    # Если один сервис не поднялся или остановлен, остальные без него бесполезны.
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for server in servers:
        server.should_exit = True
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
