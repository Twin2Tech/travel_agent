"""Локальный запуск обоих сервисов одной командой: `uv run python run.py`."""
from __future__ import annotations

import asyncio
import contextlib

import uvicorn

from core_service.main import create_app as create_core
from ml_service.main import create_app as create_ml


async def main() -> None:
    servers = [
        uvicorn.Server(uvicorn.Config(create_core(), host="127.0.0.1", port=8100, log_config=None)),
        uvicorn.Server(uvicorn.Config(create_ml(), host="127.0.0.1", port=8000, log_config=None)),
    ]
    print("Чат: http://127.0.0.1:8000  (Ctrl+C — остановить)")
    tasks = [asyncio.create_task(server.serve()) for server in servers]
    # Если один сервис не поднялся или остановлен, второй без него бесполезен.
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for server in servers:
        server.should_exit = True
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
