"""Core-сервис: БД и MCP-эндпоинт /mcp/ с инструментами агента."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI
from sqlalchemy import text

from core_service.config import CoreSettings, get_settings
from core_service.db import Sessions, init_db, make_engine
from core_service.mcp_server import build_mcp
from core_service.seed import ensure_catalog, ensure_demo_travelers


def create_app(settings: CoreSettings | None = None) -> FastAPI:
    settings = settings or get_settings()
    state: dict[str, Sessions] = {}
    mcp = build_mcp(lambda: state["sessions"])
    mcp_app = mcp.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.core_database_url)
        state["sessions"] = await init_db(engine)
        await ensure_catalog(state["sessions"], today=date.today(), horizon=settings.catalog_horizon_days)
        if settings.seed_demo_travelers:
            await ensure_demo_travelers(state["sessions"])
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            await engine.dispose()

    app = FastAPI(title="Travel core service", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        async with state["sessions"]() as db:
            await db.execute(text("SELECT 1"))
        return {"status": "ok"}

    app.mount("/mcp", mcp_app)
    return app
