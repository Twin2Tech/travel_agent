"""Core-сервис: БД и MCP-эндпоинт /mcp/ с инструментами агента."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any

from fastapi import FastAPI
from sqlalchemy import text

from core_service.config import CoreSettings, get_settings
from core_service.db import init_db, make_engine
from core_service.mcp_server import build_mcp
from core_service.providers.aviasales import AviasalesPrices
from core_service.providers.synthetic import SyntheticProvider
from core_service.providers.tourvisor import TourvisorProvider
from core_service.seed import ensure_catalog, ensure_demo_travelers
from core_service.services.offers import OfferService


def create_app(settings: CoreSettings | None = None) -> FastAPI:
    settings = settings or get_settings()
    state: dict[str, Any] = {}
    mcp = build_mcp(lambda: state["sessions"], lambda: state["offers"], settings.auth_secret)
    mcp_app = mcp.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.core_database_url)
        state["sessions"] = await init_db(engine)
        await ensure_catalog(state["sessions"], today=date.today(), horizon=settings.catalog_horizon_days)
        if settings.seed_demo_travelers:
            await ensure_demo_travelers(state["sessions"])
        provider = (
            TourvisorProvider(settings.tourvisor_token, wait_seconds=settings.tourvisor_wait_seconds)
            if settings.tourvisor_token else SyntheticProvider(state["sessions"])
        )
        prices = AviasalesPrices(settings.travelpayouts_token) if settings.travelpayouts_token else None
        state["offers"] = OfferService(state["sessions"], provider, prices)
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            for client in (provider, prices):
                if close := getattr(client, "close", None):
                    await close()
            await engine.dispose()

    app = FastAPI(title="Travel core service", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        async with state["sessions"]() as db:
            await db.execute(text("SELECT 1"))
        return {"status": "ok"}

    app.mount("/mcp", mcp_app)
    return app
