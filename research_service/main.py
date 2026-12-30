"""Отдельный MCP-сервер travel-research: только чтение справочных данных из интернета.

У него нет доступа к БД поездок, поэтому внешний текст не может ничего изменить.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any, Literal

from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from core_service.mcp_server import simplify_schema
from core_service.schemas import notice
from research_service.sources import SourceError, Sources


class ResearchSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    twogis_api_key: str = ""
    yandex_search_api_key: str = ""
    yandex_search_folder_id: str = ""
    redai_api_key: str = ""


async def _safe(call: Awaitable[dict[str, Any]]) -> dict[str, Any]:
    try:
        return await call
    except SourceError as exc:
        return {"notices": [notice("warning", "SOURCE_UNAVAILABLE", f"Справочные данные недоступны: {exc}.")]}


def build_research(sources: Sources, settings: ResearchSettings) -> FastMCP:
    mcp = FastMCP(
        "travel-research", stateless_http=True, json_response=True, streamable_http_path="/",
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @mcp.tool()
    async def weather_get(
        city: Annotated[str, Field(description="Город")],
        date_from: Annotated[date, Field(description="Начало периода, ГГГГ-ММ-ДД")],
        date_to: Annotated[date | None, Field(description="Конец периода, ГГГГ-ММ-ДД")] = None,
    ) -> dict[str, Any]:
        """Погода в городе: прогноз на ближайшие две недели или наблюдения за те же даты прошлого года."""
        return await _safe(sources.weather(city, date_from, date_to or date_from, date.today()))

    @mcp.tool()
    async def destination_guide(
        city: Annotated[str, Field(description="Город или страна")],
        topic: Annotated[
            Literal["overview", "sights", "transport", "food", "safety"],
            Field(description="overview — обзор, sights — что посмотреть, transport, food — еда, safety — безопасность"),
        ] = "overview",
    ) -> dict[str, Any]:
        """Фрагмент путеводителя Викигид о месте."""
        return await _safe(sources.guide(city, topic))

    @mcp.tool()
    async def currency_rate(code: Annotated[str, Field(description="Код валюты: USD, EUR, TRY, AED")]) -> dict[str, Any]:
        """Официальный курс валюты к рублю по данным Банка России."""
        return await _safe(sources.currency(code))

    if settings.twogis_api_key:
        @mcp.tool()
        async def places_nearby(
            city: Annotated[str, Field(description="Город")],
            what: Annotated[str, Field(description="Что искать: музей, кафе, парк")],
        ) -> dict[str, Any]:
            """Найти места в городе по данным 2ГИС."""
            return await _safe(sources.places(city, what))

    yandex_ready = bool(settings.yandex_search_api_key and settings.yandex_search_folder_id)
    if yandex_ready:
        @mcp.tool()
        async def web_search(query: Annotated[str, Field(description="Поисковый запрос")]) -> dict[str, Any]:
            """Найти в интернете справочную информацию о поездке."""
            return await _safe(sources.web_search(query))
    elif settings.redai_api_key:
        @mcp.tool()
        async def web_search(query: Annotated[str, Field(description="Поисковый запрос")]) -> dict[str, Any]:
            """Найти сайты и организации в странах Европы. России, Турции и ОАЭ в индексе нет."""
            return await _safe(sources.web_search(query))

    for tool in mcp._tool_manager.list_tools():
        tool.parameters = simplify_schema(tool.parameters)
    return mcp


def create_app(settings: ResearchSettings | None = None, sources: Sources | None = None) -> FastAPI:
    settings = settings or ResearchSettings()
    sources = sources or Sources(
        twogis_key=settings.twogis_api_key, yandex_key=settings.yandex_search_api_key,
        yandex_folder=settings.yandex_search_folder_id, redai_key=settings.redai_api_key,
    )
    mcp = build_research(sources, settings)
    mcp_app = mcp.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            await sources.close()

    app = FastAPI(title="Travel research service", version="0.2.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    app.mount("/mcp", mcp_app)
    return app
