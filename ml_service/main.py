"""HTTP-слой ML-сервиса: чат, история, веб-интерфейс, health."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from ml_service.core.logging import configure_logging, get_logger
from ml_service.core.tracing import configure_langfuse, shutdown_langfuse
from ml_service.graph.builder import build_graph
from ml_service.guards.chain import GuardChain, InjectionGuard
from ml_service.history import HistoryRepository
from ml_service.llm.gateway import LLMGateway
from ml_service.pipeline import AssistantResult, Pipeline
from ml_service.settings import Settings, get_settings

log = get_logger("api")
_INDEX = Path(__file__).parent / "static" / "index.html"


class ChatRequest(BaseModel):
    user_id: int = Field(gt=0)
    message_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4000)
    timezone_offset: int = Field(default=3, ge=-12, le=14)


def create_app(settings: Settings | None = None, gateway: LLMGateway | None = None) -> FastAPI:
    settings = settings or get_settings()
    gateway = gateway or LLMGateway(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings)
        configure_langfuse(settings)
        if not settings.gigachat_credentials:
            log.warning("gigachat_credentials_missing", hint="заполните GIGACHAT_CREDENTIALS в .env")
        history = await HistoryRepository.create(settings.history_database_url)
        guards = GuardChain([InjectionGuard(gateway)] if settings.injection_guard_enabled else [])
        app.state.history = history
        app.state.pipeline = Pipeline(settings=settings, graph=build_graph(gateway), history=history, guards=guards)
        try:
            yield
        finally:
            await history.close()
            shutdown_langfuse()

    app = FastAPI(title="Travel ML service", version="0.1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_INDEX)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "llm_configured": bool(settings.gigachat_credentials)}

    @app.post("/api/v1/chat")
    async def chat(request: Request, body: ChatRequest) -> AssistantResult:
        try:
            return await request.app.state.pipeline.run_once(**body.model_dump())
        except Exception as exc:
            log.exception("chat_failed", error_type=type(exc).__name__)
            detail = "Сейчас не получилось обработать сообщение. Попробуйте чуть позже."
            if not settings.gigachat_credentials:
                detail = "Не задан ключ GigaChat: заполните GIGACHAT_CREDENTIALS в .env и перезапустите сервис."
            raise HTTPException(status_code=502, detail=detail) from exc

    @app.get("/api/v1/history")
    async def history(request: Request, user_id: int) -> list[dict[str, Any]]:
        messages = await request.app.state.history.recent(user_id, 50)
        return [{"role": m.role, "text": m.content, "widgets": m.widgets} for m in messages]

    Instrumentator(excluded_handlers=["/metrics", "/healthz"]).instrument(app).expose(app, include_in_schema=False)
    return app
