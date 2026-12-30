"""HTTP-слой ML-сервиса: чат, история, веб-интерфейс, health."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from core_service import auth
from ml_service import fast_path
from ml_service.calendar import trip_ics
from ml_service.core.logging import configure_logging, get_logger
from ml_service.core.tracing import configure_langfuse, shutdown_langfuse
from ml_service.graph.builder import build_graph
from ml_service.guards.chain import GuardChain, InjectionGuard
from ml_service.history import HistoryRepository
from ml_service.llm.gateway import LLMGateway
from ml_service.pipeline import AssistantResult, Pipeline, TripNotFound
from ml_service.settings import Settings, get_settings
from ml_service.tools.mcp_client import call_tool

log = get_logger("api")
_INDEX = Path(__file__).parent / "static" / "index.html"


class ChatRequest(BaseModel):
    user_id: int = Field(gt=0)
    message_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4000)
    timezone_offset: int = Field(default=3, ge=-12, le=14)


class ActionRequest(BaseModel):
    user_id: int = Field(gt=0)
    message_id: str = Field(min_length=1, max_length=64)
    action: Literal["cheaper", "comfort", "later", "rollback", "pin_hotel", "unpin_hotel", "apply", "recheck"]
    trip_id: int | None = Field(default=None, gt=0)
    revision: int | None = Field(default=None, gt=0)
    preview_id: int | None = Field(default=None, gt=0)
    option: int = Field(default=1, ge=1, le=3)
    offer_id: int | None = Field(default=None, gt=0)
    timezone_offset: int = Field(default=3, ge=-12, le=14)


def create_app(settings: Settings | None = None, gateway: LLMGateway | None = None) -> FastAPI:
    settings = settings or get_settings()
    gateway = gateway or LLMGateway(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings)
        configure_langfuse(settings)
        if not settings.gigachat_credentials and not (settings.yandex_search_api_key and settings.yandex_search_folder_id):
            log.warning("llm_credentials_missing", hint="заполните GIGACHAT_CREDENTIALS или ключ Yandex AI Studio")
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
        yandex = bool(settings.yandex_search_api_key and settings.yandex_search_folder_id)
        return {"status": "ok", "llm_configured": bool(settings.gigachat_credentials) or yandex,
                "llm": "gigachat" if settings.gigachat_credentials else ("yandex" if yandex else "")}

    def authorize(request: Request, user_id: int) -> None:
        if not settings.auth_secret:
            return
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        owner = auth.read_token(settings.auth_secret, token) if scheme.lower() == "bearer" else None
        if owner is None:
            raise HTTPException(status_code=401, detail="Нужен токен доступа.")
        if owner != user_id:
            raise HTTPException(status_code=403, detail="Нет доступа к данным этого пользователя.")

    @app.post("/api/v1/chat")
    async def chat(request: Request, body: ChatRequest) -> AssistantResult:
        authorize(request, body.user_id)
        try:
            return await request.app.state.pipeline.run_once(**body.model_dump())
        except Exception as exc:
            log.exception("chat_failed", error_type=type(exc).__name__)
            detail = "Сейчас не получилось обработать сообщение. Попробуйте чуть позже."
            yandex = settings.yandex_search_api_key and settings.yandex_search_folder_id
            if not settings.gigachat_credentials and not yandex:
                detail = "Не задан ключ модели: GigaChat или Yandex AI Studio. Перезапустите сервис после настройки."
            raise HTTPException(status_code=502, detail=detail) from exc

    @app.post("/api/v1/action")
    async def action(request: Request, body: ActionRequest) -> AssistantResult:
        authorize(request, body.user_id)
        pipeline: Pipeline = request.app.state.pipeline
        try:
            if body.action == "recheck":
                if body.offer_id is None:
                    raise HTTPException(status_code=422, detail="Не указан тур.")
                return await pipeline.recheck_offer(user_id=body.user_id, message_id=body.message_id,
                                                    offer_id=body.offer_id)
            if body.trip_id is None or body.revision is None:
                raise HTTPException(status_code=422, detail="Не указана поездка.")
            if body.action == "apply":
                if body.preview_id is None:
                    raise HTTPException(status_code=422, detail="Не указан предпросмотр.")
                command = fast_path.Command("trip_preview_apply", {"preview_id": body.preview_id, "option": body.option},
                                            label=f"Применить вариант {body.option}")
            else:
                command = fast_path.ACTIONS[body.action]
            return await pipeline.run_action(
                user_id=body.user_id, message_id=body.message_id, command=command, trip_id=body.trip_id,
                revision=body.revision, timezone_offset=body.timezone_offset,
            )
        except HTTPException:
            raise
        except TripNotFound as exc:
            raise HTTPException(status_code=404, detail="Поездка не найдена.") from exc
        except Exception as exc:
            log.exception("action_failed", error_type=type(exc).__name__)
            raise HTTPException(status_code=502, detail="Не получилось выполнить действие. Попробуйте чуть позже.") from exc

    @app.get("/api/v1/trips/{trip_id}/calendar.ics")
    async def calendar(request: Request, trip_id: int, user_id: int) -> Response:
        authorize(request, user_id)
        tools = await request.app.state.pipeline.tools_for(user_id)
        trip = (await call_tool(tools["trip_get"], {"trip_id": trip_id}, call_id="ics", config={})).get("trip")
        if trip is None:
            raise HTTPException(status_code=404, detail="Поездка не найдена.")
        return Response(trip_ics(trip), media_type="text/calendar; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="trip-{trip_id}.ics"'})

    @app.get("/api/v1/history")
    async def history(request: Request, user_id: int) -> list[dict[str, Any]]:
        authorize(request, user_id)
        messages = await request.app.state.history.recent(user_id, 50)
        return [{"role": m.role, "text": m.content, "widgets": m.widgets} for m in messages]

    Instrumentator(excluded_handlers=["/metrics", "/healthz"]).instrument(app).expose(app, include_in_schema=False)
    return app
