"""Единая точка доступа к GigaChat: клиенты по ролям, общий лимит параллелизма, ретраи."""
from __future__ import annotations

import asyncio
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_gigachat import GigaChat
from pydantic import BaseModel

from ml_service.core.logging import get_logger
from ml_service.llm.yandex import YandexChat
from ml_service.settings import Settings

log = get_logger("llm")
Schema = TypeVar("Schema", bound=BaseModel)

RETRY_DELAYS = (1.0, 3.0)
_RETRYABLE = frozenset({"RateLimitError", "ServerError", "ConnectError", "ReadTimeout"})


class LLMGateway:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._clients: dict[tuple[str, float], BaseChatModel] = {}
        self._semaphore = asyncio.Semaphore(max(1, settings.gigachat_max_concurrent))

    def for_role(self, role: str) -> BaseChatModel:
        """Роли: guard, classifier, subagent:<домен>, reviewer, aggregator."""
        s = self._settings
        model = {"classifier": s.gigachat_classifier_model, "aggregator": s.gigachat_aggregator_model}.get(role)
        is_text = role in ("aggregator", "subagent:advisor")
        key = (model or s.gigachat_model, s.gigachat_text_temperature if is_text else s.gigachat_strict_temperature)
        if key not in self._clients:
            self._clients[key] = self._build(*key)
        return self._clients[key]

    async def invoke(
        self, runnable: Any, messages: list[BaseMessage], config: RunnableConfig | None = None
    ) -> Any:
        """Вызов под общим семафором с повтором транзиентных ошибок (429/5xx/сеть)."""
        for attempt, delay in enumerate((*RETRY_DELAYS, None), start=1):
            try:
                async with self._semaphore:
                    return await runnable.ainvoke(messages, config=config)
            except Exception as exc:
                if delay is None or type(exc).__name__ not in _RETRYABLE:
                    raise
                log.warning("llm_retry", attempt=attempt, error_type=type(exc).__name__)
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def structured(
        self, role: str, schema: type[Schema], messages: list[BaseMessage], config: RunnableConfig | None = None
    ) -> Schema:
        """Ответ строго по pydantic-схеме; кривой ответ модели — исключение, а не догадка."""
        llm = self.for_role(role).with_structured_output(schema, include_raw=True, method="function_calling")
        raw = await self.invoke(llm, messages, config)
        if raw.get("parsing_error") is not None or not isinstance(raw.get("parsed"), schema):
            raise ValueError(f"{role}: structured output parsing failed: {raw.get('parsing_error')}")
        return raw["parsed"]

    def _build(self, model: str, temperature: float) -> BaseChatModel:
        s = self._settings
        if not s.gigachat_credentials:
            if s.yandex_search_api_key and s.yandex_search_folder_id:
                return YandexChat(
                    api_key=s.yandex_search_api_key, folder_id=s.yandex_search_folder_id, model=s.yandex_model,
                    temperature=temperature, timeout=s.gigachat_timeout_seconds,
                )
            raise RuntimeError("Не задан ключ модели: GIGACHAT_CREDENTIALS или ключ Yandex AI Studio")
        optional = {
            "base_url": s.gigachat_base_url, "auth_url": s.gigachat_auth_url,
            "ca_bundle_file": s.gigachat_ca_bundle_file,
        }
        return GigaChat(
            credentials=s.gigachat_credentials, scope=s.gigachat_scope, model=model, temperature=temperature,
            verify_ssl_certs=s.gigachat_verify_ssl, timeout=s.gigachat_timeout_seconds,
            **{k: v for k, v in optional.items() if v},
        )
