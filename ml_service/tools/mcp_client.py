"""Загрузка MCP-тулов core-сервиса и разбор их ответов."""
from __future__ import annotations

import json
from datetime import timedelta
from typing import Any
from urllib.parse import urlencode

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from core_service import auth
from ml_service.core.logging import get_logger
from ml_service.settings import Settings
from ml_service.tools.domains import RESEARCH_TOOLS, all_tool_names

log = get_logger("mcp")
_SERVER = "travel-core"


class ToolCallError(RuntimeError):
    """Тул вернул техническую ошибку или нечитаемый ответ."""


async def load_tools(
    settings: Settings, *, user_id: int, timezone_offset: int, request_id: str = ""
) -> dict[str, BaseTool]:
    params: dict[str, Any] = {"user_id": user_id, "timezone_offset": timezone_offset}
    if settings.auth_secret:
        params["sig"] = auth.sign(settings.auth_secret, "mcp", user_id)
    if request_id:
        params["request_id"] = request_id
    query = urlencode(params)
    client = MultiServerMCPClient({_SERVER: {
        "url": f"{settings.mcp_base_url}?{query}",
        "transport": "streamable_http",
        "timeout": timedelta(seconds=settings.mcp_request_timeout_seconds),
    }})
    tools = {tool.name: tool for tool in await client.get_tools(server_name=_SERVER)}
    if missing := all_tool_names() - tools.keys():
        log.warning("mcp_tools_missing", missing=sorted(missing))
    if settings.research_mcp_url:
        tools |= await _research_tools(settings.research_mcp_url)
    return tools


_research_cache: dict[str, dict[str, BaseTool]] = {}


async def _research_tools(url: str) -> dict[str, BaseTool]:
    """Справочные инструменты общие для всех пользователей; их отсутствие не мешает планированию."""
    if url in _research_cache:
        return _research_cache[url]
    client = MultiServerMCPClient({"travel-research": {
        "url": url, "transport": "streamable_http", "timeout": timedelta(seconds=45),
    }})
    try:
        found = {t.name: t for t in await client.get_tools() if t.name in RESEARCH_TOOLS}
    except Exception as exc:
        log.warning("research_unavailable", error_type=type(exc).__name__)
        return {}
    _research_cache[url] = found
    return found


async def call_tool(tool: BaseTool, args: dict[str, Any], *, call_id: str, config: RunnableConfig) -> dict[str, Any]:
    """Вызвать тул и вернуть JSON-объект ответа бэкенда."""
    result = await tool.ainvoke({"name": tool.name, "args": args, "id": call_id, "type": "tool_call"}, config=config)
    content = result.content if isinstance(result, ToolMessage) else result
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if isinstance(result, ToolMessage) and result.status == "error":
        raise ToolCallError(str(content))
    try:
        data = json.loads(content) if isinstance(content, str) else content
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"не JSON: {content[:200]}") from exc
    if not isinstance(data, dict):
        raise ToolCallError(f"ожидался объект, получено {type(data).__name__}")
    return data
