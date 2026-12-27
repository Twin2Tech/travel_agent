"""Предзагрузка группы и текущей поездки, чтобы субагенты не тратили на это вызовы."""
from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig

from ml_service.core.logging import get_logger
from ml_service.graph.state import GraphState, UserContext
from ml_service.tools.domains import CONTEXT_TOOLS
from ml_service.tools.mcp_client import call_tool

log = get_logger("context_fetch")


async def context_fetch(state: GraphState, config: RunnableConfig) -> dict[str, Any]:  # noqa: ARG001
    tools = config["configurable"]["tools"]

    async def fetch(name: str) -> dict[str, Any] | None:
        try:
            return await call_tool(tools[name], {}, call_id=f"context-{name}", config=config)
        except Exception as exc:
            log.warning("context_fetch_failed", tool=name, error_type=type(exc).__name__, error=str(exc))
            return None

    group, trip = await asyncio.gather(*(fetch(name) for name in CONTEXT_TOOLS))
    context: UserContext = {"group": group, "trip": (trip or {}).get("trip")}
    return {"context": context}
