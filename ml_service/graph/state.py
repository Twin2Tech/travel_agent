"""Общее состояние графа и таблица «интент → домен»."""
from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage

Domain = Literal["travelers", "transport", "hotels", "tours", "planner", "advisor"]
Operation = Literal["create", "update", "delete", "read", "mixed", "preview"]
Intent = Literal[
    "travelers_update", "travelers_query", "ticket_search", "hotel_search", "tour_search",
    "trip_create", "trip_update", "trip_preview", "trip_delete", "trip_query", "travel_advice", "small_talk", "unknown",
]

# Операция однозначно следует из интента везде, кроме travelers_update.
INTENTS: dict[Intent, tuple[Domain | None, Operation]] = {
    "travelers_update": ("travelers", "mixed"),
    "travelers_query": ("travelers", "read"),
    "ticket_search": ("transport", "read"),
    "hotel_search": ("hotels", "read"),
    "tour_search": ("tours", "read"),
    "trip_create": ("planner", "create"),
    "trip_update": ("planner", "update"),
    "trip_preview": ("planner", "preview"),
    "trip_delete": ("planner", "delete"),
    "trip_query": ("planner", "read"),
    "travel_advice": ("advisor", "read"),
    "small_talk": (None, "read"),
    "unknown": (None, "read"),
}


class ToolResult(TypedDict, total=False):
    op: str
    ok: bool
    args: dict[str, Any]
    data: dict[str, Any]  # ответ бэкенда как есть — единственный источник цен для ответа
    reason: str


class SubAgentOutput(TypedDict, total=False):
    domain: Domain
    operation: Operation
    summary_ru: str
    results: list[ToolResult]
    ok: bool
    needs_clarification: bool
    error: str | None


class UserContext(TypedDict, total=False):
    group: dict[str, Any] | None
    trip: dict[str, Any] | None


def merge_outputs(
    a: dict[Domain, SubAgentOutput] | None, b: dict[Domain, SubAgentOutput] | None
) -> dict[Domain, SubAgentOutput]:
    """Редьюсер для параллельных веток: каждая пишет только свой домен."""
    return {**(a or {}), **(b or {})}


class GraphState(TypedDict, total=False):
    user_text: str
    history: list[BaseMessage]
    intents: list[Intent]
    routes: dict[Domain, Operation]
    context: UserContext
    subagent_outputs: Annotated[dict[Domain, SubAgentOutput], merge_outputs]
    review_notes: list[str]
    answer: str
    validation_reasons: list[str]
    regen_attempted: bool


def intents_to_routes(intents: list[Intent]) -> dict[Domain, Operation]:
    """Свернуть интенты в маршруты; разные операции одного домена дают mixed."""
    routes: dict[Domain, Operation] = {}
    for intent in intents:
        domain, operation = INTENTS[intent]
        if domain is None:
            continue
        routes[domain] = operation if routes.get(domain, operation) == operation else "mixed"
    return routes
