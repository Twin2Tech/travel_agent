"""Чистые функции-диспетчеры для conditional edges.

`travelers` идёт отдельной первой фазой: остальные домены стартуют после повторного
чтения контекста и видят только что записанных людей и предпочтения.
"""
from __future__ import annotations

from ml_service.graph.state import GraphState

PARALLEL_DOMAINS = ("transport", "hotels", "tours", "planner", "advisor")


def initial_targets(state: GraphState) -> list[str]:
    if "travelers" in (state.get("routes") or {}):
        return ["travelers"]
    return remaining_targets(state)


def after_travelers(state: GraphState) -> str:
    return "context_refetch" if _remaining(state) else "aggregator"


def remaining_targets(state: GraphState) -> list[str]:
    return _remaining(state) or ["aggregator"]


def after_validator(state: GraphState) -> str:
    return "aggregator" if state.get("validation_reasons") else "end"


def _remaining(state: GraphState) -> list[str]:
    routes = state.get("routes") or {}
    return [domain for domain in PARALLEL_DOMAINS if domain in routes]
