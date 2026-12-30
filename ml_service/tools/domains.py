"""Какие MCP-тулы видит субагент в зависимости от домена и операции."""
from __future__ import annotations

from ml_service.graph.state import Domain, Operation

_TRAVELER_WRITES = ("traveler_create", "traveler_update", "traveler_delete", "preference_add", "preference_delete")

# Инструменты отдельного сервера travel-research; часть из них включается только при наличии ключей.
RESEARCH_TOOLS = ("weather_get", "destination_guide", "currency_rate", "places_nearby", "web_search")

TOOL_POLICY: dict[Domain, dict[Operation, tuple[str, ...]]] = {
    "travelers": {"read": ("traveler_list",), "mixed": ("traveler_list", *_TRAVELER_WRITES)},
    "transport": {"read": ("ticket_search", "flight_price_hints")},
    "hotels": {"read": ("hotel_search",)},
    "tours": {"read": ("tour_search", "offer_search", "offer_recheck")},
    "planner": {
        "create": ("trip_plan_create", "trip_plan_options"),
        "read": ("trip_get", "trip_list", "trip_plan_options"),
        "preview": ("trip_preview",),
        "update": ("trip_plan_update", "trip_preview", "trip_preview_apply",
                   "trip_item_replace", "trip_rollback", "ticket_search", "hotel_search", "trip_get"),
        "delete": ("trip_list", "trip_delete"),
        "mixed": (
            "trip_plan_create", "trip_plan_options", "trip_plan_update", "trip_preview", "trip_preview_apply",
            "trip_item_replace", "trip_rollback",
            "ticket_search", "hotel_search", "trip_get", "trip_list", "trip_delete",
        ),
    },
    "advisor": {"read": RESEARCH_TOOLS},
}

# Read-only набор узла context_fetch; субагентам эта подборка не передаётся.
CONTEXT_TOOLS = ("traveler_list", "trip_get")

WRITE_TOOLS = frozenset({
    *_TRAVELER_WRITES, "trip_plan_create", "trip_plan_update", "trip_item_replace", "trip_rollback", "trip_delete",
    "trip_preview_apply",
})
PLAN_TOOLS = frozenset({"trip_plan_create", "trip_plan_update", "trip_item_replace", "trip_rollback", "trip_get",
                      "trip_preview_apply"})
REVISIONED_TOOLS = frozenset({"trip_plan_update", "trip_item_replace", "trip_rollback"})


def allowed_tools(domain: Domain, operation: Operation) -> tuple[str, ...]:
    policy = TOOL_POLICY[domain]
    return policy.get(operation) or policy.get("mixed") or policy["read"]


def all_tool_names() -> frozenset[str]:
    return frozenset(
        name for policy in TOOL_POLICY.values() for names in policy.values() for name in names
        if name not in RESEARCH_TOOLS
    )
