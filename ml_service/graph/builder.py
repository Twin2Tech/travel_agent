"""Сборка графа.

    START → context_fetch → classifier
              ├─ travelers → context_refetch → transport / hotels / tours / planner / advisor
              ├─ transport / hotels / tours / planner / advisor   (параллельно)
              └─ aggregator для small talk
                    ↓
          preference_review → aggregator → validator ─(одна регенерация)→ aggregator
                                               └→ END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ml_service.graph.nodes.aggregator import make_aggregator_node
from ml_service.graph.nodes.classifier import make_classifier_node
from ml_service.graph.nodes.context_fetch import context_fetch
from ml_service.graph.nodes.preference_review import make_preference_review_node
from ml_service.graph.nodes.router import (
    PARALLEL_DOMAINS,
    after_travelers,
    after_validator,
    initial_targets,
    remaining_targets,
)
from ml_service.graph.nodes.validator import validator
from ml_service.graph.state import GraphState
from ml_service.graph.subagents.factory import make_subagent_node
from ml_service.llm.gateway import LLMGateway


def build_graph(gateway: LLMGateway) -> CompiledStateGraph:
    graph = StateGraph(GraphState)
    graph.add_node("context_fetch", context_fetch)
    graph.add_node("context_refetch", context_fetch)
    graph.add_node("classifier", make_classifier_node(gateway))
    for domain in ("travelers", *PARALLEL_DOMAINS):
        graph.add_node(domain, make_subagent_node(domain, gateway))
    graph.add_node("preference_review", make_preference_review_node(gateway))
    graph.add_node("aggregator", make_aggregator_node(gateway))
    graph.add_node("validator", validator)

    graph.add_edge(START, "context_fetch")
    graph.add_edge("context_fetch", "classifier")
    graph.add_conditional_edges("classifier", initial_targets, ["travelers", *PARALLEL_DOMAINS, "aggregator"])
    graph.add_conditional_edges("travelers", after_travelers, ["context_refetch", "aggregator"])
    graph.add_conditional_edges("context_refetch", remaining_targets, [*PARALLEL_DOMAINS, "aggregator"])
    for domain in PARALLEL_DOMAINS:
        graph.add_edge(domain, "preference_review")
    graph.add_edge("preference_review", "aggregator")
    graph.add_edge("aggregator", "validator")
    graph.add_conditional_edges("validator", after_validator, {"aggregator": "aggregator", "end": END})
    return graph.compile()
