"""BundaCare AI StateGraph (docs/pembagian_agent.md section 2).

Patterns: sequential (screening -> classifier), conditional routing (3 routers),
parallel fan-out/fan-in (Agent 3 + Agent 5 -> Agent 6) and a cyclic revision loop
that re-runs only the advisors whose parts failed the safety check.

Agent 4 (retriever) is not in the graph yet; it will sit between the pathway
nodes and the two advisors (both already read guideline_context).
"""
from langgraph.graph import END, START, StateGraph

from src.agent_2_classifier import classify_risk
from src.agent_3_advisor import clinical_advisor_node
from src.agent_5_nutrition import nutrition_advisor_node
from src.nodes import screen_data
from src.routing import ADVISOR_NODES, route_risk, route_safety, route_screening
from src.state import FIRST_NODE, MaternalState
from src.support_nodes import (
    emergency_node,
    fallback_node,
    monitoring_node,
    report_node,
    review_node,
    routine_node,
    safety_check_node,
)


# Fields written later in a run. Cleared at the start of every run so a re-run
# on the same thread (e.g. LangGraph Studio) does not inherit the previous result.
PER_RUN_RESET = {
    "risk_level": None,
    "probabilities": None,
    "confidence": None,
    "model_info": None,
    "needs_review": None,
    "review_reason": None,
    "care_pathway": None,
    "alert_message": None,
    "guideline_context": None,
    "recommendation": None,
    "advisor_modes": None,
    "revision_count": 0,
    "safety_passed": None,
    "safety_issues": None,
    "final_report": None,
}


def screening_node(state: MaternalState) -> dict:
    # Wraps Agent 1 without touching its logic: resets per-run fields and adds the trace entry.
    return {**PER_RUN_RESET, **screen_data(state), "trace": [FIRST_NODE]}


def build_graph(checkpointer=None):
    builder = StateGraph(MaternalState)

    builder.add_node(FIRST_NODE, screening_node)
    builder.add_node("classifier", classify_risk)
    builder.add_node("review", review_node)
    builder.add_node("emergency", emergency_node)
    builder.add_node("monitoring", monitoring_node)
    builder.add_node("routine", routine_node)
    builder.add_node("clinical_advisor", clinical_advisor_node)
    builder.add_node("nutrition_advisor", nutrition_advisor_node)
    builder.add_node("safety_check", safety_check_node)
    builder.add_node("fallback", fallback_node)
    builder.add_node("report", report_node)

    builder.add_edge(START, FIRST_NODE)
    builder.add_conditional_edges(
        FIRST_NODE, route_screening, {"valid": "classifier", "invalid": "review"}
    )
    builder.add_conditional_edges(
        "classifier", route_risk, ["review", "emergency", "monitoring", "routine"]
    )
    for pathway in ("emergency", "monitoring", "routine"):
        for advisor in ADVISOR_NODES:  # fan-out: both advisors run in parallel
            builder.add_edge(pathway, advisor)
    for advisor in ADVISOR_NODES:  # fan-in: safety_check runs once both are done
        builder.add_edge(advisor, "safety_check")
    builder.add_conditional_edges(
        "safety_check", route_safety, ["report", "fallback", *ADVISOR_NODES]
    )
    builder.add_edge("fallback", "report")
    builder.add_edge("review", "report")
    builder.add_edge("report", END)

    return builder.compile(checkpointer=checkpointer)


graph = build_graph()
