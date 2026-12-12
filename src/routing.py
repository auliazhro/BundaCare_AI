"""Conditional-edge routers (docs/DOKUMENTASI.md section 4)."""
from typing import Literal

from src.config import CONFIDENCE_THRESHOLD, MAX_REVISIONS
from src.nodes import route_screening  # Agent 1's router, reused as-is
from src.safety import group_issues_by_agent
from src.state import MaternalState


__all__ = ["route_screening", "route_risk", "route_safety", "ADVISOR_NODES"]

RISK_ROUTES = {"high risk": "emergency", "mid risk": "monitoring", "low risk": "routine"}
# Node names match the keys of safety.group_issues_by_agent.
ADVISOR_NODES = ("clinical_advisor", "nutrition_advisor")


def route_risk(state: MaternalState) -> Literal["review", "emergency", "monitoring", "routine"]:
    risk = state.get("risk_level")
    confidence = state.get("confidence")
    # Written as "not >=" so NaN and None also go to review.
    is_confident = isinstance(confidence, (int, float)) and confidence >= CONFIDENCE_THRESHOLD
    if state.get("needs_review") or risk not in RISK_ROUTES or not is_confident:
        return "review"
    return RISK_ROUTES[risk]


def route_safety(state: MaternalState) -> Literal["report", "fallback"] | list[str]:
    """Passed -> report; out of revisions -> fallback; otherwise revise in parallel,
    but only the advisors whose parts have issues (Agent 6's group_issues_by_agent)."""
    if state.get("safety_passed"):
        return "report"
    if state.get("revision_count", 0) >= MAX_REVISIONS:
        return "fallback"
    grouped = group_issues_by_agent(state.get("safety_issues") or [])
    return [name for name in ADVISOR_NODES if grouped[name]] or list(ADVISOR_NODES)
