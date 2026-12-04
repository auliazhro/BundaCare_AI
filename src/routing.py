"""Conditional-edge routers (docs/arsitektur.md section 3)."""
from typing import Literal

from src.config import CONFIDENCE_THRESHOLD, MAX_REVISIONS
from src.nodes import route_screening  # Agent 1's router, reused as-is
from src.state import MaternalState


__all__ = ["route_screening", "route_risk", "route_safety"]

RISK_ROUTES = {"high risk": "emergency", "mid risk": "monitoring", "low risk": "routine"}


def route_risk(state: MaternalState) -> Literal["review", "emergency", "monitoring", "routine"]:
    risk = state.get("risk_level")
    confidence = state.get("confidence")
    # Written as "not >=" so NaN and None also go to review.
    is_confident = isinstance(confidence, (int, float)) and confidence >= CONFIDENCE_THRESHOLD
    if state.get("needs_review") or risk not in RISK_ROUTES or not is_confident:
        return "review"
    return RISK_ROUTES[risk]


def route_safety(state: MaternalState) -> Literal["report", "advisor", "fallback"]:
    if state.get("safety_passed"):
        return "report"
    if state.get("revision_count", 0) < MAX_REVISIONS:
        return "advisor"
    return "fallback"
