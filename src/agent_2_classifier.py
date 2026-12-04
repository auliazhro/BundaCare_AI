"""Agent 2 - risk classifier (AI service).

DUMMY stub for the MVP graph (docs/agent2.md section 5). Irham replaces the body
of classify_risk with the real model, keeping the function name and output fields.
"""
from src.state import MaternalState, RiskLevel


RISK_LEVELS: tuple[RiskLevel, ...] = ("low risk", "mid risk", "high risk")
DEFAULT_DUMMY_RISK: RiskLevel = "mid risk"
DEFAULT_DUMMY_CONFIDENCE = 0.7


def classify_risk(state: MaternalState) -> dict:
    # Test hooks: raw_vitals may carry _dummy_risk / _dummy_confidence to force a path.
    raw = state.get("raw_vitals") or {}
    risk = raw.get("_dummy_risk", DEFAULT_DUMMY_RISK)
    if risk not in RISK_LEVELS:
        risk = DEFAULT_DUMMY_RISK
    confidence = float(raw.get("_dummy_confidence", DEFAULT_DUMMY_CONFIDENCE))
    other = (1 - confidence) / (len(RISK_LEVELS) - 1)

    return {
        "risk_level": risk,
        "probabilities": {level: confidence if level == risk else other for level in RISK_LEVELS},
        "confidence": confidence,
        "model_info": {"name": "stub", "mode": "DUMMY"},
        "needs_review": False,
        "trace": ["classifier"],
    }
