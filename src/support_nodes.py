"""Rule-based support nodes (docs/arsitektur.md section 5).

Skeleton versions: correct fields and trace; full content comes in later steps.
"""
from src.agent_3_advisor import template_recommendation
from src.config import CONFIDENCE_THRESHOLD, DISCLAIMER
from src.safety import find_safety_issues
from src.state import MaternalState


REPORT_FIELDS = (
    "is_valid",
    "validation_errors",
    "validation_warnings",
    "risk_level",
    "probabilities",
    "confidence",
    "model_info",
    "care_pathway",
    "review_reason",
    "alert_message",
    "recommendation",
    "advisor_modes",
    "safety_passed",
)


def review_node(state: MaternalState) -> dict:
    confidence = state.get("confidence")
    if not state.get("is_valid"):
        reason = "Data tanda vital tidak valid. Periksa dan perbaiki input."
    elif state.get("review_reason"):
        reason = state["review_reason"]
    elif state.get("needs_review") or state.get("risk_level") is None:
        reason = "Hasil model klasifikasi tidak dapat digunakan."
    elif isinstance(confidence, (int, float)) and confidence == confidence:  # not NaN
        reason = f"Keyakinan model {confidence:.2f} di bawah ambang {CONFIDENCE_THRESHOLD}."
    else:
        reason = "Nilai keyakinan model tidak valid."
    return {"care_pathway": "tinjauan_manual", "review_reason": reason, "trace": ["review"]}


def emergency_node(state: MaternalState) -> dict:
    return {
        "care_pathway": "rujukan_segera",
        "alert_message": "Risiko tinggi terdeteksi. Segera rujuk ke puskesmas atau dokter kandungan.",
        "trace": ["emergency"],
    }


def monitoring_node(state: MaternalState) -> dict:
    return {"care_pathway": "pemantauan_ketat", "trace": ["monitoring"]}


def routine_node(state: MaternalState) -> dict:
    return {"care_pathway": "pemantauan_rutin", "trace": ["routine"]}


def safety_check_node(state: MaternalState) -> dict:
    issues = find_safety_issues(
        state.get("recommendation"),
        state.get("care_pathway"),
        state.get("vitals"),
        guideline_context=state.get("guideline_context"),
    )
    return {"safety_passed": not issues, "safety_issues": issues, "trace": ["safety_check"]}


def fallback_node(state: MaternalState) -> dict:
    return {
        "recommendation": template_recommendation(state.get("care_pathway", "tinjauan_manual")),
        "advisor_modes": {"clinical_advisor": "template", "nutrition_advisor": "template"},
        "trace": ["fallback"],
    }


def report_node(state: MaternalState) -> dict:
    trace = [*state.get("trace", []), "report"]
    report = {"input": state.get("raw_vitals")}
    report.update({field: state.get(field) for field in REPORT_FIELDS})
    report.update({"trace": trace, "disclaimer": DISCLAIMER})
    return {"final_report": report, "trace": ["report"]}
