import pytest

from src.config import CONFIDENCE_THRESHOLD, MAX_REVISIONS
from src.routing import route_risk, route_safety
from src.support_nodes import safety_check_node


@pytest.mark.parametrize(
    "state, expected",
    [
        ({"risk_level": "high risk", "confidence": CONFIDENCE_THRESHOLD}, "emergency"),
        ({"risk_level": "high risk", "confidence": CONFIDENCE_THRESHOLD - 0.01}, "review"),
        ({"risk_level": "high risk", "confidence": float("nan")}, "review"),
        ({"risk_level": "high risk", "confidence": None}, "review"),
        ({"risk_level": None, "needs_review": True}, "review"),
        ({"risk_level": "mid risk", "confidence": 0.9, "needs_review": True}, "review"),
        ({"risk_level": "low risk", "confidence": 0.9}, "routine"),
    ],
)
def test_route_risk(state, expected):
    assert route_risk(state) == expected


def test_route_safety_retries_then_falls_back():
    failing = {"safety_passed": False, "revision_count": MAX_REVISIONS - 1}

    assert route_safety({"safety_passed": True}) == "report"
    assert route_safety({**failing, "revision_count": MAX_REVISIONS}) == "fallback"
    assert route_safety({**failing, "safety_issues": ["Bagian 'nutrisi' kosong."]}) == ["nutrition_advisor"]
    assert route_safety({**failing, "safety_issues": ["Bagian 'rujukan' kosong."]}) == ["clinical_advisor"]
    assert route_safety({**failing, "safety_issues": ["Bagian 'nutrisi' kosong.", "Bagian 'rujukan' kosong."]}) == [
        "clinical_advisor",
        "nutrition_advisor",
    ]
    # Issue naming no part, or no issues at all: revise both.
    assert route_safety({**failing, "safety_issues": ["Masalah umum."]}) == ["clinical_advisor", "nutrition_advisor"]
    assert route_safety(failing) == ["clinical_advisor", "nutrition_advisor"]


def test_safety_rejects_none_values():
    keys = ("nutrisi", "aktivitas", "jadwal_kontrol", "rujukan", "tanda_bahaya")
    result = safety_check_node({"recommendation": dict.fromkeys(keys)})

    assert result["safety_passed"] is False
    assert len(result["safety_issues"]) == len(keys)
