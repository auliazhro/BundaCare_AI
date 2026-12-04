import pytest
from langgraph.checkpoint.memory import InMemorySaver

import src.graph as graph_module
from main import SCENARIOS, run_scenario

ADVICE_PATH = ["advisor", "safety_check", "report"]
EXPECTED_TRACES = {
    "invalid": ["screening", "review", "report"],
    "uncertain": ["screening", "classifier", "review", "report"],
    "high": ["screening", "classifier", "emergency", *ADVICE_PATH],
    "mid": ["screening", "classifier", "monitoring", *ADVICE_PATH],
    "low": ["screening", "classifier", "routine", *ADVICE_PATH],
}
EXPECTED_PATHWAYS = {
    "invalid": "tinjauan_manual",
    "uncertain": "tinjauan_manual",
    "high": "rujukan_segera",
    "mid": "pemantauan_ketat",
    "low": "pemantauan_rutin",
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_follows_expected_path(name):
    result = run_scenario(SCENARIOS[name])

    assert result["trace"] == EXPECTED_TRACES[name]
    assert result["final_report"]["trace"] == EXPECTED_TRACES[name]
    assert result["care_pathway"] == EXPECTED_PATHWAYS[name]
    assert result["final_report"]["disclaimer"]


def test_only_high_risk_gets_alert():
    alerts = {name: run_scenario(raw).get("alert_message") for name, raw in SCENARIOS.items()}

    assert alerts.pop("high")
    assert not any(alerts.values())


def test_review_path_skips_advisor():
    result = run_scenario(SCENARIOS["invalid"])

    assert result["review_reason"]
    assert result.get("recommendation") is None


def test_failing_safety_twice_ends_in_fallback(monkeypatch):
    def incomplete_advisor(state):
        return {
            "recommendation": None,
            "advisor_mode": "llm",
            "revision_count": state.get("revision_count", 0) + 1,
            "trace": ["advisor"],
        }

    monkeypatch.setattr(graph_module, "advisor_node", incomplete_advisor)
    result = graph_module.build_graph().invoke({"raw_vitals": SCENARIOS["mid"]})

    assert result["trace"] == [
        "screening", "classifier", "monitoring",
        "advisor", "safety_check", "advisor", "safety_check",
        "fallback", "report",
    ]
    assert result["revision_count"] == 2
    assert result["advisor_mode"] == "template"
    assert result["recommendation"] is not None


def test_rerun_on_same_thread_does_not_leak_previous_run():
    graph = graph_module.build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "same-thread"}}

    graph.invoke({"raw_vitals": SCENARIOS["high"]}, config)
    result = graph.invoke({"raw_vitals": SCENARIOS["low"]}, config)

    assert result["trace"] == EXPECTED_TRACES["low"]
    assert result["alert_message"] is None
    assert result["revision_count"] == 1
    assert result["final_report"]["trace"] == EXPECTED_TRACES["low"]
