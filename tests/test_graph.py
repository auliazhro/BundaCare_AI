import pytest
from langgraph.checkpoint.memory import InMemorySaver

import src.graph as graph_module
from main import SCENARIOS, run_scenario
from src.agent_3_advisor import TEMPLATES
from src.agent_5_nutrition import nutrition_advice
from src.state import Recommendation

ADVISORS = ["clinical_advisor", "nutrition_advisor"]
ADVICE_PATH = ["retriever", *ADVISORS, "safety_check", "report"]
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


def normalize(trace):
    """Parallel advisors may finish in any order; sort each run of advisor names."""
    result, run = [], []
    for name in trace:
        if name in ADVISORS:
            run.append(name)
            continue
        result += sorted(run) + [name]
        run = []
    return result + sorted(run)


def bad_nutrition_advisor(fail_times):
    """Agent 5 stand-in that writes a dosage violation the first `fail_times` calls."""
    calls = []

    def node(state):
        calls.append(1)
        advice, _ = nutrition_advice(state)
        if len(calls) <= fail_times:
            advice = {**advice, "nutrisi": "Minum obat 500 mg setiap pagi."}
        return {
            "recommendation": advice,
            "advisor_modes": {"nutrition_advisor": "llm"},
            "revision_count": state.get("revision_count", 0) + 1,
            "trace": ["nutrition_advisor"],
        }

    return node, calls


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_follows_expected_path(name):
    result = run_scenario(SCENARIOS[name])

    assert normalize(result["trace"]) == EXPECTED_TRACES[name]
    assert normalize(result["final_report"]["trace"]) == EXPECTED_TRACES[name]
    assert result["care_pathway"] == EXPECTED_PATHWAYS[name]
    assert result["final_report"]["disclaimer"]


@pytest.mark.parametrize("name", ["high", "mid", "low"])
def test_parallel_advisors_merge_into_full_recommendation(name):
    result = run_scenario(SCENARIOS[name])

    assert result["recommendation"] == TEMPLATES[EXPECTED_PATHWAYS[name]]
    assert set(result["recommendation"]) == set(Recommendation.__annotations__)
    assert result["advisor_modes"] == {"clinical_advisor": "template", "nutrition_advisor": "template"}
    assert result["revision_count"] == 1
    assert result["safety_passed"] is True


def test_only_high_risk_gets_alert():
    alerts = {name: run_scenario(raw).get("alert_message") for name, raw in SCENARIOS.items()}

    assert alerts.pop("high")
    assert not any(alerts.values())


def test_review_path_skips_advisors():
    result = run_scenario(SCENARIOS["invalid"])

    assert result["review_reason"]
    assert result.get("recommendation") is None
    assert not set(ADVISORS) & set(result["trace"])


def test_revision_reruns_only_the_failing_advisor(monkeypatch):
    node, calls = bad_nutrition_advisor(fail_times=1)
    monkeypatch.setattr(graph_module, "nutrition_advisor_node", node)

    result = graph_module.build_graph().invoke({"raw_vitals": SCENARIOS["mid"]})

    assert normalize(result["trace"]) == [
        "screening", "classifier", "monitoring",
        "retriever", *ADVISORS, "safety_check",
        "nutrition_advisor", "safety_check",
        "report",
    ]
    assert len(calls) == 2
    assert result["safety_passed"] is True
    assert result["revision_count"] == 2
    # Agent 3's parts from round 1 are kept; Agent 5's fixed parts replace the bad ones.
    assert result["recommendation"] == TEMPLATES["pemantauan_ketat"]


def test_revision_reruns_only_clinical_advisor(monkeypatch):
    from src.agent_3_advisor import clinical_advice

    calls = []

    def bad_clinical(state):
        calls.append(1)
        advice, _ = clinical_advice(state)
        if len(calls) == 1:
            advice = {**advice, "rujukan": " "}
        return {
            "recommendation": advice,
            "advisor_modes": {"clinical_advisor": "llm"},
            "revision_count": state.get("revision_count", 0) + 1,
            "trace": ["clinical_advisor"],
        }

    monkeypatch.setattr(graph_module, "clinical_advisor_node", bad_clinical)
    result = graph_module.build_graph().invoke({"raw_vitals": SCENARIOS["mid"]})

    assert normalize(result["trace"]) == [
        "screening", "classifier", "monitoring",
        "retriever", *ADVISORS, "safety_check",
        "clinical_advisor", "safety_check",
        "report",
    ]
    assert result["recommendation"] == TEMPLATES["pemantauan_ketat"]


def test_rerun_after_fallback_starts_clean(monkeypatch):
    node, _ = bad_nutrition_advisor(fail_times=99)
    monkeypatch.setattr(graph_module, "nutrition_advisor_node", node)
    graph = graph_module.build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "after-fallback"}}

    graph.invoke({"raw_vitals": SCENARIOS["mid"]}, config)
    result = graph.invoke({"raw_vitals": SCENARIOS["invalid"]}, config)

    assert result["trace"] == EXPECTED_TRACES["invalid"]
    assert result["recommendation"] is None
    assert result["advisor_modes"] is None
    assert result["revision_count"] == 0


def test_failing_safety_twice_ends_in_fallback(monkeypatch):
    node, _ = bad_nutrition_advisor(fail_times=99)
    monkeypatch.setattr(graph_module, "nutrition_advisor_node", node)

    result = graph_module.build_graph().invoke({"raw_vitals": SCENARIOS["mid"]})

    assert normalize(result["trace"]) == [
        "screening", "classifier", "monitoring",
        "retriever", *ADVISORS, "safety_check",
        "nutrition_advisor", "safety_check",
        "fallback", "report",
    ]
    assert result["revision_count"] == 2
    assert result["advisor_modes"] == {"clinical_advisor": "template", "nutrition_advisor": "template"}
    assert result["recommendation"] == TEMPLATES["pemantauan_ketat"]


def test_rerun_on_same_thread_does_not_leak_previous_run():
    graph = graph_module.build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "same-thread"}}

    graph.invoke({"raw_vitals": SCENARIOS["high"]}, config)
    result = graph.invoke({"raw_vitals": SCENARIOS["low"]}, config)

    assert normalize(result["trace"]) == EXPECTED_TRACES["low"]
    assert result["alert_message"] is None
    assert result["revision_count"] == 1
    assert result["recommendation"] == TEMPLATES["pemantauan_rutin"]
