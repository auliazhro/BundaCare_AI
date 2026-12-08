import pytest

import src.agent_5_nutrition as agent5
import src.llm as llm
from src.agent_3_advisor import TEMPLATES

STATE = {
    "vitals": {"Age": 35.0, "SystolicBP": 160.0, "DiastolicBP": 100.0, "BS": 13.0, "BodyTemp": 98.0, "HeartRate": 90.0},
    "validation_warnings": {"SystolicBP": "Mencapai referensi tekanan darah sistolik berat."},
    "risk_level": "high risk",
    "confidence": 0.85,
    "care_pathway": "rujukan_segera",
}


@pytest.fixture
def groq_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")


def fake_chat_groq(result=None, error=None, sent=None):
    class FakeChatGroq:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            if sent is not None:
                sent.extend(messages)
            if error:
                raise error
            return result

    return FakeChatGroq


@pytest.mark.parametrize("pathway", list(TEMPLATES))
def test_template_returns_only_nutrition_parts(pathway):
    advice = agent5.template_nutrition(pathway)

    assert set(advice) == {"nutrisi", "aktivitas"}
    assert advice["nutrisi"] == TEMPLATES[pathway]["nutrisi"]
    assert advice["aktivitas"] == TEMPLATES[pathway]["aktivitas"]


def test_unknown_pathway_uses_manual_review_template():
    assert agent5.template_nutrition(None) == agent5.template_nutrition("tinjauan_manual")


def test_without_api_key_uses_template():
    advice, mode = agent5.nutrition_advice(STATE)

    assert mode == "template"
    assert advice == agent5.template_nutrition("rujukan_segera")


def test_node_writes_only_nutrition_parts():
    result = agent5.nutrition_advisor_node({**STATE, "revision_count": 1})

    assert result["recommendation"] == agent5.template_nutrition("rujukan_segera")
    assert result["advisor_modes"] == {"nutrition_advisor": "template"}
    assert result["revision_count"] == 2
    assert result["trace"] == ["nutrition_advisor"]


def test_llm_success_uses_llm_output(groq_env, monkeypatch):
    output = agent5.NutritionOutput(nutrisi="Makan gizi seimbang.", aktivitas="Istirahat cukup.")
    sent = []
    monkeypatch.setattr(llm, "ChatGroq", fake_chat_groq(result=output, sent=sent))

    advice, mode = agent5.nutrition_advice(STATE)

    assert mode == "llm"
    assert advice == {"nutrisi": "Makan gizi seimbang.", "aktivitas": "Istirahat cukup."}
    assert sent == [("system", agent5.SYSTEM_PROMPT), ("human", agent5.build_user_prompt(STATE))]


@pytest.mark.parametrize(
    "fake",
    [
        fake_chat_groq(error=TimeoutError("groq down")),
        fake_chat_groq(result=None),
        fake_chat_groq(result={}),
    ],
    ids=["error", "none", "dict"],
)
def test_llm_failure_falls_back_to_template(groq_env, monkeypatch, fake):
    monkeypatch.setattr(llm, "ChatGroq", fake)

    advice, mode = agent5.nutrition_advice(STATE)

    assert mode == "template"
    assert advice == agent5.template_nutrition("rujukan_segera")


def test_prompt_contains_patient_context():
    prompt = agent5.build_user_prompt(STATE)

    assert "rujukan_segera" in prompt
    assert "istirahat" in prompt.lower()
    assert "160 mmHg" in prompt
    assert "keyakinan 85%" in prompt
    assert "Mencapai referensi tekanan darah sistolik berat." in prompt


def test_prompt_includes_guidelines_with_source():
    state = {**STATE, "guideline_context": [{"source": "Buku KIA hlm. 12", "text": "Makan beraneka ragam."}]}

    assert "[Buku KIA hlm. 12] Makan beraneka ragam." in agent5.build_user_prompt(state)


def test_prompt_only_forwards_nutrition_safety_issues():
    state = {
        **STATE,
        "safety_issues": [
            "Bagian 'nutrisi' menyebut obat atau dosis ('500 mg').",
            "Bagian 'rujukan' kosong.",
        ],
    }
    prompt = agent5.build_user_prompt(state)

    assert "'nutrisi' menyebut obat" in prompt
    assert "'rujukan' kosong" not in prompt


@pytest.mark.parametrize(
    "bad_state",
    [
        {"vitals": [1, 2]},
        {"validation_warnings": ["x"]},
        {"guideline_context": 5},
        {"safety_issues": [1]},
        {"care_pathway": ["x"]},
    ],
    ids=["vitals-list", "warnings-list", "guideline-int", "issue-int", "pathway-list"],
)
def test_malformed_state_falls_back_to_template(groq_env, bad_state):
    advice, mode = agent5.nutrition_advice({**STATE, **bad_state})

    assert mode == "template"
    assert set(advice) == {"nutrisi", "aktivitas"}


def test_prompt_tolerates_missing_and_bad_fields():
    prompt = agent5.build_user_prompt({"vitals": {"Age": "abc"}, "guideline_context": [None, {"source": "x"}]})

    assert "tinjauan_manual" in prompt
    assert "abc" not in prompt
