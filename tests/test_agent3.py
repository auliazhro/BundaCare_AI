import re

import pytest

import src.agent_3_advisor as advisor
from src.config import DIAGNOSIS_PHRASES, DOSAGE_PATTERNS, REFERRAL_KEYWORDS
from src.state import Recommendation

KEYS = tuple(Recommendation.__annotations__)
STATE = {
    "vitals": {"Age": 35.0, "SystolicBP": 160.0, "DiastolicBP": 100.0, "BS": 13.0, "BodyTemp": 98.0, "HeartRate": 90.0},
    "validation_warnings": {"SystolicBP": "Mencapai referensi tekanan darah sistolik berat."},
    "risk_level": "high risk",
    "confidence": 0.85,
    "care_pathway": "rujukan_segera",
    "alert_message": "Risiko tinggi terdeteksi.",
}


@pytest.fixture
def no_groq(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)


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


@pytest.mark.parametrize("pathway", list(advisor.TEMPLATES))
def test_template_has_all_parts_and_no_forbidden_text(pathway):
    recommendation = advisor.template_recommendation(pathway)

    assert set(recommendation) == set(KEYS)
    assert all(text.strip() for text in recommendation.values())
    full_text = " ".join(recommendation.values()).lower()
    assert not any(re.search(pattern, full_text) for pattern in DOSAGE_PATTERNS)
    assert not any(phrase in full_text for phrase in DIAGNOSIS_PHRASES)


def test_urgent_template_mentions_referral():
    rujukan = advisor.template_recommendation("rujukan_segera")["rujukan"].lower()
    assert any(word in rujukan for word in REFERRAL_KEYWORDS)


def test_template_is_a_copy():
    advisor.template_recommendation("pemantauan_rutin")["nutrisi"] = "diubah"
    assert advisor.TEMPLATES["pemantauan_rutin"]["nutrisi"] != "diubah"


def test_without_api_key_uses_template(no_groq):
    result = advisor.advisor_node(STATE)

    assert result["advisor_mode"] == "template"
    assert result["recommendation"] == advisor.TEMPLATES["rujukan_segera"]
    assert result["revision_count"] == 1
    assert result["trace"] == ["advisor"]


def test_key_without_model_uses_template(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    assert advisor.advisor_node(STATE)["advisor_mode"] == "template"


def test_llm_success_uses_llm_output(groq_env, monkeypatch):
    output = advisor.RecommendationOutput(**{key: f"saran {key}" for key in KEYS})
    sent = []
    monkeypatch.setattr(advisor, "ChatGroq", fake_chat_groq(result=output, sent=sent))

    result = advisor.advisor_node({**STATE, "revision_count": 1})

    assert result["advisor_mode"] == "llm"
    assert result["recommendation"] == output.model_dump()
    assert result["revision_count"] == 2
    assert sent == [("system", advisor.SYSTEM_PROMPT), ("human", advisor.build_user_prompt(STATE))]


@pytest.mark.parametrize(
    "fake",
    [
        fake_chat_groq(error=TimeoutError("groq down")),
        fake_chat_groq(result=None),  # model did not call the tool
        fake_chat_groq(result={}),  # unexpected output type
    ],
    ids=["error", "none", "dict"],
)
def test_llm_failure_falls_back_to_template(groq_env, monkeypatch, fake):
    monkeypatch.setattr(advisor, "ChatGroq", fake)

    result = advisor.advisor_node(STATE)

    assert result["advisor_mode"] == "template"
    assert result["recommendation"] == advisor.TEMPLATES["rujukan_segera"]


def test_prompt_contains_context_and_revision_feedback():
    prompt = advisor.build_user_prompt({**STATE, "safety_issues": ["Menyebut dosis obat."]})

    assert "rujukan_segera" in prompt
    assert "160 mmHg" in prompt
    assert "keyakinan 85%" in prompt
    assert "Mencapai referensi tekanan darah sistolik berat." in prompt
    assert "Risiko tinggi terdeteksi." in prompt
    assert "Menyebut dosis obat." in prompt


def test_prompt_tolerates_missing_fields():
    prompt = advisor.build_user_prompt({"care_pathway": "pemantauan_rutin"})
    assert "pemantauan_rutin" in prompt
