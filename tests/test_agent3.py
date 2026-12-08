import re

import pytest

import src.agent_3_advisor as advisor
import src.llm as llm
from src.config import DIAGNOSIS_PHRASES, DOSAGE_PATTERNS, REFERRAL_KEYWORDS
from src.state import Recommendation

STATE = {
    "vitals": {"Age": 35.0, "SystolicBP": 160.0, "DiastolicBP": 100.0, "BS": 13.0, "BodyTemp": 98.0, "HeartRate": 90.0},
    "validation_warnings": {"SystolicBP": "Mencapai referensi tekanan darah sistolik berat."},
    "risk_level": "high risk",
    "confidence": 0.85,
    "care_pathway": "rujukan_segera",
    "alert_message": "Risiko tinggi terdeteksi.",
}
CLINICAL = {"jadwal_kontrol", "rujukan", "tanda_bahaya"}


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
def test_full_template_has_all_parts_and_no_forbidden_text(pathway):
    recommendation = advisor.template_recommendation(pathway)

    assert set(recommendation) == set(Recommendation.__annotations__)
    assert all(text.strip() for text in recommendation.values())
    full_text = " ".join(recommendation.values()).lower()
    assert not any(re.search(pattern, full_text) for pattern in DOSAGE_PATTERNS)
    assert not any(phrase in full_text for phrase in DIAGNOSIS_PHRASES)


def test_urgent_template_mentions_referral():
    rujukan = advisor.template_recommendation("rujukan_segera")["rujukan"].lower()
    assert any(word in rujukan for word in REFERRAL_KEYWORDS)


def test_template_is_a_copy_and_unknown_pathway_is_safe():
    advisor.template_recommendation("pemantauan_rutin")["nutrisi"] = "diubah"

    assert advisor.TEMPLATES["pemantauan_rutin"]["nutrisi"] != "diubah"
    assert advisor.template_recommendation(["x"]) == advisor.TEMPLATES["tinjauan_manual"]


def test_without_api_key_node_writes_only_clinical_parts():
    result = advisor.clinical_advisor_node(STATE)

    assert set(result["recommendation"]) == CLINICAL
    assert result["recommendation"] == advisor.template_clinical("rujukan_segera")
    assert result["advisor_modes"] == {"clinical_advisor": "template"}
    assert result["revision_count"] == 1
    assert result["trace"] == ["clinical_advisor"]


def test_key_without_model_uses_template(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    assert advisor.clinical_advice(STATE)[1] == "template"


def test_llm_success_uses_llm_output(groq_env, monkeypatch):
    output = advisor.ClinicalOutput(jadwal_kontrol="Hari ini.", rujukan="Segera ke puskesmas.", tanda_bahaya="Kejang.")
    sent = []
    monkeypatch.setattr(llm, "ChatGroq", fake_chat_groq(result=output, sent=sent))

    result = advisor.clinical_advisor_node({**STATE, "revision_count": 1})

    assert result["advisor_modes"] == {"clinical_advisor": "llm"}
    assert result["recommendation"] == output.model_dump()
    assert result["revision_count"] == 2
    assert sent == [("system", advisor.SYSTEM_PROMPT), ("human", advisor.build_user_prompt(STATE))]


@pytest.mark.parametrize(
    "fake",
    [fake_chat_groq(error=TimeoutError("groq down")), fake_chat_groq(result=None), fake_chat_groq(result={})],
    ids=["error", "none", "dict"],
)
def test_llm_failure_falls_back_to_template(groq_env, monkeypatch, fake):
    monkeypatch.setattr(llm, "ChatGroq", fake)

    advice, mode = advisor.clinical_advice(STATE)

    assert mode == "template"
    assert advice == advisor.template_clinical("rujukan_segera")


@pytest.mark.parametrize(
    "bad_state",
    [{"vitals": [1]}, {"validation_warnings": ["x"]}, {"guideline_context": 5}, {"safety_issues": [1]}],
    ids=["vitals-list", "warnings-list", "guideline-int", "issue-int"],
)
def test_malformed_state_falls_back_to_template(groq_env, bad_state):
    advice, mode = advisor.clinical_advice({**STATE, **bad_state})

    assert mode == "template"
    assert set(advice) == CLINICAL


def test_prompt_contains_context_guidelines_and_only_clinical_issues():
    state = {
        **STATE,
        "guideline_context": [{"source": "Buku KIA hlm. 5", "text": "Rujuk bila tekanan darah tinggi."}],
        "safety_issues": ["Bagian 'rujukan' kosong.", "Bagian 'nutrisi' menyebut obat atau dosis ('500 mg')."],
    }
    prompt = advisor.build_user_prompt(state)

    assert "rujukan_segera" in prompt
    assert "160 mmHg" in prompt
    assert "keyakinan 85%" in prompt
    assert "Risiko tinggi terdeteksi." in prompt
    assert "[Buku KIA hlm. 5] Rujuk bila tekanan darah tinggi." in prompt
    assert "'rujukan' kosong" in prompt
    assert "'nutrisi' menyebut obat" not in prompt


def test_prompt_tolerates_missing_fields():
    assert "tinjauan_manual" in advisor.build_user_prompt({})
