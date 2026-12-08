from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from src.state import FEATURES

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
VALID = {"Age": 25, "SystolicBP": 120, "DiastolicBP": 80, "BS": 7.0, "BodyTemp": 98.6, "HeartRate": 80}


@pytest.fixture
def offline_env(monkeypatch):
    # Empty values stop load_dotenv() in app.main() from loading real keys from .env.
    for name in ("GROQ_API_KEY", "GROQ_MODEL", "LANGSMITH_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


def test_run_batch_processes_rows_and_keeps_dataset_label():
    df = pd.DataFrame(
        [
            {**VALID, "RiskLevel": "low risk"},
            {**VALID, "HeartRate": float("nan"), "RiskLevel": "high risk"},
        ]
    )
    progress = []

    out = app.run_batch(df, use_llm=False, on_progress=progress.append)

    assert list(out.columns[: len(FEATURES) + 1]) == [*FEATURES, "label_dataset"]
    assert bool(out.loc[0, "valid"]) is True
    assert bool(out.loc[1, "valid"]) is False
    assert out.loc[1, "care_pathway"] == "tinjauan_manual"
    assert out.loc[1, "jalur"] == "screening → review → report"
    assert progress == [0.5, 1.0]


@pytest.mark.parametrize("columns", [list(FEATURES), [*FEATURES, "RiskLevel"]], ids=["plain", "with-label"])
def test_run_batch_rejects_header_only_csv(columns):
    with pytest.raises(ValueError, match="tidak berisi baris"):
        app.run_batch(pd.DataFrame(columns=columns), use_llm=False)


def test_batch_groq_checkbox_cannot_override_sidebar_off(offline_env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    at.checkbox[0].check().run()

    at.sidebar.toggle[0].set_value(False).run()

    assert not at.exception
    assert len(at.checkbox) == 0  # hidden, so a previously ticked box can no longer enable Groq


def test_run_batch_rejects_missing_columns():
    with pytest.raises(ValueError, match="HeartRate"):
        app.run_batch(pd.DataFrame([{k: v for k, v in VALID.items() if k != "HeartRate"}]), use_llm=False)


@pytest.mark.parametrize("use_llm, expected_calls", [(False, 0), (True, 2)])
def test_use_llm_switch_controls_groq_calls(monkeypatch, use_llm, expected_calls):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    calls = []

    class RecordingChatGroq:
        def __init__(self, **kwargs):
            calls.append(kwargs["model"])

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            raise TimeoutError("offline test")  # falls back to template after being called

    monkeypatch.setattr("src.llm.ChatGroq", RecordingChatGroq)

    result = app.run_patient(VALID, use_llm=use_llm)

    assert len(calls) == expected_calls  # Agent 3 + Agent 5 each call Groq once when enabled
    assert result["advisor_modes"] == {"clinical_advisor": "template", "nutrition_advisor": "template"}


def test_app_renders_single_patient_result(offline_env):
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception

    at.button[0].click().run()

    assert not at.exception
    headers = [s.value for s in at.subheader]
    assert "Agent 3 · Klinis & rujukan" in headers
    assert "Agent 6 · Pemeriksa keamanan" in headers
    assert any("Jalur agen" in m.value and "clinical_advisor" in m.value for m in at.markdown)


def test_app_shows_invalid_data(offline_env):
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()

    at.number_input(key="HeartRate").set_value(0.0)
    at.button[0].click().run()

    assert not at.exception
    assert any("Data tidak valid" in e.value for e in at.error)
    assert any("tinjauan manual" in w.value.lower() for w in at.warning)
