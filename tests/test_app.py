import threading
from concurrent.futures import Future
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from src.simulation import run_with_events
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


def test_chat_opens_after_screening_and_resets_on_a_new_one(offline_env):
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert len(at.chat_input) == 0

    at.button[0].click().run()
    at.chat_input[0].set_value("kaki sering kram malam hari").run()

    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "Rekomendasi D.3" in at.chat_message[1].markdown[0].value

    at.button[0].click().run()
    assert len(at.chat_message) == 0


def test_simulation_loads_only_when_switched_on(offline_env):
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert len(at.get("component_instance")) == 0

    at.toggle(key="show_simulation").set_value(True).run()
    at.button[0].click().run()

    assert not at.exception
    assert len(at.get("component_instance")) == 1


def test_click_during_screening_waits_for_the_same_job(offline_env):
    """Streamlit drops the running script on any click; the next script must pick the job up."""
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    job = Future()
    at.session_state["screening_job"] = job  # what an abandoned script leaves behind
    threading.Timer(0.5, lambda: job.set_result(run_with_events(VALID, False))).start()

    at.toggle(key="show_simulation").set_value(True).run()

    assert not at.exception
    assert "screening_job" not in at.session_state
    assert at.session_state["visit"]["run_id"] == 1
    assert any("Jalur agen" in m.value for m in at.markdown)


def test_failed_screening_is_reported_once_and_keeps_the_previous_result(offline_env):
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    at.button[0].click().run()
    job = Future()
    job.set_exception(RuntimeError("model rusak"))
    at.session_state["screening_job"] = job

    at.run()
    assert "model rusak" in at.exception[0].value

    at.run()
    assert not at.exception
    assert at.session_state["visit"]["run_id"] == 1
