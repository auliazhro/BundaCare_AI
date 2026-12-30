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


def open_page(page, **state):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["page"] = page
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()
    return at


def page_html(at):
    return "\n".join(element.proto.body for element in at.get("html"))


def screen_as_staff(**values):
    at = open_page("data", role="nakes")
    for name, value in values.items():
        at.number_input(key=name).set_value(value)
    return press(at, "Jalankan skrining")


def fill_as_mother(at, **values):
    typed = {"ibu_sys": 120.0, "ibu_dia": 80.0, "ibu_pul": 80.0, "ibu_suhu": 37.0, "ibu_usia": 25.0, **values}
    for name, value in typed.items():
        at.number_input(key=name).set_value(value)
    return at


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
    at = open_page("batch", role="nakes")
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


def test_onboarding_leads_each_role_to_its_own_form(offline_env):
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert "Yuk cek risiko kehamilan" in page_html(at)
    press(at, "Mulai")
    at.button(key="choose_ibu").click().run()
    assert "Siapkan alat ukurnya" in page_html(at)
    press(at, "Isi angkanya")
    assert not at.exception
    assert at.number_input(key="ibu_sys").value is None  # never prefilled for the mother

    at = press(AppTest.from_file(APP_PATH, default_timeout=120).run(), "Mulai")
    at.button(key="choose_nakes").click().run()
    assert at.number_input(key="SystolicBP").value == 120


def test_staff_result_shows_risk_and_advice(offline_env):
    at = screen_as_staff()

    assert not at.exception
    body = page_html(at)
    assert "Pemantauan rutin" in body and "Keyakinan model" in body
    assert "Jadwal kontrol" in body and "Tanda bahaya" in body


def test_staff_sees_which_number_is_invalid(offline_env):
    at = screen_as_staff(HeartRate=0.0)

    assert not at.exception
    assert "Tinjauan manual" in page_html(at)
    assert "Detak jantung: Nilai harus" in page_html(at)


def test_mother_units_are_converted_for_the_model():
    raw = app.mother_vitals(25, 120, 80, 80, 37.0, 126, "mg/dL")
    assert raw == {"Age": 25, "SystolicBP": 120, "DiastolicBP": 80, "BS": 7.0, "BodyTemp": 98.6, "HeartRate": 80}
    assert app.mother_vitals(25, 120, 80, 80, 37.0, 7.2, "mmol/L")["BS"] == 7.2


def test_mother_gets_the_same_risk_as_staff_for_the_same_numbers(offline_env):
    at = fill_as_mother(open_page("data", role="ibu"), ibu_gula_mg=126.0)
    press(at, "Lihat hasil")

    assert not at.exception
    assert "Lanjut kontrol rutin" in page_html(at)
    assert at.session_state["visit"]["result"]["final_report"]["input"] == VALID


def test_mother_is_told_which_number_is_empty(offline_env):
    at = press(open_page("data", role="ibu"), "Lihat hasil")

    assert "angka atas" in at.error[0].value and "gula darah" in at.error[0].value
    assert "visit" not in at.session_state


def test_missing_glucose_is_not_guessed_and_chat_still_works(offline_env):
    at = open_page("data", role="ibu")
    at.checkbox(key="ibu_tanpa_gula").check().run()
    press(fill_as_mother(at, ibu_sys=150.0), "Lihat hasil")

    report = at.session_state["visit"]["result"]["final_report"]
    assert report["input"]["BS"] is None and report["risk_level"] is None
    body = page_html(at)
    assert "Angkanya belum lengkap" in body and "Tensi 150/80 termasuk tinggi" in body

    at.text_input(key="complaint").set_value("kaki sering kram malam hari")
    press(at, "Tanya")
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]


def test_abnormal_vitals_are_mentioned_even_when_the_model_says_low_risk():
    warnings = {"SystolicBP": "x", "HeartRate": "x"}
    report = {"care_pathway": "pemantauan_rutin", "input": {**VALID, "SystolicBP": 165, "HeartRate": 170},
              "validation_warnings": warnings}
    lines = app.vital_checks(report, mother=True)
    assert "165/80 termasuk sangat tinggi" in lines[0]
    assert "170" in lines[1]


def test_chat_opens_after_screening_and_resets_on_a_new_one(offline_env):
    at = screen_as_staff()
    at.text_input(key="complaint").set_value("kaki sering kram malam hari")
    press(at, "Tanya")

    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "Sumber" not in at.chat_message[1].markdown[0].value  # shown in its own box
    assert '<div class="sources">' in page_html(at) and "Rekomendasi D.3" in page_html(at)

    press(at, "Periksa pasien lain")
    press(at, "Jalankan skrining")
    assert len(at.chat_message) == 0


def test_numbers_are_kept_when_coming_back_to_the_form(offline_env):
    at = screen_as_staff(Age=35.0)
    press(at, "Periksa pasien lain")
    assert at.number_input(key="Age").value == 35


def test_agents_page_shows_diagram_and_simulation(offline_env):
    at = press(screen_as_staff(), "Lihat cara kerja agent")

    assert not at.exception
    assert len(at.get("component_instance")) == 2


def test_result_page_without_a_screening_opens_the_form(offline_env):
    at = open_page("result", role="nakes")
    assert not at.exception
    assert at.number_input(key="Age").value == 25


def test_click_during_screening_waits_for_the_same_job(offline_env):
    """Streamlit drops the running script on any click; the next script must pick the job up."""
    at = open_page("data", role="nakes")
    job = Future()
    at.session_state["screening_job"] = job  # what an abandoned script leaves behind
    threading.Timer(0.5, lambda: job.set_result(run_with_events(VALID, False))).start()

    at.run()

    assert not at.exception
    assert "screening_job" not in at.session_state
    assert at.session_state["visit"]["run_id"] == 1
    assert at.session_state["page"] == "result"


def test_failed_screening_is_reported_once_and_keeps_the_previous_result(offline_env):
    at = press(screen_as_staff(), "Periksa pasien lain")
    job = Future()
    job.set_exception(RuntimeError("model rusak"))
    at.session_state["screening_job"] = job

    at.run()
    assert "model rusak" in at.exception[0].value

    at.run()
    assert not at.exception
    assert at.session_state["visit"]["run_id"] == 1


def test_question_from_the_consultation_room_is_taken_once():
    from app import room_question
    visit = {}

    assert room_question(visit, None) is None
    assert room_question(visit, {"id": "a", "text": " kaki kram "}) == "kaki kram"
    assert room_question(visit, {"id": "a", "text": " kaki kram "}) is None  # Streamlit repeats the value
    assert room_question(visit, {"id": "b", "text": "   "}) is None
    assert room_question(visit, {"id": "c", "text": "kaki kram"}) == "kaki kram"
