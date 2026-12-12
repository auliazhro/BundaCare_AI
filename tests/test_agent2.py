"""Unit tests for Agent 2 (Risk Classifier / AI Service) (docs/DOKUMENTASI.md section 6.2)."""
import pytest

import src.agent_2_classifier as agent2
import src.config as config

EXPECTED_CLASSES = {"low risk", "mid risk", "high risk"}


@pytest.fixture(autouse=True)
def _reset_cache():
    agent2.clear_model_cache()
    yield
    agent2.clear_model_cache()


def test_classify_risk_output_contract():
    vitals = {
        "Age": 25.0,
        "SystolicBP": 120.0,
        "DiastolicBP": 80.0,
        "BS": 7.0,
        "BodyTemp": 98.6,
        "HeartRate": 80.0,
    }
    result = agent2.classify_risk({"vitals": vitals})

    assert result["risk_level"] in EXPECTED_CLASSES
    assert set(result["probabilities"].keys()) == EXPECTED_CLASSES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["confidence"] == pytest.approx(max(result["probabilities"].values()), abs=1e-9)
    assert result["needs_review"] is False
    assert result["model_info"]["mode"] == "model"
    assert result["model_info"]["name"]
    assert result["trace"] == ["classifier"]


@pytest.mark.parametrize(
    "vitals",
    [
        # Clear high-risk rows from Maternal Health Risk Data Set.csv
        {
            "Age": 35.0,
            "SystolicBP": 140.0,
            "DiastolicBP": 90.0,
            "BS": 13.0,
            "BodyTemp": 98.0,
            "HeartRate": 70.0,
        },
        {
            "Age": 50.0,
            "SystolicBP": 140.0,
            "DiastolicBP": 90.0,
            "BS": 15.0,
            "BodyTemp": 98.0,
            "HeartRate": 90.0,
        },
    ],
)
def test_clear_high_risk_sanity_check(vitals):
    result = agent2.classify_risk({"vitals": vitals})

    assert result["risk_level"] == "high risk"
    assert result["confidence"] == pytest.approx(result["probabilities"]["high risk"], abs=1e-9)
    assert result["needs_review"] is False


def test_missing_model_returns_needs_review_without_raising(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "does_not_exist.pkl")
    agent2.clear_model_cache()

    result = agent2.classify_risk(
        {
            "vitals": {
                "Age": 25.0,
                "SystolicBP": 120.0,
                "DiastolicBP": 80.0,
                "BS": 7.0,
                "BodyTemp": 98.6,
                "HeartRate": 80.0,
            }
        }
    )

    assert result["risk_level"] is None
    assert result["needs_review"] is True
    assert result["review_reason"] == "Model klasifikasi tidak tersedia"
    assert result["trace"] == ["classifier"]


def test_corrupt_model_returns_needs_review_without_raising(monkeypatch, tmp_path):
    bad_model = tmp_path / "corrupt.pkl"
    bad_model.write_text("not a pickle", encoding="utf-8")
    monkeypatch.setattr(config, "MODEL_PATH", bad_model)
    agent2.clear_model_cache()

    result = agent2.classify_risk(
        {
            "vitals": {
                "Age": 25.0,
                "SystolicBP": 120.0,
                "DiastolicBP": 80.0,
                "BS": 7.0,
                "BodyTemp": 98.6,
                "HeartRate": 80.0,
            }
        }
    )

    assert result["risk_level"] is None
    assert result["needs_review"] is True
    assert result["review_reason"] == "Model klasifikasi tidak tersedia"


def test_missing_vitals_returns_needs_review_without_raising():
    result = agent2.classify_risk({"vitals": None})

    assert result["risk_level"] is None
    assert result["needs_review"] is True
    assert result["review_reason"]
    assert result["trace"] == ["classifier"]


def test_model_is_cached_across_calls(monkeypatch):
    load_calls = 0
    real_load = agent2.joblib.load

    def counting_load(path):
        nonlocal load_calls
        load_calls += 1
        return real_load(path)

    monkeypatch.setattr(agent2.joblib, "load", counting_load)
    vitals = {
        "Age": 25.0,
        "SystolicBP": 120.0,
        "DiastolicBP": 80.0,
        "BS": 7.0,
        "BodyTemp": 98.6,
        "HeartRate": 80.0,
    }

    agent2.classify_risk({"vitals": vitals})
    agent2.classify_risk({"vitals": vitals})

    assert load_calls == 1
