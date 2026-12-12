"""Agent 1 (screening) tests - scenarios originally written by Aulia for the earlier
duplicate implementation, now run against the node the graph actually uses (src/nodes.py)."""
import pytest

from src.nodes import route_screening, screen_data


def valid_vitals() -> dict:
    return {"Age": 25, "SystolicBP": 120, "DiastolicBP": 80, "BS": 7.0, "BodyTemp": 98.6, "HeartRate": 80}


def screen(**overrides) -> dict:
    raw = {**valid_vitals(), **overrides}
    return screen_data({"raw_vitals": {k: v for k, v in raw.items() if v is not ...}})


def test_valid_data_is_converted_to_floats():
    result = screen(BS=" 7.0 ")

    assert result["is_valid"] is True
    assert result["validation_errors"] == {}
    assert len(result["vitals"]) == 6
    assert all(isinstance(value, float) for value in result["vitals"].values())


@pytest.mark.parametrize(
    "overrides, field, message",
    [
        ({"HeartRate": 0}, "HeartRate", "lebih besar dari nol"),
        ({"SystolicBP": 80, "DiastolicBP": 90}, "SystolicBP", "lebih besar dari tekanan diastolik"),
        ({"BodyTemp": ...}, "BodyTemp", "wajib diisi"),
        ({"Age": "dua puluh lima"}, "Age", "angka"),
        ({"Age": 100}, "Age", "batas operasional"),
        ({"BS": "   "}, "BS", "wajib diisi"),
    ],
    ids=["heart-rate-zero", "diastolic-above-systolic", "missing-field", "non-numeric", "out-of-range", "blank-string"],
)
def test_invalid_data_is_rejected_with_field_message(overrides, field, message):
    result = screen(**overrides)

    assert result["is_valid"] is False
    assert result["vitals"] is None
    assert message in result["validation_errors"][field]


def test_raw_input_is_not_modified():
    raw = valid_vitals()
    original = dict(raw)

    screen_data({"raw_vitals": raw})

    assert raw == original


def test_clinical_warning_does_not_reject_data():
    result = screen(SystolicBP=160, DiastolicBP=100)

    assert result["is_valid"] is True
    assert "SystolicBP" in result["validation_warnings"]
    assert "DiastolicBP" in result["validation_warnings"]


def test_route_screening():
    assert route_screening(screen()) == "valid"
    assert route_screening(screen(HeartRate=0)) == "invalid"
