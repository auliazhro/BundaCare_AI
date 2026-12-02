from math import isfinite
from typing import cast

from .state import FEATURES, MaternalState, ScreeningRoute, ScreeningUpdate, Vitals


OPERATING_RANGES: dict[str, tuple[float, float]] = {
    "Age": (10, 70),
    "SystolicBP": (60, 240),
    "DiastolicBP": (40, 150),
    "BS": (2, 35),
    "BodyTemp": (94, 106),
    "HeartRate": (40, 180),
}

FIELD_UNITS = {
    "Age": "tahun",
    "SystolicBP": "mmHg",
    "DiastolicBP": "mmHg",
    "BS": "mmol/L",
    "BodyTemp": "°F",
    "HeartRate": "bpm",
}


def screen_data(state: MaternalState) -> ScreeningUpdate:
    """Normalize one input record and return a LangGraph state update."""
    raw_vitals = state.get("raw_vitals", {})
    if not isinstance(raw_vitals, dict):
        return {
            "vitals": None,
            "is_valid": False,
            "validation_errors": {
                field: "Data tanda vital harus berupa objek."
                for field in FEATURES
            },
            "validation_warnings": {},
        }

    values: dict[str, float] = {}
    errors: dict[str, str] = {}

    for field in FEATURES:
        raw_value = raw_vitals.get(field)
        if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
            errors[field] = "Nilai wajib diisi."
            continue
        if isinstance(raw_value, bool) or not isinstance(raw_value, (str, int, float)):
            errors[field] = "Nilai harus berupa angka."
            continue
        try:
            value = float(raw_value)
        except (ValueError, OverflowError):
            errors[field] = "Nilai harus berupa angka hingga."
            continue
        if not isfinite(value) or value <= 0:
            errors[field] = "Nilai harus berupa angka hingga yang lebih besar dari nol."
            continue
        minimum, maximum = OPERATING_RANGES[field]
        if not minimum <= value <= maximum:
            unit = FIELD_UNITS[field]
            errors[field] = (
                f"Nilai harus berada dalam batas operasional "
                f"{minimum:g}-{maximum:g} {unit}."
            )
            continue
        values[field] = value

    systolic = values.get("SystolicBP")
    diastolic = values.get("DiastolicBP")
    if systolic is not None and diastolic is not None and systolic <= diastolic:
        errors["SystolicBP"] = "Tekanan sistolik harus lebih besar dari tekanan diastolik."

    warnings = _clinical_warnings(values)
    return {
        "vitals": None if errors else cast(Vitals, values),
        "is_valid": not errors,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }


def _clinical_warnings(values: dict[str, float]) -> dict[str, str]:
    """Report clinical reference flags without diagnosing or rejecting input."""
    warnings: dict[str, str] = {}

    systolic = values.get("SystolicBP")
    if systolic is not None:
        if systolic >= 160:
            warnings["SystolicBP"] = (
                "Mencapai referensi tekanan darah sistolik berat; "
                "perlu penilaian tenaga kesehatan."
            )
        elif systolic >= 140:
            warnings["SystolicBP"] = (
                "Mencapai referensi tekanan darah sistolik tinggi pada kehamilan."
            )

    diastolic = values.get("DiastolicBP")
    if diastolic is not None:
        if diastolic >= 110:
            warnings["DiastolicBP"] = (
                "Mencapai referensi tekanan darah diastolik berat; "
                "perlu penilaian tenaga kesehatan."
            )
        elif diastolic >= 90:
            warnings["DiastolicBP"] = (
                "Mencapai referensi tekanan darah diastolik tinggi pada kehamilan."
            )

    body_temp = values.get("BodyTemp")
    if body_temp is not None:
        if body_temp < 95:
            warnings["BodyTemp"] = (
                "Di bawah referensi suhu hipotermia; perlu penilaian tenaga kesehatan."
            )
        elif body_temp >= 100.4:
            warnings["BodyTemp"] = (
                "Mencapai referensi suhu demam; perlu penilaian tenaga kesehatan."
            )

    heart_rate = values.get("HeartRate")
    if heart_rate is not None and not 63 <= heart_rate <= 115:
        warnings["HeartRate"] = (
            "Di luar rentang referensi denyut jantung kehamilan yang dicantumkan; "
            "interpretasi bergantung pada konteks klinis dan usia kehamilan."
        )

    if "BS" in values:
        warnings["BS"] = (
            "Interpretasi klinis BS memerlukan konteks waktu pengukuran "
            "(misalnya puasa atau setelah makan)."
        )

    return warnings


def route_screening(state: MaternalState) -> ScreeningRoute:
    return "valid" if state.get("is_valid") and state.get("vitals") is not None else "invalid"
