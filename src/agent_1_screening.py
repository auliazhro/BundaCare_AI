from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, TypedDict

# Reuse the project's shared PatientState when it already exists.
try:
    from .state import PatientState  # type: ignore
except ImportError:
    class PatientState(TypedDict, total=False):
        """Fallback schema for standalone Agent 1 development."""
        patient_id: Optional[str]
        raw_data: Dict[str, Any]
        cleaned_data: Optional[Dict[str, float]]
        is_valid: bool
        validation_notes: List[str]


FEATURE_LIMITS: Dict[str, tuple[float, float]] = {
    "Age": (10.0, 70.0),
    "SystolicBP": (60.0, 240.0),
    "DiastolicBP": (40.0, 150.0),
    "BS": (2.0, 35.0),
    "BodyTemp": (94.0, 106.0),
    "HeartRate": (40.0, 180.0),
}
REQUIRED_FEATURES = tuple(FEATURE_LIMITS.keys())


def screening_agent_node(state: PatientState) -> Dict[str, Any]:
    
    notes: List[str] = []
    cleaned: Dict[str, float] = {}

    if not isinstance(state, dict):
        return {
            "cleaned_data": None,
            "is_valid": False,
            "validation_notes": ["State input harus berupa dictionary."],
        }

    raw_data = state.get("raw_data")
    if not isinstance(raw_data, dict):
        return {
            "cleaned_data": None,
            "is_valid": False,
            "validation_notes": ["raw_data tidak tersedia atau bukan dictionary."],
        }

    for feature in REQUIRED_FEATURES:
        if feature not in raw_data:
            notes.append(f"{feature}: field wajib tidak ditemukan.")
            continue

        raw_value = raw_data[feature]
        if raw_value is None:
            notes.append(f"{feature}: nilai tidak boleh None.")
            continue
        if isinstance(raw_value, str) and not raw_value.strip():
            notes.append(f"{feature}: nilai tidak boleh berupa string kosong.")
            continue
        if isinstance(raw_value, bool):
            notes.append(f"{feature}: nilai boolean bukan angka yang valid.")
            continue

        try:
            numeric_value = float(raw_value)
        except (ValueError, TypeError):
            notes.append(
                f"{feature}: nilai {raw_value!r} tidak dapat dikonversi menjadi angka."
            )
            continue

        if not math.isfinite(numeric_value):
            notes.append(f"{feature}: nilai harus berupa angka finite, bukan NaN/Infinity.")
            continue

        cleaned[feature] = numeric_value
        lower, upper = FEATURE_LIMITS[feature]
        if not lower <= numeric_value <= upper:
            notes.append(
                f"{feature}: nilai {numeric_value:g} di luar batas operasional "
                f"{lower:g}–{upper:g}."
            )

    systolic = cleaned.get("SystolicBP")
    diastolic = cleaned.get("DiastolicBP")
    if systolic is not None and diastolic is not None and diastolic >= systolic:
        notes.append(
            "Relasi tekanan darah tidak valid: DiastolicBP harus lebih kecil "
            "daripada SystolicBP."
        )

    if notes:
        return {
            "cleaned_data": None,
            "is_valid": False,
            "validation_notes": notes,
        }

    return {
        "cleaned_data": cleaned,
        "is_valid": True,
        "validation_notes": [
            "Seluruh enam fitur berhasil melewati pemeriksaan kelengkapan, "
            "konversi numerik, batas operasional, dan relasi tekanan darah."
        ],
    }
