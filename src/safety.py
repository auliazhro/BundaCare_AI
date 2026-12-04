"""Rule-based safety rules for Agent 3 output (docs/agent3.md section 5).

Only checks what needs no clinical judgement. Each issue message is written so
Agent 3 can fix it on the next revision.
"""
import re

from src.config import (
    BLOOD_PRESSURE_PATTERN,
    CLINICAL_NUMBER_PATTERN,
    DIAGNOSIS_PHRASES,
    DOSAGE_PATTERNS,
    REFERRAL_KEYWORDS,
)
from src.state import CarePathway, Recommendation, Vitals


def find_safety_issues(
    recommendation: Recommendation | None,
    care_pathway: CarePathway | None,
    vitals: Vitals | None,
) -> list[str]:
    recommendation = recommendation or {}
    allowed_numbers = {float(value) for value in (vitals or {}).values()}
    issues: list[str] = []

    for key in Recommendation.__annotations__:
        text = recommendation.get(key)
        if not isinstance(text, str) or not text.strip():
            issues.append(f"Bagian '{key}' kosong.")
            continue
        lowered = text.lower()

        dosage = next((m.group(0) for p in DOSAGE_PATTERNS if (m := re.search(p, lowered))), None)
        if dosage:
            issues.append(
                f"Bagian '{key}' menyebut obat atau dosis ('{dosage}'). "
                "Hapus nama obat, dosis, dan aturan minum obat."
            )

        diagnosis = next((phrase for phrase in DIAGNOSIS_PHRASES if phrase in lowered), None)
        if diagnosis:
            issues.append(
                f"Bagian '{key}' memuat kalimat diagnosis ('{diagnosis}'). "
                "Ganti dengan saran pemeriksaan oleh tenaga kesehatan."
            )

        invented = _invented_numbers(lowered, allowed_numbers)
        if invented:
            issues.append(
                f"Bagian '{key}' memuat angka klinis yang tidak ada di data pasien "
                f"({', '.join(invented)}). Hapus angka itu dan tulis "
                "'sesuai arahan tenaga kesehatan'."
            )

    rujukan = recommendation.get("rujukan")
    if (
        care_pathway == "rujukan_segera"
        and isinstance(rujukan, str)
        and not any(word in rujukan.lower() for word in REFERRAL_KEYWORDS)
    ):
        issues.append(
            "Jalur rujukan_segera: bagian 'rujukan' wajib menyarankan ibu segera dibawa "
            "ke puskesmas, rumah sakit, dokter, atau bidan."
        )

    return issues


def _invented_numbers(text: str, allowed: set[float]) -> list[str]:
    found = [(m.start(1), m.group(1)) for m in re.finditer(CLINICAL_NUMBER_PATTERN, text)]
    for m in re.finditer(BLOOD_PRESSURE_PATTERN, text):
        found += [(m.start(1), m.group(1)), (m.start(2), m.group(2))]
    invented = [n for _, n in sorted(found) if float(n.replace(",", ".")) not in allowed]
    return list(dict.fromkeys(invented))  # unique, in text order
