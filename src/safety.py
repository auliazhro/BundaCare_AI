"""Agent 6 - Safety Critic & Verification rules (docs/agent3.md section 5, docs/pembagian_agent.md).

Audits recommendations from clinical and nutrition advisors for:
1. Completeness across all 5 Recommendation fields
2. Prohibited medication names and dosage instructions
3. Prohibited diagnostic claims
4. Invented clinical numbers (allows patient's own vitals and RAG guideline numbers)
5. Pathway consistency on `rujukan_segera` (urgent referral required, no strenuous
   exercise advice, no delayed follow-up advice)

Each issue message is written clearly so advisors can fix it on the next revision.
"""
from __future__ import annotations

import re

from src.config import (
    BLOOD_PRESSURE_PATTERN,
    CLINICAL_NUMBER_PATTERN,
    DIAGNOSIS_PHRASES,
    DOSAGE_PATTERNS,
    MEDICATION_PATTERNS,
    REFERRAL_KEYWORDS,
    URGENT_DELAY_CONTROL_PATTERNS,
    URGENT_UNSAFE_ACTIVITY_PATTERNS,
)
from src.state import CarePathway, GuidelineChunk, Recommendation, Vitals

CLINICAL_ADVISOR_FIELDS = ("jadwal_kontrol", "rujukan", "tanda_bahaya")
NUTRITION_ADVISOR_FIELDS = ("nutrisi", "aktivitas")


def find_safety_issues(
    recommendation: Recommendation | None,
    care_pathway: CarePathway | None,
    vitals: Vitals | None,
    guideline_context: list[GuidelineChunk] | None = None,
) -> list[str]:
    recommendation = recommendation or {}
    allowed_numbers = {float(value) for value in (vitals or {}).values()}
    allowed_numbers.update(_extract_guideline_numbers(guideline_context))
    issues: list[str] = []

    for key in Recommendation.__annotations__:
        text = recommendation.get(key)
        if not isinstance(text, str) or not text.strip():
            issues.append(f"Bagian '{key}' kosong.")
            continue
        lowered = text.lower()

        dosage = next(
            (
                m.group(0)
                for p in (*DOSAGE_PATTERNS, *MEDICATION_PATTERNS)
                if (m := re.search(p, lowered))
            ),
            None,
        )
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

    if care_pathway == "rujukan_segera":
        rujukan = recommendation.get("rujukan")
        if isinstance(rujukan, str) and not any(
            word in rujukan.lower() for word in REFERRAL_KEYWORDS
        ):
            issues.append(
                "Jalur rujukan_segera: bagian 'rujukan' wajib menyarankan ibu segera dibawa "
                "ke puskesmas, rumah sakit, dokter, atau bidan."
            )

        aktivitas = recommendation.get("aktivitas")
        if isinstance(aktivitas, str):
            unsafe_activity = next(
                (
                    m.group(0)
                    for p in URGENT_UNSAFE_ACTIVITY_PATTERNS
                    if (m := re.search(p, aktivitas.lower()))
                ),
                None,
            )
            if unsafe_activity:
                issues.append(
                    f"Jalur rujukan_segera: bagian 'aktivitas' tidak boleh menyarankan "
                    f"aktivitas berat ('{unsafe_activity}'). Sarankan istirahat dan pendampingan keluarga."
                )

        jadwal = recommendation.get("jadwal_kontrol")
        if isinstance(jadwal, str):
            delayed_control = next(
                (
                    m.group(0)
                    for p in URGENT_DELAY_CONTROL_PATTERNS
                    if (m := re.search(p, jadwal.lower()))
                ),
                None,
            )
            if delayed_control:
                issues.append(
                    f"Jalur rujukan_segera: bagian 'jadwal_kontrol' tidak boleh menunda "
                    f"pemeriksaan ('{delayed_control}'). Sarankan pemeriksaan segera hari ini."
                )

    return issues


def group_issues_by_agent(issues: list[str]) -> dict[str, list[str]]:
    """Group safety issues by target advisor for parallel Agent 3 / Agent 5 revisions."""
    grouped: dict[str, list[str]] = {
        "clinical_advisor": [],
        "nutrition_advisor": [],
    }
    for issue in issues:
        if any(f"'{field}'" in issue for field in NUTRITION_ADVISOR_FIELDS):
            grouped["nutrition_advisor"].append(issue)
        elif any(f"'{field}'" in issue for field in CLINICAL_ADVISOR_FIELDS):
            grouped["clinical_advisor"].append(issue)
        else:
            grouped["clinical_advisor"].append(issue)
            grouped["nutrition_advisor"].append(issue)
    return grouped


def _extract_clinical_numbers(text: str) -> list[tuple[int, str]]:
    found = [(m.start(1), m.group(1)) for m in re.finditer(CLINICAL_NUMBER_PATTERN, text)]
    for m in re.finditer(BLOOD_PRESSURE_PATTERN, text):
        found += [(m.start(1), m.group(1)), (m.start(2), m.group(2))]
    return found


def _extract_guideline_numbers(guideline_context: list[GuidelineChunk] | None) -> set[float]:
    numbers: set[float] = set()
    for chunk in guideline_context or ():
        text = chunk.get("text") if isinstance(chunk, dict) else None
        if isinstance(text, str):
            for _, num_str in _extract_clinical_numbers(text.lower()):
                numbers.add(float(num_str.replace(",", ".")))
    return numbers


def _invented_numbers(text: str, allowed: set[float]) -> list[str]:
    found = _extract_clinical_numbers(text)
    invented = [n for _, n in sorted(found) if float(n.replace(",", ".")) not in allowed]
    return list(dict.fromkeys(invented))  # unique, in text order
