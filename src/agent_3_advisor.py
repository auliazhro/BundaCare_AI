"""Agent 3 - clinical advisor (docs/agent3.md sections 1-4).

Writes a 5-part recommendation for midwives/cadres that matches care_pathway.
Uses Groq (ChatGroq + structured output) when GROQ_API_KEY and GROQ_MODEL are set;
otherwise, or on any LLM failure, falls back to a static per-pathway template so the
graph never crashes.
"""
import logging
import os

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.config import GROQ_MAX_RETRIES, GROQ_TEMPERATURE, GROQ_TIMEOUT_SECONDS
from src.state import CarePathway, MaternalState, Recommendation


logger = logging.getLogger(__name__)


class RecommendationOutput(BaseModel):
    """Structured LLM output; field names match state.Recommendation."""

    nutrisi: str = Field(description="Saran pola makan dan minum, tanpa nama obat atau suplemen berdosis.")
    aktivitas: str = Field(description="Saran aktivitas fisik dan istirahat.")
    jadwal_kontrol: str = Field(description="Kapan ibu perlu diperiksa ulang.")
    rujukan: str = Field(description="Ke mana dan seberapa cepat ibu perlu dirujuk.")
    tanda_bahaya: str = Field(description="Gejala yang mengharuskan ibu segera dibawa ke fasilitas kesehatan.")


DANGER_SIGNS = (
    "Segera bawa ibu ke fasilitas kesehatan bila muncul sakit kepala hebat, pandangan kabur, "
    "nyeri ulu hati, kejang, sesak napas, bengkak mendadak di wajah atau tangan, perdarahan "
    "dari jalan lahir, keluar air ketuban, atau gerakan janin berkurang."
)

# Static fallback content. No diagnosis, no drug names or doses.
# Clinical wording still needs a manual check by the group.
TEMPLATES: dict[CarePathway, Recommendation] = {
    "rujukan_segera": {
        "nutrisi": "Jangan menunda keberangkatan ke fasilitas kesehatan karena urusan makan. Ikuti arahan petugas kesehatan soal makan dan minum.",
        "aktivitas": "Hentikan aktivitas berat. Ibu sebaiknya beristirahat dan didampingi keluarga selama menunggu atau dalam perjalanan rujukan.",
        "jadwal_kontrol": "Pemeriksaan ulang dilakukan hari ini juga oleh tenaga kesehatan di fasilitas rujukan.",
        "rujukan": "Segera rujuk ibu ke puskesmas, rumah sakit, atau dokter kandungan terdekat. Bawa buku KIA dan hasil skrining ini.",
        "tanda_bahaya": DANGER_SIGNS,
    },
    "pemantauan_ketat": {
        "nutrisi": "Konsumsi makanan bergizi seimbang dengan sayur, buah, dan sumber protein. Batasi makanan manis dan minuman bergula.",
        "aktivitas": "Lakukan aktivitas ringan seperti berjalan santai dan cukupkan istirahat. Hindari kelelahan dan pekerjaan fisik berat.",
        "jadwal_kontrol": "Kontrol ke bidan atau puskesmas lebih sering dari jadwal biasa, misalnya dalam satu minggu, untuk mengecek ulang tekanan darah dan gula darah.",
        "rujukan": "Konsultasikan hasil skrining ini dengan bidan atau dokter di puskesmas untuk menentukan perlu tidaknya pemeriksaan lanjutan.",
        "tanda_bahaya": DANGER_SIGNS,
    },
    "pemantauan_rutin": {
        "nutrisi": "Pertahankan pola makan bergizi seimbang dengan sayur, buah, dan sumber protein, serta minum air putih yang cukup.",
        "aktivitas": "Tetap aktif dengan aktivitas ringan seperti jalan pagi atau senam hamil, dan cukupkan tidur.",
        "jadwal_kontrol": "Lanjutkan pemeriksaan kehamilan rutin sesuai jadwal di buku KIA.",
        "rujukan": "Belum perlu rujukan khusus. Tetap periksa ke bidan atau puskesmas sesuai jadwal.",
        "tanda_bahaya": DANGER_SIGNS,
    },
    "tinjauan_manual": {
        "nutrisi": "Belum ada saran khusus karena hasil skrining perlu ditinjau tenaga kesehatan.",
        "aktivitas": "Hindari aktivitas berat sampai hasil skrining ditinjau.",
        "jadwal_kontrol": "Ulangi pengukuran tanda vital dan tinjau hasilnya bersama bidan.",
        "rujukan": "Minta bidan atau dokter meninjau data ini sebelum menentukan tindak lanjut.",
        "tanda_bahaya": DANGER_SIGNS,
    },
}

PATHWAY_GUIDANCE: dict[CarePathway, str] = {
    "rujukan_segera": "Bagian rujukan WAJIB menyarankan ibu segera dibawa ke puskesmas, rumah sakit, atau dokter kandungan.",
    "pemantauan_ketat": "Sarankan kontrol lebih sering daripada jadwal biasa.",
    "pemantauan_rutin": "Sarankan kontrol rutin sesuai jadwal pemeriksaan kehamilan.",
    "tinjauan_manual": "Sarankan data ditinjau ulang oleh tenaga kesehatan sebelum tindak lanjut.",
}

SYSTEM_PROMPT = """Kamu adalah asisten untuk bidan dan kader posyandu yang menyusun saran tindak lanjut skrining kehamilan.
Kamu BUKAN pengganti tenaga kesehatan.

Aturan wajib:
1. Jangan membuat diagnosis pasti (misalnya "Anda menderita", "didiagnosis", "pasti mengalami").
2. Jangan menyebut nama obat, dosis, atau frekuensi minum obat.
   Jangan menulis angka batas atau ambang apa pun (tekanan darah, gula darah, suhu, detak jantung).
   Jika perlu menyebut batas, tulis "sesuai arahan tenaga kesehatan".
   Satu-satunya angka klinis yang boleh ditulis adalah nilai tanda vital pasien yang diberikan.
3. Ikuti jalur perawatan yang diberikan. Jangan mengubah tingkat risiko dari model.
4. Jika ada daftar masalah dari pemeriksa keamanan, perbaiki SEMUA poin itu.
5. Tulis dalam bahasa Indonesia yang sederhana, singkat, dan praktis (1-3 kalimat per bagian)."""

VITAL_LABELS = (
    ("Age", "Usia", "tahun"),
    ("SystolicBP", "Tekanan darah sistolik", "mmHg"),
    ("DiastolicBP", "Tekanan darah diastolik", "mmHg"),
    ("BS", "Gula darah", "mmol/L"),
    ("BodyTemp", "Suhu tubuh", "°F"),
    ("HeartRate", "Detak jantung", "bpm"),
)


def template_recommendation(care_pathway: CarePathway) -> Recommendation:
    return dict(TEMPLATES.get(care_pathway, TEMPLATES["tinjauan_manual"]))


def build_user_prompt(state: MaternalState) -> str:
    pathway = state.get("care_pathway", "tinjauan_manual")
    vitals = state.get("vitals") or {}
    confidence = state.get("confidence")
    lines = [
        f"Jalur perawatan: {pathway}. {PATHWAY_GUIDANCE.get(pathway, '')}",
        f"Tingkat risiko dari model: {state.get('risk_level')}"
        + (f" (keyakinan {confidence:.0%})" if isinstance(confidence, (int, float)) else ""),
        "Tanda vital:",
        *(f"- {label}: {vitals[key]:g} {unit}" for key, label, unit in VITAL_LABELS if key in vitals),
    ]
    warnings = state.get("validation_warnings") or {}
    if warnings:
        lines += ["Catatan yang perlu disorot:", *(f"- {text}" for text in warnings.values())]
    if state.get("alert_message"):
        lines.append(f"Peringatan darurat (saran harus konsisten): {state['alert_message']}")
    issues = state.get("safety_issues") or []
    if issues:
        lines += ["Masalah pada versi sebelumnya yang WAJIB diperbaiki:", *(f"- {issue}" for issue in issues)]
    return "\n".join(lines)


def _llm_recommendation(state: MaternalState) -> Recommendation | None:
    """Return the LLM recommendation, or None when Groq is unavailable or fails."""
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        return None
    try:
        llm = ChatGroq(
            model=model,
            api_key=api_key,
            temperature=GROQ_TEMPERATURE,
            timeout=GROQ_TIMEOUT_SECONDS,
            max_retries=GROQ_MAX_RETRIES,
        ).with_structured_output(RecommendationOutput)
        result = llm.invoke([("system", SYSTEM_PROMPT), ("human", build_user_prompt(state))])
        return result.model_dump()
    except Exception:  # prompt/LLM/network/parse failure -> template, never crash the graph
        logger.warning("Agent 3 gagal membuat saran LLM (prompt atau Groq); memakai template.", exc_info=True)
        return None


def advisor_node(state: MaternalState) -> dict:
    recommendation = _llm_recommendation(state)
    mode = "llm" if recommendation else "template"
    return {
        "recommendation": recommendation or template_recommendation(state.get("care_pathway", "tinjauan_manual")),
        "advisor_mode": mode,
        "revision_count": state.get("revision_count", 0) + 1,
        "trace": ["advisor"],
    }
