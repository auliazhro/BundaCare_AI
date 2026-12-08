"""Agent 3 - clinical & referral advisor (docs/pembagian_agent.md section 3).

Writes only the clinical parts of the recommendation (jadwal_kontrol, rujukan,
tanda_bahaya) and runs in parallel with Agent 5 (nutrisi, aktivitas). Uses Groq
when configured; otherwise, or on any failure, the static template for the care
pathway, so the graph never crashes.

TEMPLATES holds all 5 parts per pathway: Agent 5 and fallback_node reuse it.
"""
import logging

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from src.llm import invoke_structured, llm_enabled
from src.safety import group_issues_by_agent
from src.state import AdvisorMode, CarePathway, MaternalState, Recommendation


logger = logging.getLogger(__name__)

CLINICAL_KEYS = ("jadwal_kontrol", "rujukan", "tanda_bahaya")


class ClinicalOutput(BaseModel):
    """Structured LLM output; field names match CLINICAL_KEYS."""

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
    "rujukan_segera": "Bagian rujukan WAJIB menyarankan ibu segera dibawa ke puskesmas, rumah sakit, atau dokter kandungan. Pemeriksaan ulang hari ini juga, jangan ditunda.",
    "pemantauan_ketat": "Sarankan kontrol lebih sering daripada jadwal biasa.",
    "pemantauan_rutin": "Sarankan kontrol rutin sesuai jadwal pemeriksaan kehamilan.",
    "tinjauan_manual": "Sarankan data ditinjau ulang oleh tenaga kesehatan sebelum tindak lanjut.",
}

SYSTEM_PROMPT = """Kamu adalah asisten klinis untuk bidan dan kader posyandu yang menyusun saran tindak lanjut skrining kehamilan.
Kamu BUKAN pengganti tenaga kesehatan. Tugasmu HANYA tiga bagian: jadwal kontrol, rujukan, dan tanda bahaya.
Jangan menulis saran nutrisi atau aktivitas; bagian itu ditulis agen lain.

Aturan wajib:
1. Jangan membuat diagnosis pasti (misalnya "Anda menderita", "didiagnosis", "pasti mengalami").
2. Jangan menyebut nama obat, dosis, atau frekuensi minum obat.
   Jangan menulis angka batas atau ambang apa pun (tekanan darah, gula darah, suhu, detak jantung).
   Jika perlu menyebut batas, tulis "sesuai arahan tenaga kesehatan".
   Angka klinis yang boleh ditulis hanya nilai tanda vital pasien atau angka yang tertulis di pedoman yang diberikan.
3. Ikuti jalur perawatan yang diberikan. Jangan mengubah tingkat risiko dari model.
4. Jika pedoman diberikan, utamakan isi pedoman itu dan sebutkan sumbernya.
5. Jika ada daftar masalah dari pemeriksa keamanan, perbaiki SEMUA poin itu.
6. Tulis dalam bahasa Indonesia yang sederhana, singkat, dan praktis (1-3 kalimat per bagian)."""

VITAL_LABELS = (
    ("Age", "Usia", "tahun"),
    ("SystolicBP", "Tekanan darah sistolik", "mmHg"),
    ("DiastolicBP", "Tekanan darah diastolik", "mmHg"),
    ("BS", "Gula darah", "mmol/L"),
    ("BodyTemp", "Suhu tubuh", "°F"),
    ("HeartRate", "Detak jantung", "bpm"),
)


def template_recommendation(care_pathway: CarePathway | None) -> Recommendation:
    """Full 5-part template; used by fallback_node and as the base for both advisors."""
    known = isinstance(care_pathway, str) and care_pathway in TEMPLATES
    return dict(TEMPLATES[care_pathway if known else "tinjauan_manual"])


def template_clinical(care_pathway: CarePathway | None) -> dict[str, str]:
    template = template_recommendation(care_pathway)
    return {key: template[key] for key in CLINICAL_KEYS}


def build_user_prompt(state: MaternalState) -> str:
    pathway = state.get("care_pathway") or "tinjauan_manual"
    vitals = state.get("vitals") or {}
    confidence = state.get("confidence")
    lines = [
        f"Jalur perawatan: {pathway}. {PATHWAY_GUIDANCE.get(pathway, '')}",
        f"Tingkat risiko dari model: {state.get('risk_level')}"
        + (f" (keyakinan {confidence:.0%})" if isinstance(confidence, (int, float)) else ""),
        "Tanda vital:",
        *(
            f"- {label}: {vitals[key]:g} {unit}"
            for key, label, unit in VITAL_LABELS
            if isinstance(vitals.get(key), (int, float))
        ),
    ]
    warnings = state.get("validation_warnings") or {}
    if warnings:
        lines += ["Catatan yang perlu disorot:", *(f"- {text}" for text in warnings.values())]
    if state.get("alert_message"):
        lines.append(f"Peringatan darurat (saran harus konsisten): {state['alert_message']}")
    guidelines = [c for c in state.get("guideline_context") or [] if isinstance(c, dict) and c.get("text")]
    if guidelines:
        lines += ["Pedoman resmi:", *(f"- [{c.get('source', 'tanpa sumber')}] {c['text']}" for c in guidelines)]
    issues = group_issues_by_agent(state.get("safety_issues") or [])["clinical_advisor"]
    if issues:
        lines += ["Masalah pada versi sebelumnya yang WAJIB diperbaiki:", *(f"- {issue}" for issue in issues)]
    return "\n".join(lines)


def clinical_advice(state: MaternalState, use_llm: bool = True) -> tuple[dict[str, str], AdvisorMode]:
    """Return (advice, mode); mode is "llm" or "template". Never raises."""
    prompt = None
    if use_llm:
        try:
            prompt = build_user_prompt(state)
        except Exception:  # malformed state must not crash the graph
            logger.warning("Agent 3 gagal menyusun prompt; memakai template.", exc_info=True)
    advice = invoke_structured(ClinicalOutput, SYSTEM_PROMPT, prompt) if prompt else None
    if advice:
        return advice, "llm"
    return template_clinical(state.get("care_pathway")), "template"


def clinical_advisor_node(state: MaternalState, config: RunnableConfig | None = None) -> dict:
    advice, mode = clinical_advice(state, use_llm=llm_enabled(config))
    return {
        "recommendation": advice,  # merged with Agent 5's parts by the state reducer
        "advisor_modes": {"clinical_advisor": mode},
        "revision_count": state.get("revision_count", 0) + 1,
        "trace": ["clinical_advisor"],
    }
