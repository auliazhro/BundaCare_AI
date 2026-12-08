"""Agent 5 - nutrition & lifestyle advisor (docs/pembagian_agent.md section 3).

Writes only the `nutrisi` and `aktivitas` parts of the recommendation and is meant
to run in parallel with Agent 3. Uses Groq when configured, otherwise (or on any
failure) the static template for the care pathway.

Its parts are merged with Agent 3's into `recommendation` by the state reducer.
"""
import logging
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from src.agent_3_advisor import VITAL_LABELS, template_recommendation
from src.llm import invoke_structured, llm_enabled
from src.safety import group_issues_by_agent
from src.state import AdvisorMode, CarePathway, MaternalState


logger = logging.getLogger(__name__)

class NutritionAdvice(TypedDict):
    nutrisi: str
    aktivitas: str


NUTRITION_KEYS = tuple(NutritionAdvice.__annotations__)


class NutritionOutput(BaseModel):
    """Structured LLM output; field names match NutritionAdvice."""

    nutrisi: str = Field(description="Saran pola makan dan minum yang aman untuk ibu hamil, tanpa obat atau suplemen berdosis.")
    aktivitas: str = Field(description="Saran aktivitas fisik dan istirahat yang sesuai jalur perawatan.")


PATHWAY_GUIDANCE: dict[CarePathway, str] = {
    "rujukan_segera": (
        "Ibu sedang dirujuk segera. Aktivitas: sarankan istirahat dan didampingi keluarga saja; "
        "jangan menyebut jenis olahraga atau aktivitas berat apa pun, bahkan untuk dilarang. "
        "Nutrisi: jangan menunda keberangkatan ke fasilitas kesehatan karena urusan makan."
    ),
    "pemantauan_ketat": "Ibu perlu dipantau lebih ketat. Sarankan aktivitas ringan dan pola makan seimbang yang memperhatikan catatan tanda vital.",
    "pemantauan_rutin": "Kondisi stabil. Sarankan pola makan seimbang dan aktivitas ringan sampai sedang yang aman untuk ibu hamil.",
    "tinjauan_manual": "Hasil skrining perlu ditinjau tenaga kesehatan. Beri saran umum yang aman saja.",
}

SYSTEM_PROMPT = """Kamu adalah asisten gizi dan gaya hidup untuk bidan dan kader posyandu yang mendampingi ibu hamil.
Kamu BUKAN pengganti tenaga kesehatan. Tugasmu HANYA dua bagian: nutrisi dan aktivitas.
Jangan menulis rujukan, jadwal kontrol, atau tanda bahaya; bagian itu ditulis agen lain.

Aturan wajib:
1. Jangan menyebut nama obat, suplemen berdosis, dosis, atau aturan minum obat.
   Jangan memakai kata "tablet", "kapsul", "dosis", atau "mg" sama sekali (termasuk "tablet tambah darah").
2. Jangan membuat diagnosis (misalnya "ibu menderita", "didiagnosis", "pasti mengalami").
3. Jangan menulis angka batas atau ambang klinis (tekanan darah, gula darah, suhu, detak jantung).
   Angka klinis yang boleh ditulis hanya nilai tanda vital pasien atau angka yang tertulis di pedoman yang diberikan.
4. Jika pedoman diberikan, saran diet khusus hanya boleh berasal dari pedoman itu dan sebutkan sumbernya.
   Tanpa pedoman, berikan saran gizi seimbang yang umum saja; jangan menyarankan diet khusus seperti diet rendah garam.
5. Ikuti arahan jalur perawatan.
6. Jika ada daftar masalah dari pemeriksa keamanan, perbaiki SEMUA poin itu.
7. Tulis dalam bahasa Indonesia yang sederhana, singkat, dan praktis (1-3 kalimat per bagian)."""


def template_nutrition(care_pathway: CarePathway | None) -> NutritionAdvice:
    template = template_recommendation(care_pathway)
    return {key: template[key] for key in NUTRITION_KEYS}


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
        lines += ["Catatan tanda vital yang perlu diperhatikan:", *(f"- {text}" for text in warnings.values())]
    guidelines = [c for c in state.get("guideline_context") or [] if isinstance(c, dict) and c.get("text")]
    if guidelines:
        lines += ["Pedoman resmi:", *(f"- [{c.get('source', 'tanpa sumber')}] {c['text']}" for c in guidelines)]
    issues = group_issues_by_agent(state.get("safety_issues") or [])["nutrition_advisor"]
    if issues:
        lines += ["Masalah pada versi sebelumnya yang WAJIB diperbaiki:", *(f"- {issue}" for issue in issues)]
    return "\n".join(lines)


def nutrition_advice(state: MaternalState, use_llm: bool = True) -> tuple[NutritionAdvice, AdvisorMode]:
    """Return (advice, mode); mode is "llm" or "template". Never raises."""
    prompt = None
    if use_llm:
        try:
            prompt = build_user_prompt(state)
        except Exception:  # malformed state must not crash the graph
            logger.warning("Agent 5 gagal menyusun prompt; memakai template.", exc_info=True)
    advice = invoke_structured(NutritionOutput, SYSTEM_PROMPT, prompt) if prompt else None
    if advice:
        return advice, "llm"
    return template_nutrition(state.get("care_pathway")), "template"


def nutrition_advisor_node(state: MaternalState, config: RunnableConfig | None = None) -> dict:
    advice, mode = nutrition_advice(state, use_llm=llm_enabled(config))
    return {
        "recommendation": advice,  # merged with Agent 3's parts by the state reducer
        "advisor_modes": {"nutrition_advisor": mode},
        "revision_count": state.get("revision_count", 0) + 1,
        "trace": ["nutrition_advisor"],
    }
