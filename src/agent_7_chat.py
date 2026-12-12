"""Agent 7 - Chat Orchestrator (docs/DOKUMENTASI.md section 6.8).

The chat opens AFTER the form screening (Agent 1-6) has shown its result. The UI
passes that result in as `last_report`; the chat never re-runs screening.
Each message takes one of two paths:
- darurat : danger-sign words -> fixed referral reply (no LLM, no waiting)
- tanya   : complaint/question -> retrieve guidelines (Agent 4 knowledge base)
            -> grounded answer (Groq or template) -> Agent 6 safety rules
"""
import re
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.agent_4_retriever import load_knowledge_base
from src.llm import invoke_structured, llm_enabled
from src.safety import find_safety_issues
from src.state import AdvisorMode, GuidelineChunk, Recommendation


Intent = Literal["darurat", "tanya"]

CHAT_TOP_K = 3
MAX_CHAT_REVISIONS = 1
HISTORY_MESSAGES = 6

# Buku KIA danger signs. Common complaints ("nyeri ulu hati" after meals, "kaki bengkak")
# are NOT here; only their severe forms are, so they get a guideline answer instead.
EMERGENCY_KEYWORDS = (
    "perdarahan", "pendarahan", "berdarah", "keluar darah", "flek darah",
    "kejang", "pingsan", "tidak sadar",
    "pandangan kabur", "penglihatan kabur", "mata kabur", "pandangan buram", "penglihatan buram",
    "berkunang", "sakit kepala hebat", "pusing hebat",
    "ketuban pecah", "keluar air ketuban", "air ketuban keluar", "ketuban rembes", "ketuban merembes",
    "janin tidak bergerak", "bayi tidak bergerak", "gerakan janin berkurang", "gerak janin berkurang",
    "janin jarang bergerak", "sesak napas", "sesak nafas", "demam tinggi", "muntah terus",
    "bengkak mendadak", "wajah bengkak", "muka bengkak", "bengkak di wajah", "tangan bengkak",
)
SEVERE = r"\b(?:hebat|parah|sekali|banget|sangat)\b"
# "Nyeri ulu hati hebat" in any word order; plain heartburn ("ulu hati perih habis makan") is not here.
EMERGENCY_PATTERNS = (
    *((word, re.escape(word)) for word in EMERGENCY_KEYWORDS),
    ("nyeri ulu hati hebat", rf"(?:(?:nyeri|sakit|perih)\s+)?ulu\s+hati[^.?!]{{0,20}}?{SEVERE}"),
    ("nyeri ulu hati hebat", rf"\b(?:nyeri|sakit)\s+{SEVERE}[^.?!]{{0,20}}?ulu\s+hati"),
)
NEGATION_BEFORE = r"\b(?:tidak|tak|nggak|ngga|gak|ga|belum|tanpa|bukan)\s+(?:ada\s+)?$"
# ponytail: chat-only additions to Agent 6's dose rules ("500 mg/hari", "400 mcg",
# "minum promag 2 kali sehari"); move into config.DOSAGE_PATTERNS once Irham agrees.
CHAT_DOSE_PATTERNS = (
    r"\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|iu)\b",
    r"\bminum\b[^.]{0,40}?\b\d+\s*(?:x|kali)\b",
)

NOT_FOUND_ANSWER = (
    "Maaf Bu, pertanyaan itu belum tercakup di pedoman yang aku punya. "
    "Aku hanya bisa menjawab seputar kehamilan berdasarkan Buku KIA dan pedoman ANC. "
    "Untuk hal ini, sebaiknya tanyakan langsung ke bidan atau dokter."
)
EMERGENCY_ANSWER = (
    "⚠️ **{sign}** termasuk tanda bahaya kehamilan menurut Buku KIA Kemenkes RI.\n\n"
    "Kalau Ibu sedang mengalaminya sekarang: **segera ke puskesmas, IGD, atau rumah sakit "
    "terdekat hari ini juga**, jangan menunggu gejala hilang, dan minta keluarga mendampingi. "
    "Jika perlu ambulans, hubungi **119**."
)

SYSTEM_PROMPT = """Kamu adalah BundaCare, asisten keluhan kehamilan untuk ibu hamil di Indonesia.
Ibu sudah menjalani skrining tanda vital; hasilnya (jika ada) diberikan di bawah.
Aturan WAJIB:
1. Jawab HANYA berdasarkan potongan pedoman yang diberikan. Jangan menambah fakta dari luar.
2. Jika pedoman tidak menjawab pertanyaan, atau pertanyaan di luar topik kehamilan,
   isi relevan=false dan kosongkan jawaban.
3. Jangan menyebut nama obat, tablet, kapsul, suplemen, dosis, atau satuan mg.
4. Jangan mendiagnosis ("Ibu menderita ...", "Ibu terkena ..."). Sarankan pemeriksaan oleh bidan/dokter.
5. Jangan menulis angka batas klinis (mmHg, mmol/L, °C, bpm) kecuali angka itu ada di pedoman
   atau di data Ibu.
6. Kaitkan jawaban dengan hasil skrining Ibu bila relevan (misalnya risiko tinggi -> tekankan
   untuk segera kontrol).
7. Jika ada daftar masalah dari pemeriksa keamanan, perbaiki SEMUA poin itu.
8. Bahasa Indonesia sederhana dan hangat, panggil "Ibu", maksimal 4 kalimat."""


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    last_report: NotRequired[dict | None]  # final_report from the form screening, set by the UI
    intent: NotRequired[Intent | None]
    guideline_context: NotRequired[list[GuidelineChunk] | None]
    draft_answer: NotRequired[str | None]
    answer_mode: NotRequired[AdvisorMode | None]
    safety_issues: NotRequired[list[str] | None]
    revision_count: NotRequired[int]


class ChatAnswer(BaseModel):
    relevan: bool = Field(description="false jika pedoman tidak menjawab atau di luar topik")
    jawaban: str = Field(description="jawaban singkat berdasarkan pedoman")


# ---------- pure helpers ----------

def last_user_text(state: ChatState) -> str:
    human = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    return str(human[-1].content) if human else ""


def find_emergency_sign(text: str) -> str | None:
    """First danger sign mentioned without a negation right before it ("tidak ada perdarahan")."""
    lowered = text.lower()
    for label, pattern in EMERGENCY_PATTERNS:
        for match in re.finditer(pattern, lowered):
            if not re.search(NEGATION_BEFORE, lowered[: match.start()]):
                return label
    return None


def retrieve_for_question(question: str, top_k: int = CHAT_TOP_K) -> list[GuidelineChunk]:
    # ponytail: copies Agent 4's TF-IDF because retrieve_guidelines() only accepts a
    # screening state; move into agent_4_retriever.py once Aulia agrees.
    chunks = load_knowledge_base()
    if not chunks or not question.strip():
        return []
    corpus = [f"{chunk['source']} {chunk['text']}" for chunk in chunks]
    matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform([*corpus, question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = [i for i in scores.argsort()[::-1][:top_k] if scores[i] > 0]
    return [dict(chunks[i]) for i in ranked]


def check_answer(answer: str, guidelines: list[GuidelineChunk], vitals: dict | None) -> list[str]:
    # ponytail: reuses Agent 6 by placing the answer in one Recommendation slot;
    # switch to a per-text check in safety.py once Irham adds one.
    recommendation = {key: "-" for key in Recommendation.__annotations__}
    recommendation["nutrisi"] = answer
    issues = find_safety_issues(recommendation, None, vitals, guideline_context=guidelines)
    issues = [issue.replace("Bagian 'nutrisi'", "Jawaban") for issue in issues]
    dose = next((m.group(0) for p in CHAT_DOSE_PATTERNS if (m := re.search(p, answer.lower()))), None)
    if dose:
        issues.append(f"Jawaban menyebut dosis atau aturan minum ('{dose}'). Hapus dosis dan nama obat.")
    return issues


def should_revise(state: ChatState) -> bool:
    return bool(
        state.get("safety_issues")
        and state.get("answer_mode") == "llm"
        and state.get("revision_count", 0) <= MAX_CHAT_REVISIONS
    )


def format_sources(guidelines: list[GuidelineChunk]) -> str:
    sources = dict.fromkeys(chunk["source"] for chunk in guidelines)
    return "\n\n_Sumber: " + "; ".join(sources) + "_" if sources else ""


def template_answer(guidelines: list[GuidelineChunk]) -> str:
    if not guidelines:
        return NOT_FOUND_ANSWER
    top = guidelines[0]
    return (
        f"Menurut pedoman, {top['text']}\n\n"
        "Untuk kondisi Ibu sendiri, tetap konsultasikan ke bidan atau dokter saat kontrol."
    )


def build_answer_prompt(state: ChatState, question: str) -> str:
    history = state.get("messages", [])[-HISTORY_MESSAGES - 1:-1]
    lines = ["Riwayat percakapan:"]
    lines += [
        f"- {'Ibu' if isinstance(m, HumanMessage) else 'BundaCare'}: {str(m.content)[:300]}"
        for m in history
    ] or ["- (belum ada)"]
    report = state.get("last_report")
    if report and report.get("is_valid"):
        lines.append(
            f"Hasil skrining Ibu: risiko {report.get('risk_level')}, "
            f"jalur {report.get('care_pathway')}, data {report.get('input')}."
        )
    lines.append("Potongan pedoman:")
    lines += [f"- [{chunk['source']}] {chunk['text']}" for chunk in state.get("guideline_context") or []]
    if state.get("safety_issues"):
        lines.append("Masalah dari pemeriksa keamanan yang WAJIB diperbaiki:")
        lines += [f"- {issue}" for issue in state["safety_issues"]]
    lines.append(f"Pertanyaan Ibu: {question}")
    return "\n".join(lines)


# ---------- LangGraph nodes ----------

def router_node(state: ChatState) -> dict:
    """Agent 7 entry: classify the latest message and clear per-turn fields."""
    return {
        "intent": "darurat" if find_emergency_sign(last_user_text(state)) else "tanya",
        "guideline_context": None,
        "draft_answer": None,
        "answer_mode": None,
        "safety_issues": None,
        "revision_count": 0,
    }


def emergency_reply_node(state: ChatState) -> dict:
    sign = find_emergency_sign(last_user_text(state)) or "Gejala ini"
    return {"messages": [AIMessage(EMERGENCY_ANSWER.format(sign=sign.capitalize()))]}


def retrieve_node(state: ChatState) -> dict:
    return {"guideline_context": retrieve_for_question(last_user_text(state))}


def answer_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    guidelines = state.get("guideline_context") or []
    if not guidelines:
        return {"draft_answer": NOT_FOUND_ANSWER, "answer_mode": "template"}
    output = None
    if llm_enabled(config):
        output = invoke_structured(
            ChatAnswer, SYSTEM_PROMPT, build_answer_prompt(state, last_user_text(state))
        )
    if isinstance(output, dict) and output.get("relevan") is False:
        return {"draft_answer": NOT_FOUND_ANSWER, "answer_mode": "llm", "guideline_context": []}
    answer = output.get("jawaban") if isinstance(output, dict) else None
    if isinstance(answer, str) and answer.strip():
        return {
            "draft_answer": answer.strip(),
            "answer_mode": "llm",
            "revision_count": state.get("revision_count", 0) + 1,
        }
    return {"draft_answer": template_answer(guidelines), "answer_mode": "template"}


def answer_check_node(state: ChatState) -> dict:
    """Agent 6 rules on the chat answer; sends the final message unless a revision follows."""
    guidelines = state.get("guideline_context") or []
    vitals = (state.get("last_report") or {}).get("input")
    issues = check_answer(state.get("draft_answer") or "", guidelines, vitals)
    update = {"safety_issues": issues}
    if should_revise({**state, **update}):
        return update
    answer = state["draft_answer"] if not issues else template_answer(guidelines)
    return {**update, "messages": [AIMessage(answer + format_sources(guidelines))]}
