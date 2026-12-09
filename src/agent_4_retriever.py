"""Agent 4 - Guideline Retriever / RAG (docs/pembagian_agent.md section 3).

Loads maternal health guidelines from knowledge/, builds a contextual clinical
query from care_pathway, risk_level, validation_warnings, and vitals, and
retrieves the top-k most relevant GuidelineChunk entries for Agent 3 and Agent 5.
"""
from functools import lru_cache
import logging
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.state import GuidelineChunk, MaternalState


logger = logging.getLogger(__name__)

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
DEFAULT_TOP_K = 4

FALLBACK_GUIDELINE: GuidelineChunk = {
    "source": "Buku KIA & Pedoman ANC Kemenkes RI",
    "text": (
        "Lakukan pemantauan tanda vital ibu hamil secara berkala di fasilitas kesehatan, "
        "jaga pola makan bergizi seimbang, cukupkan istirahat, dan segera rujuk ke puskesmas "
        "atau rumah sakit apabila muncul tanda bahaya kehamilan."
    ),
}


def _parse_markdown_file(file_path: Path) -> list[GuidelineChunk]:
    """Split a markdown guideline file by '## ' sections into GuidelineChunk items."""
    content = file_path.read_text(encoding="utf-8")
    sections = content.split("\n## ")
    chunks: list[GuidelineChunk] = []

    for raw_section in sections:
        section = raw_section.strip()
        if not section:
            continue
        if section.startswith("## "):
            section = section[3:].strip()

        lines = [line.strip() for line in section.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        title = lines[0]
        source = f"{file_path.stem} - {title}"
        body_lines: list[str] = []

        for line in lines[1:]:
            if line.lower().startswith("sumber:"):
                source_name = line.split(":", 1)[1].strip()
                source = f"{source_name} ({title})"
            else:
                body_lines.append(line)

        text = " ".join(body_lines).strip()
        if text:
            chunks.append({"source": source, "text": text})

    return chunks


@lru_cache(maxsize=1)
def load_knowledge_base(knowledge_dir: Path = KNOWLEDGE_DIR) -> tuple[GuidelineChunk, ...]:
    """Load and cache all markdown guideline chunks from the knowledge directory."""
    if not knowledge_dir.exists() or not knowledge_dir.is_dir():
        logger.warning("Folder knowledge tidak ditemukan di %s", knowledge_dir)
        return ()

    all_chunks: list[GuidelineChunk] = []
    for md_file in sorted(knowledge_dir.glob("*.md")):
        try:
            all_chunks.extend(_parse_markdown_file(md_file))
        except Exception:
            logger.warning("Gagal membaca file pedoman: %s", md_file, exc_info=True)

    return tuple(all_chunks)


def build_clinical_query(state: MaternalState) -> str:
    """Construct a domain-enriched Indonesian search query from clinical state."""
    terms: list[str] = []

    pathway = state.get("care_pathway")
    if pathway == "rujukan_segera":
        terms.append(
            "rujukan segera darurat rumah sakit puskesmas PONED tanda bahaya kehamilan"
        )
    elif pathway == "pemantauan_ketat":
        terms.append(
            "pemantauan ketat kontrol lebih sering evaluasi berkala bidan puskesmas gizi aktivitas"
        )
    elif pathway == "pemantauan_rutin":
        terms.append(
            "pemantauan rutin pemeriksaan kehamilan ANC standar gizi seimbang aktivitas fisik ringan"
        )
    else:
        terms.append("pemeriksaan antenatal tanda vital ibu hamil")

    risk_level = state.get("risk_level")
    if risk_level == "high risk":
        terms.append("risiko tinggi komplikasi kegawatdaruratan maternal")
    elif risk_level == "mid risk":
        terms.append("risiko sedang pemantauan faktor risiko kehamilan")

    warnings = state.get("validation_warnings") or {}
    if warnings:
        terms.extend(str(msg) for msg in warnings.values())

    vitals = state.get("vitals") or {}
    sys_bp = vitals.get("SystolicBP")
    dia_bp = vitals.get("DiastolicBP")
    if (isinstance(sys_bp, (int, float)) and sys_bp >= 140) or (
        isinstance(dia_bp, (int, float)) and dia_bp >= 90
    ):
        terms.append("hipertensi dalam kehamilan tekanan darah tinggi preeklamsia natrium garam")

    bs = vitals.get("BS")
    if isinstance(bs, (int, float)) and bs >= 7.8:
        terms.append("gula darah tinggi hiperglikemia diabetes melitus gestasional indeks glikemik")

    temp = vitals.get("BodyTemp")
    if isinstance(temp, (int, float)) and temp >= 100.4:
        terms.append("demam tinggi infeksi kehamilan minum air putih istirahat")

    hr = vitals.get("HeartRate")
    if isinstance(hr, (int, float)) and (hr > 115 or hr < 63):
        terms.append("denyut jantung abnormal berdebar istirahat konsultasi tenaga kesehatan")

    return " ".join(terms).strip()


def retrieve_guidelines(
    state: MaternalState,
    top_k: int = DEFAULT_TOP_K,
    knowledge_dir: Path = KNOWLEDGE_DIR,
) -> list[GuidelineChunk]:
    """Retrieve top-k relevant clinical guideline chunks using TF-IDF cosine similarity."""
    chunks = load_knowledge_base(knowledge_dir)
    if not chunks:
        return [dict(FALLBACK_GUIDELINE)]

    query = build_clinical_query(state)
    if not query:
        return [dict(chunk) for chunk in chunks[:top_k]]

    corpus = [f"{chunk['source']} {chunk['text']}" for chunk in chunks]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([*corpus, query])

    doc_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]
    scores = cosine_similarity(query_vector, doc_vectors).flatten()

    ranked_indices = scores.argsort()[::-1]
    selected: list[GuidelineChunk] = []
    for idx in ranked_indices:
        if scores[idx] <= 0 and selected:
            break
        selected.append(dict(chunks[idx]))
        if len(selected) >= top_k:
            break

    return selected or [dict(FALLBACK_GUIDELINE)]


def retriever_node(state: MaternalState) -> dict:
    """LangGraph node for Agent 4 (retriever)."""
    try:
        guidelines = retrieve_guidelines(state)
    except Exception:
        logger.warning("Agent 4 gagal mengambil pedoman; memakai fallback.", exc_info=True)
        guidelines = [dict(FALLBACK_GUIDELINE)]

    return {
        "guideline_context": guidelines,
        "trace": ["retriever"],
    }