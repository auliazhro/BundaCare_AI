"""BundaCare AI - Streamlit UI for the multi-agent graph.

Run from the project root:  streamlit run app.py
"""
import html
import json
import os
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from src.chat_graph import graph as chat_graph
from src.config import DISCLAIMER
from src.graph import graph
from src.simulation import build_scenes, run_with_events
from src.state import FEATURES


# Groq makes ~2 calls per patient (Agent 3 + Agent 5); keep LLM batches small so
# they stay under the per-minute rate limit. Template mode has no external calls.
MAX_BATCH_ROWS_TEMPLATE = 500
MAX_BATCH_ROWS_LLM = 15

# feature -> (label, unit, default, step, format)
FIELDS = {
    "Age": ("Usia Ibu", "tahun", 25.0, 1.0, "%.0f"),
    "SystolicBP": ("Tekanan Darah Sistolik", "mmHg", 120.0, 1.0, "%.0f"),
    "DiastolicBP": ("Tekanan Darah Diastolik", "mmHg", 80.0, 1.0, "%.0f"),
    "BS": ("Gula Darah (BS)", "mmol/L", 7.0, 0.1, "%.1f"),
    "BodyTemp": ("Suhu Tubuh", "°F", 98.6, 0.1, "%.1f"),
    "HeartRate": ("Detak Jantung", "bpm", 80.0, 1.0, "%.0f"),
}
PATHWAY_LABELS = {
    "rujukan_segera": "Rujukan segera",
    "pemantauan_ketat": "Pemantauan ketat",
    "pemantauan_rutin": "Pemantauan rutin",
    "tinjauan_manual": "Tinjauan manual oleh tenaga kesehatan",
}
PATHWAY_STYLES = {
    "rujukan_segera": ("#FCA5A5", "rgba(185, 28, 28, 0.22)", "rgba(248, 113, 113, 0.45)", "●"),
    "pemantauan_ketat": ("#FCD34D", "rgba(180, 83, 9, 0.22)", "rgba(251, 191, 36, 0.45)", "●"),
    "pemantauan_rutin": ("#86EFAC", "rgba(21, 128, 61, 0.22)", "rgba(74, 222, 128, 0.45)", "●"),
    "tinjauan_manual": ("#FDBA74", "rgba(154, 52, 18, 0.22)", "rgba(251, 146, 60, 0.45)", "●"),
}
CLINICAL_PARTS = {"jadwal_kontrol": "Jadwal kontrol", "rujukan": "Rujukan", "tanda_bahaya": "Tanda bahaya"}
NUTRITION_PARTS = {"nutrisi": "Nutrisi", "aktivitas": "Aktivitas"}
MAX_COMPLAINT_CHARS = 500

puskesmas_view = components.declare_component(
    "simulasi_puskesmas", path=str(Path(__file__).parent / "simulasi_puskesmas")
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(20, 16, 19, 0.85);
    backdrop-filter: blur(8px);
}

/* Latar gelap dengan sentuhan plum/burgundy lembut */
.stApp {
    background: radial-gradient(circle at top right, #2B1822 0%, #141013 45%, #110D10 100%);
}

/* Sidebar gelap bernuansa warm rose-plum */
section[data-testid="stSidebar"] {
    background-color: #1A1318;
    border-right: 1px solid #382530;
}

/* Hero Banner Dark Maternal Care */
.bunda-hero {
    background: linear-gradient(135deg, #6E2138 0%, #A83854 55%, #C9526D 100%);
    padding: 1.75rem 2rem;
    border-radius: 20px;
    color: #FFFFFF;
    border: 1px solid rgba(255, 182, 197, 0.25);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    margin-bottom: 1.4rem;
}
.bunda-hero-badge {
    display: inline-block;
    background: rgba(20, 16, 19, 0.32);
    border: 1px solid rgba(255, 210, 220, 0.35);
    color: #FFE4EC;
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-bottom: 0.65rem;
}
.bunda-hero h1 {
    color: #FFFFFF !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    margin: 0 0 0.35rem 0 !important;
    letter-spacing: -0.02em;
}
.bunda-hero p {
    color: #FCE7ED !important;
    font-size: 0.98rem;
    margin: 0;
    max-width: 680px;
    line-height: 1.5;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.6rem;
    background-color: #1F181D;
    padding: 0.4rem;
    border-radius: 14px;
    border: 1px solid #382530;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    color: #CFAAB6;
}
.stTabs [aria-selected="true"] {
    background-color: #34212B !important;
    color: #FF8DA4 !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}

/* Form Input Container */
div[data-testid="stForm"] {
    background-color: #1B1519;
    border: 1px solid #382530;
    border-radius: 18px;
    padding: 1.5rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}

/* Tombol Primary */
button[kind="primary"], div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #E05672 0%, #B83752 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 180, 196, 0.3) !important;
    border-radius: 12px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 16px rgba(224, 86, 114, 0.32) !important;
    transition: all 0.2s ease;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(224, 86, 114, 0.45) !important;
}

/* Kartu Bordered Container */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #1B1519;
    border: 1px solid #382530 !important;
    border-radius: 18px !important;
    padding: 0.35rem 0.5rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
    margin-bottom: 0.75rem;
}

/* Jalur Agen Pill Bar */
.trace-bar {
    background: #1B1519;
    border: 1px solid #382530;
    border-radius: 14px;
    padding: 0.75rem 1rem;
    margin: 0.75rem 0 1rem 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.84rem;
}
.trace-step {
    background: #2E1C25;
    color: #FF9CB0;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-weight: 600;
    border: 1px solid #522E3F;
}
.trace-arrow {
    color: #F06E88;
    font-weight: 700;
}

/* Pathway Banner */
.pathway-pill {
    padding: 0.9rem 1.15rem;
    border-radius: 14px;
    font-weight: 700;
    font-size: 1.02rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

/* RAG Guideline Card Item */
.rag-item {
    background: #221A20;
    border-left: 4px solid #F06E88;
    border-top: 1px solid #382530;
    border-right: 1px solid #382530;
    border-bottom: 1px solid #382530;
    border-radius: 0 12px 12px 0;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
}
.rag-source {
    font-size: 0.82rem;
    font-weight: 700;
    color: #FF9CB0;
    margin-bottom: 0.28rem;
}
.rag-text {
    font-size: 0.9rem;
    color: #EAD8DE;
    line-height: 1.55;
}

/* Advice Box */
.advice-box {
    background: #221A20;
    border: 1px solid #382530;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.6rem;
}
.advice-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #FF9CB0;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.advice-val {
    font-size: 0.92rem;
    color: #F5E8EC;
    line-height: 1.55;
}
</style>
"""


# ---------- logic (no Streamlit calls; covered by tests/test_app.py) ----------

def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY") and os.getenv("GROQ_MODEL"))


def run_patient(raw_vitals: dict, use_llm: bool) -> dict:
    return graph.invoke({"raw_vitals": raw_vitals}, config={"configurable": {"use_llm": use_llm}})


def ask_chat(messages: list[dict], report: dict, use_llm: bool) -> list[dict]:
    """Send the whole conversation plus the screening result to Agent 7; return it with the answer."""
    state = {"messages": [(m["role"], m["content"]) for m in messages], "last_report": report}
    answer = chat_graph.invoke(state, config={"configurable": {"use_llm": use_llm}})
    return [*messages, {"role": "assistant", "content": str(answer["messages"][-1].content)}]


def summarize(result: dict) -> dict:
    report = result.get("final_report") or {}
    confidence = report.get("confidence")
    return {
        "valid": report.get("is_valid"),
        "risk_level": report.get("risk_level"),
        "confidence": round(float(confidence), 3) if isinstance(confidence, (int, float)) else None,
        "care_pathway": report.get("care_pathway"),
        "safety_passed": report.get("safety_passed"),
        "jalur": " → ".join(report.get("trace") or []),
    }


def run_batch(df: pd.DataFrame, use_llm: bool, on_progress=None) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")
    if df.empty:
        raise ValueError("CSV tidak berisi baris data.")
    rows = []
    records = df.to_dict("records")
    for index, record in enumerate(records, start=1):
        raw = {feature: record[feature] for feature in FEATURES}
        rows.append({**raw, **summarize(run_patient(raw, use_llm))})
        if on_progress:
            on_progress(index / len(records))
    result = pd.DataFrame(rows)
    if "RiskLevel" in df.columns:
        result.insert(len(FEATURES), "label_dataset", df["RiskLevel"].to_numpy())
    return result


# ---------- UI ----------

def render_sidebar() -> bool:
    st.sidebar.markdown(
        """
        <div style="background:#231B21; border:1px solid #3D2834; border-radius:16px; padding:1rem; margin-bottom:1rem;">
            <div style="font-size:1.15rem; font-weight:800; color:#FF8DA4;">BundaCare AI</div>
            <div style="font-size:0.82rem; color:#D6B8C2; margin-top:0.25rem; line-height:1.45;">
                Pendamping skrining awal kesehatan maternal berbasis Buku KIA, Pedoman ANC Kemenkes RI, dan WHO.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.header("Status sistem")
    use_llm = False
    if groq_configured():
        st.sidebar.success(f"Groq aktif: `{os.getenv('GROQ_MODEL')}`")
        use_llm = st.sidebar.toggle("Gunakan Groq untuk saran dan chat (Agent 3, 5 & 7)", value=True)
    else:
        st.sidebar.info("Groq belum diatur di `.env`. Agent 3, 5 & 7 memakai template.")
    tracing = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    if tracing and not os.getenv("LANGSMITH_API_KEY"):
        st.sidebar.warning("`LANGSMITH_TRACING=true` tapi `LANGSMITH_API_KEY` kosong: trace tidak terkirim.")
    elif tracing:
        st.sidebar.success(f"Trace LangSmith aktif: project `{os.getenv('LANGSMITH_PROJECT', 'default')}`")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style="font-size:0.8rem; color:#D6B8C2; line-height:1.55;">
            <strong style="color:#FF9CB0;">Panduan Cepat Nilai Normal:</strong><br/>
            • Tekanan darah: < 140/90 mmHg<br/>
            • Suhu tubuh: 95.0 – 100.3 °F<br/>
            • Detak jantung: 63 – 115 bpm
        </div>
        """,
        unsafe_allow_html=True,
    )
    return use_llm


def start_job(key: str, work, *args) -> None:
    """Run slow work outside the script. Any click makes Streamlit abandon the running script and
    start a new one; the new one finds this job in session_state and waits for the same result."""
    st.session_state[key] = ThreadPoolExecutor(max_workers=1).submit(work, *args)


def finish_job(key: str, message: str):
    """Wait for the job and remove it. Returns None when there is no job."""
    job = st.session_state.get(key)
    if job is None:
        return None
    with st.spinner(message):
        wait([job])
    del st.session_state[key]
    return job.result()  # the caller must save this before its next st.* call


def render_single(use_llm: bool) -> None:
    with st.form("patient"):
        st.markdown("#### Data Pemeriksaan Tanda Vital Ibu Hamil")
        st.caption("Masukkan hasil pemeriksaan fisik ibu hamil sesuai catatan Buku KIA.")
        columns = st.columns(3)
        raw = {}
        for index, (feature, (label, unit, default, step, fmt)) in enumerate(FIELDS.items()):
            raw[feature] = columns[index % 3].number_input(
                f"{label} ({unit})", min_value=0.0, value=default, step=step, format=fmt, key=feature
            )
        st.caption("Suhu tubuh memakai satuan °F sesuai standar dataset klinis (37 °C = 98.6 °F).")
        submitted = st.form_submit_button("Jalankan skrining", type="primary")
    if submitted:
        st.session_state.pop("chat_job", None)  # its answer belongs to the previous screening
        start_job("screening_job", run_with_events, raw, use_llm)
    visit = st.session_state.setdefault("visit", {})
    finished = finish_job("screening_job", "Memproses analisis klinis...")
    if finished:
        result, events = finished
        visit.update(result=result, events=events, run_id=visit.get("run_id", 0) + 1, chat=[])
    if visit:
        render_result(visit["result"])
        render_chat(visit, use_llm)


def render_chat(visit: dict, use_llm: bool) -> None:
    with st.container(border=True):
        st.subheader("Agent 7 · Tanya keluhan")
        st.caption("Ceritakan keluhan Ibu. Jawaban memakai pedoman dan hasil skrining di atas.")
        history = st.container()
        question = st.chat_input("Contoh: kaki sering kram malam hari", max_chars=MAX_COMPLAINT_CHARS, key="complaint")
        if question:
            asked = [*visit["chat"], {"role": "user", "content": question}]
            start_job("chat_job", ask_chat, asked, visit["result"].get("final_report") or {}, use_llm)
        visit["chat"] = finish_job("chat_job", "Mencari jawaban di pedoman...") or visit["chat"]
        for message in visit["chat"]:
            history.chat_message(message["role"]).markdown(message["content"])


def render_simulation() -> None:
    st.markdown("#### Simulasi puskesmas")
    st.caption(
        "Putar ulang perjalanan pasien terakhir dari tab Pasien tunggal, sesuai urutan dan hasil agen yang sebenarnya. "
        "Klik petugas untuk melihat hasil kerjanya, seret untuk memutar ruangan, Ctrl + scroll untuk memperbesar."
    )
    if not st.toggle("Tampilkan simulasi 3D", key="show_simulation"):
        return
    visit = st.session_state.get("visit") or {}
    scenes = build_scenes(visit["result"], visit["events"], visit["chat"]) if visit else []
    puskesmas_view(scenes=scenes, run_id=visit.get("run_id"), key="puskesmas", default=None)


def render_result(result: dict) -> None:
    report = result.get("final_report") or {}
    trace = report.get("trace") or []

    st.markdown("**Jalur agen:** " + " → ".join(f"`{name}`" for name in trace))
    if trace:
        pills = ' <span class="trace-arrow">→</span> '.join(
            f'<span class="trace-step">{html.escape(name)}</span>' for name in trace
        )
        st.markdown(f'<div class="trace-bar">{pills}</div>', unsafe_allow_html=True)

    if report.get("alert_message"):
        st.error(report["alert_message"], icon=":material/warning:")
    elif report.get("care_pathway") == "tinjauan_manual":
        st.warning(f"Perlu tinjauan manual: {report.get('review_reason')}", icon=":material/clinical_notes:")

    top_left, top_right = st.columns([1, 1.35])
    with top_left:
        render_screening_card(report)
        render_pathway_card(report)
    with top_right:
        render_classifier_card(report, ran="classifier" in trace)

    render_retriever_card(result)

    advisors_ran = "clinical_advisor" in trace or "nutrition_advisor" in trace
    left, right = st.columns(2)
    with left:
        render_advice_card("Agent 3 · Klinis & rujukan", "clinical_advisor", CLINICAL_PARTS, report, advisors_ran)
    with right:
        render_advice_card("Agent 5 · Nutrisi & gaya hidup", "nutrition_advisor", NUTRITION_PARTS, report, advisors_ran)

    render_safety_card(result, report, trace)

    st.info(DISCLAIMER, icon=":material/info:")
    with st.expander("Detail laporan (JSON)"):
        st.json(json.loads(json.dumps(report, default=str)))


def render_pathway_card(report: dict) -> None:
    pathway = report.get("care_pathway")
    label = PATHWAY_LABELS.get(pathway, "-")
    fg, bg, border, dot = PATHWAY_STYLES.get(pathway, ("#D1D5DB", "rgba(75, 85, 99, 0.2)", "rgba(156, 163, 175, 0.4)", "●"))
    with st.container(border=True):
        st.subheader("Jalur perawatan")
        st.markdown(
            f'<div class="pathway-pill" style="color:{fg}; background:{bg}; border:1px solid {border};">'
            f'<span>{dot}</span><span>{html.escape(label)}</span></div>',
            unsafe_allow_html=True,
        )


def render_screening_card(report: dict) -> None:
    with st.container(border=True):
        st.subheader("Agent 1 · Skrining data")
        if report.get("is_valid"):
            st.success("Data valid dan lengkap", icon=":material/check_circle:")
        else:
            st.error("Data tidak valid", icon=":material/error:")
            for field, message in (report.get("validation_errors") or {}).items():
                st.write(f"- **{field}**: {message}")
        for field, message in (report.get("validation_warnings") or {}).items():
            st.caption(f"Catatan {field}: {message}")


def render_classifier_card(report: dict, ran: bool) -> None:
    with st.container(border=True):
        st.subheader("Agent 2 · Klasifikasi risiko")
        if not ran:
            st.caption("Tidak dijalankan pada jalur ini.")
            return
        confidence = report.get("confidence")
        left, right = st.columns(2)
        left.metric("Tingkat risiko", (report.get("risk_level") or "-").upper())
        right.metric("Keyakinan model", f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "-")
        probabilities = report.get("probabilities") or {}
        if probabilities:
            st.bar_chart(pd.Series(probabilities, name="probabilitas"), color="#F06E88")
        model_info = report.get("model_info") or {}
        st.caption(f"Model: {model_info.get('name', '-')} · dilatih: {model_info.get('trained_at', '-')}")


def render_retriever_card(result: dict) -> None:
    with st.container(border=True):
        st.subheader("Agent 4 · Pedoman (RAG)")
        chunks = result.get("guideline_context") or []
        if not chunks:
            st.caption("Pedoman klinis belum dimuat pada jalur ini.")
            return
        st.caption("Landasan referensi resmi Buku KIA, Kemenkes RI, dan WHO yang relevan dengan kondisi ibu:")
        for chunk in chunks:
            source = html.escape(str(chunk.get("source", "tanpa sumber")))
            text = html.escape(str(chunk.get("text", "")))
            st.markdown(
                f'<div class="rag-item">'
                f'<div class="rag-source">{source}</div>'
                f'<div class="rag-text">{text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_advice_card(title: str, agent: str, parts: dict, report: dict, ran: bool) -> None:
    with st.container(border=True):
        st.subheader(title)
        if not ran:
            st.caption("Tidak dijalankan pada jalur ini.")
            return
        mode = (report.get("advisor_modes") or {}).get(agent, "-")
        badge_text = "AI LLM (Groq)" if mode == "llm" else "Template Klinis Terverifikasi"
        st.caption(f"Sumber penyusunan: **{badge_text}**")
        recommendation = report.get("recommendation") or {}
        for key, label in parts.items():
            val = html.escape(str(recommendation.get(key, "-")))
            st.markdown(
                f'<div class="advice-box">'
                f'<div class="advice-label">{html.escape(label)}</div>'
                f'<div class="advice-val">{val}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_safety_card(result: dict, report: dict, trace: list) -> None:
    with st.container(border=True):
        st.subheader("Agent 6 · Pemeriksa keamanan")
        if "safety_check" not in trace:
            st.caption("Tidak dijalankan pada jalur ini.")
            return
        rounds = trace.count("safety_check")
        if "fallback" in trace:
            st.warning(f"Gagal setelah {rounds} pemeriksaan; saran diganti template aman.", icon=":material/warning:")
        elif report.get("safety_passed"):
            st.success(f"Lolos audit keamanan klinis pada pemeriksaan ke-{rounds}.", icon=":material/verified_user:")
        for issue in result.get("safety_issues") or []:
            st.caption(f"- {issue}")


def render_batch(use_llm: bool) -> None:
    st.markdown("#### Skrining Massal (Batch Posyandu / Puskesmas)")
    st.write(f"Unggah file CSV dengan kolom wajib: `{', '.join(FEATURES)}`.")
    uploaded = st.file_uploader("File CSV", type="csv")
    batch_llm = use_llm and st.checkbox(
        f"Pakai Groq untuk saran (lebih lambat, maks {MAX_BATCH_ROWS_LLM} baris)",
        value=False,
        disabled=not use_llm,
    )
    if uploaded is None:
        return
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"CSV tidak bisa dibaca: {exc}")
        return
    limit = MAX_BATCH_ROWS_LLM if batch_llm else MAX_BATCH_ROWS_TEMPLATE
    if len(df) > limit:
        st.warning(f"File berisi {len(df)} baris; hanya {limit} baris pertama yang diproses.")
        df = df.head(limit)
    if st.button("Proses batch", type="primary"):
        progress = st.progress(0.0)
        try:
            out = run_batch(df, batch_llm, progress.progress)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state["batch"] = {"file_id": uploaded.file_id, "out": out}
    saved = st.session_state.get("batch")
    if saved and saved["file_id"] == uploaded.file_id:
        render_batch_result(saved["out"])


def render_batch_result(out: pd.DataFrame) -> None:
    counts = out["care_pathway"].map(PATHWAY_LABELS).value_counts()
    columns = st.columns(max(len(counts), 1))
    for column, (label, count) in zip(columns, counts.items()):
        column.metric(label, count)
    if "label_dataset" in out.columns:
        scored = out[out["risk_level"].notna() & out["label_dataset"].notna()]
        if len(scored):
            agreement = (scored["risk_level"] == scored["label_dataset"]).mean()
            st.caption(
                f"Kesesuaian prediksi dengan label dataset: {agreement:.0%} dari {len(scored)} baris yang diklasifikasi. "
                "Sebagian baris dataset dipakai saat training, jadi angka ini bukan akurasi model."
            )
    st.dataframe(out, use_container_width=True)
    st.download_button("Unduh hasil skrining (CSV)", out.to_csv(index=False).encode("utf-8"), "hasil_bundacare.csv", "text/csv")


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="BundaCare AI · Kesehatan Ibu Hamil", page_icon=":material/favorite:", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="bunda-hero">
            <div class="bunda-hero-badge">Pendamping Kesehatan Maternal · Buku KIA & WHO</div>
            <h1>BundaCare AI</h1>
            <p>Sistem skrining awal risiko kehamilan berbasis Multi-Agent AI untuk membantu bidan, kader posyandu, dan pemantauan kesehatan ibu hamil secara cepat, terarah, dan aman.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    use_llm = render_sidebar()
    single, batch, simulation = st.tabs(["Pasien tunggal", "Batch CSV", "Simulasi puskesmas"])
    with single:
        render_single(use_llm)
    with batch:
        render_batch(use_llm)
    with simulation:
        render_simulation()


if __name__ == "__main__":
    main()