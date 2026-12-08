"""BundaCare AI - Streamlit UI for the multi-agent graph.

Run from the project root:  streamlit run app.py
"""
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import DISCLAIMER
from src.graph import graph
from src.state import FEATURES


# Groq makes ~2 calls per patient (Agent 3 + Agent 5); keep LLM batches small so
# they stay under the per-minute rate limit. Template mode has no external calls.
MAX_BATCH_ROWS_TEMPLATE = 500
MAX_BATCH_ROWS_LLM = 15

# feature -> (label, unit, default, step, format)
FIELDS = {
    "Age": ("Usia", "tahun", 25.0, 1.0, "%.0f"),
    "SystolicBP": ("Tekanan darah sistolik", "mmHg", 120.0, 1.0, "%.0f"),
    "DiastolicBP": ("Tekanan darah diastolik", "mmHg", 80.0, 1.0, "%.0f"),
    "BS": ("Gula darah", "mmol/L", 7.0, 0.1, "%.1f"),
    "BodyTemp": ("Suhu tubuh", "°F", 98.6, 0.1, "%.1f"),
    "HeartRate": ("Detak jantung", "bpm", 80.0, 1.0, "%.0f"),
}
PATHWAY_LABELS = {
    "rujukan_segera": "Rujukan segera",
    "pemantauan_ketat": "Pemantauan ketat",
    "pemantauan_rutin": "Pemantauan rutin",
    "tinjauan_manual": "Tinjauan manual oleh tenaga kesehatan",
}
CLINICAL_PARTS = {"jadwal_kontrol": "Jadwal kontrol", "rujukan": "Rujukan", "tanda_bahaya": "Tanda bahaya"}
NUTRITION_PARTS = {"nutrisi": "Nutrisi", "aktivitas": "Aktivitas"}


# ---------- logic (no Streamlit calls; covered by tests/test_app.py) ----------

def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY") and os.getenv("GROQ_MODEL"))


def run_patient(raw_vitals: dict, use_llm: bool) -> dict:
    return graph.invoke({"raw_vitals": raw_vitals}, config={"configurable": {"use_llm": use_llm}})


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
    st.sidebar.header("Status sistem")
    use_llm = False
    if groq_configured():
        st.sidebar.success(f"Groq aktif: `{os.getenv('GROQ_MODEL')}`")
        use_llm = st.sidebar.toggle("Gunakan Groq untuk saran (Agent 3 & 5)", value=True)
    else:
        st.sidebar.info("Groq belum diatur di `.env`. Agent 3 & 5 memakai template.")
    tracing = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    if tracing and not os.getenv("LANGSMITH_API_KEY"):
        st.sidebar.warning("`LANGSMITH_TRACING=true` tapi `LANGSMITH_API_KEY` kosong: trace tidak terkirim.")
    elif tracing:
        st.sidebar.success(f"Trace LangSmith aktif: project `{os.getenv('LANGSMITH_PROJECT', 'default')}`")
    st.sidebar.caption("Agent 4 (RAG pedoman) belum terhubung ke graf.")
    return use_llm


def render_single(use_llm: bool) -> None:
    with st.form("patient"):
        columns = st.columns(3)
        raw = {}
        for index, (feature, (label, unit, default, step, fmt)) in enumerate(FIELDS.items()):
            raw[feature] = columns[index % 3].number_input(
                f"{label} ({unit})", min_value=0.0, value=default, step=step, format=fmt, key=feature
            )
        st.caption("Suhu memakai °F seperti dataset (37 °C = 98.6 °F).")
        submitted = st.form_submit_button("Jalankan skrining", type="primary")
    if submitted:
        with st.spinner("Agen sedang bekerja..."):
            st.session_state["result"] = run_patient(raw, use_llm)
    if "result" in st.session_state:
        render_result(st.session_state["result"])


def render_result(result: dict) -> None:
    report = result.get("final_report") or {}
    trace = report.get("trace") or []
    st.markdown("**Jalur agen:** " + " → ".join(f"`{name}`" for name in trace))

    if report.get("alert_message"):
        st.error(f"🚨 {report['alert_message']}")
    elif report.get("care_pathway") == "tinjauan_manual":
        st.warning(f"Perlu tinjauan manual: {report.get('review_reason')}")

    render_screening_card(report)
    render_classifier_card(report, ran="classifier" in trace)
    with st.container(border=True):
        st.subheader("Jalur perawatan")
        st.write(PATHWAY_LABELS.get(report.get("care_pathway"), "-"))
    render_retriever_card(result)
    advisors_ran = "clinical_advisor" in trace or "nutrition_advisor" in trace
    left, right = st.columns(2)
    with left:
        render_advice_card("Agent 3 · Klinis & rujukan", "clinical_advisor", CLINICAL_PARTS, report, advisors_ran)
    with right:
        render_advice_card("Agent 5 · Nutrisi & gaya hidup", "nutrition_advisor", NUTRITION_PARTS, report, advisors_ran)
    render_safety_card(result, report, trace)

    st.info(DISCLAIMER)
    with st.expander("Detail laporan (JSON)"):
        st.json(json.loads(json.dumps(report, default=str)))


def render_screening_card(report: dict) -> None:
    with st.container(border=True):
        st.subheader("Agent 1 · Skrining data")
        if report.get("is_valid"):
            st.success("Data valid")
        else:
            st.error("Data tidak valid")
            for field, message in (report.get("validation_errors") or {}).items():
                st.write(f"- **{field}**: {message}")
        for field, message in (report.get("validation_warnings") or {}).items():
            st.caption(f"⚠️ {field}: {message}")


def render_classifier_card(report: dict, ran: bool) -> None:
    with st.container(border=True):
        st.subheader("Agent 2 · Klasifikasi risiko")
        if not ran:
            st.caption("Tidak dijalankan pada jalur ini.")
            return
        confidence = report.get("confidence")
        left, right = st.columns(2)
        left.metric("Tingkat risiko", report.get("risk_level") or "-")
        right.metric("Keyakinan model", f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "-")
        probabilities = report.get("probabilities") or {}
        if probabilities:
            st.bar_chart(pd.Series(probabilities, name="probabilitas"))
        model_info = report.get("model_info") or {}
        st.caption(f"Model: {model_info.get('name', '-')} · dilatih: {model_info.get('trained_at', '-')}")


def render_retriever_card(result: dict) -> None:
    with st.container(border=True):
        st.subheader("Agent 4 · Pedoman (RAG)")
        chunks = result.get("guideline_context") or []
        if not chunks:
            st.caption("Belum terhubung: saran belum memakai pedoman resmi.")
        for chunk in chunks:
            st.write(f"- **{chunk.get('source', 'tanpa sumber')}**: {chunk.get('text', '')}")


def render_advice_card(title: str, agent: str, parts: dict, report: dict, ran: bool) -> None:
    with st.container(border=True):
        st.subheader(title)
        if not ran:
            st.caption("Tidak dijalankan pada jalur ini.")
            return
        mode = (report.get("advisor_modes") or {}).get(agent, "-")
        st.caption(f"Mode: {'LLM (Groq)' if mode == 'llm' else 'template'}")
        recommendation = report.get("recommendation") or {}
        for key, label in parts.items():
            st.markdown(f"**{label}:** {recommendation.get(key, '-')}")


def render_safety_card(result: dict, report: dict, trace: list) -> None:
    with st.container(border=True):
        st.subheader("Agent 6 · Pemeriksa keamanan")
        if "safety_check" not in trace:
            st.caption("Tidak dijalankan pada jalur ini.")
            return
        rounds = trace.count("safety_check")
        if "fallback" in trace:
            st.warning(f"Gagal setelah {rounds} pemeriksaan; saran diganti template aman.")
        elif report.get("safety_passed"):
            st.success(f"Lolos pada pemeriksaan ke-{rounds}.")
        for issue in result.get("safety_issues") or []:
            st.caption(f"- {issue}")


def render_batch(use_llm: bool) -> None:
    st.write(f"Unggah CSV dengan kolom: `{', '.join(FEATURES)}`. File dataset kelompok bisa dipakai langsung.")
    uploaded = st.file_uploader("File CSV", type="csv")
    # `use_llm and ...`: turning Groq off in the sidebar always wins over a stale checkbox.
    batch_llm = use_llm and st.checkbox(
        f"Pakai Groq untuk saran (lebih lambat, maks {MAX_BATCH_ROWS_LLM} baris)",
        value=False,
        disabled=not use_llm,
    )
    if uploaded is None:
        return
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:  # malformed upload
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
    if saved and saved["file_id"] == uploaded.file_id:  # never show results of another file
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
    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"), "hasil_bundacare.csv", "text/csv")


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="BundaCare AI", page_icon="🤰", layout="wide")
    st.title("BundaCare AI")
    st.caption("Skrining awal risiko kehamilan dengan sistem multi-agent (LangGraph). Untuk bidan dan kader posyandu.")
    use_llm = render_sidebar()
    single, batch = st.tabs(["Pasien tunggal", "Batch CSV"])
    with single:
        render_single(use_llm)
    with batch:
        render_batch(use_llm)


if __name__ == "__main__":
    main()
