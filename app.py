"""BundaCare AI - Streamlit UI for the multi-agent graph.

Run from the project root:  streamlit run app.py
Pages: welcome -> role -> (prep) -> data -> result -> agents, plus batch for CSV files.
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

from frontend.flow import flow_svg, path_steps
from frontend.mascot import mascots
from src.chat_graph import graph as chat_graph
from src.config import DISCLAIMER
from src.graph import graph
from src.simulation import build_scenes, run_with_events, split_sources
from src.state import FEATURES


# Groq makes ~2 calls per patient (Agent 3 + Agent 5); keep LLM batches small so
# they stay under the per-minute rate limit. Template mode has no external calls.
MAX_BATCH_ROWS_TEMPLATE = 500
MAX_BATCH_ROWS_LLM = 15
MAX_COMPLAINT_CHARS = 500
MGDL_PER_MMOL = 18  # blood glucose

# feature -> (label, unit, default, step, digits, hint), for midwives and health volunteers
FIELDS = {
    "SystolicBP": ("Tensi atas (sistolik)", "mmHg", 120.0, 1.0, 0, "Normal di bawah 140"),
    "DiastolicBP": ("Tensi bawah (diastolik)", "mmHg", 80.0, 1.0, 0, "Normal di bawah 90"),
    "BS": ("Gula darah", "mmol/L", 7.0, 0.1, 1, "Tulis sesuai hasil alat"),
    "BodyTemp": ("Suhu tubuh", "°F", 98.6, 0.1, 1, "37 °C sama dengan 98,6 °F"),
    "HeartRate": ("Detak jantung", "bpm", 80.0, 1.0, 0, "Acuan 63 sampai 115"),
    "Age": ("Usia", "tahun", 25.0, 1.0, 0, "Usia ibu saat ini"),
}
MOTHER_LABELS = {
    "SystolicBP": "Angka atas", "DiastolicBP": "Angka bawah", "BS": "Gula darah",
    "BodyTemp": "Suhu badan", "HeartRate": "Denyut jantung", "Age": "Usia Ibu",
}
PATHWAY_LABELS = {
    "rujukan_segera": "Rujukan segera",
    "pemantauan_ketat": "Pemantauan ketat",
    "pemantauan_rutin": "Pemantauan rutin",
    "tinjauan_manual": "Tinjauan manual",
}
PATHWAY_TONES = {
    "rujukan_segera": "red",
    "pemantauan_ketat": "yellow",
    "pemantauan_rutin": "green",
    "tinjauan_manual": "orange",
}
# pathway -> (title, sentence) for the mother herself
MOTHER_VERDICTS = {
    "rujukan_segera": ("Segera ke puskesmas atau rumah sakit",
                       "Dari angka yang Ibu masukkan, risikonya tinggi. Berangkat hari ini juga, jangan menunggu."),
    "pemantauan_ketat": ("Kontrol lebih sering",
                         "Dari angka yang Ibu masukkan, risikonya sedang. Hubungi bidan untuk mengatur jadwal kontrol."),
    "pemantauan_rutin": ("Lanjut kontrol rutin",
                         "Dari angka yang Ibu masukkan, risikonya rendah. Tetap periksa ke bidan sesuai jadwal."),
}
STAFF_NOTES = {
    "pemantauan_ketat": "Risiko sedang. Ibu perlu kontrol lebih sering dari biasanya.",
    "pemantauan_rutin": "Risiko rendah. Ibu bisa melanjutkan kontrol rutin.",
}
RISK_LABELS = {"low risk": "Rendah", "mid risk": "Sedang", "high risk": "Tinggi"}
ADVICE_PARTS = {"rujukan": "Rujukan", "jadwal_kontrol": "Jadwal kontrol", "nutrisi": "Nutrisi", "aktivitas": "Aktivitas"}
ADVISOR_PARTS = {
    "clinical_advisor": {"rujukan": "Rujukan", "jadwal_kontrol": "Jadwal kontrol", "tanda_bahaya": "Tanda bahaya"},
    "nutrition_advisor": {"nutrisi": "Nutrisi", "aktivitas": "Aktivitas"},
}
DANGER_SIGNS = (  # same signs as the reviewed template of Agent 3; used when no advice was written
    "Tensi 140/90 atau lebih, sakit kepala hebat, pandangan kabur, nyeri ulu hati, kejang, sesak napas, bengkak "
    "mendadak di wajah atau tangan, perdarahan, keluar air ketuban, atau gerakan janin berkurang."
)

ROOT = Path(__file__).parent
STYLE_FILE = ROOT / "frontend" / "style.css"
puskesmas_view = components.declare_component("simulasi_puskesmas", path=str(ROOT / "simulasi_puskesmas"))
alur_view = components.declare_component("alur_agent", path=str(ROOT / "alur_agent"))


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


def percent(value: object) -> str:
    return f"{value:.0%}" if isinstance(value, (int, float)) else "-"


def mother_vitals(age: float, systolic: float, diastolic: float, pulse: float, celsius: float,
                  sugar: float | None, sugar_unit: str) -> dict:
    """Home units -> the model's units. A missing glucose stays None: it is never guessed."""
    if sugar is not None and sugar_unit == "mg/dL":
        sugar = round(sugar / MGDL_PER_MMOL, 1)
    return {
        "Age": age, "SystolicBP": systolic, "DiastolicBP": diastolic, "BS": sugar,
        "BodyTemp": round(celsius * 9 / 5 + 32, 1), "HeartRate": pulse,
    }


def is_incomplete(report: dict) -> bool:
    """Only the blood glucose is missing; every other number was accepted."""
    errors = report.get("validation_errors") or {}
    return set(errors) == {"BS"} and (report.get("input") or {}).get("BS") is None


def chat_report(report: dict) -> dict:
    """Agent 7 compares numbers with the input, so numbers that were not given must not be in it."""
    given = {name: value for name, value in (report.get("input") or {}).items() if value is not None}
    return {**report, "input": given}


def verdict(report: dict, mother: bool) -> tuple[str, str, str]:
    """Title, sentence and colour of the result."""
    pathway = report.get("care_pathway")
    tone = PATHWAY_TONES.get(pathway, "orange")
    if is_incomplete(report):
        return ("Angkanya belum lengkap",
                "Gula darah belum ada, jadi tingkat risikonya belum bisa dihitung. Kami tidak menebak angkanya.", tone)
    if not mother:
        note = report.get("alert_message") or report.get("review_reason") or STAFF_NOTES.get(pathway, "")
        return PATHWAY_LABELS.get(pathway, "-"), note, tone
    if pathway in MOTHER_VERDICTS:
        return *MOTHER_VERDICTS[pathway], tone
    if not report.get("is_valid"):
        return "Angkanya perlu dicek lagi", "Ada angka yang di luar batas wajar alat ukur:", tone
    return ("Perlu diperiksa langsung oleh bidan",
            "Sistem belum cukup yakin membaca angka Ibu. Minta bidan atau puskesmas memeriksa langsung.", tone)


def vital_checks(report: dict, mother: bool) -> list[str]:
    """Numbers past Agent 1's reference limits, said next to the result: the model can still answer "low risk"."""
    flagged = report.get("validation_warnings") or {}
    vitals = report.get("input") or {}
    if report.get("care_pathway") == "rujukan_segera":
        return []  # the result already sends her to a hospital
    lines = []
    if "SystolicBP" in flagged or "DiastolicBP" in flagged:
        severe = vitals["SystolicBP"] >= 160 or vitals["DiastolicBP"] >= 110
        lines.append(
            f"Tensi {vitals['SystolicBP']:.0f}/{vitals['DiastolicBP']:.0f} termasuk "
            + ("sangat tinggi. Segera ke fasilitas kesehatan hari ini." if severe
               else "tinggi. Periksakan ke bidan atau puskesmas secepatnya, jangan menunggu jadwal.")
        )
    if "BodyTemp" in flagged:
        low = vitals["BodyTemp"] < 95
        lines.append(f"Suhu {'terlalu rendah' if low else 'termasuk demam'}. Periksakan ke tenaga kesehatan.")
    if "HeartRate" in flagged:
        lines.append(
            f"{'Denyut' if mother else 'Detak'} jantung {vitals['HeartRate']:.0f} di luar acuan 63 sampai 115. "
            + ("Ukur ulang, dan tunjukkan ke bidan kalau hasilnya sama." if mother else "Periksa ulang.")
        )
    return lines


def node_outputs(result: dict) -> dict[str, str]:
    """Short text inside each box of the diagram: what that agent handed over."""
    report = result.get("final_report") or {}
    risk = RISK_LABELS.get(report.get("risk_level"), "-").lower()
    return {
        "screening": "data valid" if report.get("is_valid") else "data tidak valid",
        "classifier": f"risiko {risk}, {percent(report.get('confidence'))}",
        "retriever": f"memberi: {len(result.get('guideline_context') or [])} pedoman",
        "clinical_advisor": "rujukan, jadwal",
        "nutrition_advisor": "nutrisi, aktivitas",
        "safety_check": "memberi: lolos" if report.get("safety_passed") else "belum lolos",
    }


def node_details(result: dict) -> dict[str, dict]:
    """Panel under the diagram, per box that ran: title, one sentence, and [label, text] rows."""
    report = result.get("final_report") or {}
    trace = report.get("trace") or []
    modes = report.get("advisor_modes") or {}
    recommendation = report.get("recommendation") or {}
    chunks = result.get("guideline_context") or []
    notes = {**(report.get("validation_errors") or {}), **(report.get("validation_warnings") or {})}
    model = report.get("model_info") or {}
    probabilities = report.get("probabilities") or {}
    rounds = trace.count("safety_check")

    def advisor(agent: str) -> tuple[str, list]:
        maker = "AI (Groq)" if modes.get(agent) == "llm" else "template yang sudah disiapkan"
        parts = [[label, str(recommendation.get(key, "-"))] for key, label in ADVISOR_PARTS[agent].items()]
        return f"Menyusun saran dari pedoman Agent 4, memakai {maker}. Bekerja bersamaan dengan agent saran lainnya.", parts

    pathway = "Menentukan jalur perawatan dari hasil Agent 2, lalu meneruskannya ke Agent 4."
    if "fallback" in trace:
        safety = f"Saran belum lolos setelah {rounds} kali pemeriksaan, jadi diganti saran cadangan yang aman."
    elif rounds > 1:
        safety = f"Saran sempat dikembalikan untuk direvisi, lalu lolos pada pemeriksaan ke-{rounds}."
    else:
        safety = "Memeriksa saran Agent 3 dan 5: tidak ada dosis obat, diagnosis, atau angka karangan. Lolos."
    content = {
        "screening": ("Agent 1: Skrining data",
                      "Memeriksa apakah angkanya lengkap dan masuk akal sebelum dipakai agent lain.",
                      [[FIELDS[name][0], message] for name, message in notes.items()]),
        "classifier": ("Agent 2: Klasifikasi risiko",
                       f"Memprediksi tingkat risiko dengan model {model.get('name', '-')}, dilatih {model.get('trained_at', '-')}.",
                       [[f"Risiko {RISK_LABELS[key].lower()}", percent(probabilities[key])]
                        for key in RISK_LABELS if key in probabilities]),
        "emergency": ("Jalur: Rujukan segera", pathway, [["Peringatan", str(report.get("alert_message"))]]),
        "monitoring": ("Jalur: Pemantauan ketat", pathway, []),
        "routine": ("Jalur: Pemantauan rutin", pathway, []),
        "review": ("Jalur: Tinjauan manual", "Kasus ini diserahkan ke manusia, jadi agent saran tidak dijalankan.",
                   [["Alasan", str(report.get("review_reason"))]]),
        "retriever": ("Agent 4: Pencari pedoman (RAG)",
                      "Mencari bagian pedoman yang sesuai, lalu memberikannya ke Agent 3 dan 5.",
                      [[str(chunk.get("source", "Pedoman")), str(chunk.get("text", ""))] for chunk in chunks]),
        "clinical_advisor": ("Agent 3: Saran klinis", *advisor("clinical_advisor")),
        "nutrition_advisor": ("Agent 5: Saran nutrisi", *advisor("nutrition_advisor")),
        "safety_check": ("Agent 6: Pemeriksa keamanan", safety,
                         [["Masalah", issue] for issue in result.get("safety_issues") or []]),
        "fallback": ("Saran cadangan", "Mengganti saran yang tidak lolos dengan template yang aman.", []),
        "report": ("Laporan akhir", "Menggabungkan hasil semua agent menjadi satu laporan.",
                   [["Jalur perawatan", PATHWAY_LABELS.get(report.get("care_pathway"), "-")]]),
    }
    return {
        name: {"title": title, "intro": intro, "lines": lines}
        for name, (title, intro, lines) in content.items() if name in trace
    }


# ---------- UI ----------

def text(value: object) -> str:
    return html.escape(str(value))


def number(value: float, digits: int = 0) -> str:
    """Indonesian decimal comma: 98.6 -> 98,6."""
    return f"{value:.{digits}f}".replace(".", ",")


def go(page: str) -> None:
    st.session_state["page"] = page
    # What was typed becomes the starting value when the form opens again (Streamlit forgets hidden widgets).
    st.session_state["initial"] = dict(st.session_state.get("typed", {}))


def is_mother() -> bool:
    return st.session_state.get("role") == "ibu"


def render_top(step: int | None = None) -> None:
    items = "".join(
        f'<li{" class=now aria-current=step" if i == step else ""}><i>{i}</i>{label}</li>'
        for i, label in enumerate(("Isi data", "Hasil dan saran", "Cara kerja agent"), start=1)
    )
    steps = f'<ol class="steps">{items}</ol>' if step else ""
    st.html(f'<div class="top"><span class="logo">BundaCare AI</span>{steps}</div>')


def render_title(title: str, lead: str = "") -> None:
    st.html(f'<h1 class="title">{text(title)}</h1>' + (f'<p class="lead">{text(lead)}</p>' if lead else ""))


def button_row(note: str = ""):
    """A note on the left, buttons on the right."""
    left, right = st.columns([1, 1], vertical_alignment="center")
    if note:
        left.html(f'<p class="small">{text(note)}</p>')
    return right.container(horizontal=True, horizontal_alignment="right")


def scroll_to_top(page: str) -> None:
    """Streamlit keeps the old scroll position when the content changes to another page."""
    if st.session_state.get("scrolled") == page:
        return
    st.session_state["scrolled"] = page
    components.html(
        f"<script>/* {page} */ const main = window.parent.document.querySelector('[data-testid=\"stMain\"]');"
        "if (main) main.scrollTo(0, 0);</script>",
        height=0,
    )


def render_sidebar() -> bool:
    st.sidebar.header("Pengaturan")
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

# ----- onboarding -----

def render_welcome() -> None:
    with st.container(key="welcome"):
        hero, crowd = st.columns([13, 19])
        with hero.container(key="hero"):
            st.html('<span class="logo">BundaCare AI</span>')
            with st.container():
                render_title(
                    "Halo, Bu. Yuk cek risiko kehamilan",
                    "Masukkan hasil ukur dari rumah atau puskesmas. "
                    "BundaCare membantu membaca risikonya dan memberi saran.",
                )
                st.button("Mulai", key="start", on_click=go, args=("role",))
            st.html('<p class="small">Bukan diagnosis medis. Keputusan tetap di tangan tenaga kesehatan.</p>')
        with crowd.container(key="crowd"):
            st.html(mascots("bidan_berhijab", "ibu_tanpa_hijab", "ibu_berhijab", "kader_tanpa_hijab"))


def choose_role(role: str) -> None:
    st.session_state["role"] = role
    go("prep" if role == "ibu" else "data")


def render_role() -> None:
    render_top()
    with st.container(key="role"):
        render_title("Siapa yang mengisi hari ini?", "Kami sesuaikan bahasa dan bantuannya.")
        for column, (role, pair, title, detail) in zip(st.columns(2, gap="medium"), (
            ("ibu", ("ibu_berhijab", "ibu_tanpa_hijab"), "Saya ibu hamil",
             "Pakai hasil alat ukur di rumah atau catatan dari bidan."),
            ("nakes", ("bidan_tanpa_hijab", "kader_berhijab"), "Saya bidan atau kader",
             "Periksa satu ibu, atau banyak ibu dari file CSV."),
        )):
            with column.container(key=f"pick_{role}"):
                st.html(f'{mascots(*pair)}<h2 class="title">{title}</h2><p>{detail}</p>')
                st.button("Pilih", key=f"choose_{role}", type="primary", use_container_width=True,
                          on_click=choose_role, args=(role,))
        st.button("Kembali", on_click=go, args=("welcome",))


def render_prep() -> None:
    render_top()
    with st.container(key="prep"):
        picture, words = st.columns([1, 3.2], gap="large", vertical_alignment="center")
        picture.html(mascots("bidan_berhijab"))
        with words:
            render_title(
                "Siapkan alat ukurnya, Bu",
                "Duduk tenang 5 menit sebelum mengukur tensi. Hasil dari buku KIA atau bidan juga bisa dipakai.",
            )
            st.html(
                '<ul class="tools"><li><b>Alat tensi</b><span>angka atas, angka bawah, dan denyut</span></li>'
                "<li><b>Termometer</b><span>suhu badan</span></li>"
                "<li><b>Alat cek gula darah</b><span>boleh dilewati kalau tidak punya</span></li></ul>"
            )
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.button("Kembali", on_click=go, args=("role",))
                st.button("Isi angkanya", type="primary", on_click=go, args=("data",))


# ----- step 1: the numbers -----

def number_field(column, name: str, label: str, unit: str, hint: str, *, value=None, example: str = "",
                 step: float = 1.0, digits: int = 0) -> float | None:
    """Number input that remembers its value when the user comes back to this page."""
    initial = st.session_state.get("initial", {})
    result = column.number_input(
        f"{label} ({unit})", min_value=0.0, value=initial.get(name, value), step=step, format=f"%.{digits}f",
        placeholder=f"contoh: {example}" if example else None, key=name,
    )
    st.session_state.setdefault("typed", {})[name] = result
    column.html(f'<p class="small">{text(hint)}</p>')
    return result


def heading(column, title: str) -> None:
    column.html(f'<h3 class="title">{title}</h3>')


def device_svg(systolic: float | None, diastolic: float | None, pulse: float | None) -> str:
    """A blood pressure monitor that shows what has been typed so far."""
    rows = "".join(
        f'<text x="38" y="{y - 8}" font-size="15" fill="#6B5A63">{label}</text>'
        f'<text x="120" y="{y}" font-size="{size}" fill="{"#2B2026" if value is not None else "#9DB3A6"}">'
        f'{number(value) if value is not None else example}</text>'
        for label, value, example, y, size in (
            ("SYS", systolic, "120", 82, 44), ("DIA", diastolic, "80", 138, 44), ("PUL", pulse, "80", 184, 30),
        )
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="280" height="250" viewBox="0 0 280 250" '
        'font-family="Plus Jakarta Sans, Segoe UI, sans-serif" font-weight="700">'
        '<rect x="2" y="2" width="276" height="246" rx="28" fill="#FFFFFF" stroke="#CDBBC3" stroke-width="2"/>'
        f'<rect x="22" y="22" width="236" height="176" rx="14" fill="#DDE9E2"/>{rows}'
        '<circle cx="140" cy="223" r="14" fill="#9D2F55"/></svg>'
    )


def start_screening(raw: dict, shown: str, use_llm: bool) -> None:
    st.session_state.pop("chat_job", None)  # its answer belongs to the previous screening
    st.session_state["pending"] = {"shown": shown, "role": st.session_state.get("role")}
    start_job("screening_job", run_with_events, raw, use_llm)


def finish_screening(result: dict, events: list[dict]) -> None:
    visit = st.session_state.setdefault("visit", {})
    visit.update(
        result=result, events=events, run_id=visit.get("run_id", 0) + 1, chat=[],
        **st.session_state.pop("pending", {"shown": "", "role": None}),
    )
    go("result")


def render_data(use_llm: bool) -> None:
    render_top(1)
    if is_mother():
        render_mother_form(use_llm)
    else:
        render_staff_form(use_llm)
    finished = finish_job("screening_job", "Para agent sedang memeriksa datanya...")
    if finished:
        finish_screening(*finished)
        st.rerun()


def render_mother_form(use_llm: bool) -> None:
    """Units of home devices; converted to the model's units before the graph sees them."""
    render_title("Berapa hasil ukur Ibu?", "Salin angkanya persis seperti di alat.")
    with st.container(key="group_tensi"):
        picture, fields = st.columns([1, 2.4], gap="large")
        with fields:
            heading(st, "Dari alat tensi")
            one, two, _ = st.columns([2, 2, 1])
            systolic = number_field(one, "ibu_sys", "Angka atas", "mmHg", "Di alat tertulis SYS", example="120")
            diastolic = number_field(two, "ibu_dia", "Angka bawah", "mmHg", "Di alat tertulis DIA", example="80")
            one, _ = st.columns([2, 3])
            pulse = number_field(one, "ibu_pul", "Denyut jantung", "per menit", "Di alat tertulis PUL", example="80")
        picture.image(device_svg(systolic, diastolic, pulse), use_container_width=True)
    with st.container(key="group_suhu"):
        title, one, two, _ = st.columns([2, 2.4, 2.4, 1.6])
        heading(title, "Suhu dan usia")
        celsius = number_field(one, "ibu_suhu", "Suhu badan", "°C", "Dari termometer", example="37,0", step=0.1, digits=1)
        age = number_field(two, "ibu_usia", "Usia Ibu", "tahun", "Usia saat ini", example="25")
    with st.container(key="group_gula"):
        title, one, two, _ = st.columns([2, 2.4, 2.4, 1.6])
        heading(title, "Gula darah")
        initial = st.session_state.get("initial", {})
        unit = two.radio("Satuan di alat", ["mg/dL", "mmol/L"], horizontal=True, key="ibu_satuan",
                         index=1 if initial.get("ibu_satuan") == "mmol/L" else 0)
        skipped = two.checkbox("Saya tidak punya angkanya", key="ibu_tanpa_gula", value=initial.get("ibu_tanpa_gula", False))
        st.session_state["typed"].update(ibu_satuan=unit, ibu_tanpa_gula=skipped)
        if skipped:
            sugar = None
            one.html('<p>Tidak apa-apa, Bu. Tingkat risikonya belum bisa dihitung, tetapi kami beri tahu langkah berikutnya.</p>')
        elif unit == "mg/dL":
            sugar = number_field(one, "ibu_gula_mg", "Angka gula darah", unit, "Dari alat cek gula darah", example="126")
        else:
            sugar = number_field(one, "ibu_gula_mmol", "Angka gula darah", unit, "Dari alat cek gula darah",
                                 example="7,0", step=0.1, digits=1)
    with button_row("Kalau hasilnya aneh, istirahat sebentar lalu ukur ulang."):
        st.button("Kembali", on_click=go, args=("prep",))
        submitted = st.button("Lihat hasil", type="primary", key="screen")
    if not submitted:
        return
    needed = {"angka atas": systolic, "angka bawah": diastolic, "denyut jantung": pulse,
              "suhu badan": celsius, "usia Ibu": age}
    if not skipped:
        needed["gula darah"] = sugar
    empty = [label for label, value in needed.items() if value is None]
    if empty:
        st.error(f"Masih ada yang kosong: {', '.join(empty)}.", icon=":material/edit:")
        return
    raw = mother_vitals(age, systolic, diastolic, pulse, celsius, sugar, unit)
    shown = f"Tensi {number(systolic)}/{number(diastolic)}, denyut {number(pulse)}, suhu {number(celsius, 1)} °C, "
    if not skipped:
        shown += f"gula darah {number(sugar, 0 if unit == 'mg/dL' else 1)} {unit}, "
    start_screening(raw, f"{shown}usia {number(age)} tahun.", use_llm)


def render_staff_form(use_llm: bool) -> None:
    render_title("Data pemeriksaan ibu", "Isi sesuai catatan pemeriksaan hari ini.")
    raw = {}
    for key, title, names in (
        ("tekanan", "Tekanan darah", ("SystolicBP", "DiastolicBP")),
        ("lain", "Hasil ukur lain", ("BS", "BodyTemp", "HeartRate")),
        ("ibu", "Tentang ibu", ("Age",)),
    ):
        with st.container(key=f"group_{key}"):
            columns = st.columns([2, 2.4, 2.4, 2.4])
            heading(columns[0], title)
            for column, name in zip(columns[1:], names):
                label, unit, default, step, digits, hint = FIELDS[name]
                raw[name] = number_field(column, name, label, unit, hint, value=default, step=step, digits=digits)
    with button_row():
        st.button("Kembali", on_click=go, args=("role",))
        st.button("Unggah banyak pasien (CSV)", on_click=go, args=("batch",))
        submitted = st.button("Jalankan skrining", type="primary", key="screen")
    if submitted:
        shown = ", ".join(
            f"{FIELDS[name][0].lower()} {'-' if raw[name] is None else number(raw[name], FIELDS[name][4])} {FIELDS[name][1]}"
            for name in ("Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate")
        )
        start_screening({name: raw[name] for name in FEATURES}, f"Data: {shown}.", use_llm)


# ----- step 2: result and advice -----

def render_result(use_llm: bool) -> None:
    visit = st.session_state["visit"]
    report = visit["result"].get("final_report") or {}
    mother = visit["role"] == "ibu"
    render_top(2)
    render_band(report, visit, mother)
    render_advice(report, mother)
    render_chat(visit, use_llm, mother)
    note = "Ini skrining awal, bukan diagnosis medis." if mother else DISCLAIMER
    with button_row(note):
        again = "Ubah angkanya" if not report.get("is_valid") else "Cek lagi" if mother else "Periksa pasien lain"
        st.button(again, on_click=go, args=("data",))
        st.button("Lihat cara kerja agent", type="primary", on_click=go, args=("agents",))


def render_band(report: dict, visit: dict, mother: bool) -> None:
    title, lead, tone = verdict(report, mother)
    errors = report.get("validation_errors") or {}
    problems = ""
    if errors and not is_incomplete(report):
        items = "".join(
            f"<li>{text(MOTHER_LABELS[name] if mother else FIELDS[name][0])}"
            f"{'' if mother else ': ' + text(message)}</li>" for name, message in errors.items()
        )
        problems = f"<ul>{items}</ul>"
    checks = "".join(f'<p class="check">{text(line)}</p>' for line in vital_checks(report, mother))
    confidence = f"Keyakinan model {percent(report.get('confidence'))}. " if mother and report.get("confidence") else ""
    if mother:
        guide = "kader_berhijab" if report.get("care_pathway") == "tinjauan_manual" else (
            "bidan_berhijab" if report.get("care_pathway") == "rujukan_segera" else "bidan_tanpa_hijab")
        side = mascots(guide)
    elif report.get("risk_level"):
        side = (
            f'<div class="fact"><span>Tingkat risiko</span><b>{text(RISK_LABELS.get(report["risk_level"], "-"))}</b>'
            f'<span>Keyakinan model</span><b>{percent(report.get("confidence"))}</b></div>'
        )
    else:
        side = ""
    st.html(
        f'<div class="band {tone}" role="status"><div><p>{"Hasil cek Ibu" if mother else "Hasil skrining"}</p>'
        f'<h1>{text(title)}</h1><p class="lead">{text(lead)}</p>{problems}{checks}'
        f'<p class="small">{text(confidence + visit["shown"])}</p></div>{side}</div>'
    )


def render_advice(report: dict, mother: bool) -> None:
    recommendation = report.get("recommendation")
    urgent = report.get("care_pathway") == "rujukan_segera"
    if recommendation:
        title = "Yang harus dilakukan sekarang" if urgent else "Saran untuk Ibu"
        parts = [(label, recommendation.get(key, "-")) for key, label in ADVICE_PARTS.items()]
        danger = recommendation.get("tanda_bahaya", "-")
    elif is_incomplete(report):
        title = "Yang bisa Ibu lakukan"
        parts = [
            ("Lengkapi di bidan atau puskesmas", "Minta cek gula darah, lalu masukkan angkanya di sini."),
            ("Bawa hasil ukur dari rumah", "Tunjukkan angka yang sudah Ibu masukkan ke petugas."),
        ]
        danger = DANGER_SIGNS
    elif mother:
        title = "Yang bisa Ibu lakukan"
        parts = [
            ("Ukur ulang", "Duduk tenang 5 menit, ukur lagi, lalu cocokkan angkanya dengan alat."),
            ("Periksa ke bidan atau puskesmas", "Bawa hasil ukur Ibu supaya petugas bisa memeriksa langsung."),
        ]
        danger = DANGER_SIGNS
    else:
        return
    cells = "".join(f"<div><h3>{text(label)}</h3><p>{text(value)}</p></div>" for label, value in parts)
    st.html(
        f'<h2 class="title">{title}</h2>'
        f'<div class="advice" style="margin-top:1rem">{cells}</div>'
        f'<div class="danger" style="margin-top:1.5rem"><h3>{"Segera ke fasilitas kesehatan kalau ada tanda ini" if mother else "Tanda bahaya"}</h3>'
        f"<p>{text(danger)}</p></div>"
    )


def start_chat(visit: dict, question: str, use_llm: bool) -> None:
    asked = [*visit["chat"], {"role": "user", "content": question}]
    start_job("chat_job", ask_chat, asked, chat_report(visit["result"].get("final_report") or {}), use_llm)


def room_question(visit: dict, sent: dict | None) -> str | None:
    """A question typed in the 3D consultation room. The component repeats its last value on every
    rerun, so each question carries an id and is taken only once."""
    if not sent or sent["id"] == visit.get("asked_id"):
        return None
    visit["asked_id"] = sent["id"]
    return sent["text"].strip()[:MAX_COMPLAINT_CHARS] or None


def render_chat(visit: dict, use_llm: bool, mother: bool) -> None:
    with st.container(key="ask"):
        intro, form = st.columns([1, 3], vertical_alignment="center")
        intro.html(
            f'<h3 class="title">{"Ada keluhan, Bu?" if mother else "Ada keluhan lain?"}</h3>'
            '<p class="small">Dijawab Agent 7 dari pedoman.</p>'
        )
        with form.form("complaint_form", clear_on_submit=True, border=False):
            box, send = st.columns([5, 1], vertical_alignment="center")
            question = box.text_input(
                "Keluhan", placeholder="Contoh: kaki sering kram malam hari", max_chars=MAX_COMPLAINT_CHARS,
                key="complaint", label_visibility="collapsed",
            )
            sent = send.form_submit_button("Tanya", use_container_width=True)
        if sent and question.strip():
            start_chat(visit, question.strip(), use_llm)
        visit["chat"] = finish_job("chat_job", "Mencari jawaban di pedoman...") or visit["chat"]
        for message in visit["chat"]:
            body, sources = split_sources(message["content"]) if message["role"] == "assistant" else (message["content"], [])
            with st.chat_message(message["role"]):
                st.markdown(body)
                if sources:
                    items = "".join(f"<li>{text(source)}</li>" for source in sources)
                    st.html(f'<div class="sources"><b>Sumber pedoman</b><ul>{items}</ul></div>')


# ----- step 3: how the agents worked -----

def render_agents(use_llm: bool) -> None:
    visit = st.session_state["visit"]
    result, report = visit["result"], visit["result"].get("final_report") or {}
    trace = report.get("trace") or []
    urgent = report.get("care_pathway") == "rujukan_segera"
    render_top(3)
    if urgent:
        render_title("Kasus urgent dirujuk ke UGD",
                     "Semua agent menyelesaikan datanya dulu, lalu Ibu diantar dengan ambulans.")
    else:
        render_title("Cara kerja para agent", "Jalur berwarna adalah jalur yang dilewati data Ibu.")
    st.html('<p class="small">Klik kotak berwarna untuk melihat hasil kerjanya.</p>')
    alur_view(svg=flow_svg(trace, node_outputs(result)), details=node_details(result), start="screening",
              key="alur", default=None)
    st.html(f"<p><b>Jalur agent:</b> {text(' → '.join(path_steps(trace)))}</p>")

    waiting = "Petugas menyelesaikan data Ibu sampai loket hasil. Setelah itu Ibu naik ambulans ke UGD." if urgent else (
        "Petugas yang berjalan membawa berkas. Ibu duduk menunggu, lalu pindah ke ruang konsultasi. Di sana keluhan bisa langsung ditulis.")
    st.html(f'<h2 class="title">Simulasi di puskesmas</h2><p class="lead">{waiting}</p>')
    visit["chat"] = finish_job("chat_job", "Mencari jawaban di pedoman...") or visit["chat"]
    sent = puskesmas_view(scenes=build_scenes(result, visit["events"], visit["chat"]), run_id=visit["run_id"],
                          answered=visit.get("asked_id"), max_chars=MAX_COMPLAINT_CHARS, key="puskesmas", default=None)
    question = room_question(visit, sent)
    if question:
        start_chat(visit, question, use_llm)
        visit["chat"] = finish_job("chat_job", "Mencari jawaban di pedoman...") or visit["chat"]
        st.rerun()
    with st.expander("Laporan lengkap (JSON)"):
        st.json(json.loads(json.dumps(report, default=str)))
    with button_row(DISCLAIMER):
        st.button("Kembali ke hasil", on_click=go, args=("result",))
        st.button("Periksa lagi", type="primary", on_click=go, args=("data",))


# ----- many patients -----

def render_batch(use_llm: bool) -> None:
    render_top()
    render_title("Periksa banyak pasien", "Unggah satu file CSV, satu baris untuk satu ibu.")
    st.button("Kembali ke satu pasien", on_click=go, args=("data",))
    st.write(f"Kolom wajib: `{', '.join(FEATURES)}`.")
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
    if st.button("Proses semua pasien", type="primary"):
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
    st.set_page_config(
        page_title="BundaCare AI · Kesehatan Ibu Hamil", page_icon=":material/favorite:",
        layout="wide", initial_sidebar_state="collapsed",
    )
    st.html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")
    use_llm = render_sidebar()
    page = st.session_state.get("page", "welcome")
    if page in ("result", "agents") and not st.session_state.get("visit"):
        page = "data"
    if page == "welcome":
        render_welcome()
    elif page == "role":
        render_role()
    elif page == "prep":
        render_prep()
    elif page == "data":
        render_data(use_llm)
    elif page == "result":
        render_result(use_llm)
    elif page == "agents":
        render_agents(use_llm)
    else:
        render_batch(use_llm)
    scroll_to_top(page)


if __name__ == "__main__":
    main()
