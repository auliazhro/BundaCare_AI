"""Puskesmas simulation (docs/DOKUMENTASI.md section 6.9): turns one real graph run into scenes.

`run_with_events` records what every node returned, in order. `build_scenes` translates
that record into plain dicts; simulasi_puskesmas/ (Three.js) only draws them. Nothing here
invents a result: a node that did not run has no scene. The last scene opens the consultation
room, and shows Agent 7's answer only if the mother asked something.
"""
import re

from src.agent_7_chat import find_emergency_sign
from src.graph import graph
from src.routing import ADVISOR_NODES


SPEECH_LIMIT = 150
DETAIL_LIMIT = 1500  # the panel scrolls; advice must not be cut mid-sentence

VITAL_FIELDS = (
    ("Age", "Usia", "tahun"),
    ("SystolicBP", "Sistolik", "mmHg"),
    ("DiastolicBP", "Diastolik", "mmHg"),
    ("BS", "Gula darah", "mmol/L"),
    ("BodyTemp", "Suhu", "°F"),
    ("HeartRate", "Detak jantung", "bpm"),
)
VITAL_NAMES = {key: label for key, label, _ in VITAL_FIELDS}
TRIAGE = {
    "emergency": ("merah", "Jalur merah: rujukan segera", "Ibu perlu segera dirujuk."),
    "monitoring": ("kuning", "Jalur kuning: pemantauan ketat", "Ibu perlu kontrol lebih sering."),
    "routine": ("hijau", "Jalur hijau: pemantauan rutin", "Ibu lanjut kontrol rutin seperti biasa."),
    "review": ("oranye", "Tinjauan manual", "Hasil ini perlu ditinjau langsung oleh tenaga kesehatan."),
}
PATHWAY_TONES = {
    "rujukan_segera": "merah",
    "pemantauan_ketat": "kuning",
    "pemantauan_rutin": "hijau",
    "tinjauan_manual": "oranye",
}
PATHWAY_TITLES = {
    "rujukan_segera": "Rujukan segera",
    "pemantauan_ketat": "Pemantauan ketat",
    "pemantauan_rutin": "Pemantauan rutin",
    "tinjauan_manual": "Tinjauan manual",
}
ADVISOR_INFO = {
    "clinical_advisor": ("Agent 3", "Saran klinis", (
        ("jadwal_kontrol", "Jadwal kontrol"), ("rujukan", "Rujukan"), ("tanda_bahaya", "Tanda bahaya"),
    )),
    "nutrition_advisor": ("Agent 5", "Saran gizi", (("nutrisi", "Nutrisi"), ("aktivitas", "Aktivitas"))),
}


def run_with_events(raw_vitals: dict, use_llm: bool) -> tuple[dict, list[dict]]:
    """Run the screening graph once; return its final state and [{node, update}, ...]."""
    result: dict = {}
    events: list[dict] = []
    stream = graph.stream(
        {"raw_vitals": raw_vitals},
        config={"configurable": {"use_llm": use_llm}},
        stream_mode=["updates", "values"],
    )
    for mode, chunk in stream:
        if mode == "values":
            result = chunk
        else:
            events += [{"node": node, "update": update or {}} for node, update in chunk.items()]
    return result, events


def shorten(text: object, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rsplit(" ", 1)[0] + "…"


def scene(place: str, title: str, speech: str, *, agent: str = "", lines=(), tone: str = "netral",
          patient: str = "tunggu", active=None, files=()) -> dict:
    return {
        "place": place,
        "title": title,
        "agent": agent,
        "speech": shorten(speech, SPEECH_LIMIT),
        "lines": [[label, shorten(text, DETAIL_LIMIT)] for label, text in lines],
        "tone": tone,
        "patient": patient,                # where the mother stands
        "active": list(active or [place]),  # stations that are working
        "files": list(files),              # stations holding her case folder
    }


def arrival_scene(raw: dict) -> dict:
    lines = [(label, f"{raw[key]:g} {unit}" if isinstance(raw.get(key), (int, float)) else "-")
             for key, label, unit in VITAL_FIELDS]
    return scene("pintu", "Ibu datang ke puskesmas", "Selamat pagi, saya mau periksa kehamilan.",
                 agent="Data dari form", lines=lines, patient="pintu")


def screening_scene(update: dict) -> dict:
    errors = update.get("validation_errors") or {}
    warnings = update.get("validation_warnings") or {}
    if update.get("is_valid"):
        speech, tone = "Data Ibu lengkap dan bisa diproses.", "hijau"
    else:
        speech, tone = "Ada data yang perlu diperiksa ulang ya, Bu.", "oranye"
    lines = [(VITAL_NAMES.get(key, key), message) for key, message in errors.items()]
    lines += [(f"Catatan {VITAL_NAMES.get(key, key).lower()}", message) for key, message in warnings.items()]
    return scene("screening", "Pemeriksaan data tanda vital", speech, agent="Agent 1", lines=lines,
                 tone=tone, files=["screening"])


def classifier_scene(update: dict) -> dict:
    risk, confidence = update.get("risk_level"), update.get("confidence")
    sure = f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "-"
    lines = [("Keyakinan model", sure)]
    lines += [(label, f"{value:.0%}") for label, value in (update.get("probabilities") or {}).items()]
    tone = {"high risk": "merah", "mid risk": "kuning", "low risk": "hijau"}.get(risk, "oranye")
    speech = f"Hasil model: {risk}, keyakinan {sure}." if risk else "Model belum bisa memberi hasil."
    return scene("classifier", "Analisis tingkat risiko", speech, agent="Agent 2", lines=lines,
                 tone=tone, files=["classifier"])


def triage_scene(node: str, update: dict) -> dict:
    tone, title, speech = TRIAGE[node]
    detail = update.get("alert_message") or update.get("review_reason")
    return scene("triase", title, speech, agent="Triase", lines=[("Keterangan", detail)] if detail else [],
                 tone=tone, files=["triase"])


def retriever_scene(update: dict) -> dict:
    chunks = update.get("guideline_context") or []
    return scene("retriever", "Mencari pedoman", f"Ada {len(chunks)} bagian pedoman yang sesuai.",
                 agent="Agent 4", lines=[(c.get("source", "Pedoman"), c.get("text")) for c in chunks],
                 files=["retriever"])


def advisor_scene(group: list[dict], revision: int) -> dict:
    """One scene for the advisors that ran in the same step (both, or only the one revising)."""
    updates = {event["node"]: event["update"] for event in group}
    nodes = [node for node in ADVISOR_NODES if node in updates]
    lines = []
    for node in nodes:
        mode = (updates[node].get("advisor_modes") or {}).get(node)
        lines.append((f"{ADVISOR_INFO[node][0]} memakai", "AI (Groq)" if mode == "llm" else "Template"))
        recommendation = updates[node].get("recommendation") or {}
        lines += [(label, recommendation[key]) for key, label in ADVISOR_INFO[node][2] if recommendation.get(key)]
    title = " dan ".join(ADVISOR_INFO[node][1].lower() for node in nodes).capitalize()
    speech = "Kami susun sarannya bersamaan." if len(nodes) > 1 else "Saya susun sarannya."
    if revision:
        title, speech = f"Revisi ke-{revision}: {title.lower()}", "Sarannya kami perbaiki dulu."
    return scene(nodes[0], title, speech, agent=" + ".join(ADVISOR_INFO[node][0] for node in nodes),
                 lines=lines, active=nodes, files=nodes)


def safety_scene(update: dict, round_number: int) -> dict:
    issues = update.get("safety_issues") or []
    passed = bool(update.get("safety_passed"))
    return scene("safety_check", f"Pemeriksaan keamanan ke-{round_number}",
                 "Sarannya aman untuk diberikan." if passed else "Belum lolos, ada yang harus diperbaiki.",
                 agent="Agent 6", lines=[("Masalah", issue) for issue in issues],
                 tone="hijau" if passed else "merah", files=["safety_check"])


def report_scene(report: dict) -> dict:
    pathway = report.get("care_pathway")
    title = PATHWAY_TITLES.get(pathway, "-")
    recommendation = report.get("recommendation") or {}
    lines = [("Jalur perawatan", title)]
    lines += [(label, recommendation[key]) for _, _, parts in ADVISOR_INFO.values()
              for key, label in parts if recommendation.get(key)]
    reason = report.get("alert_message") or report.get("review_reason")
    lines += [("Keterangan", reason)] if reason else []
    return scene("report", "Hasil diserahkan ke Ibu", f"Ini hasilnya, Bu: {title.lower()}.",
                 agent="Laporan akhir", lines=lines, tone=PATHWAY_TONES.get(pathway, "netral"),
                 files=["report"])


def ambulance_scenes() -> list[dict]:
    """Ending of an emergency: the result is ready, so the mother goes from the waiting room to the ER."""
    return [
        scene("ambulans", "Ibu diantar ke ambulans", "Hasilnya sudah siap, Bu. Mari naik ambulans.",
              agent="Rujukan segera", tone="merah", patient="ambulans", active=["report"], files=["report"],
              lines=[("Keterangan", "Semua agent sudah selesai. Ibu dirujuk dengan membawa hasil skriningnya.")]),
        scene("perjalanan", "Ibu dibawa ke UGD", "Ibu dalam perjalanan ke UGD.",
              agent="Rujukan segera", tone="merah", patient="ambulans",
              lines=[("Tujuan", "UGD atau rumah sakit terdekat, supaya segera ditangani tenaga kesehatan.")]),
    ]


def split_sources(answer: str) -> tuple[str, list[str]]:
    """Agent 7 ends an answer with "_Sumber: A; B_"; the screens show those apart from the answer."""
    body, found, tail = answer.rpartition("\n\n_Sumber: ")
    if not found or not tail.rstrip().endswith("_"):
        return answer, []
    return body, tail.rstrip()[:-1].split("; ")


def chat_scene(messages: list[dict], emergency: bool) -> dict:
    answers = [m["content"] for m in messages if m["role"] == "assistant"]
    questions = [m["content"] for m in messages if m["role"] == "user"]
    if not (questions and answers):
        agent, lines, sources, danger = "Agent 7 siap", [], [], False
    else:
        agent, danger = "Agent 7", find_emergency_sign(questions[-1]) is not None
        body, sources = split_sources(answers[-1])
        plain = re.sub(r"\*\*|(?<!\w)_|_(?!\w)", "", body)  # the panel shows text, not Markdown
        lines = [("Keluhan Ibu", questions[-1]), ("Jawaban", plain)]
    if danger:
        speech = "Itu tanda bahaya, Bu. Segera ke IGD atau rumah sakit terdekat."
    elif lines and emergency:
        speech = "Ibu bertanya dalam perjalanan. Ini jawabannya."
    elif lines:
        speech = "Ini jawaban untuk keluhan Ibu."
    else:
        speech = "Ada keluhan lain, Bu? Silakan tulis keluhannya."
    return {**scene("konsultasi", "Ruang konsultasi", speech, agent=agent, lines=lines,
                    tone="merah" if danger else "netral", patient="konsultasi"),
            "ambulance": danger, "sources": sources}


def build_scenes(result: dict, events: list[dict], messages: list[dict] = ()) -> list[dict]:
    scenes = [arrival_scene(result.get("raw_vitals") or {})]
    safety_rounds = 0
    index = 0
    while index < len(events):
        node, update = events[index]["node"], events[index]["update"]
        index += 1
        if node == "screening":
            scenes.append(screening_scene(update))
        elif node == "classifier":
            scenes.append(classifier_scene(update))
        elif node in TRIAGE:
            scenes.append(triage_scene(node, update))
        elif node == "retriever":
            scenes.append(retriever_scene(update))
        elif node in ADVISOR_NODES:
            group = [events[index - 1]]
            while index < len(events) and events[index]["node"] in ADVISOR_NODES:
                group.append(events[index])
                index += 1
            scenes.append(advisor_scene(group, safety_rounds))
        elif node == "safety_check":
            safety_rounds += 1
            scenes.append(safety_scene(update, safety_rounds))
        elif node == "fallback":
            scenes.append(scene("safety_check", "Saran diganti template aman",
                                "Saya pakai saran standar yang aman.", agent="Cadangan",
                                tone="oranye", files=["safety_check"]))
        elif node == "report":
            scenes.append(report_scene(update.get("final_report") or {}))
    chat = list(messages)
    emergency = any(event["node"] == "emergency" for event in events)
    if emergency:
        scenes += ambulance_scenes()
    if chat or not emergency:
        scenes.append(chat_scene(chat, emergency))
    left = False
    for item in scenes:
        called = item["place"] == "ambulans" or item.get("ambulance")  # a danger sign in the chat also calls it
        item["ambulance"] = "berangkat" if left else "datang" if called else None
        if left:
            item["patient"] = "ambulans"
        item["boarded"] = left
        left = left or item["place"] == "ambulans"
    return scenes
