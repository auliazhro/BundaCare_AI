import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src import llm
from src.agent_7_chat import NOT_FOUND_ANSWER, check_answer, find_emergency_sign, retrieve_for_question
from src.chat_graph import build_chat_graph

COMPLAINTS_SOURCE = "WHO Recommendations on Antenatal Care"
HIGH_RISK_REPORT = {
    "is_valid": True,
    "risk_level": "high risk",
    "care_pathway": "rujukan_segera",
    "input": {"Age": 35.0, "SystolicBP": 160.0, "DiastolicBP": 110.0, "BS": 12.0, "BodyTemp": 98.0, "HeartRate": 95.0},
}


class FakeGroq:
    """Returns queued ChatAnswer dicts in order; records prompts."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def __call__(self, **kwargs):
        return self

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.prompts.append(messages[-1][1])
        return self.schema(**self.outputs.pop(0))


@pytest.fixture
def chat():
    graph = build_chat_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1", "use_llm": False}}

    def send(text, use_llm=False, report=None):
        config["configurable"]["use_llm"] = use_llm
        state = {"messages": [("user", text)]}
        if report:
            state["last_report"] = report
        return graph.invoke(state, config)

    return send


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    def install(outputs):
        fake = FakeGroq(outputs)
        monkeypatch.setattr(llm, "ChatGroq", fake)
        return fake

    return install


def reply(result):
    return result["messages"][-1].content


# ---------- rule helpers ----------

@pytest.mark.parametrize(
    ("text", "sign"),
    [
        ("tolong saya pendarahan", "pendarahan"),
        ("wajah bengkak mendadak", "bengkak mendadak"),
        ("nyeri ulu hati hebat sekali", "nyeri ulu hati hebat"),
        ("sakit ulu hati hebat", "nyeri ulu hati hebat"),
        ("nyeri hebat di ulu hati", "nyeri ulu hati hebat"),
        ("ulu hati saya sakit sekali", "nyeri ulu hati hebat"),
        ("tiba-tiba kaki dan tangan bengkak", "tangan bengkak"),
        ("gerak janin berkurang", "gerak janin berkurang"),
        ("tidak ada nyeri ulu hati hebat, cuma mual", None),
        ("tidak ada perdarahan kok, cuma mual", None),
        ("apa fungsi air ketuban?", None),
        ("nyeri ulu hati habis makan", None),
        ("ulu hati perih habis makan. sangat mengganggu tidur", None),
        ("kaki saya bengkak kalau lama berdiri", None),
    ],
)
def test_find_emergency_sign(text, sign):
    assert find_emergency_sign(text) == sign


@pytest.mark.parametrize(
    ("question", "recommendation"),
    [
        ("mual dan muntah tiap pagi", "D.1"),
        ("dada terasa panas setelah makan", "D.2"),
        ("kaki sering kram malam hari", "D.3"),
        ("punggung bawah pegal dan nyeri panggul", "D.4"),
        ("susah buang air besar", "D.5"),
        ("kaki bengkak dan varises", "D.6"),
        ("boleh minum kopi?", "A.10"),
    ],
)
def test_complaints_come_from_complaints_file(question, recommendation):
    top = retrieve_for_question(question)[0]
    assert top["source"].startswith(COMPLAINTS_SOURCE)
    assert f"Rekomendasi {recommendation})" in top["source"]


@pytest.mark.parametrize(
    "answer",
    ["Minum Panadol 500 mg/hari ya Bu.", "Asam folat 400 mcg setiap hari.", "Minum promag 2 kali sehari."],
)
def test_check_answer_catches_doses_agent6_misses(answer):
    assert check_answer(answer, [], None)


def test_check_answer_allows_normal_eating_advice():
    assert check_answer("Makan 3 kali sehari dengan porsi kecil dan minum air putih cukup.", [], None) == []


# ---------- graph paths ----------

def test_emergency_reply_is_immediate_and_refers(chat):
    text = reply(chat("ketuban pecah dan perut sakit"))
    assert "Ketuban pecah" in text and "119" in text and "rumah sakit" in text


def test_complaint_template_mode_cites_complaints_source(chat):
    text = reply(chat("kaki sering kram malam hari, gimana ya?"))
    assert "Menurut pedoman" in text and COMPLAINTS_SOURCE in text


def test_plain_heartburn_gets_guideline_not_emergency(chat):
    result = chat("ulu hati perih habis makan")
    assert result["intent"] == "tanya" and "Rekomendasi D.2" in reply(result)


def test_new_screening_result_replaces_old_one(chat, groq):
    fake = groq([
        {"relevan": True, "jawaban": "Kurangi kopi ya Bu."},
        {"relevan": True, "jawaban": "Kurangi kopi ya Bu."},
    ])
    chat("boleh minum kopi?", use_llm=True, report=HIGH_RISK_REPORT)
    chat("boleh minum kopi?", use_llm=True, report={**HIGH_RISK_REPORT, "risk_level": "low risk"})
    assert "risiko low risk" in fake.prompts[1]


def test_question_with_no_match_says_not_found(chat):
    assert reply(chat("harga iphone terbaru")).startswith(NOT_FOUND_ANSWER)


def test_llm_answer_passes_safety(chat, groq):
    fake = groq([{"relevan": True, "jawaban": "Ibu dianjurkan periksa kehamilan minimal 6 kali."}])
    text = reply(chat("berapa kali harus periksa?", use_llm=True))
    assert text.startswith("Ibu dianjurkan periksa") and "Sumber:" in text
    assert "Potongan pedoman" in fake.prompts[0]


def test_llm_off_topic_is_refused(chat, groq):
    groq([{"relevan": False, "jawaban": ""}])
    assert reply(chat("rekomendasi film bagus dong", use_llm=True)) == NOT_FOUND_ANSWER


def test_unsafe_llm_answer_is_revised_once(chat, groq):
    fake = groq([
        {"relevan": True, "jawaban": "Minum paracetamol 500 mg ya Bu."},
        {"relevan": True, "jawaban": "Istirahat cukup dan periksa ke bidan ya Bu."},
    ])
    text = reply(chat("kepala agak pusing, boleh minum apa?", use_llm=True))
    assert text.startswith("Istirahat cukup")
    assert "WAJIB diperbaiki" in fake.prompts[1]


def test_still_unsafe_after_revision_falls_back_to_template(chat, groq):
    groq([
        {"relevan": True, "jawaban": "Minum paracetamol 500 mg."},
        {"relevan": True, "jawaban": "Tetap minum paracetamol 500 mg."},
    ])
    text = reply(chat("kepala agak pusing, boleh minum apa?", use_llm=True))
    assert "paracetamol" not in text.lower() and "Menurut pedoman" in text


def test_screening_result_from_ui_reaches_every_turn(chat, groq):
    fake = groq([
        {"relevan": True, "jawaban": "Kurangi kopi ya Bu."},
        {"relevan": True, "jawaban": "Perbanyak sayur dan air putih ya Bu."},
    ])
    chat("boleh minum kopi?", use_llm=True, report=HIGH_RISK_REPORT)
    chat("susah buang air besar", use_llm=True)  # report sent only once, kept by the checkpointer
    assert all("Hasil skrining Ibu: risiko high risk" in prompt for prompt in fake.prompts)
