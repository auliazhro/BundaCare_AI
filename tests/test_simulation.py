import json
import re
from pathlib import Path

import pytest

from src.simulation import build_scenes, run_with_events

VALID = {"Age": 25.0, "SystolicBP": 120.0, "DiastolicBP": 80.0, "BS": 7.0, "BodyTemp": 98.6, "HeartRate": 80.0}
BAD = "Minum paracetamol 500 mg."


def force_model(monkeypatch, risk, confidence=0.9):
    def fake(state):
        return {"risk_level": risk, "confidence": confidence, "probabilities": {risk: confidence},
                "needs_review": False, "trace": ["classifier"]}
    from src import graph as graph_module
    monkeypatch.setattr(graph_module, "classify_risk", fake)
    monkeypatch.setattr("src.simulation.graph", graph_module.build_graph())


def scenes_for(raw):
    result, events = run_with_events(raw, use_llm=False)
    return result, build_scenes(result, events)


@pytest.mark.parametrize(
    ("risk", "tone", "last"),
    [("high risk", "merah", ["ambulans", "perjalanan"]),
     ("mid risk", "kuning", ["konsultasi"]),
     ("low risk", "hijau", ["konsultasi"])],
)
def test_each_risk_level_gets_its_own_triage_colour(monkeypatch, risk, tone, last):
    force_model(monkeypatch, risk)

    _, scenes = scenes_for(VALID)

    assert [s["place"] for s in scenes] == [
        "pintu", "screening", "classifier", "triase", "retriever",
        "clinical_advisor", "safety_check", "report", *last,
    ]
    by_place = {s["place"]: s for s in scenes}
    assert by_place["triase"]["tone"] == by_place["report"]["tone"] == tone
    assert by_place["report"]["ambulance"] is None  # the data is finished before anyone leaves
    if risk == "high risk":
        assert [s["ambulance"] for s in scenes[-2:]] == ["datang", "berangkat"]
    assert by_place["clinical_advisor"]["active"] == ["clinical_advisor", "nutrition_advisor"]
    json.dumps(scenes)  # must cross to the browser as plain JSON


def test_low_confidence_goes_to_manual_review(monkeypatch):
    force_model(monkeypatch, "low risk", confidence=0.1)

    _, scenes = scenes_for(VALID)

    triage = next(s for s in scenes if s["place"] == "triase")
    assert triage["tone"] == "oranye"
    assert "retriever" not in [s["place"] for s in scenes]


def test_invalid_data_skips_the_model_and_names_the_field():
    _, scenes = scenes_for({**VALID, "HeartRate": 0.0})

    places = [s["place"] for s in scenes]
    assert places == ["pintu", "screening", "triase", "report", "konsultasi"]
    assert "Detak jantung" in [label for label, _ in scenes[1]["lines"]]


def test_events_give_the_same_final_state_as_a_normal_run():
    result, events = run_with_events(VALID, use_llm=False)

    assert [e["node"] for e in events] == result["final_report"]["trace"]


def test_revision_only_shows_the_advisor_that_was_sent_back():
    def advisor(node, key, text):
        return {"node": node, "update": {"recommendation": {key: text}, "advisor_modes": {node: "llm"}}}

    events = [
        advisor("nutrition_advisor", "nutrisi", BAD), advisor("clinical_advisor", "rujukan", "Ke bidan."),
        {"node": "safety_check", "update": {"safety_passed": False, "safety_issues": ["Bagian 'nutrisi' menyebut obat"]}},
        advisor("nutrition_advisor", "nutrisi", "Makan sayur."),
        {"node": "safety_check", "update": {"safety_passed": True, "safety_issues": []}},
    ]

    _, first, failed, revised, passed, _ = build_scenes({"raw_vitals": VALID}, events)

    assert first["active"] == ["clinical_advisor", "nutrition_advisor"]
    assert failed["tone"] == "merah"
    assert revised["active"] == ["nutrition_advisor"] and "Revisi ke-1" in revised["title"]
    assert passed["tone"] == "hijau" and "ke-2" in passed["title"]


def test_fallback_is_shown_after_the_last_revision(monkeypatch):
    monkeypatch.setattr("src.support_nodes.find_safety_issues", lambda *a, **k: ["Bagian 'nutrisi' menyebut obat"])
    force_model(monkeypatch, "low risk")

    result, scenes = scenes_for(VALID)

    titles = [s["title"] for s in scenes]
    assert sum("Pemeriksaan keamanan" in t for t in titles) == result["final_report"]["trace"].count("safety_check")
    assert "Saran diganti template aman" in titles


def test_consultation_scene_shows_the_latest_chat_answer():
    messages = [{"role": "user", "content": "kaki kram"}, {"role": "assistant", "content": "Regangkan betis."}]

    last = build_scenes({"raw_vitals": VALID}, [], messages)[-1]

    assert last["lines"] == [["Keluhan Ibu", "kaki kram"], ["Jawaban", "Regangkan betis."]]


def test_danger_sign_in_chat_is_shown_as_an_emergency():
    messages = [{"role": "user", "content": "saya perdarahan"},
                {"role": "assistant", "content": "**Perdarahan** tanda bahaya.\n\n_Sumber: Buku KIA; WHO_"}]

    last = build_scenes({"raw_vitals": VALID}, [], messages)[-1]

    assert last["tone"] == "merah" and last["ambulance"] == "datang"
    assert last["lines"][1][1] == "Perdarahan tanda bahaya."
    assert last["sources"] == ["Buku KIA", "WHO"]  # shown apart from the answer


def test_every_place_the_mother_goes_exists_in_the_3d_room():
    world = (Path(__file__).parent.parent / "simulasi_puskesmas" / "world.js").read_text(encoding="utf-8")
    spots = set(re.findall(r"(\w+): \[", re.search(r"const SPOTS = \{(.+?)\};", world).group(1)))
    chat = [{"role": "user", "content": "kaki sering kram"}, {"role": "assistant", "content": "Istirahat."}]

    for raw in (VALID, {**VALID, "SystolicBP": 170, "DiastolicBP": 110, "BS": 15}):
        result, events = run_with_events(raw, use_llm=False)
        assert {scene["patient"] for scene in build_scenes(result, events, chat)} <= spots
