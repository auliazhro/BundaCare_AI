"""Unit tests for Agent 4 (Guideline Retriever / RAG)."""
from pathlib import Path

from src.agent_4_retriever import (
    build_clinical_query,
    load_knowledge_base,
    retrieve_guidelines,
    retriever_node,
)
from src.graph import build_graph


def test_knowledge_base_loads_chunks():
    chunks = load_knowledge_base()
    assert len(chunks) >= 8
    for chunk in chunks:
        assert "source" in chunk and chunk["source"]
        assert "text" in chunk and chunk["text"]


def test_retrieve_hypertension_emergency():
    state = {
        "care_pathway": "rujukan_segera",
        "risk_level": "high risk",
        "vitals": {
            "Age": 32.0,
            "SystolicBP": 160.0,
            "DiastolicBP": 100.0,
            "BS": 6.5,
            "BodyTemp": 98.6,
            "HeartRate": 88.0,
        },
        "validation_warnings": {
            "SystolicBP": "Tekanan darah sistolik tinggi (>= 140 mmHg)."
        },
    }
    results = retrieve_guidelines(state, top_k=3)
    assert 1 <= len(results) <= 3
    combined_text = " ".join(item["text"].lower() for item in results)
    assert "rujukan" in combined_text or "preeklamsia" in combined_text


def test_retrieve_hyperglycemia_monitoring():
    state = {
        "care_pathway": "pemantauan_ketat",
        "risk_level": "mid risk",
        "vitals": {
            "Age": 28.0,
            "SystolicBP": 120.0,
            "DiastolicBP": 80.0,
            "BS": 11.5,
            "BodyTemp": 98.4,
            "HeartRate": 82.0,
        },
        "validation_warnings": {"BS": "Kadar gula darah meningkat."},
    }
    query = build_clinical_query(state)
    assert "hiperglikemia" in query
    results = retrieve_guidelines(state, top_k=3)
    combined_text = " ".join(item["text"].lower() for item in results)
    assert "gula darah" in combined_text


def test_retrieve_fallback_on_missing_directory(tmp_path: Path):
    missing_dir = tmp_path / "does_not_exist"
    results = retrieve_guidelines({"care_pathway": "pemantauan_rutin"}, knowledge_dir=missing_dir)
    assert len(results) == 1
    assert "source" in results[0]
    assert "text" in results[0]


def test_retriever_node_returns_valid_state_update():
    output = retriever_node(
        {
            "care_pathway": "pemantauan_rutin",
            "risk_level": "low risk",
            "vitals": {
                "Age": 25.0,
                "SystolicBP": 115.0,
                "DiastolicBP": 75.0,
                "BS": 6.0,
                "BodyTemp": 98.2,
                "HeartRate": 76.0,
            },
        }
    )
    assert "guideline_context" in output
    assert len(output["guideline_context"]) > 0
    assert output["trace"] == ["retriever"]


def test_graph_includes_retriever_in_trace():
    app = build_graph()
    result = app.invoke(
        {
            "raw_vitals": {
                "Age": 26,
                "SystolicBP": 120,
                "DiastolicBP": 80,
                "BS": 6.5,
                "BodyTemp": 98.4,
                "HeartRate": 78,
            }
        },
        config={"configurable": {"use_llm": False}},
    )
    assert "retriever" in result["trace"]
    assert result.get("guideline_context")
    assert result.get("safety_passed") is True