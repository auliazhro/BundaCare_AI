from langgraph.graph import END, START, StateGraph

from src.state import MaternalState


def test_trace_accumulates_across_nodes():
    builder = StateGraph(MaternalState)
    builder.add_node("first", lambda state: {"trace": ["first"]})
    builder.add_node("second", lambda state: {"trace": ["second"], "is_valid": True})
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)

    result = builder.compile().invoke({"trace": []})

    assert result["trace"] == ["first", "second"]
    assert result["is_valid"] is True
