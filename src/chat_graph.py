"""Chat graph (Agent 7) for complaints after the form screening.

The UI invokes it with the screening result once, then only messages:
    graph.invoke({"messages": [("user", text)], "last_report": report}, config)

Run a terminal chat (no screening result):  python -m src.chat_graph
"""
from langgraph.graph import END, START, StateGraph

from src.agent_7_chat import (
    ChatState,
    answer_check_node,
    answer_node,
    emergency_reply_node,
    retrieve_node,
    router_node,
    should_revise,
)


def route_intent(state: ChatState) -> str:
    return "darurat" if state.get("intent") == "darurat" else "cari_pedoman"


def route_answer(state: ChatState) -> str:
    return "jawab" if should_revise(state) else END


def build_chat_graph(checkpointer=None):
    builder = StateGraph(ChatState)
    builder.add_node("router", router_node)
    builder.add_node("darurat", emergency_reply_node)
    builder.add_node("cari_pedoman", retrieve_node)
    builder.add_node("jawab", answer_node)
    builder.add_node("cek_jawaban", answer_check_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_intent, ["darurat", "cari_pedoman"])
    builder.add_edge("cari_pedoman", "jawab")
    builder.add_edge("jawab", "cek_jawaban")
    builder.add_conditional_edges("cek_jawaban", route_answer, ["jawab", END])
    builder.add_edge("darurat", END)
    return builder.compile(checkpointer=checkpointer)


graph = build_chat_graph()


if __name__ == "__main__":
    from dotenv import load_dotenv
    from langgraph.checkpoint.memory import InMemorySaver

    load_dotenv(".env")
    chat = build_chat_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "terminal"}}
    print("BundaCare chat keluhan. Ketik 'keluar' untuk berhenti.")
    while (text := input("\nIbu: ").strip()).lower() != "keluar":
        if text:
            result = chat.invoke({"messages": [("user", text)]}, config)
            print(f"\nBundaCare: {result['messages'][-1].content}")
