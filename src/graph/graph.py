"""Wiring only: which nodes exist and how they connect.

reset -> rewrite -> recall -> router -> rag/web -> answer -> critic -> remember -> save -> END
(or retry: critic back to rag/web/answer). recall and save exist only with long_term_memory.

Run it through src/app.py.
"""
from langgraph.graph import END, START, StateGraph

from src.graph.nodes.answer import answer_node
from src.graph.nodes.rag import make_rag_node
from src.graph.nodes.router import router_node
from src.graph.nodes.web import web_node
from src.graph.nodes.reset import reset_node
from src.graph.nodes.critic import critic_node
from src.graph.schemas import Source
from src.graph.sources.documents import load_or_build_index
from src.graph.state import ResearchState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from src.graph.nodes.memory import remember_node, rewrite_node, save_node, recall_node


def next_step(state: ResearchState) -> str:
    """Name of the node to run next: the first pending source, else the answer."""
    pending = state["pending_sources"]
    return pending[0].value if pending else "answer"

def after_critic(state: ResearchState):
    """Save the turn once the answer is final, else run the retry."""
    return "remember" if state["is_final"] else next_step(state)


def build_graph(long_term_memory: bool = True, index=None):
    """Return the compiled graph.

    Pass your own index to keep a handle on it: adding documents to that same
    object makes them searchable without rebuilding the graph (which would also
    lose the chat memory). Without one, the saved index is loaded.
    """
    if index is None:
        index = load_or_build_index()
    targets = [Source.RAG.value, Source.WEB.value, "answer"]

    graph = StateGraph(ResearchState)
    graph.add_node("reset", reset_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("router", router_node)
    graph.add_node(Source.RAG.value, make_rag_node(index))
    graph.add_node(Source.WEB.value, web_node)
    graph.add_node("answer", answer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("remember", remember_node)

    graph.add_edge(START, "reset")
    graph.add_edge("reset", "rewrite")
    for node in ("router", Source.RAG.value, Source.WEB.value):
        graph.add_conditional_edges(node, next_step, targets)
    graph.add_edge("answer", "critic")
    graph.add_conditional_edges("critic", after_critic, targets + ["remember"])
    if long_term_memory:
        graph.add_node("recall", recall_node)
        graph.add_edge("rewrite", "recall")
        graph.add_edge("recall", "router")
        graph.add_node("save", save_node)
        graph.add_edge("remember", "save")
        graph.add_edge("save", END)
    else:
        graph.add_edge("rewrite", "router")
        graph.add_edge("remember", END)

    serde = JsonPlusSerializer(allowed_msgpack_modules=[("src.graph.schemas", "Source")])
    return graph.compile(checkpointer=InMemorySaver(serde=serde))
