"""Wiring only: which nodes exist and how they connect.

router -> rag/web -> answer -> critic -> END (or retry)

Run it through src/app.py.
"""
from langgraph.graph import END, START, StateGraph

from src.graph.nodes.answer import answer_node
from src.graph.nodes.rag import make_rag_node
from src.graph.nodes.router import router_node
from src.graph.nodes.web import web_node
from src.graph.schemas import Source
from src.graph.sources.documents import load_or_build_index
from src.graph.state import ResearchState
from src.graph.nodes.critic import critic_node


def next_step(state: ResearchState) -> str:
    """Name of the node to run next: the first pending source, else the answer."""
    pending = state["pending_sources"]
    return pending[0].value if pending else "answer"

def after_critic(state: ResearchState):
    return END if state["is_final"] else next_step(state)


def build_graph():
    """Load the document index and return the compiled graph."""
    index = load_or_build_index()
    targets = [Source.RAG.value, Source.WEB.value, "answer"]

    graph = StateGraph(ResearchState)
    graph.add_node("router", router_node)
    graph.add_node(Source.RAG.value, make_rag_node(index))
    graph.add_node(Source.WEB.value, web_node)
    graph.add_node("answer", answer_node)
    graph.add_node("critic", critic_node)
    graph.add_edge(START, "router")
    for node in ("router", Source.RAG.value, Source.WEB.value):
        graph.add_conditional_edges(node, next_step, targets)
    graph.add_edge("answer", "critic")
    graph.add_conditional_edges("critic", after_critic, targets + [END])
    return graph.compile()
