from src.graph.tools import Tools
from langgraph.graph import StateGraph, START, END
from src.graph.state import ResearchState
from src.graph.nodes import router_node, dispatch
from src.graph.retrieval import retrieve, load_or_build_index 
import time

def make_rag_node(vectorstore):
    def rag_node(state: ResearchState) -> dict:
        start = time.perf_counter()
        rag_data = retrieve(vectorstore, state["question"])
        latency_ms = round((time.perf_counter() - start) * 1000)
        return {
            "rag_data": rag_data,
            "pending": state["pending"][1:],
            "steps": [{"node": Tools.RAG.value, "chunks": len(rag_data), "latency_ms": latency_ms}],
        }
    return rag_node

def web_node(state: ResearchState) -> dict:
    return {
        "web_data": [{"text": "fake chunk", "url": "fake url"}],
        "pending": state["pending"][1:],
        "steps": [{"node": Tools.WEB.value}]
    }

def answer_node(state: ResearchState) -> dict:
    return{
        "answer": f"answered using {len(state.get("rag_data", []))} rag + {len(state.get("web_data", []))} web results",
        "steps": [{"node": "answer"}]
    }

def build_graph():
    vectorstore = load_or_build_index()
    targets = [Tools.RAG.value, Tools.WEB.value, "answer"]
    graph = StateGraph(ResearchState)
    graph.add_node("router", router_node)
    graph.add_node(Tools.RAG.value, make_rag_node(vectorstore))
    graph.add_node(Tools.WEB.value, web_node)
    graph.add_node("answer", answer_node)
    graph.add_conditional_edges("router", dispatch, targets)
    graph.add_conditional_edges(Tools.RAG.value, dispatch, targets)
    graph.add_conditional_edges(Tools.WEB.value, dispatch, targets)
    graph.add_edge(START, "router")
    graph.add_edge("answer", END)
    return graph.compile()

if __name__ == "__main__":
    app = build_graph()
    for q in ["What is 4 + 4?",
              "Who won the most recent Nobel Prize in Physics?",
              "What is the role of the router agent in the project brief?",
              "According to the uploaded paper, what's the method, and has anyone published a follow-up since?"]:
        result = app.invoke({"question": q})
        print(q, "->", result["steps"], "\n", result["answer"])
    