"""Web: collects web search results for the question."""
import time

from src.graph.schemas import Source
from src.graph.sources.web import search_web
from src.graph.state import ResearchState


def web_node(state: ResearchState) -> dict:
    start = time.perf_counter()
    results, error = [], None
    try:
        query = state.get("search_query") or state["question"]
        results = search_web(query)
    except Exception as e:
        # A failed search is reported to the answer model; it does not stop the run.
        error = f"web search failed: {e}"
    latency_ms = round((time.perf_counter() - start) * 1000)
    return {
        "web_results": results,
        "pending_sources": state["pending_sources"][1:],
        "trace": [{"node": Source.WEB.value, "results": len(results), "latency_ms": latency_ms, "error": error}],
    }
