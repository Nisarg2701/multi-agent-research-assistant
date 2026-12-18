"""Web: collects web search results for the question."""
import time

from src import config
from src.graph.schemas import Source
from src.graph.sources.web import search_web
from src.graph.state import ResearchState
from src.graph.trace import trace_entry


def web_node(state: ResearchState) -> dict:
    start = time.perf_counter()
    found, error = [], None
    query = state.get("search_query") or state["question"]
    try:
        found = search_web(query)
    except Exception as e:
        # A failed search is reported to the answer model; it does not stop the run.
        error = f"web search failed: {e}"

    # A retry adds to the results instead of replacing them.
    earlier = state.get("web_results", [])
    known = {r["url"] for r in earlier}
    merged = (earlier + [r for r in found if r["url"] not in known])[-config.MAX_WEB_RESULTS:]
    return {
        "web_results": merged,
        "pending_sources": state["pending_sources"][1:],
        "trace": [trace_entry(Source.WEB.value, start, query, found, None, error,
                              results=len(found), total_results=len(merged))],
    }
