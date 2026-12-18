"""RAG: collects the document chunks closest to the question."""
import time

from src import config
from src.graph.schemas import Source
from src.graph.sources.documents import search_documents
from src.graph.state import ResearchState
from src.graph.trace import trace_entry


def make_rag_node(index):
    """Build the node around an already loaded index, so it loads only once."""

    def rag_node(state: ResearchState) -> dict:
        start = time.perf_counter()
        query = state.get("search_query") or state["question"]
        error, found = None, []
        try:
            found = search_documents(index, query)
        except Exception as e:
            # An empty or broken index is reported to the answer model; it does not stop the run.
            error = f"document search failed: {e}"

        # A retry adds to the evidence instead of replacing it.
        earlier = state.get("document_chunks", [])
        merged = (earlier + [c for c in found if c not in earlier])[-config.MAX_CHUNKS:]
        return {
            "document_chunks": merged,
            "pending_sources": state["pending_sources"][1:],
            "trace": [trace_entry(Source.RAG.value, start, query, found, None, error,
                                  chunks=len(found), total_chunks=len(merged))],
        }

    return rag_node
