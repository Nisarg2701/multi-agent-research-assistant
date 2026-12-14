"""RAG: collects the document chunks closest to the question."""
import time

from src.graph.schemas import Source
from src.graph.sources.documents import search_documents
from src.graph.state import ResearchState


def make_rag_node(index):
    """Build the node around an already loaded index, so it loads only once."""

    def rag_node(state: ResearchState) -> dict:
        start = time.perf_counter()
        query = state.get("search_query") or state["question"]
        chunks = search_documents(index, query)
        latency_ms = round((time.perf_counter() - start) * 1000)
        return {
            "document_chunks": chunks,
            "pending_sources": state["pending_sources"][1:],
            "trace": [{
                "node": Source.RAG.value, 
                "query": query,
                "chunks": len(chunks), 
                "latency_ms": latency_ms
            }],
        }

    return rag_node
