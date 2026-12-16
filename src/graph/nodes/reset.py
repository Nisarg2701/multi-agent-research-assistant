from langgraph.types import Overwrite
from src.graph.state import ResearchState

def reset_node(state: ResearchState) -> dict:
    return {
        "sources_needed": [],
        "pending_sources": [],
        "document_chunks": [],
        "web_results": [],
        "answer": "",
        "citations": [],
        "search_query": "",
        "is_final": False,
        # These two are append-only, so they need Overwrite to be emptied.
        "retries": Overwrite([]),
        "trace": Overwrite([]),
        "memories": [],
    }