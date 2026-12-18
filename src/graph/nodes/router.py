"""Router: decides which sources the question needs."""
import time

from pydantic import ValidationError

from src import config
from src.graph.schemas import RouteDecision, Source
from src.graph.sources.documents import safe_filename
from src.graph.state import ResearchState
from src.graph.trace import trace_entry
from src.llm import generate


def load_router_prompt() -> str:
    """The router prompt with the document file names filled in."""
    names = ",\n ".join(safe_filename(path.name) for path in config.PDF_FILES)
    return config.load_prompt(config.ROUTER_PROMPT_PATH).replace("{documents}", names)


def router_node(state: ResearchState) -> dict:
    start = time.perf_counter()
    # If the router fails, search everything rather than nothing.
    sources = [Source.RAG, Source.WEB]
    text, tokens, error = "", None, None
    try:
        text, tokens = generate(
            config.ROUTER_MODEL, load_router_prompt(), state["question"], schema=RouteDecision
        )
        sources = RouteDecision.model_validate_json(text).sources
    except ValidationError as e:
        error = f"invalid router output: {e}"
    except Exception as e:
        error = f"router call failed: {e}"

    return {
        "sources_needed": sources,
        "pending_sources": list(sources),
        "trace": [trace_entry("router", start, state["question"], text, tokens, error,
                              sources=sources, fallback=error is not None)],
    }
