"""Names of the evidence sources, and the JSON shapes the models must return."""
from enum import Enum

from pydantic import BaseModel


class Source(str, Enum):
    """An evidence source. The value is also the name of its graph node."""

    RAG = "rag"  # the uploaded documents
    WEB = "web"  # web search


class RouteDecision(BaseModel):
    """What the router returns (see prompts/router.txt)."""

    sources: list[Source]  # empty means no search is needed


class Critique(BaseModel):
    """What the critic returns (see prompts/critic.txt)."""

    passed: bool
    reason: str
    sources_to_search: list[Source]  # empty means only rewrite the answer
    search_query: str
