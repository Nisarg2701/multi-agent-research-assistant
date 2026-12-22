"""The state shared by every node during one question.

A node returns only the keys it changes. A key marked Annotated[..., operator.add]
is appended to; every other key is overwritten.
"""
import operator
from typing import Annotated, TypedDict

from src.graph.schemas import Source


class ResearchState(TypedDict):
    # Input
    question: str

    # Routing
    sources_needed: list[Source]   # every source used for this question
    pending_sources: list[Source]  # sources still to be searched, in order

    # Evidence
    document_chunks: list[dict]    # {"text", "source", "location"}
    web_results: list[dict]        # {"title", "url", "text"}

    # Output
    answer: str
    citations: list[str]

    # Critic loop
    is_final: bool                 # True stops the loop
    search_query: str              # the critic's better query, used by rag and web
    retries: Annotated[list[dict], operator.add]  # {"attempt", "reason", "search_query"}

    # Memory
    original_question: str         # what the user typed
    history: list[dict]            # {"question", "answer"}, kept across questions
    summary: str                   # older turns, condensed
    memories: list[dict]           # {"text", "saved_at", "score"} from earlier chats

    # One entry per node run, for debugging and the UI
    trace: Annotated[list[dict], operator.add]
