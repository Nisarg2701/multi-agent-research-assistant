"""Whole-graph tests with a fake model and a fake index: the loop, the retry limit and chat memory.

Run from the project root:  python -m pytest
"""
import json

import pytest
from langchain_core.documents import Document

from src import config
from src.graph.graph import build_graph
from src.graph.nodes import answer as answer_mod
from src.graph.nodes import critic as critic_mod
from src.graph.nodes import memory as memory_mod
from src.graph.nodes import router as router_mod
from src.graph.schemas import Critique, RouteDecision


class FakeIndex:
    """Returns a different chunk on every search, so a retry has something new to add."""

    def __init__(self):
        self.calls = 0

    def similarity_search(self, query, k):
        self.calls += 1
        return [Document(page_content=f"chunk {self.calls}", metadata={"source": "a.pdf", "page": self.calls})]


@pytest.fixture
def make_app(monkeypatch):
    """Build the graph with the model replaced. Options choose how the fake model behaves."""

    def build(*, critic_passes: bool, answer_fails: bool = False):
        def fake_generate(model, system, prompt, schema=None):
            if schema is RouteDecision:
                return json.dumps({"sources": ["rag"]}), 10
            if schema is Critique:
                return json.dumps({"passed": critic_passes, "reason": "r",
                                   "sources_to_search": ["rag"], "search_query": "again"}), 20
            if answer_fails:
                raise RuntimeError("model down")
            return "the answer [a.pdf, p. 1]", 30

        for module in (router_mod, answer_mod, critic_mod, memory_mod):
            monkeypatch.setattr(module, "generate", fake_generate)
        return build_graph(long_term_memory=False, index=FakeIndex())

    return build


def ask(app, question, thread="t1"):
    return app.invoke({"question": question}, {"configurable": {"thread_id": thread}})


def nodes(result) -> list[str]:
    return [e["node"] for e in result["trace"]]


def test_a_passing_answer_runs_once(make_app):
    result = ask(make_app(critic_passes=True), "What does the paper say?")
    assert nodes(result) == ["rewrite", "router", "rag", "answer", "critic", "remember"]
    assert result["retries"] == [] and result["is_final"] is True


def test_every_trace_entry_has_the_same_fields(make_app):
    result = ask(make_app(critic_passes=True), "What does the paper say?")
    for entry in result["trace"]:
        assert {"node", "input", "output", "tokens", "latency_ms", "error"} <= entry.keys(), entry["node"]
    by_node = {e["node"]: e for e in result["trace"]}
    assert (by_node["router"]["tokens"], by_node["answer"]["tokens"], by_node["critic"]["tokens"]) == (10, 30, 20)
    assert by_node["rewrite"]["skipped"] is True  # first turn: no model call, but still traced


def test_a_critic_that_always_fails_stops_after_the_retry_limit(make_app):
    result = ask(make_app(critic_passes=False), "What does the paper say?")
    assert nodes(result).count("critic") == config.MAX_RETRIES + 1
    assert nodes(result).count("answer") == config.MAX_RETRIES + 1
    assert len(result["retries"]) == config.MAX_RETRIES
    assert result["is_final"] is True and nodes(result)[-1] == "remember"
    # Each retry added a new chunk to the evidence instead of replacing it.
    assert [e["total_chunks"] for e in result["trace"] if e["node"] == "rag"] == [1, 2, 3]
    assert len(result["document_chunks"]) == config.MAX_RETRIES + 1


def test_a_failed_answer_is_not_retried_or_remembered(make_app):
    app = make_app(critic_passes=False, answer_fails=True)
    result = ask(app, "What does the paper say?")
    assert nodes(result) == ["rewrite", "router", "rag", "answer", "critic", "remember"]
    assert result["retries"] == []
    assert result.get("history", []) == []


def test_the_chat_history_carries_over_to_the_next_question(make_app):
    app = make_app(critic_passes=True)
    ask(app, "First question?")
    result = ask(app, "Second question?")
    assert len(result["history"]) == 2
    assert next(e for e in result["trace"] if e["node"] == "rewrite")["skipped"] is False
    # A different chat starts empty.
    assert len(ask(app, "Another chat?", thread="t2")["history"]) == 1
