"""Tests for the Streamlit page: uploading, asking and forgetting. Fake model, no network.

Run from the project root:  python -m pytest
"""
import json

import pytest
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.graph.nodes import answer as answer_mod
from src.graph.nodes import critic as critic_mod
from src.graph.nodes import memory as memory_mod
from src.graph.nodes import router as router_mod
from src.graph.schemas import Critique, RouteDecision
from src.graph.sources import documents

CSV = b"item,price\nzebra,42\n"


@pytest.fixture
def prompts(monkeypatch):
    """Replace the model and the saved index. Returns every prompt the fake model was given."""
    seen = []

    def fake_generate(model, system, prompt, schema=None):
        seen.append(system + prompt)
        if schema is RouteDecision:
            return json.dumps({"sources": ["rag"]}), 1
        if schema is Critique:
            return json.dumps({"passed": True, "reason": "r", "sources_to_search": [], "search_query": ""}), 1
        # It only knows about the zebra if the prompt mentions it, as a real model would.
        return ("The zebra costs 42 [shop.csv, row 2]" if "zebra" in prompt else "It does not say."), 1

    for module in (router_mod, answer_mod, critic_mod, memory_mod):
        monkeypatch.setattr(module, "generate", fake_generate)
    built_in = Document(page_content="built-in text", metadata={"source": "a.pdf", "page": 1})
    monkeypatch.setattr(documents, "load_or_build_index",
                        lambda: FAISS.from_documents([built_in], DeterministicFakeEmbedding(size=8)))
    st.cache_resource.clear()
    yield seen
    st.cache_resource.clear()
    documents.forget_upload_names()


def open_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "src" / "ui.py"), default_timeout=30).run()


def test_forget_removes_uploads_and_chat(prompts):
    at = open_app()
    at.file_uploader[0].upload("shop.csv", CSV).run()
    at.chat_input[0].set_value("How much is the zebra?").run()
    assert not at.exception
    assert "shop.csv" in documents.DOCUMENT_NAMES and len(at.chat_message) == 2
    assert any("item: zebra" in prompt for prompt in prompts)
    old_thread = at.session_state["thread_id"]

    at.button(key="forget-confirm").click().run()
    assert not at.exception
    assert documents.DOCUMENT_NAMES == documents.BUILT_IN_NAMES
    assert len(at.chat_message) == 0 and not at.sidebar.success
    assert at.session_state["thread_id"] != old_thread

    prompts.clear()
    at.chat_input[0].set_value("Anything else?").run()
    assert not at.exception and prompts
    # Neither the file nor the old chat reaches the model, and the built-in document still does.
    assert not any("zebra" in p or "shop.csv" in p for p in prompts)
    assert any("built-in text" in p for p in prompts)


def test_a_forgotten_file_can_be_added_again(prompts):
    at = open_app()
    at.file_uploader[0].upload("shop.csv", CSV).run()
    at.button(key="forget-confirm").click().run()
    at.run()  # a later rerun must not bring the file back
    assert "shop.csv" not in documents.DOCUMENT_NAMES
    at.file_uploader[0].upload("shop.csv", CSV).run()
    assert "added (2 chunks)" in at.sidebar.success[0].value and not at.sidebar.error
