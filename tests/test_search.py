"""Tests for searching the index, mostly the extra help a CSV needs.

Run from the project root:  python -m pytest
"""
import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import config
from src.graph.sources.documents import MAX_EXTRA, csv_to_documents, search_documents

PEOPLE = "id,name,city,salary\n" + "\n".join(
    f"{n},{['Asha', 'Ravi', 'Meera'][n % 3]} {'Rao' if n % 7 else 'Iyer'},Pune,{1000 + n}" for n in range(1, 301)
)
PDF = [Document(page_content=f"page {n}", metadata={"source": "a.pdf", "page": n}) for n in range(1, 11)]


class RankedIndex:
    """Returns its documents in the order given, as if ranked by meaning."""

    def __init__(self, docs):
        self.docs = docs

    def similarity_search(self, query, k):
        return self.docs[:k]


def people_index():
    """The worst case seen with real embeddings: the summary ranks last."""
    summary, *rows = csv_to_documents("people.csv", PEOPLE.encode())
    return RankedIndex(rows + PDF + [summary])


def test_a_pdf_search_returns_the_k_closest_with_their_page():
    found = search_documents(RankedIndex(PDF), "anything", k=2)
    assert found == [{"text": "page 1", "source": "a.pdf", "location": "p. 1"},
                     {"text": "page 2", "source": "a.pdf", "location": "p. 2"}]


def test_the_csv_summary_is_always_included():
    found = search_documents(people_index(), "What is the total salary?")
    assert found[-1]["location"] == "summary" and "Total salary: 345150." in found[-1]["text"]


@pytest.mark.parametrize("query, row", [
    ("What is the salary of id 288?", "id: 288;"),
    ("Who earns 1,250?", "salary: 1250"),
])
def test_a_row_far_down_the_ranking_is_found_by_its_number(query, row):
    found = search_documents(people_index(), query)
    assert not any(row in chunk["text"] for chunk in found[:6])
    assert any(row in chunk["text"] for chunk in found[6:])


def test_a_row_is_found_by_a_name():
    data = PEOPLE.replace("Ravi Rao,Pune,1250", "Priya Sharma,Pune,1250")
    summary, *rows = csv_to_documents("people.csv", data.encode())
    found = search_documents(RankedIndex(rows + [summary]), "What does Priya Sharma earn?")
    assert any("Priya Sharma" in chunk["text"] for chunk in found)


def test_a_csv_that_is_not_relevant_adds_nothing_unless_it_is_named():
    summary, *rows = csv_to_documents("people.csv", PEOPLE.encode())
    index = RankedIndex(PDF + rows + [summary])
    assert len(search_documents(index, "What does page 288 say?")) == 6
    assert search_documents(index, "How many rows are in People.csv?")[-1]["location"] == "summary"


def test_the_extras_fit_in_the_evidence_and_nothing_repeats():
    found = search_documents(people_index(), "id 288 and 150 and 27 and 99 and 201, Iyer")
    assert len(found) <= 6 + 2 * MAX_EXTRA <= config.MAX_CHUNKS
    assert len({chunk["text"] for chunk in found}) == len(found)


def test_search_works_on_a_real_faiss_index():
    docs = PDF + csv_to_documents("people.csv", PEOPLE.encode())
    index = FAISS.from_documents(docs, DeterministicFakeEmbedding(size=32))
    found = search_documents(index, "salary of id 288 in people.csv")
    assert found[-1]["location"] == "summary" or any(c["location"] == "summary" for c in found)
    assert any("id: 288;" in chunk["text"] for chunk in found)
