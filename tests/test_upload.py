"""Tests for adding an uploaded PDF or CSV to the index.

Run from the project root:  python -m pytest
"""
import io

import pytest
from pypdf import PdfWriter

from src.config import DATA_DIR
from src.graph.sources import documents
from src.graph.sources.documents import add_csv, add_pdf

SAMPLE = (DATA_DIR / "Prompt Injection Defense Test Sample.pdf").read_bytes()


class FakeIndex:
    def __init__(self):
        self.docs = []

    def add_documents(self, docs):
        self.docs += docs


@pytest.fixture(autouse=True)
def fresh_names(monkeypatch):
    """Each test gets its own copy of the file list."""
    monkeypatch.setattr(documents, "DOCUMENT_NAMES", list(documents.DOCUMENT_NAMES))


def blank_pdf() -> bytes:
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(buffer)
    return buffer.getvalue()


def test_add_pdf_adds_chunks_with_a_clean_name_and_pages_from_1():
    index = FakeIndex()
    count = add_pdf(index, 'my "paper".pdf', SAMPLE)
    assert count == len(index.docs) > 0
    assert index.docs[0].metadata == {"source": "my paper.pdf", "page": 1}
    assert "my paper.pdf" in documents.DOCUMENT_NAMES


@pytest.mark.parametrize("data, message", [
    (b"not a pdf at all", "could not read"),
    (blank_pdf(), "no text found"),
    (b"x" * (documents.MAX_UPLOAD_MB * 1024 * 1024 + 1), "larger than"),
])
def test_a_bad_file_is_refused_and_changes_nothing(data, message):
    index = FakeIndex()
    names_before = list(documents.DOCUMENT_NAMES)
    with pytest.raises(ValueError, match=message):
        add_pdf(index, "bad.pdf", data)
    assert index.docs == [] and documents.DOCUMENT_NAMES == names_before

def test_a_pdf_with_too_many_pages_is_refused():
    buffer = io.BytesIO()
    writer = PdfWriter()
    for _ in range(documents.MAX_PAGES + 1):
        writer.add_blank_page(100, 100)
    writer.write(buffer)
    with pytest.raises(ValueError, match="more than"):
        add_pdf(FakeIndex(), "long.pdf", buffer.getvalue())


def test_add_csv_adds_the_summary_and_the_rows():
    index = FakeIndex()
    count = add_csv(index, 'my "sales".csv', b"region,revenue\nNorth,1200\nSouth,800\n")
    assert count == len(index.docs) == 2
    assert index.docs[0].metadata == {"source": "my sales.csv", "summary": True}
    assert index.docs[1].metadata == {"source": "my sales.csv", "rows": "2-3"}
    assert "my sales.csv" in documents.DOCUMENT_NAMES


def test_a_very_long_csv_row_is_split_but_keeps_its_row_number():
    index = FakeIndex()
    header = ",".join(f"c{i}" for i in range(20))
    row = ",".join(["word " * 30] * 20)
    add_csv(index, "wide.csv", f"{header}\n{row}\n".encode())
    pieces = [doc for doc in index.docs if "rows" in doc.metadata]
    assert len(pieces) > 1
    assert all(doc.metadata["rows"] == "2" and len(doc.page_content) <= 800 for doc in pieces)


@pytest.mark.parametrize("data, message", [
    (b"region,revenue\n", "no rows"),
    (b"x" * (documents.MAX_UPLOAD_MB * 1024 * 1024 + 1), "larger than"),
])
def test_a_bad_csv_changes_nothing(data, message):
    index = FakeIndex()
    names_before = list(documents.DOCUMENT_NAMES)
    with pytest.raises(ValueError, match=message):
        add_csv(index, "bad.csv", data)
    assert index.docs == [] and documents.DOCUMENT_NAMES == names_before


def test_a_file_is_not_listed_when_embedding_fails():
    class BrokenIndex:
        def add_documents(self, docs):
            raise RuntimeError("embedding service is down")

    with pytest.raises(RuntimeError):
        add_csv(BrokenIndex(), "sales.csv", b"a\n1\n")
    assert "sales.csv" not in documents.DOCUMENT_NAMES
