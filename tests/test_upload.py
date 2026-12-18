"""Tests for adding an uploaded PDF to the index.

Run from the project root:  python -m pytest
"""
import io

import pytest
from pypdf import PdfWriter

from src.config import DATA_DIR
from src.graph.sources import documents
from src.graph.sources.documents import add_pdf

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
