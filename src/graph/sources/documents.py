"""The PDF index: build it, load it and search it (FAISS)."""
import re
import io
from pathlib import Path
from typing import Sequence
from pypdf import PdfReader

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import INDEX_DIR, PDF_FILES
from src.llm import get_embeddings

MAX_UPLOAD_MB = 10
MAX_PAGES = 200

def safe_filename(name: str) -> str:
    """A file name that is safe to put in a prompt: no quotes, tags or line breaks.

    File names end up in the router's system prompt and in <document source="...">,
    so an uploaded file's name is untrusted text.
    """
    return re.sub(r"[^\w .&()-]", "", name).strip()[:80] or "file"

DOCUMENT_NAMES = [safe_filename(path.name) for path in PDF_FILES]

def make_splitter(chunk_size: int = 800, chunk_overlap: int = 120) -> RecursiveCharacterTextSplitter:
    """One place for the chunking settings, used for the base PDFs and for uploads."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

def add_pdf(index: FAISS, name: str, data: bytes) -> int:
    """Add an uploaded PDF to the live index and return how many chunks were added.

    Raises ValueError, with a message fit to show the user, if the file can't be used.
    Nothing is added to the index or to DOCUMENT_NAMES in that case.
    """

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"the file is larger than {MAX_UPLOAD_MB} MB")
    source = safe_filename(name)
    try:
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PAGES:
            raise ValueError(f"the file has more than {MAX_PAGES} pages")
        pages = [
            Document(page_content=page.extract_text() or "", metadata={"source": source, "page": number})
            for number, page in enumerate(reader.pages, 1)  # citations count pages from 1
        ]
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"could not read the PDF: {e}") from e

    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError("no text found in the PDF (a scanned PDF would need OCR)")
    
    chunks = make_splitter().split_documents(pages)
    index.add_documents(chunks)
    if source not in DOCUMENT_NAMES:
        DOCUMENT_NAMES.append(source)
    return len(chunks)
    

def build_index(
    pdf_paths: Sequence[Path] = PDF_FILES,
    index_dir: Path = INDEX_DIR,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> FAISS:
    """Read the PDFs, split them into chunks, embed them and save the index."""
    pages: list[Document] = []
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found at: {pdf_path}")
        for page in PyPDFLoader(str(pdf_path)).load():
            # PyPDFLoader counts pages from 0; citations count from 1.
            page.metadata["source"] = safe_filename(pdf_path.name)
            page.metadata["page"] = page.metadata.get("page", 0) + 1
            pages.append(page)

    splitter = make_splitter(chunk_size, chunk_overlap)
    index = FAISS.from_documents(splitter.split_documents(pages), embedding=get_embeddings())
    index_dir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(index_dir))
    return index


def load_or_build_index(index_dir: Path = INDEX_DIR) -> FAISS:
    """Load the saved index, or build it on first run.

    Delete the index folder after changing the PDFs or the embedding model.
    """
    if (index_dir / "index.faiss").exists():
        # The index is a pickle file: only load one this project built itself.
        return FAISS.load_local(str(index_dir), get_embeddings(), allow_dangerous_deserialization=True)
    return build_index(index_dir=index_dir)


def search_documents(index: FAISS, query: str, k: int = 6) -> list[dict]:
    """Return the k closest chunks as {"text", "source", "page"}."""
    return [
        {
            "text": doc.page_content.strip(),
            "source": doc.metadata.get("source", "unknown.pdf"),
            "page": doc.metadata.get("page", "?"),
        }
        for doc in index.similarity_search(query, k)
    ]
