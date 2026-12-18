"""The PDF index: build it, load it and search it (FAISS)."""
import re
from pathlib import Path
from typing import Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import INDEX_DIR, PDF_FILES
from src.llm import get_embeddings


def safe_filename(name: str) -> str:
    """A file name that is safe to put in a prompt: no quotes, tags or line breaks.

    File names end up in the router's system prompt and in <document source="...">,
    so an uploaded file's name is untrusted text.
    """
    return re.sub(r"[^\w .&()-]", "", name).strip()[:80] or "file"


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

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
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
