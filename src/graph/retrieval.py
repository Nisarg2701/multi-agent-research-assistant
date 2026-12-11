import os
from pathlib import Path
from typing import Iterable, Sequence
from dotenv import load_dotenv
from src.graph import PDF_FILES, DEFAULT_INDEX_DIR

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    api_key = os.getenv("GEMINI_API_KEY")
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    return GoogleGenerativeAIEmbeddings(
        model=embedding_model,
        google_api_key=api_key,
    )

def ingest_pdfs(
    pdf_paths: Iterable[Path] = PDF_FILES,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    persist_dir: Path | None = DEFAULT_INDEX_DIR,
) -> FAISS:
    all_raw_docs: list[Document] = []

    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found at: {pdf_path}")

        loader = PyPDFLoader(str(pdf_path))
        raw_docs = loader.load()

        source_name = pdf_path.name
        for doc in raw_docs:
            # PyPDFLoader sets 0-based `page`; normalize to 1-indexed page numbers.
            zero_idx_page = doc.metadata.get("page", 0)
            page_num = int(zero_idx_page) + 1 if isinstance(zero_idx_page, int) else 1
            doc.metadata["source"] = source_name
            doc.metadata["page"] = page_num

        all_raw_docs.extend(raw_docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_raw_docs)

    embeddings = get_embeddings_model()
    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)

    if persist_dir is not None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(persist_dir))

    return vectorstore


def load_or_build_index(
    pdf_paths: Sequence[Path] = PDF_FILES,
    persist_dir: Path = DEFAULT_INDEX_DIR,
) -> FAISS:
    embeddings = get_embeddings_model()
    index_file = persist_dir / "index.faiss"
    if index_file.exists():
        return FAISS.load_local(
            str(persist_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return ingest_pdfs(pdf_paths=pdf_paths, persist_dir=persist_dir)

def retrieve(vectorstore: FAISS, question: str, k: int = 6) -> list[dict]:
    
    docs = vectorstore.similarity_search(question, k)
    formatted: list[dict] = []
    for doc in docs:
        formatted.append(     
            {
                "text": doc.page_content.strip(), 
                "source": doc.metadata.get("source", "unknown.pdf"), 
                "page": doc.metadata.get("page", "?")
            }
        )
    return formatted
    
