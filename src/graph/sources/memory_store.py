"""Long-term memory: past turns, saved on disk and searched by meaning (ChromaDB)."""
from datetime import datetime, timezone
from functools import lru_cache

from langchain_chroma import Chroma

from src.config import DATA_DIR, MEMORY_DIR
from src.llm import get_embeddings
import shutil


@lru_cache(maxsize=1)
def _store() -> Chroma:
    """Opened on first use, then reused. Importing this file creates nothing."""
    return Chroma(
        collection_name="memory",
        embedding_function=get_embeddings(),
        persist_directory=str(MEMORY_DIR),
        collection_metadata={"hnsw:space": "cosine"}
    )

def save_memory(question: str, answer: str, thread_id: str) -> None:
    _store().add_texts(
        [f"User: {question}\nAssistant: {answer}"],
        metadatas=[{"thread_id": thread_id, "saved_at": datetime.now(timezone.utc).isoformat()}]
    )

def recall_memories(question: str, thread_id: str, k:int = 3) -> list[dict]:
    """The k closest turns from other chats. A lower score means closer."""
    found = _store().similarity_search_with_score(
        question, k=k, filter={"thread_id": {"$ne": thread_id}}
    )
    return [
        {"text": doc.page_content, "saved_at": doc.metadata["saved_at"], "score": score}
        for doc, score in found
    ]

def forget_all() -> None:
    """Delete every memory folder, including other embedding models'."""
    for folder in DATA_DIR.glob("chroma_memory*"):
        shutil.rmtree(folder)