"""App settings: file paths and behaviour. Model settings live in llm/settings.py."""
from pathlib import Path

# Re-exported so nodes read every setting from config.
from src.llm.settings import ANSWER_MODEL, CRITIC_MODEL, EMBEDDING_MODEL, PROVIDER, ROUTER_MODEL

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROMPT_DIR = PROJECT_ROOT / "src" / "prompts"

# Each embedding model needs its own index: their vectors can't be mixed.
INDEX_DIR = DATA_DIR / (
    "faiss_rag_index" if PROVIDER == "gemini"
    else f"faiss_rag_index_{EMBEDDING_MODEL.replace(':', '-').replace('/', '-')}"
)

MEMORY_DIR = DATA_DIR / f"chroma_memory_{EMBEDDING_MODEL.replace(':', '-').replace('/', '-')}"

# Memories scoring above this are unrelated. Each embedding model scores differently.
MEMORY_MAX_SCORE = 0.38 if PROVIDER == "gemini" else 0.5

ROUTER_PROMPT_PATH = PROMPT_DIR / "router.txt"
ANSWER_PROMPT_PATH = PROMPT_DIR / "answer.txt"
CRITIC_PROMPT_PATH = PROMPT_DIR / "critic.txt"
REWRITE_PROMPT_PATH = PROMPT_DIR / "rewrite.txt"
SUMMARY_PROMPT_PATH = PROMPT_DIR / "summary.txt"

PDF_FILES: list[Path] = [
    DATA_DIR / "Hands-On AI Project_ Multi-Agent Research Assistant.pdf",
    DATA_DIR / "Prompt Injection Defense Test Sample.pdf",
    DATA_DIR / "Vector Retrieval & Grounded RAG Reference Note.pdf",
]

# --- Behaviour ---
MAX_RETRIES = 2
# A retry adds new evidence to the old. These caps keep the prompt inside the model's context.
MAX_CHUNKS = 12
MAX_WEB_RESULTS = 8


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()
