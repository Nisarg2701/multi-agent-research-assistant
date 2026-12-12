"""All settings in one place: environment keys, model names and file paths."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Loaded once, here. Any module that imports config gets the .env values.
load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "faiss_rag_index"
PROMPT_DIR = PROJECT_ROOT / "src" / "prompts"

ROUTER_PROMPT_PATH = PROMPT_DIR / "router.txt"
ANSWER_PROMPT_PATH = PROMPT_DIR / "answer.txt"
CRITIC_PROMPT_PATH = PROMPT_DIR / "critic.txt"

PDF_FILES: list[Path] = [
    DATA_DIR / "Hands-On AI Project_ Multi-Agent Research Assistant.pdf",
    DATA_DIR / "Prompt Injection Defense Test Sample.pdf",
    DATA_DIR / "Vector Retrieval & Grounded RAG Reference Note.pdf",
]

# --- Models, named after the job they do ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ROUTER_MODEL = os.getenv("GEMINI_ROUTER_MODEL")
# The old name GEMINI_MAIN_MODEL still works, so .env does not have to change today.
ANSWER_MODEL = os.getenv("GEMINI_ANSWER_MODEL") or os.getenv("GEMINI_MAIN_MODEL")
# The critic uses the answer model unless you give it its own.
CRITIC_MODEL = os.getenv("GEMINI_CRITIC_MODEL") or ANSWER_MODEL
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001"

# --- Behaviour ---
MAX_RETRIES = 2


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()
