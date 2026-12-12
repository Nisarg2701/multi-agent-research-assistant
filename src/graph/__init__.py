from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_INDEX_DIR = DATA_DIR / "faiss_rag_index"
PROMPT_DIR_PATH = PROJECT_ROOT / "src" / "prompts"
DEFAULT_PROMPT_PATH = PROMPT_DIR_PATH / "router.txt"
ANSWER_PROMPT_PATH = PROMPT_DIR_PATH / "answer.txt" 
CRITIC_PROMPT_PATH = PROMPT_DIR_PATH / "critic.txt"

PDF_FILES: list[Path] = [
    DATA_DIR / "Hands-On AI Project_ Multi-Agent Research Assistant.pdf",
    DATA_DIR / "Prompt Injection Defense Test Sample.pdf",
    DATA_DIR / "Vector Retrieval & Grounded RAG Reference Note.pdf",
]