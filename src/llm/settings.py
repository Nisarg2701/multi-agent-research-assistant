"""Every model setting: which provider, and which model does which job.

Any value here can be overridden in .env.
"""
import os

from dotenv import load_dotenv

load_dotenv()

PROVIDER = (os.getenv("LLM_PROVIDER") or "ollama").lower()

# --- Ollama (local) ---
OLLAMA_URL = (os.getenv("OLLAMA_URL") or "http://localhost:11434").rstrip("/")
OLLAMA_CONTEXT = 8192  # tokens; a longer prompt is silently cut off
# Picked by testing on this project: qwen3 routed better, gemma3 judged answers better.
OLLAMA_ROUTER_MODEL = os.getenv("OLLAMA_ROUTER_MODEL") or "qwen3:1.7b"
OLLAMA_ANSWER_MODEL = os.getenv("OLLAMA_ANSWER_MODEL") or "gemma3:4b"
OLLAMA_CRITIC_MODEL = os.getenv("OLLAMA_CRITIC_MODEL") or "gemma3:4b"
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL") or "nomic-embed-text"

# --- Gemini (API) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_ROUTER_MODEL = os.getenv("GEMINI_ROUTER_MODEL")
# GEMINI_MAIN_MODEL is the old name of GEMINI_ANSWER_MODEL.
GEMINI_ANSWER_MODEL = os.getenv("GEMINI_ANSWER_MODEL") or os.getenv("GEMINI_MAIN_MODEL")
GEMINI_CRITIC_MODEL = os.getenv("GEMINI_CRITIC_MODEL") or GEMINI_ANSWER_MODEL
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001"

# --- The models in use, named after their job ---
_use_ollama = PROVIDER == "ollama"
ROUTER_MODEL = OLLAMA_ROUTER_MODEL if _use_ollama else GEMINI_ROUTER_MODEL
ANSWER_MODEL = OLLAMA_ANSWER_MODEL if _use_ollama else GEMINI_ANSWER_MODEL
CRITIC_MODEL = OLLAMA_CRITIC_MODEL if _use_ollama else GEMINI_CRITIC_MODEL
EMBEDDING_MODEL = OLLAMA_EMBEDDING_MODEL if _use_ollama else GEMINI_EMBEDDING_MODEL
