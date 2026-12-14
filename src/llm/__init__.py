"""The model layer. The rest of the app only uses these two functions.

    generate(model, system, prompt, schema=None) -> (text, total_tokens)
    get_embeddings() -> LangChain embeddings

LLM_PROVIDER (see settings.py) picks which backend supplies them.
"""
from src.llm import settings

if settings.PROVIDER == "ollama":
    from src.llm.ollama import generate, get_embeddings
elif settings.PROVIDER == "gemini":
    from src.llm.gemini import generate, get_embeddings
else:
    raise RuntimeError(f"Unknown LLM_PROVIDER {settings.PROVIDER!r}: use 'ollama' or 'gemini'.")

__all__ = ["generate", "get_embeddings"]
