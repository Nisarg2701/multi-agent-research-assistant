"""The only file that knows which model provider is used.

The nodes call generate() and get_embeddings(). To move to Ollama, rewrite the
body of those two functions; the nodes stay as they are.
"""
from functools import lru_cache

from google import genai
from google.genai import types
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src import config

# Fail at startup, not inside a node where the error would be swallowed.
_missing = [
    name for name, value in {
        "GEMINI_API_KEY": config.GEMINI_API_KEY,
        "GEMINI_ROUTER_MODEL": config.ROUTER_MODEL,
        "GEMINI_ANSWER_MODEL": config.ANSWER_MODEL,
    }.items() if not value
]
if _missing:
    raise RuntimeError(f"Missing in environment or .env: {', '.join(_missing)}")


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    """Created on first use, then reused by every call."""
    return genai.Client(api_key=config.GEMINI_API_KEY)


def generate(model: str, system: str, prompt: str, schema=None) -> tuple[str, int | None]:
    """Return (text, total_tokens). Pass a pydantic model as schema to get JSON back."""
    settings = {"system_instruction": system, "temperature": 0.0}
    if schema:
        settings["response_mime_type"] = "application/json"
        settings["response_schema"] = schema

    response = _client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**settings),
    )
    usage = response.usage_metadata
    return (response.text or "").strip(), usage.total_token_count if usage else None


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.GEMINI_API_KEY,
    )
