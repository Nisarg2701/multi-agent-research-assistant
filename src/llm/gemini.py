"""Google's Gemini API."""
from functools import lru_cache

from google import genai
from google.genai import types
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.llm import settings

# Fail at startup, not inside a node where the error would be swallowed.
_missing = [
    name
    for name, value in {
        "GEMINI_API_KEY": settings.GEMINI_API_KEY,
        "GEMINI_ROUTER_MODEL": settings.ROUTER_MODEL,
        "GEMINI_ANSWER_MODEL": settings.ANSWER_MODEL,
    }.items()
    if not value
]
if _missing:
    raise RuntimeError(f"Missing in environment or .env: {', '.join(_missing)}")


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    """Created on first use, then reused by every call."""
    retry = types.HttpRetryOptions(attempts=4)
    return genai.Client(api_key=settings.GEMINI_API_KEY, http_options=types.HttpOptions(retry_options=retry))


def generate(model: str, system: str, prompt: str, schema=None, temperature: float = 0.0,
             top_p: float | None = None, max_tokens: int | None = None) -> tuple[str, int | None]:
    """Return (text, total_tokens). Pass a pydantic model as schema to get JSON back.

    The app keeps the defaults. The other values are for experiments/parameters.py.
    """
    options = {"system_instruction": system, "temperature": temperature,
               "top_p": top_p, "max_output_tokens": max_tokens}
    if schema:
        options["response_mime_type"] = "application/json"
        options["response_schema"] = schema

    response = _client().models.generate_content(
        model=model, contents=prompt, config=types.GenerateContentConfig(**options)
    )
    usage = response.usage_metadata
    return (response.text or "").strip(), usage.total_token_count if usage else None


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=settings.EMBEDDING_MODEL, google_api_key=settings.GEMINI_API_KEY)
