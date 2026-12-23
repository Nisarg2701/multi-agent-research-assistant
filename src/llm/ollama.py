"""Local models served by Ollama, called over its HTTP API."""
import requests
from langchain_core.embeddings import Embeddings

from src.llm import settings

# Some embedding models expect a different prefix on documents and on queries.
_PREFIXES = {  # model family: (document prefix, query prefix)
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "qwen3-embedding": (
        "",
        "Instruct: Given a question, retrieve passages from the documents that answer it\nQuery: ",
    ),
}


def _post(path: str, body: dict) -> dict:
    response = requests.post(f"{settings.OLLAMA_URL}{path}", json=body, timeout=300)
    response.raise_for_status()
    return response.json()


def _check_models() -> None:
    """Fail at startup, not inside a node where the error would be swallowed."""
    try:
        tags = requests.get(f"{settings.OLLAMA_URL}/api/tags", timeout=10).json()
    except requests.RequestException as e:
        raise RuntimeError(f"Ollama is not reachable at {settings.OLLAMA_URL}. Is it running?") from e
    installed = {model["name"] for model in tags["models"]}
    wanted = {settings.ROUTER_MODEL, settings.ANSWER_MODEL, settings.CRITIC_MODEL, settings.EMBEDDING_MODEL}
    missing = [name for name in wanted if name not in installed and f"{name}:latest" not in installed]
    if missing:
        raise RuntimeError(f"Missing Ollama models, run 'ollama pull' for: {', '.join(missing)}")


def generate(model: str, system: str, prompt: str, schema=None, temperature: float = 0.0,
             top_p: float | None = None, max_tokens: int | None = None) -> tuple[str, int | None]:
    """Return (text, total_tokens). Pass a pydantic model as schema to get JSON back.

    The app keeps the defaults. The other values are for experiments/parameters.py.
    """
    body = {
        "model": model,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "options": {"temperature": temperature, "num_ctx": settings.OLLAMA_CONTEXT},
    }
    if top_p is not None:
        body["options"]["top_p"] = top_p
    if max_tokens is not None:
        body["options"]["num_predict"] = max_tokens
    if schema:
        body["format"] = schema.model_json_schema()
    # A second, small model for routing stays on the CPU. On the GPU it pushes the
    # answer model out of a 6 GB card, and each reload takes over 20 seconds.
    if model == settings.ROUTER_MODEL != settings.ANSWER_MODEL:
        body["options"]["num_gpu"] = 0
    if model.startswith("qwen3"):
        body["think"] = False  # reasoning adds seconds and is not used

    data = _post("/api/chat", body)
    tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
    return data["message"]["content"].strip(), tokens


class OllamaEmbeddings(Embeddings):
    def __init__(self, model: str):
        self.model = model
        self.document_prefix, self.query_prefix = _PREFIXES.get(model.split(":")[0], ("", ""))

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return _post("/api/embed", {"model": self.model, "input": texts})["embeddings"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(settings.EMBEDDING_MODEL)


_check_models()
