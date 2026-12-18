# Multi-Agent Research Assistant

Answers questions from your PDFs and the web, with citations. Built with LangGraph, FAISS, ChromaDB and DuckDuckGo, on local Ollama models or Gemini.

## How it works

```
reset -> rewrite -> recall -> router -> rag and/or web -> answer -> critic -> remember -> save -> END
                                           ^                          |
                                           +---- retry (max 2) -------+
```

1. **Rewrite** turns a follow-up ("and its cost?") into a question that stands alone, using the chat so far.
2. **Recall** (long-term memory) looks up related turns from earlier chats.
3. **Router** picks the sources the question needs: documents, web, both or neither.
4. **RAG** finds the closest chunks in the PDFs. **Web** searches DuckDuckGo. A retry adds new evidence to the old.
5. **Answer** replies using only that evidence, and cites it.
6. **Critic** checks the answer against the evidence and the chat. If it fails, it names what to search again; after two retries the answer is sent as it is. A failed answer (model error) is never retried or remembered.
7. **Remember** keeps the turn in the chat history and folds older turns into a summary. **Save** writes good turns to long-term memory.

Chat memory lives for one chat (`thread_id`). Long-term memory (ChromaDB, `data/chroma_memory_*`) is shared between chats and is not committed.

### The trace

Every node that runs adds one entry to `state["trace"]`, always with the same fields: `node`, `input`, `output`, `tokens`, `latency_ms`, `error`, plus node-specific extras (the router's `sources`, the critic's `passed`). `tokens` is empty for steps that make no model call, and embedding calls are not counted. The trace is cleared at the start of each question, so keep a copy if you need it later.

## Layout

```
src/
  app.py          run the tests or ask a question
  config.py       file paths and behaviour
  llm/            model layer: settings.py, ollama.py, gemini.py
  prompts/        one text file per model role
  graph/
    graph.py      wiring and entry point
    state.py      data shared between nodes
    schemas.py    source names and model output shapes
    trace.py      the shared trace entry
    nodes/        one file per step
    sources/      document index, web search, long-term memory
tests/            unit and whole-graph tests (no model or network needed)
data/             PDFs and the saved indexes
```

A new step goes in `graph/nodes/`; a new evidence source goes in `graph/sources/`.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Models run locally by default:

```powershell
ollama pull qwen3:1.7b
```

```powershell
ollama pull gemma3:4b
```

```powershell
ollama pull nomic-embed-text
```

To use Gemini instead, set `LLM_PROVIDER=gemini` and the `GEMINI_` keys in `.env`.

## Run

From the project root (running a file directly breaks the `src.` imports):

```powershell
python -m src.app                      # the four test questions (long-term memory off)
python -m src.app "your question"      # one question, with the node-by-node trace
python -m src.app --chat               # a chat
python -m src.app --forget             # wipe long-term memory
```

Each embedding model gets its own index folder under `data/`, built on the first run. Delete it after changing the PDFs (listed in `src/config.py`) or the embedding model.

## Tests

```powershell
python -m pytest
```

These use a fake model and a fake index, so they need no API key, no Ollama and no network. They cover the retry limit, evidence merging, failed answers, chat summary, long-term memory rules, the web retry and the trace shape. They do not cover the real models or ChromaDB itself; `python -m src.app` does that.

The memory cut-off (`MEMORY_MAX_SCORE` in `src/config.py`) was tuned on Gemini (0.38). The Ollama value (0.5) is a rough guess.

## Roadmap

- [x] Agent loop and standalone RAG experiments (see git history)
- [x] LangGraph graph: router, RAG, web and answer
- [x] Critic retry loop, chat memory and long-term memory
- [ ] Streamlit UI with file upload and trace view
- [ ] Experiments and prompt injection test
