# Multi-Agent Research Assistant

Answers questions from your PDFs and the web, with citations. Built with LangGraph, FAISS and DuckDuckGo, on local Ollama models or Gemini.

## How it works

```
router -> rag and/or web (as needed) -> answer
```

1. **Router** picks the sources the question needs: documents, web, both or neither.
2. **RAG** finds the closest chunks in the PDFs. **Web** searches DuckDuckGo.
3. **Answer** replies using only that evidence, and cites it.

A **critic** node that checks the answer and retries (at most twice) is written but not wired in yet.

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
    nodes/        one file per step
    sources/      document index and web search
data/             PDFs and the saved index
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

To use Gemini instead, set `LLM_PROVIDER=gemini` and the `GEMINI_` keys in `.env`. Then run from the project root:

```powershell
python -m src.app                      # all test questions
python -m src.app "your question"      # one question
```

Run from the project root with `-m`; running the file directly breaks the `src.` imports.

Each embedding model gets its own index folder under `data/`, built on the first run. Delete it after changing the PDFs (listed in `src/config.py`) or the embedding model.

## Roadmap

- [x] Agent loop and standalone RAG experiments (see git history)
- [x] LangGraph graph: router, RAG, web and answer
- [ ] Critic retry loop, then memory
- [ ] Streamlit UI with file upload and trace view
- [ ] Experiments and prompt injection test
