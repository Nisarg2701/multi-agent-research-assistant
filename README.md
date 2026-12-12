# Multi-Agent Research Assistant

Answers questions from your PDFs and the web, with citations. Built with LangGraph, Gemini, FAISS and DuckDuckGo.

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
  config.py       settings, model names, file paths
  llm.py          the model provider; change this to swap providers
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

Fill in `.env`, then run from the project root:

```powershell
python -m src.graph.graph "What is the role of the router agent in the project brief?"
```

Run it with `-m` as shown; running the file directly breaks the `src.` imports.

The index in `data/faiss_rag_index/` is built on the first run. Delete that folder after changing the PDFs (listed in `src/config.py`) or the embedding model.

## Roadmap

- [x] Agent loop and standalone RAG experiments (see git history)
- [x] LangGraph graph: router, RAG, web and answer
- [ ] Critic retry loop, then memory
- [ ] Streamlit UI with file upload and trace view
- [ ] Experiments and prompt injection test
