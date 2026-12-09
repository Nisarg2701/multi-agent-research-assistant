# Multi-Agent Research Assistant

A stateful multi-agent research assistant built with **LangGraph**, **LangChain**, **Gemini API (Free Tier)**, **DuckDuckGo + arXiv**, **Chroma**, and **Streamlit**.

## Architecture (Planned)

1. **Router / Planner** (`gemini-2.5-flash-lite`, `temperature=0`, JSON structured output)
2. **Web Search Agent** (DuckDuckGo + arXiv with URL citations & context trimming)
3. **RAG / Docs Agent** (Chroma vector store over PDFs/CSVs with citations & strict refusal)
4. **Critic / Verifier** (LLM-as-judge with max 2 retries)
5. **Memory** (Conversation history + rolling summary)

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
# Add your GOOGLE_API_KEY to .env
```

## Roadmap

- [x] Project scaffold, `.env.example`, `.gitignore`, Git init
- [ ] Step 1: Plain-Python agent loop (~50 lines) with DuckDuckGo search
- [ ] Step 2: Standalone RAG pipeline over 1 PDF
- [ ] Step 3: LangGraph multi-agent graph (Router + Web + RAG)
- [ ] Step 4: Critic retry loop (max 2) + Memory summarization
- [ ] Step 5: Streamlit UI (file upload + agent trace view)
- [ ] Step 6: Experiments, prompt injection test, and final README
