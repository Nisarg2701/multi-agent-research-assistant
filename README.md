# Multi-Agent Research Assistant

Answers questions from your PDFs, your CSVs and the web, with citations. Built with LangGraph, FAISS, ChromaDB, DuckDuckGo and Streamlit, on local Ollama models or Gemini.

## How it works

```
reset -> rewrite -> recall -> router -> rag and/or web -> answer -> critic -> remember -> save -> END
                                           ^                          |
                                           +---- retry (max 2) -------+
```

1. **Rewrite** turns a follow-up ("and its cost?") into a question that stands alone, using the chat so far.
2. **Recall** (long-term memory) looks up related turns from earlier chats.
3. **Router** picks the sources the question needs: documents, web, both or neither.
4. **RAG** finds the closest chunks in the documents. For a CSV it also matches uncommon words and numbers from the question, and adds a summary with the table's totals. **Web** searches DuckDuckGo. A retry adds new evidence to the old.
5. **Answer** replies using only that evidence, and cites it.
6. **Critic** checks the answer against the evidence and the chat. If it fails, it names what to search again; after two retries the answer is sent as it is. A failed answer (model error) is never retried or remembered.
7. **Remember** keeps the turn in the chat history and folds older turns into a summary. **Save** writes good turns to long-term memory.

Chat memory lives for one chat (`thread_id`). Long-term memory (ChromaDB, `data/chroma_memory_*`) is shared between chats and is not committed.

### The trace

Every node that runs adds one entry to `state["trace"]`, always with the same fields: `node`, `input`, `output`, `tokens`, `latency_ms`, `error`, plus node-specific extras (the router's `sources`, the critic's `passed`). `tokens` is empty for steps that make no model call, and embedding calls are not counted. The trace is cleared at the start of each question, so keep a copy if you need it later.

## Layout

```
src/
  app.py          command line: run the test questions or ask one
  ui.py           Streamlit app: chat, uploads and the trace view
  formatting.py   numbered citations for the app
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
experiments/      parameter experiments, the live injection test and raw results
tests/            unit and whole-graph tests (no model or network needed)
data/             PDFs and the saved indexes
docs/             guide to the CSV upload code (PDF)
```

A new step goes in `graph/nodes/`; a new evidence source goes in `graph/sources/`.

## Install

You need [Python](https://www.python.org/downloads/) (tested on 3.13), [Git](https://git-scm.com/downloads), and either Ollama or a Gemini API key. The commands are for Windows PowerShell.

**1. Get the code**

```powershell
git clone https://github.com/Nisarg2701/multi-agent-research-assistant.git
cd multi-agent-research-assistant
```

**2. Create a virtual environment and install the packages**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and try again. It only affects that window. On macOS or Linux, activate with `source .venv/bin/activate`.

**3. Create your settings file**

```powershell
Copy-Item .env.example .env
```

`.env` holds your keys and is never committed.

**4. Choose where the models run**

*Option A: Ollama (default, on your computer, no key).* Install [Ollama](https://ollama.com/download), make sure it is running, and download the three models:

```powershell
ollama pull qwen3:1.7b
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

*Option B: Gemini (online).* Get a key from [Google AI Studio](https://aistudio.google.com/apikey) and set these two lines in `.env`:

```
GEMINI_API_KEY=your key
LLM_PROVIDER=gemini
```

The other Gemini settings already have values in `.env.example`. The free tier has per-minute limits, so a large upload or many questions in a row can fail with a 429 error. Wait a minute and try again.

## Run

Run everything from the project root, with the virtual environment active (running a file directly breaks the `src.` imports).

### The app

```powershell
python -m streamlit run src/ui.py
```

It opens at http://localhost:8501. The first start takes longer, because it builds the document index.

1. Ask a question. Three sample PDFs are already loaded, so try "What is the role of the router agent in the project brief?"
2. Add your own PDFs or CSVs in the sidebar and ask about them.
3. Open **Agent trace** under an answer to see each step's input, output, tokens and time.

Press Ctrl+C in the terminal to stop it.

| Upload | Limits |
|---|---|
| PDF | 10 MB, 200 pages, must contain text (no scans) |
| CSV | 10 MB, 1,000 rows, 50 columns, first row is the header, UTF-8 (in Excel: "CSV UTF-8") |

Uploads are kept in memory and are gone after a restart. **Forget uploads and chat** in the sidebar removes them right away and starts a new chat; the built-in PDFs stay. For a CSV, the app can answer questions about single rows and about whole-column counts, totals and averages, but not totals for part of a table, such as one region. The app runs with long-term memory off.

### The command line

```powershell
python -m src.app                      # the four test questions (long-term memory off)
python -m src.app "your question"      # one question, with the node-by-node trace
python -m src.app --chat               # a chat
python -m src.app --forget             # wipe long-term memory
```

### Changing the built-in PDFs

Each embedding model gets its own index folder under `data/`, built on the first run. Delete it after changing the PDFs (listed in `src/config.py`) or the embedding model.

## Tests

```powershell
python -m pytest
```

These use a fake model and a fake index, so they need no API key, no Ollama and no network. They cover PDF and CSV uploads, the forget button, document search, citations, the retry limit, evidence merging, failed answers, chat summary, long-term memory rules, the web retry and the trace shape. They do not cover the real models or ChromaDB itself; `python -m src.app` does that.

The memory cut-off (`MEMORY_MAX_SCORE` in `src/config.py`) was tuned on Gemini (0.38). The Ollama value (0.5) is a rough guess.

## Experiments

Run on Gemini. Raw results are in `experiments/results/`. The sets are small, so a difference of one or two questions is only a hint.

**Router** (12 labelled questions; three runs each for the small model, one for the large)

| Setting | Correct | Questions with varying output | Median time | Average tokens |
|---|---|---|---|---|
| gemini-3.5-flash-lite, temperature 0 (used in the app) | 36/36 | 0/12 | 4.2 s | 460 |
| gemini-3.5-flash-lite, temperature 0.7 | 35/35 | 0/12 | 3.1 s | 460 |
| gemini-3.5-flash-lite, temperature 0.7, top_p 0.5 | 36/36 | 0/12 | 4.7 s | 461 |
| gemini-3.6-flash, temperature 0 | 12/12 | - | 17.7 s | 556 |

One call at temperature 0.7 failed on the rate limit and is left out. Temperature and top_p changed nothing here: the output is a short fixed JSON shape and the questions were clear-cut. The larger model gave the same decisions and took about four times as long, so the small one stays. Times include waiting on a busy free-tier API, so small differences mean nothing.

**Chunk size and top-k** (14 questions; how often the needed text was in the top k chunks, with the average characters sent to the model in brackets)

| Chunk size | Chunks | k=2 | k=4 | k=6 | k=10 |
|---|---|---|---|---|---|
| 500 | 84 | 10/14 (866) | 12/14 (1,719) | 13/14 (2,595) | 13/14 (4,386) |
| 800 | 56 | 9/14 (1,387) | 11/14 (2,659) | 11/14 (3,947) | 12/14 (6,640) |
| 1600 | 30 | 8/14 (2,596) | 10/14 (4,617) | 10/14 (7,073) | 12/14 (12,254) |

The app uses 800 and 6. In this test 500 and 6 found more with about a third less text. The app has not been changed yet. No setting answered the question that needs facts from two different documents about chunk overlap and critic retries.

**Not run yet:** the answer and critic settings (including max_tokens), and the live prompt injection test.

```powershell
python -m experiments.parameters answer     # or router, critic, retrieval
python -m experiments.injection             # attacks in PDFs, a CSV and web pages
```

They make many model calls and can take several minutes on the free tier.

The offline half of the injection test is in `tests/test_injection.py`. It uses `tests/fixtures/hidden_injection.pdf`, a normal-looking page with a white-on-white instruction, and checks that the instruction reaches the model only inside a `<document>` block.

## Roadmap

- [x] Agent loop and standalone RAG experiments (see git history)
- [x] LangGraph graph: router, RAG, web and answer
- [x] Critic retry loop, chat memory and long-term memory
- [x] Streamlit UI with PDF and CSV upload and trace view
- [x] Button to forget uploaded documents and the chat
- [x] Experiments: router settings, chunk size and top-k
- [ ] Experiments: answer and critic settings (script ready, not run)
- [ ] Live prompt injection test (script ready, not run)
