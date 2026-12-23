"""Streamlit chat UI. Run from the project root:  python -m streamlit run src/ui.py"""
import json
from uuid import uuid4

import streamlit as st

from src.formatting import number_citations, reference_markdown, web_titles
from src.graph.graph import build_graph

from src.graph.sources.documents import (
    DOCUMENT_NAMES, MAX_UPLOAD_MB, add_csv, add_pdf, forget_upload_names, load_or_build_index, safe_filename,
)

BASE_FIELDS = {"node", "input", "output", "tokens", "latency_ms", "error"}
MAX_CHARS = 1500

st.set_page_config(page_title="Research Assistant")
st.title("Research Assistant")

@st.cache_resource
def get_index():
    return load_or_build_index()

@st.cache_resource
def get_graph():
    return build_graph(long_term_memory=False, index=get_index())

def as_text(value) -> str:
    """Text for display: strings as they are, lists and dicts as readable JSON, cut if very long."""
    text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str, ensure_ascii=False)
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + f"\n... ({len(text) - MAX_CHARS} more characters)"

def sources_line(trace: list[dict]) -> str:
    """Which sources this answer used, read from the trace (a retry may add one the router didn't pick)."""
    labels = {"rag": "documents", "web": "web"}
    used = [label for node, label in labels.items() if any(e["node"] == node for e in trace)]
    return "Sources: " + (", ".join(used) if used else "none")

def show_answer(answer: str, trace: list[dict]) -> None:
    """The answer with short numbered citations, and the list of what the numbers refer to."""
    text, references = number_citations(answer, web_titles(trace))
    st.markdown(text)
    if references:
        st.caption("\n".join(reference_markdown(ref) for ref in references))

def show_step(entry: dict) -> None:
    """One step of the trace: a line of facts, then what it was given and what it returned."""
    facts = [f"{entry['latency_ms']} ms"]
    if entry["tokens"] is not None:
        facts.append(f"{entry['tokens']} tokens")
    for key, value in entry.items():
        if key not in BASE_FIELDS:
            facts.append(f"{key}: {value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)}")
    st.caption(" · ".join(facts))
    if entry["error"]:
        st.error(entry["error"])
    st.caption("Input")
    st.code(as_text(entry["input"]), language=None, wrap_lines=True)
    st.caption("Output")
    st.code(as_text(entry["output"]), language=None, wrap_lines=True)

def show_trace(trace: list[dict]) -> None:
    """The sources line, then the agent trace: a summary table and one tab per step."""
    st.caption(sources_line(trace))
    total_ms = sum(e["latency_ms"] for e in trace)
    total_tokens = sum(e["tokens"] or 0 for e in trace)
    with st.expander(f"Agent trace: {len(trace)} steps, {total_ms} ms, {total_tokens} tokens"):
        st.dataframe(
            [
                {
                    "step": e["node"],
                    "ms": e["latency_ms"],
                    "tokens": "–" if e["tokens"] is None else e["tokens"],  # "–": no model call
                    "error": e["error"] or "",
                }
                for e in trace
            ],
            hide_index=True,
        )
        tabs = st.tabs([f"{number}. {entry['node']}" for number, entry in enumerate(trace, 1)])
        for tab, entry in zip(tabs, trace):
            with tab:
                show_step(entry)

def forget() -> None:
    """Forget the uploaded documents and the chat. Runs before the page is drawn again.

    The chat has to go too: earlier answers can quote a forgotten file, and the graph
    feeds them back to the model. Clearing the caches drops the index holding the uploads
    and the graph holding the chat memory; both are then loaded fresh from the saved index.
    """
    get_index.clear()
    get_graph.clear()
    forget_upload_names()
    st.session_state.uploads = {}
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid4())
    st.session_state.round += 1  # a new key gives an empty uploader, or it would add its files again
    st.toast("Uploaded documents and chat forgotten.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())
    st.session_state.messages = []
    st.session_state.uploads = {}
    st.session_state.round = 0

graph = get_graph()

def add_upload(file) -> tuple[bool, str]:
    """Add one uploaded PDF or CSV to the index. Returns (worked, message for the user)."""
    name = safe_filename(file.name)
    if name in DOCUMENT_NAMES:
        return False, f"{name}: a document with this name is already loaded"
    try:
        with st.spinner(f"Reading {name}..."):
            add = add_csv if name.lower().endswith(".csv") else add_pdf
            count = add(get_index(), file.name, file.getvalue())
    except ValueError as e:
        return False, f"{name}: {e}"
    except Exception as e:
        return False, f"{name}: could not add it ({str(e)[:200]})"
    return True, f"{name}: added ({count} chunks)"

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Add PDFs or CSVs", type=["pdf", "csv"], accept_multiple_files=True,
                             max_upload_size=MAX_UPLOAD_MB, key=f"uploader-{st.session_state.round}")
    for file in files:
        if file.file_id not in st.session_state.uploads:
            st.session_state.uploads[file.file_id] = add_upload(file)
        worked, message = st.session_state.uploads[file.file_id]
        (st.success if worked else st.error)(message)
    st.caption("Loaded: " + ", ".join(DOCUMENT_NAMES))
    with st.popover("Forget uploads and chat", icon=":material/delete:", key=f"forget-{st.session_state.round}"):
        st.write("This removes every uploaded document and clears this chat. The built-in PDFs stay.")
        st.button("Forget them", type="primary", on_click=forget, key="forget-confirm")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("trace"):
            show_answer(message["content"], message["trace"])
            show_trace(message["trace"])
        else:
            st.markdown(message["content"])

if question := st.chat_input("Ask a question", submit_mode="disable"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = graph.invoke(
                    {"question": question},
                    {"configurable": {"thread_id": st.session_state.thread_id}},
                )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()
        show_answer(result["answer"], result["trace"])
        show_trace(result["trace"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "trace": result["trace"]}
    )
