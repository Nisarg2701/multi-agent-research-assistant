"""Answer: writes the final reply from the collected evidence, with citations."""
import re
import time

from src import config
from src.graph.schemas import Source
from src.graph.state import ResearchState
from src.graph.trace import last_entry, trace_entry
from src.llm import generate
from src.graph.nodes.memory import format_history


# The tags that mark blocks in our prompts, opening or closing.
_BLOCK_TAG = re.compile(r"<(?=\s*/?\s*(?:document|web|memory|conversation|answer)\b)", re.IGNORECASE)


def escape_tags(text: str) -> str:
    """Stop untrusted text from closing its own block or opening a fake one.

    "</document>" in a CSV cell becomes "&lt;/document>". Any other "<" is left alone.
    """
    return _BLOCK_TAG.sub("&lt;", text)


def build_evidence_prompt(state: ResearchState) -> str:
    """Status line, evidence blocks and question, in the format answer.txt describes."""
    needed = state.get("sources_needed", [])
    chunks = state.get("document_chunks", [])
    results = state.get("web_results", [])

    # The most recent web attempt decides whether the search failed.
    web_error = last_entry(state, Source.WEB.value).get("error")

    status = []
    if Source.RAG in needed:
        status.append(f"Documents: {len(chunks)} chunks." if chunks else "Documents: no results.")
    if Source.WEB in needed:
        if results:  # results kept from an earlier attempt still count
            status.append(f"Web: {len(results)} results.")
        elif web_error:
            status.append("Web: search failed.")
        else:
            status.append("Web: no results.")
    if not status:
        status.append("No sources used.")

    parts = ["Status: " + " ".join(status)]
    for chunk in chunks:
        parts.append(f'<document source="{chunk["source"]}" location="{chunk["location"]}">\n'
                     f'{escape_tags(chunk["text"])}\n</document>')
    for result in results:
        parts.append(f'<web url="{result["url"]}">\n{escape_tags(result["text"])}\n</web>')
        # Oldest first, so the model can tell which memory is newer.
    for memory in sorted(state.get("memories", []), key=lambda m: m["saved_at"]):
        parts.append(f"<memory>\n{escape_tags(memory['text'])}\n</memory>")
    parts.append(f"Question: {state['question']}")
    return "\n\n".join(parts)


def clean_citations(answer: str) -> str:
    """Remove quote marks the model sometimes puts inside a citation.

    ["report.pdf", p. 3] becomes [report.pdf, p. 3]. Text outside square brackets is untouched.
    """
    def strip(match: re.Match) -> str:
        return "[" + re.sub(r'["“”]', "", match.group(1)) + "]"

    return re.sub(r"\[([^\[\]]*)\]", strip, answer)


def answer_node(state: ResearchState) -> dict:
    system_prompt = config.load_prompt(config.ANSWER_PROMPT_PATH)

    answer, error, tokens = "", None, None
    start = time.perf_counter()
    prompt = build_evidence_prompt(state)
    if state.get("retries"):
        prompt += f"\n\nReviewer feedback: {state['retries'][-1]['reason']}"
    if state.get("history"):
        prompt += "\n\n" + format_history(state)
    try:
        answer, tokens = generate(config.ANSWER_MODEL, system_prompt, prompt)
        answer = clean_citations(answer)
    except Exception as e:
        error = f"answer generation failed: {e}"
        answer = "Sorry, I couldn't generate an answer right now."

    citations = [f'{c["source"]}, {c["location"]}' for c in state.get("document_chunks", [])]
    citations += [r["url"] for r in state.get("web_results", [])]

    return {
        "answer": answer,
        "citations": citations,
        "trace": [trace_entry("answer", start, prompt, answer, tokens, error)],
    }
