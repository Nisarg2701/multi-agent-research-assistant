"""Answer: writes the final reply from the collected evidence, with citations."""
import time

from src import config
from src.graph.schemas import Source
from src.graph.state import ResearchState
from src.llm import generate
from src.graph.nodes.memory import format_history


def build_evidence_prompt(state: ResearchState) -> str:
    """Status line, evidence blocks and question, in the format answer.txt describes."""
    needed = state.get("sources_needed", [])
    chunks = state.get("document_chunks", [])
    results = state.get("web_results", [])

    # The most recent web attempt decides whether the search failed.
    web_error = next(
        (entry.get("error") for entry in reversed(state.get("trace", []))
         if entry.get("node") == Source.WEB.value),
        None,
    )

    status = []
    if Source.RAG in needed:
        status.append(f"Documents: {len(chunks)} chunks." if chunks else "Documents: no results.")
    if Source.WEB in needed:
        if web_error:
            status.append("Web: search failed.")
        elif results:
            status.append(f"Web: {len(results)} results.")
        else:
            status.append("Web: no results.")
    if not status:
        status.append("No sources used.")

    parts = ["Status: " + " ".join(status)]
    for chunk in chunks:
        parts.append(f'<document source="{chunk["source"]}" page="{chunk["page"]}">\n{chunk["text"]}\n</document>')
    for result in results:
        parts.append(f'<web url="{result["url"]}">\n{result["text"]}\n</web>')
        # Oldest first, so the model can tell which memory is newer.
    for memory in sorted(state.get("memories", []), key=lambda m: m["saved_at"]):
        parts.append(f"<memory>\n{memory['text']}\n</memory>")
    parts.append(f"Question: {state['question']}")
    return "\n\n".join(parts)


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
    except Exception as e:
        error = f"answer generation failed: {e}"
        answer = "Sorry, I couldn't generate an answer right now."
    latency_ms = round((time.perf_counter() - start) * 1000)

    citations = [f'{c["source"]}, p. {c["page"]}' for c in state.get("document_chunks", [])]
    citations += [r["url"] for r in state.get("web_results", [])]

    return {
        "answer": answer,
        "citations": citations,
        "trace": [{"node": "answer", "latency_ms": latency_ms, "tokens": tokens, "error": error}],
    }
