"""Memory: understands follow-ups and keeps the conversation."""
import time

from langchain_core.runnables import RunnableConfig

from src import config
from src.config import MEMORY_MAX_SCORE
from src.graph.sources.memory_store import recall_memories, save_memory
from src.graph.state import ResearchState
from src.graph.trace import last_entry, trace_entry
from src.llm import generate

MAX_TURNS = 6   # summarise once there are more than this
KEEP_TURNS = 4  # newest turns kept word for word


def format_turns(turns: list[dict]) -> str:
    return "\n\n".join(f"User: {t['question']}\nAssistant: {t['answer']}" for t in turns)


def format_history(state: ResearchState) -> str:
    parts = []
    if state.get("summary"):
        parts.append(f"Summary of earlier turns: {state['summary']}")
    parts.append(format_turns(state.get("history", [])))
    return "<conversation>\n" + "\n\n".join(parts) + "\n</conversation>"


def rewrite_node(state: ResearchState) -> dict:
    """Turn a follow-up ("what about its cost?") into a question that stands alone."""
    start = time.perf_counter()
    question = state["question"]
    history = state.get("history", [])

    rewritten, tokens, error = question, None, None
    if history:
        try:
            prompt = f"{format_history(state)}\n\nMessage: {question}"
            text, tokens = generate(config.ROUTER_MODEL, config.load_prompt(config.REWRITE_PROMPT_PATH), prompt)
            rewritten = text or question
        except Exception as e:
            error = f"rewrite failed: {e}"
    return {
        "original_question": question,
        "question": rewritten,
        "trace": [trace_entry("rewrite", start, question, rewritten, tokens, error, skipped=not history)],
    }


def remember_node(state: ResearchState) -> dict:
    """Add the finished turn to the chat history, and fold older turns into the summary."""
    start = time.perf_counter()
    question = state["original_question"]

    # A failed answer would teach the next question nothing, and would be quoted back as fact.
    if last_entry(state, "answer").get("error"):
        return {"trace": [trace_entry("remember", start, question, "not kept: the answer failed",
                                      None, None, summarised=False)]}

    turn = {"question": question, "answer": state["answer"]}
    history = state.get("history", []) + [turn]
    if len(history) <= MAX_TURNS:
        return {
            "history": history,
            "trace": [trace_entry("remember", start, question, f"{len(history)} turns kept",
                                  None, None, summarised=False)],
        }

    old, recent = history[:-KEEP_TURNS], history[-KEEP_TURNS:]
    prompt = f"Current summary: {state.get('summary') or 'none'}\n\nOlder turns:\n{format_turns(old)}"
    summary, tokens = "", None
    try:
        system_prompt = config.load_prompt(config.SUMMARY_PROMPT_PATH)
        summary, tokens = generate(config.ANSWER_MODEL, system_prompt, prompt)
        if not summary:
            raise ValueError("empty summary")
    except Exception as e:
        # Keep every turn and try again after the next question.
        return {
            "history": history,
            "trace": [trace_entry("remember", start, prompt, "", tokens, f"summary failed: {e}",
                                  summarised=False)],
        }
    return {
        "history": recent,
        "summary": summary,
        "trace": [trace_entry("remember", start, prompt, summary, tokens, None,
                              summarised=True, turns_folded=len(old))],
    }


def save_node(state: ResearchState, config: RunnableConfig) -> dict:
    """Write the finished turn to long-term memory, if it was a good one."""
    start = time.perf_counter()
    question, answer = state["original_question"], state["answer"]

    # A bare question teaches nothing, and would crowd out the real fact.
    asked_only = not state["sources_needed"] and question.rstrip().endswith("?")
    if (asked_only
            or last_entry(state, "critic").get("passed") is not True
            or last_entry(state, "answer").get("error")):
        return {"trace": [trace_entry("save", start, question, "not saved", None, None, saved=False)]}
    try:
        save_memory(question, answer, config["configurable"]["thread_id"])
    except Exception as e:
        return {"trace": [trace_entry("save", start, question, "not saved", None,
                                      f"memory save failed: {e}", saved=False)]}
    return {"trace": [trace_entry("save", start, question, "saved", None, None, saved=True)]}


def recall_node(state: ResearchState, config: RunnableConfig) -> dict:
    """Find related turns from earlier chats."""
    start = time.perf_counter()
    memories, scores, error = [], [], None
    try:
        found = recall_memories(state["question"], config["configurable"]["thread_id"])
        scores = [round(m["score"], 3) for m in found]
        memories = [m for m in found if m["score"] <= MEMORY_MAX_SCORE]
    except Exception as e:
        error = f"memory recall failed: {e}"
    return {
        "memories": memories,
        "trace": [trace_entry("recall", start, state["question"], [m["text"] for m in memories],
                              None, error, found=len(memories), scores=scores)],
    }
