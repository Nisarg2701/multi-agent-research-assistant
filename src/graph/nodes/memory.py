"""Memory: understands follow-ups and keeps the conversation."""
from src import config
from src.graph.state import ResearchState
from src.llm import generate
from langchain_core.runnables import RunnableConfig
from src.config import MEMORY_MAX_SCORE
from src.graph.sources.memory_store import recall_memories, save_memory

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
    question = state["question"]
    history = state.get("history", [])
    if not history:
        return {"original_question": question}

    rewritten, error = question, None
    try:
        prompt = f"{format_history(state)}\n\nMessage: {question}"
        text, _ = generate(config.ROUTER_MODEL, config.load_prompt(config.REWRITE_PROMPT_PATH), prompt)
        rewritten = text or question
    except Exception as e:
        error = f"rewrite failed: {e}"
    return {
        "original_question": question,
        "question": rewritten,
        "trace": [{"node": "rewrite", "question": rewritten, "error": error}],
    }


def remember_node(state: ResearchState) -> dict:
    turn = {"question": state["original_question"], "answer": state["answer"]}
    history = state.get("history", []) + [turn]
    if len(history) <= MAX_TURNS:
        return {"history": history}

    old, recent = history[:-KEEP_TURNS], history[-KEEP_TURNS:]
    prompt = f"Current summary: {state.get('summary') or 'none'}\n\nOlder turns:\n{format_turns(old)}"
    try:
        system_prompt = config.load_prompt(config.SUMMARY_PROMPT_PATH)
        summary, _ = generate(config.ANSWER_MODEL, system_prompt, prompt)
        if not summary:
            raise ValueError("empty summary")
    except Exception as e:
        # Keep every turn and try again after the next question.
        return {"history": history, "trace": [{"node": "summary", "error": f"summary failed: {e}"}]}
    return {
        "history": recent,
        "summary": summary,
        "trace": [{"node": "summary", "turns_folded": len(old), "summary": summary, "error": None}],
    }

def _last(state: ResearchState, node: str) -> dict:
    """The newest trace entry written by this node, or {}."""
    return next((e for e in reversed(state.get("trace", [])) if e.get("node") == node), {})


def save_node(state: ResearchState, config: RunnableConfig) -> dict:
    """Write the finished turn to long-term memory, if it was a good one."""
        # A bare question teaches nothing, and would crowd out the real fact.
    asked_only = not state["sources_needed"] and state["original_question"].rstrip().endswith("?")
    if (asked_only
            or _last(state, "critic").get("passed") is not True
            or _last(state, "answer").get("error")):
        return {"trace": [{"node": "save", "saved": False, "error": None}]}
    try:
        save_memory(state["original_question"], state["answer"], config["configurable"]["thread_id"])
    except Exception as e:
        return {"trace": [{"node": "save", "saved": False, "error": f"memory save failed: {e}"}]}
    return {"trace": [{"node": "save", "saved": True, "error": None}]}

def recall_node(state: ResearchState, config: RunnableConfig) -> dict:
    """Find related turns from earlier chats."""
    memories, scores, error = [], [], None
    try:
        found = recall_memories(state["question"], config["configurable"]["thread_id"])
        scores = [round(m["score"], 3) for m in found]
        memories = [m for m in found if m["score"] <= MEMORY_MAX_SCORE]
    except Exception as e:
        error = f"memorry recall failed: {e}"
    return {
        "memories": memories,
        "trace": [{"node": "recall", "found": len(memories), "scores": scores, "error": error}]
    }