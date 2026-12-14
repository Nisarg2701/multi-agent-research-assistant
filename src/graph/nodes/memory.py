"""Memory: understands follow-ups and keeps the conversation."""
from src import config
from src.graph.state import ResearchState
from src.llm import generate

HISTORY_TURNS = 6

def format_history(history: list[dict]) -> str:
    turns = [f"User: {t['question']}\nAssistant: {t['answer']}" for t in history[-HISTORY_TURNS:]]
    return "<conversation>\n" + "\n\n".join(turns) + "\n</conversation>"

def rewrite_node(state: ResearchState) -> dict:
    question = state["question"]
    history = state.get("history", [])
    if not history:
        return {"original_question": question}

    rewritten, error = question, None
    try:
        prompt = f"{format_history(history)}\n\nMessage: {question}"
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
    return {"history": state.get("history", []) + [turn]}