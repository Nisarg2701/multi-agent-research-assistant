"""Critic: checks the answer against the evidence and asks for a retry if it fails.

It runs after answer. A pass, or the retry limit, ends the loop; otherwise it
names what to search again.
"""
import time

from src import config
from src.graph.nodes.answer import build_evidence_prompt
from src.graph.nodes.memory import format_history
from src.graph.schemas import Critique
from src.graph.state import ResearchState
from src.graph.trace import last_entry, trace_entry
from src.llm import generate


def _stop(start: float, inputs: str, passed: bool | None, reason: str,
          output: str = "", tokens: int | None = None, error: str | None = None) -> dict:
    """End the loop without asking for a retry."""
    return {
        "is_final": True,
        "trace": [trace_entry("critic", start, inputs, output, tokens, error, passed=passed, reason=reason)],
    }


def critic_node(state: ResearchState) -> dict:
    start = time.perf_counter()
    needed = state.get("sources_needed", [])

    # A failed answer is an error message, not something to check or retry.
    if last_entry(state, "answer").get("error"):
        return _stop(start, "", None, "the answer failed, so there is nothing to check")

    # No sources were used (e.g. "4 + 4"), so there is nothing to check against.
    if not needed:
        return _stop(start, "", True, "no sources to check")

    # The conversation is included because facts about the user come from it.
    critic_input = build_evidence_prompt(state)
    if state.get("history"):
        critic_input += "\n\n" + format_history(state)
    critic_input += f"\n\n<answer>\n{state['answer']}\n</answer>"

    text, tokens = "", None
    try:
        system_prompt = config.load_prompt(config.CRITIC_PROMPT_PATH)
        text, tokens = generate(config.CRITIC_MODEL, system_prompt, critic_input, schema=Critique)
        critique = Critique.model_validate_json(text)
    except Exception as e:
        # A broken critic must not block the answer.
        return _stop(start, critic_input, None, f"critic failed: {e}", text, tokens, error=f"critic failed: {e}")

    # Stop if the answer passed, or the retry limit is used up.
    attempts = len(state.get("retries", []))
    is_final = critique.passed or attempts >= config.MAX_RETRIES

    update = {
        "is_final": is_final,
        "trace": [trace_entry("critic", start, critic_input, text, tokens, None,
                              passed=critique.passed, reason=critique.reason)],
    }
    if not is_final:
        update["search_query"] = critique.search_query
        update["pending_sources"] = list(critique.sources_to_search)
        # A newly added source must be listed, or the evidence prompt won't report it.
        update["sources_needed"] = needed + [s for s in critique.sources_to_search if s not in needed]
        update["retries"] = [
            {"attempt": attempts + 1, "reason": critique.reason, "search_query": critique.search_query}
        ]
    return update
