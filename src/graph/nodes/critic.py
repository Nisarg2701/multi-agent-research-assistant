"""Critic: checks the answer against the evidence and asks for a retry if it fails.

It runs after answer. A pass, or the retry limit, ends the loop; otherwise it
names what to search again.
"""
import time

from src import config
from src.graph.nodes.answer import build_evidence_prompt
from src.graph.schemas import Critique
from src.graph.state import ResearchState
from src.llm import generate


def _stop(passed: bool | None, reason: str) -> dict:
    """End the loop without a verdict from the model."""
    return {"is_final": True, "trace": [{"node": "critic", "passed": passed, "reason": reason}]}


def critic_node(state: ResearchState) -> dict:
    needed = state.get("sources_needed", [])

    # No sources were used (e.g. "4 + 4"), so there is nothing to check against.
    if not needed:
        return _stop(True, "no sources to check")

    critic_input = build_evidence_prompt(state) + f"\n\n<answer>\n{state['answer']}\n</answer>"

    start = time.perf_counter()
    try:
        system_prompt = config.load_prompt(config.CRITIC_PROMPT_PATH)
        text, _ = generate(config.CRITIC_MODEL, system_prompt, critic_input, schema=Critique)
        critique = Critique.model_validate_json(text)
    except Exception as e:
        # A broken critic must not block the answer.
        return _stop(None, f"critic failed: {e}")
    latency_ms = round((time.perf_counter() - start) * 1000)

    # Stop if the answer passed, or the retry limit is used up.
    attempts = len(state.get("retries", []))
    is_final = critique.passed or attempts >= config.MAX_RETRIES

    update = {
        "is_final": is_final,
        "trace": [{"node": "critic", "passed": critique.passed, "reason": critique.reason, "latency_ms": latency_ms}],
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
