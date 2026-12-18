"""One shape for every trace entry, and a way to find a node's latest entry.

Every node that runs adds one entry to state["trace"], so the UI can show what
each step was given, what it produced, what it cost and how long it took.
"""
import time

from src.graph.state import ResearchState


def trace_entry(node: str, start: float, inputs, output,
                tokens: int | None = None, error: str | None = None, **extra) -> dict:
    """Build a trace entry. start is the time.perf_counter() value taken when the node began.

    tokens is None when the step made no model call (or the provider gave no count).
    Anything only one node has (the router's sources, the critic's verdict) goes in **extra.
    """
    return {
        "node": node,
        "input": inputs,
        "output": output,
        "tokens": tokens,
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "error": error,
        **extra,
    }


def last_entry(state: ResearchState, node: str) -> dict:
    """The newest trace entry written by this node, or {}."""
    return next((e for e in reversed(state.get("trace", [])) if e.get("node") == node), {})
