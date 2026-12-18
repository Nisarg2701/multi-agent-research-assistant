"""Entry point: run the test questions, or ask one of your own.

    python -m src.app                    run every test question
    python -m src.app "your question"    ask a single question
    python -m src.app --chat             chat until you press Enter on an empty line
    python -m src.app --forget           wipe long-term memory

Run from the project root.
"""
import sys
from uuid import uuid4
from src.graph.graph import build_graph
from src.graph.sources.memory_store import forget_all

# (question, sources the router should pick)
TEST_CASES = [
    ("What is 4 + 4?", []),
    ("Who won the most recent Nobel Prize in Physics?", ["web"]),
    ("What is the role of the router agent in the project brief?", ["rag"]),
    ("According to the uploaded paper, what's the method, and has anyone published a follow-up since?",
     ["rag", "web"]),
]


def _short(value, limit: int = 110) -> str:
    """One line of a trace input or output, cut to fit the console."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit] + "..."


def print_trace(trace: list[dict]) -> None:
    """One block per node: time and tokens, then what it was given and what it returned."""
    for entry in trace:
        tokens = entry["tokens"] if entry["tokens"] is not None else "-"
        print(f"   {entry['node']:<9} {entry['latency_ms']:>6} ms  {tokens:>5} tokens")
        print(f"       in : {_short(entry['input'])}")
        print(f"       out: {_short(entry['output'])}")
        if entry["error"]:
            print(f"       ERROR: {_short(entry['error'], 200)}")
    total_tokens = sum(e["tokens"] or 0 for e in trace)
    total_ms = sum(e["latency_ms"] for e in trace)
    print(f"   total     {total_ms:>6} ms  {total_tokens:>5} tokens")


def ask(app, question: str, thread_id: str) -> dict:
    """Run one question and print what every node did, then the answer."""
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"question": question}, config)
    print(f"\n=== {question}")
    print_trace(result["trace"])
    print("\n" + result["answer"])
    return result


def run_tests(app) -> int:
    """Run all test questions and return how many went wrong."""
    failures = []
    for question, expected in TEST_CASES:
        result = ask(app, question, str(uuid4()))
        chosen = [source.value for source in result["sources_needed"]]
        # A failed web search is reported, but it is not a code failure.
        errors = [e["error"] for e in result["trace"] if e.get("error") and e["node"] != "web"]
        # The critic may add a source on a retry, so check the router's own choice.
        router_entry = next(e for e in result["trace"] if e["node"] == "router")
        routed = [source.value for source in router_entry["sources"]]
        if routed != expected or errors:
            failures.append(f"{question}\n    expected {expected}, got {routed} {errors}")
        print(f"\n   sources used: {chosen}")

    print(f"\n{len(TEST_CASES) - len(failures)}/{len(TEST_CASES)} passed")
    for failure in failures:
        print("FAIL:", failure)
    return len(failures)


if __name__ == "__main__":
    # Windows consoles can't print some characters found in web results.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:] == ["--forget"]:
        forget_all()
        print("Long-term memory wiped.")
        sys.exit()
    graph_app = build_graph(long_term_memory=len(sys.argv) > 1)
    if sys.argv[1:] == ["--chat"]:
        thread_id = str(uuid4())  # one id for the whole chat
        while question := input("\nYou (Enter to quit): ").strip():
            ask(graph_app, question, thread_id)
    elif len(sys.argv) > 1:
        ask(graph_app, " ".join(sys.argv[1:]), str(uuid4()))
    else:
        sys.exit(1 if run_tests(graph_app) else 0)
