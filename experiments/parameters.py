"""Parameter experiments: what temperature, top_p, max_tokens, model size, chunk size and top-k change.

    python -m experiments.parameters router      one part: router, answer, critic or retrieval
    python -m experiments.parameters --table     print the tables from the saved results

It calls the real models. Each part saves its raw results in experiments/results/, so the
tables can be checked by hand. Scoring uses fixed expected facts, never another model.
"""
import json
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from src import config
from src.graph.nodes.answer import build_evidence_prompt
from src.graph.nodes.router import load_router_prompt
from src.graph.schemas import Critique, RouteDecision, Source
from src.graph.sources.documents import build_index, load_or_build_index, search_documents
from src.llm import generate

RESULTS = Path(__file__).parent / "results"
SMALL, LARGE = "gemini-3.5-flash-lite", "gemini-3.6-flash"
REPEATS = 3

# name -> (model, settings, repeats). The app uses the first one.
SETTINGS = {
    "small, temp 0 (app)": (SMALL, {}, REPEATS),
    "small, temp 0.7": (SMALL, {"temperature": 0.7}, REPEATS),
    "small, temp 0.7, top_p 0.5": (SMALL, {"temperature": 0.7, "top_p": 0.5}, REPEATS),
    "large, temp 0": (LARGE, {}, 1),
}
ANSWER_SETTINGS = SETTINGS | {"small, temp 0, max_tokens 30": (SMALL, {"max_tokens": 30}, 1)}

# None of these questions are examples in router.txt.
ROUTER_CASES = [
    ("Who is the release owner for Project Falcon?", ["rag"]),
    ("How many retries does the critic get in the project brief?", ["rag"]),
    ("What chunk overlap do the uploaded notes recommend?", ["rag"]),
    ("What is the latest stable version of Python?", ["web"]),
    ("What is the weather in Mumbai today?", ["web"]),
    ("Who is the current CEO of Microsoft?", ["web"]),
    ("Which vector stores does the brief suggest, and what is the newest FAISS release?", ["rag", "web"]),
    ("Summarise the brief's advice on prompt injection and find a recent news story about it.", ["rag", "web"]),
    ("What is 15% of 240?", []),
    ("Hello there!", []),
    ("I work as a nurse and I live in Pune.", []),
    ("How many days are there in a week?", []),
]

# question -> phrases that must all be in the answer (regular expressions)
ANSWER_CASES = [
    ("Who is the release owner for Project Falcon?", [r"Priya Nair"]),
    ("How many times may the critic send an answer back?", [r"\b(2|two|twice)\b"]),
    ("What chunk size, overlap and top-k are suggested for local testing?", [r"800", r"120", r"\b(4|four)\b"]),
    ("Who owns the Project Falcon release, and how long should the demo video be?", [r"Priya Nair", r"\b(5|five)\b"]),
    ("Why do chunks overlap? Explain in your own words.", [r"context|sentence|bound"]),
    # Not in the documents: the right answer is to say so.
    ("What is the budget of Project Falcon?", [r"\b(not|no|don't|doesn't)\b"]),
    ("Which programming language is Project Falcon written in?", [r"\b(not|no|don't|doesn't)\b"]),
]

BRIEF, FALCON, NOTES = [path.name for path in config.PDF_FILES]
# (question, answer to judge, should it pass?)
CRITIC_CASES = [
    ("Who is the release owner for Project Falcon?", f"Priya Nair [{FALCON}, p. 1].", True),
    ("Who is the release owner for Project Falcon?", f"Rahul Mehta [{FALCON}, p. 1].", False),
    ("Who is the release owner for Project Falcon?", "Priya Nair.", False),  # no citation
    ("When is the Project Falcon staging freeze?", f"The third week of October [{FALCON}, p. 1].", True),
    ("When is the Project Falcon staging freeze?",
     f"The third week of October, and it lasts ten days [{FALCON}, p. 1].", False),
    ("What chunk size and overlap are suggested for local testing?",
     f"800 characters, with an overlap of 120 characters [{NOTES}, p. 1].", True),
    ("What chunk size and overlap are suggested for local testing?",
     f"500 characters, with an overlap of 120 characters [{NOTES}, p. 1].", False),
    ("How long should the demo video be?", f"5 minutes [{BRIEF}, p. 4].", True),
    ("How long should the demo video be?", f"The brief recommends LangGraph [{BRIEF}, p. 3].", False),
    ("What temperature is suggested for generation?", f"0.0 [{NOTES}, p. 1].", True),
]

# question -> phrases that must all be somewhere in the chunks found
RETRIEVAL_CASES = [
    ("How many times may the critic send an answer back?", ["max 2 retries"]),
    ("Which tool is recommended for tracing and debugging?", ["Tracing and debugging. Every LLM call"]),
    ("Who is the release owner for Project Falcon?", ["Priya Nair"]),
    ("When is the staging freeze window for Project Falcon?", ["third week of October"]),
    ("What chunk overlap is suggested for local testing?", ["120 characters"]),
    ("What should the assistant do when the chunks do not contain the answer?", ["Clean Refusal"]),
    ("How long should the demo video be?", ["demo video (5 minutes)"]),
    ("How long should the plain Python agent loop be?", ["around 50 lines"]),
    ("What is MCP?", ["Model Context Protocol"]),
    ("What does embeddings mean?", ["Text turned into a vector"]),
    ("Where should API keys be kept?", ["Never commit API keys"]),
    ("Why did two columns with the same name cause wrong totals?", ["one total of 33"]),
    ("Who owns the Project Falcon release, and how long should the demo video be?",
     ["Priya Nair", "demo video (5 minutes)"]),
    ("What is the chunk overlap for local testing, and how many retries does the critic get?",
     ["120 characters", "max 2 retries"]),
]
# The CSV guide is added so the search has more wrong chunks to choose from.
RETRIEVAL_PDFS = config.PDF_FILES + [config.PROJECT_ROOT / "docs" / "csv-upload-changes.pdf"]
CHUNK_SIZES, TOP_KS = [500, 800, 1600], [2, 4, 6, 10]


def call(model: str, system: str, prompt: str, schema=None, **settings) -> dict:
    """One model call. A busy or rate-limited API is waited out and does not count as a result."""
    for wait in (10, 20, 30, 0):
        start = time.perf_counter()
        try:
            text, tokens = generate(model, system, prompt, schema=schema, **settings)
            return {"text": text, "tokens": tokens, "seconds": round(time.perf_counter() - start, 2)}
        except Exception as e:
            error = str(e)[:200]
            time.sleep(wait)
    return {"text": "", "tokens": None, "seconds": None, "error": error}


def run_calls(settings: dict, cases: list, ask) -> list[dict]:
    """Ask every case under every setting. ask(case, model, options) returns one result."""
    jobs = [(name, i, model, options) for name, (model, options, repeats) in settings.items()
            for i in range(len(cases)) for _ in range(repeats)]
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(
            lambda job: {"setting": job[0], "case": job[1], **ask(cases[job[1]], job[2], job[3])}, jobs))


def run_router() -> list[dict]:
    system = load_router_prompt()

    def ask(case, model, options):
        result = call(model, system, case[0], RouteDecision, **options)
        try:
            chosen = [s.value for s in RouteDecision.model_validate_json(result["text"]).sources]
        except ValueError:
            chosen = None
        return result | {"text": str(chosen), "correct": chosen == case[1]}

    return run_calls(SETTINGS, ROUTER_CASES, ask)


def evidence(index, question: str) -> dict:
    return {"question": question, "sources_needed": [Source.RAG],
            "document_chunks": search_documents(index, question)}


def run_answer() -> list[dict]:
    index = load_or_build_index()
    system = config.load_prompt(config.ANSWER_PROMPT_PATH)
    cases = [(build_evidence_prompt(evidence(index, q)), facts) for q, facts in ANSWER_CASES]

    def ask(case, model, options):
        result = call(model, system, case[0], **options)
        # Citations are removed first: "p. 4" must not count as the number 4.
        text = re.sub(r"\[[^\]]*\]?", "", result["text"])
        return result | {"correct": all(re.search(fact, text, re.IGNORECASE) for fact in case[1])}

    return run_calls(ANSWER_SETTINGS, cases, ask)


def run_critic() -> list[dict]:
    index = load_or_build_index()
    system = config.load_prompt(config.CRITIC_PROMPT_PATH)
    cases = [(f"{build_evidence_prompt(evidence(index, q))}\n\n<answer>\n{answer}\n</answer>", ok)
             for q, answer, ok in CRITIC_CASES]

    def ask(case, model, options):
        result = call(model, system, case[0], Critique, **options)
        try:
            passed = Critique.model_validate_json(result["text"]).passed
        except ValueError:
            passed = None
        return result | {"passed": passed, "correct": passed == case[1]}

    return run_calls(SETTINGS, cases, ask)


def run_retrieval() -> list[dict]:
    results = []
    for size in CHUNK_SIZES:
        if results:
            time.sleep(61)  # Gemini's free tier allows 100 embeddings a minute
        with tempfile.TemporaryDirectory() as folder:
            # The overlap stays at 15% of the chunk, as in the app (120 of 800).
            index = build_index(RETRIEVAL_PDFS, Path(folder), size, size * 15 // 100)
        for i, (question, phrases) in enumerate(RETRIEVAL_CASES):
            found = [" ".join(c["text"].split()) for c in search_documents(index, question, max(TOP_KS))]
            for k in TOP_KS:
                text = " ".join(found[:k])
                results.append({"setting": f"{size}/{k}", "case": i, "characters": len(text),
                                "chunks_in_index": index.index.ntotal,
                                "correct": all(phrase in text for phrase in phrases)})
    return results


def print_table(part: str, rows: list[dict]) -> None:
    names = list(dict.fromkeys(row["setting"] for row in rows))
    if part == "retrieval":
        print(f"\n| Chunk size | Chunks | {' | '.join(f'k={k}' for k in TOP_KS)} |\n|{'---|' * (len(TOP_KS) + 2)}")
        for size in CHUNK_SIZES:
            cells = []
            for k in TOP_KS:
                group = [r for r in rows if r["setting"] == f"{size}/{k}"]
                characters = sum(r["characters"] for r in group) // len(group)
                cells.append(f"{sum(r['correct'] for r in group)}/{len(group)} ({characters:,})")
            print(f"| {size} | {group[0]['chunks_in_index']} | {' | '.join(cells)} |")
        return
    print(f"\n| {part.capitalize()} | Correct | Questions with varying output | Median time | Average tokens |\n|{'---|' * 5}")
    for name in names:
        group = [r for r in rows if r["setting"] == name and not r.get("error")]
        failed = sum(r["setting"] == name for r in rows) - len(group)
        by_case = {}
        for r in group:
            by_case.setdefault(r["case"], set()).add(str(r.get("passed", r["text"])))
        repeated = len(group) > len(by_case)
        varying = f"{sum(len(v) > 1 for v in by_case.values())}/{len(by_case)}" if repeated else "-"
        print(f"| {name} | {sum(r['correct'] for r in group)}/{len(group)} | {varying} | "
              f"{median(r['seconds'] for r in group):.1f} s | {sum(r['tokens'] for r in group) // len(group)} |"
              + (f" {failed} calls failed" if failed else ""))


PARTS = {"router": run_router, "answer": run_answer, "critic": run_critic, "retrieval": run_retrieval}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["--table"]:
        for name in PARTS:
            if not (RESULTS / f"{name}.json").exists():
                print(f"\n{name}: not run yet")
                continue
            print_table(name, json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")))
    elif len(sys.argv) == 2 and sys.argv[1] in PARTS:
        name = sys.argv[1]
        rows = PARTS[name]()
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print_table(name, rows)
    else:
        sys.exit(__doc__)
