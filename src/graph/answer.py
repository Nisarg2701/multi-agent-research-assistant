from src.graph.state import ResearchState
from src.graph.tools import Tools
import time
from src.graph import ANSWER_PROMPT_PATH, PROJECT_ROOT
import os
from google import genai
from google.genai import types


def build_input(state: ResearchState) -> str:
    route = state.get("route", [])
    rag_data = state.get("rag_data", [])
    web_data = state.get("web_data", [])

    web_error = next(
        (s.get("error") for s in reversed(state.get("steps", [])) if s.get("node") == "web"),
        None
    )

    status = []
    if Tools.RAG in route:
        status.append(f"Documents: {len(rag_data)} chunks." if rag_data else "Documents: no results.")
    if Tools.WEB in route:
        if web_error:
            status.append("Web: search failed.")
        elif web_data:
            status.append(f"Web: {len(web_data)} results.")
        else:
            status.append("Web: no results.")
    if not status:
        status.append("No sources used.")

    parts = ["Status: " + " ".join(status)]
    for c in rag_data:
        parts.append(f'<document source="{c["source"]}" page="{c["page"]}">\n{c["text"]}\n</document>')
    
    for w in web_data:
        parts.append(f'<web url="{w["url"]}">\n{w["text"]}\n</web>')
    parts.append(f"Question: {state['question']}")
    return "\n\n".join(parts)

def answer_node(state: ResearchState) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")

    system_prompt = ANSWER_PROMPT_PATH.read_text(encoding="utf-8").strip()
    client = genai.Client(api_key=api_key)

    answer, error, tokens = "", None, None
    start = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MAIN_MODEL"),
            contents=build_input(state),
            config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.0),
        )
        answer = (response.text or "").strip()
        tokens = response.usage_metadata.total_token_count if response.usage_metadata else None
    except Exception as e:
        error = f"answer generation failed: {e}"
        answer = "Sorry, I couldn't generate an answer right now."
    latency_ms = round((time.perf_counter() - start) * 1000)

    sources = [f'{c["source"]}, p. {c["page"]}' for c in state.get("rag_data", [])] + \
              [w["url"] for w in state.get("web_data", [])]

    return {
        "answer": answer,
        "sources": sources,
        "steps": [{"node": "answer", "latency_ms": latency_ms, "tokens": tokens, "error": error}],
    }

