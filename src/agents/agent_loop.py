import os
from pathlib import Path
from ddgs import DDGS
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = (
    os.getenv("GEMINI_MAIN_MODEL")
    or os.getenv("GEMINI_ROUTER_MODEL")
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = PROJECT_ROOT / "src" / "prompts" / "web_agents.txt"


if not API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in environment or .env file.")

if not PROMPT_PATH.exists():
    raise FileNotFoundError(f"Missing prompt file: {PROMPT_PATH}")

SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")
client = genai.Client(api_key=API_KEY)

def web_search(query: str, max_results: int = 4) -> str:
    """Search the web using DuckDuckGo and return formatted results."""
    try:
        results = DDGS().text(query, max_results=max_results) or []
        if not results:
            return "No results found."
        formatted = []
        for item in results:
            title = item.get("title", "Untitled")
            url = item.get("href", "")
            snippet = (item.get("body") or "")[:400]
            formatted.append(f"Title: {title}\nURL: {url}\nSnippet: {snippet}")
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search failed: {e}"

def run_agent(question: str, max_steps: int = 4) -> str:
    """Run a plain-Python tool-calling loop until a final answer or step cap."""
    messages = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]
    tool_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[web_search],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.7,
    )

    for step in range(max_steps):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=messages,
            config=tool_config,
        )
        if not response.candidates or not response.candidates[0].content:
            return "Stopped: Empty response from model."

        candidate = response.candidates[0].content
        messages.append(candidate)

        tool_calls = [
            part.function_call
            for part in (candidate.parts or [])
            if part.function_call
        ]
        if not tool_calls:
            return response.text or "Stopped: Empty text response."

        tool_response_parts = []
        for call in tool_calls:
            args = dict(call.args or {})
            print(f"[Step {step + 1}] Calling {call.name}({args})")
            try:
                output = web_search(**args)
            except TypeError as exc:
                output = f"Invalid tool argument: {exc}"
            print(f"[Search preview]: {output[:200]!r}")
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": output},
                )
            )

        messages.append(types.Content(role="user", parts=tool_response_parts))

    # Dedicated text-only synthesis pass after hitting max_steps
    final_config = types.GenerateContentConfig(
        system_instruction=(
            SYSTEM_PROMPT
            + "\nDo not call any tools. Write your best final answer now using only the tool results gathered so far."
        ),
        temperature=0.0,
    )
    final_response = client.models.generate_content(
        model=MODEL_NAME,
        contents=messages,
        config=final_config,
    )
    return (final_response.text or "").strip() or "Stopped: No text answer returned."



if __name__ == "__main__":
    print(f"Using model: {MODEL_NAME}")
    answer = run_agent("Avengers Doomsday Robert Downey Jr Doctor Doom")
    print("\n--- Final Answer ---")
    print(answer)