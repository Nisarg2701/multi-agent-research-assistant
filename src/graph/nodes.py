from pydantic import ValidationError
from src.graph.tools import Tools
from src.graph.schemas import Router
from src.graph.state import ResearchState

import os
from dotenv import load_dotenv
from pathlib import Path

from google import genai
from google.genai import types
from src.graph import DEFAULT_PROMPT_PATH, PDF_FILES

load_dotenv()

def load_system_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    return prompt_path.read_text(encoding="utf-8").strip().replace("{documents}", ",\n ".join([p.name for p in PDF_FILES]))


def router_node(state: ResearchState) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")

    resolved_model = os.getenv("GEMINI_ROUTER_MODEL")
    resolved_system = load_system_prompt()

    client = genai.Client(api_key=api_key)

    route = [Tools.RAG, Tools.WEB]
    fallback_reason = None

    try: 
        response = client.models.generate_content(
            model=resolved_model,
            contents=state["question"],
            config=types.GenerateContentConfig(
                system_instruction=resolved_system,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=Router
            ),
        )   

        route = Router.model_validate_json(response.text).route
    except ValidationError as e:
        fallback_reason = f"invalid router output: {e}"
    except Exception as e:
        fallback_reason = f"router call failed: {e}"
    
    return {
        "route": route,
        "pending": list(route),
        "steps": [{
            "node": "router",
            "route": route,
            "fallback": True if fallback_reason else False,
            "error": fallback_reason
        }]
    }

def dispatch(state:ResearchState) -> str:
    return state["pending"][0].value if state["pending"] else "answer"
    

