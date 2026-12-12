from src.graph.tools import Tools
from pydantic import BaseModel

class Router(BaseModel):
    route: list[Tools]

class Critique(BaseModel):
    passed: bool
    reason: str
    tools: list[Tools]
    query: str
    