from src.graph.tools import Tools
from pydantic import BaseModel, ValidationError

class Router(BaseModel):
    route: list[Tools]
    