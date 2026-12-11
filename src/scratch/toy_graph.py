from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
import operator

class Board(TypedDict):
    text: str
    steps: Annotated[list[str], operator.add]

def clean(state: Board) -> dict:
    return {"text": state["text"].strip(), "steps": ["clean"]}

def shout(state: Board) -> dict:
    return {"text": state["text"].upper(), "steps": ["shout"]}

def build_flow():
    state_graph = StateGraph(Board)
    state_graph.add_node("clean", clean)
    state_graph.add_node("shout", shout)
    state_graph.add_edge(START, "clean")
    state_graph.add_edge("clean", "shout")
    state_graph.add_edge("shout", END)
    return state_graph.compile()

if __name__ == "__main__":    
    board = {
        "text": "   hello   ",
        "steps": []
    }
    result = build_flow().invoke(board)
    print(result)