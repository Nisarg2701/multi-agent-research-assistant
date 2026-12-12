"""DuckDuckGo web search."""
from ddgs import DDGS


def search_web(query: str, max_results: int = 4) -> list[dict]:
    """Return results as {"title", "url", "text"}, with text cut to 400 characters."""
    results = DDGS().text(query, max_results=max_results) or []
    return [
        {
            "title": item.get("title", "Untitled"),
            "url": item.get("href", ""),
            "text": (item.get("body") or "")[:400],
        }
        for item in results
    ]
