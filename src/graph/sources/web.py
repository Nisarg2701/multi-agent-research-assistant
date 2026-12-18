"""DuckDuckGo web search."""
import time

from ddgs import DDGS


def search_web(query: str, max_results: int = 4, attempts: int = 3, pause: float = 1.0) -> list[dict]:
    """Return results as {"title", "url", "text"}, with text cut to 400 characters.

    DuckDuckGo sometimes returns nothing or an error for a query that works a second
    later, so an empty or failed search is tried again. If the last try raises, the
    error is passed on; if it is only empty, the result is an empty list.
    """
    results = []
    for attempt in range(attempts):
        try:
            found = DDGS().text(query, max_results=max_results) or []
            # Sometimes a result has a relative redirect link ("/go/v1/..."), which can't be cited.
            results = [r for r in found if str(r.get("href", "")).startswith(("http://", "https://"))]
        except Exception:
            if attempt == attempts - 1:
                raise
            results = []
        if results:
            break
        if attempt < attempts - 1:
            time.sleep(pause)
    return [
        {
            "title": item.get("title", "Untitled"),
            "url": item.get("href", ""),
            "text": (item.get("body") or "")[:400],
        }
        for item in results
    ]
