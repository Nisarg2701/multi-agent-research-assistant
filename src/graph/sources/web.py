"""DuckDuckGo web search."""
import time

from ddgs import DDGS

# One entry per try. The library's own mix of engines fails on some queries where a fixed
# set of engines works, and the other way round (10 test queries: 6 and 7 worked, but at
# least one of the two worked for 9), so a retry switches setups instead of repeating one.
BACKENDS = ["auto", "duckduckgo,brave,yahoo,mojeek,startpage", "auto"]


def search_web(query: str, max_results: int = 4, pause: float = 1.0) -> list[dict]:
    """Return results as {"title", "url", "text"}, with text cut to 400 characters.

    The search is free and unkeyed, and sometimes finds nothing for a query that works a
    moment later. An empty or failed try is repeated with the next setup in BACKENDS, after
    a pause that doubles each time (pause, then 2 x pause). If the last try raises, the
    error is passed on; if it is only empty, the result is an empty list.
    """
    results = []
    for attempt, backend in enumerate(BACKENDS):
        last_try = attempt == len(BACKENDS) - 1
        try:
            found = DDGS().text(query, max_results=max_results, backend=backend) or []
            # Sometimes a result has a relative redirect link ("/go/v1/..."), which can't be cited.
            results = [r for r in found if str(r.get("href", "")).startswith(("http://", "https://"))]
        except Exception:
            if last_try:
                raise
            results = []
        if results:
            break
        if not last_try:
            time.sleep(pause * 2 ** attempt)
    return [
        {
            "title": item.get("title", "Untitled"),
            "url": item.get("href", ""),
            "text": (item.get("body") or "")[:400],
        }
        for item in results
    ]
