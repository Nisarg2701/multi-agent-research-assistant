from ddgs import DDGS

def search_web(query, max_results=4) -> list[dict]:
    results = DDGS().text(query, max_results=max_results) or []
    formatted = []
    for item in results:
        formatted.append({
            "title": item.get("title", "Untitled"),
            "url": item.get("href", ""),
            "text": (item.get("body") or "")[:400],
        })
    return formatted