"""Display helpers, kept free of Streamlit so they can be tested.

The model cites inline with the full web address or file name, for example
[https://a.org/long/path], [report.pdf, p. 3] or [sales.csv, rows 2-5]. That is exact but hard to read, so
number_citations swaps each citation for a number and returns the references to show
under the answer. The stored answer is not changed: only what is displayed.
"""
import re
from urllib.parse import urlparse

_GROUP = re.compile(r"\[([^\[\]]+)\]")
# One citation inside a bracket group: a web address, or a file name and a place in it:
# "file.pdf, p. 3", "file.csv, rows 2-5", "file.csv, row 5" or "file.csv, summary".
_CITE = re.compile(
    r"(https?://[^\s\],;]+)"
    r"|([^\[\],;]+?\.(?:pdf|csv)),\s*(p\.\s*\d+|rows?\s*\d+(?:-\d+)?|summary)",
    re.IGNORECASE,
)


def web_titles(trace: list[dict]) -> dict[str, str]:
    """url -> page title, for every web result in one answer's trace."""
    titles = {}
    for entry in trace:
        if entry["node"] == "web" and isinstance(entry["output"], list):
            for result in entry["output"]:
                titles[result["url"]] = result["title"]
    return titles


def number_citations(answer: str, titles: dict[str, str] | None = None) -> tuple[str, list[dict]]:
    """Replace each [citation group] with numbers, in order of first use.

    "[https://a.org/x, report.pdf, p. 3]" becomes "[1, 2]". Returns the new text and one
    reference per number: {"number", "label", "url", "domain"}. A bracket that holds no
    citation is left alone. A reference only gets a url (a link) if that address really
    came back from the search, so a made-up address is shown as plain text.
    """
    titles = titles or {}
    numbers: dict[str, int] = {}
    refs: list[dict] = []

    def number_for(key: str, label: str, url: str | None) -> int:
        if key not in numbers:
            numbers[key] = len(refs) + 1
            domain = urlparse(url).netloc.removeprefix("www.") if url else ""
            refs.append({"number": numbers[key], "label": label, "url": url, "domain": domain})
        return numbers[key]

    def replace(match: re.Match) -> str:
        cites = list(_CITE.finditer(match.group(1)))
        if not cites:
            return match.group(0)
        used: list[int] = []
        for cite in cites:
            if cite.group(1):
                address = cite.group(1)
                known = address in titles
                # An address the search never returned is shown as plain text, without "www."
                # (Streamlit turns a bare www. name into a link).
                domain = urlparse(address).netloc.removeprefix("www.") or address
                label = titles[address] if known else f"{domain} (not in the search results)"
                n = number_for(address, label, address if known else None)
            else:
                label = f"{cite.group(2).strip()}, {cite.group(3)}"
                n = number_for(label, label, None)
            if n not in used:
                used.append(n)
        return "[" + ", ".join(map(str, used)) + "]"

    return _GROUP.sub(replace, answer), refs


def reference_markdown(ref: dict) -> str:
    """One numbered line for the list under the answer, with the label made safe for markdown.

    Page titles come from the web, so they are untrusted text: markup characters are escaped.
    """
    label = re.sub(r"\s+", " ", ref["label"]).strip()
    label = re.sub(r"([\\`*_{}\[\]<>#|~$])", r"\\\1", label)
    if ref["url"]:
        address = ref["url"].replace(" ", "%20").replace("(", "%28").replace(")", "%29")
        line = f"{ref['number']}. [{label}]({address})"
        return line + (f" · {ref['domain']}" if ref["domain"] else "")
    return f"{ref['number']}. {label}"
