"""Tests for the citation numbering shown in the UI.

Run from the project root:  python -m pytest
"""
from src.formatting import number_citations, reference_markdown, web_titles

H = "https://www.hollywoodreporter.com/movies/movie-news/avengers-doomsday-reviews-roundup-1236777316/"
EW = "https://ew.com/avengers-doomsday-review-roundup-12383517"
TITLES = {H: "Review Roundup: What Critics Are Saying", EW: "Reviews praise Robert Downey Jr."}


def test_urls_become_numbers_in_order_of_first_use():
    text, refs = number_citations(f"A [{H}]. B [{EW}]. C [{EW}]. D [{H}].", TITLES)
    assert text == "A [1]. B [2]. C [2]. D [1]."
    assert [r["number"] for r in refs] == [1, 2]
    assert refs[0]["label"] == "Review Roundup: What Critics Are Saying"
    assert refs[0]["url"] == H and refs[0]["domain"] == "hollywoodreporter.com"


def test_a_group_with_several_citations_keeps_them_together():
    text, refs = number_citations(f"Praised [{EW}, {H}] and again [{H}].", TITLES)
    assert text == "Praised [1, 2] and again [2]."
    assert [r["url"] for r in refs] == [EW, H]


def test_document_citations_are_numbered_without_a_link():
    answer = 'The router decides [Hands-On AI Project_ Multi-Agent Research Assistant.pdf, p. 1] and [other.pdf, p. 12].'
    text, refs = number_citations(answer)
    assert text == "The router decides [1] and [2]."
    assert refs[0]["label"] == "Hands-On AI Project_ Multi-Agent Research Assistant.pdf, p. 1"
    assert refs[0]["url"] is None
    assert reference_markdown(refs[1]) == "2. other.pdf, p. 12"


def test_csv_citations_are_numbered_with_their_place():
    text, refs = number_citations("A [sales.csv, rows 2-19]. B [sales.csv, summary, a.pdf, p. 1]. C [Data.CSV, row 5].")
    assert text == "A [1]. B [2, 3]. C [4]."
    assert [r["label"] for r in refs] == ["sales.csv, rows 2-19", "sales.csv, summary", "a.pdf, p. 1", "Data.CSV, row 5"]


def test_documents_and_web_share_one_numbering():
    text, refs = number_citations(f"X [a.pdf, p. 2] Y [{EW}] Z [a.pdf, p. 2].", TITLES)
    assert text == "X [1] Y [2] Z [1]."
    assert len(refs) == 2


def test_other_brackets_and_plain_text_are_left_alone():
    answer = "Use [this] and [1] and a list [a, b]. No citations here."
    assert number_citations(answer, TITLES) == (answer, [])


def test_an_address_the_search_never_returned_is_not_linked():
    text, refs = number_citations("Claim [https://evil.example/login].", TITLES)
    assert text == "Claim [1]."
    assert refs[0]["url"] is None and refs[0]["label"] == "evil.example (not in the search results)"
    assert "www." not in number_citations("[https://www.evil.example/x]", TITLES)[1][0]["label"]
    assert "](" not in reference_markdown(refs[0])


def test_reference_line_links_the_title_and_escapes_markup():
    ref = {"number": 3, "label": "A *bold* [title]\nwith <b>tags</b>", "url": "https://x.org/a(b)", "domain": "x.org"}
    line = reference_markdown(ref)
    assert line.startswith("3. [A \\*bold\\* \\[title\\] with \\<b\\>tags\\</b\\>](https://x.org/a%28b%29)")
    assert line.endswith(" · x.org")


def test_web_titles_reads_the_trace_and_ignores_failed_searches():
    trace = [
        {"node": "web", "output": [{"title": "T1", "url": "https://a.org", "text": "x"}]},
        {"node": "web", "output": []},
        {"node": "rag", "output": [{"text": "chunk"}]},
        {"node": "answer", "output": "text"},
    ]
    assert web_titles(trace) == {"https://a.org": "T1"}
