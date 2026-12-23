"""The document index (PDFs and CSVs): build it, load it, add to it and search it (FAISS)."""
import csv
import math
import re
import io
from collections import Counter
from pathlib import Path
from typing import Sequence
from pypdf import PdfReader

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import INDEX_DIR, PDF_FILES
from src.llm import get_embeddings

CHUNK_SIZE = 800  # characters
MAX_INDEXED = 100_000  # more chunks than the index will ever hold
MAX_EXTRA = 3  # extra CSV chunks of each kind added to a search
MAX_UPLOAD_MB = 10
MAX_PAGES = 200
MAX_ROWS = 1000
MAX_COLUMNS = 50
MAX_CELL_CHARS = 200
MAX_LISTED_CHARS = 300  # longer lists of values are only counted in the summary

def safe_filename(name: str) -> str:
    """A file name that is safe to put in a prompt: no quotes, tags or line breaks.

    File names end up in the router's system prompt and in <document source="...">,
    so an uploaded file's name is untrusted text.
    """
    return re.sub(r"[^\w .&()-]", "", name).strip()[:80] or "file"

BUILT_IN_NAMES = [safe_filename(path.name) for path in PDF_FILES]
DOCUMENT_NAMES = list(BUILT_IN_NAMES)  # what the router is told about: built-in PDFs, then uploads


def forget_upload_names() -> None:
    """List only the built-in PDFs again. The caller must also drop the index holding the uploads.

    The list is changed in place, because the router and the UI hold on to this same list.
    """
    DOCUMENT_NAMES[:] = BUILT_IN_NAMES


def _number(text: str) -> float | None:
    """The cell as a number, or None. "nan" and "inf" don't count as numbers."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _short(x: float) -> str:
    """A number without float noise: 0.30000000000000004 -> 0.3, 1200.0 -> 1200."""
    return f"{x:.15g}"


def _group_rows(source: str, rows: list[tuple[int, str]]) -> list[Document]:
    """Pack whole rows into chunks of up to CHUNK_SIZE characters.

    Every chunk costs one embedding, and Gemini's free tier allows 100 a minute, so one
    chunk per row would fail on a 100-row file. A row longer than CHUNK_SIZE gets a
    chunk of its own.
    """
    groups: list[list[tuple[int, str]]] = []
    size = 0
    for number, text in rows:
        line = f"row {number}: {text}"
        if not groups or size + len(line) + 1 > CHUNK_SIZE:  # +1 for the line break
            groups.append([])
            size = 0
        groups[-1].append((number, line))
        size += len(line) + 1
    docs = []
    for group in groups:
        first, last = group[0][0], group[-1][0]
        docs.append(Document(
            page_content="\n".join(line for _, line in group),
            metadata={"source": source, "rows": str(first) if first == last else f"{first}-{last}"},
        ))
    return docs


def csv_to_documents(name: str, data: bytes) -> list[Document]:
    """Turn an uploaded CSV into one summary chunk plus chunks of several rows.

    A row becomes "row 2: column: value; column: value", so its text makes sense without
    the header. Rows are numbered like a spreadsheet: the header is row 1, the first
    data row is row 2. The summary (columns, row count, and totals the app works out
    itself) lets the model answer "how many" and "what is the total" questions,
    which a handful of retrieved rows cannot.
    Raises ValueError, with a message fit to show the user, if the file can't be used.
    """
    source = safe_filename(name)
    try:
        text = data.decode("utf-8-sig")  # -sig drops the marker Excel puts at the start
    except UnicodeDecodeError:
        raise ValueError("the CSV is not UTF-8 text (in Excel: Save As, CSV UTF-8)") from None
    try:
        records = list(csv.reader(io.StringIO(text)))
    except csv.Error as e:
        raise ValueError(f"could not read the CSV: {e}") from e

    if not records or not any(cell.strip() for cell in records[0]):
        raise ValueError("the CSV has no header row")
    header = [" ".join(cell.split())[:MAX_CELL_CHARS] or f"column {i}"
              for i, cell in enumerate(records[0], 1)]
    if max(len(record) for record in records) > MAX_COLUMNS:
        raise ValueError(f"the CSV has more than {MAX_COLUMNS} columns")
    if len(records) - 1 > MAX_ROWS:
        raise ValueError(f"the CSV has more than {MAX_ROWS} rows")

    rows: list[tuple[int, str]] = []
    # One list per column, by position: two columns can have the same name.
    columns: list[list[str]] = [[] for _ in header]
    for number, record in enumerate(records[1:], 2):
        cells = [" ".join(cell.split())[:MAX_CELL_CHARS] for cell in record]
        if not any(cells):
            continue  # a blank line still uses up its row number, as in a spreadsheet
        names = header + [f"column {i}" for i in range(len(header) + 1, len(cells) + 1)]
        pairs = [(column, cell) for column, cell in zip(names, cells) if cell]
        rows.append((number, "; ".join(f"{column}: {cell}" for column, cell in pairs)))
        for values, cell in zip(columns, cells):
            if cell:
                values.append(cell)
    if not rows:
        raise ValueError("the CSV has a header but no rows")

    lines = [f"Summary of the whole table {source}: {len(rows)} rows and {len(header)} columns: {', '.join(header)}."]
    for column, cells in zip(header, columns):
        numbers = [_number(cell) for cell in cells]
        if cells and None not in numbers:
            total = sum(numbers)
            lines.append(f"{column}: numbers in {len(numbers)} rows. Total {column}: {_short(total)}. "
                         f"Average {column}: {_short(total / len(numbers))}. "
                         f"Lowest {column}: {_short(min(numbers))}. Highest {column}: {_short(max(numbers))}.")
        elif cells:
            distinct = sorted(set(cells))
            listed = ", ".join(distinct)
            if len(listed) > MAX_LISTED_CHARS:
                listed = f"{len(distinct)} different values"
            lines.append(f"{column}: text in {len(cells)} rows; values: {listed}.")
    summary = Document(page_content="\n".join(lines), metadata={"source": source, "summary": True})
    return [summary] + _group_rows(source, rows)


def make_splitter(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = 120) -> RecursiveCharacterTextSplitter:
    """One place for the chunking settings, used for the base PDFs and for uploads."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

def _add_to_index(index: FAISS, source: str, docs: list[Document]) -> int:
    """Split, embed and add the documents, then list the file name for the router.

    The name goes last: if embedding fails, the router must not think the file is there.
    """
    chunks = make_splitter().split_documents(docs)
    index.add_documents(chunks)
    if source not in DOCUMENT_NAMES:
        DOCUMENT_NAMES.append(source)
    return len(chunks)


def add_pdf(index: FAISS, name: str, data: bytes) -> int:
    """Add an uploaded PDF to the live index and return how many chunks were added.

    Raises ValueError, with a message fit to show the user, if the file can't be used.
    Nothing is added to the index or to DOCUMENT_NAMES in that case.
    """

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"the file is larger than {MAX_UPLOAD_MB} MB")
    source = safe_filename(name)
    try:
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PAGES:
            raise ValueError(f"the file has more than {MAX_PAGES} pages")
        pages = [
            Document(page_content=page.extract_text() or "", metadata={"source": source, "page": number})
            for number, page in enumerate(reader.pages, 1)  # citations count pages from 1
        ]
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"could not read the PDF: {e}") from e

    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError("no text found in the PDF (a scanned PDF would need OCR)")
    
    return _add_to_index(index, source, pages)


def add_csv(index: FAISS, name: str, data: bytes) -> int:
    """Add an uploaded CSV to the live index and return how many chunks were added.

    Raises ValueError, with a message fit to show the user, if the file can't be used.
    Nothing is added to the index or to DOCUMENT_NAMES in that case.
    """
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"the file is larger than {MAX_UPLOAD_MB} MB")
    return _add_to_index(index, safe_filename(name), csv_to_documents(name, data))


def build_index(
    pdf_paths: Sequence[Path] = PDF_FILES,
    index_dir: Path = INDEX_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = 120,
) -> FAISS:
    """Read the PDFs, split them into chunks, embed them and save the index."""
    pages: list[Document] = []
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found at: {pdf_path}")
        for page in PyPDFLoader(str(pdf_path)).load():
            # PyPDFLoader counts pages from 0; citations count from 1.
            page.metadata["source"] = safe_filename(pdf_path.name)
            page.metadata["page"] = page.metadata.get("page", 0) + 1
            pages.append(page)

    splitter = make_splitter(chunk_size, chunk_overlap)
    index = FAISS.from_documents(splitter.split_documents(pages), embedding=get_embeddings())
    index_dir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(index_dir))
    return index


def load_or_build_index(index_dir: Path = INDEX_DIR) -> FAISS:
    """Load the saved index, or build it on first run.

    Delete the index folder after changing the PDFs or the embedding model.
    """
    if (index_dir / "index.faiss").exists():
        # The index is a pickle file: only load one this project built itself.
        return FAISS.load_local(str(index_dir), get_embeddings(), allow_dangerous_deserialization=True)
    return build_index(index_dir=index_dir)


def _location(metadata: dict) -> str:
    """Where a chunk sits in its file, written the way it is cited: "p. 3", "rows 2-5" or "summary"."""
    if "page" in metadata:
        return f"p. {metadata['page']}"
    if "rows" in metadata:
        return f"rows {metadata['rows']}" if "-" in metadata["rows"] else f"row {metadata['rows']}"
    return "summary" if metadata.get("summary") else "?"


def _words(text: str) -> set[str]:
    """The words and numbers in a text, in lower case. "1,200" counts as 1200."""
    return set(re.findall(r"\w+", re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())))


def _word_scores(query: str, docs: list[Document]) -> list[float]:
    """How well each chunk matches the words of the query. The rarer a word, the more it counts.

    A word found in every chunk (a column name, say) scores 0. A word found in only one,
    such as an order number or a surname, scores highest.
    """
    wanted = _words(query)
    matches = [wanted & _words(doc.page_content) for doc in docs]
    counts = Counter(word for match in matches for word in match)
    return [sum(math.log(len(docs) / counts[word]) for word in match) for match in matches]


def search_documents(index: FAISS, query: str, k: int = 6) -> list[dict]:
    """Return the best chunks as {"text", "source", "location"}.

    The k closest in meaning come first. That is enough for a PDF, but not for a CSV: its
    chunks all look alike, so a single row is hard to find, and its summary often ranks
    last. So for each CSV that is among those k, or named in the query, add:
    - up to MAX_EXTRA row chunks that share an uncommon word or number with the query
    - its summary, which holds the totals
    """
    # Every chunk, closest first. This is one embedding call whatever the number asked for.
    ranked = index.similarity_search(query, MAX_INDEXED)
    found = ranked[:k]

    def is_csv(doc: Document) -> bool:
        return "rows" in doc.metadata or "summary" in doc.metadata

    tables = {doc.metadata["source"] for doc in ranked
              if is_csv(doc) and (doc in found or doc.metadata["source"].lower() in query.lower())}
    for kind in ("rows", "summary"):
        docs = [doc for doc in ranked if kind in doc.metadata and doc.metadata["source"] in tables]
        scored = sorted(zip(_word_scores(query, docs), docs), key=lambda pair: -pair[0])
        if kind == "rows":
            scored = [(score, doc) for score, doc in scored if score > 0]
        found += [doc for _, doc in scored[:MAX_EXTRA] if doc not in found]

    return [
        {
            "text": doc.page_content.strip(),
            "source": doc.metadata.get("source", "unknown.pdf"),
            "location": _location(doc.metadata),
        }
        for doc in found
    ]
