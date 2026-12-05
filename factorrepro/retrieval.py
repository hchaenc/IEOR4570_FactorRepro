"""Read PDF page by page and locate method sections (main text and appendix).

Owner: B. Filesystem RAG: each paper is stored as one text file per page under a paper folder, a small
BM25 index over pages answers `search`, and `read_page` returns the exact page text. No vector database.

    doc = ingest_pdf(Path("papers/ff1993.pdf"))      # -> PaperDocument, cached by file hash
    hits = doc.search("winners losers prior returns skip month")
    text = doc.read_page(7)
    verify_quote(doc, 7, "returns from t-12 to t-2")  # True only if the quote is on that page
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLED_PAPERS = REPO / "papers"
# Cloud Run: only /tmp is writable and it is not permanent. Override with FACTORREPRO_WORKDIR.
WORKDIR = Path(os.environ.get("FACTORREPRO_WORKDIR", Path(tempfile.gettempdir()) / "factorrepro"))

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 60
MIN_CHARS_PER_PAGE = 200      # below this on average the PDF is probably scanned
MIN_LETTER_SHARE = 0.5        # share of letters among non-space characters

# Query terms that usually sit next to a construction description, per factor family.
FAMILY_QUERIES: dict[str, list[str]] = {
    "value": ["book-to-market HML high minus low value growth portfolios", "BE/ME breakpoints June",
              "accounting data Compustat book equity fiscal year"],
    "momentum": ["winners losers prior returns momentum", "past returns t-12 t-2 skip month holding period"],
    "profitability": ["operating profitability robust weak RMW",
                      "accounting data Compustat fiscal year revenues expenses book equity"],
    "investment": ["investment conservative aggressive CMA asset growth",
                   "accounting data Compustat total assets fiscal year"],
    "size": ["size small big market equity SMB breakpoints"],
    "short_term_reversal": ["short-term reversal prior month return"],
    "long_term_reversal": ["long-term reversal returns t-60 t-13"],
}
# Asked for every paper. Accounting-data terms are per family above (they only help accounting sorts), and
# the appendix query is added only when the paper has an appendix (seed_queries(has_appendix=True)).
GENERIC_QUERIES = [
    "portfolios formed sorted breakpoints NYSE",
    "value-weighted equal-weighted returns monthly",
    "sample period data CRSP",
]
APPENDIX_QUERY = "appendix construction of factors"


class PaperReadError(ValueError):
    """The PDF cannot be used: too large, too many pages, encrypted, or no extractable text."""


# ---------------------------------------------------------------- text utilities

_WORD = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)*")
_STOP = set("""a an the of and or to in on for by with from at as is are was were be been this that these those
it its we our their they which who whom than then there here into over under each all any not no""".split())


def normalize(text: str) -> str:
    """Lowercase, unify ligatures/dashes/quotes and collapse whitespace, so quotes survive PDF quirks."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("−", "-").replace("–", "-").replace("—", "-").replace("­", "")
    t = t.replace("×", "x")  # "2×3" and "2x3" are the same grid
    t = t.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"-\s*\n\s*", "", t)  # words hyphenated across a line break
    return re.sub(r"\s+", " ", t).strip().lower()


def tokenize(text: str) -> list[str]:
    toks = []
    for w in _WORD.findall(normalize(text)):
        if w in _STOP or len(w) == 1 and not w.isdigit():
            continue
        toks.append(w)
        if "-" in w or "/" in w:  # "book-to-market" also matches "book", "market"
            toks.extend(p for p in re.split(r"[-/]", w) if p and p not in _STOP)
    return toks


# ---------------------------------------------------------------- the document

@dataclass
class SearchHit:
    page: int
    score: float
    snippet: str
    is_appendix: bool

    def to_dict(self) -> dict:
        return {"page": self.page, "score": round(self.score, 3), "snippet": self.snippet,
                "is_appendix": self.is_appendix}


@dataclass
class PaperDocument:
    paper_id: str          # sha256 prefix of the PDF bytes
    title: str
    source_name: str       # original file name
    pages: list[str]       # pages[0] is page 1
    folder: Path | None = None
    appendix_start: int | None = None  # first page that looks like an appendix, if any
    _df: Counter = field(default_factory=Counter, repr=False)
    _tfs: list[Counter] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._tfs = [Counter(tokenize(p)) for p in self.pages]
        self._df = Counter(t for tf in self._tfs for t in tf)
        if self.appendix_start is None:
            self.appendix_start = _find_appendix(self.pages)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def read_page(self, page: int) -> str:
        if not 1 <= page <= self.n_pages:
            raise PaperReadError(f"page {page} out of range 1..{self.n_pages}")
        return self.pages[page - 1]

    def is_appendix(self, page: int) -> bool:
        return self.appendix_start is not None and page >= self.appendix_start

    def search(self, query: str, k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[SearchHit]:
        """BM25 over pages. Returns at most k pages with a positive score, best first."""
        q = tokenize(query)
        if not q or not self.pages:
            return []
        n = len(self.pages)
        avgdl = sum(sum(tf.values()) for tf in self._tfs) / n or 1.0
        scores = []
        for i, tf in enumerate(self._tfs):
            dl = sum(tf.values()) or 1
            s = 0.0
            for t in set(q):
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
            if s > 0:
                scores.append((s, i + 1))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [SearchHit(p, s, _snippet(self.pages[p - 1], q), self.is_appendix(p)) for s, p in scores[:k]]

    def to_meta(self) -> dict:
        return {"paper_id": self.paper_id, "title": self.title, "source_name": self.source_name,
                "n_pages": self.n_pages, "appendix_start": self.appendix_start}


def _find_appendix(pages: list[str]) -> int | None:
    pat = re.compile(r"(^|\n)\s*(appendix|online appendix|internet appendix)\b", re.I)
    for i, p in enumerate(pages):
        if i >= 1 and pat.search(p[:400]):
            return i + 1
    return None


def _snippet(page_text: str, q_tokens: list[str], width: int = 320) -> str:
    text = re.sub(r"\s+", " ", page_text).strip()
    low = text.lower()
    best, best_n = 0, -1
    for start in range(0, max(1, len(text) - width), 80):
        window = low[start:start + width]
        n = sum(window.count(t) for t in set(q_tokens))
        if n > best_n:
            best, best_n = start, n
    s = text[best:best + width]
    return ("..." if best > 0 else "") + s + ("..." if best + width < len(text) else "")


# ---------------------------------------------------------------- evidence checks

def verify_quote(doc: PaperDocument, page: int, quote: str, min_ratio: float = 0.85) -> bool:
    """True if `quote` appears on `page` (after normalising whitespace, ligatures, hyphenation).

    Short paraphrase drift is tolerated: if the exact string is absent, at least `min_ratio` of the quote's
    word 4-grams must appear in order-independent form on the page. Pages outside the document fail."""
    if not 1 <= page <= doc.n_pages:
        return False
    q, p = normalize(quote).strip(" .\"'"), normalize(doc.pages[page - 1])
    if not q:
        return False
    if q in p:
        return True
    # PDFs typeset with italic/math fonts often lose the spaces around those words ("twoSizegroups",
    # "the2×3sorts"), while the model quotes them with spaces. Same characters in the same order still count.
    q_tight, p_tight = q.replace(" ", ""), p.replace(" ", "")
    if len(q_tight) >= 20 and q_tight in p_tight:
        return True
    qw, pw = q.split(), p.split()
    if len(qw) < 6:
        return False
    grams = [" ".join(qw[i:i + 4]) for i in range(len(qw) - 3)]
    pgrams = {" ".join(pw[i:i + 4]) for i in range(len(pw) - 3)}
    if sum(g in pgrams for g in grams) / len(grams) >= min_ratio:
        return True
    return _fuzzy_on_page(qw, pw)


_DIGITS = re.compile(r"\d+")


def _fuzzy_on_page(qw: list[str], pw: list[str], min_ratio: float = 0.9) -> bool:
    """OCR'd scans garble letters ("tbat", "Unirrrsit.v"). Accept a window of the page that matches the quote
    at >= min_ratio character similarity, but only if every number in the quote appears identically:
    "t-12 to t-2" must never match a page saying "t-6 to t-1"."""
    from difflib import SequenceMatcher

    q = " ".join(qw)
    q_digits = sorted(_DIGITS.findall(q))
    n = len(qw)
    for width in (n - 1, n, n + 1):
        if width < 1:
            continue
        for i in range(0, max(1, len(pw) - width + 1)):
            window = " ".join(pw[i:i + width])
            sm = SequenceMatcher(None, q, window, autojunk=False)
            if sm.real_quick_ratio() < min_ratio or sm.quick_ratio() < min_ratio:
                continue
            if sm.ratio() >= min_ratio and sorted(_DIGITS.findall(window)) == q_digits:
                return True
    return False


# ---------------------------------------------------------------- ingest

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Bump when page-text extraction changes, so papers cached with the old text are read again.
TEXT_VERSION = 2

# Some publisher PDFs (e.g. Elsevier's JFE) set math symbols in a font without a Unicode map. pypdf then
# emits glyph names or Latin-1 stand-ins: "2/C23" for 2×3, "/C00.09" for −0.09, "t¼/C05.18" for t=−5.18,
# "EðYtþτÞ" for E(Yt+τ). fontTools does not help: the font itself carries no mapping.
_GLYPH_SIGNATURE = re.compile(r"/C[02]")
_MATH_GLYPHS = [("/C0", "−"), ("/C2", "×"), ("¼", "="), ("þ", "+"), ("ð", "("), ("Þ", ")")]


def repair_math_glyphs(pages: list[str]) -> list[str]:
    """Map the unmapped math glyphs back, only in documents that show the glyph-name pattern."""
    if not any(_GLYPH_SIGNATURE.search(p) for p in pages):
        return pages
    out = []
    for p in pages:
        for bad, good in _MATH_GLYPHS:
            p = p.replace(bad, good)
        out.append(p)
    return out


def extract_pages(data: bytes) -> list[str]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError as _PdfErr
    import io

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as e:  # noqa: BLE001
                raise PaperReadError("PDF is password-protected") from e
        n = len(reader.pages)
        if n > MAX_PAGES:
            raise PaperReadError(f"PDF has {n} pages; the limit is {MAX_PAGES}. Upload the relevant section.")
        return repair_math_glyphs([(pg.extract_text() or "") for pg in reader.pages])
    except PaperReadError:
        raise
    except (_PdfErr, ValueError, KeyError, OSError) as e:
        raise PaperReadError(f"not a readable PDF: {e}") from e


def check_text_quality(pages: list[str]) -> None:
    """Raise PaperReadError when the text layer is missing or garbled (scanned PDF, broken fonts)."""
    if not pages:
        raise PaperReadError("PDF has no pages")
    joined = "".join(pages)
    avg = len(joined.strip()) / len(pages)
    if avg < MIN_CHARS_PER_PAGE:
        raise PaperReadError(
            f"only {avg:.0f} characters of text per page; this looks like a scanned PDF. "
            "OCR is not supported: upload a text-based version (e.g. the author's working paper).")
    visible = [c for c in joined if not c.isspace()]
    letters = sum(c.isalpha() for c in visible)
    if visible and letters / len(visible) < MIN_LETTER_SHARE:
        raise PaperReadError("extracted text is mostly symbols; the PDF's fonts may not map to text")


# Footnote markers that PDF text extraction glues onto a title ("A five-factor asset pricing model$", "Title*†").
_TITLE_MARKS = re.compile(r"[\s$*†‡§¶#¹²³⁴⁵⁶⁷⁸⁹⁰,;:]+$")


def clean_title(title: str) -> str:
    return _TITLE_MARKS.sub("", title.strip()) or title.strip()


def _guess_title(pages: list[str], fallback: str) -> str:
    for line in pages[0].splitlines():
        s = line.strip()
        if 15 <= len(s) <= 200 and sum(c.isalpha() for c in s) > 0.6 * len(s):
            return clean_title(s)
    return fallback


def ingest_pdf_bytes(data: bytes, source_name: str, workdir: Path | None = None) -> PaperDocument:
    """Validate, extract and store a PDF. Cached by content hash: re-uploading is free."""
    if len(data) > MAX_PDF_BYTES:
        raise PaperReadError(f"PDF is {len(data) / 1e6:.1f} MB; the limit is {MAX_PDF_BYTES // (1024 * 1024)} MB")
    if not data.startswith(b"%PDF"):
        raise PaperReadError("file is not a PDF")
    paper_id = _sha(data)[:16]
    folder = Path(workdir or WORKDIR) / "papers" / paper_id
    cached = load_paper(paper_id, workdir)
    if cached is not None:
        return cached
    pages = extract_pages(data)
    check_text_quality(pages)
    doc = PaperDocument(paper_id, _guess_title(pages, Path(source_name).stem), source_name, pages, folder)
    _save(doc)
    return doc


def ingest_pdf(path: Path, workdir: Path | None = None) -> PaperDocument:
    path = Path(path)
    return ingest_pdf_bytes(path.read_bytes(), path.name, workdir)


def _save(doc: PaperDocument) -> None:
    assert doc.folder is not None
    pages_dir = doc.folder / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(doc.pages, start=1):
        (pages_dir / f"{i:03d}.txt").write_text(text, encoding="utf-8")
    meta = {**doc.to_meta(), "text_version": TEXT_VERSION}
    (doc.folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_paper(paper_id: str, workdir: Path | None = None) -> PaperDocument | None:
    if not re.fullmatch(r"[0-9a-f]{16}", paper_id or ""):
        return None
    folder = Path(workdir or WORKDIR) / "papers" / paper_id
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("text_version") != TEXT_VERSION:
        return None  # cached with an older text extraction: read the PDF again
    pages = [(folder / "pages" / f"{i:03d}.txt").read_text(encoding="utf-8")
             for i in range(1, meta["n_pages"] + 1)]
    return PaperDocument(meta["paper_id"], clean_title(meta["title"]), meta["source_name"], pages, folder,
                         meta.get("appendix_start"))


def list_bundled_papers() -> list[Path]:
    """PDFs shipped in the repo's papers/ folder (demo and eval papers)."""
    return sorted(BUNDLED_PAPERS.glob("*.pdf")) if BUNDLED_PAPERS.exists() else []


# ---------------------------------------------------------------- seed retrieval for the extractor

# keywords that name a factor family in the user's goal (lower-case substrings)
GOAL_KEYWORDS: dict[str, list[str]] = {
    "value": ["value", "hml", "book-to-market", "book to market"],
    "momentum": ["momentum", "winner", "loser", "umd", "wml", "mom"],
    "profitability": ["profitab", "rmw"],
    "investment": ["investment", "cma", "asset growth"],
    "size": ["size", "smb"],
    "short_term_reversal": ["short-term reversal", "short term reversal", "st_rev", "st-rev"],
    "long_term_reversal": ["long-term reversal", "long term reversal", "lt_rev", "lt-rev"],
}


def goal_families(goal: str) -> list[str]:
    """Factor families the user's goal names (by keyword)."""
    g = normalize(goal)
    return [f for f, kws in GOAL_KEYWORDS.items() if any(k in g for k in kws)]


def seed_queries(goal: str, family_hint: str | None = None, has_appendix: bool = False) -> list[str]:
    """Initial queries: the user's own goal first, then family terms if the goal names a family."""
    qs = [goal]
    families = [family_hint] if family_hint else goal_families(goal)
    for f in families:
        qs.extend(FAMILY_QUERIES.get(f, []))
    qs.extend(GENERIC_QUERIES)
    if has_appendix:
        qs.append(APPENDIX_QUERY)
    return qs


def gather_context(doc: PaperDocument, queries: list[str], max_pages: int = 6,
                   per_query: int = 3) -> tuple[list[int], list[dict]]:
    """Run queries, rank pages by summed reciprocal rank, keep the best `max_pages`.
    Returns (pages in reading order, search log)."""
    score: Counter = Counter()
    log = []
    for q in queries:
        hits = doc.search(q, k=per_query)
        log.append({"query": q, "hits": [h.page for h in hits]})
        for rank, h in enumerate(hits):
            score[h.page] += 1.0 / (rank + 1)
    pages = [p for p, _ in score.most_common(max_pages)]
    return sorted(pages), log
