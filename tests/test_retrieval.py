"""Owner: B. PDF reading, page numbers, BM25 search and quote checks on a synthetic test paper.

tests/fixtures/synthetic_paper.pdf: 6 pages of invented text. Page 3 = data, page 4 = results (HML formula),
page 5 = "Appendix A" with the momentum construction. blank_scan.pdf: 3 pages with no text layer.
"""

import pytest

from factorrepro import retrieval
from factorrepro.retrieval import PaperReadError

from .conftest import FIX


def test_pages_are_numbered_like_the_pdf(paper):
    assert paper.n_pages == 6
    assert paper.read_page(3).startswith("2. Data")
    assert "Appendix A" in paper.read_page(5)
    assert paper.appendix_start == 5
    with pytest.raises(PaperReadError):
        paper.read_page(7)
    with pytest.raises(PaperReadError):
        paper.read_page(0)


def test_search_finds_method_in_appendix(paper):
    hits = paper.search("winners losers prior returns t-12 t-2")
    assert hits[0].page == 5 and hits[0].is_appendix
    assert "t-12" in hits[0].snippet


def test_search_finds_value_definition_in_main_text(paper):
    hits = paper.search("HML book-to-market small value big growth")
    assert hits[0].page == 4 and not hits[0].is_appendix


def test_search_without_matches_returns_nothing(paper):
    assert paper.search("cryptocurrency blockchain") == []
    assert paper.search("") == []


def test_verify_quote_requires_the_right_page(paper):
    q = "prior returns from month t-12 to t-2"
    assert retrieval.verify_quote(paper, 5, q)
    assert not retrieval.verify_quote(paper, 4, q)        # real text, wrong page
    assert not retrieval.verify_quote(paper, 99, q)       # page does not exist
    assert not retrieval.verify_quote(paper, 5, "prior returns from month t-6 to t-1")  # altered numbers


def test_verify_quote_tolerates_line_breaks_and_case(paper):
    assert retrieval.verify_quote(paper, 5, "PORTFOLIO RETURNS ARE\nVALUE-WEIGHTED")


def test_seed_retrieval_includes_appendix_for_momentum_goal(paper):
    pages, log = retrieval.gather_context(paper, retrieval.seed_queries("Rebuild the momentum factor"))
    assert 5 in pages and log[0]["query"] == "Rebuild the momentum factor"


def test_scanned_pdf_is_rejected_with_reason(workdir):
    with pytest.raises(PaperReadError, match="scanned"):
        retrieval.ingest_pdf(FIX / "blank_scan.pdf")


def test_non_pdf_and_oversized_files_are_rejected(workdir):
    with pytest.raises(PaperReadError, match="not a PDF"):
        retrieval.ingest_pdf_bytes(b"hello", "x.pdf")
    with pytest.raises(PaperReadError, match="limit"):
        retrieval.ingest_pdf_bytes(b"%PDF" + b"0" * retrieval.MAX_PDF_BYTES, "big.pdf")


def test_too_many_pages_is_rejected(workdir, monkeypatch):
    monkeypatch.setattr(retrieval, "MAX_PAGES", 3)
    with pytest.raises(PaperReadError, match="limit is 3"):
        retrieval.ingest_pdf(FIX / "synthetic_paper.pdf")


def test_pages_are_stored_and_reloaded(paper, workdir):
    assert (workdir / "papers" / paper.paper_id / "pages" / "005.txt").exists()
    again = retrieval.load_paper(paper.paper_id)
    assert again.pages == paper.pages and again.appendix_start == 5
    assert retrieval.load_paper("../../etc") is None
    assert retrieval.load_paper("0" * 16) is None


def test_verify_quote_tolerates_ocr_typos_but_not_changed_numbers(paper):
    # page 5 says: "prior returns from month t-12 to t-2, using the NYSE 30th and 70th percentiles"
    assert retrieval.verify_quote(paper, 5, "prior retums from montb t-12 to t-2, using tbe NYSE 30th and 70th percentiles")
    assert not retrieval.verify_quote(paper, 5, "prior retums from montb t-6 to t-1, using tbe NYSE 30th and 70th percentiles")
    assert not retrieval.verify_quote(paper, 5, "prior returns from month t-12 to t-2, using the NYSE 20th and 80th percentiles")
    assert not retrieval.verify_quote(paper, 4, "prior retums from montb t-12 to t-2, using tbe NYSE 30th and 70th percentiles")


def test_title_footnote_marks_are_stripped():
    assert retrieval.clean_title("A five-factor asset pricing model$") == "A five-factor asset pricing model"
    assert retrieval.clean_title("Returns to Buying Winners and Selling Losers*†") == \
        "Returns to Buying Winners and Selling Losers"
    assert retrieval.clean_title("Model 2") == "Model 2"


def test_seed_queries_are_family_specific():
    mom = retrieval.seed_queries("Rebuild the momentum strategy")
    assert not any("Compustat" in q for q in mom)              # accounting terms only for accounting sorts
    assert any("Compustat" in q for q in retrieval.seed_queries("Rebuild the profitability factor RMW"))
    assert retrieval.APPENDIX_QUERY not in mom
    assert retrieval.APPENDIX_QUERY in retrieval.seed_queries("Rebuild the momentum strategy", has_appendix=True)
