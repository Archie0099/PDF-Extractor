"""Tests for pipeline.postprocess - the header/footer stripper DELETES text,
so its safety contract is critical.

Covers a confirmed defect:
  * FINDING 1 (data loss): bare multi-group numeric lines (ISO dates, currency
    amounts, numeric codes) sitting in the top/bottom band must NOT be collapsed
    to one digit-skeleton key and stripped from every page.

Plus the existing safety invariants (never empty a page, only strip true
running lines, keep numbered headings / labeled data rows, no-op on short docs).
"""

import pytest

from pipeline.postprocess import (
    strip_running_headers_footers,
    _key,
)


# ----------------------------- FINDING 1 ------------------------------------
def test_key_does_not_collapse_distinct_dates():
    assert _key("2026-06-01") != _key("2026-06-02")
    assert _key("2026-06-01") != _key("2026-12-31")


def test_key_does_not_collapse_distinct_currency():
    assert _key("1,234.56") != _key("2,000.00")


def test_bare_date_header_is_not_stripped():
    pages = [
        "2026-06-01\nMorning shift produced 12 units\nNotes nominal",
        "2026-06-02\nMorning shift produced 15 units\nNotes minor delay",
        "2026-06-03\nMorning shift produced 9 units\nNotes machine reset",
        "2026-06-04\nMorning shift produced 20 units\nNotes overtime",
    ]
    out = strip_running_headers_footers(pages)
    for original, cleaned in zip(pages, out):
        date = original.split("\n")[0]
        assert date in cleaned, f"distinct date {date!r} was wrongly stripped"


def test_bare_currency_footer_is_not_stripped():
    pages = [
        "ACME LTD\nItem A\n1,234.56",
        "ACME LTD\nItem B\n2,000.00",
        "ACME LTD\nItem C\n3,500.99",
    ]
    out = strip_running_headers_footers(pages)
    for original, cleaned in zip(pages, out):
        amount = original.split("\n")[-1]
        assert amount in cleaned, f"distinct amount {amount!r} was wrongly stripped"
    # The genuinely-constant header "ACME LTD" SHOULD still be stripped.
    assert all("ACME LTD" not in c for c in out)


# ------------------- page numbers STILL collapse (no regression) ------------
@pytest.mark.parametrize("a,b", [
    ("Page 1", "Page 2"),
    ("Page 1 of 10", "Page 7 of 10"),
    ("12", "13"),
    ("- 1 -", "- 2 -"),
])
def test_real_page_numbers_still_share_a_key(a, b):
    assert _key(a) == _key(b)


def test_running_page_numbers_and_constant_banner_are_stripped():
    pages = [
        "JOURNAL OF THINGS\nUnique body of page one alpha\nPage 1",
        "JOURNAL OF THINGS\nUnique body of page two bravo\nPage 2",
        "JOURNAL OF THINGS\nUnique body of page three charlie\nPage 3",
        "JOURNAL OF THINGS\nUnique body of page four delta\nPage 4",
    ]
    out = strip_running_headers_footers(pages)
    joined = "\n".join(out)
    assert "JOURNAL OF THINGS" not in joined        # constant banner stripped
    assert "Page 1" not in joined and "Page 4" not in joined  # page numbers stripped
    assert "Unique body of page three charlie" in joined      # body kept


# ----------------------------- safety invariants ----------------------------
def test_never_empties_a_page():
    pages = ["SAME\nSAME\nSAME"] * 3
    out = strip_running_headers_footers(pages)
    assert all(c.strip() for c in out)  # no page reduced to nothing


def test_noop_under_min_pages():
    pages = ["HDR\nbody\nFTR", "HDR\nother\nFTR"]  # only 2 pages
    assert strip_running_headers_footers(pages) == pages


def test_numbered_heading_kept():
    # "Section 3" must never be collapsed with "Section 4" and stripped.
    assert _key("Section 3") != _key("Section 4")


# ----------------------------- which lines survive ---------------------------
def test_kept_indices_tell_identical_lines_apart():
    # The top "DUP" is a header and goes; the "DUP" in the body stays.
    pages = ["DUP\nDUP\nfoot one", "DUP\nDUP\nfoot two", "DUP\nDUP\nfoot three"]
    cleaned, kept = strip_running_headers_footers(pages, return_kept=True)
    assert cleaned[0] == "DUP\nfoot one" and kept[0] == [1, 2]


def test_return_kept_indices_align_with_text():
    pages = [
        "HDR\nunique one\nFTR",
        "HDR\nunique two\nFTR",
        "HDR\nunique three\nFTR",
    ]
    cleaned, kept = strip_running_headers_footers(pages, return_kept=True)
    for original, c, k in zip(pages, cleaned, kept):
        orig_lines = original.split("\n")
        assert [orig_lines[i] for i in k] == c.split("\n")


# --------- distinct bare-integer DATA vs sequential page numbers -------------
def test_distinct_bare_integer_footer_is_preserved():
    # Distinct per-page bare integers (measurements / IDs / amounts) sitting in a
    # footer band must NOT be collapsed to one '#' key and stripped from every
    # page. Only NEAR-SEQUENTIAL values (real page numbers) are collapsed.
    pages = [
        "REPORT\nSample A analyzed\n4521",
        "REPORT\nSample B analyzed\n7830",
        "REPORT\nSample C analyzed\n6014",
        "REPORT\nSample D analyzed\n9902",
    ]
    out = strip_running_headers_footers(pages)
    joined = "\n".join(out)
    for v in ("4521", "7830", "6014", "9902"):
        assert v in joined            # the distinct numeric data survived
    assert "REPORT" not in joined     # the true running header is still stripped


def test_sequential_bare_page_numbers_still_stripped():
    # Regression guard: the value-aware gate must NOT stop genuine page-number
    # stripping - bare 1,2,3,4 (no "Page" word) are near-sequential -> removed.
    pages = [
        "ACME\nBody one alpha\n1",
        "ACME\nBody two bravo\n2",
        "ACME\nBody three charlie\n3",
        "ACME\nBody four delta\n4",
    ]
    out = strip_running_headers_footers(pages)
    assert out == ["Body one alpha", "Body two bravo", "Body three charlie", "Body four delta"]


# --- repeated is not the same as header ---
def test_pile_of_receipts_from_one_customer_is_not_emptied():
    pages = ["Bill no. {}\nSharma Traders\nMain Bazaar\nMonthly rent\nRs. 5,000\nPaid in cash".format(n)
             for n in (31, 47, 52, 68)]
    assert strip_running_headers_footers(pages) == pages


def test_receipt_numbers_that_count_up_are_not_page_numbers():
    pages = ["Unique text {} a\nmore text {} b\nand more {} c\n{}".format(i, i, i, 4521 + i) for i in range(5)]
    assert all(str(4521 + i) in p for i, p in enumerate(strip_running_headers_footers(pages)))
