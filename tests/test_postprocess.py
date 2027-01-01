"""Headers, footers and page numbers that repeat are taken out, and nothing else: dates,
amounts, numbered headings and short documents stay as they are."""

import pytest

from pipeline.postprocess import (
    strip_running_headers_footers,
    _key,
)


# --- dates, amounts and codes are not page numbers ---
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
    # The header itself still goes.
    assert all("ACME LTD" not in c for c in out)


# --- page numbers are recognised ---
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
    assert "JOURNAL OF THINGS" not in joined        # the header
    assert "Page 1" not in joined and "Page 4" not in joined  # the page numbers
    assert "Unique body of page three charlie" in joined


# --- what has to stay ---
def test_never_empties_a_page():
    pages = ["SAME\nSAME\nSAME"] * 3
    out = strip_running_headers_footers(pages)
    assert all(c.strip() for c in out)  # no page is empty


def test_noop_under_min_pages():
    pages = ["HDR\nbody\nFTR", "HDR\nother\nFTR"]  # only two pages
    assert strip_running_headers_footers(pages) == pages


def test_numbered_heading_kept():
    # "Section 3" and "Section 4" are not the same line.
    assert _key("Section 3") != _key("Section 4")


# --- which lines are left ---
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


# --- single numbers: data or page numbers ---
def test_distinct_bare_integer_footer_is_preserved():
    # A different number at the foot of each page. It does not count up, so it is data.
    pages = [
        "REPORT\nSample A analyzed\n4521",
        "REPORT\nSample B analyzed\n7830",
        "REPORT\nSample C analyzed\n6014",
        "REPORT\nSample D analyzed\n9902",
    ]
    out = strip_running_headers_footers(pages)
    joined = "\n".join(out)
    for v in ("4521", "7830", "6014", "9902"):
        assert v in joined
    assert "REPORT" not in joined     # the header


def test_sequential_bare_page_numbers_still_stripped():
    # 1, 2, 3, 4 without the word "page" are page numbers.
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
