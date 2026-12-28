"""Cross-page cleanup: strip running headers / footers and page numbers.

Operates on the FULL list of per-page texts after extraction. A line is treated
as a running header/footer only if a normalized version of it recurs in the top
OR bottom band of a strong majority of pages - and it is removed ONLY from that
band, never from a page body.

Safety properties (each guards a real failure mode found in review):
  * The top and bottom bands are DISJOINT and capped at half the page's
    non-blank lines, so on short/sparse pages a body line can never be counted
    as both header and footer (which previously emptied invoice/form pages).
  * Digit normalization (so "Page 1"/"Page 2"/bare "12" match) is applied ONLY
    to page-number-like lines; every other line is compared verbatim, so a
    numbered heading ("Section 3 …") or a numeric data row ("Total: 1,234.56")
    is never collapsed and stripped.
  * A line must recur on a strong majority of pages (default 70%), so a real
    heading that merely repeats on a couple of pages of a short doc is kept.
  * Never more than half of a page is removed (or two lines out of three on a page
    that has no more): if that much repeats, it is the content.
  * No-ops entirely on documents with fewer than ``min_pages`` pages.
"""

import math
import re
from collections import Counter

_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"\s+")
# Words that commonly accompany a page number ("Page 1 of 10", "pg. 3"). "No." is
# deliberately NOT one of them: "No. 4521" at the top of a receipt or invoice is
# that document's own number, and treating it as a page number deleted it.
_PAGEWORDS = re.compile(r"\b(?:page|pg|p|of)\b")
# Words that leave no doubt. "p 12" and "3 of 12" still have to count upwards.
_SURE_PAGEWORDS = re.compile(r"\b(?:page|pg)\b")


def _key(line: str) -> str:
    """Normalized match key.

    Page-number-like lines (only page-words + digits + punctuation remain) get
    their digits mapped to ``#`` so "Page 1"/"Page 2"/bare "12" all match. Every
    other line is compared verbatim - so numbered headings and numeric data rows
    are NOT collapsed together and erased.

    The digit→``#`` collapse is gated to lines that are *plausibly a page
    number*: at most ONE digit group, OR an explicit page-word ("Page", "of",
    …). A bare MULTI-group value - an ISO date ``2026-06-01`` (``#-#-#``), a
    currency amount ``1,234.56`` (``#,#.#``), a numeric code - is genuinely
    distinct per page; collapsing its skeleton would let the recurrence test
    delete real data from every page (e.g. a per-page date header or an invoice
    amount footer). Those are compared verbatim so they are never stripped.
    """
    base = _WS.sub(" ", line.strip().lower()).strip()
    probe = re.sub(r"[^\w\s]", "", _PAGEWORDS.sub(" ", base))
    if _DIGITS.sub("", probe).strip() == "":  # nothing but page-words + digits
        if len(_DIGITS.findall(base)) <= 1 or _PAGEWORDS.search(base):
            return _WS.sub(" ", _DIGITS.sub("#", base)).strip()
    return base


def _page_value(line: str):
    """The number in a line that *might* be a page number but could be data.

    Covers a bare integer ("5", "- 12 -") and the weak forms "p 5" and "5 of 12".
    Returns ``None`` when the line says "page" outright (always trusted) or is not
    a lone number at all.
    """
    base = _WS.sub(" ", line.strip().lower()).strip()
    if _SURE_PAGEWORDS.search(base):
        return None
    groups = _DIGITS.findall(base)
    weak = bool(_PAGEWORDS.search(base))
    if not groups or (len(groups) != 1 and not weak):
        return None
    probe = re.sub(r"[^\w\s]", "", _PAGEWORDS.sub(" ", base))
    if _DIGITS.sub("", probe).strip() != "":  # other words -> not a page number
        return None
    try:
        return int(groups[0])
    except ValueError:
        return None


def _looks_like_page_numbers(values) -> bool:
    """Do these ``(page_index, number)`` pairs count upwards with the pages?

    ``None`` means the key was not numeric (a constant header, or "Page N"), which
    is trusted. Otherwise the numbers must climb one per page, allowing for a few
    missing or misread ones. Measurements, amounts, IDs and years do not, so they
    are kept.
    """
    if not values:
        return True
    if len(values) < 2:
        return False
    nums = [v for _, v in values]
    if min(nums) >= 1900 and max(nums) <= 2100:  # a year heading each page
        return False
    # Page numbers start near one. "4521, 4522, 4523" counts up just as nicely, but
    # those are receipts.
    if min(v - i for i, v in values) > 60:
        return False
    offsets = Counter(v - i for i, v in values)
    if offsets.most_common(1)[0][1] >= 0.7 * len(values):
        return True
    rising = all(a < b for a, b in zip(nums, nums[1:]))
    return rising and (nums[-1] - nums[0]) <= 2 * len(nums)


def _bands(nonblank, band):
    """Disjoint (top, bottom) index lists, capped at half the non-blank lines.

    Capping at ``len // 2`` guarantees the two bands never share an index, so
    the page interior is never a header/footer candidate.
    """
    b = min(band, len(nonblank) // 2)
    if b <= 0:
        return [], []
    return nonblank[:b], nonblank[len(nonblank) - b:]


def strip_running_headers_footers(
    page_texts,
    *,
    band: int = 3,
    min_frac: float = 0.7,
    min_pages: int = 3,
    return_kept: bool = False,
):
    """Return cleaned copies of ``page_texts`` with running headers/footers gone.

    Parameters
    ----------
    page_texts : list[str]
        One extracted-text string per page, in page order.
    band : int
        Max non-blank lines at the top and bottom of each page to consider as
        header/footer candidates (capped per page so top/bottom never overlap).
    min_frac : float
        A line must recur in its band on at least ``ceil(min_frac * n_pages)``
        pages (min 2) to count as a running header/footer.
    min_pages : int
        Documents shorter than this are returned unchanged.
    return_kept : bool
        If True, return ``(cleaned_texts, kept_indices)`` where
        ``kept_indices[p]`` is the list of ORIGINAL line indices (into
        ``page_texts[p].split("\\n")``) that survived on page ``p``, so a caller
        can keep what belongs to each line (confidence, position, table cells).
    """
    n = len(page_texts)

    def _all_indices():
        return [list(range(len((t or "").split("\n")))) for t in page_texts]

    if n < min_pages:
        cleaned = list(page_texts)
        return (cleaned, _all_indices()) if return_kept else cleaned

    pages_lines = []
    for txt in page_texts:
        lines = (txt or "").split("\n")
        nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
        pages_lines.append((lines, nonblank))

    top_counter, bot_counter = Counter(), Counter()
    top_vals, bot_vals = {}, {}  # numeric key -> [(page index, value)]

    def _tally(page_index, indices, lines, counter, vals):
        seen = {}
        for i in indices:
            k = _key(lines[i])
            if k and k not in seen:
                seen[k] = _page_value(lines[i])
        for k, v in seen.items():
            counter[k] += 1
            if v is not None:
                vals.setdefault(k, []).append((page_index, v))

    for index, (lines, nonblank) in enumerate(pages_lines):
        top, bot = _bands(nonblank, band)
        _tally(index, top, lines, top_counter, top_vals)
        _tally(index, bot, lines, bot_counter, bot_vals)

    thresh = max(2, math.ceil(min_frac * n))
    running_top = {k for k, c in top_counter.items() if c >= thresh}
    running_bot = {k for k, c in bot_counter.items() if c >= thresh}
    # Numbers are only treated as page numbers when they count up with the pages
    # (see _looks_like_page_numbers); other per-page numbers are data and stay.
    running_top = {k for k in running_top if _looks_like_page_numbers(top_vals.get(k))}
    running_bot = {k for k in running_bot if _looks_like_page_numbers(bot_vals.get(k))}
    if not running_top and not running_bot:
        cleaned = list(page_texts)
        return (cleaned, _all_indices()) if return_kept else cleaned

    out, kept_all = [], []
    for lines, nonblank in pages_lines:
        top, bot = _bands(nonblank, band)
        strip_idx = set()
        for i in top:
            if _key(lines[i]) in running_top:
                strip_idx.add(i)
        for i in bot:
            if _key(lines[i]) in running_bot:
                strip_idx.add(i)
        # A header is a small part of a page. If most of the page repeats (a pile of
        # receipts, a form), the repeated lines ARE the content: keep them all.
        most = 0.5 if len(nonblank) >= 5 else 0.7
        if nonblank and len(strip_idx) > most * len(nonblank):
            out.append("\n".join(lines).strip("\n"))
            kept_all.append(list(range(len(lines))))  # nothing actually removed
            continue
        kept_idx = [i for i in range(len(lines)) if i not in strip_idx]
        kept = [lines[i] for i in kept_idx]
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept).strip("\n"))
        out.append(cleaned)
        kept_all.append(kept_idx)
    return (out, kept_all) if return_kept else out
