"""Finds headers, footers and page numbers that repeat, and takes them out.

A line counts as one if it stands at the top or at the foot of most pages. What must not
happen is that real content goes with it:

- Only the first and last few lines of a page are looked at, and never more than half of
  them, so a short invoice cannot be emptied.
- Numbers may differ only in lines that look like a page number. "Section 3" or
  "Total: 1,234.56" has to be the same on every page to count as a header.
- If more than half of a page repeats (more than two thirds if it is very short), it is the content.
- Documents with only a few pages are left alone.
"""

import math
import re
from collections import Counter

_DIGITS = re.compile(r"\d+")
_WS = re.compile(r"\s+")
# Words around a page number ("Page 1 of 10", "pg. 3"). "No." is not one of them: "No. 4521"
# at the top of a receipt is its own number, and it was deleted once.
_PAGEWORDS = re.compile(r"\b(?:page|pg|p|of)\b")
# Words that leave no doubt. "p 12" and "3 of 12" still have to count upwards.
_SURE_PAGEWORDS = re.compile(r"\b(?:page|pg)\b")


def _key(line: str) -> str:
    """What a line is compared by.

    In a line that can only be a page number, digits become ``#``, so that "Page 1" and
    "Page 2" are the same. Every other line is compared as it is. A date or an amount has
    several groups of digits (2026-06-01, 1,234.56): if they were ignored as well, the date
    at the top of each page would be deleted.
    """
    base = _WS.sub(" ", line.strip().lower()).strip()
    probe = re.sub(r"[^\w\s]", "", _PAGEWORDS.sub(" ", base))
    if _DIGITS.sub("", probe).strip() == "":  # only digits and page words
        if len(_DIGITS.findall(base)) <= 1 or _PAGEWORDS.search(base):
            return _WS.sub(" ", _DIGITS.sub("#", base)).strip()
    return base


def _page_value(line: str):
    """The number in a line that could be a page number, or data: "5", "- 12 -", "5 of 12".

    ``None`` if the line says "page", which settles it, or if there is more in it.
    """
    base = _WS.sub(" ", line.strip().lower()).strip()
    if _SURE_PAGEWORDS.search(base):
        return None
    groups = _DIGITS.findall(base)
    weak = bool(_PAGEWORDS.search(base))
    if not groups or (len(groups) != 1 and not weak):
        return None
    probe = re.sub(r"[^\w\s]", "", _PAGEWORDS.sub(" ", base))
    if _DIGITS.sub("", probe).strip() != "":  # other words as well
        return None
    try:
        return int(groups[0])
    except ValueError:
        return None


def _looks_like_page_numbers(values) -> bool:
    """Do these ``(page_index, number)`` pairs count up with the pages?

    A few may be missing or misread. Amounts, years and measurements do not count up, so they
    stay. An empty list means that the line has no number of its own.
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
    """The lines at the top and at the foot of a page, never the same one in both."""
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
    """The pages without repeated headers and footers.

    ``band`` is how many lines are looked at, ``min_frac`` the share of pages on which a line
    has to repeat, ``min_pages`` the length from which a document is looked at. With
    ``return_kept``, also returns the numbers of the lines that stayed on each page, so that
    the caller can keep what belongs to them.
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
    # A number counts as a page number only if it goes up with the pages.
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
        # A pile of receipts, or a form: what repeats is the content.
        most = 0.5 if len(nonblank) >= 5 else 0.7
        if nonblank and len(strip_idx) > most * len(nonblank):
            out.append("\n".join(lines).strip("\n"))
            kept_all.append(list(range(len(lines))))
            continue
        kept_idx = [i for i in range(len(lines)) if i not in strip_idx]
        kept = [lines[i] for i in kept_idx]
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept).strip("\n"))
        out.append(cleaned)
        kept_all.append(kept_idx)
    return (out, kept_all) if return_kept else out
