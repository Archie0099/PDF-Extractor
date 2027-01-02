"""Reading order, table rows and paragraph breaks from positioned text.

Input is a flat list of ``Frag`` (a piece of text and where it sits on an upright
page). It does not matter whether the pieces came from a PDF text layer or from
OCR; both go through the same code.

The work is done in three steps:

  1. Columns. Look for a vertical strip of white space with running text on both
     sides. If there is one, split the page into above / left / right / below and
     repeat inside each part. A strip that merely separates table cells or a
     label from its value is recognised as such and left alone.
  2. Rows. Inside each part, pieces that share a baseline form one line.
  3. Tables. Consecutive rows whose cells line up form a table; it is written
     with padded columns and the individual cells are kept for export.
"""

import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from typing import Any, Optional

# A horizontal gap wider than this many line-heights separates two cells.
CELL_GAP = 1.0
# Never pad a table column wider than this many characters.
MAX_PAD = 44


@dataclass
class Frag:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: Optional[float] = None
    ref: Any = None  # whatever the caller wants back (e.g. the original box)
    own: bool = False       # the PDF's own text, not something read from a picture
    sideways: bool = False  # runs up or down the page; kept apart from the rest
    words: Any = None       # [(x0, x1, word), ...] where that is known exactly
    apart: bool = False     # starts a new table cell, however close the last one is

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1e-3)


@dataclass
class Line:
    """One output line. An empty ``text`` is a paragraph break."""

    text: str = ""
    confidence: Optional[float] = None
    frags: list = field(default_factory=list)
    cells: Optional[list] = None   # set when the line is a table row
    table: Optional[int] = None    # which table on the page it belongs to


def _median(values):
    s = sorted(values)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _is_rtl(text: str) -> bool:
    if text.isascii():
        return False
    strong = [unicodedata.bidirectional(c) for c in text]
    rtl = sum(1 for b in strong if b in ("R", "AL"))
    return rtl > 0 and rtl >= sum(1 for b in strong if b == "L")


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------
def _rows(frags):
    """Group pieces that share a baseline. Returns rows top to bottom, each
    sorted in reading direction."""
    rows = []
    for f in sorted(frags, key=lambda f: (f.yc, f.x0)):
        best = None
        for row in rows[-3:]:
            ref = row["y"]
            if abs(f.yc - ref) > 0.5 * min(f.h, row["h"]):
                continue
            # Two pieces stacked in the same place are two lines, not one.
            if any(min(f.x1, g.x1) - max(f.x0, g.x0) >
                   0.4 * min(f.x1 - f.x0, g.x1 - g.x0) for g in row["frags"]):
                continue
            if best is None or abs(f.yc - ref) < abs(f.yc - best["y"]):
                best = row
        if best is None:
            rows.append({"y": f.yc, "h": f.h, "frags": [f]})
        else:
            best["frags"].append(f)
            n = len(best["frags"])
            best["y"] += (f.yc - best["y"]) / n
            best["h"] += (f.h - best["h"]) / n
    rows.sort(key=lambda r: r["y"])
    out = []
    for row in rows:
        fs = sorted(row["frags"], key=lambda f: f.x0)
        if _is_rtl("".join(f.text for f in fs)):
            fs.reverse()
        out.append(fs)
    return out


def _row_y(row):
    return sum(f.yc for f in row) / len(row)


# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
def _looks_like_columns(left, right, lh) -> bool:
    """Is the white strip between these two groups a column gutter (read all of
    the left side, then the right) or just a gap between cells (read across)?"""
    rl, rr = _rows(left), _rows(right)
    if len(rl) < 3 or len(rr) < 3:
        return False
    # Compare the pieces that actually face each other across the strip.
    fl = [max(r, key=lambda f: f.x1) for r in rl]
    fr = [min(r, key=lambda f: f.x0) for r in rr]

    def stats(rows, facing):
        chars = _median([len(f.text) for f in facing])
        widths = sorted(f.x1 - f.x0 for f in facing)
        wide = widths[int(0.9 * (len(widths) - 1))]
        fill = _median(widths) / max(wide, 1e-3)
        ys = [_row_y(r) for r in rows]
        pitch = _median([b - a for a, b in zip(ys, ys[1:])]) or lh
        span = ys[-1] - ys[0] + pitch
        # How much of the side's height is covered by lines of its usual height.
        dense = min(1.0, len(rows) * min(pitch, 2.2 * lh) / max(span, 1e-3))
        return chars, fill, dense, ys, _flows(facing, fill)

    cl, filll, dl, yl, flowl = stats(rl, fl)
    cr, fillr, dr, yr, flowr = stats(rr, fr)

    def level(ya, yb):
        small, big = (ya, yb) if len(ya) <= len(yb) else (yb, ya)
        lo, hi = max(ya[0], yb[0]) - lh, min(ya[-1], yb[-1]) + lh
        inside = [y for y in small if lo <= y <= hi]
        matched = sum(1 for y in inside if min(abs(y - b) for b in big) < 0.25 * lh)
        return matched / len(inside) if inside else 0.0

    # Also by the pieces next to the strip alone: a row may hold parts of two tables that
    # are not level, and then its height is that of neither.
    aligned = max(level(yl, yr), level(sorted(f.yc for f in fl), sorted(f.yc for f in fr)))

    # Rows set well apart whose two halves are level throughout are pairs, however
    # long their wording is: running text has its lines closer together.
    if aligned >= 0.95 and len(yl) == len(yr) and min(
            _median([b - a for a, b in zip(ys, ys[1:])]) for ys in (yl, yr)) > 1.5 * lh:
        return False
    # Two numbered lists beside each other, with the same line spacing but not level. Two
    # tables like that are read across: a form that was filled in too low looks the same, and
    # cutting it in two would part every amount from its name.
    if _counts_up(rl) and _counts_up(rr) and _all_shifted([f.yc for f in fl], [f.yc for f in fr]):
        return True
    # Running text on both sides. Long table cells can be just as wide, but they
    # do not flow from one line into the next.
    if (cl >= 18 and cr >= 18 and filll >= 0.55 and fillr >= 0.55
            and dl >= 0.45 and dr >= 0.45 and flowl and flowr):
        return True
    # Lines that ignore each other's baselines belong to separate blocks: a narrow
    # sidebar next to body text, or a paragraph beside a table of figures.
    grids = [len(left) / len(rl) >= 1.8, len(right) / len(rr) >= 1.8]
    if (cl >= 18 and flowl and grids[1]) or (cr >= 18 and flowr and grids[0]):
        # In a real table a row's figures are level with its description, however
        # many lines that takes. Here the two sides keep their own spacing.
        if aligned < 0.75 and min(len(rl), len(rr)) >= 3:
            return True
    grid = any(grids)
    return (aligned < 0.45 and (min(cl, cr) >= 6 or grid) and max(cl, cr) >= 14
            and min(len(rl), len(rr)) >= 4 and dl >= 0.4 and dr >= 0.4)


_NUMBERED = re.compile(r"\(?(\d{1,3})[.)](?!\d)")
_AMOUNT = re.compile(r"(?<![\w-])\d[\d,.]*(?![\w-])")  # "Rs. 6734" and "228 bags", not "PR-126"


def _counts_up(rows) -> bool:
    """Is this a plain numbered list: 1, 2, 3 at the start of its rows, and no amounts?"""
    found = [_NUMBERED.match(min(r, key=lambda f: f.x0).text) for r in rows]
    numbers = [int(m[1]) for m in found if m]
    amounts = sum(1 for r in rows if any(_NUMBERISH.match(f.text) for f in sorted(r, key=lambda f: f.x0)[1:])
                  or any(_AMOUNT.search(_NUMBERED.sub("", f.text, count=1)) for f in r))
    return len(numbers) > 0.7 * len(rows) and amounts < 0.2 * len(rows) and \
        sum(1 for a, b in zip(numbers, numbers[1:]) if b == a + 1) >= 0.7 * (len(numbers) - 1)


def _all_shifted(ya, yb) -> bool:
    """Do two sets of lines have the same spacing, but stand between each other?"""
    if min(len(ya), len(yb)) < 4:
        return False
    pa, pb = (_median([b - a for a, b in zip(ys, ys[1:])]) for ys in (ya, yb))
    pitch = min(pa, pb)
    if pitch <= 0 or abs(pa - pb) > 0.1 * pitch:
        return False
    # Lines that one side has more than the other, at its top or foot, have no neighbour.
    shifts = [s for s in (min((abs(y - b) for b in yb)) for y in ya) if s <= 0.6 * pitch]
    usual = _median(shifts)
    return len(shifts) >= 4 and usual >= 0.22 * pitch and \
        sum(1 for s in shifts if abs(s - usual) <= 0.12 * pitch) >= 0.8 * len(shifts)


def _flows(pieces, fill) -> bool:
    """Do these lines read on from one to the next, as in a paragraph? Then many
    of them start in the middle of a sentence, or they all run to the margin."""
    firsts = [next((c for c in f.text if c.isalpha()), "") for f in pieces]
    cased = [c for c in firsts if c.lower() != c.upper()]
    letters = [c for f in pieces for c in f.text if c.lower() != c.upper()]
    shouting = sum(1 for c in letters if c.isupper()) > 0.7 * len(letters)
    if len(cased) >= 0.5 * len(pieces) and not shouting:  # all capitals tell nothing
        lower = sum(1 for c in cased if c.islower()) / len(pieces)
        return lower >= 0.35 or (lower >= 0.2 and fill >= 0.85)
    return fill >= 0.85


def _find_gutter(frags, lh):
    """Best column gutter as ``(x, top, bottom)``, or None."""
    if len(frags) < 6:
        return None
    # Columns are left-aligned, so a gutter always ends where many lines start.
    starts = sorted(f.x0 for f in frags)
    edges, group = [], [starts[0]]
    for x in starts[1:]:
        if x - group[0] <= 1.2 * lh:
            group.append(x)
        else:
            if len(group) >= 3:
                edges.append(group[0])
            group = [x]
    if len(group) >= 3:
        edges.append(group[0])

    leftmost = min(f.x0 for f in frags)
    by_y = sorted(frags, key=lambda f: f.yc)
    best = None
    for gx in edges:
        if gx - leftmost < 3 * lh:
            continue
        limit = gx - 0.35 * lh
        # Pieces crossing the strip cut it into separate vertical stretches.
        stretch, stretches = [], []
        for f in by_y:
            if f.x0 < limit < f.x1:
                stretches.append(stretch)
                stretch = []
            else:
                stretch.append(f)
        stretches.append(stretch)
        for s in stretches:
            if len(s) < 6 or (best and len(s) <= best[0]):
                continue
            left = [f for f in s if f.x1 <= limit]
            right = [f for f in s if f.x0 >= limit]
            if len(left) < 3 or len(right) < 3:
                continue
            if _looks_like_columns(left, right, lh):
                best = (len(s), limit, s)
    if best is None:
        return None
    _, x, s = best
    return x, min(f.yc for f in s), max(f.yc for f in s)


def _blocks(frags, lh, depth=0):
    """Split into groups of pieces, in reading order."""
    if not frags:
        return []
    gutter = _find_gutter(frags, lh) if depth < 10 else None
    if gutter is None:
        return [frags]
    x, top, bottom = gutter
    above = [f for f in frags if f.yc < top]
    below = [f for f in frags if f.yc > bottom]
    middle = [f for f in frags if top <= f.yc <= bottom]
    left = [f for f in middle if f.x1 <= x]
    right = [f for f in middle if f.x1 > x]
    if not left or not right:
        return [frags]
    if _is_rtl("".join(f.text for f in middle)):
        left, right = right, left
    out = []
    for part in (above, left, right, below):
        out += _blocks(part, lh, depth + 1)
    return out


# ---------------------------------------------------------------------------
# Cells and tables
# ---------------------------------------------------------------------------
@dataclass
class _Cell:
    text: str
    x0: float
    x1: float
    words: Any = None  # [(x0, x1, word), ...] where that is known exactly


def _cells(row, lh):
    """Join pieces that belong together; a wide gap starts a new cell."""
    cells = []
    rtl = _is_rtl("".join(f.text for f in row))
    for f in row:
        if cells:
            prev = cells[-1]
            gap = (prev.x0 - f.x1) if rtl else (f.x0 - prev.x1)
            if gap <= CELL_GAP * lh and not f.apart:
                # Only a PDF's own text says exactly where a word ends. OCR boxes
                # have a margin around them, so touching boxes are still two words.
                exact = f.confidence is None and abs(gap) < 0.06 * lh
                glue = "" if exact else " "
                prev.text = (prev.text + glue + f.text).strip()
                prev.x0, prev.x1 = min(prev.x0, f.x0), max(prev.x1, f.x1)
                prev.words = prev.words and f.words and prev.words + f.words
                continue
        cells.append(_Cell(f.text.strip(), f.x0, f.x1, f.words))
    return [c for c in cells if c.text]


# ---------------------------------------------------------------------------
# Tight tables
# ---------------------------------------------------------------------------
# In a spreadsheet saved as PDF a column is only as wide as its longest entry, so the
# gap to the next one can be hardly wider than a space. No single row shows where the
# columns are; the rows together do. For a PDF's own text the place of every word is
# known; on a scan, each piece found by the OCR counts as one word.
_MIN_TIGHT_ROWS = 4


_AMOUNTS = re.compile(r"-?\d[\d,]*\.\d\d(?: -?\d[\d,]*\.\d\d)+")


_WORD_AND_AMOUNT = re.compile(r".*[^\W\d].* -?\d[\d,]*\.\d\d")


def _words(row, lh, whole=False):
    """The smallest known pieces of a row, ``(x0, x1, text)`` from left to right.
    ``whole``: leave a name with an amount at its end in one piece."""
    out = []
    for f in row:
        if f.words:
            out += f.words
            continue
        # An OCR box has a margin around the print.
        margin = min(0.08 * lh, (f.x1 - f.x0) / 4)
        x0, x1 = f.x0 + margin, f.x1 - margin
        if _AMOUNTS.fullmatch(f.text):
            parts = f.text.split(" ")
        elif not whole and _WORD_AND_AMOUNT.fullmatch(f.text):
            parts = f.text.rsplit(" ", 1)
        else:
            out.append((x0, x1, f.text))
            continue
        # Several entries in one box. Figures are all equally wide, so it is plain where
        # an amount at the end begins.
        size = [0.5 if c in ",.-:;'il" else 1.0 for c in f.text]
        unit, at = (x1 - x0) / sum(size), 0
        if len(parts) == 2 and not _AMOUNTS.fullmatch(f.text):
            # The gap may be wider than one space: measure from both ends.
            unit = min(unit, 0.39 * f.h)
            cut = len(parts[0])
            out += [(x0, min(x0 + sum(size[:cut]) * unit, x1), parts[0]),
                    (x1 - sum(size[cut + 1:]) * unit, x1, parts[1])]
            continue
        for t in parts:
            a, b = sum(size[:at]), sum(size[:at + len(t)])
            out.append((x0 + a * unit, x0 + b * unit, t))
            at += len(t) + 1
    return sorted(out)


def _gaps(row, lh, whole=False):
    """``(free, spaces, words)`` of one row: the stretches of x with nothing in them,
    the widths of the spaces between its words, and its words in order."""
    words = _words(row, lh, whole)
    free, spaces, right = [(float("-inf"), words[0][0])], [], words[0][1]
    for x0, x1, _ in words[1:]:
        if x0 - right > 0.12 * lh:
            free.append((right, x0))
            spaces.append(x0 - right)
        right = max(right, x1)
    free.append((right, float("inf")))
    return free, spaces, words


def _overlaps(a, b, least):
    """The parts that two lists of stretches have in common."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi - lo >= least:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _inner(common):
    return [g for g in common if g[0] > float("-inf") and g[1] < float("inf")]


def _in_columns(words, gaps):
    """A row's words, sorted into the columns between ``gaps``."""
    cells, cuts = [[] for _ in range(len(gaps) + 1)], [a + b for a, b in gaps]
    for w in words:
        cells[bisect_left(cuts, w[0] + w[1])].append(w)
    return cells


def _real_columns(rows, gaps):
    """Leave out gaps that only set a few words apart. The spaces inside the longest
    entry of a column look like gaps too, since no other row reaches that far."""
    gaps = list(gaps)
    while gaps:
        split = [_in_columns(words, gaps) for _, _, words in rows]
        used = [sum(1 for cells in split if cells[i]) for i in range(len(gaps) + 1)]
        i = min(range(len(used)), key=used.__getitem__)
        if used[i] >= max(2, 0.3 * len(rows)):
            break
        # Join the thin column to the neighbour it stands closer to.
        near = []
        for g in (i - 1, i):
            if 0 <= g < len(gaps):
                widths = [c[g + 1][0][0] - max(w[1] for w in c[g]) for c in split if c[g] and c[g + 1]]
                near.append((_median(widths) if widths else float("inf"), g))
        del gaps[min(near)[1]]
    return gaps


def _in_line(values, slack):
    """How many of the values agree to within ``slack``."""
    values, best, i = sorted(values), 0, 0
    for k, v in enumerate(values):
        while v - values[i] > slack:
            i += 1
        best = max(best, k - i + 1)
    return best


def _wider_than_spaces(rows, gaps, lh) -> bool:
    """A quick look at a few rows: is every other gap clearly wider than a space in two
    of them? In running text they hardly ever are, and that settles it."""
    wide = 0
    for a, b in gaps:
        mid = (a + b) / 2
        wide += sum(1 for free, _, _ in rows for lo, hi in free
                    if lo <= mid <= hi and hi - lo >= 0.4 * lh) >= 2
    return 2 * wide >= len(gaps)


def _tight_columns(rows, cuts, lh, slack):
    """The cuts that divide these rows into real columns, or None if they form no table.

    A gap no wider than the spaces inside the entries is not one: the same words again
    and again below each other ("Labour charges") line up too. Of what remains, the
    entries of every column must start or end in line, and most gaps must be wide."""
    cuts = list(cuts)
    while len(cuts) >= 2:
        columns = [[] for _ in range(len(cuts) + 1)]
        widths, spaces = [[] for _ in cuts], []
        for _, _, words in rows:
            cells = _in_columns(words, cuts)
            for i, c in enumerate(cells):
                if c:
                    columns[i].append((c[0][0], max(w[1] for w in c)))
                    spaces += [b[0] - a[1] for a, b in zip(c, c[1:]) if b[0] - a[1] > 0]
            for i, (a, b) in enumerate(zip(cells, cells[1:])):
                if a and b:
                    widths[i].append(b[0][0] - max(w[1] for w in a))
        space = _median(spaces) or 0.2 * lh
        wide = [_median(w) if w else float("inf") for w in widths]
        if min(wide) < 1.15 * space:
            del cuts[wide.index(min(wide))]
            continue
        if 2 * sum(1 for w in wide if w >= 1.8 * space) < len(wide):
            return None
        if all(any(_in_line(e, slack) >= 0.7 * len(c) for e in (
                [a for a, _ in c], [b for _, b in c], [(a + b) / 2 for a, b in c])) for c in columns):
            return cuts
        return None
    return None


def _is_heading(row, known, others, cuts, lh, slack) -> bool:
    """Is the first row a line of text that merely has a space where the columns part?
    Its gaps there are ordinary spaces, and what follows them is not in line."""
    cells = _in_columns(row[2], cuts)
    gaps = [b[0][0] - max(w[1] for w in a) for a, b in zip(cells, cells[1:]) if a and b]
    if not gaps or max(gaps) > 0.4 * lh:
        return False
    in_line = 0
    for i, c in enumerate(cells[1:], 1):
        if not c:
            continue
        below = [b for b in (_in_columns(known[k][2], cuts)[i] for k in others) if b]
        in_line += any(2 * sum(abs(edge(b) - edge(c)) <= slack for b in below) > len(below)
                       for edge in (lambda ws: ws[0][0], lambda ws: max(w[1] for w in ws)))
    return in_line < 2  # one word may stand in line by chance


def _rows_with(cuts, known, start, end, lh):
    """``(rows, end)``: the rows from about ``start`` to ``end`` that leave all the cuts
    free, and those next to them that do as well."""
    def fits(k):
        return known[k] and len(known[k][2]) > 1 and \
            len(_overlaps(cuts, known[k][0], 0.1 * lh)) >= len(cuts)

    members = [k for k in range(start, end) if fits(k)]
    for step in (1, -1):
        k = (end if step > 0 else start - 1)
        missed = 0
        while 0 <= k < len(known) and missed < 2:
            if fits(k):
                members.append(k)
                missed = 0
                end = max(end, k + 1)
            else:
                missed += 1
            k += step
    return sorted(members), end


def _mark_tight_tables(rows, lh):
    """Return the rows with their pieces divided at the columns of any tight table.
    The pieces of ordinary rows are passed on as they are."""
    if len(rows) < _MIN_TIGHT_ROWS:
        return rows
    known = [None if _is_rtl("".join(f.text for f in r)) else _gaps(r, lh) for r in rows]
    # An amount at the end of a name may stand in a column of its own, but it can also be
    # part of the name ("Rent 15,000.00"). Then it is not in line and columns are missed.
    # So look a second time with such names in one piece, and take what has more columns.
    whole = None
    if any(not f.words and _WORD_AND_AMOUNT.fullmatch(f.text) for r in rows for f in r):
        whole = [k and _gaps(r, lh, whole=True) for r, k in zip(rows, known)]
    slack = (0.12 if all(f.words for r in rows for f in r) else 0.35) * lh
    out, i = list(rows), 0
    while i + _MIN_TIGHT_ROWS <= len(rows):
        found = _tight_table_at(i, known, lh, slack)
        other = whole and _tight_table_at(i, whole, lh, slack)
        if other and len(other[0]) > (len(found[0]) if found else 0):
            # Not if the first way finds as many a row or two further down.
            ahead = [] if found else [_tight_table_at(k, known, lh, slack)
                                      for k in range(i + 1, min(i + 3, len(rows) - _MIN_TIGHT_ROWS + 1))]
            if not any(f and len(f[0]) >= len(other[0]) for f in ahead):
                found = other
        if found is None:
            i += 1
            continue
        cuts, members, i = found
        columns = [[] for _ in range(len(cuts) + 1)]
        for k in members:
            for column, c in zip(columns, _in_columns(known[k][2], cuts)):
                if c:
                    column.append((c[0][0], max(w[1] for w in c), bool(_NUMBERISH.match(" ".join(w[2] for w in c)))))
        for k in members:
            end = _end_of_sentence(known[k][2], cuts, columns, slack)
            out[k] = _divide(rows[k], [c for c in cuts if (c[0] + c[1]) / 2 > end], lh)
    return out


def _end_of_sentence(words, cuts, columns, slack):
    """Where the long description at the start of a row ends that runs on across empty
    columns. Its words stand where they happen to, not in line with the entries there."""
    n = 1
    spaces = [b[0] - a[1] for a, b in zip(words, words[1:])]
    while n < len(words) and max(spaces[:n]) <= 1.4 * max(min(spaces[:n]), 1e-6):
        n += 1
    while n > 1 and _NUMBERISH.match(words[n - 1][2]):  # an amount one space further on
        n -= 1
    if not _is_sentence(words[:n]):
        return float("-inf")
    pieces = [(i, c) for i, c in enumerate(_in_columns(words[:n], cuts)) if c and i]
    fits = sum(1 for i, c in pieces if any(
        2 * sum(abs(e[side] - own) <= slack and e[2] == bool(_NUMBERISH.match(" ".join(w[2] for w in c)))
                for e in columns[i]) > len(columns[i])
        for side, own in ((0, c[0][0]), (1, c[-1][1]))))
    return words[n - 1][1] if pieces and 2 * fits < len(pieces) else float("-inf")


def _tight_table_at(i, known, lh, slack):
    """``(cuts, rows, end)`` of the tight table that begins in row ``i``, or None."""
    # A few rows that share at least two gaps ...
    common = known[i][0] if known[i] else []
    for k in range(i + 1, i + _MIN_TIGHT_ROWS):
        common = _overlaps(common, known[k][0], 0.15 * lh) if known[k] else []
    seed = list(range(i, i + _MIN_TIGHT_ROWS))
    inner = _inner(common)
    real = [] if len(inner) < 2 else _real_columns([known[k] for k in seed], inner)
    if len(real) < 2 or not _wider_than_spaces([known[k] for k in seed], real, lh):
        return None
    # ... and all that follow with the same ones. One row in between may differ.
    members, end, k = seed, i + _MIN_TIGHT_ROWS, i + _MIN_TIGHT_ROWS
    while k < len(known) and k <= end + 1:
        both = _overlaps(common, known[k][0], 0.15 * lh) if known[k] else []
        still = [g for g in both if any(g[0] < b and a < g[1] for a, b in real)]
        if len(still) >= len(real):
            common, real, end = both, still, k + 1
            members.append(k)
        k += 1
    cuts = _real_columns([known[k] for k in members], _inner(common))
    cuts = _tight_columns([known[k] for k in members], cuts, lh, slack)
    if cuts is None:
        return None
    # Now that the columns are known, ask the rows around again: some were passed
    # over because of a gap that turned out to be none.
    members, end = _rows_with(cuts, known, i, end, lh)
    while len(members) > _MIN_TIGHT_ROWS and _is_heading(known[members[0]], known, members[1:], cuts, lh, slack):
        members = members[1:]
    return cuts, members, end


def _divide(row, cuts, lh):
    out, last = [], None
    for f in row:
        words = f.words or _words([f], lh)
        if len(words) == 1:
            column = bisect_left([a + b for a, b in cuts], f.x0 + f.x1)
            out.append(replace(f, apart=column != last))
            last = column
            continue
        groups = {}
        for w in words:
            groups.setdefault(sum(1 for a, b in cuts if w[0] + w[1] > a + b), []).append(w)
        for column, ws in groups.items():
            out.append(Frag(" ".join(w[2] for w in ws), min(w[0] for w in ws), f.y0,
                            max(w[1] for w in ws), f.y1, f.confidence, own=f.own, words=ws,
                            apart=column != last))
            last = column
    return out


_NUMBERISH = re.compile(r"^[\s\d.,:%/()+\-–₹$€£]*\d[\s\d.,:%/()+\-–₹$€£A-Za-z]{0,4}$")


def _table_columns(rows, lh):
    """Column spans shared by these rows, or None if they do not form a table."""
    multi = [r for r in rows if len(r) >= 2]
    n = len(multi)
    if n < 3:
        return None
    # A line above the table or a long description may reach across a gap between two
    # columns. Leave such entries out, one gap after the other, as long as entries that
    # stand apart would end up in one cell.
    spans, across = _columns_and_exceptions(multi, lh)
    k = len(spans)
    if k < 2 or k > 24:
        return None
    if sum(len(r) for r in multi) < 0.5 * k * n:
        return None
    if k == 2:
        # Two columns are often just "label .... value"; ask for more evidence.
        nums = sum(1 for r in multi if _NUMBERISH.match(r[-1].text))
        if n < 4 or nums < 0.5 * n:
            return None
    return spans


def _columns_and_exceptions(rows, lh):
    """The spans of the columns, and the ids of the entries that reach across them."""
    across = set()
    spans = _spans(rows, across)
    for _ in range(24):
        more = _reaching_across(rows, spans, across, lh)
        if not more:
            break
        across |= more
        spans = _spans(rows, across)
    return spans, across


_LONG_TABLE = 80


def _without_lines_around(rows, lh):
    """``(first, last + 1)`` of the rows that are the table itself, if lines with two parts
    ("Bill no. 12      Date 3 May") stand above it and hide where its columns are. Lines below
    stay in: nobody can tell them from a last item without an amount."""
    everything = 0, len(rows)
    multi = [r for r in rows if len(r) >= 2]
    if len(multi) < 4 or len(rows) > _LONG_TABLE:  # in a long table they do little, and it takes time
        return everything
    spans, across = _columns_and_exceptions(multi, lh)
    if len(spans) < 3 or not across:
        return everything
    used = [0] * len(spans)
    for r in multi:
        for i in {_nearest(c, spans) for c in r}:
            used[i] += 1

    def is_line(r):  # what ends in a figure may be an entry with a long description
        return len(r) < 2 or len(r) == 2 and not _NUMBERISH.match(r[1].text)

    def stands_out(part):
        return any(id(c) in across or used[_nearest(c, spans)] == 1 for r in part if len(r) == 2 for c in r)

    a, b = everything
    while a < len(rows) and is_line(rows[a]):
        a += 1
    a = a if stands_out(rows[:a]) else 0
    return (a, b) if sum(1 for r in rows[a:b] if len(r) >= 2) >= 3 else everything


def _nearest(cell, spans):
    """The number of the span a cell shares most with."""
    return max(range(len(spans)), key=lambda i: min(cell.x1, spans[i][1]) - max(cell.x0, spans[i][0]))


def _reaching_across(rows, spans, across, lh):
    """The entries that hide a gap between two columns, as a set of their ids.

    A gap is real if entries on its right stand in line, in at least two rows and in no
    fewer rows than have something written across it. Only what stands between those rows
    counts against it: the lines above and below a table say nothing about its columns."""
    if not spans:
        return set()
    apart = []  # two neighbours of one row that would share a cell, and the row's number
    for n, r in enumerate(rows):
        cells = [c for c in r if id(c) not in across]
        where = [_nearest(c, spans) for c in cells]
        apart += [(a, b, n) for a, b, i, j in zip(cells, cells[1:], where, where[1:]) if i == j]
    if len(apart) < 2:
        return set()
    known = all(a.words and b.words for a, b, _ in apart)
    space = _space(rows)
    best = None
    edges = sorted({v for a, b, _ in apart for v in (a.x1, b.x0)})
    for x in [(p + q) / 2 for p, q in zip(edges, edges[1:])]:
        here = [(b, n) for a, b, n in apart if a.x1 <= x <= b.x0]
        # "Bank charges" and "Cash sale": a space between words is no column, even in line.
        gaps = [b.x0 - a.x1 for a, b, n in apart if a.x1 <= x <= b.x0]
        if len(here) < 2 or _is_space(gaps, space, known, lh):
            continue
        right = [b for b, _ in here]
        over = {id(c): n for n, r in enumerate(rows) for c in r if id(c) not in across and c.x0 < x < c.x1}
        against = sum(1 for n in over.values() if apart[0][2] <= n <= apart[-1][2])
        level = max(_in_line([b.x0 for b in right], 0.35 * lh), _in_line([b.x1 for b in right], 0.35 * lh))
        if over and level >= max(2, against) and (best is None or (against, len(over), -level) < best[0]):
            best = (against, len(over), -level), set(over)
    return best[1] if best else set()


def _space(rows):
    """How wide a space between two words is in these entries, or 0 if none shows it. Figures do
    not count: several in one entry may be columns that were not told apart yet."""
    found = sorted(b[0] - a[1] for r in rows for c in r for a, b in zip(c.words or (), (c.words or ())[1:])
                   if b[0] > a[1] and a[2].isalpha() and b[2].isalpha())
    return found[len(found) // 4] if found else 0


def _is_space(gaps, space, known, lh) -> bool:
    """Are these gaps between neighbours nothing but the space between two words?"""
    if known and space:
        return _median(gaps) < 1.5 * space
    # Nothing to compare with: a space is narrow, and as wide in one row as in the next.
    if not known:  # the OCR takes words with a space between them in one piece
        return _median(gaps) < 0.25 * lh
    return _median(gaps) < 0.5 * lh or \
        _median(gaps) < lh and _in_line(gaps, 0.05 * lh) >= 0.8 * len(gaps)


def _spans(multi, across):
    """The stretches of x that hold entries, without regard to those in ``across``."""
    n = len(multi)
    multi = [[c for c in r if id(c) not in across] for r in multi]
    # A column boundary is a stretch of x that (almost) no row writes across.
    events = sorted({v for r in multi for c in r for v in (c.x0, c.x1)})
    allow = n // 10
    spans, start = [], None
    for a, b in zip(events, events[1:]):
        mid = (a + b) / 2.0
        covered = sum(1 for r in multi if any(c.x0 < mid < c.x1 for c in r))
        if covered > allow:
            if start is None:
                start = a
            end = b
        elif start is not None:
            spans.append((start, end))
            start = None
    if start is not None:
        spans.append((start, end))
    spans = _with_loners(multi, spans)
    # A sliver where two entries of neighbouring columns nearly meet is no column.
    used = {_nearest(c, spans) for r in multi for c in r} if spans else ()
    return [s for i, s in enumerate(spans) if i in used]


def _with_loners(rows, spans):
    """Add the columns that hold so few entries that they were taken for exceptions. An
    entry that stands clear of every column has one of its own: the only deposit in a
    long statement must not turn up among the withdrawals."""
    loners = sorted((c.x0, c.x1) for r in rows for c in r if all(
        min(c.x1, b) - max(c.x0, a) <= 0.2 * (c.x1 - c.x0) for a, b in spans))
    extra = []
    for a, b in loners:
        if extra and a < extra[-1][1]:
            extra[-1][1] = max(b, extra[-1][1])
        else:
            extra.append([a, b])
    if not extra or not spans:
        return spans
    out = []
    for a, b in extra:
        before = max((s[1] for s in spans if s[0] < a), default=a)
        after = min((s[0] for s in spans if s[0] >= a), default=b)
        out.append((max(a, before), min(b, after)))
    return sorted(spans + [s for s in out if s[0] < s[1]])


def _is_prose(words) -> bool:
    """A description in words, not a figure and not a row of titles: some of its words
    are written small, and it does not end in a figure."""
    return len(words) >= 3 and not _NUMBERISH.match(words[-1]) and \
        sum(1 for w in words[1:] if w[:1].islower()) >= (2 if len(words) > 3 else 1)


def _is_sentence(words) -> bool:
    """Several words with even spaces. One of them may begin where a column does."""
    spaces = [b[0] - a[1] for a, b in zip(words, words[1:])]
    return len(words) >= 4 and min(spaces) > 0 and max(spaces) <= 1.4 * min(spaces) and \
        _is_prose(" ".join(w[2] for w in words).split())


def _divided(cells, row, spans, lh):
    """Divide cells that were joined across a column boundary: pieces with a small gap
    are one entry only as long as the other rows do not show a column there."""
    if _is_rtl("".join(f.text for f in row)):
        return cells
    words = _words(row, lh)
    cuts, right = [], words[0][1]
    for w in words[1:]:
        # The entry in front may be the longest of its column and reach further.
        if w[0] - right >= 0.3 * lh and any(
                right < b and w[0] >= b - 0.05 * lh for b, _ in spans[1:]):
            cuts.append((right + w[0]) / 2)
        right = max(right, w[1])
    out = []
    for c in cells:
        inside = [x for x in cuts if c.x0 < x < c.x1]
        if not inside or _is_sentence([w for w in words if c.x0 <= (w[0] + w[1]) / 2 <= c.x1]):
            out.append(c)
            continue
        groups = {}
        for w in words:
            if c.x0 <= (w[0] + w[1]) / 2 <= c.x1:
                groups.setdefault(bisect_left(inside, (w[0] + w[1]) / 2), []).append(w)
        out += [_Cell(" ".join(w[2] for w in g), g[0][0], max(w[1] for w in g)) for g in groups.values()]
    return out


def _place(row, spans):
    """Put a row's cells into the table's columns."""
    out = [""] * len(spans)
    for c in row:
        i = _nearest(c, spans)
        under = [j for j, (a, b) in enumerate(spans) if c.x0 < (a + b) / 2 < c.x1]
        if len(under) > 1 and _is_prose(c.text.split()):
            # A description runs on to the right, and belongs to the column it begins in.
            i = next((j for j, (a, b) in enumerate(spans) if c.x0 < b), i)
        out[i] = (out[i] + " " + c.text).strip()
    return out


def format_rows(rows):
    """Pad cells so columns line up in a fixed-width font."""
    k = max(len(r) for r in rows)
    rows = [list(r) + [""] * (k - len(r)) for r in rows]
    widths = [min(MAX_PAD, max(len(r[i]) for r in rows)) for i in range(k)]
    right = []
    for i in range(k):
        body = [r[i] for r in rows[1:] if r[i]] or [r[i] for r in rows if r[i]]
        right.append(bool(body) and
                     sum(1 for t in body if _NUMBERISH.match(t)) >= 0.7 * len(body))
    out = []
    for r in rows:
        parts = [t.rjust(w) if rj else t.ljust(w)
                 for t, w, rj in zip(r, widths, right)]
        out.append("  ".join(parts).rstrip())
    return out


def _is_wrapped(cell, above, lh) -> bool:
    """Is this lone piece the next line of a cell in the row above? It then starts
    level with that cell and stops short of the next one."""
    for i, c in enumerate(above):
        if abs(c.x0 - cell.x0) < 0.8 * lh:
            return i + 1 >= len(above) or cell.x1 < above[i + 1].x0
    return False


def _find_tables(cell_rows, lh, ys):
    """Yield ``(start, end, spans)`` for runs of rows that form a table. ``ys`` are the
    heights of the rows on the page."""
    i, n = 0, len(cell_rows)
    while i < n:
        if len(cell_rows[i]) < 2:
            i += 1
            continue
        # Extend while rows have cells. In between there may be one lone piece of
        # any kind (a sub-heading), or several lines of a wrapped description.
        j, last = i + 1, i
        while j < n:
            if len(cell_rows[j]) >= 2:
                last = j
                j += 1
                continue
            k = j
            while k < n and len(cell_rows[k]) < 2 and k - last <= 8 and cell_rows[k] and \
                    _is_wrapped(cell_rows[k][0], cell_rows[last], lh):
                k += 1
            if k == j and j + 1 < n and len(cell_rows[j + 1]) >= 2:
                k = j + 1
            if k == j:
                break
            j = k
        found = None
        # A row well apart from those below, with cells of its own number, is something
        # else (the names under a chart), not the first row of their table.
        below = [b - a for a, b in zip(ys[i + 1:j], ys[i + 2:j])]
        if len(below) > 1 and ys[i + 1] - ys[i] > 1.8 * _median(below) and \
                len(cell_rows[i]) != len(cell_rows[i + 1]):
            i += 1
            continue
        a, b = _without_lines_around(cell_rows[i:j], lh)
        if a or b < j - i:
            spans = _table_columns(cell_rows[i + a:i + b], lh)
            if spans:
                yield i + a, i + b, spans
                i += b
                continue
        for end in range(j, i + 2, -1):
            spans = _table_columns(cell_rows[i:end], lh)
            if spans:
                found = (i, end, spans)
                break
        if found:
            yield found
            i = found[1]
        else:
            i += 1


# ---------------------------------------------------------------------------
# Public
# ---------------------------------------------------------------------------
def arrange(frags):
    """Turn positioned pieces of text into ordered ``Line`` objects."""
    frags = [f for f in frags if f.text and f.text.strip()]
    if not frags:
        return []
    # Lines running up or down the page would be taken into whatever row they pass.
    beside = [f for f in frags if f.sideways]
    if beside and len(beside) < len(frags):
        return arrange([f for f in frags if not f.sideways]) + [Line()] + [
            Line(f.text, f.confidence, [f]) for f in sorted(beside, key=lambda f: f.x0)]
    lh = _median([f.h for f in frags])
    out, table_no = [], 0
    for block in _blocks(frags, lh):
        rows = _rows(block)
        cell_rows = [_cells(r, lh) for r in _mark_tight_tables(rows, lh)]
        lines = []
        for row, cells in zip(rows, cell_rows):
            confs = [f.confidence for f in row if f.confidence is not None]
            lines.append(Line(
                text="    ".join(c.text for c in cells),
                confidence=min(confs) if confs else None,
                frags=row,
            ))
        for start, end, spans in _find_tables(cell_rows, lh, [_row_y(r) for r in rows]):
            placed = [_place(_divided(c, r, spans, lh) if len(c) > 1 or start < k < end - 1 else c, spans)
                      for k, (c, r) in enumerate(zip(cell_rows[start:end], rows[start:end]), start)]
            for ln, cells, text in zip(lines[start:end], placed, format_rows(placed)):
                ln.cells, ln.table, ln.text = cells, table_no, text
            table_no += 1

        ys = [_row_y(r) for r in rows]
        gaps = [b - a for a, b in zip(ys, ys[1:])]
        usual = _median([g for g in gaps if g < 3 * lh]) or 1.3 * lh
        if out and lines:
            out.append(Line())
        for i, ln in enumerate(lines):
            if i and gaps[i - 1] > max(1.5 * usual, 1.3 * lh) and (
                    ln.table is None or ln.table != lines[i - 1].table):
                out.append(Line())
            out.append(ln)
    return out


def tables_of(lines):
    """``[[row, ...], ...]`` - the cell grid of every table on a page, without empty rows."""
    out = {}
    for ln in lines:
        if ln.get("table") is not None and any(ln.get("cells") or []):
            out.setdefault(ln["table"], []).append(list(ln["cells"]))
    return [out[k] for k in sorted(out)]
