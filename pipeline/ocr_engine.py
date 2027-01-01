"""Local OCR engine: PP-OCRv6 on ONNX Runtime (CPU).

One page goes through four steps:

  1. Find the lines of text. Each comes back as a four-point box that may be tilted.
  2. Turn the page upright if it was scanned sideways or upside down.
  3. Read each line from a crop straightened along its own box.
  4. Measure the remaining tilt, from the rows across the page and from the print inside
     the lines, so that the layout step puts every amount into its row.

The page pixels are never rotated by a small angle: straightening each crop
individually keeps the glyphs sharp and cannot push text off the page edge.

The models for English and the other Latin-script languages (plus Chinese and
Japanese) come with the app or inside the ``rapidocr`` package, so they work
offline from the first run. Other scripts download one small recognition model
(about 10 MB) the first time they are used.

Choices below that look odd were measured, not guessed:
  * The tiny detector finds the same lines as the bigger one in a quarter of the
    time. The tiny recogniser is less accurate, so only fast mode uses it.
  * Lines are read one per thread, one thread per physical core. The library's
    default (batches of six on every logical core) took twice as long and three
    times the CPU for identical text.
  * No contrast boost, denoising, sharpening or black-and-white step: none of
    them changed the result, and denoising was the slowest part of a page.
"""

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Languages: code -> (label, recognition model). None = the bundled model.
# ---------------------------------------------------------------------------
LANGUAGES = {
    "en": ("English", None),
    "latin": ("French, German, Spanish and other Latin-script", None),
    "hi": ("Hindi, Marathi, Nepali (Devanagari)", "devanagari"),
    "ta": ("Tamil", "ta"),
    "te": ("Telugu", "te"),
    "ar": ("Arabic, Urdu, Persian", "arabic"),
    "ru": ("Russian and other Cyrillic", "cyrillic"),
    "el": ("Greek", "el"),
    "th": ("Thai", "th"),
    "ko": ("Korean", "korean"),
    "zh": ("Chinese", None),
    "ja": ("Japanese", None),
}
DEFAULT_LANG = "en"

# Longest side the detector sees. Bigger finds smaller print but costs time in
# proportion to the area.
DET_SIDE_MAX = 1536
DET_SIDE_FAST = 1280

_MODELS = Path(__file__).resolve().parent.parent / "models"
_TINY_DET = _MODELS / "PP-OCRv6_det_tiny.onnx"
_TINY_REC = _MODELS / "PP-OCRv6_rec_tiny.onnx"

# Lines the recogniser is less sure about than this are noise (specks, rules).
MIN_SCORE = 0.5
# ... except for a box that is plainly a whole line of print.
MIN_WIDE = 0.25

# Longer pictures than this (a scrolling screenshot) are looked at in pieces.
_LONG = 2.4

# A detected box this much taller than wide is a line of text on its side.
_TALL = 1.5

# Full-width punctuation the multilingual model sometimes emits in Latin text.
_FULLWIDTH = {c: chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)}
_FULLWIDTH.update({0x3000: " ", 0x3002: ".", 0x3001: ",", 0x2236: ":"})


_NUMBER_WITH_O = re.compile(r"(?<![^\s(\[])[\doO.,:/\-]*\d[\doO.,:/\-]*(?![^\s)\];%])")


_DATE_OR_TIME = re.compile(r"[oO]\d(?:[/.\-]\d{1,2}[/.\-]\d{2,4}|:\d\d(?::\d\d)?)[.,]?")


_AMOUNT = re.compile(r"\d{1,3}(?:,[\dO]{2,3})+(?:\.[\dO]{1,2})?[.,]?")


def fix_zeros(text: str) -> str:
    """Turn the letter o into a zero inside plain numbers, dates and phone numbers.

    Old-style numerals have a zero that looks just like a small o ("14/o8/2025").
    Only whole tokens made of digits and separators are touched, and only with two
    digits or more, so codes such as "O2", "2023B3O7H" or "o-ring" stay as read. A
    capital O that comes first is a letter in "O365" and "Flat 35/O"; it is a zero
    only where the rest leaves no doubt: an amount, a date, a time, a long number.
    """
    def fix(m):
        t = m.group(0)
        if not ("o" in t or "O" in t):
            return t
        if _AMOUNT.fullmatch(t):  # "1,OOO"
            return t.replace("O", "0")
        digits = sum(c.isdigit() for c in t)
        if digits < 2:
            return t
        t = t.replace("o", "0")
        if digits >= 9 or _DATE_OR_TIME.fullmatch(t):
            return t.replace("O", "0")
        out, number = "", False   # number: a digit came before in this group
        for i, c in enumerate(t):
            if c == "O":
                sep = t[i - 1:i]
                lead = i == 0 and t[1:2] in (".", ",") and t[2:3].isdigit()
                in_date = sep == "/" and t[i + 1:i + 2].isdigit() and out[-2:-1].isdigit()
                if number or lead or in_date or (sep in (".", ",", ":") and out[-2:-1].isdigit()):
                    c = "0"
            number = c.isdigit()
            out += c
        return out

    return _NUMBER_WITH_O.sub(fix, text)


# The full reader does not always know the rupee sign and puts a Chinese character, a
# yen or a euro there. Characters are written as code points on purpose.
_ODD_SIGN = re.compile("(?<!\\S)([{}-{}{}-{}{}{}]|[{}{}{}])\\s?(?=(\\d[\\d,]*(?:\\.\\d+)?)(?!\\S))".format(
    *map(chr, (0x2E80, 0x9FFF, 0xF900, 0xFAFF, 0x2260, 0x7B, 0xA5, 0xFFE5, 0x20AC))))
_LAKHS = re.compile(r"\d{1,2}(?:,\d\d)+,\d{3}(?:\.\d+)?")


def fix_rupee(text: str) -> str:
    """Put a rupee sign where a character that cannot belong there was read before an
    amount. Yen and euro are only doubted if the amount is grouped in lakhs."""
    def fix(m):
        foreign = ord(m[1]) >= 0x2E80 and ord(m[1]) != 0xFFE5
        if ord(m[1]) in (0x2260, 0x7B):  # an "unequal" sign, an opening brace
            foreign = "," in m[2]
        return chr(0x20B9) if foreign or _LAKHS.fullmatch(m[2]) else m[0]

    return _ODD_SIGN.sub(fix, text)


# "358,62,565": no way of writing amounts puts three figures before groups of two.
_ODD_GROUPS = re.compile(r"(?<![\d.,])\d{3,}(?:,\d\d)+,\d{3}(?![\d,])")


def is_odd_amount(text: str) -> bool:
    """An amount grouped in a way that does not exist: something was misread."""
    return bool(_ODD_GROUPS.search(text))


# On an English page this is an icon, not writing.
_ONLY_CJK = re.compile("[{}-{}{}-{}\\s]+".format(*map(chr, (0x2E80, 0x9FFF, 0xF900, 0xFAFF))))

# A dashed line. One dash, or three close together, are left alone: they stand for "nil".
_ONLY_DASHES = re.compile("(?:[-_{}]\\s*)+".format("".join(map(chr, (0x4E00, 0x30FC, 0x2013, 0x2014)))))

# The small reader takes a rupee sign for a digit: "384,743" for 84,743. Of 2,160
# amounts, 297 got a 3 in front, 17 a 7 and one a 2. The full reader never did that.
_MAYBE_RUPEE = re.compile(r"(?<![\d.,/:\-])[237][\d,]{2}")

_RUN_TOGETHER = re.compile(r"(?<!\S)(?:\d[\d,]*\.\d\d){2,}(?!\S)")


def part_amounts(text: str) -> str:
    """Put the space back between amounts of neighbouring columns that were read as one:
    "12,54,378.0019,02,574.00". With a comma in it, that cannot be a single number."""
    def fix(m):
        t = m.group(0)
        return " ".join(re.findall(r"\d[\d,]*\.\d\d", t)) if "," in t else t

    return _RUN_TOGETHER.sub(fix, text)


@dataclass
class OCRLine:
    """One recognised line. ``box`` is four (x, y) corners in the picture it was read from."""

    text: str
    confidence: float
    box: np.ndarray
    # Axis-aligned position after turning the page upright and removing tilt.
    rect: tuple = (0.0, 0.0, 0.0, 0.0)
    # The line runs up or down a page that is otherwise upright (a chart's label).
    sideways: bool = False


@dataclass
class OCRPage:
    lines: list = field(default_factory=list)
    rotation: int = 0      # degrees clockwise the page was turned (0/90/180/270)
    skew: float = 0.0      # remaining tilt in degrees
    width: float = 0.0     # size of the upright page, in input pixels
    height: float = 0.0


def supported(lang: str) -> bool:
    return lang in LANGUAGES


def _cores() -> int:
    """Physical cores, near enough. Hyper-threads only add contention here."""
    logical = os.cpu_count() or 2
    return max(1, min(8, logical // 2 if logical > 2 else logical))


def _crop(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Straighten one text line out of the page."""
    p = quad.astype(np.float32)
    w = int(round(max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3]))))
    h = int(round(max(np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2]))))
    w, h = max(w, 2), max(h, 2)
    # Work only on the part of the page around the line: warping from a small
    # patch is much cheaper than from a full-resolution page.
    x0, y0 = np.floor(p.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(p.max(axis=0)).astype(int) + 3
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.full((h, w, 3), 255, np.uint8)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(p - np.array([x0, y0], np.float32), dst)
    return cv2.warpPerspective(
        img[y0:y1, x0:x1], m, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


def _stacked(crop: np.ndarray) -> list:
    """``[(start, end, shape), ...]`` of the entries of a tall box, if it plainly holds
    several: much alike in height and well apart. Start and end are shares of its
    height, ``shape`` is height by width of the print. Else an empty list."""
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16)
    if np.ptp(grey) < 40:
        return []
    marks = np.abs(grey - np.median(grey)) > 0.4 * np.ptp(grey)
    ink = marks.any(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ink.astype(np.int8), [0]])))
    parts = []
    for a, b in zip(edges[::2], edges[1::2]):
        if parts and a - parts[-1][1] < 0.12 * crop.shape[1]:
            parts[-1][1] = b  # the dot of an i, a broken stroke
        else:
            parts.append([a, b])
    # The edge of the box may cut through a neighbour above or below.
    most = max((b - a for a, b in parts), default=0)
    parts = [(a, b) for a, b in parts
             if b - a >= 0.6 * most or (a > 0 and b < crop.shape[0])]
    if len(parts) < 2:
        return []
    tall = [b - a for a, b in parts]
    gaps = [n[0] - p[1] for p, n in zip(parts, parts[1:])]
    if min(tall) < 0.6 * max(tall) or min(gaps) < 0.4 * max(tall) or max(tall) < 0.3 * crop.shape[1]:
        return []
    room, h = 0.25 * min(gaps), crop.shape[0]
    shapes = [(b - a) / max(1, np.ptp(np.flatnonzero(marks[a:b].any(axis=0))) + 1) for a, b in parts]
    return [(max(0.0, a - room) / h, min(h, b + room) / h, s) for (a, b), s in zip(parts, shapes)]


def _turn_points(pts: np.ndarray, turn: int, w: int, h: int) -> np.ndarray:
    """Where points of a ``w`` x ``h`` image land after the image is turned
    ``turn`` degrees clockwise."""
    x, y = pts[..., 0], pts[..., 1]
    if turn == 90:
        return np.stack([h - y, x], axis=-1)
    if turn == 180:
        return np.stack([w - x, h - y], axis=-1)
    if turn == 270:
        return np.stack([y, w - x], axis=-1)
    return pts


def _side_lengths(quads: np.ndarray):
    w = np.linalg.norm(quads[:, 1] - quads[:, 0], axis=1)
    h = np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1)
    return np.maximum(w, 1e-3), np.maximum(h, 1e-3)


def _same_line(p, q, axis) -> bool:
    """Do two boxes lie one behind the other, looking along ``axis``?"""
    a, b = p[:, 1 - axis], q[:, 1 - axis]
    # Where they meet, so that a tilted line still counts as one.
    if axis == 0:
        a, b = np.array([p[1], p[2]])[:, 1], np.array([q[0], q[3]])[:, 1]
    else:
        a, b = np.array([p[2], p[3]])[:, 0], np.array([q[0], q[1]])[:, 0]
    both = min(a.max(), b.max()) - max(a.min(), b.min())
    return both > 0.5 * max(1.0, min(a.max() - a.min(), b.max() - b.min()))


def _merge_overlap(old, new, axis, lo, hi):
    """Merge what was found in two overlapping pieces, ``lo`` to ``hi`` being the part
    they share: drop the worse copy of lines found twice, and put a line together
    that runs on from one piece into the next.

    Compares the boxes as they lie. The upright rectangles around two neighbouring
    lines overlap as soon as the page is tilted, and whole lines were lost to that.
    """
    keep_old, keep_new = np.ones(len(old), bool), np.ones(len(new), bool)
    old, new = np.asarray(old, np.float32), np.asarray(new, np.float32)
    area_old = [cv2.contourArea(p) for p in old]
    for j, q in enumerate(new):
        # Cut off by the edge of its piece? Then its first half was cut there too.
        thick = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]))
        if q[:, axis].min() < lo + 0.6 * thick:
            for i, p in enumerate(old):
                if keep_old[i] and p[:, axis].max() > hi - 0.6 * thick and \
                        p[:, axis].min() < lo and _same_line(p, q, axis):
                    # Corners run top left, top right, bottom right, bottom left.
                    q = new[j] = np.stack([p[0], q[1], q[2], p[3]] if axis == 0 else
                                          [p[0], p[1], q[2], q[3]])
                    keep_old[i] = False
        if q[:, axis].min() > hi + 2:
            continue
        area = cv2.contourArea(q)
        for i, p in enumerate(old):
            if not keep_old[i] or (p.min(axis=0) > q.max(axis=0)).any() \
                    or (q.min(axis=0) > p.max(axis=0)).any():
                continue
            if cv2.intersectConvexConvex(p, q)[0] > 0.3 * min(area, area_old[i]):
                if area_old[i] >= area:
                    keep_new[j] = False
                    break
                keep_old[i] = False
    return old[keep_old], new[keep_new]


def measure_skew(quads: np.ndarray, crops=(), texts=()) -> float:
    """Tilt in degrees, measured from the detected lines themselves, so page shape and
    white space cannot influence it. ``crops`` are the pictures of the lines, ``texts``
    what was read in them.

    The rows across the page say it, unless the print inside the lines knows better: two
    lists side by side that are not level look like the rows of a tilted page."""
    rows, (printed, spread) = _skew_of_rows(quads), _skew_of_print(quads, crops)
    if printed is None or abs(rows - printed) <= spread:
        return rows
    # Words written by hand often climb or sink while their rows are level. Where there are
    # figures to lose, the rows have to hold together at the tilt of the print as well.
    figures = sum(1 for t in texts if _FIGURE.fullmatch(t))
    if figures > 0.2 * len(texts) and _in_rows(quads, printed) < 0.5 * _in_rows(quads, rows):
        return rows
    return printed


_FIGURE = re.compile(r"[^A-Za-z]*\d[^A-Za-z]*")


def _in_rows(quads: np.ndarray, angle: float) -> float:
    """How many pairs of boxes stand in one row at this tilt, or nearly this."""
    w, h = _side_lengths(quads)
    flat = np.flatnonzero(w > 0.8 * h)[:400]
    centre, height = quads[flat].mean(axis=1), float(np.median(h[flat])) if len(flat) else 1.0
    a, b = np.triu_indices(len(flat), 1)
    dx, dy = (centre[b] - centre[a]).T
    dx, dy = dx[np.abs(dx) > 2 * height], dy[np.abs(dx) > 2 * height]
    return max(float(np.exp(-((dy - dx * np.tan(np.radians(angle + d))) / (0.15 * height)) ** 2).sum())
               for d in (-0.1, -0.05, 0.0, 0.05, 0.1))


def _heads_and_feet(crop: np.ndarray) -> np.ndarray:
    """``[(x, head, foot), ...]`` of the characters in the picture of a line: where each
    one starts and ends from top to bottom, in fractions of a pixel."""
    grey = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = np.abs(grey.astype(np.float32) - np.median(grey))
    dark, h = np.percentile(ink, 98), len(grey)
    if dark < 30:
        return np.zeros((0, 3))
    ink = np.minimum(ink / dark, 1.0)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (ink.max(axis=0) > 0.5).astype(np.int8), [0]])))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        # Letters that have grown together, or hang from one line, are looked at in pieces.
        for c in np.array_split(np.arange(a, b), max(1, round((b - a) / (0.6 * h)))):
            m = ink[:, c[0]:c[-1] + 1].max(axis=1)
            on = np.flatnonzero(m > 0.5)
            # Not what the edge of the box cuts through, and no points or dashes.
            if len(on) < 0.25 * h or on[0] == 0 or on[-1] == h - 1:
                continue
            u, v = on[0], on[-1]
            out.append(((c[0] + c[-1]) / 2, u - (m[u] - 0.5) / (m[u] - m[u - 1]),
                        v + (m[v] - 0.5) / (m[v] - m[v + 1])))
    return np.array(out).reshape(-1, 3)


# Only even, typed print has a say: this share of the pairs of its characters stands in line.
# Words written by hand climb or sink a little, however level their rows are.
_IN_LINE = 0.59
_FEW_PAIRS = 60
_FEW_IN_PART = 20  # a strip or a third of the page with fewer pairs has no say


def _skew_of_print(quads: np.ndarray, crops) -> tuple:
    """``(tilt, spread)``: the tilt at which the characters of each line stand level, and by
    how much it differs over the page, from top to foot and from left to right. ``(None, 0)``
    if the print cannot tell.

    Only characters of the same line are compared, so it does not matter how the lines lie
    to each other. The boxes of short lines only know their tilt to a degree or two.

    The spread is large in a photo taken from the side, where the lines run together, on
    paper that curls or bulges, and in uneven handwriting. No single tilt of the print is
    right then.
    """
    if not len(crops):
        return None, 0.0
    w, h = _side_lengths(quads)
    flat = np.flatnonzero(w > 2 * h)
    v = (quads[:, 1] - quads[:, 0]) + (quads[:, 2] - quads[:, 3])
    own = np.arctan2(v[:, 1], v[:, 0])
    pairs = []
    for i in flat[np.argsort(-w[flat])][:60]:
        e = _heads_and_feet(crops[i])
        e = e[np.unique(np.linspace(0, len(e) - 1, min(len(e), 24)).round().astype(int))]
        a, b = np.triu_indices(len(e), 1)
        far = e[b, 0] - e[a, 0] > h[i]
        d, x = (e[b] - e[a])[far], quads[i, 0, 0] + (e[a, 0] + e[b, 0])[far] / 2
        c, s = np.cos(own[i]), np.sin(own[i])
        for k in (1, 2):
            pairs.append(np.stack([d[:, 0] * c - d[:, k] * s, d[:, 0] * s + d[:, k] * c,
                                   np.full(len(d), h[i]), x, np.full(len(d), quads[i, :, 1].mean())]))
    dx, dy, size, x, y = np.concatenate(pairs or [np.zeros((5, 0))], axis=1)
    middle = np.degrees(np.median(own[flat])) if len(flat) else 0.0
    if len(dx) < _FEW_PAIRS or abs(middle) > 30:
        return None, 0.0
    angles = middle + np.linspace(-4, 4, 161)
    left, right = quads[flat, :, 0].min(), quads[flat, :, 0].max()
    strip = ((x - left) / max(right - left, 1.0) * 5).clip(0, 4).astype(int)
    third = np.searchsorted(np.sort(y), y) * 3 // len(y)
    strips, thirds = np.zeros((5, len(angles))), np.zeros((3, len(angles)))
    for i, s in enumerate(np.tan(np.radians(angles))):
        # A long way counts for more: it tells the angle better.
        good = dx * np.exp(-((dy - dx * s) / (0.06 * size)) ** 2)
        strips[:, i], thirds[:, i] = np.bincount(strip, good, 5), np.bincount(third, good, 3)
    if thirds.sum(axis=0).max() < _IN_LINE * dx.sum():
        return None, 0.0
    strips, thirds = (angles[part[np.bincount(where, minlength=len(part)) >= _FEW_IN_PART].argmax(axis=1)]
                      for part, where in ((strips, strip), (thirds, third)))
    if not len(strips) or not len(thirds):
        return None, 0.0
    return float(np.median(strips)), float(max(np.ptp(strips), np.ptp(thirds)))


def _skew_of_rows(quads: np.ndarray) -> float:
    """The tilt at which the lines fall into rows.

    The angle of a long line is a good first guess. That of a short box is not: it
    comes in steps of a degree or so, and a table of short entries was "straightened"
    until its amounts stood on the wrong rows. So the guess is corrected by the angle
    at which the middles of the boxes fall into rows across the page.
    """
    if len(quads) == 0:
        return 0.0
    w, h = _side_lengths(quads)
    good = w > 4 * h
    guess = 0.0
    if good.any():
        q, wide = quads[good], w[good]
        v = (q[:, 1] - q[:, 0]) + (q[:, 2] - q[:, 3])
        ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        order = np.argsort(ang)
        cum = np.cumsum(wide[order])
        guess = float(ang[order][np.searchsorted(cum, cum[-1] / 2.0)])
        if abs(guess) > 30:
            return 0.0

    # How far off can it be? One pixel at the end of a box, judged by the longest few.
    ratio = float(np.median(np.sort(w / h)[::-1][:5]))
    reach = min(2.6, 9.7 / ratio + 0.2) if ratio < 20 else 0.3
    flat = np.flatnonzero(w > 0.8 * h)[:400]
    if len(flat) < 4:
        return guess
    centre, height = quads[flat].mean(axis=1), float(np.median(h[flat]))
    a, b = np.triu_indices(len(flat), 1)
    dx, dy = (centre[b] - centre[a]).T
    far = np.abs(dx) > 2 * height
    near = far & (np.abs(dy - dx * np.tan(np.radians(guess))) <
                  np.abs(dx) * np.tan(np.radians(reach + 0.2)) + height)
    dx, dy = dx[near], dy[near]
    if len(dx) < 3:
        return guess

    def in_rows(angles):
        off = dy - dx * np.tan(np.radians(angles))[:, None]
        # Of two angles that do nearly as well, the one closer to the guess: in a table
        # with two columns, each entry also lines up with the next row's.
        return np.exp(-(off / (0.15 * height)) ** 2).sum(axis=1) * (
            1 - 0.15 * np.abs(angles - guess) / reach)

    angles = guess + np.linspace(-reach, reach, 2 * int(np.ceil(reach / 0.08)) + 1)
    score = in_rows(angles)
    best = float(angles[int(np.argmax(score))])
    if score.max() < 3 or score.max() < 1.05 * in_rows(np.array([guess]))[0]:
        return guess
    fine = best + np.linspace(-0.08, 0.08, 17)
    return float(fine[int(np.argmax(in_rows(fine)))])


class OCREngine:
    """Thread-safe wrapper: one detector per size, one recogniser per script."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._det = {}
        self._rec = {}
        self._pool = ThreadPoolExecutor(_cores(), thread_name_prefix="ocr-line")

    # -- models -------------------------------------------------------------
    @staticmethod
    def _params(threads: int, **extra) -> dict:
        params = {
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        params.update(extra)
        return params

    def _detector(self, side: int):
        det = self._det.get(side)
        if det is None:
            from rapidocr import RapidOCR

            extra = {"Det.limit_side_len": side, "Det.limit_type": "max",
                     "Det.unclip_ratio": 1.6, "Det.box_thresh": 0.5}
            if _TINY_DET.exists():
                extra["Det.model_path"] = str(_TINY_DET)
            det = self._det[side] = RapidOCR(
                params=self._params(_cores(), **extra))._load_det_model()
        return det

    def _recogniser(self, lang: str, fast: bool = False):
        if lang not in LANGUAGES:
            raise ValueError("Unsupported language: {}".format(lang))
        script = LANGUAGES[lang][1]
        # The tiny model knows fewer characters, so it only stands in for Latin.
        if fast and lang in ("en", "latin") and _TINY_REC.exists():
            script = "tiny"
        rec = self._rec.get(script)
        if rec is None:
            from rapidocr import RapidOCR
            from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

            extra = {"Rec.rec_batch_num": 1}
            if script == "tiny":
                extra["Rec.model_path"] = str(_TINY_REC)
            elif script is not None:
                extra.update({
                    "Rec.lang_type": LangRec(script),
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.model_type": ModelType.MOBILE,
                })
            try:
                rec = RapidOCR(params=self._params(1, **extra))._load_rec_model()
            except Exception as exc:
                raise RuntimeError(
                    "Could not load the reading model for {}. It downloads once "
                    "(about 10 MB), so check your internet connection and try "
                    "again.".format(LANGUAGES[lang][0])
                ) from exc
            self._rec[script] = rec
        return rec

    def warmup(self, lang: str = DEFAULT_LANG) -> None:
        """Load the models ahead of the first page. Never raises."""
        try:
            with self._lock:
                self._detector(DET_SIDE_MAX)
                self._recogniser(lang)
        except Exception:
            pass

    # -- steps --------------------------------------------------------------
    def _detect(self, img: np.ndarray, side: int) -> np.ndarray:
        """Four-point boxes, shape (n, 4, 2)."""
        h, w = img.shape[:2]
        if max(h, w) <= max(_LONG * min(h, w), side):
            return self._detect_one(img, side)
        # Shrinking a very long picture to fit would make its print unreadable.
        step = max(int(1.5 * min(h, w)), side)  # no longer than can be seen in full size
        lap = step // 5
        found = np.zeros((0, 4, 2), np.float32)
        start, end = 0, max(h, w)
        while start < end:
            stop = min(end, start + step)
            if end - stop < step // 3:
                stop = end
            part = img[start:stop] if h > w else img[:, start:stop]
            q = self._detect_one(part, side)
            axis = 1 if h > w else 0
            q[..., axis] += start
            if start and len(q):
                # In the overlap, a line cut by one piece is whole in the other.
                q = q[q[..., axis].min(axis=1) > start + 2] if not len(found) else q
                found, q = _merge_overlap(found, q, axis, start, start + lap)
            found = np.concatenate([found, q])
            if stop == end:
                break
            start = stop - lap
        return found

    def _detect_one(self, img: np.ndarray, side: int) -> np.ndarray:
        # Shrink the page here, averaging pixels. The library's own resize skips
        # pixels instead; the speckle that causes made it cut lines short.
        scale = min(1.0, side / max(img.shape[:2]))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # Very small images are padded, so that the network always has some
        # background around the text.
        pad = 0
        if min(img.shape[:2]) < 64:
            pad = 32
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))
        out = self._detector(side)(img)
        if out.boxes is None or len(out.boxes) == 0:
            return np.zeros((0, 4, 2), np.float32)
        return (np.asarray(out.boxes, np.float32) - pad) / scale

    def _read(self, crops: list, lang: str, fast: bool = False) -> list:
        """[(text, score)] for each crop, in order."""
        if not crops:
            return []
        from rapidocr.ch_ppocr_rec.typings import TextRecInput

        model = self._recogniser(lang, fast)

        def one(crop):
            out = model(TextRecInput(img=[crop], return_word_box=False))
            text = str(out.txts[0] or "")
            if lang in ("en", "latin"):
                text = fix_rupee(part_amounts(fix_zeros(text.translate(_FULLWIDTH))))
                if _ONLY_DASHES.fullmatch(text.strip()):
                    text = "-" * len("".join(text.split()))
            score = float(out.scores[0])
            if is_odd_amount(text) or (lang in ("en", "latin") and _ONLY_CJK.fullmatch(text.strip())):
                score = min(score, 0.5)  # to be checked by eye
            return text.strip(), score

        # Longest first, so that no thread is left finishing a long line alone.
        order = sorted(range(len(crops)), key=lambda i: -crops[i].shape[1] / crops[i].shape[0])
        res = [None] * len(crops)
        for i, r in zip(order, self._pool.map(one, [crops[i] for i in order])):
            res[i] = r
        return res

    def _unstack(self, img, quads, lang, fast):
        """Divide tall boxes that hold several short entries, one below the other. Such a
        column of figures would be read as one line running up the page."""
        out = []
        for q in quads:
            w, h = (float(v[0]) for v in _side_lengths(q[None]))
            parts = _stacked(_crop(img, q)) if h > _TALL * w else []
            if len(parts) > 1:
                tl, tr, br, bl = q
                new = [np.stack([tl + a * (bl - tl), tr + a * (br - tr),
                                 tr + b * (br - tr), tl + b * (bl - tl)]) for a, b, _ in parts]
                read = self._read([_crop(img, p) for p in new], lang, fast)
                # A figure is about 1.4 times as high as wide, two side by side half
                # that. Figures lying on their side are wider than high.
                upright = np.median([shape * len(t) for (_, _, shape), (t, _) in zip(parts, read)]) > 1.0
                if upright and all(t for t, _ in read) and np.mean([s for _, s in read]) > 0.85:
                    out += new
                    continue
            out.append(q)
        return np.stack(out)

    def _read_lines(self, crops: list, lang: str, fast: bool):
        """Like ``_read``, but a crop that is taller than wide is tried upright and
        on either side: it may be a "1", or a line of text running up the page.
        Also returns which ones were read on their side: ``{index: quarter turns}``."""
        read, sideways = self._read(crops, lang, fast), {}
        if fast and lang in ("en", "latin"):
            again = [i for i, (t, _) in enumerate(read) if _MAYBE_RUPEE.search(t)]
            for i, r in zip(again, self._read([crops[i] for i in again], lang)):
                read[i] = r if r[0] else read[i]
        tall = [i for i, c in enumerate(crops) if c.shape[0] > _TALL * c.shape[1]]
        left, right = (self._read([cv2.rotate(crops[i], code) for i in tall], lang, fast)
                       for code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE))
        for i, a, b in zip(tall, left, right):
            # The wrong way round, some characters are not recognised at all.
            best, quarter = (a, 3) if a[1] * len(a[0]) >= b[1] * len(b[0]) else (b, 1)
            if len(best[0]) > 1 and best[1] > read[i][1] + 0.05:
                read[i], sideways[i] = best, quarter
        return read, sideways

    def _find_turn(self, img: np.ndarray, quads: np.ndarray, lang: str, fast: bool) -> int:
        """Degrees clockwise that make the page read normally.

        The shape of the lines suggests it, and reading a few of them decides.
        Only clearly elongated boxes have a say: a column of single digits is made
        of tall boxes on a page that is perfectly upright.
        """
        w, h = _side_lengths(quads)
        long_side = np.maximum(w, h)
        voters = long_side > 2.5 * np.minimum(w, h)
        sideways = bool(voters.any()) and \
            long_side[voters & (h > w)].sum() > 0.6 * long_side[voters].sum()
        pool = np.flatnonzero(voters & (h > w) if sideways else voters)
        if not len(pool):
            pool = np.arange(len(quads))
        ratio = np.minimum(np.maximum(w / h, h / w), 12.0)

        def pick(among):
            out = []
            for i in among[np.argsort(-ratio[among])][:6]:
                c = _crop(img, quads[i])
                keep = int(min(c.shape[:2]) * 14)  # very long lines tell no more
                out.append(c[:keep, :keep])
            return out

        crops = pick(pool)

        def total(code):
            turned = crops if code is None else [cv2.rotate(c, code) for c in crops]
            res = self._read(turned, lang, fast)
            chars = max(1, sum(len(t) for t, _ in res))
            return (sum(s * len(t) for t, s in res if s >= MIN_SCORE),
                    sum(s * len(t) for t, s in res) / chars)

        as_is, sure = total(None)
        if not sideways and sure >= 0.93:
            return 0
        options = ({90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
                   if sideways else {180: cv2.ROTATE_180})
        best, turn = max((total(code)[0], t) for t, code in options.items())
        if best <= 1.15 * as_is:
            return 0
        rest = np.setdiff1d(np.arange(len(quads)), pool)
        if sideways and len(rest):
            # One long label up the side of a chart must not turn all its figures.
            # Every line has one voice here, however long it is.
            others = pick(rest)

            def voices(code):
                return sum(s * min(len(t), 4) for group in (crops, others) for t, s in self._read(
                    [cv2.rotate(c, code) for c in group] if code is not None else group, lang, fast)
                    if s >= MIN_SCORE)

            if voices(options[turn]) <= voices(None):
                return 0
        return turn

    # -- public -------------------------------------------------------------
    def read_page(self, img_bgr: np.ndarray, *, lang: str = DEFAULT_LANG,
                  fast: bool = False, reader=None) -> OCRPage:
        """Read every line on a page, whichever way up it was scanned.

        ``reader`` replaces the recogniser: a function from line images to their
        texts."""
        if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
            return OCRPage()
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        with self._lock:
            return self._read_page(img_bgr, lang, fast, reader)

    def _read_page(self, img, lang, fast, reader) -> OCRPage:
        side = DET_SIDE_FAST if fast else DET_SIDE_MAX
        quads = self._detect(img, side)
        turn = self._find_turn(img, quads, lang, fast) if len(quads) else 0
        if turn:
            img = cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                   270: cv2.ROTATE_90_COUNTERCLOCKWISE}[turn])
            # Look again: lines on their side are often found in pieces.
            quads = self._detect(img, side)

        page = OCRPage(rotation=turn, width=float(img.shape[1]), height=float(img.shape[0]))
        if not len(quads):
            return page
        if reader is None:
            quads = self._unstack(img, quads, lang, fast)
        crops = [_crop(img, q) for q in quads]
        read, sideways = (([(t, 1.0) for t in reader(crops)], {}) if reader else
                          self._read_lines(crops, lang, fast))

        page.skew = measure_skew(quads, crops, [text for text, _ in read])
        a = np.radians(-page.skew)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        centre = np.array([page.width / 2.0, page.height / 2.0])
        back = (360 - turn) % 360
        for i, (q, (text, score)) in enumerate(zip(quads, read)):
            w, h = (float(v[0]) for v in _side_lengths(q[None]))
            # Specks and stains are "read" with next to no confidence. A line that
            # is clearly a line is kept however doubtful, to be checked by eye.
            if not text or score < (MIN_WIDE if w > 3 * h and len(text) > 2 else MIN_SCORE):
                continue
            if lang in ("en", "latin") and w > 6 * h and _ONLY_DASHES.fullmatch(text):
                continue
            flat = (q - centre) @ rot.T + centre
            x0, y0 = flat.min(axis=0)
            x1, y1 = flat.max(axis=0)
            # The first corner is where the first letter is.
            q = np.roll(q, sideways.get(i, 0), axis=0)
            page.lines.append(OCRLine(
                text=text, confidence=score,
                box=_turn_points(q, back, img.shape[1], img.shape[0]),
                rect=(float(x0), float(y0), float(x1), float(y1)),
                sideways=i in sideways,
            ))
        return page


engine = OCREngine()
