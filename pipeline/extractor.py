"""Decide how to read each page, and read it.

A page's own text is always preferred: it is exact and instant. But it is only
taken as the whole truth if it explains everything printed on the page. Each page
is drawn small, the places covered by its own text are masked out, and if anything
that could be writing is left over, that part is read by OCR as well.

  * no usable text                  -> read the whole page image
  * text, and nothing left over     -> the text alone
  * text, and writing left over     -> the text plus the lines it does not cover
  * a nonsense or outdated layer    -> ignore it and read the image

Every function here touches PyMuPDF and must run on the PDF worker thread.
"""

import hashlib
from collections import OrderedDict
from dataclasses import replace

import cv2
import fitz  # type: ignore
import numpy as np

from pipeline import layout, textlayer
from pipeline.layout import Frag
from pipeline.ocr_engine import engine

DPI_MAX = 300
DPI_FAST = 220

# Never render more pixels than this (a Letter page at 300 DPI is 8.4 million). A
# phone photo saved as a PDF can claim to be five feet tall; at 300 DPI that is a
# gigabyte of pixels carrying no more detail than the photo had.
MAX_PIXELS = 10_500_000
MAX_SIDE_PX = 14_000
MIN_SIDE_PX = 1000


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def safe_zoom(rect, dpi: float, pixels: int = MAX_PIXELS) -> float:
    """Zoom for ``dpi``, reduced if the picture would become too large."""
    w, h = max(rect.width, 1.0), max(rect.height, 1.0)
    return min(dpi / 72.0, (pixels / (w * h)) ** 0.5, MAX_SIDE_PX / max(w, h))


def _pixels(page, zoom: float, clip=None) -> np.ndarray:
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False,
                          colorspace=fitz.csRGB, clip=clip)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)
    arr = arr[:, :pix.width * 3].reshape(pix.height, pix.width, 3)
    return np.ascontiguousarray(arr[:, :, ::-1])


def render_page_image(page, dpi: int) -> np.ndarray:
    """The page as a BGR image."""
    return _pixels(page, safe_zoom(page.rect, dpi))


def _ocr_zoom(page, layer, mode: str) -> float:
    dpi = DPI_MAX if mode == "max" else DPI_FAST
    r = page.rect
    zoom = safe_zoom(r, dpi)
    if layer.chars == 0 and len(layer.images) == 1 and textlayer.picture_share(layer) > 0.8:
        # The page is one scanned picture: rendering beyond its own resolution
        # only makes the same pixels bigger.
        try:
            info = page.get_image_info()
            info = max(info, key=lambda i: i["width"] * i["height"])
            b = fitz.Rect(info["bbox"])  # the page may be rotated; compare long sides
            native = max(info["width"], info["height"]) / max(b.width, b.height, 1.0)
            zoom = min(zoom, max(native, 150 / 72.0 if max(r.width, r.height) < 1100 else 0.5))
        except Exception:
            pass
    longest = max(r.width, r.height, 1.0)
    return max(zoom, min(MIN_SIDE_PX / longest, 600 / 72.0))


def _is_blank(img: np.ndarray) -> bool:
    # Smoothing hides single noisy pixels but not a letter, however lonely.
    grey = cv2.blur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3))
    lo, hi, _, _ = cv2.minMaxLoc(grey)
    return hi - lo < 24


# ---------------------------------------------------------------------------
# What does the page's own text leave unexplained?
# ---------------------------------------------------------------------------
class _Leftover:
    """Marks on the page that its own text does not account for."""

    def __init__(self, share: float, areas, looks, edges, zoom, images) -> None:
        self.share = share   # how much of the page they are spread over (0..1)
        self.areas = areas   # the parts of the page that hold them, top to bottom
        self.looks = looks   # for each part, a fingerprint of what is drawn there
        self._edges, self._zoom, self._images = edges, zoom, images

    def holds(self, quad, page_rect) -> bool:
        """Is something read at this place really one of the marks? It is not if there
        is only a border, which the reader takes for a 1 or an l."""
        x0, y0 = quad.min(axis=0)
        x1, y1 = quad.max(axis=0)
        x, y = (x0 + x1) / 2 / page_rect.width, (y0 + y1) / 2 / page_rect.height
        if any(a <= x <= c and b <= y <= d for a, b, c, d in self._images):
            return True  # print in a picture may be too pale to show among the marks
        z = self._zoom
        part = self._edges[max(0, int(y0 * z)):int(y1 * z) + 1, max(0, int(x0 * z)):int(x1 * z) + 1]
        return part.size > 0 and cv2.countNonZero(part) >= 0.1 * part.size

    @property
    def area(self):
        """One rectangle around everything."""
        out = fitz.Rect(self.areas[0])
        for a in self.areas[1:]:
            out |= a
        return out


# Marks closer together than this many points are read as one picture.
_NEAR = 36
_MAX_AREAS = 8


def _group(rects, near):
    """Join rectangles (x0, y0, x1, y1) that are closer together than ``near``."""
    groups = []
    for r in rects:
        r = list(r)
        while True:
            hit = next((g for g in groups if r[0] - g[2] < near and g[0] - r[2] < near
                        and r[1] - g[3] < near and g[1] - r[3] < near), None)
            if hit is None:
                break
            groups.remove(hit)
            r = [min(r[0], hit[0]), min(r[1], hit[1]), max(r[2], hit[2]), max(r[3], hit[3])]
        groups.append(r)
    return sorted(groups, key=lambda g: (g[1], g[0]))


def _is_stripe(img, known, x, y, w, h, least=40):
    """Does this strip look the same along its length, but for a few places? Borders
    do, single or double, and so do the edges of shaded boxes. Writing changes with
    every stroke. Places where ``known`` words touch the strip do not count; None if
    they leave too little to tell."""
    strip = img[y:y + h, x:x + w].astype(np.int16)
    free = known[y:y + h, x:x + w] == 0
    if h > w:
        strip, free = strip.transpose(1, 0, 2), free.T
    columns = np.flatnonzero(free.all(axis=0))
    if len(columns) < least:
        return None
    steps = np.abs(np.diff(strip[:, columns], axis=1)).max(axis=(0, 2)) > 24
    return int(steps.sum()) <= 4 + 0.03 * len(columns)


def _rules(img, known, full, unread):
    """Mask of ruled lines and table borders, which are not writing.

    ``full`` has every edge on the page, ``unread`` only those outside known text.
    Looking in ``full`` keeps an underline in one piece. The top and bottom edges
    of small print make long unbroken runs too, but there the rest of the letters
    lies right beside the run; a rule has empty space on both sides.
    """
    out = np.zeros_like(full)
    for along in ((1, 45), (45, 1)):
        runs = cv2.morphologyEx(full, cv2.MORPH_OPEN, np.ones(along, np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
        for x, y, w, h, _ in stats[1:n]:
            stripe = _is_stripe(img, known, x, y, w, h) if min(w, h) <= 16 else None
            if stripe:
                out[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 1
                continue
            if min(w, h) > 5 or (stripe is False and min(w, h) > 3):
                continue  # small print, a solid bar or a photo; a line is thinner
            wide = w >= h
            a, b = (max(0, x), max(0, y - 5)) if wide else (max(0, x - 5), max(0, y))
            beside = unread[b:y + h + (5 if wide else 0), a:x + w + (0 if wide else 5)].copy()
            beside[y - b:y - b + h, x - a:x - a + w] = 0
            if beside.sum() < 0.12 * beside.size:
                out[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 1
    return out


def _is_dashed(img, x, y, w, h) -> bool:
    """Is this strip a dashed or dotted line? Then every column in it is either empty or
    a copy, dark or faint, of the same short stroke. The columns of print differ."""
    strip = img[y:y + h, x:x + w].astype(np.float32)
    if h > w:
        strip = strip.transpose(1, 0, 2)
    ink = np.abs(strip - np.median(np.concatenate([strip[0], strip[-1]]), axis=0)).max(axis=2)
    dark = ink.max(axis=0)
    ink, dark = ink[:, dark > 30], dark[dark > 30]
    if len(dark) < 8:
        return False
    shape = ink / dark
    usual = np.median(shape, axis=1)[:, None]
    return bool((np.abs(shape - usual).max(axis=0) < 0.3).mean() > 0.9)


def _drop_border_pieces(img, known, edges, rules) -> None:
    """Take out dashed lines, and the short sides of boxes and table cells: thin, the
    same all along, and ending at a line that is already known to be a border."""
    for along in ((1, 9), (9, 1)):
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones(along, np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for x, y, w, h, _ in stats[1:n]:
            long, thin = (w, h) if along[0] == 1 else (h, w)
            if long >= 30 and thin <= 6 and _is_dashed(img, x, y, w, h):
                edges[y:y + h, x:x + w] = 0
                rules[y:y + h, x:x + w] = 1
    n, _, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    for x, y, w, h, _ in stats[1:n]:
        thin, long = min(w, h), max(w, h)
        if thin > 8 or long < 8 or long < 2 * thin:
            continue
        if h > w:
            ends = rules[max(0, y - 4):y + 1, x:x + w].any() or rules[y + h - 1:y + h + 4, x:x + w].any()
        else:
            ends = rules[y:y + h, max(0, x - 4):x + 1].any() or rules[y:y + h, x + w - 1:x + w + 4].any()
        if ends and _is_stripe(img, known, x, y, w, h, least=6):
            edges[y:y + h, x:x + w] = 0
            rules[y:y + h, x:x + w] = 1


def _small_marks(img, rules, stats, words, zoom, origin):
    """``(marks, enough)``: marks the size of a digit that may be writing, and whether
    they are reason enough to look closer.

    A mark right in front of a word is a bullet or an icon, and so is a solid one. The
    others matter if they stand in a line with typed text (the marks of a mark sheet),
    or if there are several."""
    x, y, w, h = (stats[:, i] for i in range(4))
    small = stats[(w >= 11) & (h >= 7) & (w < 40) & (h < 40)]
    if not len(small):
        return [], False
    if len(words):
        words = (np.asarray(words, np.float32) - np.array([*origin, *origin], np.float32)) * zoom
    marks, in_line = [], 0
    for x, y, w, h, _ in small:
        # Undo the widening done to join letters.
        a, b, c, d = x + 5, y + 2, x + w - 5, y + h - 2
        if rules[max(0, b):d, max(0, a):c].any():
            continue  # the corner of a border; a figure may well stand right beside one
        grey = img[max(0, b):d, max(0, a):c].mean(axis=2)
        if min(grey.shape) >= 5 and np.ptp(grey) > 60:
            paper = np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]]))
            ink = np.abs(grey[1:-1, 1:-1] - paper) > 0.5 * np.ptp(grey)
            if ink.mean() > 0.75:
                continue
        if len(words):
            level = (np.minimum(words[:, 3], d) - np.maximum(words[:, 1], b)) > 0.5 * (d - b)
            gap = words[level, 0] - c
            if ((gap > -3) & (gap < 14 * zoom)).any():
                continue
            in_line += bool((words[level, 2] <= a + 2).any())
        marks.append((x, y, x + w, y + h))
    return marks, bool(in_line) or len(marks) >= 3


def _leftover(page, layer):
    """Find such marks, or return None. Takes a few milliseconds."""
    r = page.rect
    # About one pixel a point, so that small print on a big sheet is not lost.
    longest = max(r.width, r.height, 1.0)
    zoom = min(1.0, 2400.0 / longest) if longest > 800 else 800.0 / longest
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)
    img = img[:, :pix.width * 3].reshape(pix.height, pix.width, 3)
    # Edges rather than darkness, so that coloured backgrounds do not count and
    # light text on dark does. In every colour: yellow on white is nearly the same
    # grey, and so is red on green.
    step = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    one, two, three = cv2.split(step)
    edges = cv2.threshold(cv2.max(cv2.max(one, two), three), 30, 1, cv2.THRESH_BINARY)[1]
    full, known = edges.copy(), np.zeros_like(edges)
    for x0, y0, x1, y1 in layer.words:
        m = 0.2 * min(y1 - y0, x1 - x0) * zoom + 1.5
        known[max(0, int((y0 - r.y0) * zoom - m)):max(0, int((y1 - r.y0) * zoom + m) + 1),
              max(0, int((x0 - r.x0) * zoom - m)):max(0, int((x1 - r.x0) * zoom + m) + 1)] = 1
    edges[known > 0] = 0
    if not cv2.countNonZero(edges):
        return None
    rules = _rules(img, known, full, edges)
    edges[rules > 0] = 0
    if cv2.countNonZero(edges):
        _drop_border_pieces(img, known, edges, rules)
    if not cv2.countNonZero(edges):
        return None
    # Join letters into words; anything smaller than a short word (a bullet, a
    # speck) is ignored.
    blobs = cv2.dilate(edges, np.ones((3, 9), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    big = [b for b in stats[1:] if max(b[2], b[3]) >= 22 and min(b[2], b[3]) >= 6 and b[4] >= 60]
    small, enough = _small_marks(img, rules, stats[1:], layer.words, zoom, r.tl)
    if not big and (not enough or textlayer.over_scan(layer)):  # a scan always has specks
        return None
    # Once there is something to read, read all there is: single digits and the
    # smallest print do not count above, but they must not be lost beside it. That
    # goes for everything in a picture, even what is too pale to show up here.
    marks = small + [(x, y, x + w, y + h) for x, y, w, h, _ in
                     big + [b for b in stats[1:] if b[2] >= 22 and b[3] >= 4]]
    for a, b, c, d in layer.images:
        a, b, c, d = (int(a * pix.width), int(b * pix.height),
                      int(np.ceil(c * pix.width)), int(np.ceil(d * pix.height)))
        inset = (c - a) * (d - b) < 0.5 * pix.width * pix.height
        if (inset or textlayer.over_scan(layer)) and edges[b:d, a:c].any():
            marks.append((a, b, c, d))
    cells = np.zeros((16, 12), bool)
    for x, y, w, h in [b[:4] for b in big] or [(a, b, c - a, d - b) for a, b, c, d in small]:
        cells[int(16 * y / pix.height):int(16 * (y + h - 1) / pix.height) + 1,
              int(12 * x / pix.width):int(12 * (x + w - 1) / pix.width) + 1] = True
    groups = _group(marks, _NEAR * zoom) if len(marks) <= 400 else []
    if not 0 < len(groups) <= _MAX_AREAS:
        groups = _group(marks, 1e9)
    # The same picture in the same place gets the same fingerprint, so a letterhead is
    # read once. It covers every pixel in full colour: two amounts that differ in one
    # digit differ here too, even in the smallest print.
    areas, looks = [], []
    for x0, y0, x1, y1 in groups:
        # Some room around it, so that no letter is cut.
        area = fitz.Rect(x0 / zoom - 18, y0 / zoom - 12, x1 / zoom + 18, y1 / zoom + 12)
        area = (area + (r.x0, r.y0, r.x0, r.y0)) & r
        a, b, c, d = (max(0, v) for v in fitz.IRect((area - (r.x0, r.y0, r.x0, r.y0)) * zoom))
        plain = img[b:d, a:c].copy()
        _paint_over(plain, (r.x0 + a / zoom, r.y0 + b / zoom), layer.words, zoom)
        areas.append(area)
        looks.append(hashlib.sha1(plain).digest())
    return _Leftover(float(cells.mean()), areas, looks, edges, zoom, layer.images)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def _line_dicts(lines, page_rect):
    """Plain dicts for storage and JSON. ``box`` is in page fractions."""
    out = []
    w, h = max(page_rect.width, 1e-6), max(page_rect.height, 1e-6)
    for ln in lines:
        d = {"text": ln.text,
             "confidence": None if ln.confidence is None else round(float(ln.confidence), 4)}
        quads = [f.ref for f in ln.frags if f.ref is not None and not f.own] or \
            [f.ref for f in ln.frags if f.ref is not None]
        if quads:
            pts = np.concatenate(quads)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            d["box"] = [round(float(min(1, max(0, v))), 5)
                        for v in (x0 / w, y0 / h, x1 / w, y1 / h)]
            # For the searchable PDF, never sent out: each piece, its corners in page
            # points, and whether it is text that the PDF has already.
            d["parts"] = [(f.text, None if f.ref is None else
                           [[round(float(a), 2), round(float(b), 2)] for a, b in f.ref], f.own)
                          for f in ln.frags]
        if ln.cells is not None:
            d["cells"], d["table"] = ln.cells, ln.table
        out.append(d)
    return out


def _result(source, lines, *, confidence=None, note=None, rotation=0, replaced=False):
    return {
        # The page has text of its own that was not used (and must not survive in
        # a searchable PDF).
        "replaced": replaced,
        "source": source,
        "text": "\n".join(ln["text"] for ln in lines),
        "confidence": confidence,
        "lines": lines,
        "note": note,
        "rotation": rotation,
    }


def _plain(source, text, note=None):
    return _result(source, [{"text": t, "confidence": None} for t in text.split("\n")]
                   if text else [], note=note)


def _own_places(page, layer) -> None:
    """Note where the page's own text stands. Only needed for text over a scan, which
    has to be laid down afresh if the user corrects it."""
    if not layer.turned:
        x, y = page.rect.tl
        for f in layer.frags:
            f.ref = np.array([[f.x0, f.y0], [f.x1, f.y0], [f.x1, f.y1], [f.x0, f.y1]]) - (x, y)


def _with_aside(lines, layer):
    if layer.aside:
        if lines:
            lines.append({"text": "", "confidence": None})
        lines += [{"text": t, "confidence": None} for t in layer.aside]
    return lines


def _text_result(page, layer, source="text", note=None):
    lines = _line_dicts(layout.arrange(layer.frags), page.rect)
    return _result(source, _with_aside(lines, layer), note=note)


# ---------------------------------------------------------------------------
# Local OCR
# ---------------------------------------------------------------------------
# What was found in marks that repeat from page to page, so that a letterhead is
# read once and not five hundred times.
_SEEN: "OrderedDict[tuple, tuple]" = OrderedDict()


def _paint_over(img, origin, words, zoom) -> None:
    """Cover words that are already known with the colour around them.

    Leaving out detected boxes instead does not work: a typed "Date:" and the
    picture of an answer right behind it are found as one line, so either the
    answer was lost or the label came out twice.
    """
    left, top = origin
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in words:
        # A font's box is taller than its letters. Trim it, so that a picture
        # just above or below keeps its edge.
        trim = 0.08 * (y1 - y0)
        a, b = int((x0 - left) * zoom) - 1, int((x1 - left) * zoom) + 2
        c, d = int((y0 + trim - top) * zoom), int((y1 - trim - top) * zoom) + 1
        a, b, c, d = max(0, a), min(w, b), max(0, c), min(h, d)
        if a >= b or c >= d:
            continue
        ring = np.concatenate([img[max(0, c - 2):c, a:b].reshape(-1, 3),
                               img[d:d + 2, a:b].reshape(-1, 3)])
        img[c:d, a:b] = np.median(ring, axis=0) if len(ring) else 255


def _find_text(img, origin, zoom, *, mode, lang, reader=None):
    """OCR a picture of the page, or of the part that starts at ``origin``. Returns
    the OCR page (None if it is blank) and the lines as ``Frag``, in page points."""
    if _is_blank(img):
        return None, []
    found = engine.read_page(img, lang=lang, fast=(mode != "max"), reader=reader)
    left, top = origin
    frags = []
    for ln in found.lines:
        x0, y0, x1, y1 = ln.rect
        frags.append(Frag(ln.text, x0 / zoom + left, y0 / zoom + top,
                          x1 / zoom + left, y1 / zoom + top, ln.confidence,
                          ln.box / zoom + np.array([left, top]), sideways=ln.sideways))
    return found, frags


def _score(frags) -> float:
    chars = sum(len(f.text) for f in frags)
    return float(sum(f.confidence * len(f.text) for f in frags) / chars) if chars else 0.0


def _whole_page(page, layer, *, mode, lang, note=None):
    zoom = _ocr_zoom(page, layer, mode)
    found, frags = _find_text(_pixels(page, zoom), page.rect.tl, zoom, mode=mode, lang=lang)
    if found is None:
        return _result("blank", [])
    return _result("ocr", _line_dicts(layout.arrange(frags), page.rect),
                   confidence=_score(frags) if frags else None,
                   rotation=found.rotation, note=note)


def _read_area(page, layer, area, look, zoom, *, mode, lang):
    """``(rotation, frags)`` of one part of the page, without the text known already."""
    # Draw only that part, on whole pixels.
    corner = fitz.IRect(area * fitz.Matrix(zoom, zoom))
    key = (look, tuple(corner), mode, lang, zoom)
    if key in _SEEN:
        _SEEN.move_to_end(key)
        return _SEEN[key]
    clip = fitz.Rect(corner) * ~fitz.Matrix(zoom, zoom)
    img, origin = _pixels(page, zoom, clip), (clip.x0, clip.y0)
    _paint_over(img, origin, layer.words, zoom)
    found, frags = _find_text(img, origin, zoom, mode=mode, lang=lang)
    _SEEN[key] = (found.rotation if found else 0, frags)
    while len(_SEEN) > 64:
        _SEEN.popitem(last=False)
    return _SEEN[key]


def _text_plus_ocr(page, layer, left, *, mode, lang):
    """The page's own text, plus whatever is written where it has none."""
    zoom = _ocr_zoom(page, layer, mode)
    level, turned = [], []
    height = np.median([w[3] - w[1] for w in layer.words]) if layer.words else 12.0
    for area, look in zip(left.areas, left.looks):
        turn, frags = _read_area(page, layer, area, look, zoom, mode=mode, lang=lang)
        frags = [f for f in frags if left.holds(f.ref, page.rect)]
        # One huge character by itself is more often an emblem than a letter.
        frags = [replace(f, confidence=min(f.confidence, 0.5))
                 if len(f.text) == 1 and np.ptp(f.ref[:, 1]) > 3 * height else f for f in frags]
        if turn and frags:
            turned.append((turn, frags))
        else:
            level += frags
    if not level and not turned:
        return _text_result(page, layer)
    # Parts that run different ways are kept apart, the longest first.
    blocks = turned + ([(0, layer.frags), (0, level)] if layer.turned else
                       [(0, layer.frags + level)])
    blocks = sorted((b for b in blocks if b[1]), key=lambda b: -sum(len(f.text) for f in b[1]))
    lines = []
    for _, frags in blocks:
        lines += ([layout.Line()] if lines else []) + layout.arrange(frags)
    return _result("mixed", _with_aside(_line_dicts(lines, page.rect), layer),
                   confidence=_score(level + [f for _, frags in turned for f in frags]),
                   rotation=blocks[0][0])


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
GARBAGE_NOTE = ("The text stored in this PDF was unreadable, so the page was read "
                "from its image instead.")
LEGACY_NOTE = ("This page uses an old Hindi font whose stored text is not real Hindi, "
               "so the page was read from its image instead.")
STORED_NOTE = ("This text was stored in the scan by another program and was not "
               "checked. It may contain mistakes.")


STORED_PART_NOTE = ("Part of this text was stored in the scan by another program and was "
                    "not checked. The rest was read from the image.")


def _plan(page, *, force_ocr):
    """Returns ``(layer, trust, left)``: the page's own text, whether to
    use it, and what it leaves unexplained."""
    layer = textlayer.inspect(page)
    trust = layer.chars > 0 and not textlayer.is_garbage(layer) and not force_ocr
    return layer, trust, _leftover(page, layer) if trust else None


def _by_handwriting_model(page, layer, *, lang, note=None):
    from pipeline.handwriting import get_engine

    zoom = _ocr_zoom(page, layer, "max")
    found, frags = _find_text(_pixels(page, zoom), page.rect.tl, zoom, mode="max", lang="en",
                              reader=get_engine(lang=lang).read_crops)
    if found is None:
        return _result("blank", [])
    for f in frags:
        f.confidence = None  # this model does not say how sure it is
    return _result("handwriting", _line_dicts(layout.arrange(frags), page.rect),
                   rotation=found.rotation, note=note)


def extract_page(page, *, mode: str = "max", lang: str = "en",
                 force_ocr: bool = False, handwriting: bool = False, **_ignored) -> dict:
    """Read one page on this computer.

    Returns ``source``, ``text``, ``confidence``, ``lines``, ``note``,
    ``rotation`` and ``replaced``. ``source`` is one of

      ``text``    the page's own text
      ``mixed``   the page's own text, plus pictures of text read by OCR
      ``ocr``     read from the page image
      ``stored``  text another program had stored in a scan, not checked
      ``blank``   nothing on the page

    ``handwriting`` reads image pages with the optional handwriting model instead
    (source ``handwriting``).
    """
    layer, trust, left = _plan(page, force_ocr=force_ocr)
    if trust and textlayer.over_scan(layer):
        _own_places(page, layer)

    if trust and textlayer.over_scan(layer) and left is None:
        stored = _text_result(page, layer, "stored", STORED_NOTE)
        stored["over_scan"] = True
        # Another program's OCR. Best accuracy reads the scan afresh, unless the
        # text is in a script the chosen language does not cover.
        if mode != "max" or (layer.foreign > 0.3 and lang in ("en", "latin")):
            return stored
        fresh = _whole_page(page, layer, mode=mode, lang=lang)
        chars = sum(1 for c in fresh["text"] if c.isalnum())
        if chars < 0.7 * layer.chars or (fresh["confidence"] or 0) < 0.8:
            return stored
        fresh["replaced"] = True
        return fresh

    if trust:
        if left is None:
            return _text_result(page, layer)
        result = _text_plus_ocr(page, layer, left, mode=mode, lang=lang)
        if textlayer.over_scan(layer):  # stored for part of the scan, read for the rest
            result["note"], result["over_scan"] = STORED_PART_NOTE, True
        return result

    note = None
    if layer.chars and not force_ocr:
        note = GARBAGE_NOTE
        if layer.legacy > 0.3:
            note = LEGACY_NOTE
            lang = "hi" if lang == "en" else lang
    if handwriting:
        result = _by_handwriting_model(page, layer, lang=lang, note=note)
        result["replaced"] = layer.chars > 0
        return result
    result = _whole_page(page, layer, mode=mode, lang=lang, note=note)
    if note == GARBAGE_NOTE and layer.broken <= textlayer.BROKEN_LIMIT and \
            textlayer.gibberish_share(result["text"]) > 0.6 * layer.gibberish:
        # The image says the same strange things, so the text was right after all
        # (part numbers, code, a word list). Its own characters are exact.
        return _text_result(page, layer)
    result["replaced"] = layer.chars > 0
    return result


def prepare_online(page, *, mode: str = "max", lang: str = "en",
                   force_ocr: bool = False, **_ignored):
    """First half of reading a page with Gemini (the half that needs the PDF).

    Returns ``("done", result)`` if the page need not be sent, otherwise
    ``("image", (jpeg_bytes, had_text))``. Typed pages stay here even when they
    carry a logo or a small picture; only pages that are largely a picture go.
    """
    from pipeline import online_ocr

    layer, trust, left = _plan(page, force_ocr=force_ocr)
    if trust and not textlayer.over_scan(layer) and (left is None or left.share < 0.3):
        return "done", extract_page(page, mode=mode, lang=lang)
    img = _pixels(page, _ocr_zoom(page, layer, "max"))
    if _is_blank(img):
        return "done", _result("blank", [])
    return "image", (online_ocr.encode_jpeg(img), layer.chars > 0)


def online_result(text: str, replaced: bool = False) -> dict:
    result = _plain("online", text.strip("\n"))
    result["replaced"] = replaced
    return result
