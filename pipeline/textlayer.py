"""Reading a page's embedded text, and judging whether it can be trusted.

A PDF page can carry real text, no text, a few stray words over a scan, or a
hidden layer of nonsense left behind by some other tool. ``inspect`` works out
which, so the extractor can decide what still has to be read from the image.

All functions take a ``fitz.Page`` and must run on the single PDF worker thread.
"""

import re
from dataclasses import dataclass, field

import fitz  # type: ignore

from pipeline.layout import Frag

# Ligatures are split ("ﬁ" -> "fi") so that searching for "file" finds it, and
# embedded images are not copied out just to be thrown away.
_FLAGS = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP

# A layer with more undecodable characters than this cannot be used.
BROKEN_LIMIT = 0.12

_LIGATURES = {0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi",
              0xFB04: "ffl", 0xFB05: "st", 0xFB06: "st"}
# Fonts often store the hyphen they print as "soft hyphen" (00AD) or one of its
# relatives. Dropping it turned -3,75,000 into 3,75,000.
_CLEAN = {0x00A0: " ", 0x202F: " ", 0x2007: " ", 0x00AD: "-", 0x2010: "-", 0x2011: "-", 0x200B: None,
          0xFEFF: None, 0x2060: None}
_CLEAN.update({c: None for c in range(0x20) if c not in (0x09, 0x0A)})
_CLEAN.update(_LIGATURES)


@dataclass
class TextLayer:
    frags: list = field(default_factory=list)    # the page's main text, upright
    aside: list = field(default_factory=list)    # text running another way (a stamp)
    turned: bool = False       # the main text runs sideways on the page
    words: list = field(default_factory=list)    # word boxes on the page as displayed
    legacy: float = 0.0        # share set in a pre-Unicode Indian font
    foreign: float = 0.0       # share of letters that are not Latin
    chars: int = 0             # letters and digits
    broken: float = 0.0        # share of characters that did not decode
    gibberish: float = 0.0     # share of words that do not look like words
    hidden: bool = False       # invisible text, i.e. an OCR layer over a scan
    images: list = field(default_factory=list)   # picture areas, page fractions


def clean(text: str) -> str:
    return (text or "").translate(_CLEAN)


# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------
_VOWELS = set("aeiouyAEIOUY")
_LATIN_WORD = re.compile(r"[A-Za-z]+")


# Replacement marks, private-use characters and control codes, written as code
# points so that none of them sits in this file.
_MEANINGLESS = re.compile("[{}]".format("".join(
    "{}-{}".format(re.escape(chr(a)), re.escape(chr(b))) for a, b in
    ((0x00, 0x08), (0x0E, 0x1F), (0x7F, 0x9F), (0xE000, 0xF8FF),
     (0xFFFD, 0xFFFF), (0xF0000, 0x10FFFF)))))


def _is_undecoded(word: str) -> bool:
    """A word of which part is lost. One odd character by itself, or at either end of a
    word that is fine, may be a bullet or an icon from a symbol font: left as it is."""
    lost = len(_MEANINGLESS.findall(word))
    return lost > 1 or (lost == 1 and bool(_MEANINGLESS.search(word[1:-1])))


def broken_share(text: str) -> float:
    """Share of visible characters with no meaning (a broken font table)."""
    bad = len(_MEANINGLESS.findall(text))
    if not bad:
        return 0.0
    return bad / max(1, sum(1 for c in text if not c.isspace()))


def gibberish_share(text: str) -> float:
    """Share of Latin-script tokens that cannot be words (0 = clean text).

    Counts tokens with letters, digits and symbols jumbled together, long runs
    with no vowel, and case that flips mid-word. Acronyms, codes and numbers are
    fine. Text in other scripts scores 0, since the test knows nothing of it.
    """
    tokens = [t for t in text.split() if any(c.isalpha() for c in t)]
    latin = [t for t in tokens if t.isascii()]
    if len(latin) < 12 or len(latin) < 0.5 * len(tokens):
        return 0.0
    bad = 0
    lone = 0
    for t in latin:
        core = t.strip(".,;:!?()[]{}\"'`-*/&|")
        if not core:
            continue
        if "@" in core or "://" in core or "www." in core.lower() or "/" in core:
            continue
        parts = _LATIN_WORD.findall(core)
        joined = "".join(parts)
        if len(core) == 1:
            if core not in "aAIiO":
                lone += 1
            continue
        if core.isupper() or core.isdigit():
            continue
        odd = sum(1 for c in core if not c.isalnum() and c not in "-'./,&+#_:")
        if odd:
            bad += 1
        elif len(joined) >= 3 and joined.islower() and not (set(joined) & _VOWELS):
            bad += 1
        elif re.search(r"[a-z][A-Z]+[a-z]*[A-Z]", core) and len(core) <= 8:
            bad += 1
        elif re.search(r"[a-z]\d+[a-z]", core):
            bad += 1
    return (bad + 0.6 * lone) / len(latin)


# Hindi fonts from before Unicode draw Devanagari shapes at the codes of English
# letters. What is stored is "Hkkjr" where the page shows the word for India.
_LEGACY_FONT = re.compile(
    r"kruti|devlys|chanakya|walkman|shusha|susha|shivaji|dv-?tt|dvb|bhaskar|"
    r"aps-?(dv|c)|agra\b|4cgandhi|akruti|shree-?(dev|lipi)|amar ?ujala|narad", re.I)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
_TICKS = {fitz.PDF_WIDGET_TYPE_CHECKBOX: ("[x]", "[ ]"),
          fitz.PDF_WIDGET_TYPE_RADIOBUTTON: ("(x)", "( )")}


def _tick_boxes(page):
    """``(rect, mark)`` for each tick box of a form, as displayed. Their marks are
    drawn with a symbol font whose tick is stored as the character "3"."""
    out = []
    try:
        if not page.parent.is_form_pdf:
            return out
        for w in page.widgets():
            marks = _TICKS.get(w.field_type)
            if marks:
                on = str(w.field_value or "Off") not in ("Off", "False", "")
                out.append((fitz.Rect(w.rect) * page.rotation_matrix, marks[0 if on else 1]))
    except Exception:
        pass
    return out


def _split_words(words, size):
    """Join one text line's words, starting a new piece at every wide gap.
    PDF tables often put a whole row in a single line."""
    out, cur = [], None
    for x0, y0, x1, y1, w in words:
        if cur and 0 <= x0 - cur[2] <= 1.0 * size:
            cur[2], cur[1], cur[3] = max(cur[2], x1), min(cur[1], y0), max(cur[3], y1)
        elif cur and x1 <= cur[0] + 0.5 * size:   # right-to-left script
            cur[0], cur[1], cur[3] = min(cur[0], x0), min(cur[1], y0), max(cur[3], y1)
        elif cur and x0 < cur[2] and x1 > cur[0]:  # touching words
            cur[2] = max(cur[2], x1)
        else:
            cur = [x0, y0, x1, y1, []]
            out.append(cur)
        cur[4].append((x0, x1, w))
    return out


def _upright(word, quarter, rect):
    """Where a word would be if the page were turned so that it reads normally."""
    x0, y0, x1, y1, w = word
    if quarter == 1:    # reads downwards
        return y0, rect.width - x1, y1, rect.width - x0, w
    if quarter == 2:    # upside down
        return rect.width - x1, rect.height - y1, rect.width - x0, rect.height - y0, w
    if quarter == 3:    # reads upwards
        return rect.height - y1, x0, rect.height - y0, x1, w
    return word


def _picture_areas(page):
    """Rectangles covered by placed images, as fractions of the page."""
    r = page.rect
    if not r.width or not r.height:
        return []
    out = []
    try:
        if not page.get_images():
            return []
        infos = page.get_image_info()
    except Exception:
        return []
    for info in infos:
        b = fitz.Rect(info["bbox"]) * page.rotation_matrix & r
        if b.is_empty or b.width * b.height < 0.001 * r.width * r.height:
            continue
        out.append(((b.x0 - r.x0) / r.width, (b.y0 - r.y0) / r.height,
                    (b.x1 - r.x0) / r.width, (b.y1 - r.y0) / r.height))
    return out


def inspect(page) -> TextLayer:
    """Read the embedded text (if any) and gather what is needed to judge it."""
    layer = TextLayer(images=_picture_areas(page))
    try:
        tp = page.get_textpage(flags=_FLAGS)
        words = tp.extractWORDS()
        info = tp.extractDICT()
    except Exception:
        return layer

    # PyMuPDF reports positions as if the page had no /Rotate setting. Bring them
    # to the page as it is displayed.
    turn = page.rotation
    matrix = page.rotation_matrix

    lines = {}
    visible = invisible = legacy = 0
    for b in info.get("blocks", []):
        for n, ln in enumerate(b.get("lines") or []):
            spans = ln.get("spans") or []
            size = max((s.get("size", 0) for s in spans), default=0) or 10
            dx, dy = ln.get("dir", (1, 0))
            # Quarter turns clockwise from "reads left to right" as displayed.
            quarter = 0 if dx > 0.7 else 2 if dx < -0.7 else 1 if dy > 0 else 3
            lines[(b.get("number"), n)] = ((quarter + turn // 90) % 4, size)
            for s in spans:
                glyphless = "glyphless" in str(s.get("font", "")).lower()
                n_chars = len(s.get("text", "").strip())
                if _LEGACY_FONT.search(str(s.get("font", ""))):
                    legacy += n_chars
                if glyphless or s.get("alpha", 255) == 0:
                    invisible += n_chars
                else:
                    visible += n_chars

    ticks = _tick_boxes(page)
    grouped = {}
    for x0, y0, x1, y1, w, bno, lno, _ in words:
        w = clean(w)
        if _is_undecoded(w):
            continue  # not known, so what is printed there will be read from the page
        if w.strip():
            if turn:
                x0, y0, x1, y1 = fitz.Rect(x0, y0, x1, y1) * matrix
            if any(r.contains(fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)) for r, _ in ticks):
                continue
            grouped.setdefault((bno, lno), []).append((x0, y0, x1, y1, w))

    groups = {}
    for key, ws in grouped.items():
        quarter, size = lines.get(key, (0, 10))
        groups.setdefault(quarter, []).append((ws, size))
        layer.words += [w[:4] for w in ws]

    def weight(q):
        return sum(len(w[4]) for ws, _ in groups[q] for w in ws)

    raw = [" ".join(w[4] for w in ws) for g in groups.values() for ws, _ in g]
    main = max(groups, key=weight, default=0)
    layer.turned = main != 0
    seen = set()
    for quarter, members in groups.items():
        if quarter != main:
            layer.aside += [" ".join(w[4] for w in ws) for ws, _ in members]
            continue
        for ws, size in members:
            ws = [_upright(w, main, page.rect) for w in ws]
            for x0, y0, x1, y1, parts in _split_words(ws, size):
                t = " ".join(w for _, _, w in parts)
                # Fake bold is drawn as the same words twice, a hair apart.
                gx, gy = round(x0 / 1.5), round(y0 / 1.5)
                if any((t, gx + i, gy + j) in seen
                       for i in (-1, 0, 1) for j in (-1, 0, 1)):
                    continue
                seen.add((t, gx, gy))
                layer.frags.append(Frag(t, x0, y0, x1, y1, own=True, words=parts))

    if layer.frags and not layer.turned:
        for r, mark in ticks:
            layer.frags.append(Frag(mark, r.x0, r.y0, r.x1, r.y1, own=True))
    layer.words += [tuple(r) for r, _ in ticks]

    text = "\n".join(raw)
    layer.chars = sum(1 for c in text if c.isalnum())
    letters = sum(1 for c in text if c.isalpha())
    layer.foreign = sum(1 for c in text if c.isalpha() and ord(c) > 0x24F) / letters if letters else 0.0
    layer.legacy = legacy / (visible + invisible) if visible + invisible else 0.0
    layer.broken = broken_share("\n".join(
        s.get("text", "") for b in info.get("blocks", [])
        for ln in (b.get("lines") or []) for s in (ln.get("spans") or [])))
    layer.gibberish = gibberish_share(text)
    layer.hidden = invisible > visible or (
        visible > 0 and picture_share(layer) > 0.5 and _mostly_invisible(page))
    return layer


def _mostly_invisible(page) -> bool:
    """True if most text on the page is drawn in invisible mode ("3 Tr"). Not all of it:
    a page number or a stamp added to a scan does not vouch for the hidden text."""
    try:
        traces = page.get_texttrace()
    except Exception:
        return False
    hidden = sum(len(t.get("chars") or ()) for t in traces if t.get("type") == 3)
    return 2 * hidden > sum(len(t.get("chars") or ()) for t in traces)


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
def picture_share(layer: TextLayer) -> float:
    """How much of the page is covered by its largest images (0..1)."""
    return min(1.0, sum((b[2] - b[0]) * (b[3] - b[1]) for b in layer.images)) \
        if layer.images else 0.0


def is_garbage(layer: TextLayer) -> bool:
    """The text layer exists but should not be believed."""
    if layer.chars == 0:
        return False
    if layer.broken > BROKEN_LIMIT or layer.legacy > 0.3:
        return True
    # A scan with a machine-made hidden layer is held to a stricter standard than
    # text the author typed, which may legitimately be full of codes.
    return layer.gibberish > (0.22 if over_scan(layer) else 0.5)


def over_scan(layer: TextLayer) -> bool:
    """The text is a hidden layer that some program added to a scan."""
    return layer.hidden and picture_share(layer) > 0.5
