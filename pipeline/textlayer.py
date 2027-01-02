"""Reading a page's embedded text, and judging whether it can be trusted.

A PDF page can carry real text, no text, a few stray words over a scan, or a
hidden layer of nonsense left behind by some other tool. ``inspect`` works out
which, so the extractor can decide what still has to be read from the image.

All functions take a ``fitz.Page`` and must run on the single PDF worker thread.
"""

import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import groupby

import pymupdf as fitz  # type: ignore

from pipeline.layout import Frag

# Ligatures are split ("ﬁ" -> "fi") so that searching for "file" finds it, and
# embedded images are not copied out just to be thrown away.
_FLAGS = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP
# Scripts with signs above, below and around their letters: Hebrew, Arabic, Hindi and its
# relatives, Thai, Burmese, Khmer.
_SIGNS = re.compile("[{}-{}]".format(chr(0x590), chr(0x17FF)))
_RIGHT_TO_LEFT = re.compile("[{}-{}]".format(chr(0x590), chr(0x8FF)))
_ACCENTS = "[{}-{}]".format(chr(0x300), chr(0x36F))
_MARKED = re.compile("{}|{}".format(_SIGNS.pattern, _ACCENTS))
# PyMuPDF gives some of these signs twice, and the last of several accents. No word has the same
# signs twice in a row.
_TWICE = re.compile("([{}]+)\\1|(?<={})({})\\2".format("".join(
    chr(c) for c in range(0x590, 0x1800) if unicodedata.category(chr(c)) in ("Mn", "Mc")),
    _ACCENTS, _ACCENTS))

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


@dataclass
class _Word:
    """A word, where it stands, and the block, line and part of a line it belongs to."""

    box: tuple
    text: str
    place: tuple
    lost: tuple = (False, False)  # has the first, or the last, letter no width?


@dataclass
class _Letter:
    text: str
    box: tuple
    at: float     # where it begins along its line, and where it ends
    end: float
    place: tuple
    size: float


_XML = re.compile(r'(?m)^<(?:(block) |line [^>]*?wmode="(\d)" dir="(\S+) (\S+)"|font [^>]*?size="([^"]*)"'
                  r'|char c="([^"]*)" quad="([^"]*)" x="([^"]*)" y="([^"]*)")')
_ENTITY = re.compile("&(?:#x([0-9a-fA-F]+)|(lt|gt|amp|quot|apos));")
_ENTITIES = {"lt": "<", "gt": ">", "amp": "&", "quot": '"', "apos": "'"}


def _letters(tp):
    """``{(block, line): (way, downwards, letters)}``. The XML is the only complete source: the
    others leave out letters without width, and lines made of them."""
    # Its boxes are a little too low for accents. The height comes from the usual list.
    high = {(round(c["origin"][0], 1), round(c["origin"][1], 1)): c["bbox"]
            for b in tp.extractRAWDICT().get("blocks", []) for ln in b.get("lines") or []
            for s in ln.get("spans") or [] for c in s.get("chars") or []}
    lines, block, line, size = {}, -1, -1, 10.0
    for m in _XML.finditer(tp.extractXML()):
        if m[1]:
            block, line = block + 1, -1
        elif m[2]:
            line += 1
            way = float(m[3]), float(m[4])
            letters = []
            lines[block, line] = way, m[2] == "1", letters
        elif m[5]:
            size = float(m[5])
        else:
            text = _ENTITY.sub(lambda e: chr(int(e[1], 16)) if e[1] else _ENTITIES[e[2]], m[6])
            if not text:
                continue
            q = [float(v) for v in m[7].split()]
            x, y = float(m[8]), float(m[9])
            at = x * way[0] + y * way[1]
            # From corner to corner. The box of a slanted letter is wider than the room it takes.
            end = at + (q[6] - q[4]) * way[0] + (q[7] - q[5]) * way[1]
            x0, y0, x1, y1 = min(q[::2]), min(q[1::2]), max(q[::2]), max(q[1::2])
            usual = high.get((round(x, 1), round(y, 1)))
            if usual and _quarter(way) % 2:
                x0, x1 = usual[0], usual[2]
            elif usual:
                y0, y1 = usual[1], usual[3]
            letters.append(_Letter(text, (x0, y0, x1, y1), at, end, (x, y), size))
    return lines


def _steps_back(letters):
    """The numbers of the letters that begin well before the end of the one in front of them."""
    out, end, before = [], None, ""
    for i, c in enumerate(letters):
        if c.text.isspace():
            continue
        if end is not None and c.at < end - 0.15 * c.size:
            # Signs are often drawn backwards, and so are the letters beside them.
            sign = unicodedata.category(c.text) in ("Mn", "Mc") or _RIGHT_TO_LEFT.match(c.text)
            if not sign and not (_SIGNS.match(c.text) and _SIGNS.match(before)):
                out.append(i)
        end, before = c.end, c.text
    return out


def _looks_odd(tp) -> bool:
    """Is there a line that runs downwards, or one in which the writing seems to step back? Boxes of
    slanted letters are too wide, so this finds too many, but it is quick."""
    for b in tp.extractRAWDICT().get("blocks", []):
        for ln in b.get("lines") or []:
            if ln.get("wmode"):
                return True
            dx, dy = ln.get("dir", (1, 0))
            letters = []
            for s in ln.get("spans") or []:
                for c in s.get("chars") or []:
                    x0, y0, x1, y1 = c["bbox"]
                    letters.append(_Letter(c["c"], c["bbox"], c["origin"][0] * dx + c["origin"][1] * dy,
                                           max(x0 * dx, x1 * dx) + max(y0 * dy, y1 * dy), c["origin"], s["size"]))
            if _steps_back(letters):
                return True
    return False


def _words(page, tp):
    """The words of a page, and its lines if they had to be looked at more closely.

    PyMuPDF's own words are right on ordinary pages. Three things they get wrong: an entry printed
    over the end of the one before, as where a spreadsheet cuts off a long description; Indian and
    related scripts, whose signs and joined letters they take for having no width; and text
    written downwards."""
    plain = [_Word(w[:4], w[4], (w[5], w[6], 0)) for w in tp.extractWORDS()]
    signs = bool(_MARKED.search(tp.extractText()))
    if not signs and not _looks_odd(tp):
        return plain, {}
    try:
        return _closer_look(page, tp, plain, signs)
    except (KeyError, IndexError, ValueError, TypeError):  # better torn words than none
        return [_Word(w[:4], w[4], (w[5], w[6], 0)) for w in tp.extractWORDS()], {}


def _closer_look(page, tp, plain, signs):
    lines = _letters(tp)
    cut = {key: _steps_back(letters) for key, (_, _, letters) in lines.items()}
    # With Indian scripts on the page even the boxes of figures can begin too early. Accents of
    # their own only matter in their line.
    everywhere = any(_SIGNS.match(c.text) for _, _, letters in lines.values() for c in letters)
    own, unknown = set(), set()
    for key, (_, _, letters) in lines.items():
        text = "".join(c.text for c in letters)
        if cut[key] or (everywhere or _MARKED.search(text)) and not _RIGHT_TO_LEFT.search(text):
            own.add(key)
        elif _MARKED.search(text):
            unknown.add(key)
    words = [w for w in plain if w.place[:2] not in own]
    for w in words:
        w.lost = (w.place[:2] in unknown,) * 2
    for key in own:
        letters = lines[key][2]
        for part, (a, b) in enumerate(zip([0] + cut[key], cut[key] + [len(letters)])):
            for blank, word in groupby(letters[a:b], key=lambda c: c.text.isspace()):
                if not blank:
                    word = list(word)
                    x0, y0, x1, y1 = zip(*(c.box for c in word))
                    words.append(_Word(
                        (min(x0), min(y0), max(x1), max(y1)), "".join(c.text for c in word), (*key, part),
                        tuple(c.end - c.at < 0.01 * c.size for c in (word[0], word[-1]))))
    words.sort(key=lambda w: w.place)
    words = _columns_of_letters(words, lines)
    return (_whole_behind_signs(page, words, lines) if signs else words), lines


def _columns_of_letters(words, lines):
    """Chinese, Japanese and Korean written downwards. PyMuPDF gives every letter a line of its
    own, one letter too low. Put them where they are, and together again."""
    out = []
    for w in words:
        if lines[w.place[:2]][1]:
            x0, y0, x1, y1 = w.box
            height = (y1 - y0) / len(w.text)
            y0, y1 = y0 - height, y1 - height
            w.box = x0, y0, x1, y1
            a = out[-1] if out and lines[out[-1].place[:2]][1] else None
            if a and abs(a.box[0] + a.box[2] - x0 - x1) < 0.6 * height and -0.1 * height < y0 - a.box[3] < 1.2 * height:
                w.place = a.place
                if y0 - a.box[3] < 0.1 * height:
                    a.box = min(a.box[0], x0), a.box[1], max(a.box[2], x1), y1
                    a.text += w.text
                    continue
        out.append(w)
    return out


def _level(box, quarter):
    """A box of text that runs down (1), upside down (2) or up (3), as if it ran level."""
    x0, y0, x1, y1 = box
    return [(x0, y0, x1, y1), (y0, -x1, y1, -x0), (-x1, -y1, -x0, -y0), (-y1, x0, -y0, x1)][quarter]


def _quarter(way) -> int:
    dx, dy = way
    return 0 if dx > 0.7 else 2 if dx < -0.7 else 1 if dy > 0 else 3


def _whole_behind_signs(page, words, lines):
    """Put words together again that came apart behind a vowel sign or joined letters. PyMuPDF takes
    what follows for having no width. It looks like a gap, but something is printed there."""
    known = {(round(c.place[0], 1), round(c.place[1], 1)) for _, _, letters in lines.values()
             for c in letters if c.end - c.at > 0.01 * c.size and not c.text.isspace()}
    printed = [[], [], [], []]  # by direction: shapes whose width was lost, with their top and bottom
    for s in page.get_texttrace():
        q = _quarter(s["dir"])
        boxes = [_level(c[3], q) for c in s["chars"]]
        starts = [_level((*c[2], *c[2]), q)[0] for c in s["chars"]]
        for c, (x0, y0, x1, y1), after in zip(s["chars"], boxes, [*starts[1:], None]):
            x, y = round(c[2][0], 1), round(c[2][1], 1)
            if x1 > x0 and not chr(max(c[0], 0)).isspace() and not any(
                    (round(x + i, 1), round(y + j, 1)) in known for i in (0, -0.1, 0.1) for j in (0, -0.1, 0.1)):
                # Of a font that is not in the file only the place of the next letter is certain.
                end = min(x1, after) if after is not None and after > x0 else x1
                printed[q].append((x0, end, y0, y1))
    for shapes in printed:
        shapes.sort()

    def end_of(box, limit, q):
        """Where the print really ends that seems to end with this box."""
        x, height, middle = box[2], box[3] - box[1], (box[1] + box[3]) / 2
        near = 0.1 * height
        while True:
            a, b = bisect_left(printed[q], (x - height,)), bisect_left(printed[q], (x + near,))
            further = [end for _, end, top, bottom in printed[q][a:b]
                       if top < middle < bottom and x + near < end <= limit + near]
            if not further:
                return x
            x = min(further)

    out, moved = [], {}
    for w in words:
        q = _quarter(lines[w.place[:2]][0])
        box = _level(w.box, q)
        height = box[3] - box[1]
        if out and _quarter(lines[out[-1].place[:2]][0]) == q:
            a = out[-1]
            before = _level(a.box, q)
            if before[1] < (box[1] + box[3]) / 2 < before[3]:
                end = before[2]
                if end < box[0] and (a.lost[1] or w.lost[0]):
                    end = end_of(before, box[0], q)
                if before[2] < end and box[0] - end < height:  # the line goes on
                    moved.setdefault(w.place, a.place)
                # No word begins with a sign, so such a piece belongs to the word it touches.
                # Not in Hebrew and Arabic, which run the other way.
                sign = unicodedata.category(w.text[0]) in ("Mn", "Mc") and not _RIGHT_TO_LEFT.match(w.text)
                if before[2] < end and box[0] - end < 0.1 * height or \
                        sign and max(box[0] - end, before[0] - box[2]) < 0.1 * height:
                    moved.setdefault(w.place, a.place)
                    a.box = _level((min(before[0], box[0]), min(before[1], box[1]),
                                    max(before[2], box[2]), max(before[3], box[3])), -q % 4)
                    a.text += w.text
                    a.lost = a.lost[0], w.lost[1]
                    continue
                a.box = _level((*before[:2], end, before[3]), -q % 4)
        w.place = moved.get(w.place, w.place)
        out.append(w)
    return out


def inspect(page) -> TextLayer:
    """Read the embedded text (if any) and gather what is needed to judge it."""
    layer = TextLayer(images=_picture_areas(page))
    try:
        tp = page.get_textpage(flags=_FLAGS)
        info = tp.extractDICT()
        words, closer = _words(page, tp)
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
            lines[(b.get("number"), n)] = ((_quarter((dx, dy)) + turn // 90) % 4, size)
            for s in spans:
                glyphless = "glyphless" in str(s.get("font", "")).lower()
                n_chars = len(s.get("text", "").strip())
                if _LEGACY_FONT.search(str(s.get("font", ""))):
                    legacy += n_chars
                if glyphless or s.get("alpha", 255) == 0:
                    invisible += n_chars
                else:
                    visible += n_chars

    for key, (way, _, letters) in closer.items():
        if letters:
            lines[key] = (_quarter(way) + turn // 90) % 4, max(c.size for c in letters)

    ticks = _tick_boxes(page)
    grouped = {}
    for word in words:
        (x0, y0, x1, y1), w = word.box, word.text
        w = _TWICE.sub(lambda m: m[1] or m[2], clean(w))
        if _is_undecoded(w):
            continue  # not known, so what is printed there will be read from the page
        if w.strip():
            if turn:
                x0, y0, x1, y1 = fitz.Rect(x0, y0, x1, y1) * matrix
            if any(r.contains(fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)) for r, _ in ticks):
                continue
            grouped.setdefault(word.place, []).append((x0, y0, x1, y1, w))

    groups = {}
    for key, ws in grouped.items():
        quarter, size = lines.get(key[:2], (0, 10))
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
