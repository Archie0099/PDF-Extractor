"""Searchable PDF export: the original document with invisible text laid over it.

The pages look exactly as they did. Words that were read by OCR are added in an
invisible font at the place they appear, so the file can be searched, and text
can be selected and copied, in any PDF viewer. Pages that already had their own
text are left untouched.

The invisible font has one empty glyph that every character maps to, plus a
table that says which character was meant. That makes it work for any script
without shipping a real font. Uses pikepdf only (no PyMuPDF), so it can run on
any thread.
"""

import base64
import io
import zlib

import pikepdf
from pikepdf import Array, Dictionary, Name

# A 624-byte TrueType font holding a single blank glyph, 500/1000 em wide.
_FONT = zlib.decompress(base64.b64decode(
    "eNqFUrtKA0EUPTO7RqOiImI9BAsrBRGxEHxhkUYlfkCcxDVZ2E1CXiSNWFr6CYKFjYUfYWFhYW2l"
    "YOEHxHo9M7tEY1AP3Lv3nLl775llIQCM4xwO1MHR8soedu8AsUj1uBjqGibRIL8kXy0F3VNYiEeT"
    "yp4+yc9vvbC+ZayVKTgZscT6jbFQDpsd0bP9F0ypoFrUyfv3hoe6U+NeST5Grio69K6vbrbJn8jP"
    "atVGk+eEPDTnMF4ZE887Mj+98QHHecfvsJPjdSQqWmfR+1IGIKwi+1wOTxM9foURuPgfA9M3Cete"
    "xR4chYcf/eqbs3i3ufUcs7BP13Qwu5arKIpz9Dp0D4MU9hNdIN13IzFKJpKOtN0hXKPMYiapJaaQ"
    "SeqU0bOVtt/wC4GX80qtQNeRRQVt+PwnfBQQwEOOUUKLtUY9cf4HPgExnz+X"))
_EM = 0.5  # width of the blank glyph, in ems

_TO_UNICODE = b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfrange
<0000> <FFFF> <0000>
endbfrange
endcmap
CMapName currentdict /CMap defineresource pop
end
end"""

# Relative widths of Latin characters in an ordinary proportional typeface; good
# enough to place each word where it is drawn within its line.
_NARROW = set("iIl.,:;'|!jtfr()[]{} ")
_WIDE = set("mwMW@%&")


def _advance(text: str) -> float:
    return sum(0.32 if c in _NARROW else 0.9 if c in _WIDE else
               0.68 if c.isupper() else 0.54 for c in text)


def _add_font(pdf) -> pikepdf.Object:
    descriptor = pdf.make_indirect(Dictionary(
        Type=Name.FontDescriptor, FontName=Name("/InvisibleText"), Flags=4,
        FontBBox=Array([0, -200, 500, 800]), ItalicAngle=0, Ascent=800,
        Descent=-200, CapHeight=800, StemV=80,
        FontFile2=pdf.make_stream(_FONT, Length1=len(_FONT)),
    ))
    cid = pdf.make_indirect(Dictionary(
        Type=Name.Font, Subtype=Name.CIDFontType2, BaseFont=Name("/InvisibleText"),
        CIDSystemInfo=Dictionary(Registry=pikepdf.String("Adobe"),
                                 Ordering=pikepdf.String("Identity"), Supplement=0),
        FontDescriptor=descriptor, DW=int(_EM * 1000),
        CIDToGIDMap=pdf.make_stream(b"\x00\x01" * 65536),
    ))
    return pdf.make_indirect(Dictionary(
        Type=Name.Font, Subtype=Name.Type0, BaseFont=Name("/InvisibleText"),
        Encoding=Name("/Identity-H"), DescendantFonts=Array([cid]),
        ToUnicode=pdf.make_stream(_TO_UNICODE),
    ))


def _box(page):
    """The visible area in PDF units, normalised to x0 < x1, y0 < y1."""
    def norm(a):
        v = [float(x) for x in a]
        return [min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])]

    media = norm(page.mediabox)
    crop = norm(page.cropbox)
    out = [max(media[0], crop[0]), max(media[1], crop[1]),
           min(media[2], crop[2]), min(media[3], crop[3])]
    return out if out[0] < out[2] and out[1] < out[3] else media


def _to_pdf(page):
    """Map a point on the page as displayed (top-left origin) to PDF space."""
    x0, y0, x1, y1 = _box(page)
    w, h = x1 - x0, y1 - y0
    # Very large sheets may count in units bigger than a point.
    try:
        unit = float(page.obj.get("/UserUnit", 1)) or 1.0
    except Exception:
        unit = 1.0
    turn = 0
    try:
        node = page.obj
        for _ in range(32):  # /Rotate is inherited from parent nodes
            if "/Rotate" in node:
                turn = int(node["/Rotate"]) % 360
                break
            if "/Parent" not in node:
                break
            node = node["/Parent"]
    except Exception:
        turn = 0

    def convert(p):
        x, y = float(p[0]) / unit, float(p[1]) / unit
        if turn == 90:
            x, y = y, h - x
        elif turn == 180:
            x, y = w - x, h - y
        elif turn == 270:
            x, y = w - y, x
        return x0 + x, y1 - y

    size = (h, w) if turn in (90, 270) else (w, h)
    return convert, (size[0] * unit, size[1] * unit)


def _hex(text: str) -> str:
    return text.encode("utf-16-be").hex().upper()


def _word_ops(text, quad, convert):
    """Drawing operators for one line, word by word."""
    # Two bytes per character is all this font can say, so emoji and the like are
    # left out; unprintable characters (and lone surrogates) must never get in.
    text = " ".join("".join(
        c if c.isprintable() and ord(c) <= 0xFFFF else " " for c in str(text)).split())
    if not text:
        return []
    tl, _, br, bl = [convert(p) for p in quad]
    ux, uy = br[0] - bl[0], br[1] - bl[1]      # along the line
    vx, vy = tl[0] - bl[0], tl[1] - bl[1]      # up from the baseline
    length = (ux * ux + uy * uy) ** 0.5
    height = (vx * vx + vy * vy) ** 0.5
    if length < 0.5 or height < 0.5:
        return []
    ux, uy, vx, vy = ux / length, uy / length, vx / height, vy / height
    size = 0.8 * height
    # Sit slightly above the bottom of the box, where the baseline is.
    ox, oy = bl[0] + 0.2 * height * vx, bl[1] + 0.2 * height * vy

    total = _advance(text) or 1.0
    out, done = [], 0.0
    words = text.split(" ")
    for i, w in enumerate(words):
        chunk = w + (" " if i < len(words) - 1 else "")
        adv = _advance(chunk) / total * length
        sx = adv / (len(chunk) * _EM)   # horizontal size that makes it fit
        x, y = ox + done * ux, oy + done * uy
        out.append("{:.4f} {:.4f} {:.4f} {:.4f} {:.3f} {:.3f} Tm <{}> Tj".format(
            sx * ux, sx * uy, size * vx, size * vy, x, y, _hex(chunk)))
        done += adv
    return out


def _spread(texts, width, height):
    """Boxes for text whose position is unknown: evenly down the page."""
    n = max(1, len(texts))
    pitch = min(0.9 * height / n, 16.0)
    size = 0.75 * pitch
    top = 0.05 * height
    out = []
    for i, t in enumerate(texts):
        y0 = top + i * pitch
        w = min(0.9 * width, max(4.0, _advance(t) * size))
        x0 = 0.05 * width
        out.append((t, [[x0, y0], [x0 + w, y0], [x0 + w, y0 + size], [x0, y0 + size]]))
    return out


def _use_picture(pdf, page, jpeg, px_w, px_h, width, height):
    """Replace a page's contents with a picture of itself (used when its hidden
    text is nonsense and would otherwise stay searchable)."""
    img = pdf.make_stream(jpeg, Type=Name.XObject, Subtype=Name.Image, Width=px_w,
                          Height=px_h, ColorSpace=Name.DeviceRGB,
                          BitsPerComponent=8, Filter=Name.DCTDecode)
    page.obj.MediaBox = Array([0, 0, width, height])
    page.obj.Rotate = 0
    for key in ("/CropBox", "/Annots", "/UserUnit"):
        if key in page.obj:
            del page.obj[key]
    page.obj.Resources = Dictionary(XObject=Dictionary(PageImage=img))
    page.obj.Contents = pdf.make_stream(
        "q {:.4f} 0 0 {:.4f} 0 0 cm /PageImage Do Q".format(width, height).encode())


def build(pdf_bytes: bytes, pages: dict, pictures: dict = None) -> bytes:
    """Return the PDF with invisible text added.

    ``pages`` maps a 1-based page number to a list of ``(text, quad)``; ``quad``
    is four points on the displayed page (reading order: top-left, top-right,
    bottom-right, bottom-left), or None when the position is unknown.
    ``pictures`` maps a page number to ``(jpeg, px_w, px_h, width, height)``
    for pages whose original contents must be replaced by an image.
    """
    pictures = pictures or {}
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        font = None
        for number, lines in sorted(pages.items()):
            if number < 1 or number > len(pdf.pages):
                continue
            page = pdf.pages[number - 1]
            if number in pictures:
                _use_picture(pdf, page, *pictures[number])
            convert, (width, height) = _to_pdf(page)
            placed = [(t, q) for t, q in lines if q is not None]
            loose = [t for t, q in lines if q is None and str(t).strip()]
            ops = []
            for text, quad in placed + _spread(loose, width, height):
                ops += _word_ops(text, quad, convert)
            if not ops:
                continue
            if font is None:
                font = _add_font(pdf)
            name = page.add_resource(font, Name.Font, prefix="OCR")
            body = "q BT 3 Tr {} 1 Tf\n{}\nET Q".format(name, "\n".join(ops))
            # Isolate the original drawing so its leftover state cannot move or
            # clip the added text.
            page.contents_add(b"q\n", prepend=True)
            page.contents_add(b"\nQ\n" + body.encode("ascii"))
        out = io.BytesIO()
        pdf.save(out, compress_streams=True,
                 object_stream_mode=pikepdf.ObjectStreamMode.generate)
        return out.getvalue()
