"""Export extracted documents: text, Markdown, Word, Excel, JSON.

Every function takes the same input, a list of plain documents::

    {"filename": str, "status": str, "total_pages": int,
     "pages": [{"page": int, "status": "done" | "error" | "pending",
                "source": str, "confidence": float | None, "error": str | None,
                "note": str | None, "edited": bool, "text": str,
                "lines": [{"text", "confidence", "cells"?, "table"?}, ...]}]}

``lines`` may be missing, in which case ``text`` is used. The functions never
raise on odd content; a stray control character must not cost someone their
whole export.
"""

import io
import json
import math
import re

from pipeline.layout import tables_of

# Characters XML cannot hold: control codes, lone surrogates and the two
# non-characters. PDF text layers do contain them. Built from code points so that
# no invisible character ever sits in this file.
_XML_ILLEGAL = re.compile("[{}]".format("".join(
    "{}-{}".format(re.escape(chr(a)), re.escape(chr(b))) for a, b in
    ((0x00, 0x08), (0x0B, 0x0C), (0x0E, 0x1F), (0xD800, 0xDFFF), (0xFFFE, 0xFFFF)))))

_SOURCE = {"text": "text layer", "ocr": "OCR", "mixed": "text layer + OCR",
           "online": "Gemini", "handwriting": "handwriting model",
           "stored": "text stored in the scan, not checked"}


def xml_safe(value) -> str:
    return _XML_ILLEGAL.sub("", "" if value is None else str(value))


def _docs(documents):
    for d in documents if isinstance(documents, list) else []:
        if isinstance(d, dict):
            pages = d.get("pages")
            yield d, [p for p in pages if isinstance(p, dict)] if isinstance(pages, list) else []


def _lines(page):
    lines = page.get("lines")
    if isinstance(lines, list) and all(isinstance(ln, dict) for ln in lines) and lines:
        return lines
    text = page.get("text")
    return [{"text": t} for t in str(text).split("\n")] if text else []


def _problem(page):
    if page.get("status") == "error":
        return "[This page could not be read: {}]".format(page.get("error") or "unknown reason")
    if page.get("status") == "pending":
        return "[This page had not been read yet]"
    return None


def _unread(document):
    """A line saying which pages are missing because the file was stopped."""
    left = document.get("unread")
    return "[Not read, because the file was stopped: {}]".format(left) if left else None


def _blocks(lines):
    """Group lines: ``("table", rows)`` or ``("text", [line, ...])`` paragraphs."""
    out, para = [], []

    def flush():
        if para:
            out.append(("text", list(para)))
            para.clear()

    table = None
    for ln in lines:
        cells = ln.get("cells")
        if isinstance(cells, list) and ln.get("table") is not None:
            if not any(cells):  # emptied by the user
                continue
            flush()
            if table == ln["table"] and out and out[-1][0] == "table":
                out[-1][1].append([str(c or "") for c in cells])
            else:
                out.append(("table", [[str(c or "") for c in cells]]))
            table = ln["table"]
            continue
        table = None
        text = str(ln.get("text") or "")
        if text.strip():
            para.append(text)
        else:
            flush()
    flush()
    return out


# ---------------------------------------------------------------------------
# Plain text, Markdown, JSON
# ---------------------------------------------------------------------------
def to_txt(documents) -> bytes:
    out = []
    for d, pages in _docs(documents):
        out.append("===== {} =====\n".format(d.get("filename") or "Document"))
        for p in pages:
            out.append("--- Page {} ---".format(p.get("page")))
            out.append((_problem(p) or "\n".join(str(ln.get("text") or "") for ln in _lines(p))) + "\n")
        if _unread(d):
            out.append(_unread(d) + "\n")
    return "\n".join(out).encode("utf-8", "replace")


# Characters that would be taken as formatting or hidden as an HTML tag.
_MD_CHARS = re.compile(r"([\\`*<>\[\]]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9]))")


def _md(text):
    return _MD_CHARS.sub(r"\\\1", text)


def _md_row(cells):
    return "| " + " | ".join(re.sub(r"\s+", " ", _md(c)).replace("|", "\\|") for c in cells) + " |"


# Characters that would turn an ordinary line into a heading, list or quote.
_MD_START = re.compile(r"^(\s*)(#{1,6}\s|[-+*]\s|>|\d+[.)]\s|={3,}|-{3,})")


def to_md(documents) -> bytes:
    out = []
    for d, pages in _docs(documents):
        out.append("# {}\n".format(_md(str(d.get("filename") or "Document"))))
        for p in pages:
            out.append("## Page {}\n".format(p.get("page")))
            if _problem(p):
                out.append("*{}*\n".format(_problem(p).strip("[]")))
                continue
            blocks = _blocks(_lines(p))
            if not blocks:
                out.append("*(no text on this page)*\n")
            for kind, content in blocks:
                if kind == "table":
                    width = max(len(r) for r in content)
                    rows = [r + [""] * (width - len(r)) for r in content]
                    out.append(_md_row(rows[0]))
                    out.append("|" + " --- |" * width)
                    out += [_md_row(r) for r in rows[1:]]
                    out.append("")
                else:
                    # Two trailing spaces keep the line breaks of the page.
                    out.append("  \n".join(_MD_START.sub(
                        lambda m: m.group(1) + "\\" + m.group(2) if not m.group(2)[0].isdigit()
                        else m.group(1) + m.group(2).replace(".", "\\.").replace(")", "\\)"),
                        _md(t)) for t in content) + "\n")
        if _unread(d):
            out.append("*{}*\n".format(_unread(d).strip("[]")))
    return "\n".join(out).encode("utf-8", "replace")


def to_json(documents) -> bytes:
    out = []
    for d, pages in _docs(documents):
        out.append({
            "filename": d.get("filename"), "status": d.get("status"),
            "total_pages": d.get("total_pages"), "unread": d.get("unread"),
            "pages": [{
                "page": p.get("page"), "source": p.get("source"), "status": p.get("status"),
                "error": p.get("error"), "note": p.get("note"),
                "confidence": p.get("confidence"), "edited": bool(p.get("edited")),
                "text": p.get("text") or "", "tables": tables_of(_lines(p)),
            } for p in pages],
        })
    return json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8", "replace")


# ---------------------------------------------------------------------------
# Word
# ---------------------------------------------------------------------------
def build_docx(documents) -> bytes:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    first = True
    for d, pages in _docs(documents):
        if not first:
            doc.add_page_break()
        first = False
        doc.add_heading(xml_safe(d.get("filename") or "Document"), level=1)
        for p in pages:
            tag = _SOURCE.get(p.get("source"))
            conf = p.get("confidence")
            if tag and p.get("source") in ("ocr", "mixed") and isinstance(conf, (int, float)) \
                    and not isinstance(conf, bool) and math.isfinite(conf):
                tag += " ({}%)".format(round(conf * 100))
            doc.add_heading(xml_safe("Page {}{}".format(
                p.get("page"), " — " + tag if tag else "")), level=2)
            if _problem(p):
                doc.add_paragraph().add_run(xml_safe(_problem(p))).italic = True
                continue
            blocks = _blocks(_lines(p))
            if not blocks:
                doc.add_paragraph().add_run("(no text on this page)").italic = True
            for kind, content in blocks:
                if kind == "table":
                    width = max(len(r) for r in content)
                    table = doc.add_table(rows=0, cols=width)
                    table.style = "Table Grid"
                    for n, r in enumerate(content):
                        cells = table.add_row().cells
                        for i, c in enumerate(r):
                            run = cells[i].paragraphs[0].add_run(xml_safe(c))
                            run.font.size = Pt(9)
                            run.bold = n == 0
                    doc.add_paragraph()
                else:
                    para = doc.add_paragraph()
                    for i, t in enumerate(content):
                        run = para.add_run(xml_safe(t))
                        if i < len(content) - 1:
                            run.add_break()
        if _unread(d):
            doc.add_paragraph().add_run(xml_safe(_unread(d))).italic = True
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------
class NothingToExport(ValueError):
    pass


# 1,234,567 or 12,34,567 (Indian) or plain digits. A comma anywhere else ("12,50",
# "10,11,12") is a decimal comma or a list, and is left alone.
_GROUPED = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)"
_MONEY = r"(?:₹|Rs\.?|INR|\$|US\$|€|£)"
_NUMBER = re.compile(
    r"^(?P<open>\()?\s*(?P<sign>[-\u2212])?\s*(?P<cur>" + _MONEY + r")?\s*(?P<sign2>[-\u2212])?"
    r"(?P<int>" + _GROUPED + r")(?P<dec>\.\d+)?\s*(?P<close>\))?$".replace("\\u2212", chr(0x2212)))


def cell_value(text: str, comma_decimals: bool = False):
    """``(value, number_format)``. The value is a number only when the cell plainly
    holds one; if there is any doubt it stays text, exactly as printed.

    Kept as text: codes with a leading zero ("00412"), long digit runs such as
    phone, account and Aadhaar numbers (Excel would round them), comma decimals,
    lists, and "(1)", which numbers a column or a point far more often than it
    means minus one. ``comma_decimals``: in this language "1,234" may well be a
    little over one, so it is left alone too.
    """
    m = _NUMBER.match(text.strip())
    if not m or bool(m["open"]) != bool(m["close"]) or (m["sign"] and m["sign2"]):
        return text, None
    digits, dec = m["int"].replace(",", ""), m["dec"] or ""
    grouped = "," in m["int"]
    if comma_decimals and m["int"].count(",") == 1 and not dec:
        return text, None
    if len(digits) > 1 and digits[0] == "0":
        return text, None
    if not grouped and not dec and len(digits) >= 10 or len(digits) > 15:
        return text, None
    if m["open"] and not (dec or grouped or m["cur"]):
        return text, None
    value = float(digits + dec) if dec else int(digits)
    if m["open"] or m["sign"] in ("-", chr(0x2212)) or m["sign2"]:
        value = -value
    if not (dec or grouped or m["cur"]):
        return value, None
    shape = ("#,##0" if grouped else "0") + ("." + "0" * (len(dec) - 1) if dec else "")
    if m["cur"]:
        shape = '"{} "{}'.format(m["cur"], shape)
    return value, shape


def build_xlsx(documents) -> bytes:
    """One sheet per table. Raises ``NothingToExport`` if there are none."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    docs = list(_docs(documents))
    names = set()
    for no, (d, pages) in enumerate(docs, 1):
        commas = d.get("lang") in ("latin", "ru", "el")
        for p in pages:
            for t, rows in enumerate(tables_of(_lines(p)), 1):
                title = "{}Page {} table {}".format(
                    "File {} ".format(no) if len(docs) > 1 else "", p.get("page"), t)[:31]
                while title in names:
                    title = title[:28] + "_" + str(len(names))
                names.add(title)
                sheet = book.create_sheet(title)
                for r, row in enumerate(rows, 1):
                    for c, text in enumerate(row, 1):
                        value, shape = cell_value(xml_safe(text), commas)
                        cell = sheet.cell(row=r, column=c)
                        cell.value = value
                        if isinstance(value, str):
                            # Never let "=..." from a scanned page become a formula.
                            cell.data_type = "s"
                        elif shape:
                            cell.number_format = shape
                        if r == 1:
                            cell.font = Font(bold=True)
                for c in range(1, max(len(r) for r in rows) + 1):
                    longest = max(len(str(r[c - 1])) if c <= len(r) else 0 for r in rows)
                    sheet.column_dimensions[get_column_letter(c)].width = min(60, max(8, longest + 2))
                sheet.freeze_panes = "A2"
    if not names:
        raise NothingToExport("No tables were found in these pages.")
    buf = io.BytesIO()
    book.save(buf)
    return buf.getvalue()
