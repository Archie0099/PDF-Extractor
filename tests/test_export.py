"""Downloads: Word, Excel and Markdown. What the browser sends must never crash them."""

import zipfile
import io

import pytest

from pipeline.export import build_docx


def _is_docx(data: bytes) -> bool:
    # A .docx file is a zip with this entry.
    if not data:
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return "word/document.xml" in z.namelist()
    except zipfile.BadZipFile:
        return False


def test_well_formed_roundtrips():
    docs = [{
        "filename": "report.pdf",
        "pages": [
            {"page": 1, "source": "text", "confidence": None, "text": "hello\nworld"},
            {"page": 2, "source": "ocr", "confidence": 0.91, "text": "scanned line"},
        ],
    }]
    data = build_docx(docs)
    assert _is_docx(data)


def test_empty_list():
    assert _is_docx(build_docx([]))


@pytest.mark.parametrize("bad", [
    "notalist",
    None,
    42,
    ["a", "b"],
    [{"filename": "f", "pages": "oops"}],
    [{"filename": "f", "pages": ["x"]}],
    [{"filename": "f", "pages": [{"page": 1, "source": "ocr", "text": 123}]}],
    [{"filename": None, "pages": [{"page": 1, "text": None}]}],
])
def test_malformed_payloads_never_crash(bad):
    # Each of them still gives a file.
    data = build_docx(bad)
    assert _is_docx(data)


@pytest.mark.parametrize("ctrl", ["\x00", "\x07", "\x0b", "\x0c", "\x1b", "\x1f"])
def test_xml_illegal_control_chars_dont_crash(ctrl):
    # A form feed can come from the text of a PDF. Word files may not contain any of these.
    docs = [{"filename": "f" + ctrl, "pages": [
        {"page": 1, "source": "text", "text": "before" + ctrl + "after"},
    ]}]
    data = build_docx(docs)
    assert _is_docx(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    assert ctrl not in xml
    assert "beforeafter" in xml


def test_legal_whitespace_preserved():
    # Tabs and line breaks are allowed and stay.
    from pipeline.export import xml_safe
    assert xml_safe("tab\there\r\nline") == "tab\there\r\nline"
    data = build_docx([{"filename": "f", "pages": [
        {"page": 1, "source": "text", "text": "tab\there\nnext line"},
    ]}])
    assert _is_docx(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    assert "next line" in xml


@pytest.mark.parametrize("conf", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_confidence_doesnt_crash(conf):
    # json.loads accepts NaN and Infinity.
    docs = [{"filename": "f", "pages": [
        {"page": 1, "source": "ocr", "confidence": conf, "text": "hi"},
    ]}]
    assert _is_docx(build_docx(docs))


def test_blank_page_gets_placeholder():
    docs = [{"filename": "x", "pages": [{"page": 1, "source": "text", "text": "  "}]}]
    data = build_docx(docs)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    assert "no text on this page" in xml


def testxml_safe_strips_surrogates_and_noncharacters():
    from pipeline.export import xml_safe
    # Half characters and U+FFFE are not allowed in a Word file either.
    assert xml_safe("a" + chr(0xD800) + "b") == "ab"
    assert xml_safe("a" + chr(0xFFFE) + "b") == "ab"
    assert xml_safe("a" + chr(0xFFFF) + "b") == "ab"
    # Other languages and emoji stay.
    assert xml_safe("café\t\n\r 日本語") == "café\t\n\r 日本語"


def test_surrogate_and_noncharacters_do_not_abort_multidoc_export():
    # PyMuPDF can return such characters for a PDF with broken fonts. One of them cost the
    # whole download, with all other documents in it.
    bad = "stray" + chr(0xD800) + "and" + chr(0xFFFE) + chr(0xFFFF) + "end"
    docs = [
        {"filename": "Doc A", "pages": [{"page": 1, "source": "text", "text": "good text here"}]},
        {"filename": "Doc B", "pages": [{"page": 1, "text": bad}]},
    ]
    data = build_docx(docs)
    assert _is_docx(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert "good text here" in xml  # the other document


# --- tables, Markdown, Excel ---
TABLE = [{"text": "Item  Qty", "cells": ["Item", "Qty"], "table": 0},
         {"text": "Rice | fine  1,200.50", "cells": ["Rice | fine", "1,200.50"], "table": 0}]


def doc(lines, **page):
    return [{"filename": "f.pdf", "pages": [dict({"page": 1, "status": "done", "source": "ocr", "lines": lines}, **page)]}]


def test_markdown_table_and_awkward_lines():
    from pipeline.export import to_md

    out = to_md(doc([{"text": "# not a heading"}, {"text": "1. not a list"}, {"text": ""}] + TABLE)).decode()
    assert "| Item | Qty |\n| --- | --- |\n| Rice \\| fine | 1,200.50 |" in out
    assert "\\# not a heading" in out and "1\\. not a list" in out


def test_word_table_has_real_cells():
    from docx import Document

    d = Document(io.BytesIO(build_docx(doc([{"text": "Above"}] + TABLE))))
    assert [[c.text for c in r.cells] for r in d.tables[0].rows] == [["Item", "Qty"], ["Rice | fine", "1,200.50"]]


def sheet(rows):
    from openpyxl import load_workbook
    from pipeline.export import build_xlsx

    lines = [{"text": "", "cells": r, "table": 0} for r in rows]
    return load_workbook(io.BytesIO(build_xlsx(doc(lines)))).worksheets[0]


@pytest.mark.parametrize("text,value,shown", [
    ("1,23,456.50", 123456.5, "#,##0.00"), ("12,34,567", 1234567, "#,##0"), ("1,234", 1234, "#,##0"),
    ("42", 42, "General"), ("-42", -42, "General"), ("(1,200)", -1200, "#,##0"),
    ("Rs. 40", 40, '"Rs. "0'), ("$1,500.00", 1500.0, '"$ "#,##0.00'),
    ("0.0045", 0.0045, "0.0000"),                       # every printed decimal stays visible
])
def test_excel_numbers(text, value, shown):
    cell = sheet([["What", "Value"], ["x", text]])["B2"]
    assert cell.value == value and cell.data_type == "n" and cell.number_format == shown


@pytest.mark.parametrize("text", [
    "12,50", "3,14", "10,11,12", "1,2345",              # decimal commas and lists, not thousands
    "(1)", "(300)", "5-", "00412", "9876543210", "12 kg", "12.5%", "01/04/25", "1.", "PR-126", "+91"])
def test_excel_leaves_everything_doubtful_as_printed(text):
    cell = sheet([["What", "Value"], ["x", text]])["B2"]
    assert cell.value == text and cell.data_type == "s"


def test_excel_minds_languages_with_decimal_commas():
    from pipeline.export import cell_value

    assert cell_value("1,234", comma_decimals=True) == ("1,234", None)
    assert cell_value("1,234,567", comma_decimals=True)[0] == 1234567


def test_markdown_hides_nothing():
    from pipeline.export import to_md

    out = to_md(doc([{"text": "Dear <Name>, 5 * 3 <!-- note --> snake_case"}])).decode()
    assert "Dear \\<Name\\>, 5 \\* 3 \\<!-- note --\\> snake_case" in out


def test_stopped_file_says_which_pages_are_missing():
    from pipeline.export import to_md, to_txt

    d = doc([{"text": "one"}])
    d[0]["unread"] = "pages 2-9"
    for make in (to_txt, to_md):
        assert "Not read, because the file was stopped: pages 2-9" in make(d).decode()


def test_excel_never_turns_scanned_text_into_a_formula():
    ws = sheet([["a", "b"], ["=1+1", "=HYPERLINK(\"http://x\")"], ["+cmd", "@x"]])
    assert ws["A2"].value == "=1+1" and ws["A2"].data_type == "s" and ws["B2"].data_type == "s"


def test_excel_without_tables_says_so():
    from pipeline.export import NothingToExport, build_xlsx

    with pytest.raises(NothingToExport):
        build_xlsx(doc([{"text": "just words"}]))


def test_unread_pages_are_marked_not_hidden():
    from pipeline.export import to_txt

    out = to_txt(doc([], status="error", error="too dark")).decode()
    assert "[This page could not be read: too dark]" in out
