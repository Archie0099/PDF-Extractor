"""Statements, receipts and mark sheets: amounts in the right column, nothing printed lost."""

import io
import random

import pymupdf as fitz
import pytest

from pipeline import textlayer
from pipeline.extractor import extract_page
from tests.test_textlayer import page_with


def right(page, x, y, text, size=9):
    page.insert_text((x - fitz.get_text_length(text, fontsize=size), y), text, fontsize=size)


def scanned(page, dpi=200):
    out = fitz.open().new_page(width=page.rect.width, height=page.rect.height)
    out.insert_image(out.rect, pixmap=page.get_pixmap(dpi=dpi))
    return out


def grid(page, **kw):
    return [ln["cells"] for ln in extract_page(page, **kw)["lines"] if ln.get("cells")]


# --- 1. a column with few entries -----------------------------------------------------------
def statement(rows, deposits, titles):
    page, want, balance = fitz.open().new_page(), [], 200000.0
    if titles:
        page.insert_text((40, 72), "Date", fontsize=9)
        page.insert_text((110, 72), "Particulars", fontsize=9)
        for x, t in ((370, "Withdrawal"), (445, "Deposit"), (550, "Balance")):
            right(page, x, 72, t)
        want.append(["Date", "Particulars", "Withdrawal", "Deposit", "Balance"])
    for i in range(rows):
        y, amount, paid_in = 90 + 18 * i, 1000.0 * (i % 7 + 1) + 400, i in deposits
        balance += amount if paid_in else -amount
        row = ["%02d/03/2025" % (i + 1), "Salary for March" if paid_in else "Cheque %d" % (4000 + i),
               "" if paid_in else "{:,.2f}".format(amount), "{:,.2f}".format(amount) if paid_in else "",
               "{:,.2f}".format(balance)]
        page.insert_text((40, y), row[0], fontsize=9)
        page.insert_text((110, y), row[1], fontsize=9)
        for x, t in zip((370, 445, 550), row[2:]):
            if t:
                right(page, x, y, t)
        want.append(row)
    return page, want


@pytest.mark.parametrize("rows,deposits,titles", [(9, {5}, False), (12, {5}, False), (25, {11}, True), (35, {3, 20}, True)])
def test_the_only_deposit_is_not_shown_as_a_withdrawal(rows, deposits, titles):
    page, want = statement(rows, deposits, titles)
    assert grid(page) == want


# --- 9. gaps no wider than the print is high ------------------------------------------------
PARTIES = [("Party", "April", "May", "June"), ("Sharma Stores", "1,384.00", "584.00", "2,250.00"),
           ("Verma Traders", "914.00", "3,826.00", "980.00"),
           ("Punjab Mandi Board", "12,49,300.00", "18,94,844.00", "21,15,000.00"),
           ("Gupta and Sons", "2,140.00", "1,115.00", "760.00"), ("Khanna Mills", "640.00", "2,205.00", "5,410.00"),
           ("Total", "12,54,378.00", "19,02,574.00", "21,24,400.00")]


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("step", [66, 70, 75])
def test_two_long_amounts_that_nearly_touch(scan, step):
    page = fitz.open().new_page()
    for i, row in enumerate(PARTIES):
        page.insert_text((50, 80 + 18 * i), row[0], fontsize=10)
        for k, t in enumerate(row[1:]):
            right(page, 300 + step * k, 80 + 18 * i, t, 10)
    assert grid(scanned(page) if scan else page) == [list(r) for r in PARTIES]


def random_table(seed):
    """A typed table of 5 to 16 rows with random entries, gaps and alignment."""
    r = random.Random(seed)
    names = ["Paddy PR-126", "Gunny bags", "Transport", "Labour charges for loading", "Market fee", "Interest",
             "Rural development fee", "Cartage to mill at Rajpura", "Weighing", "Insurance of stock in godown"]
    make = {"money": lambda: "{:,.2f}".format(r.choice([r.uniform(1, 99), r.uniform(100, 9999), r.uniform(1e4, 1e6)])),
            "int": lambda: str(r.randint(1, 9999)), "pct": lambda: "%.1f%%" % r.uniform(0, 100),
            "code": lambda: "HSN%04d" % r.randint(0, 9999),
            "date": lambda: "%02d-%02d-2025" % (r.randint(1, 28), r.randint(1, 12))}
    title = {"money": ["Amount (Rs.)", "Debit", "Rate per unit"], "int": ["Qty", "Bags"], "pct": ["Share", "GST"],
             "code": ["Code"], "date": ["Date"]}
    n, size = r.randint(4, 14), r.choice([8, 9, 10, 11])
    kinds = [r.choice(list(make)) for _ in range(r.randint(2, 5))]
    rows = [["Particulars"] + [r.choice(title[k]) for k in kinds]]
    rows += [[r.choice(names)] + [make[k]() if r.random() < 0.85 else "" for k in kinds] for _ in range(n)]
    if r.random() < 0.5:
        rows.append(["Total"] + [make[k]() if k == "money" else "" for k in kinds])
    wide = [max(fitz.get_text_length(x[c], fontsize=size) for x in rows) for c in range(len(kinds) + 1)]
    gap, pitch = r.choice([7, 10, 14, 25]), size * r.choice([1.3, 1.6, 2])
    align = ["l"] + [r.choice("rrc") if k in ("money", "int", "pct") else r.choice("lc") for k in kinds]
    page = fitz.open().new_page(width=max(595, sum(wide) + gap * len(kinds) + 100))
    for i, row in enumerate(rows):
        x = 50
        for c, t in enumerate(row):
            free = wide[c] - fitz.get_text_length(t, fontsize=size)
            if t:
                page.insert_text((x + {"l": 0, "r": free, "c": free / 2}[align[c]], 80 + i * pitch), t, fontsize=size)
            x += wide[c] + gap
    return page, rows, gap


def test_random_typed_tables_keep_every_value_in_its_column():
    wrong = []
    for seed in range(200):
        page, rows, gap = random_table(seed)
        if grid(page) != rows:
            wrong.append((seed, gap))
    assert len(wrong) <= 4, wrong  # a few cannot be told apart, such as a column that is empty but for its title


def test_title_right_above_a_table_stays_a_title():
    page = page_with((50, 66, "Statement of account for March 2025"))
    for i, row in enumerate(PARTIES):
        page.insert_text((50, 84 + 18 * i), row[0], fontsize=10)
        for k, t in enumerate(row[1:]):
            right(page, 230 + 70 * k, 84 + 18 * i, t, 10)
    lines = [ln for ln in extract_page(page)["lines"] if ln["text"]]
    assert lines[0]["text"] == "Statement of account for March 2025" and not lines[0].get("cells")
    assert [ln["cells"] for ln in lines[1:]] == [list(r) for r in PARTIES]


@pytest.mark.parametrize("read,want", [
    ("12,54,378.0019,02,574.0021,24,400.00", "12,54,378.00 19,02,574.00 21,24,400.00"),
    ("Total 1,384.00584.00", "Total 1,384.00 584.00"),
    ("1,384.005", "1,384.005"), ("192.168.10.25", "192.168.10.25"), ("1.2345.67", "1.2345.67"),
    ("12,54,378.00", "12,54,378.00"),
])
def test_amounts_run_together_by_the_reader_are_parted(read, want):
    from pipeline.ocr_engine import part_amounts

    assert part_amounts(read) == want


# --- 4. hyphens stored under another code ---------------------------------------------------
def test_minus_signs_stored_as_soft_hyphens_are_kept(client):
    # Many PDFs say "soft hyphen" (00AD) or "hyphen" (2010, 2011) where a minus is printed.
    from pipeline.export import cell_value

    for code in (0xAD, 0x2010, 0x2011):
        assert textlayer.clean(chr(code) + "3,75,000.00") == "-3,75,000.00"
        assert textlayer.clean("INV" + chr(code) + "2025") == "INV-2025"
    assert cell_value(textlayer.clean(chr(0xAD) + "75.5"))[0] == -75.5


# --- 5. small marks that are not PDF text ---------------------------------------------------
STUDENTS = ["Aman", "Bhavna", "Charan", "Deepa", "Esha", "Farid", "Gurpreet", "Harsh"]


def shapes(source):
    """The page's text as drawn outlines."""
    svg = fitz.open(stream=source.get_svg_image(text_as_path=True).encode(), filetype="svg")
    return fitz.open("pdf", svg.convert_to_pdf())


def mark_sheet(size, marks):
    page, ink = fitz.open().new_page(), fitz.open().new_page()
    for x, t in ((60, "Roll no."), (140, "Name"), (300, "Marks")):
        page.insert_text((x, 90), t, fontsize=size)
    for i, (name, mark) in enumerate(zip(STUDENTS, marks)):
        page.insert_text((60, 110 + 20 * i), str(101 + i), fontsize=size)
        page.insert_text((140, 110 + 20 * i), name, fontsize=size)
        ink.insert_text((305, 110 + 20 * i), mark, fontsize=size)
    page.show_pdf_page(page.rect, shapes(ink), 0)
    return page


@pytest.mark.parametrize("size", [9, 10, 11])
@pytest.mark.parametrize("marks", [["42", "37", "45", "29", "48", "33", "40", "26"],
                                   ["4", "7", "1", "9", "8", "7", "6", "2"], ["", "", "", "42", "", "", "", ""]])
def test_column_of_small_marks_is_read(size, marks):
    text = extract_page(mark_sheet(size, marks))["text"].split("\n")
    for i, (name, mark) in enumerate(zip(STUDENTS, marks)):
        assert next(t for t in text if name in t).split() == [str(101 + i), name] + ([mark] if mark else [])


def test_bullets_and_icons_in_front_of_text_need_no_ocr(monkeypatch):
    from pipeline import extractor

    monkeypatch.setattr(extractor.engine, "read_page", lambda *a, **k: pytest.fail("OCR was run"))
    page = fitz.open().new_page()
    for i in range(12):
        y = 100 + 30 * i
        page.insert_text((80, y), "Typed point number {} with some words behind it".format(i), fontsize=11)
        if i % 3 == 0:
            page.draw_circle(fitz.Point(70, y - 4), 3, color=(0, 0, 0), fill=(0, 0, 0))
        elif i % 3 == 1:
            page.draw_circle(fitz.Point(70, y - 4), 3.5, color=(0, 0, 0))
        else:  # an envelope, as in front of a mail address
            page.draw_rect(fitz.Rect(64, y - 8, 75, y - 0.5), color=(0, 0, 0))
            page.draw_polyline([fitz.Point(64, y - 8), fitz.Point(69.5, y - 4), fitz.Point(75, y - 8)])
    assert extract_page(page)["source"] == "text"


# --- 6. amounts in a font without a character table -----------------------------------------
def test_words_that_cannot_be_decoded_are_read_from_the_page():
    import pikepdf

    doc = fitz.open()
    page = doc.new_page()
    try:
        page.insert_font(fontname="body", fontfile="C:/Windows/Fonts/arial.ttf")
        page.insert_font(fontname="amt", fontfile="C:/Windows/Fonts/arialbd.ttf")
    except Exception:
        pytest.skip("needs the Windows fonts")
    for i, t in enumerate(["The following goods were supplied during the month of March 2025 against your order.",
                           "All goods were inspected at the mandi before loading and were accepted by your agent.",
                           "Payment is due within thirty days from the date of this invoice, by cheque or transfer.",
                           "Interest at the usual rate will be charged on amounts that remain unpaid after that date."]):
        page.insert_text((50, 70 + 18 * i), t, fontname="body", fontsize=11)
    rows = [("Gunny bags, 409", "3,73,826.00"), ("Total payable", "11,52,718.00")]
    for i, (a, b) in enumerate(rows):
        page.insert_text((50, 170 + 20 * i), a, fontname="body", fontsize=11)
        page.insert_text((400, 170 + 20 * i), b, fontname="amt", fontsize=11)
    with pikepdf.open(io.BytesIO(doc.tobytes())) as pdf:
        for font in pdf.pages[0].Resources.Font.values():
            if "Bold" in str(font.BaseFont):
                del font["/ToUnicode"]
        out = io.BytesIO()
        pdf.save(out)
    result = extract_page(fitz.open(stream=out.getvalue(), filetype="pdf")[0])
    assert result["source"] == "mixed" and chr(0xFFFD) not in result["text"]
    lines = result["text"].split("\n")
    assert all(any(a in t and b in t for t in lines) for a, b in rows)


# --- 7. a stamp on a scan with hidden text ---------------------------------------------------
@pytest.mark.parametrize("stamp", ["", "Page 1 of 3", "Downloaded from ebranch.example on 04/07/2025"])
def test_visible_stamp_does_not_vouch_for_hidden_text(stamp):
    lines = ["Statement of dues for the year 2024-25", "Principal outstanding Rs. 4,18,250.00",
             "Interest charged Rs. 38,640.00", "Late fee Rs. 1,250.00", "Total payable Rs. 4,58,140.00"]
    src = page_with(*[(70, 90 + 24 * i, t) for i, t in enumerate(lines)])
    page = scanned(src, 150)
    for i, t in enumerate(lines):  # what the other program misread
        page.insert_text((70, 90 + 24 * i), t.replace("4,18,250", "4,13,250"), fontsize=11, render_mode=3)
    if stamp:
        page.insert_text((360, 780), stamp, fontsize=8)
    result = extract_page(page)
    assert "4,18,250.00" in result["text"] and "4,13,250" not in result["text"]
    assert stamp in result["text"]
    assert "not checked" in (extract_page(page, mode="fast")["note"] or "")


# --- 10. fine print taken for a ruled line ----------------------------------------------------
def test_one_line_of_fine_print_is_not_taken_for_a_rule():
    from pipeline import extractor

    texts = ["Payment of Rs. 4,18,250.00 is due before 30/06/2025", "Goods once sold are not taken back",
             "Late payment attracts interest at 18% a year from the due date"]
    dropped = []
    for size in (5, 5.5, 6, 6.5, 8):
        for n, text in enumerate(texts):
            for k in range(4):
                page = page_with(*[(60, 80 + 18 * i, "Typed paragraph number {} of the letter".format(i)) for i in range(8)])
                ink = fitz.open().new_page(width=612, height=792)
                ink.insert_text((60 + 0.13 * k, 500 + 0.37 * k), text, fontsize=size)
                page.show_pdf_page(page.rect, shapes(ink), 0)
                if extractor._leftover(page, textlayer.inspect(page)) is None:
                    dropped.append((size, n, k))
    assert dropped == []


# --- borders, icons and emblems are not figures --------------------------------------
def test_icon_glued_to_a_word_does_not_make_the_word_unreadable():
    lost, icon = chr(0xFFFD), chr(0xF09B)
    for word in (lost + "github.com/example-name", icon + "github.com", icon, lost, "rao@example.org" + lost):
        assert not textlayer._is_undecoded(word)
    for word in (lost * 9, "of" + lost + "ce", icon * 3, "1" + lost + ",250"):
        assert textlayer._is_undecoded(word)


def test_borders_are_not_read_as_figures():
    page = fitz.open().new_page()
    for i in range(5):  # boxes with double borders, and one drawn word so that OCR has to look
        y = 60 + 60 * i
        for d in (0, 3):
            page.draw_rect(fitz.Rect(20 + d, y + d, 575 - d, y + 50 - d), color=(0, 0, 0), width=0.7)
        page.insert_text((30, y + 22), "Mobile : 90000 0000{}".format(i), fontsize=10)
        page.insert_text((330, y + 22), "Section {} of the form".format(i), fontsize=10)
    ink = fitz.open().new_page()
    ink.insert_text((200, 95 + 48), "Approved", fontsize=11)
    page.show_pdf_page(page.rect, shapes(ink), 0)
    result = extract_page(page)
    assert result["source"] == "mixed"
    want = ["Mobile", ":", "90000", "Section", "of", "the", "form", "Approved"]
    extra = [w for t in result["text"].split("\n") for w in t.split() if w not in want]
    assert sorted(extra) == sorted(["0000{}".format(i) for i in range(5)] + [str(i) for i in range(5)])


def test_huge_lone_character_is_marked_to_be_checked():
    # A round emblem is "read" as 0. It may also be a real initial, so it is kept, but marked.
    page = page_with(*[(60, 200 + 18 * i, "Typed line number {} of the letter".format(i)) for i in range(6)])
    logo = fitz.open().new_page(width=80, height=80)
    logo.draw_circle(fitz.Point(40, 40), 30, color=(0, 0, 0.5), width=7)
    page.insert_image(fitz.Rect(60, 60, 140, 140), pixmap=logo.get_pixmap(dpi=200))
    for ln in extract_page(page)["lines"]:
        if ln["confidence"] is not None:
            assert ln["confidence"] < 0.85, ln


def test_tall_narrow_mark_alone_on_the_page():
    page = page_with((60, 80, "Typed heading of this sheet, with a bracket beside it"))
    for dx in (0, 3):  # not one clean line, so it is no border
        page.draw_polyline([fitz.Point(300 + dx + (y % 3), 200 + 4 * y) for y in range(12)], color=(0, 0, 0))
    assert "Typed heading" in extract_page(page)["text"]


# --- 2. the rupee sign ------------------------------------------------------------------------
RUPEE = chr(0x20B9)


@pytest.mark.parametrize("font,dpi", [("arial.ttf", 300), ("times.ttf", 200)])
def test_rupee_sign_is_not_read_as_a_three(font, dpi):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from pipeline.ocr_engine import engine

    amounts = ["66,42,052", "69,37,988", "90,388.50", "654.50", "33,915.50", "46,099", "42,946", "718.50", "84,743",
               "855.50", "66,100", "45,540.00", "9,41,270.00", "3,200.00", "35,018"]
    scale = dpi / 72
    try:
        ink = ImageFont.truetype("C:/Windows/Fonts/" + font, round(10 * scale))
    except OSError:
        pytest.skip("needs the Windows fonts")
    img = Image.new("L", (int(300 * scale), int(20 * len(amounts) * scale) + 60), 255)
    for i, t in enumerate(amounts):
        ImageDraw.Draw(img).text((60, 30 + int(20 * i * scale)), RUPEE + t, fill=40, font=ink)
    grey = cv2.GaussianBlur(np.array(img).astype(np.float32), (0, 0), 0.6) * 0.85 + 25
    grey = (grey + np.random.default_rng(1).normal(0, 4, grey.shape)).clip(0, 255).astype(np.uint8)
    read = [ln.text.lstrip(RUPEE + " ") for ln in engine.read_page(grey, fast=True).lines]
    assert read == amounts


def test_strange_signs_before_an_amount_and_impossible_groupings():
    from pipeline.ocr_engine import fix_rupee, is_odd_amount

    for sign in (chr(0x5929), chr(0x66F4), chr(0x304D) + " "):  # characters the reader took it for
        assert fix_rupee("Paid " + sign + "84,743.00") == "Paid " + RUPEE + "84,743.00"
    yen, euro = chr(0xA5), chr(0x20AC)
    assert fix_rupee(yen + "66,42,052") == RUPEE + "66,42,052"  # only rupees are grouped like this
    assert fix_rupee(yen + "66,420") == yen + "66,420" and fix_rupee(euro + "1,250.00") == euro + "1,250.00"
    assert fix_rupee(chr(0x5929) + chr(0x5929)) == chr(0x5929) * 2
    assert is_odd_amount("Total 358,62,565.00") and is_odd_amount("366,42,052")
    for fine in ("58,62,565.00", "358,625.00", "1,358,625", "10,11,12", "3,58,62,565", "359", "GST 18%"):
        assert not is_odd_amount(fine)


# --- 3. amounts that repeat on every page -----------------------------------------------------
def _client_text(client, doc, **form):
    from tests.test_jobs import finish, upload

    return [p["text"] for p in finish(client, upload(client, doc.tobytes(), **form))["pages"]]


def test_same_amount_on_every_receipt_is_not_a_header(client):
    doc = fitz.open()
    for k, month in enumerate(["April", "May", "June", "July", "August", "September"]):
        page = doc.new_page()
        for i, t in enumerate(["NORTHERN ESTATES", "Receipt no. {}".format(101 + k), "Date: 05/{:02d}/2025".format(4 + k),
                               "Received with thanks from Mr. A. Sharma", "the rent for the month of {} 2025".format(month),
                               "for the shop at 14 Mandi Road, Rajpura", "Amount: Rs. 15,000.00 (Rupees fifteen thousand only)",
                               "Paid by cheque on Punjab National Bank", "Page {}".format(k + 1)]):
            page.insert_text((60, 80 + 22 * i), t, fontsize=11)
    texts = _client_text(client, doc)
    assert all("Amount: Rs. 15,000.00" in t for t in texts)
    assert not any("NORTHERN ESTATES" in t or "Page " in t for t in texts)  # those still go


def test_rows_that_repeat_in_a_table_are_kept(client):
    doc = fitz.open()
    for k in range(5):
        page = doc.new_page()
        page.insert_text((60, 60), "NORTHERN PAPER WORKS", fontsize=11)
        rows = [("Item", "Amount"), ("Basic pay", "35,000.00"), ("Overtime", "{}.00".format(500 + 130 * k)),
                ("Night allowance", "{}.00".format(900 + 75 * k)), ("House rent", "14,000.00"), ("Loan recovery", "5,000.00"),
                ("Bags lifted", "240")]
        for i, (a, b) in enumerate(rows):
            page.insert_text((60, 90 + 18 * i), a, fontsize=10)
            right(page, 300, 90 + 18 * i, b, 10)
    texts = _client_text(client, doc)
    assert all("5,000.00" in t and "240" in t and "35,000.00" in t for t in texts)
    assert sum("Item" in t for t in texts) == 1  # column titles once


# --- 13. a line checked while the page's editor is open ----------------------------------------
def test_line_checked_while_the_editor_is_open_does_not_block_saving(client):
    from tests.test_jobs import finish, picture_pdf, upload

    jid = upload(client, picture_pdf(1))
    was = finish(client, jid)["pages"][0]["text"]
    lines = was.split("\n")
    put = lambda text: client.put("/api/jobs/{}/pages/1".format(jid), json={"text": text, "was": was})
    check = lambda n, new: client.post("/api/jobs/{}/pages/1/check".format(jid),
                                       json={"line": n, "was": lines[n], "text": new}).status_code
    assert check(1, lines[1] + " CHECKED") == 200
    r = put(was.replace(lines[0], "My own first line") + "\nand one more at the end")
    assert r.status_code == 200
    assert r.json()["text"].split("\n")[:2] == ["My own first line", lines[1] + " CHECKED"]
    assert r.json()["text"].endswith("and one more at the end")


def test_same_line_changed_in_both_places_is_still_refused(client):
    from tests.test_jobs import finish, picture_pdf, upload

    jid = upload(client, picture_pdf(1))
    was = finish(client, jid)["pages"][0]["text"]
    lines = was.split("\n")
    client.post("/api/jobs/{}/pages/1/check".format(jid), json={"line": 1, "was": lines[1], "text": "checked version"})
    r = client.put("/api/jobs/{}/pages/1".format(jid), json={"text": was.replace(lines[1], "editor version"), "was": was})
    assert r.status_code == 409


# --- 14. what Gemini may wrap around its answer --------------------------------------------------
def test_wrapping_around_a_gemini_reply_is_not_page_text():
    from pipeline.online_ocr import _extract_text

    def reply(*parts):
        return {"candidates": [{"finishReason": "STOP", "content": {"parts": list(parts)}}]}

    assert _extract_text(reply({"text": "```text\nLine one\nLine two\n```"})) == "Line one\nLine two"
    assert _extract_text(reply({"text": "Let me look closely.", "thought": True}, {"text": "Line one"})) == "Line one"
    inside = "Example:\n```\ncode\n```\nEnd"
    assert _extract_text(reply({"text": inside})) == inside


def test_two_amounts_with_one_space_between_them_are_two_cells():
    from pipeline.layout import format_rows
    from tests.test_jobs import apply_edit

    rows = [["Date", "Particulars", "Withdrawal", "Deposit", "Balance"],
            ["01/03/2025", "Cheque 112", "2,385.90", "", "962,167.86"],
            ["02/03/2025", "Cash", "", "400.00", "962,567.86"]]
    lines = [{"text": t, "cells": list(c), "table": 0} for t, c in zip(format_rows(rows), rows)]
    text = lines[1]["text"]
    end = text.index("962,167.86")
    moved = text[:text.index("2,385.90")].ljust(end - 9) + "2,385.90 962,167.86"
    out = apply_edit(lines, "\n".join([lines[0]["text"], moved, lines[2]["text"]]))
    assert out[1]["cells"] == ["01/03/2025", "Cheque 112", "", "2,385.90", "962,167.86"]


def test_other_signs_read_for_a_rupee():
    from pipeline.ocr_engine import fix_rupee

    assert fix_rupee(chr(0x2260) + "11,21,808.00") == RUPEE + "11,21,808.00" and fix_rupee("{18,455") == RUPEE + "18,455"
    assert fix_rupee("{18}") == "{18}" and fix_rupee("x " + chr(0x2260) + "5") == "x " + chr(0x2260) + "5"


def test_row_far_above_a_table_does_not_join_it():
    # The month names under a chart, with a table of goods some way below.
    page = fitz.open().new_page()
    for i, t in enumerate(["Apr", "May", "Jun", "Jul", "Aug", "Sep"]):
        page.insert_text((90 + 70 * i, 200), t, fontsize=9)
    rows = [["Item", "Qty", "Amount"], ["Paddy", "422", "5,84,048.00"], ["Gunny bags", "409", "3,73,826.00"],
            ["Transport", "156", "1,94,844.00"], ["Total", "", "11,52,718.00"]]
    for i, (a, b, c) in enumerate(rows):
        page.insert_text((60, 260 + 20 * i), a, fontsize=11)
        right(page, 380, 260 + 20 * i, b, 11)
        right(page, 520, 260 + 20 * i, c, 11)
    assert grid(page) == rows


def test_icon_read_as_a_chinese_character_is_marked(monkeypatch):
    import numpy as np

    from pipeline.ocr_engine import OCREngine

    class Reader:
        def __call__(self, job):
            return type("R", (), {"txts": [self.text], "scores": [0.97]})()

    e, reader = OCREngine(), Reader()
    monkeypatch.setattr(e, "_recogniser", lambda *a: reader)
    crop = [np.zeros((30, 60, 3), np.uint8)]
    for text, lang, sure in ((chr(0x76EE), "en", False), (chr(0x65E5) * 3, "en", False), ("Total 45", "en", True),
                             (chr(0x76EE), "zh", True)):
        reader.text = text
        assert (e._read(crop, lang)[0][1] >= 0.85) is sure
