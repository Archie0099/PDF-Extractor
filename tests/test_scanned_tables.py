"""Tables on scans: tilt, small figures beside lines, dashes, and rows added by the user."""

import io
import random

import fitz
import numpy as np
import pytest

from pipeline import textlayer
from pipeline.extractor import extract_page
from tests.test_textlayer import page_with
from tests.test_statements_and_marks import grid, right, shapes, statement


def tilted_scan(page, dpi, tilt):
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if tilt:
        img = img.rotate(-tilt, resample=Image.BICUBIC, fillcolor="white")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    out = fitz.open().new_page(width=page.rect.width, height=page.rect.height)
    out.insert_image(out.rect, stream=buf.getvalue())
    return out


# --- 1. the tilt of a page without long lines ---------------------------------------------------
GOODS = ["Paddy PR-126", "Gunny bags", "Transport to mill", "Labour charges", "Market fee", "Cartage", "Weighing", "Cement"]


def goods(seed):
    r, rows = random.Random(seed), [["Item", "Qty", "Amount"]]
    size, pitch = r.choice([8, 9, 10]), r.choice([1.4, 1.6, 1.9])
    page = fitz.open().new_page()
    names = GOODS[:]
    r.shuffle(names)
    rows += [[n, str(r.randint(100, 900)), "{:,.2f}".format(r.uniform(100, 99999))] for n in names[:r.randint(5, 8)]]
    for i, (a, b, c) in enumerate(rows):
        y = 90 + i * size * pitch
        page.insert_text((50, y), a, fontsize=size)
        right(page, 380, y, b, size)
        right(page, 540, y, c, size)
    return page, rows


@pytest.mark.parametrize("tilt", [0, 0.4, -0.6, 1.1])
def test_amounts_of_a_scanned_table_stay_on_their_row(tilt):
    wrong = []
    for seed in range(5):
        page, rows = goods(seed)
        if grid(tilted_scan(page, 200, tilt)) != rows:
            wrong.append(seed)
    assert wrong == []


def test_name_that_ends_in_an_amount_does_not_hide_the_close_columns_beside_it():
    rows = [["Particulars", "Unit", "Bags", "Credit", "Share", "GST", "GST"],
            ["Interest at 12.50", "Kg", "312", "-2,330.87", "18%", "12%", "12%"],
            ["Transport to mill", "", "956", "673,193.75", "12%", "28%", "28%"],
            ["Bardana 27.50", "", "795", "16,771,712.30", "28%", "", "5%"],
            ["Bardana 27.50", "Qtl", "", "724,075.24", "5%", "5%", "28%"],
            ["Cheque for 1,250.00", "Kg", "448", "10,636,752.17", "18%", "18%", "12%"],
            ["Diesel @ 92.50", "", "491", "3,606.35", "5%", "18%", "12%"],
            ["Labour charges", "Kg", "690", "43,843.23", "", "5%", "28%"]]
    page = fitz.open().new_page()
    for i, row in enumerate(rows):
        y = 90 + 11.7 * i
        page.insert_text((45, y), row[0], fontsize=9)
        page.insert_text((141, y), row[1], fontsize=9)
        for x, cell in zip((191.6, 263.1, 301.1, 333.6, 366.1), row[2:]):
            right(page, x, y, cell, 9)
        page.draw_line((40, y + 3), (375, y + 3), width=0.4)
    assert grid(tilted_scan(page, 200, 0)) == rows


@pytest.mark.parametrize("tilt", [0.6, -0.5])
def test_slightly_tilted_statement_keeps_dates_and_amounts_together(tilt):
    page, want = statement(20, {5, 6, 13}, True)
    assert grid(tilted_scan(page, 200, tilt)) == want


def boxes(rows, angle, step):
    """Boxes of a page tilted by ``angle``. Their own angles come in coarse steps, as the
    detector reports them; their middles are right."""
    a = np.radians(angle)
    out = []
    for x, y, w, h in rows:
        cx, cy = x + w / 2, y + h / 2
        cx, cy = cx * np.cos(a) - cy * np.sin(a), cx * np.sin(a) + cy * np.cos(a)
        own = np.radians(round(angle / (step * h / w)) * (step * h / w))
        u, v = np.array([np.cos(own), np.sin(own)]) * w / 2, np.array([-np.sin(own), np.cos(own)]) * h / 2
        m = np.array([cx, cy])
        out.append([m - u - v, m + u - v, m + u + v, m - u + v])
    return np.array(out, np.float32)


@pytest.mark.parametrize("angle", [0, 0.3, -0.6, 1.2, 5.0, -8.0])
def test_tilt_is_measured_across_the_rows(angle):
    from pipeline.ocr_engine import measure_skew

    table = [(x, 200 + 45 * i, w, 30) for i in range(12) for x, w in ((100, 170), (800, 60), (1200, 160))]
    assert abs(measure_skew(boxes(table, angle, 4.4)) - angle) < 0.15
    two = [(x, 200 + 45 * i, w, 30) for i in range(12) for x, w in ((100, 170), (1200, 160))]
    assert abs(measure_skew(boxes(two, angle, 4.4)) - angle) < 0.15


def test_columns_that_are_not_level_do_not_look_tilted():
    from pipeline.ocr_engine import measure_skew

    text = [(100, 200 + 45 * i, 950, 30) for i in range(25)] + [(1200, 215 + 45 * i, 950, 30) for i in range(25)]
    assert abs(measure_skew(boxes(text, 0, 4.4))) < 0.35


# --- 2. small figures next to a table line ---------------------------------------------------------
def bags(figures, below, size=10, pitch=20):
    """A typed list whose Bags column is drawn as shapes, with a thin line under each row."""
    page, ink, rows = fitz.open().new_page(), fitz.open().new_page(), [["Item", "Bags", "Amount"]]
    rows += [[name, n, "{},8{}4.50".format(i + 2, i)] for i, (name, n) in enumerate(zip(GOODS, figures))]
    for i, (a, b, c) in enumerate(rows):
        y = 100 + pitch * i
        page.insert_text((50, y), a, fontsize=size)
        right(ink if i else page, 300, y, b, size)
        right(page, 500, y, c, size)
        page.draw_line(fitz.Point(46, y + below), fitz.Point(510, y + below), width=0.5)
    page.show_pdf_page(page.rect, shapes(ink), 0)
    return page, rows


@pytest.mark.parametrize("below", [3, 4, 5, 6, 8])
@pytest.mark.parametrize("figures", [["3", "8", "5", "9", "4", "7", "2", "6"], ["42", "37", "18", "95", "60", "71", "24", "56"]])
def test_small_figures_beside_table_lines_are_read(figures, below):
    page, rows = bags(figures, below)
    assert grid(page) == rows


# --- 3. dashed lines ---------------------------------------------------------------------------------
@pytest.mark.parametrize("dash", ["[3 3] 0", "[5 5] 0", "[2 2] 0", "[4 2] 0"])
@pytest.mark.parametrize("width", [0.5, 1])
def test_dashed_lines_between_rows_are_not_read(monkeypatch, dash, width):
    from pipeline import extractor

    monkeypatch.setattr(extractor.engine, "read_page", lambda *a, **k: pytest.fail("OCR was run"))
    for pitch in (16, 18, 22):
        page, rows = fitz.open().new_page(), [["Description", "HSN", "Qty", "Amount"]]
        rows += [[g, str(4100 + 7 * i), str(10 + i), "{},204.50".format(i + 1)] for i, g in enumerate(GOODS[:6])]
        for i, row in enumerate(rows):
            page.insert_text((50, 100 + pitch * i), row[0], fontsize=9)
            for x, t in zip((290, 370, 545), row[1:]):
                right(page, x, 100 + pitch * i, t, 9)
            y = 100 + pitch * (i + 0.35)
            page.draw_line(fitz.Point(48, y), fitz.Point(548, y), dashes=dash, width=width)
        assert grid(page) == rows


def test_rows_of_dashes_on_a_scan_are_no_text():
    page = page_with(*[(60, 100 + 40 * i, "Printed line number {} of the bill".format(i)) for i in range(5)])
    for i in range(5):
        page.draw_line(fitz.Point(60, 115 + 40 * i), fitz.Point(500, 115 + 40 * i), dashes="[4 4] 0", width=1)
    lines = [t for t in extract_page(tilted_scan(page, 200, 0))["text"].split("\n") if t]
    assert lines == ["Printed line number {} of the bill".format(i) for i in range(5)]


# --- 5. short figures stacked in one box ----------------------------------------------------------
@pytest.mark.parametrize("top", [55, 38])  # 38: the box also cuts into the line above
def test_column_of_short_figures_is_not_read_as_a_sideways_line(top):
    from pipeline.ocr_engine import engine
    from tests.test_ocr_engine import drawn, quad

    figures = ["31", "4", "26", "38", "81", "7"]
    img = drawn([["Number of bags counted"], *[[f] for f in figures]], [100], size=30, w=600, h=460, dy=48, y=12)
    whole = quad(90, top, 50, 345 - top)  # the detector took the column for one line
    real, engine._detect = engine._detect, lambda *a: np.stack([quad(95, 10, 340, 38), whole])
    try:
        assert [ln.text for ln in engine.read_page(img).lines] == ["Number of bags counted"] + figures
    finally:
        engine._detect = real


# --- 4. rows added by the user ------------------------------------------------------------------------
TITLES = ["Date", "Narration", "Chq No", "Withdrawal", "Deposit", "Balance"]


def three_pages():
    doc, n, balance = fitz.open(), 0, 82000.0
    for number in range(3):
        page = doc.new_page()
        page.insert_text((40, 40), "State Bank of India, Rajpura", fontsize=11)
        for i in range(12):
            n += 1
            balance += -100.0 * n
            row = TITLES if i == 0 else ["%02d/04/25" % (n % 28 + 1), "ATM Rajpura", "", "" if i % 4 == 0 else "{:,.2f}".format(2000 + 31 * n),
                                         "{:,.2f}".format(3000 + 17 * n) if i % 4 == 0 else "", "{:,.2f}".format(balance)]
            page.insert_text((40, 80 + 18 * i), row[0], fontsize=9)
            page.insert_text((100, 80 + 18 * i), row[1], fontsize=9)
            for x, t in zip((330, 405, 480, 555), row[2:]):
                if t:
                    right(page, x, 80 + 18 * i, t)
    return doc.tobytes()


def test_row_copied_on_a_later_page_keeps_its_columns(client):
    from pipeline.jobs import manager
    from tests.test_jobs import finish, upload

    jid = upload(client, three_pages())
    text = finish(client, jid)["pages"][1]["text"]
    assert "Withdrawal" not in text  # the repeated titles are hidden here
    page = manager.get(jid).pages[1]
    k = next(i for i, ln in enumerate(page.lines) if ln.get("cells") and ln["cells"][3])
    old = page.lines[k]
    rows = text.split("\n")
    rows.insert(k + 1, old["text"].replace(old["cells"][3], "9,876.75"))
    put = lambda t: client.put("/api/jobs/{}/pages/2".format(jid), json={"text": t})
    put("\n".join(rows))
    want = old["cells"][:3] + ["9,876.75"] + old["cells"][4:]
    assert page.lines[k + 1]["cells"] == want
    # Correcting that row later must not move its amount either.
    rows[k + 1] = rows[k + 1].replace("ATM Rajpura", "ATM Rajpura (corrected, see the slip)")
    put("\n".join(rows))
    assert page.lines[k + 1]["cells"] == want[:1] + ["ATM Rajpura (corrected, see the slip)"] + want[2:]


# --- 7. the last word of a wrapped entry --------------------------------------------------------------
def test_end_of_a_wrapped_entry_is_not_taken_for_a_footer(client):
    from tests.test_jobs import finish, upload

    doc = fitz.open()
    for number in range(4):
        page = doc.new_page()
        page.insert_text((60, 50), "NORTHERN GRAIN UNION", fontsize=10)
        y = 90
        for i in range(6):
            page.insert_text((60, y), "{:02d}/05/25".format(6 * number + i + 1), fontsize=9)
            page.insert_text((130, y), "UPI payment to R. Kumar", fontsize=9)
            right(page, 500, y, "{:,.2f}".format(1000 + 137 * (6 * number + i)))
            page.insert_text((130, y + 11), "OKSBI", fontsize=9)
            y += 24
    texts = [p["text"] for p in finish(client, upload(client, doc.tobytes()))["pages"]]
    assert [t.count("OKSBI") for t in texts] == [6] * 4 and not any("NORTHERN" in t for t in texts)


# --- 8. a word and an amount found as one piece -----------------------------------------------------
def test_unit_and_rate_read_as_one_piece_are_two_cells():
    from pipeline.layout import Frag, arrange

    rows = [("Paddy", "Bag", "1,384.00", "5,84,048.00"), ("Wheat", "Qtl", "279.53", "88,120.00"),
            ("Maize", "Bag", "914.20", "3,73,826.00"), ("Husk", "Nos", "60.00", "1,200.00"),
            ("Bran", "Bag", "1,149.00", "44,811.00")]
    frags = []
    for i, (a, b, c, d) in enumerate(rows):
        y, end = 100 + 40 * i, lambda x, t: (x - 14 * len(t), x)
        piece = lambda t, x0, x1: frags.append(Frag(t, x0, y, x1, y + 28, 0.99))
        piece(a, 50, 50 + 14 * len(a))
        if i == 1:  # the reader put these two together
            piece(b + " " + c, 400, 560)
        else:
            piece(b, 400, 442)
            piece(c, *end(560, c))
        piece(d, *end(800, d))
    assert [ln.cells for ln in arrange(frags)] == [list(r) for r in rows]


def test_three_dashes_in_a_cell_are_kept():
    page, rows = fitz.open().new_page(), [["Subject", "Theory", "Practical", "Total"], ["Mathematics", "071", "---", "50"],
                                          ["Physics", "068", "024", "92"], ["Chemistry", "063", "---", "35"],
                                          ["English Core", "077", "---", "87"], ["Hindi Course A", "025", "018", "43"]]
    for i, row in enumerate(rows):
        for x, t in zip((60, 250, 350, 450), row):
            page.insert_text((x, 100 + 22 * i), t, fontsize=11)
    assert grid(tilted_scan(page, 200, 0)) == rows


def test_widening_one_entry_does_not_shift_rows_added_later(client):
    from pipeline.jobs import manager
    from tests.test_jobs import finish, upload

    jid = upload(client, three_pages())
    text = finish(client, jid)["pages"][1]["text"]
    page = manager.get(jid).pages[1]
    put = lambda t: client.put("/api/jobs/{}/pages/2".format(jid), json={"text": t})
    rows = text.split("\n")
    k = next(i for i, ln in enumerate(page.lines) if ln.get("cells") and ln["cells"][3])
    old = dict(page.lines[k])
    rows[k + 1] = rows[k + 1].replace("/25", "/25 (corrected later on)", 1)
    put("\n".join(rows))
    rows.insert(k + 1, old["text"].replace(old["cells"][3], "9,876.75"))
    put("\n".join(rows))
    assert page.lines[k + 1]["cells"] == old["cells"][:3] + ["9,876.75"] + old["cells"][4:]


def test_short_dashes_read_as_a_chinese_character_become_dashes(monkeypatch):
    from pipeline.ocr_engine import OCREngine

    e = OCREngine()
    said = type("R", (), {"txts": [chr(0x4E00) * 2], "scores": [0.9]})()
    monkeypatch.setattr(e, "_recogniser", lambda *a: lambda job: said)
    assert e._read([np.zeros((30, 60, 3), np.uint8)], "en")[0] == ("--", 0.9)
    assert e._read([np.zeros((30, 60, 3), np.uint8)], "zh")[0][0] == chr(0x4E00) * 2


def test_joined_unit_and_rate_on_a_scan_make_no_empty_column():
    head = ["No", "Description", "Qty", "Unit", "Rate", "Amount"]
    rows = [head] + [[str(i + 1), GOODS[i], str(210 + 17 * i), ["Qtl", "Kg", "Bag", "Qtl", "Bag", "Nos"][i], rate, amount]
                     for i, (rate, amount) in enumerate([("279.53", "4,06,799.59"), ("4,125.70", "1,99,896.17"),
                                                         ("6,280.56", "8,05,604.51"), ("360.62", "94,615.52"),
                                                         ("9,057.82", "2,67,626.59"), ("88.10", "5,73,973.71")])]
    page = fitz.open().new_page()
    for i, row in enumerate(rows):
        y = 100 + 19 * i
        for x, t in zip((45, 90, 0, 380), row[:4]):
            if x:
                page.insert_text((x, y), t, fontsize=10)
        for x, t in ((330, row[2]), (448, row[4]), (550, row[5])):
            right(page, x, y, t, 10)
    assert grid(tilted_scan(page, 200, 0)) == rows


@pytest.mark.parametrize("clockwise", [True, False])
def test_spaced_number_printed_up_the_margin_is_one_number(clockwise):
    # Many forms carry their file number sideways in the margin.
    import cv2

    from pipeline.ocr_engine import engine
    from tests.test_ocr_engine import drawn, quad

    img = drawn([["General market report"], ["The offer was well received"]], [100], size=30, w=700, h=700, dy=60, y=30)
    number = drawn([list("86236474")], [6 + 34 * i for i in range(8)], size=34, w=290, h=48, y=4)
    img[300:590, 600:648] = cv2.rotate(number, cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE)
    boxes = np.stack([quad(95, 25, 340, 42), quad(95, 85, 400, 42), quad(600, 300, 48, 290)])
    real, engine._detect = engine._detect, lambda *a: boxes
    try:
        texts = [ln.text.replace(" ", "") for ln in engine.read_page(img).lines]
    finally:
        engine._detect = real
    assert texts == ["Generalmarketreport", "Theofferwaswellreceived", "86236474"]
