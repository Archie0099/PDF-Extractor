"""Judging and reading a page's own text."""

import pymupdf as fitz
import pytest

from pipeline import textlayer
from pipeline.extractor import extract_page


def page_with(*items, w=612, h=792, **kw):
    page = fitz.open().new_page(width=w, height=h)
    for x, y, t in items:
        page.insert_text((x, y), t, fontsize=11, **kw)
    return page


GOOD = [
    "The supplier warrants that all goods delivered shall conform to the agreed specification.",
    "Invoice INV/2024/0193 for Rs. 48,750.00 dated 14/08/2025, GSTIN 00AAAAA0000A1Z0, HSN 1006.",
    "Modeled in C++ using BFS, DFS and IDDFS; JWT auth, MongoDB, Socket.IO, scikit-learn, n-gram TF-IDF.",
    "def f(x): return x**2 + y_1  # np.dot(a, b) >= 0.5 and not isinstance(z, int) or raise ValueError",
    "Dr. A. K. Rao, M.Sc., Ph.D. (IIT), Plot No. 7, Sec-22B, Chandigarh 160022, ph 98140 12345, rao@example.org",
    "Mg2+ and SO42- in H2O at 25 C; pH 7.4; 5 mL of 0.1 M NaCl; see Fig. 3b, p < 0.05 vs. control group.",
]


@pytest.mark.parametrize("text", GOOD)
def test_real_text_is_not_called_gibberish(text):
    # Program code looks odd, but stays well under the 0.5 that typed text is held to.
    assert textlayer.gibberish_share(text) < (0.4 if text.startswith("def") else 0.2)


def test_bad_ocr_is_called_gibberish():
    bad = "tlhe q~vck brwn x#ks jmps ov%r thrz lzy dgg wh ch slpt bn tbe svvn xkcdq rttw pllk mnb"
    assert textlayer.gibberish_share(bad) > 0.5


def test_other_scripts_are_left_alone():
    hindi = " ".join([chr(0x0915) + chr(0x093F) + chr(0x0924)] * 40)
    assert textlayer.gibberish_share(hindi) == 0.0


def test_undecodable_characters_are_measured():
    assert textlayer.broken_share("abc" + chr(0xFFFD) * 3 + chr(0xE012) * 3) == pytest.approx(6 / 9)
    assert textlayer.broken_share("plain text") == 0.0


def test_fake_bold_is_not_doubled():
    page = page_with((72, 100, "Total amount payable by the customer before the end of the month"),
                     (72.4, 100, "Total amount payable by the customer before the end of the month"))
    assert extract_page(page)["text"].count("Total") == 1


def test_margin_stamp_running_sideways_does_not_disturb_the_text():
    page = page_with(*[(80, 100 + 20 * i, "Body line number {} of the article text".format(i)) for i in range(8)])
    page.insert_text((30, 600), "arXiv 2401.00001 stamp up the margin", fontsize=14, rotate=90)
    lines = extract_page(page)["text"].split("\n")
    assert lines[0].startswith("Body line number 0") and lines[7].startswith("Body line number 7")
    assert "stamp up the margin" in lines[-1]


def test_wide_gaps_in_one_text_line_become_cells():
    rows = [("Date", "Details", "Amount"), ("01/04", "Opening", "100.00"), ("02/04", "Cash", "50.00"),
            ("03/04", "Cheque", "25.00")]
    page = page_with(*[(x, 100 + 18 * r, c) for r, row in enumerate(rows) for x, c in zip((60, 160, 300), row)])
    assert [ln.get("cells") for ln in extract_page(page)["lines"]] == [list(r) for r in rows]


def test_strange_but_real_typed_text_keeps_its_exact_characters():
    odd = "xkq zzt brrm q1w2 vvb nnm ptk rrt lkj hgf dsz cvb qwrt psdf"
    page = page_with(*[(72, 100 + 20 * i, odd) for i in range(8)])
    result = extract_page(page)
    assert result["source"] == "text" and result["text"].split("\n")[0] == odd


def test_blank_page_says_so_without_ocr(monkeypatch):
    from pipeline import extractor

    monkeypatch.setattr(extractor.engine, "read_page", lambda *a, **k: pytest.fail("OCR was run"))
    result = extract_page(fitz.open().new_page())
    assert result["source"] == "blank" and result["text"] == ""


def test_one_small_word_is_not_mistaken_for_a_blank_page():
    # Drawn as a picture, so only OCR can see it.
    from pipeline import extractor

    src = page_with((280, 400, "7"))
    page = fitz.open().new_page(width=612, height=792)
    page.insert_image(page.rect, pixmap=src.get_pixmap(dpi=150))
    assert not extractor._is_blank(extractor._pixels(page, extractor.safe_zoom(page.rect, 200)))


def test_typed_page_with_a_picture_of_text_keeps_both():
    pic = page_with((40, 60, "PICTURE SAYS 4417"), w=400, h=200).get_pixmap(dpi=200)
    page = page_with(*[(60, 80 + 18 * i, "Typed paragraph line number {} above the picture".format(i)) for i in range(6)])
    page.insert_image(fitz.Rect(60, 300, 552, 546), pixmap=pic)
    result = extract_page(page)
    assert result["source"] == "mixed"
    assert "4417" in result["text"] and "line number 5" in result["text"]
    assert result["text"].count("line number 5") == 1
    assert result["text"].index("line number 5") < result["text"].index("4417")


# --- nothing printed may go missing ---
def scan_of(*items, dpi=150, w=612, h=792):
    page = fitz.open().new_page(width=w, height=h)
    page.insert_image(page.rect, pixmap=page_with(*items, w=w, h=h).get_pixmap(dpi=dpi))
    return page


CLAUSES = [(70, 80 + 22 * i, "Agreement clause number {} about the rent".format(i)) for i in range(24)]


@pytest.mark.parametrize("mode", ["max", "fast"])
@pytest.mark.parametrize("stamps", [1, 5, 9])
def test_scan_under_any_amount_of_typed_text_is_read(mode, stamps):
    page = scan_of(*CLAUSES)
    for i in range(stamps):
        page.insert_text((60, 640 + 14 * i), "Received by the records office under file number 44{}, checked "
                         "and filed by the second clerk".format(i), fontsize=8)
    text = extract_page(page, mode=mode)["text"]
    assert sum("clause number {} ".format(i) in text for i in range(24)) == 24
    assert text.count("records office") == stamps


@pytest.mark.parametrize("mode", ["max", "fast"])
def test_small_picture_of_a_table_is_read(mode):
    pic = page_with((10, 25, "Loans 4417"), (10, 55, "Deposits 9921"), w=220, h=80).get_pixmap(dpi=200)
    page = page_with(*[(60, 80 + 18 * i, "Typed paragraph line number {}".format(i)) for i in range(20)])
    page.insert_image(fitz.Rect(60, 500, 280, 580), pixmap=pic)
    text = extract_page(page, mode=mode)["text"]
    assert "4417" in text and "9921" in text


def test_text_drawn_as_shapes_is_read():
    page = page_with((60, 760, "Printed from the web site of the company, all rights reserved"))
    svg = page_with(*CLAUSES[:8]).get_svg_image(text_as_path=True)
    shapes = fitz.open(stream=svg.encode(), filetype="svg")
    page.show_pdf_page(page.rect, fitz.open("pdf", shapes.convert_to_pdf()), 0)
    result = extract_page(page)
    assert "clause number 7 " in result["text"] and "all rights reserved" in result["text"]


def test_plain_typed_page_with_rules_and_bullets_needs_no_ocr(monkeypatch):
    from pipeline import extractor

    monkeypatch.setattr(extractor.engine, "read_page", lambda *a, **k: pytest.fail("OCR was run"))
    page = page_with(*CLAUSES)
    for i in range(24):
        page.draw_circle(fitz.Point(60, 76 + 22 * i), 2, fill=(0, 0, 0))
        page.draw_line(fitz.Point(50, 84 + 22 * i), fitz.Point(560, 84 + 22 * i))
    page.draw_rect(fitz.Rect(40, 40, 570, 700), color=(0, 0, 1), fill=None)
    page.draw_rect(fitz.Rect(300, 710, 500, 760), color=None, fill=(0.8, 0.9, 1))
    assert extract_page(page)["source"] == "text"


def test_logo_on_every_page_is_read_once(monkeypatch):
    from pipeline import extractor

    calls, real = [], extractor.engine.read_page
    monkeypatch.setattr(extractor.engine, "read_page", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    extractor._SEEN.clear()
    logo = page_with((5, 25, "UNION BANK 771"), w=120, h=40).get_pixmap(dpi=200)
    for n in range(4):
        page = page_with(*[(60, 200 + 20 * i, "Statement page {} line {}".format(n, i)) for i in range(10)])
        page.insert_image(fitz.Rect(60, 40, 240, 100), pixmap=logo)
        assert "771" in extract_page(page)["text"]
    assert len(calls) == 1


def _with_hidden(page, lines):
    for x, y, t in lines:
        page.insert_text((x, y), t, fontsize=11, render_mode=3)
    return page


def test_text_stored_in_a_scan_is_checked_against_the_picture():
    wrong = [(x, y, t.replace("1", "l").replace("0", "O")) for x, y, t in CLAUSES]
    result = extract_page(_with_hidden(scan_of(*CLAUSES), wrong))
    assert result["source"] == "ocr" and "clause number 10 about" in result["text"]
    assert result["confidence"] is not None and result["replaced"]


def test_faster_mode_uses_stored_text_but_does_not_call_it_exact():
    result = extract_page(_with_hidden(scan_of(*CLAUSES), CLAUSES), mode="fast")
    assert result["source"] == "stored" and "another program" in result["note"]


def test_stored_text_in_another_script_is_not_replaced_by_a_guess():
    hindi = "".join(map(chr, (0x92D, 0x93E, 0x930, 0x924)))
    layer = textlayer.TextLayer(chars=200, foreign=0.9, hidden=True, images=[(0, 0, 1, 1)],
                                words=[(0, 0, 612, 792)])
    assert textlayer.over_scan(layer) and hindi
    page = scan_of(*CLAUSES)
    from unittest import mock
    with mock.patch.object(textlayer, "inspect", return_value=layer):
        assert extract_page(page, lang="en")["source"] == "stored"


@pytest.mark.parametrize("font,old", [("ABCDEF+KrutiDev010", True), ("Kruti Dev 010", True), ("DevLys 010", True),
                                      ("Chanakya", True), ("ArialMT", False), ("NirmalaUI", False), ("Mangal", False)])
def test_old_hindi_fonts_are_recognised(font, old):
    assert bool(textlayer._LEGACY_FONT.search(font)) is old


def test_tick_boxes_are_shown_as_ticked_or_not():
    page = page_with((90, 100, "I agree to the terms of this loan"), (90, 130, "Send me marketing messages please"))
    for i, on in enumerate((True, False)):
        w = fitz.Widget()
        w.field_type, w.field_name, w.field_value = fitz.PDF_WIDGET_TYPE_CHECKBOX, "c%d" % i, on
        w.rect = fitz.Rect(70, 90 + 30 * i, 82, 102 + 30 * i)
        page.add_widget(w)
    page = fitz.open(stream=page.parent.tobytes(), filetype="pdf")[0]
    lines = [t for t in extract_page(page)["text"].split("\n") if t]
    assert lines == ["[x] I agree to the terms of this loan", "[ ] Send me marketing messages please"]


# --- pictures beside typed text, small and coloured print ---
def _picture_of(text, pt=11, dpi=200, w=None):
    """A tightly cropped picture of one line of print."""
    from PIL import Image, ImageDraw, ImageFont

    size = round(pt * dpi / 72)
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default(size)
    img = Image.new("RGB", (w or int(font.getlength(text)) + 8, int(size * 1.3)), "white")
    ImageDraw.Draw(img).text((4, 2), text, font=font, fill=(30, 50, 160))
    return fitz.Pixmap(fitz.csRGB, img.width, img.height, img.tobytes(), False), img.width * 72 / dpi, img.height * 72 / dpi


def test_two_pictures_that_look_alike_are_not_mixed_up(monkeypatch):
    from pipeline.ocr_engine import OCRPage
    from pipeline import extractor

    calls = []
    monkeypatch.setattr(extractor.engine, "read_page",
                        lambda img, **k: (calls.append(1), OCRPage())[1])
    extractor._SEEN.clear()
    amounts = ["{},{}80.00".format(a, b) for a in (3, 5, 6, 8, 9) for b in (3, 5, 6, 8, 9)]
    for amount in amounts:
        page = page_with((60, 80, "Statement for the month, copy kept on file by the office"))
        pix, w, h = _picture_of("Amount due " + amount, pt=6, w=420)
        page.insert_image(fitz.Rect(60, 300, 60 + w, 300 + h), pixmap=pix)
        extract_page(page)
    assert len(calls) == len(amounts)  # every one is read, none taken for another


@pytest.mark.parametrize("gap", [3, 14])
def test_answers_written_right_beside_typed_labels(gap):
    answers = [("Name of the account holder:", "Ravi K"), ("Amount to be paid in rupees:", "45,000"),
               ("Date:", "12/08/2026"), ("Signature of applicant:", "R Kumar")]
    page = fitz.open().new_page()
    for i, (label, answer) in enumerate(answers):
        y = 100 + 40 * i
        page.insert_text((60, y), label, fontsize=11)
        x = 60 + fitz.get_text_length(label, fontsize=11) + gap
        pix, w, h = _picture_of(answer)
        page.insert_image(fitz.Rect(x, y - 10, x + w, y - 10 + h), pixmap=pix)
    text = extract_page(page)["text"]
    for label, answer in answers:
        assert text.count(label) == 1 and answer in text


@pytest.mark.parametrize("w,h", [(595, 842), (842, 1191), (1191, 1684)])  # A4, A3, A2
@pytest.mark.parametrize("pt", [6, 8, 10])
def test_small_print_in_a_picture_is_noticed(w, h, pt):
    from pipeline import extractor

    page = page_with((60, 80, "Typed heading of this sheet, with the small print below"), w=w, h=h)
    for i in range(3):
        pix, pw, ph = _picture_of("This condition applies to every delivery made after 14 March, clause {}".format(i), pt=pt)
        page.insert_image(fitz.Rect(60, 300 + 1.4 * pt * i, 60 + pw, 300 + 1.4 * pt * i + ph), pixmap=pix)
    assert extractor._leftover(page, textlayer.inspect(page)) is not None


@pytest.mark.parametrize("ink,paper", [((255, 230, 0), (255, 255, 255)), ((200, 30, 30), (30, 120, 30)),
                                       ((255, 255, 255), (255, 225, 60)), ((255, 150, 40), (170, 200, 240)),
                                       ((205, 205, 205), (255, 255, 255))])
def test_coloured_writing_is_noticed(ink, paper):
    from PIL import Image, ImageDraw, ImageFont
    from pipeline import extractor

    img = Image.new("RGB", (900, 90), paper)
    try:
        font = ImageFont.truetype("arial.ttf", 44)
    except OSError:
        font = ImageFont.load_default(44)
    ImageDraw.Draw(img).text((20, 15), "Offer ends on 14 March 2026", font=font, fill=ink)
    page = page_with((60, 80, "Typed heading of this sheet, with a coloured banner below"))
    page.insert_image(fitz.Rect(60, 300, 420, 336), pixmap=fitz.Pixmap(fitz.csRGB, 900, 90, img.tobytes(), False))
    assert extractor._leftover(page, textlayer.inspect(page)) is not None


@pytest.mark.parametrize("mode", ["max", "fast"])
def test_hidden_text_on_part_of_a_scan_does_not_stand_for_all_of_it(mode):
    result = extract_page(_with_hidden(scan_of(*CLAUSES), CLAUSES[:2]), mode=mode)
    text = result["text"]
    assert [i for i in range(24) if text.count("clause number {} ".format(i)) != 1] == []


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [None, (30, 40, 560, 760)])
def test_box_of_a_picture_line_is_where_it_is_displayed(turn, crop):
    page = page_with((80, 120, "Typed heading of this sheet, with a picture below it"))
    pix, w, h = _picture_of("Total 48213", pt=16)
    page.insert_image(fitz.Rect(300, 500, 300 + w, 500 + h), pixmap=pix)
    if crop:
        page.set_cropbox(fitz.Rect(*crop))
    page.set_rotation(turn)
    page = fitz.open(stream=page.parent.tobytes(), filetype="pdf")[0]
    where = fitz.Rect(page.get_image_info()[0]["bbox"]) * page.rotation_matrix
    line = next(ln for ln in extract_page(page)["lines"] if "48213" in ln["text"])
    x0, y0, x1, y1 = line["box"]
    got = fitz.Rect(x0 * page.rect.width, y0 * page.rect.height, x1 * page.rect.width, y1 * page.rect.height)
    middle = (got.tl + got.br) / 2
    assert where.contains(middle) and got.get_area() < 3 * where.get_area()


@pytest.mark.parametrize("text", ["12/08/2026", "8888888888", "Amount due 3,380.00", "l l l l l l l l l l l l l"])
@pytest.mark.parametrize("pt", [6, 11])
def test_a_row_of_digits_is_not_taken_for_a_ruled_line(text, pt):
    from pipeline import extractor

    page = page_with((60, 80, "Typed heading of this sheet, with a number below it"))
    pix, w, h = _picture_of(text, pt=pt)
    page.insert_image(fitz.Rect(60, 300, 60 + w, 300 + h), pixmap=pix)
    left = extractor._leftover(page, textlayer.inspect(page))
    assert left is not None and left.area.contains(fitz.Rect(64, 302, 56 + w, 298 + h))


# --- marks, banners, tight tables, columns ---
def test_every_mark_on_the_page_is_read_once_one_is_found():
    # The big mark was noticed, and only its surroundings were read: the small line under
    # a logo and a lone digit further down were lost without a word.
    page = page_with((60, 80, "Statement for the month, copy for the office"))
    logo, w, h = _picture_of("ACME LOGO 771", pt=16)
    page.insert_image(fitz.Rect(60, 300, 60 + w, 300 + h), pixmap=logo)
    small, w, h = _picture_of("Amount due 3,680.00", pt=6)
    page.insert_image(fitz.Rect(60, 330, 60 + w, 330 + h), pixmap=small)
    page.insert_text((60, 440), "Hindi", fontsize=11)
    digit, w, h = _picture_of("5")
    page.insert_image(fitz.Rect(250, 430, 250 + w, 430 + h), pixmap=digit)
    text = extract_page(page)["text"]
    assert "771" in text and "3,680.00" in text
    assert [t.split() for t in text.split("\n") if "Hindi" in t] == [["Hindi", "5"]]


@pytest.mark.parametrize("pt", [12, 18, 26])
def test_banner_across_the_page_is_read_whole(pt):
    # Longer than one look of the detector: it was cut into overlapping pieces.
    words = "Goods once sold will not be taken back or exchanged after 14 March"
    page = page_with((60, 80, "Typed heading of this sheet, with a banner below it"), w=842, h=595)
    pix, w, h = _picture_of(words, pt=pt)
    page.insert_image(fitz.Rect(20, 300, 20 + w, 300 + h), pixmap=pix)
    assert [t for t in extract_page(page)["text"].split("\n") if "Goods" in t] == [words]


@pytest.mark.parametrize("pt", [10, 18])
def test_note_running_up_the_margin_is_read_whole_and_kept_apart(pt):
    words = "Received by the store keeper on 14 March"
    page = page_with(*[(60, 100 + 20 * i, "Typed line number {} of the letter".format(i)) for i in range(8)])
    pix, w, h = _picture_of(words, pt=pt)
    page.insert_image(fitz.Rect(540, 90, 540 + h, 90 + w), pixmap=pix, rotate=90)
    lines = [t for t in extract_page(page)["text"].split("\n") if t]
    assert lines == ["Typed line number {} of the letter".format(i) for i in range(8)] + [words]


def sheet(rows, pad, pt=11, align="lllrrr", lines=True):
    """A spreadsheet saved as PDF: every column just as wide as its longest entry."""
    page = fitz.open().new_page(width=842, height=595)
    width = [max(fitz.get_text_length(r[i], fontsize=pt) for r in rows) + 2 * pad for i in range(len(rows[0]))]
    for n, row in enumerate(rows):
        x, y = 50, 60 + n * pt * 1.4
        for i, c in enumerate(row):
            if lines:
                page.draw_rect(fitz.Rect(x, y, x + width[i], y + pt * 1.4), width=0.5)
            at = x + pad if align[i] == "l" else x + width[i] - pad - fitz.get_text_length(c, fontsize=pt)
            if c:
                page.insert_text((at, y + pt * 1.05), c, fontsize=pt)
            x += width[i]
    return page


STOCK = [["Code", "Description", "Unit", "Quantity", "Rate", "Amount"],
         ["A-101", "Cement", "Bag", "40", "380.00", "15,200.00"],
         ["A-102", "Reinforcement steel bars 12 mm", "Tonne", "2", "58,500.00", "1,17,000.00"],
         ["A-103", "River sand", "Load", "6", "4,200.00", "25,200.00"],
         ["A-104", "Bricks", "Nos", "12000", "9.50", "1,14,000.00"],
         ["A-105", "Labour", "Day", "55", "700.00", "38,500.00"]]


@pytest.mark.parametrize("pad", [2, 4, 5.4])
@pytest.mark.parametrize("lines", [True, False])
def test_tight_spreadsheet_keeps_its_columns(pad, lines):
    page = sheet(STOCK, pad, lines=lines)
    assert [ln.get("cells") for ln in extract_page(page)["lines"]] == STOCK


def test_tight_sheet_with_empty_cells_and_a_total():
    rows = [r[:] for r in STOCK]
    rows[2][3] = rows[4][2] = ""
    rows.append(["", "Total", "", "", "", "3,09,700.00"])
    assert [ln.get("cells") for ln in extract_page(sheet(rows, 3))["lines"]] == rows


@pytest.mark.parametrize("font", ["helv", "cour", "tiro"])
def test_paragraphs_are_not_taken_for_a_tight_table(font):
    import random
    import textwrap

    r = random.Random(11)
    words = ("the harvest of this year was larger than expected because rain came early and farmers in most "
             "districts could plant on time while prices stayed low for grain sold at the market").split()
    for _ in range(12):
        page = fitz.open().new_page()
        for i, t in enumerate(textwrap.wrap(" ".join(r.choice(words) for _ in range(420)), 72)):
            page.insert_text((50, 60 + 13 * i), t, fontsize=10, fontname=font)
        assert not any(ln.get("cells") for ln in extract_page(page)["lines"])


def test_two_columns_in_capitals_are_read_one_after_the_other():
    def column(name):
        return ["{} PARTY SHALL KEEP CLAUSE {}".format(name, 10 + i) for i in range(9)]

    page = page_with(*[(50, 100 + 14 * i, t) for i, t in enumerate(column("FIRST"))])
    for i, t in enumerate(column("OTHER")):
        page.insert_text((330, 100 + 14 * i), t, fontsize=11)
    assert [t for t in extract_page(page)["text"].split("\n") if t] == column("FIRST") + column("OTHER")


def test_spaced_out_pairs_are_read_across():
    pairs = [("paddy straw from the lower field", "sold to the dairy in Moga at once"),
             ("wheat husk stored since the spring", "kept for the cattle this winter"),
             ("mustard oil in tins of five litres", "sent to the shop near the station"),
             ("potatoes from the cold storage", "returned because they were spoiled"),
             ("maize cobs of the second harvest", "bought by the feed mill in Ropar"),
             ("sugarcane from the western plot", "still waiting for the lorry to come")]
    page = page_with(*[(x, 60 + 24 * i, t) for i, row in enumerate(pairs) for x, t in zip((60, 330), row)])
    lines = [t for t in extract_page(page)["text"].split("\n") if t]
    assert len(lines) == 6 and all(a in t and b in t for t, (a, b) in zip(lines, pairs))


def test_pale_part_of_a_scan_with_a_little_hidden_text_is_read():
    # The quick check for marks sees the dark lines only. In a scan, the rest counts too.
    page, src = fitz.open().new_page(width=612, height=792), page_with(*CLAUSES[:8])
    for x, y, t in CLAUSES[8:]:
        src.insert_text((x, y), t, fontsize=11, color=(0.88, 0.88, 0.88))
    page.insert_image(page.rect, pixmap=src.get_pixmap(dpi=200))
    text = extract_page(_with_hidden(page, CLAUSES[:2]))["text"]
    assert [i for i in range(24) if text.count("clause number {} ".format(i)) != 1] == []


@pytest.mark.parametrize("gap", [2.2, 3, 3.6, 5])
def test_double_borders_and_shaded_titles_need_no_ocr(monkeypatch, gap):
    # Boxed sections with a double border are common, and hold nothing to read.
    from pipeline import extractor

    monkeypatch.setattr(extractor.engine, "read_page", lambda *a, **k: pytest.fail("OCR was run"))
    page = page_with()
    for i in range(6):
        y = 60 + 110 * i
        page.draw_rect(fitz.Rect(12, y, 600, y + 110 - gap), color=(0, 0, 0), width=0.6)
        page.draw_rect(fitz.Rect(12.6, y + 0.6, 599.4, y + 18), color=None, fill=(0.81, 0.8, 0.8))
        page.draw_rect(fitz.Rect(12.6, y + 90 - gap, 125, y + 109.4 - gap), color=None, fill=(0.81, 0.8, 0.8))
        page.insert_text((20, y + 13), "Section title number {}".format(i), fontsize=11)
        page.insert_text((20, y + 40), "Typed line about jobs, projects and grades", fontsize=10)
        page.insert_text((20, y + 107 - gap), "going, going, gone: typed right above the border", fontsize=9)
    assert extract_page(page)["source"] == "text"


def test_print_between_two_lines_is_still_noticed():
    from pipeline import extractor

    page = page_with((60, 80, "Typed heading of this sheet, with a boxed amount below it"))
    pix, w, h = _picture_of("8888888888 3,380.00 8888888888 88", pt=6)
    page.insert_image(fitz.Rect(60, 300, 60 + w, 300 + h), pixmap=pix)
    page.draw_line(fitz.Point(40, 299), fitz.Point(500, 299), width=0.5)
    page.draw_line(fitz.Point(40, 301 + h), fitz.Point(500, 301 + h), width=0.5)
    assert extractor._leftover(page, textlayer.inspect(page)) is not None


@pytest.mark.parametrize("over", [0.2, 0.4, 0.7])
@pytest.mark.parametrize("turn", [0, 90])
def test_description_cut_off_by_the_next_column_stays_apart_from_it(over, turn):
    """A spreadsheet saved as PDF: the end of a long description lies under the next entry."""
    page = fitz.open().new_page()
    rows = [("Transport from Ludhiana to the m", "4521"), ("Loading and unloading of gun", "96"),
            ("Repairs to the truck after", "18,300.00"), ("Insurance for the whole sto", "-750.25")]
    for i, (name, figure) in enumerate(rows):
        x = 50 + fitz.get_text_length(name, fontsize=10) - 10 * over
        page.insert_text((50, 100 + 15 * i), name, fontsize=10)
        page.insert_text((x, 100 + 15 * i), figure, fontsize=10)
    page.set_rotation(turn)
    words = [w for f in textlayer.inspect(page).frags for w in f.text.split()]
    for name, figure in rows:
        assert name.split()[-1] in words and figure in words


def test_letters_set_close_together_stay_one_word():
    page, x = fitz.open().new_page(), 50
    for c in "Transport AVATAR 11,011.10":
        page.insert_text((x, 100), c, fontsize=12)
        x += fitz.get_text_length(c, fontsize=12) - 0.12 * 12
    assert "".join(f.text for f in textlayer.inspect(page).frags).replace(" ", "") == "TransportAVATAR11,011.10"


@pytest.mark.parametrize("stored, glyphs", [
    ([0x936, 0x94D, 0x930, 0x940], [0x41, 0x940]),                 # Hindi, one sign
    ([0x9AC, 0x9CD, 0x9AF, 0x9BE, 0x982], [0x41, 0x9BE, 0x982]),   # Bengali, two
    ([0xC2F, 0xC02], [0xC2F, 0xC02])])                             # Telugu
def test_signs_of_a_syllable_come_out_once(stored, glyphs):
    """Browsers store the letters of a syllable beside the glyphs that draw it."""
    from pipeline import searchable

    blank = fitz.open()
    blank.new_page()
    # A font in which every glyph stands for the letter of its number.
    pdf = fitz.open(stream=searchable.build(blank.tobytes(), {1: [("x", [[50, 40], [90, 40], [90, 60], [50, 60]])]}), filetype="pdf")
    page = pdf[0]
    for xref in page.get_contents():
        code = pdf.xref_stream(xref)
        pdf.update_stream(xref, code.replace(b"<0078> Tj", "/Span<</ActualText<FEFF{}>>> BDC <{}> Tj EMC".format(
            *("".join("%04X" % c for c in cs) for cs in (stored, glyphs))).encode()))
    text = "".join(f.text for f in textlayer.inspect(pdf[0]).frags)
    for sign in stored[-1:]:
        assert text.count(chr(sign)) == 1


def drawn(text, matrix="1 0 0 1 72 400", size=14, show="({}) Tj"):
    """A page with this text, written with a matrix of its own."""
    page = fitz.open().new_page()
    page.insert_text((72, 100), "x")
    page.parent.update_stream(page.get_contents()[0], "q BT /helv {} Tf {} Tm {} ET Q".format(
        size, matrix, show.format(text)).encode())
    return page


@pytest.mark.parametrize("matrix", ["1 0 0.2 1 72 400", "1 0 0.33 1 72 400", "1 0 0.6 1 72 400"])
def test_slanted_text_stays_whole(matrix):
    """Programs slant a font that has no italics."""
    assert [f.text for f in textlayer.inspect(drawn("Cash sale 1,450.00 VAT", matrix)).frags] == ["Cash sale 1,450.00 VAT"]


@pytest.mark.parametrize("angle", [8, 12, 30, 45, 60])
def test_tilted_stamp_stays_whole(angle):
    import math

    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    page = drawn("CONFIDENTIAL DRAFT copy", "{0:.4f} {1:.4f} {2:.4f} {0:.4f} 72 400".format(c, s, -s), 30)
    words = [w.text for w in textlayer._words(page, page.get_textpage(flags=textlayer._FLAGS))[0]]
    assert words == ["CONFIDENTIAL", "DRAFT", "copy"]


def test_words_with_ligatures_stay_whole():
    """One glyph for two or three letters, as in every paper set with LaTeX."""
    show = "(We study a) Tj /Span<</ActualText<FEFF006600660069>>> BDC (x) Tj EMC (ne sta) Tj " \
           "/Span<</ActualText<FEFF00660066>>> BDC (x) Tj EMC ( pro) Tj /Span<</ActualText<FEFF00660069>>> BDC (x) Tj EMC (t) Tj"
    assert [f.text for f in textlayer.inspect(drawn("", show=show)).frags] == ["We study affine staff profit"]


@pytest.mark.parametrize("sign", ["-", "+", "(", chr(0x2212), chr(0x2010), chr(0x20B9), chr(0x4F60)])
def test_figure_printed_over_a_description_keeps_its_sign_apart(sign):
    from pipeline import searchable

    blank = fitz.open()
    blank.new_page()
    row = [("Transport to Ludh", [[50, 40], [250, 40], [250, 60], [50, 60]]), (sign + "4471", [[246, 40], [300, 40], [300, 60], [246, 60]])]
    page = fitz.open(stream=searchable.build(blank.tobytes(), {1: row}), filetype="pdf")[0]
    words = [w for f in textlayer.inspect(page).frags for w in f.text.split()]
    assert "Ludh" in words and len(words) == 4


def test_words_in_hidden_text_stay_whole_behind_vowel_signs():
    """In hidden text every character is equally wide, the signs of Hindi and Tamil too."""
    from pipeline import searchable

    lines = ["".join(map(chr, c)) for c in (
        [0x917, 0x947, 0x939, 0x942, 0x901, 0x20, 0x915, 0x940, 0x20, 0x92C, 0x93F, 0x915, 0x94D, 0x930, 0x940],
        [0xBA4, 0xBAE, 0xBBF, 0xBB4, 0xBCD, 0x20, 0xBA8, 0xBC6, 0xBB2, 0xBCD])]
    blank = fitz.open()
    blank.new_page()
    hidden = [(t, [[50, 40 + 40 * i], [260, 40 + 40 * i], [260, 62 + 40 * i], [50, 62 + 40 * i]])
              for i, t in enumerate(lines)]
    page = fitz.open(stream=searchable.build(blank.tobytes(), {1: hidden}), filetype="pdf")[0]
    assert [f.text for f in textlayer.inspect(page).frags] == lines


def hidden(*lines):
    """A page with these lines in a font in which every character is equally wide."""
    from pipeline import searchable

    blank = fitz.open()
    blank.new_page()
    return fitz.open(stream=searchable.build(blank.tobytes(), {1: [
        (t, [[50, 40 + 40 * i], [260, 40 + 40 * i], [260, 62 + 40 * i], [50, 62 + 40 * i]])
        for i, t in enumerate(lines)]}), filetype="pdf")[0]


@pytest.mark.parametrize("syllables", [
    [([0xC35], [0xC35]), ([0xC38, 0xC4D, 0xC24, 0xC4D, 0xC30, 0xC02], [0xE001, 0xC38, 0xE002, 0xC02])],    # Telugu
    [([0xD35, 0xD48], [0xD48, 0xD35]), ([0xD26, 0xD4D, 0xD2F, 0xD41], [0xE001, 0xD41]), ([0xD24, 0xD3F], [0xD24, 0xD3F])],
    [([0x1000, 0x103C, 0x1031], [0x1031, 0xE001, 0x1000]), ([0x1038], [0x1038])]])                         # Burmese
def test_words_with_joined_letters_stay_whole(syllables):
    """Browsers store the letters once for a whole syllable, which is drawn with other glyphs."""
    def code_of(codes):
        return "".join("%04X" % c for c in codes)

    room = "x" * sum(len(b) for _, b in syllables)
    page = hidden(room, "4471")
    pdf = page.parent
    drawn_as = "".join("/Span<</ActualText<FEFF{}>>> BDC <{}> Tj EMC ".format(code_of(a), code_of(b)) for a, b in syllables)
    for xref in page.get_contents():
        pdf.update_stream(xref, pdf.xref_stream(xref).replace(
            "<{}> Tj".format("0078" * len(room)).encode(), drawn_as.encode()))
    text = " ".join(f.text for f in textlayer.inspect(pdf[0]).frags)
    assert text.split() == ["".join(chr(c) for a, _ in syllables for c in a), "4471"]


def test_accents_stored_on_their_own_do_not_tear_words():
    import unicodedata

    words = unicodedata.normalize("NFD", "caf\u00e9 cr\u00e8me re\u00e7u num\u00e9ro")
    assert [f.text for f in textlayer.inspect(hidden(words)).frags] == [words]


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_hindi_written_sideways_on_the_sheet_stays_whole(turn):
    line = "".join(map(chr, [0x92C, 0x948, 0x902, 0x915, 0x20, 0x917, 0x947, 0x939, 0x942, 0x901, 0x20, 0x915, 0x940]))
    page = hidden(line)
    move = {90: "0 1 -1 0 900 200", 180: "-1 0 0 -1 400 1000", 270: "0 -1 1 0 -600 500"}[turn]
    pdf = page.parent
    first = page.get_contents()[0]
    pdf.update_stream(first, "q {} cm ".format(move).encode() + pdf.xref_stream(first))
    last = pdf[0].get_contents()[-1]
    pdf.update_stream(last, pdf.xref_stream(last) + b" Q")
    layer = textlayer.inspect(pdf[0])
    assert [f.text for f in layer.frags] == [line]


@pytest.mark.parametrize("text, wanted", [
    ("x\u0304\u0304", "x\u0304\u0304"),                # the mean of means
    ("a\u0308\u0301\u0301", "a\u0308\u0301"),          # the last of two accents came twice
    ("\u0c2f\u0c02\u0c02", "\u0c2f\u0c02"), ("\u1793\u17c6\u17c6", "\u1793\u17c6")])
def test_only_signs_that_came_twice_are_dropped(text, wanted):
    assert textlayer._TWICE.sub(lambda m: m[1] or m[2], text) == wanted


def test_cut_does_not_depend_on_the_rest_of_the_page():
    """One sign without any width used to keep the whole page from being cut."""
    page = hidden("".join(map(chr, [0x1000, 0x103C, 0x1031, 0x1038])))
    for i in range(4):
        page.insert_text((50, 200 + 15 * i), "Transport from Ludhiana to", fontsize=10)
        page.insert_text((50 + fitz.get_text_length("Transport from Ludhiana to", fontsize=10) - 4, 200 + 15 * i), "1000", fontsize=10)
    words = [w for f in textlayer.inspect(page).frags for w in f.text.split()]
    assert words.count("1000") == 4 and words.count("to") == 4


def test_text_written_downwards_stays_in_its_place():
    line = "".join(map(chr, [0x6771, 0x4EAC, 0x90FD, 0x5343, 0x4EE3, 0x7530, 0x533A]))
    page = hidden("x")
    pdf = page.parent
    font = page.get_fonts()[0][0]
    pdf.xref_set_key(font, "Encoding", "/Identity-V")
    for xref in page.get_contents():
        code = pdf.xref_stream(xref)
        if b"<0078> Tj" in code:
            pdf.update_stream(xref, "q BT 3 Tr /{} 14 Tf 1 0 0 1 300 700 Tm <{}> Tj ET Q".format(
                page.get_fonts()[0][4], "".join("%04X" % ord(c) for c in line)).encode())
    layer = textlayer.inspect(pdf[0])
    assert [f.text for f in layer.frags] == [line]
    top = page.rect.height - 700  # the writing begins here and goes down, one letter height each
    assert abs(layer.words[0][1] - top) < 5 and abs(layer.words[0][3] - top - 7 * 14) < 5


@pytest.mark.parametrize("line", ["." * 90, "_" * 50, "- " * 50])
@pytest.mark.parametrize("extra", ["\u0928\u093e\u092e", "cafe\u0301"])
def test_words_typed_over_a_dotted_line_stay_apart(line, extra):
    """Also on a page with a word in Hindi, or with an accent of its own."""
    page = hidden(extra)
    page.insert_text((50, 300), "Rs.", fontsize=11)
    page.insert_text((80, 300), line, fontsize=11)
    for x, t in ((90, "4"), (105, "500"), (135, "only"), (165, "paid")):
        page.insert_text((x, 299), t, fontsize=11)
    words = [w for f in textlayer.inspect(page).frags for w in f.text.split()]
    assert [w for w in words if w in ("4", "500", "only", "paid")] == ["4", "500", "only", "paid"]


def test_table_rows_keep_the_ends_of_their_names():
    """PyMuPDF leaves lines out if none of their letters has a width, and the numbers of the
    lines below them no longer agree."""
    rows = [("1", "9145.32"), ("2", "77.10"), ("3", "650.00")]
    page = hidden("x")
    pdf = page.parent
    font = page.get_fonts()[0][4]
    name = "/Span<</ActualText<FEFF0C38>>> BDC <0C38> Tj EMC /Span<</ActualText<FEFF0C4D0C240C4D0C300C02>>> BDC <E001E0020C02> Tj EMC"
    code = "q BT 3 Tr /{} 11 Tf ".format(font) + " ".join(
        "1 0 0 1 50 {0} Tm <{1}> Tj 1 0 0 1 80 {0} Tm {2} 1 0 0 1 300 {0} Tm <{3}> Tj".format(
            700 - 15 * i, "".join("%04X" % ord(c) for c in a), name, "".join("%04X" % ord(c) for c in b))
        for i, (a, b) in enumerate(rows)) + " ET Q"
    for xref in page.get_contents():
        if b"<0078> Tj" in pdf.xref_stream(xref):
            pdf.update_stream(xref, code.encode())
    word = "\u0c38\u0c4d\u0c24\u0c4d\u0c30\u0c02"
    got = [w for f in textlayer.inspect(pdf[0]).frags for w in f.text.split()]
    assert sorted(got) == sorted([x for r in rows for x in r] + [word] * 3)


@pytest.mark.parametrize("entry", ["\u092c\u093f\u0915\u094d\u0930\u0940", "\u0c05\u0c2e\u0c4d\u0c2e\u0c15\u0c02", "\u0e02\u0e32\u0e22"])
def test_english_description_cut_off_by_an_indian_entry_stays_apart(entry):
    from pipeline import searchable

    blank = fitz.open()
    blank.new_page()
    row = [("Office rent for the month", [[50, 40], [250, 40], [250, 60], [50, 60]]), (entry, [[240, 40], [330, 40], [330, 60], [240, 60]])]
    page = fitz.open(stream=searchable.build(blank.tobytes(), {1: row}), filetype="pdf")[0]
    assert " ".join(f.text for f in textlayer.inspect(page).frags).split() == ["Office", "rent", "for", "the", "month", entry]


def test_page_keeps_its_text_if_the_closer_look_fails(monkeypatch):
    def broken(tp):
        raise KeyError("block")

    monkeypatch.setattr(textlayer, "_letters", broken)
    page = hidden("\u0928\u093e\u092e")
    page.insert_text((50, 300), "Rs. 4 500 only", fontsize=11)
    assert "Rs. 4 500 only" in " ".join(f.text for f in textlayer.inspect(page).frags)
