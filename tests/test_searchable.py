"""The searchable PDF: looks the same, and its words are where they are printed."""

import cv2
import pymupdf as fitz
import numpy as np
import pikepdf
import pytest

from pipeline import searchable, textlayer


def blank(w=400, h=300, rotate=0, crop=None):
    doc = fitz.open()
    page = doc.new_page(width=w, height=h)
    page.draw_rect(fitz.Rect(20, 20, 60, 60), fill=(1, 0, 0))
    if crop:
        page.set_cropbox(fitz.Rect(*crop))
    page.set_rotation(rotate)
    return doc.tobytes()


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def displayed(page, word):
    r = page.search_for(word)
    assert r, "{} not found".format(word)
    return r[0]


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [None, (10, 15, 390, 280)])
def test_words_are_found_where_they_are_printed(rotate, crop):
    out = searchable.build(blank(rotate=rotate, crop=crop), {1: [("Harvest total", box(80, 100, 240, 124))]})
    page = fitz.open(stream=out, filetype="pdf")[0]
    # get_text works in unrotated space; bring it to the page as displayed.
    words = {w[4]: fitz.Rect(w[:4]) * page.rotation_matrix for w in page.get_text("words")}
    assert set(words) == {"Harvest", "total"}
    first, last = words["Harvest"], words["total"]
    assert abs(first.x0 - 80) < 3 and abs(last.x1 - 240) < 8
    assert 95 < (first.y0 + first.y1) / 2 < 129


def test_page_looks_exactly_the_same():
    src = blank()
    out = searchable.build(src, {1: [("invisible words", box(80, 100, 240, 124))]})
    a = fitz.open(stream=src, filetype="pdf")[0].get_pixmap(dpi=100).samples
    b = fitz.open(stream=out, filetype="pdf")[0].get_pixmap(dpi=100).samples
    assert a == b


def test_any_script_can_be_copied():
    words = ["".join(map(chr, c)) for c in ([0x917, 0x947, 0x939, 0x942, 0x901], [0x4F60, 0x597D],
                                            [0x410, 0x431, 0x432])]
    out = searchable.build(blank(), {1: [(w, box(50, 40 + 40 * i, 200, 60 + 40 * i)) for i, w in enumerate(words)]})
    page = fitz.open(stream=out, filetype="pdf")[0]
    text = "".join(page.get_text().split())
    for w in words:
        assert w in text
    assert [f.text for f in textlayer.inspect(page).frags] == words


def test_tilted_line_follows_the_print():
    out = searchable.build(blank(), {1: [("slanted", [[50, 100], [250, 130], [247, 150], [47, 120]])]})
    r = displayed(fitz.open(stream=out, filetype="pdf")[0], "slanted")
    assert r.y1 - r.y0 > 30


def test_text_without_a_position_is_still_searchable():
    out = searchable.build(blank(), {1: [("first line", None), ("second line", None)]})
    page = fitz.open(stream=out, filetype="pdf")[0]
    assert displayed(page, "first").y0 < displayed(page, "second").y0


def test_leftover_drawing_state_does_not_move_the_text():
    # A page whose own content scales everything and never restores it.
    with pikepdf.open(__import__("io").BytesIO(blank())) as pdf:
        pdf.pages[0].contents_add(b" 0.1 0 0 0.1 0 0 cm ")
        buf = __import__("io").BytesIO()
        pdf.save(buf)
    out = searchable.build(buf.getvalue(), {1: [("Harvest", box(80, 100, 240, 124))]})
    assert abs(displayed(fitz.open(stream=out, filetype="pdf")[0], "Harvest").x0 - 80) < 3


def test_page_with_bad_text_is_replaced_by_its_picture():
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((50, 80), "zzgarbagezz", render_mode=3)
    ok, jpg = cv2.imencode(".jpg", np.full((300, 400, 3), 200, np.uint8))
    out = searchable.build(doc.tobytes(), {1: [("clean", box(50, 60, 120, 80))]},
                           {1: (jpg.tobytes(), 400, 300, 400.0, 300.0)})
    text = fitz.open(stream=out, filetype="pdf")[0].get_text()
    assert "clean" in text and "garbage" not in text


@pytest.mark.parametrize("lines", [[], [("", box(1, 1, 2, 2))], [("x", box(5, 5, 5, 5))],
                                   [("a" + chr(0) + chr(0xD800) + chr(0x1F33E) + "b", box(5, 5, 50, 20))]])
def test_odd_lines_do_no_harm(lines):
    assert searchable.build(blank(), {1: lines, 99: [("x", None)]}).startswith(b"%PDF")


def test_sheet_with_its_own_unit_of_length():
    with pikepdf.open(__import__("io").BytesIO(blank(w=300, h=200))) as pdf:
        pdf.pages[0].obj["/UserUnit"] = 3
        buf = __import__("io").BytesIO()
        pdf.save(buf)
    out = searchable.build(buf.getvalue(), {1: [("Harvest", box(300, 240, 480, 300))]})
    r = displayed(fitz.open(stream=out, filetype="pdf")[0], "Harvest")
    assert abs(r.x0 - 300) < 6 and 230 < r.y0 < r.y1 < 320
