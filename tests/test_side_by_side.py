"""Two lists or two tables beside each other whose lines are not level, and forms, where a
value may stand lower than its label. Lists are read one after the other. Tables are read
across, because a form looks the same, but an amount must never leave its name."""

import random

import pymupdf as fitz
import numpy as np
import pytest

from pipeline.extractor import extract_page
from pipeline.ocr_engine import measure_skew
from tests.test_scanned_tables import tilted_scan
from tests.test_statements_and_marks import right

GOODS = ["Paddy PR-126", "Gunny bags", "Transport to mill", "Labour charges", "Market fee", "Cartage", "Weighing", "Cement", "Insurance"]


def two_lists(seed, shift):
    r = random.Random(seed)
    page, sides = fitz.open().new_page(), []
    for x, down in ((50, 0), (310, shift * 13)):
        names = ["{}. {} {}".format(i + 1, r.choice(GOODS), r.choice(["for April", "at Rajpura"])) for i in range(r.randint(8, 13))]
        for i, t in enumerate(names):
            page.insert_text((x, 100 + down + i * 13), t, fontsize=10)
        sides.append(names)
    return page, sides


def two_tables(seed, shift):
    r = random.Random(seed)
    amount = lambda: "{:,.2f}".format(r.uniform(100, 99999))
    page = fitz.open().new_page()
    one = [[r.choice(GOODS), str(r.randint(10, 999)), amount()] for _ in range(r.randint(6, 10))]
    two = [[r.choice(GOODS), amount()] for _ in range(r.randint(6, 10))]
    for i, (a, b, c) in enumerate(one):
        y = 100 + i * 13
        page.insert_text((45, y), a, fontsize=9)
        right(page, 190, y, b, 9)
        right(page, 275, y, c, 9)
    for i, (a, b) in enumerate(two):
        y = 100 + shift * 13 + i * 13
        page.insert_text((320, y), a, fontsize=9)
        right(page, 550, y, b, 9)
    return page, one, two


def text_of(page):
    return ["".join(ln["text"].split()) for ln in extract_page(page)["lines"] if ln["text"].strip()]


@pytest.mark.parametrize("shift", [0.35, 0.5, 0.65])
def test_lists_that_are_not_level_are_read_one_after_the_other(shift):
    page, (one, two) = two_lists(3, shift)
    want = ["".join(t.split()) for t in one + two]
    assert [t for t in (extract_page(page)["text"]).split("\n") if t.strip()] == one + two
    assert text_of(tilted_scan(page, 200, 0)) == want


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tables_that_are_not_level_keep_their_own_rows(seed):
    page, one, two = two_tables(seed, 0.5)
    lines = text_of(tilted_scan(page, 200, 0))
    for row in one + two:
        assert any("".join("".join(row).split()) in line for line in lines), row


def test_level_lists_are_still_read_across():
    page, (one, two) = two_lists(3, 0)
    first = extract_page(page)["text"].split("\n")[0]
    assert one[0] in first and two[0] in first


@pytest.mark.parametrize("down", [0, 2.5, 4, -3])
def test_form_keeps_each_value_with_its_label(down):
    fields = [("Name", "Aman Sample"), ("Father's name", "R. Sample"), ("Village", "Rajpura"), ("Date of birth", "03/05/2009"),
              ("Address", "House 12, Canal Road, Exampletown"), ("Occupation", "Farmer"), ("Vehicle no.", "XX 00 AB 1234")]
    page = fitz.open().new_page()
    for i, (a, b) in enumerate(fields):
        page.insert_text((50, 100 + 18 * i), a, fontsize=10)
        page.insert_text((190, 100 + 18 * i + down), b, fontsize=10)
    plain = lambda t: "".join(c for c in t.lower() if c.isalnum())  # a comma may be read as a full stop
    for text in (extract_page(page)["text"], extract_page(tilted_scan(page, 200, 0.5))["text"]):
        lines = [plain(t) for t in text.split("\n")]
        for a, b in fields:
            assert any(plain(a) in t and plain(b) in t for t in lines), (a, b)


@pytest.mark.parametrize("lean", [0.02, -0.03])
def test_page_photographed_at_a_slant_keeps_its_rows(lean):
    import io

    from PIL import Image

    page, rows = fitz.open().new_page(), []
    for i in range(9):
        rows.append([GOODS[i], str(311 + 37 * i), "{:,.2f}".format(8303.4 + 977 * i)])
        page.insert_text((45, 100 + 15 * i), rows[-1][0], fontsize=10)
        right(page, 330, 100 + 15 * i, rows[-1][1], 10)
        right(page, 540, 100 + 15 * i, rows[-1][2], 10)
    pix = page.get_pixmap(dpi=200)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    # The lines stay level, the upright edges lean.
    img = img.transform(img.size, Image.AFFINE, (1, lean, -lean * 400, 0, 1, 0), Image.BICUBIC, fillcolor="white")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    photo = fitz.open().new_page()
    photo.insert_image(photo.rect, stream=buf.getvalue())
    lines = text_of(photo)
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


def photo_from_the_side(page, dpi, tilt, shorter):
    """A photo in which one side of the page is ``shorter`` than the other (a share; below 0 the right one), so that the
    lines run together towards it. The upright edges stay upright."""
    import io

    import cv2
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    h, w = img.shape[:2]
    a, b = max(shorter, 0) * h / 2, max(-shorter, 0) * h / 2
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32([[0, a], [w, b], [w, h - b], [0, h - a]]))
    m = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), -tilt, 1), [0, 0, 1]]) @ m
    img = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=88)
    out = fitz.open().new_page(width=page.rect.width, height=page.rect.height)
    out.insert_image(out.rect, stream=buf.getvalue())
    return out


@pytest.mark.parametrize("tilt,shorter", [(-0.9, 0.07), (-0.9, 0.06), (0.9, -0.07), (0, 0.07)])
def test_photo_taken_from_the_side_keeps_its_rows(tilt, shorter):
    page, rows = fitz.open().new_page(), []
    for i in range(12):
        rows.append([GOODS[i % 9], "{:.2f}".format(6574.2 + 311.17 * i), "{:.2f}".format(3985.66 + 204.31 * i)])
        page.insert_text((45, 100 + 25 * i), rows[-1][0], fontsize=10)
        right(page, 385, 100 + 25 * i, rows[-1][1], 10)
        right(page, 550, 100 + 25 * i, rows[-1][2], 10)
    lines = text_of(photo_from_the_side(page, 150, tilt, shorter))
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


@pytest.mark.parametrize("seed,shift,tilt", [(0, 0.7, 0), (2, 0.3, 0.6), (8, 0.7, -0.7)])
def test_tilt_of_two_lists_is_that_of_the_print(seed, shift, tilt):
    page, (one, two) = two_lists(seed, shift)
    assert text_of(tilted_scan(page, 200, tilt)) == ["".join(t.split()) for t in one + two]


@pytest.mark.parametrize("seed,shift,tilt", [(7, 0.7, -1.4), (9, 0.3, -0.7)])
def test_tilted_tables_that_are_not_level_keep_their_own_rows(seed, shift, tilt):
    page, one, two = two_tables(seed, shift)
    lines = text_of(tilted_scan(page, 200, tilt))
    for row in one + two:
        assert any("".join("".join(row).split()) in line for line in lines), row


def test_rubbish_instead_of_print_does_not_change_the_tilt():
    r = np.random.default_rng(1)
    x, y = np.tile([50.0, 600.0], 10), np.repeat(np.arange(10) * 60.0, 2)
    quads = np.stack([np.stack(p, 1) for p in ((x, y), (x + 200, y), (x + 200, y + 30), (x, y + 30))], 1).astype(np.float32)
    for crop in (lambda: np.full((30, 200, 3), 255, np.uint8), lambda: r.integers(0, 255, (30, 200, 3)).astype(np.uint8),
                 lambda: np.zeros((2, 2, 3), np.uint8)):
        assert measure_skew(quads, [crop() for _ in quads]) == measure_skew(quads)


@pytest.mark.parametrize("shift,tilt", [(0.3, None), (0.5, None), (0.65, None), (0.5, 0)])
def test_tables_with_as_many_rows_keep_their_own_rows(shift, tilt):
    r = random.Random(4)
    page, rows = fitz.open().new_page(), []
    for x, ends, down in ((45, (205, 275), 0), (320, (480, 550), shift * 13)):
        for i in range(8):
            rows.append([r.choice(GOODS), str(r.randint(10, 999)), "{:,.2f}".format(r.uniform(100, 99999))])
            page.insert_text((x, 100 + down + i * 13), rows[-1][0], fontsize=9)
            for end, t in zip(ends, rows[-1][1:]):
                right(page, end, 100 + down + i * 13, t, 9)
    lines = text_of(page if tilt is None else tilted_scan(page, 200, tilt))
    for row in rows:
        assert any("".join("".join(row).split()) in line for line in lines), row


@pytest.mark.parametrize("last", ["remarks", "date"])
@pytest.mark.parametrize("shift,lengths", [(0.42, (8, 8)), (0.5, (6, 9)), (0.57, (9, 7))])
def test_tables_that_end_in_words_keep_their_own_rows(shift, lengths, last):
    r = random.Random(7)
    notes = ["paid", "as agreed", "short 2 bags", "see note 4", "returned", "by hand"]
    page, rows = fitz.open().new_page(), []
    for x, end, note, down, n in ((40, 190, 205, 0, lengths[0]), (315, 460, 475, shift * 13, lengths[1])):
        for i in range(n):
            y = 100 + down + i * 13
            rows.append([r.choice(GOODS), "{:,.2f}".format(r.uniform(100, 99999)),
                         r.choice(notes) if last == "remarks" else "{:02d}-11-2026".format(r.randint(1, 28))])
            page.insert_text((x, y), rows[-1][0], fontsize=9)
            right(page, end, y, rows[-1][1], 9)
            page.insert_text((note, y), rows[-1][2], fontsize=9)
    lines = text_of(page)
    for row in rows:
        assert any("".join("".join(row).split()) in line for line in lines), row


@pytest.mark.parametrize("unit", ["", "kg"])
@pytest.mark.parametrize("down,empty", [(4, 3), (5, None), (6, 7)])
def test_figures_printed_in_lower_stay_with_their_item(down, empty, unit):
    """A printed form with number and item, whose figures were filled in by a printer a little too low."""
    page, rows = fitz.open().new_page(), []
    page.insert_text((45, 60), "DAILY SHEET", fontsize=13)
    for i in range(9):
        figures = [] if i == empty else [str(130 + 41 * i), "{:,.2f}".format(4593.47 + 917 * i)]
        rows.append([str(i + 1), GOODS[i]] + ([unit] if unit and figures else []) + figures)
        y = 100 + 18 * i
        page.insert_text((45, y), rows[-1][0], fontsize=9)
        page.insert_text((75, y), rows[-1][1], fontsize=9)
        if unit and figures:
            page.insert_text((230, y + down), unit, fontsize=9)
        for end, t in zip((320, 430), figures):
            right(page, end, y + down, t, 9)
    lines = text_of(page)
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


FORMS = {"unit": (["No", "Item", "Code"], [45, 70, 205], ["Unit", "Qty", "Amount"], [265, 330, 430]),
         "marks": (["Subject", "Max"], [45, 205], ["In words", "Marks"], [270, 405]),
         "party": (["Item", "Rate"], [45, 205], ["Party", "Amount"], [290, 430]),
         "person": (["Name", "Age"], [45, 210], ["Village", "Amount"], [270, 405])}


@pytest.mark.parametrize("kind", list(FORMS))
@pytest.mark.parametrize("down,pitch,scanned", [(4.5, 18, False), (-4.5, 18, False), (5.5, 18, False), (4.8, 12, False), (5.8, 13, False),
                                                (4.5, 18, True), (4.8, 12, True)])
def test_form_filled_in_too_low_with_words_and_figures_stays_whole(kind, down, pitch, scanned):
    r = random.Random(3)
    printed, left, filled, right_ = FORMS[kind]
    words = {"Unit": ["bags", "box", "roll", "pcs"], "In words": ["sixty two", "forty", "ninety one", "fifty"],
             "Party": ["Sample Mills", "Gill Stores", "City Depot", "Cash sale"], "Village": ["Rajpura", "Patiala", "Nabha", "Samana"]}
    page, rows = fitz.open().new_page(), []
    page.insert_text((200, 50), "SAMPLE REGISTER", fontsize=14)
    for x, t in zip(left + right_, printed + filled):
        page.insert_text((x, 80), t, fontsize=10)
    for i in range(9):
        row = [str(i + 1)] if kind == "unit" else []
        row += [GOODS[i], str(r.randint(100, 999))] + [r.choice(words[filled[0]])] + [str(r.randint(20, 999)) for _ in filled[1:]]
        rows.append(row)
        for x, t in zip(left + right_, row):
            page.insert_text((x, 102 + pitch * i + (down if x in right_ else 0)), t, fontsize=9)
    lines = text_of(tilted_scan(page, 200, 0.5) if scanned else page)
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


@pytest.mark.parametrize("down", [0, 4, 6])
@pytest.mark.parametrize("paid", ["{}) Rs. 6734", "{}) 40,485.34", "{}) 228 bags"])
def test_numbered_form_with_numbered_payments_stays_whole(down, paid):
    page, rows = fitz.open().new_page(), []
    for i in range(9):
        rows.append(["{}. {}".format(i + 1, GOODS[i]), paid.format(i + 1)])
        page.insert_text((45, 100 + 14 * i), rows[-1][0], fontsize=9)
        page.insert_text((300, 100 + 14 * i + down), rows[-1][1], fontsize=9)
    lines = text_of(page)
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


@pytest.mark.parametrize("down", [0, 4, 6])
def test_numbered_form_with_numbered_instalments_stays_whole(down):
    page, rows = fitz.open().new_page(), []
    for i in range(9):
        rows.append(["{}. {}".format(i + 1, GOODS[i]), "{:,.2f}".format(11879.96 + 811 * i), "{}. {:02d}-05-2026".format(i + 1, 3 + 2 * i), "{:,.2f}".format(4503.71 + 97 * i)])
        for x, t, d in zip((45, 200, 300, 430), rows[-1], (0, 0, down, down)):
            page.insert_text((x, 100 + 14 * i + d), t, fontsize=9)
    lines = text_of(page)
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


CLIMB = {"ledger": lambda r, i: (GOODS[i % 9], "{:,.2f}".format(r.uniform(100, 99999)), "{:,.2f}".format(r.uniform(100, 99999)), str(r.randint(100, 999))),
         "one amount": lambda r, i: (["Aman Sample", "Ravi Singh", "Mohan Lal"][i % 3], GOODS[i % 9], ["Rajpura", "Nabha"][i % 2], ["cash", "cheque"][i % 2],
                                     "{:,.2f}".format(r.uniform(100, 99999))),
         "with units": lambda r, i: (GOODS[i % 9], "{} kg".format(r.randint(10, 99)), "Rs. {}".format(r.randint(1000, 9999)))}


@pytest.mark.parametrize("kind", list(CLIMB))
@pytest.mark.parametrize("climb", [2, -2, 1.5])
def test_words_that_climb_do_not_tilt_the_page(climb, kind):
    """As many people write by hand: every word goes up a little, and the rows are level."""
    r = random.Random(5)
    page, rows = fitz.open().new_page(), []
    for i in range(11):
        rows.append(CLIMB[kind](r, i))
        for x, t in zip((45, 175, 290, 380, 480) if len(rows[-1]) == 5 else (45, 230, 360, 500), rows[-1]):
            at = fitz.Point(x, 100 + 19 * i)
            page.insert_text(at, t, fontsize=11, morph=(at + (fitz.get_text_length(t, fontsize=11) / 2, 0), fitz.Matrix(climb + r.uniform(-0.3, 0.3))))
    lines = text_of(tilted_scan(page, 200, 0.6))
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


def bent(page, curl=0.0, bulge=0.0, dpi=150):
    """A photo of paper that curls up at the left or bulges in the middle, by a share of its width."""
    import io

    import cv2
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    h, w = img.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    up = curl * w * np.exp(-x / w / 0.18) - 4 * bulge * w * (x / w) * (1 - x / w)
    img = cv2.remap(img, x, (y - up).astype(np.float32), cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=88)
    out = fitz.open().new_page(width=page.rect.width, height=page.rect.height)
    out.insert_image(out.rect, stream=buf.getvalue())
    return out


@pytest.mark.parametrize("curl,bulge", [(0.02, 0), (-0.02, 0), (0.015, 0), (0, 0.008), (0, -0.008)])
def test_paper_that_is_not_flat_keeps_its_rows(curl, bulge):
    page, rows = fitz.open().new_page(), []
    names = ["Transport by truck to the yard", "Loading and unloading of bags", "Repairs to the truck",
             "Office rent for the month of May", "Insurance of stock", "Weighing"]
    for i in range(14):
        rows.append([names[i % 6], str(311 + 37 * i), "{:,.2f}".format(6646.27 + 977 * i), "{:,.2f}".format(1415.47 + 311 * i)])
        page.insert_text((45, 100 + 17 * i), rows[-1][0], fontsize=10)
        for end, t in zip((330, 430, 550), rows[-1][1:]):
            right(page, end, 100 + 17 * i, t, 10)
    lines = text_of(bent(page, curl, bulge))
    for row in rows:
        assert "".join("".join(row).split()) in lines, row


def test_any_heap_of_boxes_has_a_tilt():
    for seed in range(400):
        r = np.random.default_rng(seed)
        n = int(r.integers(1, 25))
        x, y, w, h = r.uniform(0, 900, n), r.uniform(0, 1200, n), r.uniform(2, 300, n), r.uniform(2, 40, n)
        quads = np.stack([np.stack(p, 1) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))], 1).astype(np.float32)
        assert np.isfinite(measure_skew(quads))
