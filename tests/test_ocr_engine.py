"""The local OCR engine: geometry helpers, start-up safety, whole-page reading."""

import cv2
import numpy as np
import pytest

from pipeline import ocr_engine
from pipeline.ocr_engine import LANGUAGES, OCREngine, _turn_points, engine, measure_skew


def quad(x, y, w, h, angle=0.0):
    a = np.radians(angle)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    p = np.array([x, y], float)
    return np.array([p, p + w * u, p + w * u + h * v, p + h * v], np.float32)


# --- tilt ------------------------------------------------------------------------
def test_skew_ignores_page_shape():
    # A line at the top left and one at the bottom right, both level.
    assert measure_skew(np.stack([quad(100, 50, 500, 40), quad(1800, 3000, 400, 40)])) == 0.0


@pytest.mark.parametrize("angle", [-9.0, -1.5, 0.7, 5.0, 12.0])
def test_skew_is_measured_from_the_lines(angle):
    quads = np.stack([quad(200, 100 + 90 * i, 900 + 40 * i, 40, angle) for i in range(8)])
    assert abs(measure_skew(quads) - angle) < 0.1


def test_skew_of_nothing_or_of_specks_is_zero():
    assert measure_skew(np.zeros((0, 4, 2), np.float32)) == 0.0
    assert measure_skew(np.stack([quad(5, 5, 20, 20, 13)])) == 0.0


# --- turning -----------------------------------------------------------------------
@pytest.mark.parametrize("turn,code", [(90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180),
                                       (270, cv2.ROTATE_90_COUNTERCLOCKWISE)])
def test_points_follow_the_image_when_it_is_turned(turn, code):
    img = np.zeros((60, 100), np.uint8)
    img[12:15, 30:33] = 255
    moved = cv2.rotate(img, code)
    ys, xs = np.nonzero(moved)
    x, y = _turn_points(np.array([31.5, 13.5]), turn, 100, 60)
    assert abs(x - (xs.mean() + 0.5)) < 0.6 and abs(y - (ys.mean() + 0.5)) < 0.6
    back = _turn_points(np.array([x, y]), 360 - turn, moved.shape[1], moved.shape[0])
    assert np.allclose(back, [31.5, 13.5])


# --- start-up ------------------------------------------------------------------------
def test_warmup_never_raises():
    e = OCREngine()

    def boom(*a, **k):
        raise RuntimeError("no network")

    e._detector = boom
    e.warmup()


def test_missing_language_model_gives_a_plain_message(monkeypatch):
    import rapidocr

    def boom(*a, **k):
        raise OSError("download failed: https://example/very/long")

    monkeypatch.setattr(rapidocr, "RapidOCR", boom)
    with pytest.raises(RuntimeError) as e:
        OCREngine()._recogniser("hi")
    assert "Hindi" in str(e.value) and "internet" in str(e.value) and "example" not in str(e.value)


def test_unknown_language_is_refused():
    with pytest.raises(ValueError):
        engine._recogniser("xx")
    assert "en" in LANGUAGES


def test_bundled_models_are_present():
    # Offline first run depends on these two files.
    assert ocr_engine._TINY_DET.is_file() and ocr_engine._TINY_REC.is_file()


# --- reading ----------------------------------------------------------------------------
def test_empty_and_tiny_images_are_harmless():
    assert engine.read_page(None).lines == []
    assert engine.read_page(np.zeros((0, 0, 3), np.uint8)).lines == []
    assert engine.read_page(np.full((5, 7, 3), 255, np.uint8)).lines == []
    assert engine.read_page(np.full((400, 300), 255, np.uint8)).lines == []  # greyscale


def test_boxes_land_on_the_words_of_a_sideways_page():
    img = np.full((1000, 1400, 3), 255, np.uint8)
    cv2.putText(img, "GRAIN MARKET", (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 5)
    cv2.putText(img, "second line of text", (200, 600), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    side = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    page = engine.read_page(side)
    assert page.rotation == 270
    line = next(ln for ln in page.lines if "GRAIN" in ln.text.upper())
    x0, y0 = line.box.min(axis=0)
    x1, y1 = line.box.max(axis=0)
    # The words were drawn at x 200-830, y 250-300; clockwise that is x 700-750.
    assert 665 < x0 < x1 < 785 and 170 < y0 < y1 < 880


# --- zeros that look like the letter o ------------------------------------------------
@pytest.mark.parametrize("read,want", [
    ("dated 14/o8/2025.", "dated 14/08/2025."), ("call o80-2345-6789", "call 080-2345-6789"),
    ("Rs. 48,75o.oo", "Rs. 48,750.00"), ("within 3o days", "within 3o days"), ("in 2O24 only", "in 2024 only"),
    ("O2 and CO2, o-ring 12", "O2 and CO2, o-ring 12"), ("ID 2023B3O7H", "ID 2023B3O7H"),
    ("go to room", "go to room"), ("(1oo)", "(1oo)"), ("(12o)", "(120)"),
])
def test_zeros(read, want):
    assert ocr_engine.fix_zeros(read) == want


# --- large print -------------------------------------------------------------------------
def test_page_is_shrunk_smoothly_for_the_detector(monkeypatch):
    # Fine stripes must average to grey. Skipping pixels turns them into speckle.
    e, seen = OCREngine(), []

    class Fake:
        boxes = None

    monkeypatch.setattr(e, "_detector", lambda side: lambda img: (seen.append(img), Fake())[1])
    img = np.zeros((2400, 1800, 3), np.uint8)
    img[::2] = 255
    e._detect(img, 1200)
    assert max(seen[0].shape) == 1200 and seen[0].std() < 5


def test_large_print_is_not_cut_short():
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("arialbd.ttf", 105)
    except OSError:
        font = ImageFont.load_default(105)
    img = Image.new("RGB", (2550, 1600), "white")
    d = ImageDraw.Draw(img)
    d.text((60, 120), "Northern Institute of Grain Science, Ludhiana", font=font, fill="black")
    d.text((60, 400), "Member number 48213", font=font, fill="black")
    text = " ".join(ln.text for ln in engine.read_page(np.array(img)[:, :, ::-1]).lines)
    assert "Science" in text and "Ludhiana" in text and "48213" in text


# --- sheets of digits, long pictures, tilted receipts ---
def drawn(rows, xs, size=30, w=1240, h=1754, dy=60, y=120):
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default(size)
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    for j, row in enumerate(rows):
        for x, c in zip(xs, row):
            d.text((x, y + j * dy), c, font=font, fill="black")
    return np.array(img)


def test_sheet_of_single_digits_is_not_turned():
    import random

    r = random.Random(5)
    rows = [["Roll"] + ["Q%d" % i for i in range(1, 8)]] + [
        [str(n)] + [r.choice("0123456789") for _ in range(7)] for n in range(1, 16)]
    page = engine.read_page(drawn(rows, [100 + 130 * i for i in range(8)]))
    assert page.rotation == 0
    from pipeline.layout import Frag, arrange
    got = [ln.cells for ln in arrange([Frag(ln.text, *ln.rect, ln.confidence) for ln in page.lines]) if ln.cells]
    assert got[1:] == rows[1:]


def test_long_screenshot_keeps_every_line():
    rows = [["Message {}: pay by day {}".format(i, i)] for i in range(1, 91)]
    page = engine.read_page(drawn(rows, [60], w=900, h=90 * 60 + 200, y=60))
    text = "\n".join(ln.text for ln in page.lines)
    assert [i for i in range(1, 91) if "Message {}: pay by day {}".format(i, i) not in text] == []
    assert len(page.lines) == 90  # nothing twice where the pieces overlap


def test_doubtful_whole_line_is_kept_to_be_checked(monkeypatch):
    e = OCREngine()
    wide, speck = quad(100, 100, 400, 40), quad(100, 300, 30, 30)
    monkeypatch.setattr(e, "_detect", lambda img, side: np.stack([wide, speck]))
    monkeypatch.setattr(e, "_find_turn", lambda *a: 0)
    monkeypatch.setattr(e, "_read_lines", lambda crops, *a: ([("SUBMISSION DATE", 0.41), ("x", 0.41)], {}))
    lines = e.read_page(np.full((600, 800, 3), 255, np.uint8)).lines
    assert [(ln.text, ln.confidence) for ln in lines] == [("SUBMISSION DATE", 0.41)]


@pytest.mark.parametrize("angle", [0, 2, 4, -3])
def test_neighbouring_tilted_lines_are_not_taken_for_copies(angle):
    from pipeline.ocr_engine import _merge_overlap

    lines = np.stack([quad(60, 100 + 40 * i, 800, 34, angle) for i in range(12)])
    old, new = _merge_overlap(lines[:8].copy(), lines[5:].copy() + 1.5, 1, 0, 10000)
    assert len(old) + len(new) == 12


def test_long_tilted_receipt_keeps_every_row():
    import cv2

    rows = [["Row {} of goods sold at the shop {}".format(i + 100, 1000 + 37 * i)] for i in range(44)]
    img = drawn(rows, [60], size=26, w=700, h=44 * 36 + 200, dy=36, y=100)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 2.5, 0.96)
    img = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255), flags=cv2.INTER_CUBIC)
    text = "\n".join(ln.text for ln in engine.read_page(img, fast=True).lines)
    assert [i for i in range(100, 144) if text.count("Row {}".format(i)) != 1] == []


# --- charts, sheets on their side, codes with the letter O ---
def chart(label="Yield in quintals per hectare of land"):
    """A bar chart: figures and names the right way up, one long label on its side."""
    img = drawn([["40", "55", "61", "33"]], [225, 415, 605, 795], size=28, w=1000, h=700, y=200)
    names = drawn([["Moga", "Patiala", "Sangrur", "Ropar"]], [200, 390, 580, 770], size=28, w=1000, h=60, y=10)
    img[600:660] = names
    side = cv2.rotate(drawn([[label]], [2], size=28, w=520, h=40, y=2), cv2.ROTATE_90_COUNTERCLOCKWISE)
    img[60:580, 60:100] = side
    return img


@pytest.mark.parametrize("fast", [False, True])
def test_one_sideways_label_does_not_turn_the_chart(fast):
    page = engine.read_page(chart(), fast=fast)
    texts = [ln.text for ln in page.lines]
    assert page.rotation == 0
    assert {"40", "55", "61", "33", "Moga", "Patiala", "Sangrur", "Ropar"} <= set(texts)
    label = next(ln for ln in page.lines if "quintals" in ln.text)
    assert label.sideways and not any(ln.sideways for ln in page.lines if ln is not label)
    # Its corners start where its first letter is: at the bottom, reading up.
    assert label.box[0][1] > label.box[1][1] + 300


@pytest.mark.parametrize("code,turn", [(cv2.ROTATE_90_CLOCKWISE, 270), (cv2.ROTATE_90_COUNTERCLOCKWISE, 90)])
def test_mark_sheet_on_its_side_is_still_turned(code, turn):
    rows = [["Candidate number {}".format(i)] + [str((i * k + 3) % 10) for k in range(1, 7)] for i in range(11, 23)]
    page = engine.read_page(cv2.rotate(drawn(rows, [80] + [600 + 80 * i for i in range(6)]), code))
    assert page.rotation == turn
    assert sum("Candidate number" in ln.text for ln in page.lines) == 12


@pytest.mark.parametrize("read,want", [
    ("O365", "O365"), ("O157", "O157"), ("E. coli O-157", "E. coli O-157"), ("Roll no O1234", "Roll no O1234"),
    ("Flat 35/O", "Flat 35/O"), ("12-O", "12-O"), ("Office O365, O157.", "Office O365, O157."),
    # ... while a zero in an amount, a date, a time or a telephone number is put right.
    ("1,OOO.OO", "1,000.00"), ("14/O8/2025", "14/08/2025"), ("O8/12/2025", "08/12/2025"), ("O9:30", "09:30"),
    ("O.50", "0.50"), ("O161-2345678", "0161-2345678"), ("O9814012345", "09814012345"), ("2O25", "2025"),
])
def test_codes_that_start_with_the_letter_o_are_left_alone(read, want):
    assert ocr_engine.fix_zeros(read) == want
