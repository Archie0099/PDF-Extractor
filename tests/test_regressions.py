"""One test per bug found in the December 2026 review.

These use only entry points that existed before the rebuild, so the same file can
be run against the previous version to show that each test fails there.
"""

import io
import time
import urllib.error
import urllib.request

import cv2
import fitz
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pipeline import extractor
from pipeline.extractor import extract_page
from pipeline.postprocess import strip_running_headers_footers


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def picture(items, w=1700, h=2200, size=34):
    img = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(img)
    for x, y, text in items:
        draw.text((x, y), text, fill=15, font=_font(size))
    return np.array(img)


def scan(grey, w=612, h=792):
    """A page that is nothing but a picture."""
    ok, png = cv2.imencode(".png", grey)
    doc = fitz.open()
    page = doc.new_page(width=w, height=h)
    page.insert_image(page.rect, stream=png.tobytes())
    return doc


def read(page, **kw):
    kw.setdefault("mode", "max")
    return extract_page(page, lang="en", preprocess=True, **kw)


LINES = ["Line {}: the committee approved item {}".format(i, 1000 + 7 * i) for i in range(1, 16)]
BODY = [(150, 200 + 110 * i, t) for i, t in enumerate(LINES)]


def count_read(text):
    return sum(1 for i in range(1, 16) if "item {}".format(1000 + 7 * i) in text)


# --- content that was silently lost -------------------------------------------
def test_receipt_numbers_are_not_deleted_as_page_numbers():
    pages = ["No. {}\nReceived from {}\nrupees {}".format(n, who, amount) for n, who, amount in
             [(4521, "Asha", "ten"), (7830, "Ravi", "six"), (6014, "Meera", "two"), (9902, "Iqbal", "one")]]
    out = strip_running_headers_footers(pages)
    assert [p.split("\n")[0] for p in out] == ["No. 4521", "No. 7830", "No. 6014", "No. 9902"]


def test_scan_with_a_digital_stamp_is_still_read():
    doc = scan(picture(BODY))
    doc[0].insert_text((40, 785), "Downloaded from the Example Digital Library on 12 March 2024 "
                                  "by user 100023, licensed copy", fontsize=8)
    text = read(doc[0])["text"]
    assert count_read(text) == 15
    assert "Example Digital Library" in text


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_sideways_and_upside_down_scans_are_read_in_full_and_in_order(turns):
    grey = np.ascontiguousarray(np.rot90(picture(BODY), turns))
    doc = scan(grey, *((792, 612) if turns % 2 else (612, 792)))
    text = read(doc[0])["text"]
    assert count_read(text) == 15
    assert text.index("item 1007") < text.index("item 1056") < text.index("item 1105")


def test_nonsense_hidden_text_is_not_trusted():
    doc = scan(picture(BODY))
    junk = "tlhe q~vck brwn x#ks jmps ov%r thrz lzy dgg wh ch slpt bn tbe svvn xkcdq rttw pllk mnb"
    for i in range(10):
        doc[0].insert_text((72, 100 + 30 * i), junk, fontsize=9, render_mode=3)
    text = read(doc[0])["text"]
    assert "xkcdq" not in text
    assert count_read(text) == 15


def test_straight_page_with_little_text_is_not_tilted_off_the_paper():
    # Two short texts at opposite corners made the old tilt estimate 15 degrees.
    grey = picture([(20, 12, "Reference 48213"), (1330, 2150, "Signed R. Mehta")])
    text = read(scan(grey)[0])["text"]
    assert "48213" in text and "Mehta" in text


# --- order ---------------------------------------------------------------------
def _two_columns(put):
    for i in range(10):
        put(60, 100 + 16 * i, "left hand column sentence number {}".format(i))
        put(330, 100 + 16 * i, "right hand column sentence number {}".format(i))


def test_two_columns_of_typed_text_are_read_one_after_the_other():
    page = fitz.open().new_page(width=612, height=792)
    _two_columns(lambda x, y, t: page.insert_text((x, y), t, fontsize=10))
    text = read(page)["text"]
    assert text.index("left hand column sentence number 9") < text.index("right hand column sentence number 0")


def test_two_columns_of_scanned_text_are_read_one_after_the_other():
    items = []
    _two_columns(lambda x, y, t: items.append((int(x * 2.6), int(y * 3.6) - 200, t)))
    text = read(scan(picture(items, size=32))[0])["text"]
    assert text.index("left hand column sentence number 9") < text.index("right hand column sentence number 0")


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_pages_with_a_rotate_flag_are_read_top_to_bottom(turn):
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.set_rotation(turn)
    for i in range(6):
        page.insert_text(fitz.Point(60, 100 + 40 * i) * page.derotation_matrix,
                         "Row number {} of the landscape table".format(i), fontsize=12, rotate=turn)
    page = fitz.open(stream=doc.tobytes(), filetype="pdf")[0]
    text = read(page)["text"]
    where = [text.index("Row number {}".format(i)) for i in range(6)]
    assert where == sorted(where)


# --- searchability ---------------------------------------------------------------
def test_joined_letters_and_odd_spaces_can_be_searched():
    ffi, fi, fl = chr(0xFB03), chr(0xFB01), chr(0xFB02)
    page = fitz.open().new_page()
    try:
        page.insert_font("F0", "C:/Windows/Fonts/calibri.ttf")
    except Exception:
        pytest.skip("needs a font with ligatures")
    page.insert_text((50, 100), "The o{}ce {}le shows the {}ow of grain in the {}nal report for 2024 "
                     "and later".format(ffi, fi, fl, fi), fontname="F0", fontsize=11)
    text = read(page)["text"]
    assert "The office file shows the flow of grain in the final report" in text


# --- size ------------------------------------------------------------------------
def test_huge_page_sizes_do_not_exhaust_memory():
    # A photo saved as a PDF with one point per pixel is four feet wide.
    page = fitz.open().new_page(width=3000, height=4000)
    img = extractor.render_page_image(page, 300)
    assert max(img.shape) <= 4000


def test_page_picture_size_is_bounded(client):
    doc = fitz.open()
    doc.new_page(width=1400, height=1800).insert_text((72, 100), "A very large sheet of paper " * 3)
    jid = client.post("/api/upload", files={"file": ("big.pdf", doc.tobytes(), "application/pdf")}).json()["job_id"]
    png = client.get("/api/jobs/{}/pages/1/image?dpi=600".format(jid)).content
    assert max(Image.open(io.BytesIO(png)).size) <= 4000


def test_body_limit_holds_when_the_size_is_not_declared(client, monkeypatch):
    import app

    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 2000)

    def chunks():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="x.pdf"\r\n\r\n'
        for _ in range(50):
            yield b"x" * 1000
        yield b"\r\n--b--\r\n"

    r = client.post("/api/upload", content=chunks(),
                    headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413


# --- Gemini ------------------------------------------------------------------------
def test_default_model_is_not_one_google_has_shut_down():
    from pipeline import kg, online_ocr

    gone = {"gemini-2.5-flash", "gemini-2.5-pro"}  # shut down on 1 December 2026
    assert online_ocr.DEFAULT_MODEL not in gone
    assert kg.DEFAULT_TRIPLE_MODEL not in gone


def test_dropped_connection_becomes_a_plain_message(monkeypatch):
    import http.client

    from pipeline import online_ocr

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"{")

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Reply())
    with pytest.raises(RuntimeError):
        online_ocr.transcribe_image_bgr(np.full((40, 40, 3), 255, np.uint8), api_key="k")


def test_page_is_read_locally_when_gemini_refuses(client, monkeypatch):
    def refuse(*a, **k):
        raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    from pipeline import online_ocr
    monkeypatch.setattr(online_ocr, "_RETRY_WAITS", (0.0,), raising=False)
    data = scan(picture(BODY)).tobytes()
    jid = client.post("/api/upload", files={"file": ("s.pdf", data, "application/pdf")},
                      data={"online": "true", "online_key": "k"}).json()["job_id"]
    for _ in range(600):
        job = client.get("/api/jobs/" + jid).json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    page = job["pages"][0]
    assert page["status"] == "done"
    assert count_read(page["text"]) == 15
