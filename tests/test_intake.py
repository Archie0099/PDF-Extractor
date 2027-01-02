"""Opening files: locked, damaged, photos."""

import io

import pymupdf as fitz
import pytest
from PIL import Image

from pipeline import intake


def pdf(**save):
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Statement for the holder only")
    return doc.tobytes(**save)


LOCK = dict(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="1234", owner_pw="owner")


def test_locked_pdf_asks_for_a_password():
    with pytest.raises(intake.PasswordNeeded) as e:
        intake.prepare(pdf(**LOCK))
    assert not e.value.wrong and "encrypted" in str(e.value)


def test_wrong_password_is_told_apart():
    with pytest.raises(intake.PasswordNeeded) as e:
        intake.prepare(pdf(**LOCK), "nope")
    assert e.value.wrong


def test_right_password_gives_an_unlocked_copy():
    data, pages = intake.prepare(pdf(**LOCK), "1234")
    doc = fitz.open(stream=data, filetype="pdf")
    assert pages == 1 and not doc.needs_pass and "Statement" in doc[0].get_text()


def test_pdf_with_only_an_owner_password_opens_directly():
    data, pages = intake.prepare(pdf(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="", owner_pw="x"))
    assert pages == 1


@pytest.mark.parametrize("junk", [b"", b"hello", b"%PDF-1.4 nonsense", b"\x89PNG\r\n\x1a\n broken",
                                  b"\xff\xd8\xff\xe0 broken"])
def test_junk_is_refused_with_a_reason(junk):
    with pytest.raises(ValueError) as e:
        intake.prepare(junk)
    assert str(e.value).startswith("corrupt")


def image(mode="RGB", size=(300, 200), fmt="PNG", **save):
    buf = io.BytesIO()
    Image.new(mode, size, 255 if mode in ("L", "1") else None).save(buf, fmt, **save)
    return buf.getvalue()


@pytest.mark.parametrize("data", [image(), image("L"), image("1"), image("RGBA"), image("P"),
                                  image(fmt="JPEG"), image(fmt="BMP"), image(fmt="WEBP"), image(fmt="TIFF")])
def test_every_common_picture_type_opens(data):
    out, pages = intake.prepare(data)
    assert pages == 1 and out.startswith(b"%PDF")


def test_each_page_of_a_tiff_is_kept():
    buf = io.BytesIO()
    a, b = Image.new("L", (300, 200), 255), Image.new("L", (200, 300), 0)
    a.save(buf, "TIFF", save_all=True, append_images=[b, a])
    assert intake.prepare(buf.getvalue())[1] == 3


def test_phone_photo_is_turned_the_way_it_was_taken():
    img = Image.new("RGB", (400, 200), "white")
    exif = img.getexif()
    exif[274] = 6  # camera held upright
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    r = fitz.open(stream=intake.prepare(buf.getvalue())[0], filetype="pdf")[0].rect
    assert r.height > r.width


def test_transparent_background_becomes_white():
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    doc = fitz.open(stream=intake.prepare(buf.getvalue())[0], filetype="pdf")
    assert min(doc[0].get_pixmap().samples) > 240


def test_page_size_from_a_photo_is_sensible():
    doc = fitz.open(stream=intake.prepare(image(size=(4000, 3000), fmt="JPEG"))[0], filetype="pdf")
    assert max(doc[0].rect.width, doc[0].rect.height) == pytest.approx(842, abs=1)


def _darkest_and_lightest(data):
    samples = fitz.open(stream=intake.prepare(data)[0], filetype="pdf")[0].get_pixmap().samples
    return min(samples), max(samples)


@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_16_bit_scans_keep_their_ink(fmt):
    import numpy as np

    a = np.full((200, 300), 54000, np.uint16)
    a[80:120, 50:250] = 3000
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, fmt)
    dark, light = _darkest_and_lightest(buf.getvalue())
    assert dark < 60 and light > 200


@pytest.mark.parametrize("mode", ["RGB", "L", "1", "RGBA", "P"])
def test_ink_survives_every_colour_mode(mode):
    img = Image.new("RGB", (300, 200), "white")
    img.paste((0, 0, 0), (50, 80, 250, 120))
    buf = io.BytesIO()
    img.convert(mode).save(buf, "PNG")
    dark, light = _darkest_and_lightest(buf.getvalue())
    assert dark < 60 and light > 200


def test_white_writing_on_transparent_background_stays_visible():
    img = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    img.paste((255, 255, 255, 255), (50, 80, 250, 120))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    dark, light = _darkest_and_lightest(buf.getvalue())
    assert dark < 60 and light > 200


@pytest.mark.parametrize("data", [
    b"<!DOCTYPE html><html><body><p>Hello</p></body></html>",
    b'<svg xmlns="http://www.w3.org/2000/svg" width="90" height="90"><text x="9" y="40">Hello</text></svg>',
    b"# Title\n\nSome text that is not a PDF at all.\n",
    b'<?xml version="1.0"?><FictionBook><body><section><p>Hello</p></section></body></FictionBook>'])
def test_other_kinds_of_files_are_refused(data):
    with pytest.raises(ValueError, match="corrupt"):
        intake.prepare(data)


def test_word_and_excel_files_are_refused():
    import docx
    import openpyxl

    for document in (docx.Document(), openpyxl.Workbook()):
        out = io.BytesIO()
        document.save(out)
        with pytest.raises(ValueError, match="corrupt"):
            intake.prepare(out.getvalue())
