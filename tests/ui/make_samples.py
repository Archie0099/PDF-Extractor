"""Create the files that use_app.js drops on the page:  python make_samples.py <folder>"""

import io
import os
import sys

import pymupdf as fitz
from PIL import Image

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def path(name):
    return os.path.join(out, name)


ROWS = [("Item", "Qty", "Rate", "Amount"), ("Paddy PR-126", "422", "1384.00", "584,048.00"),
        ("Gunny bags", "409", "914.00", "373,826.00"), ("Transport", "156", "1249.00", "194,844.00"),
        ("Total", "", "", "1,152,718.00")]


def invoice(page):
    page.insert_text((60, 70), "SHREE AGRO TRADERS", fontsize=18)
    for r, row in enumerate(ROWS):
        for x, cell in zip((60, 260, 340, 440), row):
            page.insert_text((x, 120 + 24 * r), cell, fontsize=11)


src = fitz.open()
invoice(src.new_page())
picture = src[0].get_pixmap(dpi=120)

report = fitz.open()
p = report.new_page()
p.insert_text((60, 60), "Quarterly procurement report", fontsize=18)
p.insert_text((60, 100), "The first page has a real text layer, so it is read exactly and at once.")
p = report.new_page()
p.insert_image(p.rect, pixmap=picture)
p = report.new_page()  # badly printed, so that something is left to check
small = Image.open(io.BytesIO(picture.tobytes("png"))).convert("L").resize((230, 325))
buf = io.BytesIO()
small.save(buf, "JPEG", quality=35)
p.insert_image(p.rect, stream=buf.getvalue())
report.save(path("report.pdf"))

locked = fitz.open()
locked.new_page().insert_text((72, 100), "Account statement for March, confidential copy for the holder only.")
locked.save(path("locked.pdf"), encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="1234", owner_pw="x")

headers = fitz.open()
for i in range(1, 6):
    p = headers.new_page()
    p.insert_text((60, 40), "NORTHERN GRAIN CO-OPERATIVE", fontsize=10)
    for k in range(6):
        p.insert_text((60, 120 + k * 20), "Paragraph {} on page {} talks about storage of wheat.".format(k + 1, i))
    p.insert_text((290, 800), "Page {}".format(i), fontsize=9)
headers.save(path("headers.pdf"))

with open(path("broken.pdf"), "wb") as f:
    f.write(b"%PDF-1.4 nonsense")

img = Image.open(io.BytesIO(picture.tobytes("png"))).convert("RGB").rotate(90, expand=True)
exif = img.getexif()
exif[274] = 6  # as a phone held upright would record it
img.save(path("photo.jpg"), exif=exif)

for i in range(1, 9):
    d = fitz.open()
    p = d.new_page()
    p.insert_image(p.rect, pixmap=picture)
    d.save(path("scan{}.pdf".format(i)))

contract = fitz.open()  # a long typed file with thousands of matches for one letter
for i in range(1, 61):
    p = contract.new_page()
    for k in range(40):
        p.insert_text((50, 60 + 18 * k), "Clause {}.{}: the total rent and the total deposit are payable by the tenant <b>&amp;".format(i, k + 1), fontsize=9)
contract.save(path("contract.pdf"))

mixed = fitz.open()
p = mixed.new_page()
invoice(p)
p.insert_image(fitz.Rect(60, 400, 300, 470), pixmap=src[0].get_pixmap(dpi=200, clip=fitz.Rect(50, 45, 300, 118)))
mixed.save(path("mixed.pdf"))

ROWS = [("Item", "Qty", "Rate", "Amount"), ("Paddy PR-126", "422", "1384.00", "584,048.00"),
        ("Gunny bags", "409", "", "373,826.00"), ("Transport", "", "", "194,844.00"),
        ("Labour", "37", "", "18,300.00"), ("Total", "", "", "1,171,018.00")]
sheet = fitz.open()  # so badly printed that whole rows of a table with empty cells are in doubt
p = sheet.new_page()
p.insert_text((60, 70), "WEEKLY PURCHASE LIST", fontsize=18)
for r, row in enumerate(ROWS):
    for x, cell in zip((60, 260, 340, 440), row):
        p.insert_text((x, 120 + 24 * r), cell, fontsize=12)
small = Image.open(io.BytesIO(p.get_pixmap(dpi=120).tobytes("png"))).convert("L")
buf = io.BytesIO()
small.resize((300, round(300 * small.height / small.width))).save(buf, "JPEG", quality=45)
rows = fitz.open()
p = rows.new_page()
p.insert_image(p.rect, stream=buf.getvalue())
rows.save(path("list.pdf"))
