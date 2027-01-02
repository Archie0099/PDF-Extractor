"""Small tables with the things that stand around and in them on a real bill: lines with two
parts above and below, and long descriptions that run on across empty columns."""

import random

import pymupdf as fitz
import pytest

from pipeline.extractor import extract_page
from tests.test_scanned_tables import tilted_scan
from tests.test_statements_and_marks import right

GOODS = ["Paddy PR-126", "Maize", "Gunny bags", "Transport", "Labour", "Wheat bran", "Husk", "Diesel"]
LONG = ["Transport from Ludhiana to the mill, two trips", "Loading and unloading of gunny bags at the yard",
        "Paddy PR-126, second quality, as agreed by phone", "Repairs to the truck after the accident in May"]
LINES = [("Note no. 2026/318", "Date 11-11-2026"), ("Bill no. 4021", "Dated 03/11/2026"), ("To: Example Traders", "State: Punjab"),
         ("Vehicle no. XX 00 AB 1234", "Driver: R. Sample"), ("Order dated 01-11-2026", "Terms: 15 days")]
TITLES = ["Item", "Bags", "Weight", "Rate", "Tax", "Amount"]
ENDS = [0, 240, 315, 375, 450, 545]


def page_of(rows, above=(), below=(), ends=ENDS, at=300, heading=None, size=10, pitch=17):
    page = fitz.open().new_page()
    page.insert_text((45, 50), "PURCHASE NOTE", fontsize=15)
    y = 75
    for a, b in above:
        page.insert_text((45, y), a, fontsize=size)
        page.insert_text((at, y), b, fontsize=size)
        y += pitch
    y += pitch
    if heading:
        page.insert_text((255, y), heading, fontsize=size)
        y += pitch
    for row in rows:
        page.insert_text((45, y), row[0], fontsize=size)
        for x, cell in zip(ends[1:], row[1:]):
            if cell:
                right(page, x, y, cell, size)
        y += pitch
    for a, b in below:
        y += pitch
        page.insert_text((45, y), a, fontsize=size)
        page.insert_text((at, y), b, fontsize=size)
    return page


def bill(seed):
    r = random.Random(seed)
    keep = sorted(r.sample(range(1, 5), r.randint(1, 4)))
    figure = [None, lambda: str(r.randint(10, 900)), lambda: "{:,}".format(r.randint(500, 40000)), lambda: "{:.2f}".format(r.uniform(5, 99)),
              lambda: "{:.2f}".format(r.uniform(10, 9999)), lambda: "{:,.2f}".format(r.uniform(500, 999999))]
    cols = keep + [5]
    rows = [["Item"] + [TITLES[c] for c in cols]]
    for _ in range(r.randint(3, 7)):
        rows.append([r.choice(GOODS)] + [figure[c]() if c == 5 or r.random() < 0.85 else "" for c in cols])
    if r.random() < 0.5:
        rows[r.randrange(1, len(rows))] = [r.choice(LONG)] + [""] * len(keep) + [figure[5]()]
    rows.append(["Total"] + [""] * len(keep) + [figure[5]()])
    return page_of(rows, r.sample(LINES, r.randint(0, 3)), ends=[0] + [ENDS[c] for c in cols], at=r.uniform(250, 440)), rows


def table(page):
    return [ln["cells"] for ln in extract_page(page)["lines"] or [] if ln.get("cells")]


def complete(rows, got):
    """Every entry in a cell of its own, and every column kept apart."""
    place = {}
    for row in rows:
        want = [c for c in row if c]
        found = next((g for g in got if [c for c in g if c] == want), None)
        if found is None:
            return False
        for i, k in zip([i for i, c in enumerate(row) if c], [k for k, c in enumerate(found) if c]):
            place.setdefault(i, set()).add(k)
    return all(len(v) == 1 for v in place.values())


def test_random_bills_keep_every_entry_in_its_own_cell():
    wrong = []
    for seed in range(120):
        page, rows = bill(seed)
        if not complete(rows, table(page)):
            wrong.append(seed)
    assert wrong == []


@pytest.mark.parametrize("seed", [1, 4, 9])
def test_scanned_bills_do_as_well(seed):
    page, rows = bill(seed)
    assert complete(rows, table(tilted_scan(page, 200, 0.3)))


ROWS = [["Item", "Bags", "Weight", "Rate", "Tax", "Amount"], ["Maize", "358", "1,868", "", "7094.69", "791,538.56"],
        ["Gunny bags", "32", "33,764", "23.37", "956.16", "273,156.00"], ["Wheat bran", "", "32,021", "81.30", "680.37", "535,339.94"]]


@pytest.mark.parametrize("at", [250, 300, 330, 365, 400, 440])
def test_lines_around_a_table_do_not_join_its_columns(at):
    page = page_of(ROWS, LINES[:3], [("Prepared by", "For Example Traders")], at=at)
    assert [r for r in table(page) if r in ROWS] == ROWS
    text = " ".join(extract_page(page)["text"].split())
    assert all(part in text for pair in LINES[:3] for part in pair)


def test_total_wider_than_its_column_stays_in_it():
    rows = [["Name", "Qty", "Rs."]] + [[GOODS[i % 8], str(i + 3), "{}.00".format(40 + i)] for i in range(10)] + [["Total", "", "1,12,480.00"]]
    assert table(page_of(rows, ends=[0, 240, 275], size=10)) == rows


def test_titles_wider_than_their_figures_stay_in_the_table():
    rows = [["Class", "Maths", "Physics", "Chemistry", "English"]] + [
        ["{}-{}".format(c, s), str(41 + i), str(52 + i), str(63 + i), str(74 + i)] for i, (c, s) in enumerate((c, s) for c in "789" for s in "AB")]
    page = fitz.open().new_page()
    for i, row in enumerate(rows):
        for x, cell in zip((45, 76, 109, 148, 201), row):
            page.insert_text((x, 100 + 15 * i), cell, fontsize=10)
    assert table(page) == rows


def test_last_item_without_an_amount_stays_in_the_table():
    rows = ROWS + [["Paint, white", "", "", "", "", "To pay"]]
    assert [r for r in table(page_of(rows, LINES[:2], at=330)) if r in rows] == rows


@pytest.mark.parametrize("place", [1, 2, 4])
def test_long_description_keeps_its_amount_in_the_table(place):
    for words in LONG:
        rows = ROWS[:place] + [[words, "", "", "", "", "654,815.05"]] + ROWS[place:]
        assert table(page_of(rows)) == rows, words


def test_heading_over_two_columns_does_not_join_them():
    got = table(page_of(ROWS, heading="Quantity and price"))
    assert [r for r in got if r in ROWS] == ROWS


@pytest.mark.parametrize("font", ["arial.ttf", "verdana.ttf", "tahoma.ttf", "cour.ttf", "consola.ttf"])
@pytest.mark.parametrize("quantity", [True, False])
def test_names_of_two_words_stay_in_one_column(font, quantity):
    import os
    import random

    path = os.path.join(os.environ.get("WINDIR", ""), "Fonts", font)
    if not os.path.exists(path):
        pytest.skip("needs the fonts of Windows")
    names = ["Bank charges", "Bank interest", "Cash sale", "Cash deposit", "Rent", "Electricity", "Commission", "Labour charges", "Labour tea", "Telephone bill"]
    width, wrong = fitz.Font(fontfile=path).text_length, []
    for seed in range(24):
        r = random.Random(seed)
        size, page = r.choice([9, 10, 11]), fitz.open().new_page()
        pitch = size * r.choice([1.3, 1.5, 1.8])
        page.insert_font(fontname="F0", fontfile=path)
        rows = [[r.choice(names)] + ([str(r.randint(1, 99))] if quantity else []) + ["{:,.2f}".format(r.uniform(100, 99999))] for _ in range(r.randint(6, 14))]
        for i, row in enumerate(rows):
            page.insert_text((50, 90 + i * pitch), row[0], fontsize=size, fontname="F0")
            for end, t in zip((260, 400) if quantity else (330,), row[1:]):
                page.insert_text((end - width(t, fontsize=size), 90 + i * pitch), t, fontsize=size, fontname="F0")
        if any(ln["cells"][0] not in names for ln in extract_page(page)["lines"] if ln.get("cells")):
            wrong.append(seed)
    assert wrong == []


@pytest.mark.parametrize("gap", [0.6, 0.8, 1.1])
@pytest.mark.parametrize("last", ["Total for the month of May", "Total"])
def test_total_under_a_narrow_table_does_not_join_its_columns(gap, last):
    """Dates and numbers are all equally wide, and so are the gaps beside them. Still these are
    wider than the spaces in the line with the total."""
    rows = [["13-05-2026", "6267", "Cash sale", "2,243.21"], ["28-04-2026", "3307", "Diesel", "6,574.58"],
            ["07-02-2026", "3960", "Steel rods", "6,432.98"], ["21-06-2026", "2371", "Rent", "8,031.04"],
            ["23-12-2026", "8811", "Cement", "5,681.48"]]
    wide = [max(fitz.get_text_length(r[c], fontsize=10) for r in rows) for c in range(4)]
    starts = [45]
    for w in wide[:3]:
        starts.append(starts[-1] + w + 10 * gap)
    page = fitz.open().new_page()
    for i, row in enumerate(rows + [[last, "", "", "29,000.00"]]):
        for x, cell in zip(starts[:3], row):
            page.insert_text((x, 100 + 15 * i), cell, fontsize=10)
        right(page, starts[3] + wide[3], 100 + 15 * i, row[3], 10)
    assert table(page)[:5] == rows
