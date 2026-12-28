"""Reading order, rows, tables. Pure functions, no models."""

import pytest

from pipeline import layout
from pipeline.layout import Frag, arrange, format_rows, tables_of


def F(text, x, y, w=None, h=10, conf=None):
    return Frag(text, x, y, x + (w if w is not None else 5.0 * len(text)), y + h, conf)


def texts(frags):
    return [ln.text for ln in arrange(frags) if ln.text]


def column(x, y, n, name, pitch=14):
    return [F("{} column running sentence {}".format(name, i), x, y + pitch * i) for i in range(n)]


def test_nothing_in_nothing_out():
    assert arrange([]) == [] and arrange([F("  ", 0, 0)]) == []


def test_pieces_on_one_baseline_become_one_line():
    assert texts([F("world", 40, 101), F("hello", 10, 100)]) == ["hello world"]


def test_two_columns_even_when_their_lines_are_level():
    out = texts(column(300, 100, 8, "right") + column(50, 100, 8, "left"))
    assert out[:8] == ["left column running sentence %d" % i for i in range(8)]


def test_three_columns():
    out = texts(column(50, 100, 7, "one") + column(270, 100, 7, "two") + column(490, 100, 7, "six"))
    assert [t.split()[0] for t in out] == ["one"] * 7 + ["two"] * 7 + ["six"] * 7


def test_heading_above_and_note_below_columns_stay_in_place():
    wide = "A heading that runs across the full width of both columns on this page, all of it"
    out = texts([F(wide, 50, 60)] + column(50, 100, 7, "left") + column(300, 100, 7, "right")
                + [F(wide.replace("heading", "footnote"), 50, 230)])
    assert "heading" in out[0] and "footnote" in out[-1]
    assert out[1].startswith("left") and out[8].startswith("right")


def test_labels_and_values_are_read_across_not_down():
    rows = [("Name", "Ravi Kumar"), ("City", "Ludhiana"), ("Crop", "Paddy"), ("Phone", "none")]
    out = texts([F(a, 50, 100 + 16 * i) for i, (a, _) in enumerate(rows)]
                + [F(b, 200, 100 + 16 * i) for i, (_, b) in enumerate(rows)])
    assert [t.split()[0] for t in out] == ["Name", "City", "Crop", "Phone"]


def test_table_with_long_text_cells_is_a_table():
    rows = [("Employee full name", "Current designation", "Place of posting"),
            ("Alexandra Montgomery", "Senior Accounts Manager", "Head office, Mumbai"),
            ("Bartholomew Fitzgerald", "Regional Sales Director", "Branch office, Pune"),
            ("Christopher Hawthorne", "Principal Site Engineer", "Site office, Nagpur"),
            ("Dominique Villeneuve", "Associate Legal Counsel", "Head office, Mumbai")]
    lines = arrange([F(c, x, 100 + 18 * r) for r, row in enumerate(rows) for x, c in zip((50, 220, 390), row)])
    assert [tuple(ln.cells) for ln in lines] == rows


def test_long_labels_keep_their_values():
    rows = [("Name of the applicant", "Rohan Prakash Deshmukh"), ("Permanent home address", "14 Lake View Road, Nashik"),
            ("Name of the nominee", "Sunita Rohan Deshmukh"), ("Occupation of applicant", "Self-employed contractor"),
            ("Name of the bank branch", "Canara Bank, Lake Road")]
    out = texts([F(c, x, 100 + 18 * r) for r, row in enumerate(rows) for x, c in zip((50, 300), row)])
    assert all(a in t and b in t for t, (a, b) in zip(out, rows))


def test_paragraph_beside_a_table_of_figures():
    words = "the quick brown fox jumps over a lazy dog near the river bank"
    para = [F(words[i % 7:][:46], 40, 90 + 11.5 * i, h=9) for i in range(16)]
    grid = [F(c, x, 95 + 16 * r, h=9) for r, row in enumerate(
        [("Year", "Sales", "Cost")] + [(str(2021 + k), str(410 + k), str(300 + k)) for k in range(5)])
        for x, c in zip((340, 410, 480), row)]
    lines = arrange(para + grid)
    assert [ln.cells for ln in lines if ln.cells][1] == ["2021", "410", "300"]
    assert sum(1 for ln in lines if ln.text and not ln.cells) == 16


def test_wrapped_description_beside_figures_stays_one_table():
    # A bill of quantities: figures level with the first line of each item.
    frags, y = [], 100
    for no, lines in enumerate((["Supply of steel rods of 12 mm", "diameter, grade as specified by", "the engineer in charge"],
                                ["Binding wire"], ["Labour charges for fixing the", "rods on site, over two weeks"],
                                ["Transport to the site"]), 1):
        frags += [F(str(no), 40, y), F("4%d" % no, 300, y), F("5%d0.00" % no, 370, y), F("2,%d00.00" % no, 460, y)]
        for t in lines:
            frags.append(F(t, 70, y))
            y += 14
    rows = [ln.cells for ln in arrange(frags) if ln.cells]
    assert rows[0][0] == "1" and rows[0][-1] == "2,100.00" and rows[-1][0] == "4" and rows[-1][-1] == "2,400.00"


def test_dates_at_the_right_edge_belong_to_their_line():
    left = [F("Software engineer at a company number {}".format(i), 50, 100 + 60 * i) for i in range(4)]
    more = [F("Built something useful for a team of people there", 60, 115 + 60 * i) for i in range(4)]
    dates = [F("Jan 2020 to May 2021", 430, 100 + 60 * i) for i in range(4)]
    out = texts(left + more + dates)
    assert all("engineer" in t and "2020" in t for t in out[::2])


def table():
    data = [["Item", "Qty", "Amount"], ["Paddy", "12", "1,200.00"], ["Wheat", "7", "910.50"],
            ["Maize", "", "88.00"], ["Total", "", "2,198.50"]]
    xs = (50, 200, 300)
    return data, [F(c, x, 100 + 18 * r) for r, row in enumerate(data) for x, c in zip(xs, row) if c]


def test_table_cells_are_kept_and_empty_ones_stay_empty():
    data, frags = table()
    lines = arrange(frags)
    assert [ln.cells for ln in lines] == data
    assert {ln.table for ln in lines} == {0}


def test_table_text_lines_up():
    _, frags = table()
    lines = [ln.text for ln in arrange(frags)]
    ends = {len(t) for t in lines}
    assert len(ends) == 1  # numbers are right-aligned, so every row ends together


def test_wrapped_description_does_not_split_a_table():
    _, frags = table()
    frags.append(F("(second quality)", 50, 127))
    rows = [ln.cells for ln in arrange(frags) if ln.cells]
    assert len(rows) == 6 and ["(second quality)", "", ""] in rows


def test_low_confidence_of_any_piece_marks_the_line():
    ln = arrange([F("good", 10, 10, conf=0.99), F("bad", 40, 10, conf=0.41)])[0]
    assert ln.confidence == 0.41


def test_paragraph_gap_becomes_one_blank_line():
    out = [ln.text for ln in arrange([F("a one", 10, 10), F("a two", 10, 24), F("b one", 10, 66), F("b two", 10, 80)])]
    assert out == ["a one", "a two", "", "b one", "b two"]


def test_right_to_left_pieces_are_joined_from_the_right():
    a, b = chr(0x627) * 4, chr(0x628) * 4
    assert texts([F(b, 10, 10), F(a, 40, 10)]) == [a + " " + b]


def test_touching_ocr_boxes_are_still_two_words():
    assert texts([F("Sample", 10, 10, w=30, conf=0.9), F("214", 39, 10, conf=0.9)]) == ["Sample 214"]
    # In a PDF's own text a zero gap means one word drawn in two pieces.
    assert texts([F("grain", 10, 10, w=25), F("s", 35, 10)]) == ["grains"]


def test_no_text_is_ever_dropped():
    import random
    r = random.Random(3)
    frags = [F("w%d" % i, r.uniform(0, 500), r.uniform(0, 700), w=r.uniform(5, 160), h=r.uniform(6, 20), conf=0.9)
             for i in range(400)]
    words = " ".join(ln.text for ln in arrange(frags)).split()
    assert sorted(words) == sorted(f.text for f in frags)


def test_large_page_is_quick():
    import time
    frags = [F("cell", 40 * c, 12 * r, w=30, h=9) for r in range(120) for c in range(15)]
    t = time.process_time()
    arrange(frags)
    assert time.process_time() - t < 5


def test_format_rows_copes_with_uneven_rows():
    assert format_rows([["a"], ["b", "22"]]) == ["a", "b  22"]


def test_tables_of_groups_rows_by_table():
    lines = [{"text": "x", "cells": ["1"], "table": 0}, {"text": ""}, {"text": "y", "cells": ["2"], "table": 1}]
    assert tables_of(lines) == [[["1"]], [["2"]]]


@pytest.mark.parametrize("text,yes", [("1,200.00", True), ("-5", True), ("(42)", True), ("12 kg", True),
                                      ("Paddy", False), ("PR-126 long", False), ("", False)])
def test_number_test(text, yes):
    assert bool(layout._NUMBERISH.match(text)) is yes
