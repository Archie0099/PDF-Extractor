"""The app with a made-up reader, so that a test can say which lines are in doubt.

    python made_up_reader.py <folder> <port>

Writes the files that use_notes.js needs into the folder, then starts the app. What is
"read" on a page stands in the PDF's own metadata; everything behind that is the real app.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import pymupdf as fitz

from pipeline import extractor, ocr_engine
from pipeline.layout import format_rows

out, port = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)


def make(name, pages, size=(595, 842), step=24, **more):
    """``pages``: lists of lines (text, confidence) and tables (rows, confidence)."""
    doc = fitz.open()
    for n, page in enumerate(pages):
        p, y = doc.new_page(width=size[0], height=size[1]), 40
        for what, _ in page:
            for row in [[what]] if isinstance(what, str) else what:
                for k, cell in enumerate(row):
                    p.insert_text((55 + k * (size[0] - 80) / len(row), y), cell, fontsize=9)
                y += step
    doc.set_metadata({"subject": json.dumps(dict(pages=pages, step=step, **more))})
    doc.save(os.path.join(out, name))


def read(page, **opts):
    made_up = (page.parent.metadata or {}).get("subject") or ""
    if not made_up.startswith("{"):
        return real(page, **opts)
    made_up = json.loads(made_up)
    if opts.get("force_ocr"):
        time.sleep(0.5)
        if made_up.get("fails"):
            raise RuntimeError("made-up failure")
    w, h, y, lines = page.rect.width, page.rect.height, 40, []
    for number, (what, sure) in enumerate(made_up["pages"][page.number]):
        table = not isinstance(what, str)
        for text, cells in zip(format_rows(what), what) if table else [(what, None)]:
            line = {"text": text, "confidence": sure, "box": [50 / w, (y - 12) / h, 0.95, (y + 5) / h]}
            if table:
                line.update(cells=list(cells), table=number)
            lines.append(line)
            y += made_up["step"]
    return {"source": "ocr", "text": "\n".join(ln["text"] for ln in lines), "confidence": 0.7,
            "lines": lines, "note": None, "rotation": 0, "replaced": False}


real, extractor.extract_page = extractor.extract_page, read
ocr_engine.engine.warmup = lambda *a, **k: None

LOW, FINE = 0.6, 0.95
some = [("Heading", FINE)] + [("Doubtful line number {} here".format(i), LOW) for i in range(1, 7)] + [("A good line", FINE)]
make("lines.pdf", [some])
make("fails.pdf", [some], fails=True)
make("twins.pdf", [[("NORTHERN GRAIN STORE", FINE), ("Rice bags {}".format(n * 20), LOW), ("Rice bags {}".format(n * 20), LOW),
                    ("Only on page {}, about storage".format(n), FINE), ("And this sentence number {}".format(n * 7), FINE)]
                   for n in range(1, 5)])
make("table.pdf", [[("Purchase list", FINE), ([
    ["Item", "Qty", "Rate", "Amount"], ["Paddy PR-126", "422", "1384.00", "584,048.00"], ["Gunny bags", "409", "", "373,826.00"],
    ["", "", "", "18,300.00"], ["Labour", "37", "", "18,300.00"], ["Total", "", "", "1,171,018.00"]], LOW), ("End of list", FINE)]])
make("bars.pdf", [[("Odd signs", FINE), ([["Item", "Qty", "Rate"], ["Wheat||bran", "3", "30.00"], ["Oil | cake", "4", "10.00"]], LOW)]])
make("sixty.pdf", [[("Doubtful line number {} here".format(i), LOW) for i in range(1, 61)]], step=13)
make("wide.pdf", [[("A wide table", FINE), ([["Item"] + ["Column {}".format(i) for i in range(1, 11)]] + [
    ["Paddy number {}".format(r)] + ["{},{:03d}.00".format(r * i, r * 37 % 1000) for i in range(1, 11)] for r in range(1, 8)], LOW)]], size=(842, 595))
make("long.pdf", [[("Page {} of a long file".format(n), FINE)] + [
    ("Clause {}: the total rent and the total deposit are payable by the tenant".format(i), LOW if i == 9 else FINE)
    for i in range(1, 5 + n % 3 * 25)] for n in range(1, 121)])
make("tall.pdf", [[("Item {} of the receipt".format(i), FINE) for i in range(1, 80)]], size=(300, 2000))
make("A very long file name with many words " * 3 + "x" * 40 + ".pdf", [[("Text", FINE), ("Doubtful line", LOW)]])

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", port=port, log_level="warning")
