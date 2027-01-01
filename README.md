# PDF Extractor

Pulls the text and tables out of PDFs, scans and photos, and runs entirely on your own computer. Typed pages are copied exactly from the PDF. Scans and pictures are read by OCR on the CPU. Nothing is uploaded unless you turn on the optional Google Gemini reader yourself.

Live demo: https://huggingface.co/spaces/Archie0099/PDF-Extractor (a free shared server, so it is slower than your own computer. Please do not add private documents there.)

![Demo](docs/demo.gif)

## What it does

- **Reads almost anything:** PDF (including locked and damaged ones), JPG, PNG, TIFF, HEIC and WebP.
- **Decides page by page:** exact text where the PDF has it, OCR where it does not, and both on pages that mix typed text with pictures of text. Hidden text left behind by a bad scanner program is recognised and ignored.
- **Turns pages the right way up:** sideways and upside down scans are read normally.
- **Keeps the layout:** columns are read one after the other, and tables stay tables.
- **Exports:** searchable PDF, Word, Excel (one sheet per table), Markdown, plain text and JSON.
- **Makes checking quick:** lines the reader is unsure of are marked, with a picture of the original next to each.
- **Twelve language choices:** English and other Latin-script languages, Chinese and Japanese work straight away. Hindi, Tamil, Telugu, Arabic, Russian, Greek, Thai and Korean each download a reading model of about 10 MB the first time.

## Run it on Windows

You need Python 3.10.

```bat
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

After that, double-click `Start PDF Extractor.bat`. It opens in your browser. Keep the small black window open while you work, and close it to stop the app.

To start it by hand instead:

```bat
.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Then open http://localhost:8000.

On Linux the steps are the same with `python3 -m venv .venv` and `.venv/bin/python`. It was tried on Ubuntu with Python 3.12.

## Using it

1. Drop files anywhere on the page. Pages appear as they are read.
2. Lines the reader is unsure of are underlined in red. Beside each one stands a picture of the original and a field. Fix the text if needed and press Enter to go to the next. "Check lines" under the file name starts with the first. A table row is shown with bars between its cells, for example `Labour | 37 | | 18,300.00`, so an empty cell can be filled in the right place.
3. Click Download and pick a format.

Other things worth knowing:

- **Originals** at the top shows the scanned pages beside the text. Point at a line and it lights up on both sides. **Original** does the same for one page.
- With several files open, one is shown and the others are links under its name. Search, Copy all and Download cover all of them.
- **Read again** re-reads a single page, from its image, with Gemini, or as it was at first.
- Repeating headers, footers and page numbers are left out of the text. Click the link under the file name to bring them back.
- Refreshing the page does not lose your files. Closing the black window does, because the app keeps files only in memory.
- **Faster** is roughly three times as quick. It is fine for clean print and weaker on poor scans: on 40 real scanned forms it got 88% of the words, against 94% for Best accuracy. If a scan already has text stored in it by another program, Faster uses that text and says so, while Best accuracy reads the scan again.

## Handwriting and very poor scans

The OCR on your own computer is built for print. It does read handwriting, but expect plenty of mistakes: on two pages of real cursive it got 82% of the characters and 56% of the words right. For better results choose "with Google Gemini" after "Read handwriting", on the start page or in Settings. You need a free key from https://aistudio.google.com/apikey. This sends the images of all scanned pages to Google, not only the handwritten ones. Typed pages are still read on your computer, unless their own text is unreadable or you have turned on "Ignore built-in text". If Google's better model is busy, its lighter one reads the page. If that does not work either, or your free allowance runs out, the page is read locally instead. The page says so in each case.

There is also an offline handwriting model for English. On the same pages it got 84% of the characters and 79% of the words, so notes read much better, but it takes about a minute and a half a page and needs a large extra install:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-handwriting.txt
```

With a Gemini key, "Ask about this document" picks out names, amounts and facts from the text and answers questions with the page each answer came from.

## Many files without the browser

```bat
.venv\Scripts\python.exe batch_ocr.py list.txt output_folder
```

`list.txt` has one file path per line. Finished files are skipped if you run it again.

## What it does not do well

- Handwriting, unless you use Gemini.
- Tables with merged cells or several lines in every cell, and columns of short lines that could just as well be a table. The text is all there, but the grid or the order can be wrong.
- Photos of paper that curls or bulges. Rows can slip, and then an amount stands beside the wrong name. Flat paper photographed at an angle is fine.
- Numbers that are scribbled over or badly smudged. They can be left out or lose digits without being marked, so compare such bills with the original.
- Mathematical formulas.
- A searchable PDF adds text to scanned pages. Typed pages are left exactly as they are, so corrections you make to them appear in the other formats only.
- On pages read by Gemini, the hidden text in a searchable PDF is only roughly in place, because Gemini does not say where each line was.

## How it is built

FastAPI serves a plain JavaScript page and a small API. All PDF and OCR work happens on one worker thread, since PyMuPDF is not thread-safe.

| File | Job |
| --- | --- |
| `app.py` | Web server and API |
| `pipeline/intake.py` | Opens PDFs and pictures, unlocks and repairs |
| `pipeline/textlayer.py` | Reads a page's own text and judges whether to trust it |
| `pipeline/extractor.py` | Decides how each page is read |
| `pipeline/ocr_engine.py` | OCR: PP-OCRv6 models on ONNX Runtime |
| `pipeline/layout.py` | Columns, lines and tables |
| `pipeline/postprocess.py` | Finds repeating headers and footers |
| `pipeline/jobs.py`, `worker.py` | Files in progress, live updates, edits |
| `pipeline/export.py`, `searchable.py` | Downloads |
| `pipeline/online_ocr.py`, `kg.py` | Optional Gemini reading and questions |
| `pipeline/handwriting.py` | Optional offline handwriting model |

Tests run offline:

```bat
.venv\Scripts\python.exe -m pip install pytest httpx
.venv\Scripts\python.exe -m pytest
```

The OCR models are PP-OCRv6 and PP-OCRv5 by the PaddleOCR team, packaged by RapidOCR (Apache 2.0).

PyMuPDF is under the GNU AGPL 3.0 (or a paid licence from Artifex), and its terms also apply if you pass on or host something built on this project.
