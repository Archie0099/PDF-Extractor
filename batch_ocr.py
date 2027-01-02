"""Extract text from a list of PDFs and pictures without the browser.

Usage:  .venv\\Scripts\\python.exe batch_ocr.py <filelist.txt> <outdir> [--force-ocr] [--fast] [--lang hi]

  filelist.txt : one absolute path per line (PDF, JPG, PNG, TIFF, HEIC ...)
  outdir       : gets <md5-of-path>.txt for each file, and index.tsv, which says
                 which .txt came from which file
  --force-ocr  : ignore text inside the PDFs and read every page as a picture.
                 Rarely needed: nonsense hidden text is now spotted by itself.
  --fast       : quicker, a little less accurate on poor scans

It can be stopped and started again; finished files are skipped.
"""

import hashlib
import os
import sys
import traceback

import pymupdf as fitz

from pipeline.extractor import extract_page
from pipeline.intake import prepare
from pipeline.ocr_engine import LANGUAGES


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        # A file name in another script must not stop the run when the output is
        # sent to a log file.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    lang = "en"
    if "--lang" in args:
        i = args.index("--lang")
        lang = args[i + 1] if i + 1 < len(args) else ""
        del args[i:i + 2]
    force, fast = "--force-ocr" in args, "--fast" in args
    args = [a for a in args if not a.startswith("--")]
    if len(args) != 2 or lang not in LANGUAGES:
        print(__doc__)
        print("Languages:", ", ".join(LANGUAGES))
        return 2
    listfile, outdir = args
    os.makedirs(outdir, exist_ok=True)
    with open(listfile, encoding="utf-8-sig") as f:
        paths = [ln.strip() for ln in f if ln.strip()]

    failed = 0
    # Append, so an earlier run's entries are kept. LF line ends, so that readers
    # splitting on "\n" are not left with a stray "\r" on every path.
    with open(os.path.join(outdir, "index.tsv"), "a", encoding="utf-8", newline="\n") as index:
        def note(key, size, kind, path):
            index.write("{}\t{}\t{}\t{}\n".format(key, size, kind, path))
            index.flush()

        for n, path in enumerate(paths, 1):
            head = "[{}/{}]".format(n, len(paths))
            name = os.path.basename(path)
            key = hashlib.md5(path.encode("utf-8")).hexdigest()[:16]
            dest = os.path.join(outdir, key + ".txt")
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                print(head, "skip (done)", name, flush=True)
                note(key, os.path.getsize(dest), "cached", path)
                continue
            try:
                with open(path, "rb") as f:
                    data, _ = prepare(f.read())
                texts, kinds = [], set()
                with fitz.open(stream=data, filetype="pdf") as doc:
                    for page in doc:
                        r = extract_page(page, mode="fast" if fast else "max",
                                         lang=lang, force_ocr=force)
                        texts.append(r["text"])
                        kinds.add(r["source"])
                text = "\n".join(texts)
                # Written under another name first: a half-written file must not
                # look finished to the next run.
                with open(dest + ".part", "w", encoding="utf-8", errors="replace") as f:
                    f.write(text)
                os.replace(dest + ".part", dest)
                note(key, len(text), ",".join(sorted(kinds)), path)
                print(head, "{:>7} characters, {:<12} {}".format(
                    len(text), ",".join(sorted(kinds)), name), flush=True)
            except Exception as exc:
                failed += 1
                note(key, 0, "ERROR", path)
                print(head, "ERROR", name, exc, flush=True)
                if not isinstance(exc, (ValueError, OSError)):
                    traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
