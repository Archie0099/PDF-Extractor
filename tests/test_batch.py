"""The command-line batch script."""

import sys

import pymupdf as fitz

import batch_ocr


def test_batch_reads_skips_finished_files_and_reports_failures(tmp_path, monkeypatch, capsys):
    good = tmp_path / "good one.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Weighbridge slip for the northern depot, truck number 4417, net 12.4 tonnes")
    doc.save(str(good))
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    names = tmp_path / "list.txt"
    names.write_text("{}\n{}\n".format(good, bad), encoding="utf-8")
    out = tmp_path / "out"

    monkeypatch.setattr(sys, "argv", ["batch_ocr.py", str(names), str(out)])
    assert batch_ocr.main() == 1  # one file failed
    texts = [p.read_text(encoding="utf-8") for p in out.glob("*.txt")]
    assert len(texts) == 1 and "truck number 4417" in texts[0]
    assert batch_ocr.main() == 1
    assert "skip (done) good one.pdf" in capsys.readouterr().out
    rows = (out / "index.tsv").read_text(encoding="utf-8").split("\n")
    assert [r.split("\t")[2] for r in rows if r] == ["text", "ERROR", "cached", "ERROR"]


def test_batch_explains_itself(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["batch_ocr.py", "--lang", "xx", "a", "b"])
    assert batch_ocr.main() == 2
    assert "Usage" in capsys.readouterr().out


def test_batch_survives_names_the_console_cannot_show(tmp_path):
    import os
    import subprocess

    name = "".join(map(chr, (0x92C, 0x93F, 0x932))) + ".pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Weighbridge slip number 4417")
    doc.save(str(tmp_path / name))
    doc.save(str(tmp_path / "second.pdf"))
    (tmp_path / "list.txt").write_text("{}\n{}\n".format(tmp_path / name, tmp_path / "second.pdf"), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run = subprocess.run([sys.executable, "batch_ocr.py", str(tmp_path / "list.txt"), str(tmp_path / "out")],
                         cwd=root, env=env, capture_output=True)
    assert run.returncode == 0, run.stderr.decode("utf-8", "replace")
    assert len(list((tmp_path / "out").glob("*.txt"))) == 2
