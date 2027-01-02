"""Jobs as the browser sees them: live updates, edits, hidden headers, re-reading,
Gemini with several pages at once, retention, exports."""

import asyncio
import io
import json
import threading
import time
import zipfile

import pymupdf as fitz
import pytest

from pipeline import jobs as jobsmod
from pipeline import online_ocr
from pipeline.jobs import Job, JobManager, PageResult, manager


def typed(n=1, body=None, header=None):
    doc = fitz.open()
    for i in range(1, n + 1):
        p = doc.new_page()
        if header:
            p.insert_text((60, 40), header, fontsize=11)
        for k, t in enumerate(body or ["Paragraph one on page {} about wheat storage".format(i),
                                       "Paragraph two on page {} about transport costs".format(i),
                                       "Paragraph three on page {} about payment terms".format(i),
                                       "Paragraph four on page {} about loading".format(i)]):
            p.insert_text((60, 100 + 20 * k), t, fontsize=11)
        if header:
            p.insert_text((290, 800), "Page {}".format(i), fontsize=9)
    return doc.tobytes()


def picture_pdf(n=1):
    src = fitz.open(stream=typed(n), filetype="pdf")
    doc = fitz.open()
    for p in src:
        q = doc.new_page()
        q.insert_image(q.rect, pixmap=p.get_pixmap(dpi=130))
    return doc.tobytes()


def upload(http, data, name="a.pdf", **form):
    r = http.post("/api/upload", files={"file": (name, data, "application/pdf")}, data=form)
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def finish(client, jid):
    for _ in range(900):
        job = client.get("/api/jobs/" + jid).json()
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError("job never finished")


# --- one connection for all files ---------------------------------------------------
def collect(client_id, have=None, until=None, limit=200):
    """Read a tab's stream directly from the manager until a condition is met."""
    async def go():
        out = []
        gen = manager.client_events(client_id, have)
        try:
            async for ev in gen:
                out.append(ev)
                if until(out) or len(out) >= limit:
                    return out
        finally:
            await gen.aclose()
    return asyncio.run(asyncio.wait_for(go(), 20))


def test_a_refreshed_tab_gets_all_its_files_back(client):
    ids = [upload(client, typed(2), client="tab-refresh-1") for _ in range(3)]
    other = upload(client, typed(1), client="tab-other-22")
    for i in ids + [other]:
        finish(client, i)
    events = collect("tab-refresh-1", until=lambda o: o[-1]["type"] == "ready")
    shots = [e["job"] for e in events if e["type"] == "snapshot"]
    assert {j["job_id"] for j in shots} == set(ids)
    assert all(len(j["pages"]) == 2 and "wheat" in j["pages"][0]["text"] for j in shots)
    assert set(events[-1]["jobs"]) == set(ids)


def test_reconnecting_does_not_resend_what_the_tab_has(client):
    jid = upload(client, typed(2), client="tab-have-333")
    rev = finish(client, jid)["rev"]
    events = collect("tab-have-333", {jid: rev}, until=lambda o: o[-1]["type"] == "ready")
    assert [e["type"] for e in events] == ["ready"]


def test_changes_reach_the_open_tab():
    m = JobManager()

    async def go():
        job = m.create_job("a.pdf", typed(3), client="tab-live-444")
        gen = m.client_events("tab-live-444")
        assert (await gen.__anext__())["type"] == "snapshot"
        assert (await gen.__anext__())["type"] == "ready"
        run = asyncio.create_task(m.run(job))
        seen = []
        while not seen or seen[-1]["type"] != "done":
            seen.append(await asyncio.wait_for(gen.__anext__(), 20))
        await run
        await gen.aclose()
        assert [e["page"]["page"] for e in seen if e["type"] == "progress"] == [1, 2, 3]
        assert all(e["job_id"] == job.job_id for e in seen)
        assert m._clients == {}  # nothing left behind when the tab closes
    asyncio.run(go())


# --- edits --------------------------------------------------------------------------
def test_edit_is_used_by_every_export_and_the_graph(client, monkeypatch):
    jid = upload(client, typed(1))
    finish(client, jid)
    r = client.put("/api/jobs/{}/pages/1".format(jid), json={"text": "Corrected wording\nsecond line"})
    assert r.status_code == 200 and r.json()["edited"] is True
    for kind in ("txt", "md", "json"):
        body = client.post("/api/export", json={"format": kind, "jobs": [jid]}).text
        assert "Corrected wording" in body and "wheat" not in body
    word = client.post("/api/export", json={"format": "docx", "jobs": [jid]}).content
    assert b"Corrected wording" in zipfile.ZipFile(io.BytesIO(word)).read("word/document.xml")

    from pipeline import kg
    given = {}

    def build(pages, **k):
        given["pages"] = pages
        return kg.KnowledgeGraph()

    monkeypatch.setattr(kg, "build_graph", build)
    client.post("/api/graph/build", data={"job_id": jid, "online_key": "k"})
    assert given["pages"] == [(1, "Corrected wording\nsecond line")]


def test_edit_keeps_positions_so_the_searchable_pdf_follows(client):
    jid = upload(client, picture_pdf())
    text = finish(client, jid)["pages"][0]["text"]
    assert "wheat" in text
    client.put("/api/jobs/{}/pages/1".format(jid), json={"text": text.replace("wheat", "BARLEY")})
    pdf = client.post("/api/export", json={"format": "pdf", "jobs": [jid]}).content
    page = fitz.open(stream=pdf, filetype="pdf")[0]
    hit = page.search_for("BARLEY")
    assert len(hit) == 1 and not page.search_for("wheat")
    assert 85 < hit[0].y0 < 105  # still on the first line


@pytest.mark.parametrize("bad", [{}, {"text": None}, {"text": 5}])
def test_edit_refuses_anything_but_text(client, bad):
    jid = upload(client, typed(1))
    finish(client, jid)
    assert client.put("/api/jobs/{}/pages/1".format(jid), json=bad).status_code == 400
    assert client.put("/api/jobs/{}/pages/9".format(jid), json={"text": "x"}).status_code == 404


def apply_edit(lines, text):
    """The lines after the user has changed the text of the page."""
    return [ln for ln, _ in jobsmod._edited(lines, text)]


def test_apply_edit_carries_table_cells():
    lines = [{"text": "Item   Qty", "cells": ["Item", "Qty"], "table": 0},
             {"text": "Paddy   12", "cells": ["Paddy", "12"], "table": 0, "box": [0, 0, 1, 1]}]
    out = apply_edit(lines, "Item   Qty\nPaddy   13")
    assert out[0] is lines[0]
    assert out[1]["cells"] == ["Paddy", "13"] and out[1]["box"] == [0, 0, 1, 1]


def _ledger():
    rows = [["Item", "Qty", "Amount"], ["Paddy", "12", "1,200.00"], ["Wheat", "7", "910.50"]]
    from pipeline.layout import format_rows
    return [{"text": t, "cells": c, "table": 0} for t, c in zip(format_rows(rows), rows)]


def cells(lines):
    return [ln.get("cells") for ln in lines]


def test_row_added_to_a_table_is_part_of_the_table():
    text = "\n".join(ln["text"] for ln in _ledger()) + "\nMaize    4    88.00"
    assert cells(apply_edit(_ledger(), text))[-1] == ["Maize", "4", "88.00"]


def test_line_added_above_a_table_does_not_take_over_its_titles():
    old = _ledger()
    text = "Prices as agreed in March\n" + "\n".join(ln["text"] for ln in old).replace("Paddy", "Paddy A")
    out = apply_edit(old, text)
    assert out[0].get("cells") is None
    assert cells(out)[1] == ["Item", "Qty", "Amount"] and cells(out)[2] == ["Paddy A", "12", "1,200.00"]


def test_clearing_a_middle_cell_leaves_the_others_in_place():
    old = _ledger()
    row = old[1]["text"]
    out = apply_edit(old, "\n".join([old[0]["text"], row.replace("12 ", "   ", 1), old[2]["text"]]))
    assert cells(out)[1] == ["Paddy", "", "1,200.00"]


LEDGER = [["Description", "Debit", "Credit", "Balance"],
          ["Opening balance brought forward from the previous financial year of accounts", "", "", "50,000.00"],
          ["Cash sale of old furniture", "", "4,500.00", "54,500.00"],
          ["Rent paidd", "6,000.00", "", "48,500.00"],
          ["Intrest received", "", "900.00", "49,250.00"]]


def _rows(rows):
    from pipeline.layout import format_rows
    return [{"text": t, "cells": list(c), "table": 0} for t, c in zip(format_rows(rows), rows)]


def _edit_row(rows, n, old, new):
    lines = _rows(rows)
    changed = lines[n]["text"].replace(old, new, 1)
    assert changed != lines[n]["text"]
    return apply_edit(lines, "\n".join(changed if i == n else ln["text"] for i, ln in enumerate(lines)))[n]["cells"]


@pytest.mark.parametrize("rows", [LEDGER, LEDGER[:1] + LEDGER[2:]])  # with and without a very long cell
@pytest.mark.parametrize("name,old,new,want", [
    ("Rent", "Rent paidd", "Rent paid", ["Rent paid", "6,000.00", "", "48,500.00"]),
    ("Intrest", "Intrest", "Interest", ["Interest received", "", "900.00", "49,250.00"]),
    ("Cash", "Cash sale of old furniture", "Cash sale", ["Cash sale", "", "4,500.00", "54,500.00"]),
    ("Cash", "4,500.00", "14,500.00", ["Cash sale of old furniture", "", "14,500.00", "54,500.00"]),
    ("Rent", "6,000.00", "7,250.50", ["Rent paidd", "7,250.50", "", "48,500.00"]),
    ("Rent", "6,000.00", "        ", ["Rent paidd", "", "", "48,500.00"]),
])
def test_correcting_a_row_never_moves_an_amount(rows, name, old, new, want):
    n = next(i for i, r in enumerate(rows) if r[0].startswith(name))
    assert _edit_row(rows, n, old, new) == want


def test_amount_moved_by_hand_to_the_next_column_does_move():
    rows = LEDGER[:1] + LEDGER[2:]
    text = _rows(rows)[2]["text"]
    at = text.index("6,000.00")
    credit = _rows(rows)[1]["text"].index("4,500.00")
    moved = text[:at] + " " * (credit - at) + "6,000.00" + text[credit + 8:]
    assert _edit_row(rows, 2, text, moved) == ["Rent paidd", "", "6,000.00", "48,500.00"]


def test_missing_amount_typed_into_its_empty_column():
    rows = LEDGER[:1] + LEDGER[2:]
    text = _rows(rows)[2]["text"]
    credit = _rows(rows)[1]["text"].index("4,500.00")
    filled = text[:credit] + "1,111.00" + text[credit + 8:]
    assert _edit_row(rows, 2, text, filled) == ["Rent paidd", "6,000.00", "1,111.00", "48,500.00"]


def test_text_typed_into_a_failed_page_is_kept(client, monkeypatch):
    monkeypatch.setattr(jobsmod.extractor, "extract_page",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cannot read")))
    jid = upload(client, typed(1))
    finish(client, jid)
    page = client.put("/api/jobs/{}/pages/1".format(jid), json={"text": "typed by hand"}).json()
    assert page["status"] == "done" and page["text"] == "typed by hand" and page["error"] is None
    out = client.post("/api/export", json={"format": "txt", "jobs": [jid]}).text
    assert "typed by hand" in out and "could not be read" not in out


def test_checked_line_is_no_longer_doubtful():
    m = JobManager()
    page = PageResult(page=1, status="done", source="ocr")
    page.show([{"text": "fine", "confidence": 0.99}, {"text": "d0ubt", "confidence": 0.4}])
    job = Job(job_id="j", filename="f", pdf_bytes=b"", total_pages=1, pages=[page], status="done")
    m.check_line(job, 1, 1, "d0ubt", "doubt")
    assert page.text == "fine\ndoubt" and page.lines[1]["confidence"] == 1.0 and page.edited
    with pytest.raises(LookupError):
        m.check_line(job, 1, 1, "d0ubt", "again")


def _table_job(rows):
    m = JobManager()
    page = PageResult(page=1, status="done", source="ocr")
    page.raw_lines = [dict(ln, confidence=0.5) for ln in _rows(rows)]
    page.show(list(page.raw_lines))
    return m, page, Job(job_id="j", filename="f", pdf_bytes=b"", total_pages=1, pages=[page], status="done")


@pytest.mark.parametrize("n,cells", [
    (1, ["Opening", "", "", "50,000.00"]), (1, ["Opening", "7.00", "", "50,000.00"]), (2, ["", "1.00", "2.00", ""]),
    (3, ["A name that is much longer than its column", "", "6,000.00", "48,500.00"]), (3, ["Rent | paid", "", "", ""])])
def test_checked_row_gets_exactly_the_cells_that_were_sent(n, cells):
    m, page, job = _table_job(LEDGER)
    others = [ln["cells"] for i, ln in enumerate(page.lines) if i != n]
    m.check_line(job, 1, n, page.lines[n]["text"], "", cells)
    assert page.lines[n]["cells"] == cells and page.lines[n]["confidence"] == 1.0
    assert page.lines[n]["text"].split() == " ".join(cells).split()
    assert [ln["cells"] for i, ln in enumerate(page.lines) if i != n] == others
    # and a later change to the text of the page leaves it alone
    text = page.text.split("\n")
    k = 1 if n != 1 else 2
    text[k] = text[k].replace(".00", ".50")
    m.edit_page(job, 1, "\n".join(text), page.text)
    assert page.lines[n]["cells"] == cells


def test_random_rows_keep_their_columns_when_checked():
    import random

    rng = random.Random(5)
    entry = lambda i: rng.choice(["", "", "{:,}.00".format(rng.randint(1, 999999)), str(rng.randint(1, 400))]) if i else \
        rng.choice(["", "Rent", "Gunny bags", "Freight to Ludhiana"])
    for _ in range(300):
        k = rng.randint(2, 6)
        rows = [["Head{}".format(i) for i in range(k)]] + [[entry(i) for i in range(k)] for _ in range(4)]
        rows = [r for r in rows if any(r)]
        m, page, job = _table_job(rows)
        n = rng.randrange(1, len(rows)) if len(rows) > 1 else 0
        new = [entry(i) for i in range(k)]
        if not any(new):
            continue
        m.check_line(job, 1, n, page.lines[n]["text"], "", new)
        assert page.lines[n]["cells"] == new
        # The text says the same: every entry stands in its own column.
        for c, (a, b) in zip(new, jobsmod._columns(rows)):
            if c and all(len(x) <= y - z for x, (z, y) in zip(new, jobsmod._columns(rows))):
                assert page.lines[n]["text"][a:b].strip() == c


def test_amount_moved_behind_a_long_description_does_move():
    # The text is padded to 44 characters at most, so it is the same for both columns.
    rows = [["Date", "Particulars", "Debit", "Credit"],
            ["01/03/2025", "NEFT payment to Example Traders Exampleville against bill no. 4021", "12,54,378.00", ""],
            ["02/03/2025", "Cheque", "2,385.90", ""]]
    m, page, job = _table_job(rows)
    m.check_line(job, 1, 1, page.lines[1]["text"], "", rows[1][:2] + ["", "12,54,378.00"])
    assert page.lines[1]["cells"][2:] == ["", "12,54,378.00"] and page.edited


def test_row_emptied_while_checking_goes_and_the_table_stays_whole():
    m, page, job = _table_job(LEDGER)
    from pipeline import export
    from pipeline.layout import tables_of

    m.check_line(job, 1, 2, page.lines[2]["text"], "", ["", "", "", ""])
    assert tables_of(page.lines) == [LEDGER[:2] + LEDGER[3:]]
    md = export.to_md([{"filename": "f", "pages": [{"page": 1, "text": page.text, "lines": page.lines}]}]).decode("utf-8")
    assert md.count("| --- | --- | --- | --- |") == 1 and "Cash sale" not in md and "Intrest" in md


def test_row_emptied_while_the_page_is_being_edited_does_not_block_the_edit():
    m, page, job = _table_job(LEDGER)
    was = page.text
    m.check_line(job, 1, 2, page.lines[2]["text"], "", ["", "", "", ""])
    m.edit_page(job, 1, was.replace("Rent paidd", "Rent paid"), was)
    assert "Rent paid " in page.text and "Cash sale" not in page.text


def test_emptied_row_does_not_shift_the_numbers_of_the_lines_below():
    twins = [["Item", "Qty"], ["Husk", "5"], ["Rice", "20"], ["Rice", "20"]]
    m, page, job = _table_job(twins)
    rice = page.lines[2]["text"]
    m.check_line(job, 1, 1, page.lines[1]["text"], "", ["", ""])
    m.check_line(job, 1, 2, rice, "", ["Rice", "28"])  # sent before the browser knew of the first
    assert [ln["cells"] for ln in page.lines][2:] == [["Rice", "28"], ["Rice", "20"]]


def test_every_change_to_a_page_has_a_higher_number():
    # so that the browser can tell a late answer from a newer one
    m, page, job = _table_job(LEDGER)
    seen = [page.to_dict()["rev"]]
    m.check_line(job, 1, 1, page.lines[1]["text"], page.lines[1]["text"])
    seen.append(page.to_dict()["rev"])
    m.edit_page(job, 1, page.text + "\nmore", page.text)
    seen.append(page.to_dict()["rev"])
    assert seen == sorted(set(seen))


def test_row_that_is_only_confirmed_stays_as_it_is():
    m, page, job = _table_job(LEDGER)
    was = page.lines[2]["text"]
    m.check_line(job, 1, 2, was, "", list(LEDGER[2]))
    assert page.lines[2]["text"] == was and page.lines[2]["confidence"] == 1.0 and not page.edited


def test_row_with_the_wrong_number_of_cells_is_refused():
    m, page, job = _table_job(LEDGER)
    was = page.text
    with pytest.raises(ValueError, match="4 columns"):
        m.check_line(job, 1, 2, page.lines[2]["text"], "", ["a", "b", "c"])
    assert page.text == was and page.lines[2]["confidence"] == 0.5


# --- headers --------------------------------------------------------------------------
def test_headers_can_be_brought_back(client):
    jid = upload(client, typed(4, header="NORTHERN GRAIN UNION"))
    job = finish(client, jid)
    assert "NORTHERN" not in job["pages"][1]["text"] and job["pages"][1]["hidden"] == 2
    assert client.post("/api/jobs/{}/headers".format(jid), data={"remove": "false"}).json()["hidden"] == 0
    text = client.get("/api/jobs/" + jid).json()["pages"][1]["text"]
    assert text.startswith("NORTHERN GRAIN UNION") and text.endswith("Page 2")
    client.post("/api/jobs/{}/headers".format(jid), data={"remove": "true"})
    assert "NORTHERN" not in client.get("/api/jobs/" + jid).json()["pages"][1]["text"]


def test_headers_come_back_around_the_users_own_text(client):
    jid = upload(client, typed(3, header="NORTHERN GRAIN UNION"))
    finish(client, jid)
    client.put("/api/jobs/{}/pages/2".format(jid), json={"text": "mine"})
    page = lambda: client.get("/api/jobs/" + jid).json()["pages"][1]["text"].replace("\n\n", "\n")
    assert page() == "mine"
    client.post("/api/jobs/{}/headers".format(jid), data={"remove": "false"})
    assert page() == "NORTHERN GRAIN UNION\nmine\nPage 2"
    client.post("/api/jobs/{}/headers".format(jid), data={"remove": "true"})
    assert page() == "mine"


def test_confirmed_line_stays_confirmed_when_headers_are_toggled():
    m = JobManager()
    pages = []
    for i in range(1, 4):
        p = PageResult(page=i, status="done", source="ocr")
        p.raw_lines = [{"text": t, "confidence": c} for t, c in
                       (("UNION", 0.99), ("d0ubt {}".format(i), 0.4), ("fine {}".format(i), 0.99), ("more {}".format(i), 0.99))]
        p.show(list(p.raw_lines))
        pages.append(p)
    job = Job(job_id="j", filename="f", pdf_bytes=b"", total_pages=3, pages=pages, status="done")
    m.apply_headers(job)
    assert pages[0].text == "d0ubt 1\nfine 1\nmore 1"
    m.check_line(job, 1, 0, "d0ubt 1", "d0ubt 1")
    m.check_line(job, 2, 0, "d0ubt 2", "doubt 2")
    m.set_headers(job, False)
    m.set_headers(job, True)
    assert [ln["confidence"] for ln in pages[0].lines][0] == 1.0
    assert pages[1].text.startswith("doubt 2") and pages[1].lines[0]["confidence"] == 1.0


def test_column_titles_repeated_on_every_page_survive_once(client):
    doc = fitz.open()
    for i in range(4):
        p = doc.new_page()
        for r, row in enumerate([("Date", "Details", "Amount")] + [
                ("0{}/04".format(k + 1), "Entry {}{}".format(i, k), "{}{}.00".format(i + 1, k)) for k in range(8)]):
            for x, c in zip((60, 180, 380), row):
                p.insert_text((x, 80 + 18 * r), c, fontsize=11)
    job = finish(client, upload(client, doc.tobytes()))
    assert sum("Details" in p["text"] for p in job["pages"]) == 1
    assert "Details" in job["pages"][0]["text"]


# --- reading again ------------------------------------------------------------------------
def test_page_can_be_read_again_from_its_image_and_put_back(client):
    jid = upload(client, typed(2))
    finish(client, jid)
    r = client.post("/api/jobs/{}/pages/2/redo".format(jid), data={"method": "ocr"})
    assert r.json()["source"] == "ocr" and "wheat" in r.json()["text"] and not r.json()["busy"]
    assert client.get("/api/jobs/" + jid).json()["pages"][0]["source"] == "text"
    assert client.post("/api/jobs/{}/pages/2/redo".format(jid), data={"method": "auto"}).json()["source"] == "text"
    assert client.post("/api/jobs/{}/pages/2/redo".format(jid), data={"method": "??"}).status_code == 400


def test_failed_gemini_reread_keeps_the_page_and_says_why(client, monkeypatch):
    jid = upload(client, picture_pdf(1))
    finish(client, jid)
    client.put("/api/jobs/{}/pages/1".format(jid), json={"text": "my correction"})

    def refuse(*a, **k):
        raise RuntimeError("Gemini rejected the API key")

    monkeypatch.setattr(online_ocr, "transcribe_jpeg", refuse)
    r = client.post("/api/jobs/{}/pages/1/redo".format(jid), data={"method": "online", "online_key": "bad"})
    assert r.status_code == 400 and "rejected" in r.json()["detail"]
    page = client.get("/api/jobs/" + jid).json()["pages"][0]
    assert page["text"] == "my correction" and page["edited"]


def test_reread_after_stop_is_not_cancelled_itself(client, monkeypatch):
    seen = {}

    def fake(jpeg, **k):
        seen["stop"] = k.get("should_stop")
        return "fine"

    monkeypatch.setattr(online_ocr, "transcribe_jpeg", fake)
    jid = upload(client, picture_pdf(1))
    finish(client, jid)
    client.post("/api/jobs/{}/cancel".format(jid))
    client.post("/api/jobs/{}/pages/1/redo".format(jid), data={"method": "online", "online_key": "k"})
    assert seen["stop"] is None or not seen["stop"]()


def test_page_being_read_again_cannot_be_edited_or_read_twice(client):
    jid = upload(client, typed(1))
    finish(client, jid)
    manager.get(jid).pages[0].busy = True
    base = "/api/jobs/{}/pages/1".format(jid)
    assert client.put(base, json={"text": "x"}).status_code == 409
    assert client.post(base + "/redo", data={"method": "ocr"}).status_code == 409
    assert client.post(base + "/check", json={"line": 0, "was": "a", "text": "b"}).status_code == 409


def test_failed_reread_does_not_leave_the_page_busy_or_empty(client, monkeypatch):
    jid = upload(client, typed(1))
    before = finish(client, jid)["pages"][0]["text"]

    def boom(*a, **k):
        raise RuntimeError("engine trouble")

    monkeypatch.setattr(jobsmod.extractor, "extract_page", boom)
    assert client.post("/api/jobs/{}/pages/1/redo".format(jid), data={"method": "ocr"}).status_code == 400
    page = client.get("/api/jobs/" + jid).json()["pages"][0]
    assert page["busy"] is False and page["text"] == before


def test_one_bad_page_does_not_stop_the_file(client, monkeypatch):
    real = jobsmod.extractor.extract_page

    def sometimes(page, **k):
        if page.number == 1:
            raise RuntimeError("cannot read this one")
        return real(page, **k)

    monkeypatch.setattr(jobsmod.extractor, "extract_page", sometimes)
    jid = upload(client, typed(3))
    job = finish(client, jid)
    assert [p["status"] for p in job["pages"]] == ["done", "error", "done"]
    assert job["pages"][1]["text"] == ""  # the message is not passed off as page text
    out = client.post("/api/export", json={"format": "txt", "jobs": [jid]}).text
    assert "[This page could not be read: cannot read this one]" in out


# --- Gemini ---------------------------------------------------------------------------------
def test_gemini_pages_overlap_and_do_not_hold_up_the_pdf_thread(client, monkeypatch):
    busy, peak, lock, two = [0], [0], threading.Lock(), threading.Event()

    def slow(jpeg, **k):
        assert not threading.current_thread().name.startswith("ocr-worker")
        with lock:
            busy[0] += 1
            peak[0] = max(peak[0], busy[0])
            if busy[0] >= 2:
                two.set()
        two.wait(30)  # nobody finishes until two are under way
        with lock:
            busy[0] -= 1
        return "read by gemini"

    monkeypatch.setattr(online_ocr, "transcribe_jpeg", slow)
    jid = upload(client, picture_pdf(5), online="true", online_key="k")
    job = finish(client, jid)
    assert [p["source"] for p in job["pages"]] == ["online"] * 5
    assert 2 <= peak[0] <= jobsmod.ONLINE_PAGES_AT_ONCE


def test_used_up_quota_stops_asking(client, monkeypatch):
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise online_ocr.QuotaError("limit reached")

    monkeypatch.setattr(online_ocr, "transcribe_jpeg", refuse)
    monkeypatch.setattr(jobsmod, "ONLINE_PAGES_AT_ONCE", 1)
    job = finish(client, upload(client, picture_pdf(5), online="true", online_key="k"))
    assert len(calls) == 2
    assert all(p["source"] == "ocr" and "wheat" in p["text"] and "Gemini" in p["note"] for p in job["pages"])


def test_key_is_never_sent_back(client, monkeypatch):
    monkeypatch.setattr(online_ocr, "transcribe_jpeg", lambda *a, **k: "ok")
    jid = upload(client, picture_pdf(1), online="true", online_key="SECRET-KEY-1", client="tab-secret-9")
    assert "SECRET-KEY-1" not in json.dumps(finish(client, jid))
    assert "SECRET-KEY-1" not in json.dumps(collect("tab-secret-9", until=lambda o: o[-1]["type"] == "ready"))
    assert "SECRET-KEY-1" not in repr(manager.get(jid))


# --- retention --------------------------------------------------------------------------------
def _finished(m, size=10, age=0.0, client=""):
    job = Job(job_id=str(len(m._jobs)), filename="f", pdf_bytes=b"x" * size, total_pages=1,
              status="done", client=client)
    job.last_access -= age
    m._jobs[job.job_id] = job
    return job


def test_memory_limit_drops_the_longest_unused(monkeypatch):
    monkeypatch.setattr(jobsmod, "MAX_TOTAL_BYTES", 100)
    m = JobManager()
    old, mid, new = (_finished(m, 45, age) for age in (300, 200, 100))
    m._evict_locked(time.monotonic())
    assert list(m._jobs.values()) == [mid, new]


@pytest.mark.parametrize("state", ["reading", "rereading", "open tab"])
def test_file_in_use_is_never_dropped(monkeypatch, state):
    monkeypatch.setattr(jobsmod, "MAX_TOTAL_BYTES", 1)
    monkeypatch.setattr(jobsmod, "MAX_JOBS", 0)
    m = JobManager()
    job = _finished(m, 50, 999999, client="tab")
    if state == "reading":
        job.status = "processing"
    elif state == "rereading":
        job.pages = [PageResult(page=1, busy=True)]
    else:
        m._clients["tab"] = ["a queue"]
    m._evict_locked(time.monotonic())
    assert m._jobs


def test_sixty_files_in_one_tab_all_stay():
    m = JobManager()
    m._clients["tab"] = ["a queue"]
    for _ in range(60):
        _finished(m, 10, client="tab")
    m._evict_locked(time.monotonic())
    assert len(m._jobs) == 60


def test_full_memory_refuses_new_files_and_says_so(monkeypatch):
    m = JobManager()
    m._clients["tab"] = ["a queue"]
    _finished(m, 100, client="tab")
    monkeypatch.setattr(jobsmod, "MAX_TOTAL_BYTES", 150)
    with pytest.raises(ValueError, match="already holding"):
        m.create_job("a.pdf", typed(1))


def test_idle_clock_starts_when_the_tab_closes():
    m = JobManager()

    async def go():
        job = _finished(m, 10, 5000, client="tab-idle")
        gen = m.client_events("tab-idle")
        await gen.__anext__()
        await gen.aclose()
        assert time.monotonic() - job.last_access < 5
    asyncio.run(go())


def test_export_goes_ahead_without_files_that_are_gone(client):
    jid = upload(client, typed(1))
    finish(client, jid)
    r = client.post("/api/export", json={"format": "txt", "jobs": [jid, "gone"]})
    assert r.status_code == 200 and r.headers["x-missing-files"] == "1" and "wheat" in r.text


def test_stop_stops(client, monkeypatch):
    real, started = jobsmod.extractor.extract_page, threading.Event()

    def slowly(page, **k):
        started.set()
        time.sleep(0.15)
        return real(page, **k)

    monkeypatch.setattr(jobsmod.extractor, "extract_page", slowly)
    jid = upload(client, typed(40))
    started.wait(20)
    client.post("/api/jobs/{}/cancel".format(jid))
    job = finish(client, jid)
    assert job["status"] == "cancelled" and job["processed_pages"] < 40
    out = client.post("/api/export", json={"format": "txt", "jobs": [jid]}).text
    assert "Not read, because the file was stopped: page" in out and "-40]" in out


# --- searchable PDF through the app -------------------------------------------------------------
def _pdf(client, jid):
    r = client.post("/api/export", json={"format": "pdf", "jobs": [jid]})
    assert r.status_code == 200
    return fitz.open(stream=r.content, filetype="pdf")


def test_hidden_headers_stay_findable_in_the_searchable_pdf(client):
    src = fitz.open(stream=typed(4, header="NORTHERN GRAIN UNION"), filetype="pdf")
    doc = fitz.open()
    for p in src:
        q = doc.new_page()
        q.insert_image(q.rect, pixmap=p.get_pixmap(dpi=130))
    jid = upload(client, doc.tobytes())
    assert "NORTHERN" not in finish(client, jid)["pages"][1]["text"]
    assert _pdf(client, jid)[1].search_for("NORTHERN")


def test_nonsense_text_does_not_survive_in_the_searchable_pdf(client):
    doc = fitz.open(stream=picture_pdf(1), filetype="pdf")
    for i in range(10):
        doc[0].insert_text((72, 300 + 20 * i), "tlhe q~vck brwn x#ks jmps ov%r thrz lzy dgg xkcdq rttw pllk mnb",
                           fontsize=8, render_mode=3)
    jid = upload(client, doc.tobytes())
    page = finish(client, jid)["pages"][0]
    assert page["source"] == "ocr" and "unreadable" in page["note"]
    text = _pdf(client, jid)[0].get_text()
    assert "xkcdq" not in text and "wheat" in text


def test_editing_a_mixed_page_does_not_double_its_own_text(client):
    doc = fitz.open(stream=picture_pdf(1), filetype="pdf")
    doc[0].insert_text((60, 700), "Stamp of the records office number 88213")
    jid = upload(client, doc.tobytes())
    page = finish(client, jid)["pages"][0]
    assert page["source"] == "mixed"
    client.put("/api/jobs/{}/pages/1".format(jid), json={"text": page["text"].replace("transport", "TRANSIT")})
    text = _pdf(client, jid)[0].get_text()
    assert text.count("88213") == 1 and "TRANSIT" in text


# --- waiting ------------------------------------------------------------------------------------
def test_clicks_go_ahead_of_queued_pages():
    from pipeline.worker import PriorityWorker

    w, order, hold = PriorityWorker("t"), [], threading.Event()
    w.submit(hold.wait)
    slow = [w.submit(order.append, "page {}".format(i)) for i in range(3)]
    click = w.urgent.submit(order.append, "click")
    hold.set()
    for f in slow + [click]:
        f.result(5)
    assert order == ["click", "page 0", "page 1", "page 2"]


def test_worker_survives_an_exception():
    from pipeline.worker import PriorityWorker

    w = PriorityWorker("t2")
    with pytest.raises(ZeroDivisionError):
        w.submit(lambda: 1 / 0).result(5)
    assert w.submit(lambda: 7).result(5) == 7


# --- passwords over the API -----------------------------------------------------------------------
def test_locked_file_over_the_api(client):
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Statement for the holder only, please keep it safe and private")
    data = doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="1234", owner_pw="x")

    def send(**form):
        return client.post("/api/upload", files={"file": ("l.pdf", data, "application/pdf")}, data=form)

    assert send().json()["code"] == "password_needed"
    assert send(password="0").json()["code"] == "password_wrong"
    jid = send(password="1234").json()["job_id"]
    assert "Statement" in finish(client, jid)["pages"][0]["text"]
    pdf = client.post("/api/export", json={"format": "pdf", "jobs": [jid]})
    assert pdf.status_code == 200


# --- odd requests ------------------------------------------------------------------------------------
@pytest.mark.parametrize("form", [{"lang": "xx"}, {"mode": "MAXIMUM"}])
def test_unknown_settings_are_refused(client, form):
    r = client.post("/api/upload", files={"file": ("a.pdf", typed(), "application/pdf")}, data=form)
    assert r.status_code == 400


@pytest.mark.parametrize("box", ["1,2", "a,b,c,d", "0.5,0.5,0.4,0.6", "nan,nan,nan,nan"])
def test_bad_picture_area_is_refused(client, box):
    jid = upload(client, typed(1))
    finish(client, jid)
    assert client.get("/api/jobs/{}/pages/1/image?box={}".format(jid, box)).status_code == 400


def test_several_files_export_as_a_zip_with_unique_names(client):
    ids = [upload(client, typed(1), name="same.pdf") for _ in range(2)]
    for i in ids:
        finish(client, i)
    r = client.post("/api/export", json={"format": "pdf", "jobs": ids})
    assert len(set(zipfile.ZipFile(io.BytesIO(r.content)).namelist())) == 2


def test_file_name_cannot_break_the_download_header(client):
    jid = upload(client, typed(1), name='a"b\u0939.pdf')
    finish(client, jid)
    r = client.post("/api/export", json={"format": "txt", "jobs": [jid]})
    assert r.status_code == 200 and "\n" not in r.headers["content-disposition"]


def test_half_characters_from_a_broken_pdf_do_no_harm(client, monkeypatch):
    half, pair = chr(0xD835), chr(0xD83C) + chr(0xDF3E)
    monkeypatch.setattr(jobsmod.extractor, "extract_page", lambda *a, **k: {
        "source": "text", "lines": [{"text": "x " + half + " y " + pair, "confidence": None}]})
    jid = upload(client, typed(1))
    text = finish(client, jid)["pages"][0]["text"]
    assert text == "x " + chr(0xFFFD) + " y " + chr(0x1F33E)
    # Sent as an escape, the way a browser would.
    r = client.put("/api/jobs/{}/pages/1".format(jid), content=b'{"text": "a \\ud835 b"}',
                   headers={"Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["text"] == "a " + chr(0xFFFD) + " b"


# --- headers, added rows and corrections together ---
BOOK = "ANNUAL REPORT OF THE BOARD"


def _book(client, **form):
    """Four pages: a title of their own first, then a running header, text and a footer."""
    doc = fitz.open()
    for i, crop in enumerate(("rice", "wheat", "maize", "cotton"), 1):
        p = doc.new_page()
        for k, t in enumerate(["Chapter on {} prices".format(crop), BOOK] +
                              ["Body line {} about {}".format(n, crop) for n in range(6)] + ["Printed in Ludhiana"]):
            p.insert_text((60, 60 + 20 * k), t, fontsize=11)
    jid = upload(client, doc.tobytes(), **form)
    finish(client, jid)
    text = lambda: client.get("/api/jobs/" + jid).json()["pages"][0]["text"]
    toggle = lambda on: client.post("/api/jobs/{}/headers".format(jid), data={"remove": on})
    save = lambda new, was=None: client.put("/api/jobs/{}/pages/1".format(jid), json={"text": new, "was": was})
    return text, toggle, save


FULL = ["Chapter on rice prices", BOOK] + ["Body line {} about rice".format(n) for n in range(6)] + ["Printed in Ludhiana"]


def test_headers_return_to_their_own_places_after_an_edit(client):
    text, toggle, save = _book(client)
    assert BOOK not in text()
    save(text().replace("Body line 3", "Body line three"))
    toggle("false")
    assert text().split("\n") == [t.replace("Body line 3", "Body line three") for t in FULL]


@pytest.mark.parametrize("opened,then", [("false", "true"), ("true", "false")])
def test_editor_opened_before_headers_were_toggled(client, opened, then):
    text, toggle, save = _book(client, remove_headers=opened)
    was = text()
    toggle(then)
    r = save(was.replace("Body line 3", "Body line three") + "\nA remark at the end", was)
    assert r.status_code == 200
    assert (BOOK in text()) == (then == "false")
    toggle("false")
    lines = [t for t in text().split("\n") if t]
    want = [t.replace("Body line 3", "Body line three") for t in FULL]
    assert [t for t in lines if t != "A remark at the end"] == want and "A remark at the end" in lines
    toggle("true")
    assert BOOK not in text() and "Body line three" in text()


def test_saving_over_a_page_that_changed_meanwhile_keeps_both_changes(client):
    text, _, save = _book(client)
    was = text()
    save(was.replace("Body line 1", "Body line one"), was)
    r = save(was.replace("Body line 4", "Body line four"), was)
    assert r.status_code == 200 and "Body line one" in text() and "Body line four" in text()
    # Lines that came or went in between cannot be matched up safely.
    r = save(was.replace("Body line 2", "Body line two"), was + "\nno such page")
    assert r.status_code == 409 and "Body line two" not in text()


def test_line_the_user_added_can_be_corrected_and_still_be_found(client):
    jid = upload(client, picture_pdf(1))
    text = finish(client, jid)["pages"][0]["text"]
    put = lambda t: client.put("/api/jobs/{}/pages/1".format(jid), json={"text": t})
    put(text + "\nRemark: pay Suresh 4500")
    put(text + "\nRemark: pay Suresh 4600")
    found = _pdf(client, jid)[0].get_text()
    assert "4600" in found and "4500" not in found
    n = len(text.split("\n"))
    r = client.post("/api/jobs/{}/pages/1/check".format(jid),
                    json={"line": n, "was": "Remark: pay Suresh 4600", "text": "Remark: pay Suresh 4700"})
    assert r.status_code == 200 and "4700" in _pdf(client, jid)[0].get_text()


@pytest.mark.parametrize("old,new", [("Kumar", "Kumer"), ("Ravi", "Shri Ravi"), ("Mr Ravi", "Ravi"), ("Kumar", "Kumar Singh")])
def test_correcting_a_picture_answer_does_not_double_the_typed_label(client, old, new):
    from tests.test_textlayer import _picture_of

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 100), "Beneficiary:", fontsize=11)
    page.insert_text((60, 160), "Typed sentence that stays as it is on this page.", fontsize=11)
    pix, w, h = _picture_of("Mr Ravi Kumar of Ludhiana district")
    page.insert_image(fitz.Rect(150, 90, 150 + w, 90 + h), pixmap=pix)
    jid = upload(client, doc.tobytes())
    lines = finish(client, jid)["pages"][0]["lines"]
    n = next(i for i, ln in enumerate(lines) if "Ravi" in ln["text"])
    was = lines[n]["text"]
    client.post("/api/jobs/{}/pages/1/check".format(jid), json={"line": n, "was": was, "text": was.replace(old, new)})
    found = " ".join(_pdf(client, jid)[0].get_text().split())
    assert found.count("Beneficiary:") == 1 and "Mr Ravi Kumar of Ludhiana district".replace(old, new) in found


def test_correcting_text_stored_in_a_scan_reaches_the_searchable_pdf(client):
    doc = fitz.open(stream=picture_pdf(1), filetype="pdf")
    for k, t in enumerate(["Paragraph one on page 1 about wheat storage", "Paragraph two on page 1 about transport c0sts",
                           "Paragraph three on page 1 about payment terms", "Paragraph four on page 1 about loading"]):
        doc[0].insert_text((60, 100 + 20 * k), t, fontsize=11, render_mode=3)
    jid = upload(client, doc.tobytes(), mode="fast")
    page = finish(client, jid)["pages"][0]
    assert page["source"] == "stored"
    assert _pdf(client, jid)[0].get_text().count("c0sts") == 1  # untouched: as it was
    client.put("/api/jobs/{}/pages/1".format(jid), json={"text": page["text"].replace("c0sts", "costs")})
    out = _pdf(client, jid)[0]
    assert "c0sts" not in out.get_text() and out.get_text().count("transport costs") == 1
    assert out.search_for("transport costs")[0].y0 == pytest.approx(110, abs=8)
