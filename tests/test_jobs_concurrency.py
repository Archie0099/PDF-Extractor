"""PyMuPDF only ever runs on the worker thread.

It is not thread-safe, not even with two different documents. Files used to be opened on the
main thread while the worker was drawing a page.
"""

import threading
import time

import pymupdf as fitz
import pytest


@pytest.fixture
def record_fitz_threads(monkeypatch):
    """Note the thread on which each file is opened."""
    seen = []
    real_open = fitz.open

    def spy_open(*args, **kwargs):
        seen.append(threading.current_thread().name)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(fitz, "open", spy_open)
    return seen


def _born_digital():
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Thread safety regression test content here.", fontsize=16)
    p.insert_text((72, 130), "Second line of alphanumeric body text xyz 123.", fontsize=16)
    data = doc.tobytes()
    doc.close()
    return data


def test_all_fitz_open_calls_run_on_the_ocr_worker(client, record_fitz_threads):
    # Upload, read and draw a page: each of them opens the file.
    pdf = _born_digital()
    record_fitz_threads.clear()  # not the one that made the test file
    r = client.post(
        "/api/upload",
        files={"file": ("t.pdf", pdf, "application/pdf")},
        data={"mode": "fast", "lang": "en"},
    )
    assert r.status_code == 200
    jid = r.json()["job_id"]
    for _ in range(60):
        st = client.get(f"/api/jobs/{jid}").json()["status"]
        if st in ("done", "error", "cancelled"):
            break
        time.sleep(0.2)
    assert st == "done"

    # Drawing a page on request opens it as well.
    img = client.get(f"/api/jobs/{jid}/pages/1/image?dpi=120")
    assert img.status_code == 200

    assert record_fitz_threads, "expected at least one fitz.open during the flow"
    offenders = [t for t in record_fitz_threads if not t.startswith("ocr-worker")]
    assert not offenders, f"fitz.open ran off the OCR worker thread: {offenders}"


def test_run_refreshes_last_access_on_completion():
    # The time without a visitor counts from the end of the reading. It used to count from its
    # start, and a long document could be dropped the moment it was finished.
    import asyncio
    from pipeline import jobs as jobsmod

    mgr = jobsmod.JobManager()
    job = mgr.create_job("t.pdf", _born_digital(), mode="fast", lang="en")
    job.last_access -= 10_000  # as if the reading had taken that long
    stale = job.last_access
    asyncio.run(mgr.run(job))
    assert job.status == "done"
    assert job.last_access > stale
    assert (time.monotonic() - job.last_access) < 60
