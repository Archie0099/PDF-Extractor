"""The web addresses of the app."""

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient


def test_startup_survives_warmup_failure(monkeypatch):
    """The app starts even if the reading model cannot be loaded: typed pages and Gemini do not
    need it."""
    import app as appmod

    def boom(*a, **k):
        raise RuntimeError("simulated warmup failure")

    monkeypatch.setattr(appmod.engine, "warmup", boom)
    # TestClient runs the start-up, which fails to load the model here.
    with TestClient(appmod.app) as c:
        assert c.get("/").status_code == 200


def test_capabilities_list_the_languages(client):
    langs = client.get("/api/capabilities").json()["languages"]
    assert {"en", "hi"} <= {x["code"] for x in langs} and all(x["label"] for x in langs)


def test_capabilities_online_demo_reflects_env(client, monkeypatch):
    """The page offers Gemini without a key only if the server has one (DEMO_GEMINI_KEY). The
    key itself is never sent."""
    monkeypatch.delenv("DEMO_GEMINI_KEY", raising=False)
    assert client.get("/api/capabilities").json().get("online_demo") is False
    monkeypatch.setenv("DEMO_GEMINI_KEY", "sk-demo-not-real")
    body = client.get("/api/capabilities").json()
    assert body.get("online_demo") is True
    assert "sk-demo-not-real" not in str(body)


@pytest.mark.parametrize("body", [
    {}, {"format": "docx"}, {"format": "docx", "jobs": "x"}, {"format": "docx", "jobs": []},
    {"format": "docx", "jobs": [1, None]}, {"format": "exe", "jobs": ["a"]}, {"format": None, "jobs": ["a"]},
])
def test_export_refuses_odd_requests_politely(client, body):
    assert client.post("/api/export", json=body).status_code == 400


def test_export_of_an_unknown_job_is_404(client):
    assert client.post("/api/export", json={"format": "txt", "jobs": ["nope"]}).status_code == 404


def test_page_image_dpi_is_clamped(client):
    # A page to draw
    doc = fitz.open(); p = doc.new_page()
    p.insert_text((72, 100), "Render me with a clamped dpi please.", fontsize=16)
    pdf = doc.tobytes(); doc.close()
    jid = client.post("/api/upload", files={"file": ("d.pdf", pdf, "application/pdf")},
                      data={"mode": "fast"}).json()["job_id"]
    # Strange sizes are brought back to a sensible one.
    for dpi in (0, -5, 999999):
        r = client.get(f"/api/jobs/{jid}/pages/1/image?dpi={dpi}")
        assert r.status_code == 200
        assert r.content[:4] == b"\x89PNG"
    # A page that does not exist
    assert client.get(f"/api/jobs/{jid}/pages/999/image").status_code == 404


def test_unknown_job_endpoints_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/pages/1/image").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    # Deleting twice is no error.
    assert client.delete("/api/jobs/nope").status_code == 200


def test_upload_rejects_online_without_key(client):
    doc = fitz.open(); doc.new_page().insert_text((72, 100), "x" * 80, fontsize=14)
    pdf = doc.tobytes(); doc.close()
    r = client.post("/api/upload", files={"file": ("d.pdf", pdf, "application/pdf")},
                    data={"online": "true", "online_key": ""})
    assert r.status_code == 400
    assert "key" in r.json()["detail"].lower()


def test_oversized_request_body_rejected_413(client, monkeypatch):
    # Refused by its announced size, before it is received. A small limit will do here.
    import app as appmod

    monkeypatch.setattr(appmod, "MAX_UPLOAD_BYTES", 10)
    r = client.post(
        "/api/upload",
        files={"file": ("t.pdf", b"x" * 5000, "application/pdf")},
        data={"mode": "fast", "lang": "en"},
    )
    assert r.status_code == 413
    assert "limit" in r.json()["detail"].lower()


def test_normal_upload_not_blocked_by_body_limit(client):
    # A small file still passes.
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Some real text-layer content here alpha bravo 123.", fontsize=14)
    pdf = doc.tobytes(); doc.close()
    r = client.post(
        "/api/upload",
        files={"file": ("t.pdf", pdf, "application/pdf")},
        data={"mode": "fast", "lang": "en"},
    )
    assert r.status_code == 200


def test_page_does_not_promise_privacy_on_a_public_server(client, monkeypatch):
    monkeypatch.delenv("SPACE_ID", raising=False)
    here = client.get("/").text
    assert "data-hosted" not in here.split("<head>")[0] and "read on this computer" in here
    monkeypatch.setenv("SPACE_ID", "someone/some-demo")
    there = client.get("/")
    assert "data-hosted" in there.text.split("<head>")[0]
    assert there.headers["content-type"].startswith("text/html") and there.headers["cache-control"] == "no-cache"
    # Whatever only holds on a private computer is marked, and so is its counterpart.
    for line in there.text.split("\n"):
        if "this computer" in line:
            assert "only-local" in line
    assert "do not add private" in there.text.lower() and "only-hosted" in there.text


def _app_with_a_file(monkeypatch, hosted, minutes_closed, reload_after=None):
    """Start the app, add a file from a tab, close the tab, let time pass without any
    request, and say whether the file is still held."""
    import asyncio
    import time

    import app as appmod
    from pipeline import jobs

    (monkeypatch.setenv if hosted else monkeypatch.delenv)(*(("SPACE_ID", "a/b") if hosted else ("SPACE_ID", False)))
    monkeypatch.setattr(appmod, "SWEEP_SECONDS", 0.02, raising=False)
    monkeypatch.setattr(appmod.engine, "warmup", lambda *a, **k: None)
    real, ahead = time.monotonic, [0.0]
    monkeypatch.setattr(jobs.time, "monotonic", lambda: real() + ahead[0])

    async def go():
        async with appmod.app.router.lifespan_context(appmod.app):
            m = appmod.manager
            job = jobs.Job(job_id="visitor-file", filename="f", pdf_bytes=b"x", total_pages=0, status="done", client="tab-1")
            job.last_access = jobs.time.monotonic()
            m._jobs[job.job_id] = job
            try:
                async def look():  # the tab is open for a moment, then closed
                    stream = m.client_events("tab-1")
                    await stream.__anext__()
                    await stream.aclose()

                await look()
                if reload_after is not None:
                    ahead[0] += 60 * reload_after
                    await asyncio.sleep(0.1)
                    await look()
                ahead[0] += 60 * minutes_closed
                await asyncio.sleep(0.1)
                return "visitor-file" in m._jobs  # looked up without a request
            finally:
                m._jobs.pop("visitor-file", None)

    return asyncio.run(go())


def test_public_site_drops_files_after_the_page_is_closed(monkeypatch):
    assert _app_with_a_file(monkeypatch, hosted=True, minutes_closed=32) is False


def test_public_site_keeps_files_through_a_reload_or_a_short_break(monkeypatch):
    assert _app_with_a_file(monkeypatch, hosted=True, minutes_closed=20) is True
    assert _app_with_a_file(monkeypatch, hosted=True, minutes_closed=20, reload_after=20) is True


def test_own_computer_keeps_files_as_before(monkeypatch):
    from pipeline import jobs

    assert _app_with_a_file(monkeypatch, hosted=False, minutes_closed=100) is True
    assert jobs.manager.ttl == jobs.JOB_TTL_SECONDS  # the public setting does not stick


def test_public_page_says_how_long_files_are_kept(client):
    import app as appmod

    assert appmod.PUBLIC_TTL_SECONDS == 30 * 60
    assert "half an hour after you close the page" in client.get("/").text


def test_messages_call_things_what_the_page_calls_them():
    import ast
    import re
    from pathlib import Path

    root = Path(__file__).parent.parent
    page = (root / "static" / "index.html").read_text(encoding="utf-8")
    texts = [n.value for f in [root / "app.py", *(root / "pipeline").glob("*.py")]
             for n in ast.walk(ast.parse(f.read_text(encoding="utf-8")))
             if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    places = {m for t in texts for m in re.findall(r"in Settings, under ([^.,]+)", t)}
    assert places and all(place in page for place in places), places
    for t in texts:
        assert not re.search(r"Online OCR|online OCR|GEMINI_API_KEY is", t), t
