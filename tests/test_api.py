"""Endpoint-level contract tests via FastAPI TestClient.

These reuse the session-scoped ``client`` fixture .
"""

import fitz
import pytest
from fastapi.testclient import TestClient


def test_startup_survives_warmup_failure(monkeypatch):
    """If model warmup raises, the server must still boot (text-layer + Gemini
    paths need no OCR model). Build a fresh client with a poisoned warmup."""
    import app as appmod

    def boom(*a, **k):
        raise RuntimeError("simulated warmup failure")

    monkeypatch.setattr(appmod.engine, "warmup", boom)
    # TestClient(...) as a context manager runs the startup event; it must not
    # raise even though warmup is now guaranteed to fail.
    with TestClient(appmod.app) as c:
        assert c.get("/").status_code == 200


def test_capabilities_list_the_languages(client):
    langs = client.get("/api/capabilities").json()["languages"]
    assert {"en", "hi"} <= {x["code"] for x in langs} and all(x["label"] for x in langs)


def test_capabilities_online_demo_reflects_env(client, monkeypatch):
    """online_demo must mirror whether a shared demo key (DEMO_GEMINI_KEY) is
    configured, so the front-end only offers keyless online OCR when the server
    can actually supply a key. The key value itself is never exposed."""
    monkeypatch.delenv("DEMO_GEMINI_KEY", raising=False)
    assert client.get("/api/capabilities").json().get("online_demo") is False
    monkeypatch.setenv("DEMO_GEMINI_KEY", "sk-demo-not-real")
    body = client.get("/api/capabilities").json()
    assert body.get("online_demo") is True
    # the endpoint never leaks the key value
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
    # Upload a born-digital page so there's something to render.
    doc = fitz.open(); p = doc.new_page()
    p.insert_text((72, 100), "Render me with a clamped dpi please.", fontsize=16)
    pdf = doc.tobytes(); doc.close()
    jid = client.post("/api/upload", files={"file": ("d.pdf", pdf, "application/pdf")},
                      data={"mode": "fast"}).json()["job_id"]
    # 0, negative, and absurdly-large dpi must all be clamped to a valid render.
    for dpi in (0, -5, 999999):
        r = client.get(f"/api/jobs/{jid}/pages/1/image?dpi={dpi}")
        assert r.status_code == 200
        assert r.content[:4] == b"\x89PNG"
    # Out-of-range page -> 404, not 500.
    assert client.get(f"/api/jobs/{jid}/pages/999/image").status_code == 404


def test_unknown_job_endpoints_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/pages/1/image").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    # delete is idempotent -> always 200
    assert client.delete("/api/jobs/nope").status_code == 200


def test_upload_rejects_online_without_key(client):
    doc = fitz.open(); doc.new_page().insert_text((72, 100), "x" * 80, fontsize=14)
    pdf = doc.tobytes(); doc.close()
    r = client.post("/api/upload", files={"file": ("d.pdf", pdf, "application/pdf")},
                    data={"online": "true", "online_key": ""})
    assert r.status_code == 400
    assert "key" in r.json()["detail"].lower()


def test_oversized_request_body_rejected_413(client, monkeypatch):
    # A request whose Content-Length exceeds the cap is rejected early (413),
    # before the body is buffered. Shrink the cap so a tiny body trips it.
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
    # Sanity: a normal small upload passes the body-size middleware (no false 413).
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
