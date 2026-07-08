"""Endpoint-level contract tests via FastAPI TestClient.

These reuse the session-scoped ``client`` fixture (warms PaddleOCR once).
"""

import io

import fitz
from fastapi.testclient import TestClient


def test_startup_survives_warmup_failure(monkeypatch):
    """If model warmup raises, the server must still boot (text-layer + Gemini
    paths need no PaddleOCR). Build a fresh client with a poisoned warmup."""
    import app as appmod

    def boom(*a, **k):
        raise RuntimeError("simulated warmup failure")

    monkeypatch.setattr(appmod.engine, "warmup", boom)
    # TestClient(...) as a context manager runs the startup event; it must not
    # raise even though warmup is now guaranteed to fail.
    with TestClient(appmod.app) as c:
        assert c.get("/").status_code == 200


def test_capabilities_reports_handwriting_bool(client):
    """The front-end gates the local-handwriting toggle on this; it must always
    return a well-formed {"handwriting": <bool>} so a build without torch/
    transformers disables the toggle instead of failing mid-extraction."""
    r = client.get("/api/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, dict) and isinstance(body.get("handwriting"), bool)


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


def test_docx_endpoint_never_500s_on_hostile_body(client):
    hostile_bodies = [
        {"documents": "notalist"},
        {},
        {"documents": [123, "x", None]},
        {"documents": [{"filename": "f", "pages": [{"page": 1, "source": "ocr", "text": "a\x0cb"}]}]},
    ]
    for body in hostile_bodies:
        r = client.post("/api/export/docx", json=body)
        assert r.status_code in (200, 400), f"got {r.status_code} for {body}"

    # NaN/Infinity confidence: json.loads (Starlette) accepts bare NaN, so send a
    # RAW body the way a hand-crafted client would (httpx's json= would reject it).
    raw = '{"documents":[{"filename":"f","pages":[{"page":1,"source":"ocr","confidence":NaN,"text":"hi"}]}]}'
    r = client.post("/api/export/docx", content=raw,
                    headers={"Content-Type": "application/json"})
    assert r.status_code in (200, 400)
    assert r.status_code != 500


def test_page_image_dpi_is_clamped(client):
    # Upload a born-digital page so there's something to render.
    doc = fitz.open(); p = doc.new_page()
    p.insert_text((72, 100), "Render me with a clamped dpi please.", fontsize=16)
    pdf = doc.tobytes(); doc.close()
    jid = client.post("/api/upload", files={"file": ("d.pdf", pdf, "application/pdf")},
                      data={"mode": "fast", "preprocess": "false"}).json()["job_id"]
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
        data={"mode": "fast", "lang": "en", "preprocess": "false"},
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
        data={"mode": "fast", "lang": "en", "preprocess": "false"},
    )
    assert r.status_code == 200
