"""Google moved gemini-2.5-flash to a weaker Lite model on 1 Dec 2026."""
from pathlib import Path

import numpy as np
import pytest

from pipeline import kg, online_ocr

RETIRED = ("gemini-2.5-flash", "models/gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.5-flash")


def test_default_models_are_current():
    assert online_ocr.DEFAULT_MODEL == "gemini-3.8-flash"
    assert kg.DEFAULT_TRIPLE_MODEL == "gemini-3.8-flash"
    assert not set(RETIRED) & set(online_ocr.SUPPORTED_MODELS)


def test_retired_model_saved_in_a_browser_uses_the_default():
    for name in RETIRED:
        assert online_ocr._resolve_model(name) == "gemini-3.8-flash"
        assert kg._resolve_model(name, kg.DEFAULT_TRIPLE_MODEL) == "gemini-3.8-flash"
    assert online_ocr._resolve_model("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"


def test_no_sampling_settings_are_sent(monkeypatch):
    assert "temperature" not in online_ocr._build_request_body("x", "image/jpeg", "p")["generationConfig"]
    sent = {}
    def fake(url, body, key, **k):
        sent.update(url=url, body=body)
        return {"candidates": [{"content": {"parts": [{"text": '{"entities": [], "triples": []}'}]}}]}
    monkeypatch.setattr(kg, "_post_json", fake)
    kg.extract_triples("Ann works at Acme.", api_key="AIzaX")
    assert "temperature" not in sent["body"]["generationConfig"]
    assert "gemini-3.8-flash:" in sent["url"]


def test_page_offers_the_current_model():
    js = (Path(__file__).parent.parent / "static" / "app.js").read_text(encoding="utf-8")
    assert '"gemini-2.5-flash"' not in js and '"gemini-3.8-flash"' in js


# --- the strong model is often overloaded on the free tier -------------------------------
class _Reply:
    def __init__(self, text):
        import json
        self.body = json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _gemini(monkeypatch, failure, reply="ok"):
    """A pretend Gemini whose strong model always fails; returns the models asked."""
    asked = []

    def urlopen(request, timeout=None):
        name = request.full_url.split("/models/")[1].split(":")[0]
        asked.append(name)
        if name != online_ocr.BACKUP_MODEL:
            raise failure()
        return _Reply(reply)

    monkeypatch.setattr(online_ocr.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(kg.time, "sleep", lambda s: None)
    monkeypatch.setattr(online_ocr, "_busy_until", {}, raising=False)
    return asked


def _http(code):
    import io
    import urllib.error
    return lambda: urllib.error.HTTPError("u", code, "no", {}, io.BytesIO(b"{}"))


@pytest.mark.parametrize("failure", [_http(503), _http(429), lambda: TimeoutError("slow")])
def test_page_is_read_by_the_light_model_when_the_strong_one_is_busy(monkeypatch, failure):
    asked = _gemini(monkeypatch, failure)
    img = np.full((40, 40, 3), 255, np.uint8)
    assert online_ocr.transcribe_image_bgr(img, api_key="AIzaX") == "ok"
    assert asked == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_overloaded_model_is_left_alone_for_a_while(monkeypatch):
    asked = _gemini(monkeypatch, _http(503))
    img = np.full((40, 40, 3), 255, np.uint8)
    for _ in range(3):
        online_ocr.transcribe_image_bgr(img, api_key="AIzaX")
    assert asked == ["gemini-3.8-flash"] + ["gemini-3.5-flash-lite"] * 3


def test_wrong_key_is_not_tried_twice(monkeypatch):
    asked = _gemini(monkeypatch, _http(403))
    with pytest.raises(RuntimeError, match="rejected the API key"):
        online_ocr.transcribe_image_bgr(np.full((40, 40, 3), 255, np.uint8), api_key="AIzaX")
    assert asked == ["gemini-3.8-flash"]


def test_graph_is_built_by_the_light_model_when_the_strong_one_is_busy(monkeypatch):
    asked = _gemini(monkeypatch, _http(503), '{"entities": [{"name": "Ann", "type": "Person"}], "triples": []}')
    assert kg.extract_triples("Ann works at Acme.", api_key="AIzaX")["entities"][0]["name"] == "Ann"
    assert asked[-1] == "gemini-3.5-flash-lite"
