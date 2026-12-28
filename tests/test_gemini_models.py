"""Google moved gemini-2.5-flash to a weaker Lite model on 1 Dec 2026."""
from pathlib import Path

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
