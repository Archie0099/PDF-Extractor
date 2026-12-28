"""Tests for pipeline.online_ocr - the optional Gemini client.

These run fully offline (no network): they exercise key sanitization, response
parsing, and the documented "only ever raise a single-line RuntimeError, never
echo the key" contract.
"""

import numpy as np
import pytest

from pipeline import online_ocr


# ----------------------------- key sanitization -----------------------------
def test_clean_key_accepts_normal_key():
    assert online_ocr._clean_key("  AIzaSyABC123def  ") == "AIzaSyABC123def"
    # The 'AQ.'-style keys are also valid ASCII.
    assert online_ocr._clean_key("AQ.Ab8-xyz_123") == "AQ.Ab8-xyz_123"


@pytest.mark.parametrize("bad", [
    "AIzaSy\nDEF",        # interior newline (key pasted wrapped across 2 lines)
    "AIzaSy\rDEF",        # carriage return
    "AIzaSy\x00DEF",      # NUL
    "AIzaSycafé",         # non-ASCII
])
def test_clean_key_rejects_malformed_without_echoing_key(bad):
    with pytest.raises(RuntimeError) as ei:
        online_ocr._clean_key(bad)
    msg = str(ei.value)
    # Must NOT contain the key value (the secret part), and must be actionable.
    assert "DEF" not in msg and "café" not in msg
    assert "aistudio.google.com" in msg


def test_transcribe_with_malformed_key_raises_runtimeerror_not_valueerror():
    img = np.full((10, 10, 3), 255, dtype=np.uint8)
    # A CR/LF key used to make http.client raise a raw ValueError whose message
    # INCLUDED the full key -> echoed into per-page error text. Now: clean
    # RuntimeError, no network call, no key in the message.
    with pytest.raises(RuntimeError) as ei:
        online_ocr.transcribe_image_bgr(img, api_key="SECRETKEYPART\nx")
    assert "SECRETKEYPART" not in str(ei.value)


# ----------------------------- response parsing -----------------------------
def test_extract_text_handles_null_text_part():
    # An explicit {"text": null} part must not raise TypeError on the join.
    payload = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"text": None}, {"text": "real transcription"},
    ]}}]}
    assert online_ocr._extract_text(payload) == "real transcription"


def test_extract_text_concatenates_parts():
    payload = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"text": "a"}, {"text": "b"}, {"text": "c"},
    ]}}]}
    assert online_ocr._extract_text(payload) == "abc"


def test_extract_text_blocked_raises_runtimeerror():
    with pytest.raises(RuntimeError):
        online_ocr._extract_text({"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []})


def test_resolve_model_strips_prefix():
    assert online_ocr._resolve_model("models/gemini-3.6-flash") == "gemini-3.6-flash"
    assert online_ocr._resolve_model(None) == online_ocr.DEFAULT_MODEL


@pytest.mark.parametrize("payload", [
    {"candidates": "error"},                    # non-list (string)
    {"candidates": {"0": {"content": {}}}},     # non-list (dict)
    {"candidates": ["blocked"]},                # element is not a dict
    {"candidates": [{"content": "notadict"}]},  # content is not a dict
])
def test_extract_text_malformed_candidates_raise_runtimeerror(payload):
    # A malformed candidates shape (proxy corruption / future API change) must
    # degrade to the module's single-line RuntimeError contract, not a raw
    # AttributeError/KeyError that escapes it.
    with pytest.raises(RuntimeError):
        online_ocr._extract_text(payload)


# ----------------------------- models, waiting, retrying -----------------------------
def _reply(text):
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]}


def _fail(code):
    e = (online_ocr.QuotaError if code == 429 else RuntimeError)("HTTP {}".format(code))
    e.code = code
    return e


def _script(monkeypatch, *steps):
    """Answer successive requests with the given replies or errors."""
    steps, seen = list(steps), []

    def fetch(request, timeout):
        seen.append(request.full_url)
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(online_ocr, "_fetch", fetch)
    monkeypatch.setattr(online_ocr, "_RETRY_WAITS", (0.0, 0.0))
    monkeypatch.setattr(online_ocr, "_busy_until", {}, raising=False)
    return seen


def test_busy_service_is_asked_again(monkeypatch):
    seen = _script(monkeypatch, _fail(503), _fail(429), _reply("hello"))
    assert online_ocr.transcribe_jpeg(b"x", api_key="k") == "hello" and len(seen) == 3


def test_limit_that_does_not_clear_is_a_quota_error(monkeypatch):
    _script(monkeypatch, *[_fail(429)] * 4)
    with pytest.raises(online_ocr.QuotaError):
        online_ocr.transcribe_jpeg(b"x", api_key="k")


@pytest.mark.parametrize("code", [503, 429, 408])
def test_lighter_model_steps_in_when_the_best_one_is_busy(monkeypatch, code):
    # Seen on the live site: the best free model refused every request for half an hour
    # ("high demand") while the lighter one answered in seconds.
    seen, told = _script(monkeypatch, _fail(code), _reply("ok"), _reply("again")), []
    monkeypatch.setattr(online_ocr, "_RETRY_WAITS", (60.0,))  # it must not wait first
    ask = lambda: online_ocr.transcribe_jpeg(b"x", api_key="k", on_backup=lambda: told.append(1))
    assert ask() == "ok" and told == [1]
    assert online_ocr.DEFAULT_MODEL in seen[0] and online_ocr.BACKUP_MODEL in seen[1]
    ask()  # an overload is remembered; a used-up quota belongs to one key only
    assert (online_ocr.BACKUP_MODEL in seen[2]) == (code != 429)


def test_bad_key_is_not_retried(monkeypatch):
    seen = _script(monkeypatch, _fail(403))
    with pytest.raises(RuntimeError):
        online_ocr.transcribe_jpeg(b"x", api_key="k")
    assert len(seen) == 1


def test_missing_model_is_replaced_by_one_the_key_has(monkeypatch):
    models = {"models": [{"name": "models/gemini-3.6-flash", "supportedGenerationMethods": ["generateContent"]}]}
    seen = _script(monkeypatch, _fail(404), models, _reply("ok"))
    assert online_ocr.transcribe_jpeg(b"x", api_key="k") == "ok"
    assert "gemini-3.6-flash:generateContent" in seen[-1]


@pytest.mark.parametrize("model", [online_ocr.DEFAULT_MODEL, online_ocr.BACKUP_MODEL])
def test_cancel_ends_the_wait(monkeypatch, model):
    seen = _script(monkeypatch, _fail(429), _reply("late"))
    monkeypatch.setattr(online_ocr, "_RETRY_WAITS", (60.0,))
    with pytest.raises(RuntimeError, match="Cancelled"):
        online_ocr.transcribe_jpeg(b"x", api_key="k", model=model, should_stop=lambda: True)
    assert len(seen) == 1


def test_retired_model_saved_in_a_browser_is_not_used():
    assert online_ocr._resolve_model("gemini-2.5-flash") == online_ocr.DEFAULT_MODEL


def test_newest_unknown_flash_model_beats_giving_up():
    pick = online_ocr.best_available_model
    assert pick(["gemini-9.1-flash", "gemini-9.1-flash-lite", "gemini-8-pro"]) == "gemini-9.1-flash"
    assert pick(["gemini-3.5-flash-lite", "gemini-9.1-flash"]) == "gemini-3.5-flash-lite"


def test_no_sampling_settings_are_sent():
    # Current Flash models no longer accept temperature.
    assert "temperature" not in str(online_ocr._build_request_body("x", "image/jpeg", "p"))


# --- cases seen on real documents ---
def test_reply_that_was_cut_off_is_not_taken_for_a_whole_page():
    cut = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "Agreement cl"}]}}]}
    with pytest.raises(RuntimeError, match="stopped before the end"):
        online_ocr._extract_text(cut)


@pytest.mark.parametrize("where", ["ocr", "facts"])
def test_key_repeated_by_google_is_taken_out_of_the_message(monkeypatch, where):
    import io
    import json
    import urllib.error

    from pipeline import kg

    key = "AIzaSyTOPSECRET12345"

    def refuse(request, timeout=None):
        body = json.dumps({"error": {"code": 403, "message": "Consumer 'api_key:" + key + "' has been suspended."}})
        raise urllib.error.HTTPError("u", 403, "Forbidden", {}, io.BytesIO(body.encode()))

    monkeypatch.setattr(online_ocr.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError) as e:
        if where == "ocr":
            online_ocr.transcribe_jpeg(b"x", api_key=key)
        else:
            kg.extract_triples("some text", api_key=key)
    assert "suspended" in str(e.value) and "TOPSECRET" not in str(e.value)
