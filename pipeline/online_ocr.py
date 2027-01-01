"""Optional reading with Google Gemini, for handwriting and poor scans.

The picture of a page is sent to Google and the text comes back. So this is off until the
user enters a Gemini key (free at https://aistudio.google.com/), and it is not for
documents that must stay on the computer. It needs no extra packages.
"""

import base64
import http.client
import json
import re
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

# {model} is the id without "models/" in front.
_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_GENERATE_URL = _API_BASE + "/{model}:generateContent"

# The key goes into a header, so that it does not show up in addresses and logs.
_API_KEY_HEADER = "x-goog-api-key"

# Vision models, best free one first. Google retires ids every few months
# (``gemini-2.5-flash`` was shut down on 1 Dec 2026 and is now silently answered by a Lite
# model). So the models a key really has are looked up and compared with this list, and a
# newer Flash model that is not on it is tried before giving up.
SUPPORTED_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
)
DEFAULT_MODEL = SUPPORTED_MODELS[0]

# Ids that older versions of this app saved in the browser. They no longer mean
# what they did, so they fall back to the default.
RETIRED_MODELS = frozenset({
    "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.1-pro-preview",
    "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash", "gemini-1.5-pro",
})

# The best free model is often overloaded ("high demand", HTTP 503) while the light
# one still answers within seconds. So the light one is asked next, without waiting,
# and for the next few minutes it is asked first.
BACKUP_MODEL = "gemini-3.5-flash-lite"
_BUSY_CODES = frozenset({408, 429, 500, 502, 503, 504})  # 408: gave no answer in time
_BUSY_SECONDS = 600
_busy_until = {}  # model id -> time.monotonic() until which it is not asked

# Waits between attempts when Gemini is busy or the per-minute limit is hit. The
# free tier counts requests per minute, so a short wait usually gets through.
_RETRY_WAITS = (4.0, 12.0, 30.0)
_RETRY_CODES = frozenset({429, 500, 502, 503, 504})

# Used for printed pages too, not only for handwriting.
DEFAULT_PROMPT = (
    "Transcribe all text in this image verbatim — both printed and handwritten. "
    "Preserve line breaks and spelling exactly; do not correct, summarize, or "
    "add commentary. Ignore pre-printed page furniture such as 'Date'/'Page' "
    "header labels, margin rules and ruled lines. Output only the transcription."
)

# Google takes 20 MB in one request. Stop before that, with a message that helps.
_MAX_INLINE_B64_BYTES = 20 * 1024 * 1024

# Gemini cuts pictures into tiles of about 768 px. A larger picture gains nothing and can
# time out on a slow connection.
_MAX_IMAGE_SIDE = 2048
_JPEG_QUALITY = 90


def is_configured(api_key) -> bool:
    """Is there a key at all? Does not ask Google if it is valid."""
    return bool(api_key and str(api_key).strip())


def _clean_key(api_key) -> str:
    """The key without spaces around it. Raises a RuntimeError if it cannot be one.

    With a line break or a strange character in the key, http.client raises an error that
    has the whole key in its text. It would be shown and stored with the page.
    """
    key = str(api_key).strip()
    if not key.isascii() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in key):
        raise RuntimeError(
            "The Gemini API key contains invalid characters (control or "
            "non-ASCII). Re-copy it from https://aistudio.google.com/."
        )
    return key


def _resolve_model(model) -> str:
    """The model id without ``models/`` in front, or the default if there is none."""
    name = str(model or "").strip()
    if name.startswith("models/"):
        name = name[len("models/"):]
    if not name or name in RETIRED_MODELS:
        return DEFAULT_MODEL
    return name


class QuotaError(RuntimeError):
    """The key's free allowance is used up for now."""


def encode_jpeg(img_bgr: np.ndarray) -> bytes:
    """Shrink a huge page and encode it as JPEG, ready to send."""
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        raise RuntimeError(
            "Online OCR received an empty image; nothing to transcribe."
        )
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest > _MAX_IMAGE_SIDE:
        scale = _MAX_IMAGE_SIDE / float(longest)
        img_bgr = cv2.resize(
            img_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(
        ".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]
    )
    if not ok:
        raise RuntimeError("Online OCR could not encode the page image.")
    return buf.tobytes()


def _build_request_body(image_b64: str, mime_type: str, prompt: str) -> dict:
    """The body of a request for one picture."""
    return {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": image_b64,
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
        # No temperature: current Flash models dropped the sampling settings.
        "generationConfig": {"responseMimeType": "text/plain"},
    }


def _extract_text(payload: dict) -> str:
    """The text of a reply, which can come in several parts.

    Raises a RuntimeError that says what to do if Gemini refused the page or stopped early.
    """
    # Refused before there was any answer
    feedback = payload.get("promptFeedback") if isinstance(payload.get("promptFeedback"), dict) else {}
    block_reason = feedback.get("blockReason")
    candidates = payload.get("candidates") or []
    if not isinstance(candidates, list):
        # Not what Google documents. Say so here, or it fails further down.
        raise RuntimeError(
            "Gemini returned an unexpected response shape (candidates was not a "
            "list); retry shortly."
        )
    if not candidates:
        if block_reason:
            raise RuntimeError(
                "Gemini blocked the request (promptFeedback.blockReason="
                "{}). The page image or prompt tripped a safety filter; "
                "online OCR is unavailable for this page.".format(block_reason)
            )
        raise RuntimeError(
            "Gemini returned no candidates and no text. The response was "
            "empty; try again or switch models."
        )

    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = candidate.get("finishReason")
    content = candidate.get("content")
    if not isinstance(content, dict):
        content = {}
    parts = content.get("parts")
    if not isinstance(parts, list):
        parts = []
    # A part can be {"text": null}, and then get() returns None.
    text = "".join(
        str(part.get("text") or "") for part in parts
        if isinstance(part, dict) and not part.get("thought")  # its thinking, not the page
    )
    # The whole answer may come wrapped as a code block.
    fence = re.fullmatch(r"\s*```\w*\n(.*?)\n?```\s*", text, re.S)
    if fence and "```" not in fence[1]:
        text = fence[1]

    if not text.strip():
        if finish_reason and finish_reason != "STOP":
            raise RuntimeError(
                "Gemini produced no text (finishReason={}). This usually "
                "means the output was cut off (MAX_TOKENS) or filtered "
                "(SAFETY/RECITATION); try a different page or model.".format(
                    finish_reason
                )
            )
        raise RuntimeError(
            "Gemini returned an empty transcription for this page."
        )

    if finish_reason not in (None, "", "STOP", "FINISH_REASON_UNSPECIFIED"):
        # Never pass off half a page as a whole one.
        raise RuntimeError(
            "Gemini stopped before the end of the page (finishReason={}).".format(
                finish_reason)
        )
    return text


def _friendly_http_error(err: urllib.error.HTTPError) -> RuntimeError:
    """A RuntimeError with Google's own message and a hint what to do."""
    code = err.code
    api_message = ""
    api_status = ""
    try:
        raw = err.read()
        if raw:
            body = json.loads(raw.decode("utf-8", "replace"))
            error_obj = body.get("error") or {}
            api_message = str(error_obj.get("message") or "").strip()
            api_status = str(error_obj.get("status") or "").strip()
    except Exception:
        # No JSON in it, so only the status is known.
        pass

    detail = api_message or err.reason or "no detail provided"

    if code in (401, 403):
        return RuntimeError(
            "Gemini rejected the API key (HTTP {} {}): {}. Check that "
            "GEMINI_API_KEY is a valid, enabled key from "
            "https://aistudio.google.com/ and has access to this model."
            .format(code, api_status or "PERMISSION_DENIED", detail)
        )
    if code == 429:
        return RuntimeError(
            "Gemini rate limit / quota exceeded (HTTP 429 {}): {}. Slow down "
            "requests, wait and retry, switch to a lighter model, or request "
            "a quota increase in Google AI Studio."
            .format(api_status or "RESOURCE_EXHAUSTED", detail)
        )
    if code == 400:
        return RuntimeError(
            "Gemini rejected the request (HTTP 400 {}): {}. This is usually a "
            "malformed body, an unsupported model id, or (FAILED_PRECONDITION) "
            "billing not enabled for your region."
            .format(api_status or "INVALID_ARGUMENT", detail)
        )
    if code == 404:
        return RuntimeError(
            "Gemini model or resource not found (HTTP 404 {}): {}. Check the "
            "model id ({}).".format(
                api_status or "NOT_FOUND", detail, ", ".join(SUPPORTED_MODELS)
            )
        )
    if code in (500, 503, 504):
        return RuntimeError(
            "Gemini server error (HTTP {} {}): {}. The service is overloaded "
            "or timed out; retry in a moment or switch to another model."
            .format(code, api_status or "UNAVAILABLE", detail)
        )
    return RuntimeError(
        "Gemini request failed (HTTP {} {}): {}.".format(
            code, api_status or "ERROR", detail
        )
    )


def model_to_ask(model_id: str) -> str:
    """``model_id``, or the light model while that one is known to be overloaded."""
    return BACKUP_MODEL if time.monotonic() < _busy_until.get(model_id, 0) else model_id


def use_backup(model_id: str, code) -> bool:
    """After a failure: is the light model worth asking? Remembers an overload."""
    if model_id == BACKUP_MODEL or code not in _BUSY_CODES:
        return False
    if code != 429:  # a used-up quota belongs to one key, an overload to everyone
        _busy_until[model_id] = time.monotonic() + _BUSY_SECONDS
    return True


def without_key(message, api_key) -> str:
    """Google sometimes repeats the key in its own error text. Take it out."""
    text = str(message)
    key = str(api_key or "").strip()
    if key:
        text = text.replace(key, "[key]")
    return re.sub(r"(api_key:)\S+?(?=['\"\s]|$)", r"\1[key]", text)


def _fetch(request, timeout) -> dict:
    """Send a request and return the JSON object in the reply. Every failure
    becomes a one-line RuntimeError that never contains the key."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as err:
        friendly = without_key(_friendly_http_error(err),
                               request.headers.get(_API_KEY_HEADER.capitalize()))
        error = (QuotaError if err.code == 429 else RuntimeError)(friendly)
        error.code = err.code
        raise error from None
    except (urllib.error.URLError, TimeoutError) as err:
        reason = getattr(err, "reason", err)
        if isinstance(reason, TimeoutError):
            error = RuntimeError("The Gemini request timed out after {}s.".format(timeout))
            error.code = 408
            raise error from None
        raise RuntimeError(
            "Could not reach the Gemini API ({}). Check your internet "
            "connection.".format(reason)
        ) from None
    except (OSError, http.client.HTTPException) as err:
        # The connection dropped half way through the reply.
        raise RuntimeError(
            "The connection to Gemini dropped ({}).".format(type(err).__name__)
        ) from None
    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, AttributeError) as err:
        raise RuntimeError(
            "Gemini returned a reply that was not valid JSON ({}).".format(err)
        ) from None
    if not isinstance(payload, dict):
        raise RuntimeError("Gemini returned an unexpected reply (not a JSON object).")
    return payload


def list_models(api_key, *, timeout=30) -> list:
    """The ids of the models this key can read pages with.

    Also used to check a key: raises a RuntimeError if it is wrong.
    """
    if not is_configured(api_key):
        raise RuntimeError(
            "Online OCR needs a Gemini API key but none was provided. Get a "
            "free key from https://aistudio.google.com/."
        )
    api_key = _clean_key(api_key)
    request = urllib.request.Request(
        _API_BASE,
        method="GET",
        headers={_API_KEY_HEADER: api_key},
    )
    payload = _fetch(request, timeout)
    out = []
    for entry in payload.get("models") or []:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if methods and "generateContent" not in methods:
            continue
        name = str(entry.get("name") or "")
        if name.startswith("models/"):
            name = name[len("models/"):]
        if name:
            out.append(name)
    return out


def best_available_model(available) -> str:
    """The best model of ours that the key has, else a newer Flash model, else the default."""
    avail = set(available or ())
    for m in SUPPORTED_MODELS:
        if m in avail:
            return m
    # None of the names we know: take the newest full Flash model on offer.
    def version(name):
        return [int(n) for n in re.findall(r"\d+", name)[:2]]

    flash = [m for m in avail if re.fullmatch(r"gemini-[\d.]+-flash(-lite)?", m)]
    if flash:
        return max(flash, key=lambda m: (version(m), not m.endswith("lite")))
    return DEFAULT_MODEL


def usable_models(available) -> list:
    """The models to offer in the menu, best first."""
    avail = set(available or ())
    known = [m for m in SUPPORTED_MODELS if m in avail]
    best = best_available_model(avail)
    return known if best in known else [best] + known


def replacement_model(api_key, failed: str):
    """After a "model not found" reply, ask which models the key does have and
    return the best other one, or None."""
    try:
        best = best_available_model(m for m in list_models(api_key) if m != failed)
    except RuntimeError:
        return None
    return best if best != failed else None


def transcribe_jpeg(
    jpeg: bytes,
    *,
    api_key,
    model=None,
    prompt=None,
    timeout=120,
    should_stop=None,
    on_backup=None,
) -> str:
    """Transcribe a page image with Gemini and return its text.

    When the model is overloaded or its limit is reached, the light model is asked
    instead (and ``on_backup`` is called if that one read the page). If it is busy as
    well, waits and tries again.
    ``should_stop`` is polled during those waits so a cancelled job ends quickly.
    Raises ``QuotaError`` when the limit does not clear, or a one-line
    ``RuntimeError`` for anything else.
    """
    if not is_configured(api_key):
        raise RuntimeError(
            "Online OCR needs a Gemini API key but none was provided. Get a "
            "free key from https://aistudio.google.com/."
        )
    api_key = _clean_key(api_key)
    image_b64 = base64.standard_b64encode(jpeg).decode("ascii")
    if len(image_b64) > _MAX_INLINE_B64_BYTES:
        raise RuntimeError("The page image is too large to send to Gemini.")
    body = _build_request_body(
        image_b64, "image/jpeg", prompt if (prompt and prompt.strip()) else DEFAULT_PROMPT)
    data = json.dumps(body).encode("utf-8")
    wanted = _resolve_model(model)
    model_id = model_to_ask(wanted)

    def ask(name):
        text = _extract_text(_fetch(urllib.request.Request(
            _GENERATE_URL.format(model=name), data=data, method="POST",
            headers={"Content-Type": "application/json", _API_KEY_HEADER: api_key},
        ), timeout))
        if name == BACKUP_MODEL != wanted and on_backup is not None:
            on_backup()
        return text

    def check():
        if should_stop is not None and should_stop():
            raise RuntimeError("Cancelled.")

    waits = list(_RETRY_WAITS)
    while True:
        try:
            return ask(model_id)
        except RuntimeError as exc:
            code = getattr(exc, "code", None)
            if code == 404:
                other = replacement_model(api_key, model_id)
                if other is None:
                    raise
                return ask(other)
            if use_backup(model_id, code):
                check()
                model_id = BACKUP_MODEL
                continue
            if not waits or code not in _RETRY_CODES:
                raise
        until = time.monotonic() + waits.pop(0)
        while time.monotonic() < until:
            check()
            time.sleep(0.2)


def transcribe_image_bgr(img_bgr: np.ndarray, *, api_key, **kwargs) -> str:
    """Same as :func:`transcribe_jpeg`, from an OpenCV image."""
    if is_configured(api_key):
        _clean_key(api_key)  # complain about a bad key before doing any work
    return transcribe_jpeg(encode_jpeg(img_bgr), api_key=api_key, **kwargs)
