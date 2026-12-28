"""Optional ONLINE OCR via Google Gemini (handwriting + printed transcription).

This is an OPT-IN, accuracy-first fallback for pages the local engines
(PP-OCR) read poorly. It sends a rendered PAGE IMAGE to Google's
Gemini API and returns a verbatim transcription.

PRIVACY: enabling this uploads page images to Google's servers - the bytes
leave this machine. It is OFF by default and only runs when the caller passes
a Gemini API key. Do not enable it for confidential documents you cannot send
to a third party.

SETUP: get a free API key from https://aistudio.google.com/ (Google AI Studio)
and pass it as ``api_key`` (or wire it to a ``GEMINI_API_KEY`` env var in the
caller). No extra pip dependency is needed: this module talks to the REST API
with the Python standard library only (``urllib.request`` + ``json`` +
``base64``). ``cv2`` is used to JPEG-encode the page image.

Importing this module performs NO network call and has no import-time side
effects.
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

# ---------------------------------------------------------------------------
# Verified Gemini REST contract.
# ---------------------------------------------------------------------------
# Generation endpoint (non-streaming). The canonical reference path is
# /v1beta/{model=models/*}:generateContent; the model name on the wire is
# "models/<id>". {model} below is the BARE model id (e.g. "gemini-2.5-pro").
_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_GENERATE_URL = _API_BASE + "/{model}:generateContent"

# Auth header preferred over the legacy ?key= query param (keeps the key out of
# URLs/logs). Header name is literally "x-goog-api-key".
_API_KEY_HEADER = "x-goog-api-key"

# Vision models, best free one first. Google retires model ids every few months
# (``gemini-2.5-flash``, the previous default, was shut down on 1 Dec 2026 and is
# now silently answered by a Lite model), so nothing here is trusted blindly: the
# list the key can really use is fetched and matched against this order, and an
# unknown newer Flash model is preferred over giving up.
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

# Verbatim-transcription instruction. The online path runs for ANY page that
# needs OCR (handwritten OR printed), so this must NOT exclude printed text -
# it covers both. Still ignores pre-printed page furniture (Date/Page stamps,
# margin rules) which would otherwise leak into the output.
DEFAULT_PROMPT = (
    "Transcribe all text in this image verbatim — both printed and handwritten. "
    "Preserve line breaks and spelling exactly; do not correct, summarize, or "
    "add commentary. Ignore pre-printed page furniture such as 'Date'/'Page' "
    "header labels, margin rules and ruled lines. Output only the transcription."
)

# Inline image payload cap. The TOTAL request (image + prompt, base64-expanded)
# must stay under 20 MB; above that the Files API is required. We guard on the
# base64 string length and surface an actionable error well before the wire.
_MAX_INLINE_B64_BYTES = 20 * 1024 * 1024

# Cap the longest image side sent to Gemini. Gemini internally tiles images
# (~768 px tiles), so a huge 300-DPI render only inflates the upload with no
# accuracy gain - and a multi-MB PNG over a slow connection causes "write
# operation timed out" errors. Downscaling + JPEG keeps requests small and fast.
_MAX_IMAGE_SIDE = 2048
_JPEG_QUALITY = 90


def is_configured(api_key) -> bool:
    """True if a usable (non-empty) Gemini API key has been supplied.

    Does NOT validate the key against the network - it only checks presence,
    so calling it is free and side-effect-free.
    """
    return bool(api_key and str(api_key).strip())


def _clean_key(api_key) -> str:
    """Return the trimmed key, or raise a clean, KEY-FREE RuntimeError.

    A key with an interior newline (pasted wrapped across two lines) or a
    non-ASCII/control character would otherwise make http.client raise a raw
    ValueError - whose message INCLUDES the full key value - or a
    UnicodeEncodeError, neither of which subclasses HTTPError/URLError, so they
    escape the documented "only ever raise a single-line RuntimeError" contract
    and (for the ValueError case) echo the key into the per-page error text that
    jobs.py broadcasts/stores. Validate up front and never put the key in the
    message.
    """
    key = str(api_key).strip()
    if not key.isascii() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in key):
        raise RuntimeError(
            "The Gemini API key contains invalid characters (control or "
            "non-ASCII). Re-copy it from https://aistudio.google.com/."
        )
    return key


def _resolve_model(model) -> str:
    """Return a clean bare model id, defaulting when unset.

    Accepts either a bare id ("gemini-2.5-pro") or the "models/<id>" form and
    normalizes to the bare id used in the URL placeholder.
    """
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
    """Assemble the generateContent request body per the verified contract."""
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
    """Pull the transcription out of a generateContent response.

    Concatenates the ``text`` of every part in ``candidates[0].content.parts``
    (text output can be split across parts). Raises an actionable RuntimeError
    when the response carries no usable text - e.g. a prompt-level block
    (``promptFeedback.blockReason``) or a non-STOP ``finishReason`` such as
    SAFETY / MAX_TOKENS / RECITATION.
    """
    # Prompt blocked before any candidate was produced.
    feedback = payload.get("promptFeedback") if isinstance(payload.get("promptFeedback"), dict) else {}
    block_reason = feedback.get("blockReason")
    candidates = payload.get("candidates") or []
    if not isinstance(candidates, list):
        # A non-list "candidates" (proxy corruption / future API change) would
        # otherwise index/attribute-error below and escape the module's
        # single-line-RuntimeError contract. Degrade to a clean message.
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
    # ``part.get("text", "")`` only defaults when the key is ABSENT; an explicit
    # ``{"text": null}`` would yield None and break the join. Coerce defensively.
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
    """Translate an HTTPError into an actionable RuntimeError.

    Reads the JSON ``error`` body (code/message/status) to surface the API's
    own message and maps the common status codes to plain guidance.
    """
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
        # Body wasn't JSON or couldn't be read; fall back to the status code.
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
    """Validate the key and return available bare model ids (no network on import).

    Calls ``GET /v1beta/models`` and returns the bare ids (``models/`` prefix
    stripped) of models that support ``generateContent``. Doubles as a cheap
    key-validation call for the UI. Raises an actionable RuntimeError on a bad
    key / network failure, mirroring ``transcribe_image_bgr``.
    """
    if not is_configured(api_key):
        raise RuntimeError(
            "Online OCR needs a Gemini API key but none was provided. Get a "
            "free key from https://aistudio.google.com/."
        )
    api_key = _clean_key(api_key)
    request = urllib.request.Request(
        _API_BASE,  # GET https://generativelanguage.googleapis.com/v1beta/models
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
    """Pick the strongest handwriting model we support that the key can access.

    Falls back to :data:`DEFAULT_MODEL` if none of ``available`` is recognized.
    """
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
