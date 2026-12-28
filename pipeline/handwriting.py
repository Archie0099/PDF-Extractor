"""Optional offline handwriting reader (TrOCR, through HuggingFace transformers).

The normal reader is made for print. On two real pages of cursive it got 82% of
the characters right but only 56% of the words; this model got 72% and 73%. So it
gives more readable notes and is less faithful letter by letter. Gemini is far
better than either.

It is heavy: about 1 GB of extra packages, a model download of a few hundred MB,
and one to several minutes a page. It is only offered when the packages from
``requirements-handwriting.txt`` are installed. Finding the lines, turning the
page and layout are done by the normal engine; this module only reads line images.
"""

import os
import threading

import cv2

# ----------------------------------------------------------------------------
# Model registry. Each entry describes one recogniser.
#
#  id        : HuggingFace repo for the VisionEncoderDecoderModel weights.
#  processor : how to build the TrOCRProcessor:
#                "bundled"  -> TrOCRProcessor.from_pretrained(id)  (id ships the
#                              preprocessor_config + tokenizer)
#                ("manual", feat_repo, tok_repo) -> build from a ViT feature
#                              extractor repo + a decoder tokenizer repo, because
#                              the weights repo ships ONLY config + safetensors.
#  max_new_tokens : decode cap (the Hindi model is trained for <=64 chars/crop).
#  experimental   : True for models whose quality on this task is unvalidated.
# ----------------------------------------------------------------------------
_MODELS = {
    "en": {
        "id": "microsoft/trocr-base-handwritten",
        "processor": "bundled",
        "max_new_tokens": 96,
        "experimental": False,
    },
    "en_large": {
        "id": "microsoft/trocr-large-handwritten",
        "processor": "bundled",
        "max_new_tokens": 96,
        "experimental": False,
    },
    "hi": {
        # Only genuinely Hindi-trained option found. Repo ships weights only, so
        # the processor must be assembled from the encoder + decoder base repos.
        # Quality is modest and UNVALIDATED here - treat as experimental.
        "id": "sabaridsnfuji/Hindi_Offline_Handwritten_OCR",
        "processor": ("manual",
                      "google/vit-base-patch16-224-in21k",
                      "surajp/RoBERTa-hindi-guj-san"),
        "max_new_tokens": 64,  # model is trained for <=64 chars per crop
        "experimental": True,
    },
    "ne": {
        # Nepali Devanagari; bundled processor, clean drop-in. Usable as a
        # generic Devanagari fallback (reads many Hindi glyphs, Nepali-biased).
        "id": "aayushpuri01/TrOCR-Devanagari",
        "processor": "bundled",
        "max_new_tokens": 64,
        "experimental": True,
    },
}

# Default fallback when a requested language has no handwriting model.
_DEFAULT_KEY = "en"


def _resolve_key(lang: str, large: bool) -> str:
    """Map a (lang, large) request to a registry key, falling back to English.

    Devanagari-family languages share script; 'hi'/'ne'/'devanagari' all route
    to a Devanagari model. 'large' currently only applies to English (no large
    Devanagari model exists), so it is ignored for non-English.
    """
    lang = (lang or "en").strip().lower()
    if lang in ("en", "english"):
        return "en_large" if large else "en"
    if lang in ("hi", "hin", "hindi", "mr", "marathi", "sa"):
        return "hi"
    if lang in ("ne", "nep", "nepali", "devanagari"):
        return "ne"
    return _DEFAULT_KEY


def is_available() -> bool:
    """True if the optional handwriting packages are installed.

    Only looks for them. Importing torch just to answer this cost several seconds
    and a few hundred megabytes every time the page was opened.
    """
    from importlib.util import find_spec

    try:
        return find_spec("torch") is not None and find_spec("transformers") is not None
    except Exception:
        return False


class HandwritingEngine:
    """Lazy-loaded TrOCR-family wrapper for ONE registry entry.

    Thread-safe; one model instance reused. Construct via the module-level
    ``get_engine(lang, large)`` factory so identical models are shared.
    """

    def __init__(self, key: str = _DEFAULT_KEY) -> None:
        self._key = key if key in _MODELS else _DEFAULT_KEY
        self._cfg = _MODELS[self._key]
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._loaded = False
        self._error = None

    @property
    def model_id(self) -> str:
        return self._cfg["id"]

    @property
    def experimental(self) -> bool:
        return bool(self._cfg.get("experimental"))

    def _build_processor(self):
        from transformers import TrOCRProcessor

        proc = self._cfg["processor"]
        if proc == "bundled":
            return TrOCRProcessor.from_pretrained(self._cfg["id"])
        # ("manual", feature_extractor_repo, tokenizer_repo)
        _, feat_repo, tok_repo = proc
        from transformers import AutoTokenizer

        # AutoImageProcessor is the modern name; in transformers 4.40.2
        # AutoFeatureExtractor still resolves it fine as a fallback.
        try:
            from transformers import AutoImageProcessor as _FeatLoader
        except Exception:  # very old fallback
            from transformers import AutoFeatureExtractor as _FeatLoader

        feature_extractor = _FeatLoader.from_pretrained(feat_repo)
        tokenizer = AutoTokenizer.from_pretrained(tok_repo)
        # TrOCRProcessor accepts an image processor as `image_processor=`; older
        # transformers used `feature_extractor=`. 4.40.2 accepts both kwargs.
        try:
            return TrOCRProcessor(image_processor=feature_extractor,
                                  tokenizer=tokenizer)
        except TypeError:
            return TrOCRProcessor(feature_extractor=feature_extractor,
                                  tokenizer=tokenizer)

    def _ensure(self) -> None:
        if self._loaded:
            if self._error:
                raise RuntimeError(self._error)
            return
        with self._lock:
            if self._loaded:
                if self._error:
                    raise RuntimeError(self._error)
                return
            try:
                import torch
                from transformers import VisionEncoderDecoderModel

                torch.set_num_threads(max(1, os.cpu_count() or 1))
                self._processor = self._build_processor()
                self._model = VisionEncoderDecoderModel.from_pretrained(
                    self._cfg["id"]
                )
                self._model.eval()
                self._loaded = True
            except (ImportError, ModuleNotFoundError) as exc:
                # Missing deps are DETERMINISTIC - they won't fix themselves at
                # runtime, so cache the failure permanently (fail fast).
                self._error = (
                    "Handwriting model '{}' unavailable ({}). Enable it with: "
                    "pip install transformers torch  (first use downloads the "
                    "model, a few hundred MB; non-English models also fetch a "
                    "tokenizer/feature-extractor repo).".format(
                        self._cfg["id"], exc
                    )
                )
                self._loaded = True
                raise RuntimeError(self._error)
            except Exception as exc:
                # TRANSIENT failure (network drop / partial HF download / HF
                # outage / disk full). Do NOT poison the engine: leave _loaded
                # False so the next request retries from_pretrained (which can
                # resume the partial download). Otherwise the engine would be
                # dead for the whole process until a server restart.
                raise RuntimeError(
                    "Handwriting model '{}' could not be loaded ({}). This is "
                    "often a transient network/download issue — try again; a "
                    "later request will retry the download.".format(
                        self._cfg["id"], exc
                    )
                ) from exc

    def _recognize(self, crop_bgr) -> str:
        import torch
        from PIL import Image

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pixel_values = self._processor(
            images=pil, return_tensors="pt"
        ).pixel_values
        with torch.no_grad():
            generated = self._model.generate(
                pixel_values, max_new_tokens=self._cfg["max_new_tokens"]
            )
        return self._processor.batch_decode(
            generated, skip_special_tokens=True
        )[0]

    def read_crops(self, crops: list) -> list:
        """The text of each line image, in order ("" where nothing was read)."""
        self._ensure()
        out = []
        for crop in crops:
            try:
                out.append(self._recognize(crop).strip() if crop.size else "")
            except Exception:  # one odd line must not cost the page
                out.append("")
        return out


# ----------------------------------------------------------------------------
# Factory: one cached engine per registry key (so 'en', 'en_large' and a
# Devanagari model can coexist without reloading). Thread-safe.
# ----------------------------------------------------------------------------
_engines: dict = {}
_engines_lock = threading.Lock()


def get_engine(lang: str = "en", large: bool = False) -> "HandwritingEngine":
    """Return a cached handwriting engine for the requested (lang, large)."""
    key = _resolve_key(lang, large)
    eng = _engines.get(key)
    if eng is not None:
        return eng
    with _engines_lock:
        eng = _engines.get(key)
        if eng is None:
            eng = HandwritingEngine(key)
            _engines[key] = eng
        return eng
