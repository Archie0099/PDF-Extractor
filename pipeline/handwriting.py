"""Optional offline reader for handwriting (TrOCR).

The normal reader is made for print. On two pages of real cursive it got 82% of the
characters and 56% of the words right, this model 84% and 79%. Gemini is better still.

It needs about 1 GB of extra packages and a large download, and takes a minute or more a
page, so it is only offered if ``requirements-handwriting.txt`` is installed. It reads one
line at a time. Finding the lines is left to the normal reader.
"""

import os
import threading

import cv2

# ``processor`` says where the image processor and the tokenizer come from: "bundled" with the
# model, or ("manual", image processor, tokenizer) from two other places. ``experimental``
# marks models that were never measured here.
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
        # The only one trained on Hindi that could be found. Only its weights are published, so
        # the rest comes from the models it was built on.
        "id": "sabaridsnfuji/Hindi_Offline_Handwritten_OCR",
        "processor": ("manual",
                      "google/vit-base-patch16-224-in21k",
                      "surajp/RoBERTa-hindi-guj-san"),
        "max_new_tokens": 64,  # trained on lines of up to 64 characters
        "experimental": True,
    },
    "ne": {
        # Nepali, in the same script. Reads many Hindi letters too.
        "id": "aayushpuri01/TrOCR-Devanagari",
        "processor": "bundled",
        "max_new_tokens": 64,
        "experimental": True,
    },
}

# For languages without a model of their own
_DEFAULT_KEY = "en"


def _resolve_key(lang: str, large: bool) -> str:
    """Which model reads ``lang``. There is a large one only for English."""
    lang = (lang or "en").strip().lower()
    if lang in ("en", "english"):
        return "en_large" if large else "en"
    if lang in ("hi", "hin", "hindi", "mr", "marathi", "sa"):
        return "hi"
    if lang in ("ne", "nep", "nepali", "devanagari"):
        return "ne"
    return _DEFAULT_KEY


def is_available() -> bool:
    """Are the extra packages installed?

    Only looks for them. Importing torch to find out took seconds and a few hundred megabytes
    each time the page was opened.
    """
    from importlib.util import find_spec

    try:
        return find_spec("torch") is not None and find_spec("transformers") is not None
    except Exception:
        return False


class HandwritingEngine:
    """One model, loaded when it is first needed. Comes from :func:`get_engine`."""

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

        # The name differs between versions of transformers.
        try:
            from transformers import AutoImageProcessor as _FeatLoader
        except Exception:
            from transformers import AutoFeatureExtractor as _FeatLoader

        feature_extractor = _FeatLoader.from_pretrained(feat_repo)
        tokenizer = AutoTokenizer.from_pretrained(tok_repo)
        # So does the name of this argument.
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
                # Missing packages do not turn up by themselves, so remember the failure.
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
                # A dropped connection or a full disk. That can pass, so leave _loaded as it is: the
                # next page tries again, and the download goes on where it stopped.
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


# One engine for each model, shared by all pages
_engines: dict = {}
_engines_lock = threading.Lock()


def get_engine(lang: str = "en", large: bool = False) -> "HandwritingEngine":
    """The engine for a language."""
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
