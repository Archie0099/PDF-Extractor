"""Tests for pipeline.handwriting engine load/error semantics.

Regression: a TRANSIENT model-load failure (network drop / partial HF download)
must NOT permanently poison the engine - the next request should retry. Only a
deterministic missing-deps failure should be cached. Also: a malformed detection
box must be skipped, not crash the whole page.
"""

import sys
import types

import numpy as np
import pytest

from pipeline.handwriting import HandwritingEngine


@pytest.fixture(autouse=True)
def _pretend_the_optional_packages_exist(monkeypatch):
    """These tests are about error handling, not the model, so they must also run
    where torch and transformers are not installed."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        torch = types.ModuleType("torch")
        torch.set_num_threads = lambda n: None
        transformers = types.ModuleType("transformers")
        transformers.VisionEncoderDecoderModel = object
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_transient_failure_is_not_cached(monkeypatch):
    eng = HandwritingEngine("en")
    calls = {"n": 0}

    def flaky_processor():
        calls["n"] += 1
        raise RuntimeError("simulated transient HF download drop")

    monkeypatch.setattr(eng, "_build_processor", flaky_processor)

    # First call fails...
    with pytest.raises(RuntimeError):
        eng._ensure()
    assert eng._loaded is False, "transient failure must NOT poison the engine"

    # ...and the SECOND call retries (does not short-circuit on a cached error).
    with pytest.raises(RuntimeError):
        eng._ensure()
    assert calls["n"] == 2, "engine should retry the load after a transient failure"


def test_missing_deps_failure_is_cached(monkeypatch):
    eng = HandwritingEngine("en")
    calls = {"n": 0}

    def missing_dep():
        calls["n"] += 1
        raise ImportError("No module named 'transformers'")

    monkeypatch.setattr(eng, "_build_processor", missing_dep)

    with pytest.raises(RuntimeError):
        eng._ensure()
    assert eng._loaded is True, "deterministic missing-deps failure should be cached"

    # Second call short-circuits on the cached error (no retry).
    with pytest.raises(RuntimeError):
        eng._ensure()
    assert calls["n"] == 1, "missing-deps failure must not be retried every call"


def test_one_unreadable_line_does_not_cost_the_page(monkeypatch):
    eng = HandwritingEngine("en")
    monkeypatch.setattr(eng, "_ensure", lambda: None)

    def read(crop):
        if crop.shape[0] == 7:
            raise RuntimeError("odd crop")
        return " words "

    monkeypatch.setattr(eng, "_recognize", read)
    good, odd = np.zeros((20, 80, 3), np.uint8), np.zeros((7, 80, 3), np.uint8)
    assert eng.read_crops([good, odd, good]) == ["words", "", "words"]


def test_handwriting_lines_keep_their_place_and_order(monkeypatch):
    import cv2
    import fitz

    from pipeline import handwriting
    from pipeline.extractor import extract_page

    img = np.full((1000, 800, 3), 255, np.uint8)
    for i in range(3):
        cv2.putText(img, "handwritten line", (60, 200 + 200 * i), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, (0, 0, 0), 3)
    ok, png = cv2.imencode(".png", img)
    page = fitz.open().new_page(width=400, height=500)
    page.insert_image(page.rect, stream=png.tobytes())

    class Fake:
        def read_crops(self, crops):
            return ["line {}".format(i) for i in range(len(crops))]

    monkeypatch.setattr(handwriting, "get_engine", lambda lang="en": Fake())
    result = extract_page(page, handwriting=True)
    assert result["source"] == "handwriting" and result["confidence"] is None
    tops = [ln["box"][1] for ln in result["lines"] if ln["text"]]
    assert len(tops) == 3 and tops == sorted(tops)
