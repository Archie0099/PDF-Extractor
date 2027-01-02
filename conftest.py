"""Shared by all tests: a small PDF and the app itself. Nothing goes online."""

import os
import sys

import pytest

# So that the tests can be started from any folder.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _born_digital_pdf(text_lines=None) -> bytes:
    """A typed PDF with one page."""
    import pymupdf as fitz

    lines = text_lines or [
        "Hello world from the text layer of this document.",
        "Second line with plenty of alphanumeric content xyz 123.",
    ]
    doc = fitz.open()
    page = doc.new_page()
    y = 100
    for ln in lines:
        page.insert_text((72, y), ln, fontsize=16)
        y += 28
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def born_digital_pdf():
    return _born_digital_pdf()


@pytest.fixture(scope="session")
def client():
    """The app, started once for all tests."""
    from fastapi.testclient import TestClient
    import app as appmod

    with TestClient(appmod.app) as c:
        yield c
