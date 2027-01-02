"""Turn whatever the user dropped into a clean, unlocked PDF.

Accepts PDFs (including damaged and password-protected ones) and photos or
scans saved as images. Runs on the PDF worker thread.
"""

import io

import pymupdf as fitz  # type: ignore

# Damaged files are handled here; MuPDF's running commentary on them would only
# fill the window the user keeps open.
fitz.TOOLS.mupdf_display_errors(False)

# Longest side kept from a photo. Beyond this, extra pixels only cost memory.
_MAX_PHOTO_SIDE = 4500
_A4_LONG = 842.0


class PasswordNeeded(ValueError):
    """The PDF is locked. ``wrong`` is True if a password was given and failed."""

    def __init__(self, wrong: bool = False) -> None:
        super().__init__(
            "That password did not open the PDF. Try again." if wrong else
            "encrypted: this PDF is password-protected. Enter its password to open it.")
        self.wrong = wrong


def _looks_like_image(data: bytes) -> bool:
    head = data[:16]
    return (head.startswith((b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"BM", b"GIF8"))
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
            or head[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftyphevc",
                              b"ftypmsf1", b"ftypavif"))


def _to_plain(img):
    """An 8-bit grey or RGB picture on paper-coloured background."""
    import numpy as np
    from PIL import Image

    if img.mode.startswith("I") or img.mode == "F":
        # 16-bit scans. PIL's own conversion cuts everything above 255 to white,
        # which turned a whole scan into a blank page.
        a = np.asarray(img, dtype=np.float32)
        lo, hi = float(a.min()), float(a.max())
        if hi <= 255 and lo >= 0:
            lo, hi = 0.0, 255.0
        elif img.mode.startswith("I;16") or hi > 1.0:
            lo = min(lo, hi - 1.0)
        scaled = (a - lo) / max(hi - lo, 1e-6) * 255.0
        return Image.fromarray(scaled.clip(0, 255).astype(np.uint8), "L")
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        img = img.convert("RGBA")
        rgb, alpha = np.asarray(img.convert("RGB")), np.asarray(img.getchannel("A"))
        ink = rgb[alpha > 128]
        # Put light writing on dark paper, or it would vanish.
        light = len(ink) and float(ink.mean()) > 170 and float((alpha > 128).mean()) < 0.6
        paper = Image.new("RGB", img.size, (30, 30, 30) if light else (255, 255, 255))
        paper.paste(img, mask=img.getchannel("A"))
        return paper
    return img.convert("L" if img.mode in ("1", "L") else "RGB")


def _image_to_pdf(data: bytes) -> bytes:
    """One page per picture (TIFF files can hold several)."""
    from PIL import Image, ImageOps, ImageSequence

    try:
        import pillow_heif  # iPhone photos
        pillow_heif.register_heif_opener()
    except Exception:
        pass

    doc = fitz.open()
    try:
        with Image.open(io.BytesIO(data)) as src:
            first_only = getattr(src, "format", "") in ("GIF", "WEBP", "PNG")
            for frame in ImageSequence.Iterator(src):
                img = ImageOps.exif_transpose(frame)
                dpi = frame.info.get("dpi") or (0, 0)
                img = _to_plain(img)
                try:
                    res = float(dpi[0])
                except Exception:
                    res = 0.0
                w, h = img.size
                longest = max(w, h)
                shape = longest / max(1, min(w, h))
                points = longest / res * 72 if res >= 90 else 0
                if not 100 <= points <= 1700:   # no believable physical size
                    points = _A4_LONG
                if shape > 2.2:   # a scrolling screenshot: keep its print A4-sized
                    points = _A4_LONG / 1.414 * shape
                    points = min(points, 14000)
                keep = _MAX_PHOTO_SIDE if shape <= 2.2 else 14000
                if longest > keep:
                    img.thumbnail((keep, keep), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=93)
                page = doc.new_page(width=points * w / longest, height=points * h / longest)
                page.insert_image(page.rect, stream=buf.getvalue())
                if first_only:
                    break
        if doc.page_count == 0:
            raise ValueError("corrupt: the picture has no frames")
        return doc.tobytes(deflate=True)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("corrupt: this picture could not be opened ({})".format(exc)) from exc
    finally:
        doc.close()


def _repair(data: bytes, password: str = ""):
    """Rebuild a damaged PDF. Returns clean bytes, or None."""
    try:
        import pikepdf

        out = io.BytesIO()
        with pikepdf.open(io.BytesIO(data), password=password) as pdf:
            pdf.save(out)
        return out.getvalue()
    except Exception:
        return None


def prepare(data: bytes, password: str = ""):
    """Return ``(pdf_bytes, page_count)``.

    Raises ``PasswordNeeded``, or ``ValueError`` with a message that starts with
    ``corrupt`` when the file cannot be read.
    """
    if not data:
        raise ValueError("corrupt: the file is empty")
    if _looks_like_image(data):
        data = _image_to_pdf(data)
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        fixed = _repair(data, password)
        if fixed is None:
            raise ValueError("corrupt: {}".format(exc)) from exc
        data = fixed
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc2:
            raise ValueError("corrupt: {}".format(exc2)) from exc2
    try:
        if not doc.is_pdf:  # a web page or a Word file by the name of .pdf is opened as what it is
            raise ValueError("corrupt: not a PDF")
        if doc.needs_pass:
            if not password:
                raise PasswordNeeded()
            if not doc.authenticate(password):
                raise PasswordNeeded(wrong=True)
            # Keep an unlocked copy in memory so nothing later needs the password.
            data = doc.tobytes(encryption=fitz.PDF_ENCRYPT_NONE)
        try:
            pages = doc.page_count
        except Exception as exc:
            raise ValueError("corrupt: {}".format(exc)) from exc
        if pages <= 0:
            raise ValueError("corrupt: the PDF has no pages")
        return data, pages
    finally:
        doc.close()
