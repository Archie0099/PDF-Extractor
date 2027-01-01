"""PDF Extractor - the web server.

    python -m uvicorn app:app --port 8000

then open http://127.0.0.1:8000. Everything runs on this computer. The only
thing that can leave it is a page sent to Google Gemini, and only when the user
switches that on.
"""

import asyncio
import io
import json
import os
import re
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pipeline import export, searchable
from pipeline.intake import PasswordNeeded
from pipeline.jobs import JOB_TTL_SECONDS, WORKER, manager
from pipeline.ocr_engine import DEFAULT_LANG, LANGUAGES, engine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

# Larger uploads are refused before they are read into memory.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

# On the public demo, strangers' files go soon after their page is closed, even if
# nobody else comes by. The page says so: change both together.
PUBLIC_TTL_SECONDS = 30 * 60
SWEEP_SECONDS = 60

# asyncio only keeps weak references to tasks; hold them until they finish.
_BG_TASKS: set = set()


def _spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    return task


def _parse_bool(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes", "on")


@asynccontextmanager
async def _lifespan(_app):
    async def warm() -> None:
        # Best effort: a failure here must never stop the server, since typed
        # PDFs and Gemini need no local model. It is tried again on first use.
        try:
            await asyncio.get_running_loop().run_in_executor(WORKER, engine.warmup)
        except Exception:
            pass

    async def sweep() -> None:
        while True:
            await asyncio.sleep(SWEEP_SECONDS)
            manager.sweep()

    _spawn(warm())
    if not os.environ.get("SPACE_ID"):
        yield
        return
    manager.ttl = PUBLIC_TTL_SECONDS
    sweeper = _spawn(sweep())
    try:
        yield
    finally:
        sweeper.cancel()
        manager.ttl = JOB_TTL_SECONDS


app = FastAPI(title="Local PDF Extractor", lifespan=_lifespan)


class _Assets(StaticFiles):
    """Static files the browser must check for changes, so an update shows up on
    a normal refresh."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", _Assets(directory=str(STATIC_DIR)), name="static")


class _BodyLimit:
    """Refuse oversized request bodies, whether or not the sender admits the size."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        refusal = JSONResponse(
            {"detail": "This file is over the {} MB limit.".format(
                MAX_UPLOAD_BYTES // (1024 * 1024))}, status_code=413)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            return await refusal(scope, receive, send)
        seen = 0
        over = started = False

        async def counted():
            nonlocal seen, over
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_UPLOAD_BYTES:
                over = True
                raise ValueError("request body too large")
            return message

        async def guarded(message):
            nonlocal started
            if over and not started:
                return  # our own reply is sent instead
            started = True
            await send(message)

        try:
            await self.app(scope, counted, guarded)
        except ValueError:
            if not over:
                raise
        if over and not started:
            await refusal(scope, receive, send)


app.add_middleware(_BodyLimit)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


def _page(job, number: int):
    if number < 1 or number > job.total_pages:
        raise HTTPException(status_code=404, detail="page not found")
    return job.pages[number - 1]


def _demo_key() -> str:
    return os.environ.get("DEMO_GEMINI_KEY", "").strip()


def _in_worker(fn, *args):
    """Run on the PDF thread, ahead of queued page reading."""
    return asyncio.get_running_loop().run_in_executor(WORKER.urgent, fn, *args)


def _in_pool(fn, *args):
    return asyncio.get_running_loop().run_in_executor(None, fn, *args)


# ---------------------------------------------------------------------------
# Page and capabilities
# ---------------------------------------------------------------------------
@app.get("/")
async def index():
    page = INDEX_HTML.read_text(encoding="utf-8")
    if os.environ.get("SPACE_ID"):  # set by Hugging Face: this is the public demo
        page = page.replace("<html ", "<html data-hosted ", 1)
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})


@app.get("/api/capabilities")
async def capabilities():
    """What this installation can do, so the page only offers what works."""
    from pipeline.handwriting import is_available

    return {
        "handwriting": bool(is_available()),
        # A shared Gemini key is provided by the host (the public demo).
        "online_demo": bool(_demo_key()),
        "knowledge_graph": True,
        "languages": [{"code": c, "label": label, "download": script is not None}
                      for c, (label, script) in LANGUAGES.items()],
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
_NO_HANDWRITING = ("The offline handwriting model is not installed. See "
                   "requirements-handwriting.txt.")


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    mode: str = Form("max"),
    lang: str = Form(DEFAULT_LANG),
    handwriting: str = Form("false"),
    online: str = Form("false"),
    online_key: str = Form(""),
    online_model: str = Form(""),
    force_ocr: str = Form("false"),
    remove_headers: str = Form("true"),
    password: str = Form(""),
    client: str = Form(""),
):
    """Take a PDF or picture, create a job and start reading it."""
    if mode not in ("max", "fast"):
        raise HTTPException(status_code=400, detail="mode must be 'max' or 'fast'")
    if lang not in LANGUAGES:
        raise HTTPException(status_code=400, detail="Unknown language: {}".format(lang[:20]))
    use_online = _parse_bool(online)
    key = online_key.strip() or (_demo_key() if use_online else "")
    if use_online and not key:
        raise HTTPException(status_code=400, detail=(
            "Online OCR needs a Gemini API key. Enter your free key from "
            "aistudio.google.com, or turn Online OCR off."))

    use_handwriting = _parse_bool(handwriting)
    if use_handwriting:
        from pipeline.handwriting import is_available
        if not is_available():
            raise HTTPException(status_code=400, detail=_NO_HANDWRITING)

    data = await file.read()
    try:
        job = await _in_worker(lambda: manager.create_job(
            file.filename or "document.pdf", data, password=password,
            mode=mode, lang=lang, handwriting=use_handwriting, online=use_online,
            online_key=key, online_model=online_model.strip(),
            force_ocr=_parse_bool(force_ocr),
            remove_headers=_parse_bool(remove_headers), client=client[:64]))
    except PasswordNeeded as exc:
        return JSONResponse({"detail": str(exc),
                             "code": "password_wrong" if exc.wrong else "password_needed"},
                            status_code=400)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _spawn(manager.run(job))
    return {"job_id": job.job_id, "filename": job.filename,
            "total_pages": job.total_pages, "status": job.status}


@app.post("/api/online/validate")
async def online_validate(api_key: str = Form(...)):
    """Check a Gemini key and list the models it can use. The key is not kept."""
    from pipeline import online_ocr

    def check():
        available = online_ocr.list_models(api_key)
        return {"ok": True, "supported": online_ocr.usable_models(available),
                "recommended": online_ocr.best_available_model(available)}

    try:
        return await _in_pool(check)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=502, detail="Online key check failed unexpectedly.")


# ---------------------------------------------------------------------------
# Live updates
# ---------------------------------------------------------------------------
def _sse(events):
    async def body():
        async for event in events:
            yield ": keep-alive\n\n" if event is None else "data: {}\n\n".format(json.dumps(event))

    return StreamingResponse(body(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/stream")
async def stream_client(client: str = Query(..., min_length=8, max_length=64),
                        have: str = Query("", max_length=8000)):
    """One stream for every file of a browser tab. ``have`` is a comma-separated
    list of ``job_id:rev`` the tab already holds."""
    known = {}
    for item in have.split(","):
        job_id, _, rev = item.partition(":")
        if rev.isdigit():
            known[job_id] = int(rev)
    return _sse(manager.client_events(client, known))


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    return _job(job_id).to_dict()


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    """Updates for one job, ending when it does. Handy for scripts."""
    _job(job_id)
    return _sse(manager.events(job_id))


# ---------------------------------------------------------------------------
# Working with a job
# ---------------------------------------------------------------------------
@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    _job(job_id)
    manager.cancel(job_id)
    return {"status": "cancelling"}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Forget a job and free its memory. Safe to repeat."""
    manager.delete(job_id)
    return {"status": "deleted"}


@app.put("/api/jobs/{job_id}/pages/{n}")
async def edit_page(job_id: str, n: int, payload: dict = Body(...)):
    """Save the user's corrected text, so every export and the graph use it."""
    job = _job(job_id)
    page = _page(job, n)
    text, was = payload.get("text"), payload.get("was")
    if not isinstance(text, str) or len(text) > 2_000_000 or not isinstance(was, (str, type(None))):
        raise HTTPException(status_code=400, detail="text must be a string")
    if page.status == "pending" or page.busy:
        raise HTTPException(status_code=409, detail="This page is still being read.")
    try:
        return manager.edit_page(job, n, text, was).to_dict()
    except LookupError:
        raise HTTPException(status_code=409, detail=(
            "This page was changed somewhere else while you were editing. Copy your text, "
            "press Cancel, and open the editor again."))


@app.post("/api/jobs/{job_id}/pages/{n}/check")
async def check_line(job_id: str, n: int, payload: dict = Body(...)):
    """Confirm or correct one doubtful line: ``{"line", "was", "text"}``. For a table row
    ``cells`` may give the entry of each column instead."""
    job = _job(job_id)
    page = _page(job, n)
    line, was, text = payload.get("line"), payload.get("was"), payload.get("text")
    cells = payload.get("cells")
    if not isinstance(line, int) or not isinstance(was, str) or not isinstance(text, str) \
            or len(text) > 20_000:
        raise HTTPException(status_code=400, detail="line, was and text are required")
    if cells is not None and not (isinstance(cells, list) and all(isinstance(c, str) for c in cells)
                                  and sum(map(len, cells)) <= 20_000):
        raise HTTPException(status_code=400, detail="cells must be a list of texts")
    if page.busy:
        raise HTTPException(status_code=409, detail="This page is being read again.")
    try:
        return manager.check_line(job, n, line, was, text, cells).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/jobs/{job_id}/pages/{n}/redo")
async def redo_page(
    job_id: str,
    n: int,
    method: str = Form("ocr"),
    lang: str = Form(""),
    online_key: str = Form(""),
    online_model: str = Form(""),
):
    """Read one page again: ``auto`` (as at first), ``ocr`` (from its image),
    ``online`` (Gemini) or ``handwriting``."""
    job = _job(job_id)
    page = _page(job, n)
    if page.busy or job.status not in ("done", "cancelled", "error"):
        raise HTTPException(status_code=409, detail="This page is still being read.")
    if lang and lang not in LANGUAGES:
        raise HTTPException(status_code=400, detail="Unknown language: {}".format(lang[:20]))
    how = {
        "auto": {},
        "ocr": {"online": False, "handwriting": False, "force_ocr": True},
        "online": {"online": True, "handwriting": False, "force_ocr": True},
        "handwriting": {"online": False, "handwriting": True, "force_ocr": True},
    }.get(method)
    if how is None:
        raise HTTPException(status_code=400, detail="Unknown method")
    if method == "online":
        key = online_key.strip() or job.online_key or _demo_key()
        if not key:
            raise HTTPException(status_code=400, detail=(
                "Reading with Gemini needs a free API key from aistudio.google.com. "
                "Add it under Settings, Handwriting."))
        how.update(online_key=key, online_model=online_model.strip(), strict=True)
    if method == "handwriting":
        from pipeline.handwriting import is_available
        if not is_available():
            raise HTTPException(status_code=400, detail=_NO_HANDWRITING)
    if lang:
        how["lang"] = lang
    try:
        # Finish even if the browser goes away, so the page is never left "busy".
        await asyncio.shield(_spawn(manager.redo_page(job, n, **how)))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc) or "Could not read this page.")
    return page.to_dict()


@app.post("/api/jobs/{job_id}/headers")
async def set_headers(job_id: str, remove: str = Form(...)):
    """Hide or show repeating headers and footers of a finished document."""
    job = _job(job_id)
    if job.status not in _FINISHED:
        raise HTTPException(status_code=409, detail="This file is still being read.")
    manager.set_headers(job, _parse_bool(remove))
    return {"remove_headers": job.remove_headers,
            "hidden": sum(p.hidden for p in job.pages)}


_FINISHED = ("done", "cancelled", "error")


@app.get("/api/jobs/{job_id}/pages/{n}/image")
async def page_image(job_id: str, n: int, dpi: int = 150, box: str = ""):
    """A page as PNG, or part of it with ``box=x0,y0,x1,y1`` (page fractions)."""
    _page(_job(job_id), n)
    dpi = max(36, min(600, dpi))
    area = None
    if box:
        try:
            area = [min(1.0, max(0.0, float(v))) for v in box.split(",")]
        except ValueError:
            area = []
        if len(area) != 4 or not (area[0] < area[2] and area[1] < area[3]):
            raise HTTPException(status_code=400, detail="box must be x0,y0,x1,y1")
    try:
        png = await _in_worker(manager.render_page_png, job_id, n, dpi, area)
    except Exception:
        raise HTTPException(status_code=404, detail="could not render page")
    return Response(png, media_type="image/png",
                    headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_FORMATS = {
    "txt": (export.to_txt, "text/plain; charset=utf-8"),
    "md": (export.to_md, "text/markdown; charset=utf-8"),
    "json": (export.to_json, "application/json"),
    "docx": (export.build_docx, _DOCX),
    "xlsx": (export.build_xlsx, _XLSX),
}


def _page_ranges(numbers) -> str:
    """[2, 3, 4, 9] -> "pages 2-4, 9"."""
    runs = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    if not runs:
        return ""
    return ("pages " if len(numbers) > 1 else "page ") + ", ".join(
        str(a) if a == b else "{}-{}".format(a, b) for a, b in runs)


def _document(job) -> dict:
    """A plain copy of a job, safe to hand to another thread."""
    pages, missing = [], []
    for p in job.pages:
        if p.status == "pending" and job.status in _FINISHED:
            missing.append(p.page)  # stopped before this page was reached
            continue
        pages.append({
            "page": p.page, "status": p.status, "source": p.source,
            "confidence": p.confidence, "error": p.error, "note": p.note,
            "edited": p.edited, "text": p.text,
            "lines": [{k: ln.get(k) for k in ("text", "confidence", "cells", "table")}
                      for ln in p.lines or []],
        })
    return {"filename": job.filename, "status": job.status,
            "total_pages": job.total_pages, "lang": job.lang,
            "unread": _page_ranges(missing), "pages": pages}


def _stem(name: str) -> str:
    stem = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", name or "")
    stem = re.sub(r'[\x00-\x1f\\/:*?"<>|]+', " ", stem).strip(" .")
    return stem[:120] or "document"


def _download(data: bytes, name: str, media_type: str, extra=None) -> Response:
    plain = name.encode("ascii", "ignore").decode().replace('"', "") or "download"
    return Response(data, media_type=media_type, headers={
        **(extra or {}),
        "Content-Disposition": "attachment; filename=\"{}\"; filename*=UTF-8''{}".format(
            plain, quote(name))})


async def _searchable_pdf(job) -> bytes:
    pages, replaced = {}, []
    for p in job.pages:
        if p.status != "done" or p.source in (None, "text", "blank"):
            continue
        # Text another program stored in a scan cannot be corrected in place. Once the
        # user has changed something, the page becomes its own picture with new text.
        anew = p.replaced or (p.over_scan and p.edited)
        lines = []
        # Hidden header lines are still printed on the page, so they stay findable.
        for ln in p.raw_lines or []:
            if ln.get("parts"):
                lines += [(t, q) for t, q, own in ln["parts"] if anew or not own]
            elif ln["text"].strip() and (anew or p.source in ("online", "typed") or ln.get("added")):
                lines.append((ln["text"], None))
        pages[p.page] = lines
        if anew:
            replaced.append(p.page)
    pictures = await _in_worker(manager.page_pictures, job, replaced) if replaced else {}
    try:
        return await _in_pool(searchable.build, job.pdf_bytes, pages, pictures)
    except Exception:
        # Some damaged files can be read by one PDF library and not the other.
        clean = await _in_worker(manager.resaved, job)
        return await _in_pool(searchable.build, clean, pages, pictures)


@app.post("/api/export")
async def export_jobs(payload: dict = Body(...)):
    """Download jobs as ``txt``, ``md``, ``json``, ``docx``, ``xlsx`` or
    ``pdf`` (searchable). Body: ``{"format": ..., "jobs": [id, ...]}``."""
    kind = payload.get("format")
    ids = payload.get("jobs")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise HTTPException(status_code=400, detail="jobs must be a list of job ids")
    if not isinstance(kind, str) or (kind != "pdf" and kind not in _FORMATS):
        raise HTTPException(status_code=400, detail="Unknown format")
    jobs = [j for j in (manager.get(i) for i in ids) if j is not None]
    if not jobs:
        raise HTTPException(status_code=404, detail="job not found")
    gone = {"X-Missing-Files": str(len(ids) - len(jobs))}
    name = _stem(jobs[0].filename) if len(jobs) == 1 else "extraction"

    if kind == "pdf":
        try:
            files = [(_stem(j.filename) + " (searchable).pdf", await _searchable_pdf(j))
                     for j in jobs]
        except Exception:
            raise HTTPException(status_code=422, detail=(
                "This PDF is too damaged to save as a searchable copy. The other "
                "formats still work."))
        if len(files) == 1:
            return _download(files[0][1], files[0][0], "application/pdf", gone)
        buf, used = io.BytesIO(), set()
        with zipfile.ZipFile(buf, "w") as z:
            for i, (fname, data) in enumerate(files, 1):
                if fname in used:
                    fname = "{} {}".format(i, fname)
                used.add(fname)
                z.writestr(fname, data)
        return _download(buf.getvalue(), "searchable PDFs.zip", "application/zip", gone)

    build, media_type = _FORMATS[kind]
    documents = [_document(j) for j in jobs]
    try:
        data = await _in_pool(build, documents)
    except export.NothingToExport as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Could not create the file.")
    return _download(data, "{}.{}".format(name, kind), media_type, gone)


# ---------------------------------------------------------------------------
# Knowledge graph (opt-in, online) - build a per-document graph from the
# already-extracted text, then answer queries with hybrid semantic + graph-
# traversal retrieval. These endpoints touch no PDF and no OCR, so they run on
# the DEFAULT thread pool (run_in_executor(None, ...)) - putting them on the
# single OCR worker would needlessly serialize them behind live extraction.
# ---------------------------------------------------------------------------
def _resolve_kg_key(explicit: str, job) -> str:
    """Pick the Gemini key for KG: explicit (browser) -> the job's own key -> demo."""
    return (
        (explicit or "").strip()
        or (getattr(job, "online_key", "") or "").strip()
        or _demo_key()
    )


@app.post("/api/graph/build")
async def graph_build(
    job_id: str = Form(...),
    online_key: str = Form(""),
    online_model: str = Form(""),
    embed: str = Form("true"),
    max_pages: str = Form(""),
):
    """Build a knowledge graph from a finished job's extracted text."""
    job = _job(job_id)
    if job.status not in ("done", "error"):
        raise HTTPException(
            status_code=409,
            detail="Extraction is still running; wait for it to finish first.",
        )
    if job.kg_status == "building":
        raise HTTPException(
            status_code=409,
            detail="A knowledge graph is already being built for this document.",
        )

    okey = _resolve_kg_key(online_key, job)
    if not okey:
        raise HTTPException(
            status_code=400,
            detail=(
                "Building a knowledge graph needs a Gemini API key. Enter your "
                "free key from aistudio.google.com (the same key online OCR uses)."
            ),
        )

    pages = [
        (p.page, p.text)
        for p in job.pages
        if p.status == "done" and (p.text or "").strip()
    ]
    if not pages:
        raise HTTPException(
            status_code=400, detail="No extracted text to build a graph from."
        )

    mp = None
    if (max_pages or "").strip():
        try:
            mp = max(0, int(max_pages))
        except ValueError:
            mp = None
    do_embed = _parse_bool(embed)

    from pipeline import kg as kgmod

    job.kg_status = "building"
    job.kg_error = None
    loop = asyncio.get_running_loop()
    try:
        graph = await loop.run_in_executor(
            None,
            lambda: kgmod.build_graph(
                pages,
                api_key=okey,
                triple_model=(online_model or None),
                max_pages=mp,
                embed=do_embed,
            ),
        )
        # Set the terminal state INSIDE the try so the finally below sees it.
        job.knowledge_graph = graph
        job.kg_status = "ready"
    except RuntimeError as exc:
        # A Gemini/key/quota/network failure - actionable, single-line message.
        job.kg_status = "error"
        job.kg_error = str(exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        job.kg_status = "error"
        job.kg_error = "Knowledge-graph build failed unexpectedly."
        raise HTTPException(
            status_code=502, detail="Knowledge-graph build failed unexpectedly."
        )
    finally:
        # A client disconnect raises asyncio.CancelledError - a BaseException
        # that bypasses the except clauses above (they catch only Exception).
        # Without this, kg_status would stay stuck on "building" and 409-lock
        # every future rebuild of this document until it's evicted. Reset it.
        if job.kg_status == "building":
            job.kg_status = "error"
            job.kg_error = "Build was interrupted before it finished; try again."

    return {
        "job_id": job_id,
        "status": "ready",
        "nodes": graph.num_nodes,
        "edges": graph.num_edges,
        "has_vectors": graph.has_vectors,
        "pages_built": graph.pages_built,
        "pages_failed": graph.pages_failed,
        "embed_error": graph.embed_error,
    }


@app.post("/api/graph/query")
async def graph_query(
    job_id: str = Form(...),
    query: str = Form(...),
    online_key: str = Form(""),
    top_k: int = Form(6),
    hops: int = Form(2),
):
    """Answer a query against a built graph: ranked entities + supporting paths."""
    job = _job(job_id)
    graph = job.knowledge_graph
    if graph is None:
        raise HTTPException(
            status_code=409, detail="No knowledge graph has been built for this document yet."
        )
    q = (query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Enter a question to search the graph.")

    okey = _resolve_kg_key(online_key, job)  # optional: enables semantic search
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            None,
            lambda: graph.search(
                q,
                api_key=(okey or None),
                top_k=max(1, min(20, int(top_k))),
                hops=max(0, min(3, int(hops))),
            ),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=502, detail="Graph query failed unexpectedly.")
    return result


@app.get("/api/graph/{job_id}")
async def graph_get(job_id: str, full: bool = False):
    """Return the built graph.

    Default: compact node/edge lists for the canvas visualization (capped).
    ``?full=1``: the complete entities + triples + provenance for .json export.
    """
    job = _job(job_id)
    graph = job.knowledge_graph
    if graph is None:
        return {
            "status": job.kg_status,
            "error": job.kg_error,
            "nodes": [],
            "edges": [],
            "total_nodes": 0,
            "total_edges": 0,
            "truncated": False,
        }
    if full:
        data = graph.to_export_dict()
        data["status"] = "ready"
        return data
    data = graph.to_viz_dict()
    data["status"] = "ready"
    return data
