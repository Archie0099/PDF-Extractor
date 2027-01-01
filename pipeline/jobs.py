"""Jobs: one per file, held in memory only.

Threading rules
  * Everything that touches PyMuPDF or the OCR models runs on ``WORKER``, a
    single thread. Things the user is waiting for go through ``WORKER.urgent``.
  * Gemini calls are plain network waits, so they run on their own small pool and
    several pages can be in flight at once.
  * Job state is only changed on the event loop.

Live updates
  A browser tab opens ONE event stream for all of its files, identified by a
  random client id that it keeps across reloads. (One stream per file ran into
  the browser's limit of six connections per site: with seven files open, no
  button on the page worked until a file finished.) On connecting, the tab is
  sent the current state of its files, which is also how a reload restores them.
"""

import asyncio
import difflib
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import fitz  # type: ignore

from pipeline import extractor, intake
from pipeline.layout import MAX_PAD, tables_of
from pipeline.postprocess import strip_running_headers_footers
from pipeline.worker import PriorityWorker

WORKER = PriorityWorker()
_NET_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gemini")
ONLINE_PAGES_AT_ONCE = 3

# --- retention -------------------------------------------------------------
# Finished jobs keep their PDF in memory. Jobs whose browser tab is still open are
# NEVER dropped, and neither are jobs being read. Of the rest, those idle for too
# long go, and the least recently used when there are too many or they take too
# much memory. If open tabs alone fill the memory, new files are refused.
MAX_JOBS = 50
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
JOB_TTL_SECONDS = 2 * 60 * 60
_SWEEP_MIN_INTERVAL = 5.0
_HEARTBEAT = 15.0

_TERMINAL = ("done", "error", "cancelled")

LIGHT_NOTE = ("Google's better model was busy, so its lighter one read this page. You can "
              "have the page read again later.")


_AMOUNT = re.compile(r"(?:\brs\.?|\binr|[{}{}{}$])\s*\d|\d,\d{{2,3}}(?!\d)|\d\.\d\d(?![\d.])".format(
    chr(0x20B9), chr(0x20AC), chr(0xA3)), re.I)


@dataclass
class PageResult:
    page: int  # 1-based
    source: Optional[str] = None  # text | mixed | ocr | stored | online | typed | blank
    text: str = ""
    status: str = "pending"  # pending | done | error
    error: Optional[str] = None
    confidence: Optional[float] = None  # OCR confidence 0..1; None for exact text
    lines: Optional[list] = None  # current lines, one per line of ``text``
    note: Optional[str] = None    # anything the reader should know about this page
    edited: bool = False
    hidden: int = 0               # header/footer lines taken out
    # Every line of the page, hidden ones included, with the user's changes.
    raw_lines: Optional[list] = field(default=None, repr=False)
    # Where the columns of its tables stood when the page was read. Edits do not pad the
    # text afresh, so this stays right whatever the user writes into a cell.
    columns: Optional[dict] = field(default=None, repr=False)
    rotation: int = 0
    replaced: bool = False        # the page's own (bad) text was not used
    over_scan: bool = False       # its own text is another program's reading of a scan
    busy: bool = False            # being read again on request
    rev: int = 0                  # goes up with every change, so a late answer can be told

    def to_dict(self) -> dict:
        # The browser only needs line details where there is something to show:
        # doubtful lines and tables. Plain exact text is sent once, as ``text``.
        lines = None
        if any(ln.get("confidence") is not None or ln.get("cells") for ln in self.lines or []):
            lines = [{k: ln[k] for k in ("text", "confidence", "box", "cells", "table")
                      if ln.get(k) is not None} for ln in self.lines]
        return {
            "page": self.page, "source": self.source, "text": self.text,
            "status": self.status, "error": self.error,
            "confidence": self.confidence, "lines": lines, "note": self.note,
            "edited": self.edited, "hidden": self.hidden, "busy": self.busy,
            "tables": len(tables_of(self.lines or [])), "rev": self.rev,
        }

    def show(self, lines: list) -> None:
        self.lines = lines
        self.text = "\n".join(ln["text"] for ln in lines)


@dataclass
class Job:
    job_id: str
    filename: str
    pdf_bytes: bytes = field(repr=False)
    total_pages: int
    mode: str = "max"
    lang: str = "en"
    handwriting: bool = False
    online: bool = False
    online_key: str = field(default="", repr=False)  # never sent to the browser
    online_model: str = ""
    force_ocr: bool = False
    remove_headers: bool = True
    client: str = field(default="", repr=False)
    pages: list = field(default_factory=list)
    status: str = "pending"  # pending | processing | done | error | cancelled
    processed_pages: int = 0
    error: Optional[str] = None
    header_lines: int = 0    # repeating header/footer lines found, hidden or not
    rev: int = 0             # goes up with every change; lets a tab catch up cheaply

    # The knowledge graph is attached here on request and is never serialised.
    knowledge_graph: object = field(default=None, repr=False)
    kg_status: str = field(default="none", repr=False)  # none|building|ready|error
    kg_error: Optional[str] = field(default=None, repr=False)

    subscribers: list = field(default_factory=list, repr=False)
    cancel_event: "threading.Event" = field(default_factory=threading.Event, repr=False)
    online_failures: int = field(default=0, repr=False)
    created_at: float = field(default_factory=time.monotonic, repr=False)
    last_access: float = field(default_factory=time.monotonic, repr=False)

    def summary(self) -> dict:
        return {
            "job_id": self.job_id, "filename": self.filename, "status": self.status,
            "total_pages": self.total_pages, "processed_pages": self.processed_pages,
            "error": self.error, "remove_headers": self.remove_headers,
            "header_lines": self.header_lines,
            "rev": self.rev,
        }

    def to_dict(self) -> dict:
        d = self.summary()
        d["pages"] = [p.to_dict() for p in self.pages]
        return d


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------
def _tidy(lines: list) -> list:
    """Drop blank lines at the ends and squeeze runs of them to one."""
    out = []
    for ln in lines:
        if not ln["text"].strip():
            if not out or not out[-1]["text"].strip():
                continue
        out.append(ln)
    while out and not out[-1]["text"].strip():
        out.pop()
    return out


def whole_characters(text: str) -> str:
    """Join split characters (surrogate pairs) and replace stray halves. A broken
    PDF can contain them, and they cannot be sent to the browser or saved."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _columns(rows: list) -> list:
    """Where each column of a padded table row starts and ends, in characters."""
    k = max(len(r) for r in rows)
    out, at = [], 0
    for i in range(k):
        w = min(MAX_PAD, max((len(r[i]) for r in rows if i < len(r)), default=0))
        out.append((at, at + max(w, 1)))
        at += w + 2
    return out


def _row_text(cells: list, columns: list) -> str:
    """A table row as text, every entry in its column, amounts to the right."""
    out = ""
    for cell, (a, b) in zip(cells, columns):
        if cell:
            at = max(a, b - len(cell)) if re.fullmatch(r"[^A-Za-z]*\d[^A-Za-z]*", cell) else a
            out = out.ljust(max(at, len(out) + 2 if out else 0)) + cell
    return out


def _pieces(text: str) -> list:
    """``(start, end, text)`` of the entries of a typed table row. Two spaces part them;
    between two amounts one is enough."""
    entry = r"(?:(?!(?<=\.\d\d) -?\d[\d,]*\.\d\d(?!\S))[ ]\S+)*"
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+" + entry, text)]


def _to_cells(text: str, columns: list) -> list:
    """Put the pieces of an edited table row into columns, by where they stand."""
    pieces = _pieces(text)
    if len(pieces) == len(columns):
        return [t for _, _, t in pieces]
    cells, least = [""] * len(columns), 0
    for n, (a, b, t) in enumerate(pieces):
        # Leave room for the pieces that follow, and never go back a column.
        most = max(least, len(columns) - (len(pieces) - n))
        best = max(range(least, most + 1), key=lambda i: (
            min(b, columns[i][1]) - max(a, columns[i][0])))
        cells[best] = (cells[best] + " " + t).strip()
        least = min(best + 1, len(columns) - 1)
    return cells


def _recell(old: str, cells: list, new: str, columns: list) -> list:
    """The cells of a table row after its text was changed from ``old`` to ``new``.

    Each piece of the new row goes to the cell it came from. Its position in the
    line only counts for text that was not there before, because every change to one
    cell shifts all the text behind it.
    """
    spans, at = [], 0
    for i, c in enumerate(cells):
        if c:
            a = old.find(c, at)
            if a < 0:
                return _to_cells(new, columns)
            at = a + len(c)
            spans.append((i, a, at))
    pieces = _pieces(new)
    out = [""] * len(cells)
    if len(pieces) == len(spans):
        # Nothing added or removed: same cells, unless one amount alone was pushed
        # along the line while its neighbours stayed.
        shift = [p[0] - s[1] for p, s in zip(pieces, spans)]
        moved = [k for k in range(1, len(pieces) - 1)
                 if pieces[k][2] == cells[spans[k][0]] and abs(shift[k] - shift[-1]) > 4
                 and abs(shift[k] - shift[k - 1]) > 4]
        for k, (p, s) in enumerate(zip(pieces, spans)):
            to = s[0]
            if k in moved:
                a, b = p[0] - shift[-1], p[1] - shift[-1]
                free = [i for i in range(spans[k - 1][0] + 1, spans[k + 1][0])]
                to = max(free, key=lambda i: min(b, columns[i][1]) - max(a, columns[i][0]))
            out[to] = p[2]
        return out

    # Otherwise follow the characters from the old row into the new one.
    owner = [None] * len(new)
    blocks = difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
    for i, a, b in spans:
        for m in blocks:
            for k in range(max(a, m.a), min(b, m.a + m.size)):
                if not old[k].isspace():
                    owner[m.b + k - m.a] = i
    last = -1
    for a, b, t in pieces:
        votes = [owner[k] for k in range(a, b) if owner[k] is not None and owner[k] > last]
        if votes and len(votes) >= 0.4 * len(t.replace(" ", "")):
            to = max(set(votes), key=votes.count)
        else:  # new text: the free column it stands closest to, before the next known one
            later = [owner[k] for k in range(b, len(new)) if owner[k] is not None and owner[k] > last]
            free = [i for i in range(last + 1, min(later) if later else len(cells))]
            if not free:
                to = max(last, 0)
            else:
                to = max(free, key=lambda i: min(b, columns[i][1]) - max(a, columns[i][0]))
        out[to] = (out[to] + " " + t).strip()
        last = max(last, to)
    return out


def _reparts(old: str, parts: list, new: str) -> list:
    """Hand the words of a corrected line to the pieces of the page they stand on.

    ``parts`` is a list of ``(text, corners, own)``; ``own`` pieces are the page's own
    text and stand in the PDF already. Words that were not there before join the
    piece in front, unless that one is the page's own and the next is not.
    """
    spans, at = [], 0
    for text, _, _ in parts:
        a = old.find(text, at)
        if a < 0:  # not to be told apart: keep the whole line on the first free piece
            k = next((i for i, p in enumerate(parts) if not p[2]), 0)
            return [(new.strip() if i == k else t, q, own)
                    for i, (t, q, own) in enumerate(parts) if i == k or own]
        at = a + len(text)
        spans.append((a, at))
    owner = [None] * len(new)
    for m in difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks():
        for i, (a, b) in enumerate(spans):
            for k in range(max(a, m.a), min(b, m.a + m.size)):
                owner[m.b + k - m.a] = i
    words = []
    for m in re.finditer(r"\S+", new):
        votes = [o for o in owner[m.start():m.end()] if o is not None]
        known = votes and len(votes) >= 0.4 * len(m.group())
        words.append([m.group(), max(set(votes), key=votes.count) if known else None])
    for k, word in enumerate(words):
        if word[1] is None:
            before = words[k - 1][1] if k else None
            after = next((o for _, o in words[k + 1:] if o is not None), None)
            near = [o for o in (before, after) if o is not None]
            word[1] = next((o for o in near if not parts[o][2]), near[0] if near else
                           next((i for i, p in enumerate(parts) if not p[2]), 0))
    out = []
    for i, (_, quad, own) in enumerate(parts):
        text = " ".join(w for w, o in words if o == i)
        if text:
            out.append((text, quad, own))
    return out


def _corrected(src: dict, text: str, columns=None) -> dict:
    """A line with new wording, keeping the old one's place on the page."""
    ln = {"text": text, "confidence": None}
    if src.get("added"):
        ln["added"] = True
    if not text.strip():
        return ln
    if src.get("box"):
        ln["box"] = src["box"]
    if src.get("parts"):
        ln["parts"] = _reparts(src["text"], src["parts"], text)
    if src.get("cells") and columns:
        ln["cells"] = _recell(src["text"], src["cells"], text, columns)
        ln["table"] = src["table"]
    return ln


def apply_edit(lines: list, text: str) -> list:
    """Carry positions and table cells over to text the user changed freely."""
    return [ln for ln, _ in _edited(lines, text)]


def _table_columns(lines: list) -> dict:
    """Where the columns of each table stand in the text, ``{table: [(start, end), ...]}``.
    Needs all rows of a table, also those hidden as repeated titles: the text was padded
    with them in it."""
    rows = {}
    for ln in lines:
        if ln.get("cells"):
            rows.setdefault(ln["table"], []).append(ln["cells"])
    return {t: _columns(r) for t, r in rows.items()}


def _edited(lines: list, text: str, columns: Optional[dict] = None) -> list:
    """``[(line, number of the old line it comes from, or None), ...]``. ``columns``:
    see ``_table_columns``; worked out from ``lines`` if left out."""
    new = text.replace("\r\n", "\n").split("\n")
    old = [ln["text"] for ln in lines]
    columns = _table_columns(lines) if columns is None else columns
    out, come_from = [], []
    ops = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
    for op, a0, a1, b0, b1 in ops:
        if op == "equal":
            out += lines[a0:a1]
            come_from += range(a0, a1)
            continue
        # Pair each new line with the old one it resembles most, in order.
        at = a0
        for k in range(b0, b1):
            pick, score = None, 0.45
            spare = (a1 - at) - (b1 - k)  # old lines that may be passed over
            for i in range(at, a1):
                r = difflib.SequenceMatcher(None, old[i], new[k], autojunk=False).ratio()
                if r > score:
                    pick, score = i, r
            if pick is None and at < a1 and spare >= 0 and b1 - b0 == a1 - a0:
                pick = at  # same number of lines: rewritten in place
            come_from.append(pick)
            if pick is None:
                out.append({"text": new[k], "confidence": None, "added": True})
            else:
                src = lines[pick]
                out.append(_corrected(src, new[k], columns.get(src.get("table"))))
                at = pick + 1
    # A new row inside a table, or one with cells right below it, belongs to it.
    for i, ln in enumerate(out):
        if not ln.get("added") or not ln["text"].strip() or (come_from[i] is not None and ln.get("cells")):
            continue  # an old line, or one whose entries are in their columns already
        above = out[i - 1].get("table") if i else None
        below = out[i + 1].get("table") if i + 1 < len(out) else None
        rows = len(re.split(r"\s{2,}", ln["text"].strip()))
        table = above if above is not None and (above == below or rows > 1) else \
            below if rows > 1 else None
        if table is not None:
            ln["cells"], ln["table"] = _to_cells(ln["text"], columns[table]), table
    return list(zip(out, come_from))


def _merged(was: str, now: str, text: str) -> Optional[str]:
    """The user's ``text``, written over ``was``, with the lines taken over that were
    corrected elsewhere in the meantime (``now``). None if both changed the same line."""
    a, b, c = was.split("\n"), now.split("\n"), text.split("\n")
    if len(a) != len(b):
        return None
    out = []
    for op, a0, a1, c0, c1 in difflib.SequenceMatcher(None, a, c, autojunk=False).get_opcodes():
        if op == "equal":
            out += b[a0:a1]
        elif a[a0:a1] != b[a0:a1]:
            return None
        else:
            out += c[c0:c1]
    return "\n".join(out)


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict = {}
        self._lock = threading.Lock()
        self._last_sweep = 0.0
        self.ttl = JOB_TTL_SECONDS  # how long a file outlives its closed tab
        self._clients: dict = {}  # client id -> list of queues (one per open stream)

    # --- retention -----------------------------------------------------------
    def _is_evictable(self, job: Job) -> bool:
        return (job.status in _TERMINAL and not job.subscribers
                and job.client not in self._clients
                and not any(p.busy for p in job.pages))

    def _evict_locked(self, now: float) -> None:
        self._last_sweep = now
        for jid in [j.job_id for j in self._jobs.values()
                    if self._is_evictable(j) and now - j.last_access > self.ttl]:
            del self._jobs[jid]
        idle = sorted((j for j in self._jobs.values() if self._is_evictable(j)),
                      key=lambda j: j.last_access)
        total = sum(len(j.pdf_bytes) for j in self._jobs.values())
        while idle and (len(idle) > MAX_JOBS or total > MAX_TOTAL_BYTES):
            job = idle.pop(0)
            total -= len(job.pdf_bytes)
            del self._jobs[job.job_id]

    def sweep(self) -> None:
        """Drop what has been idle for too long, without waiting for a request."""
        with self._lock:
            self._evict_locked(time.monotonic())

    # --- basic operations ----------------------------------------------------
    def create_job(self, filename: str, data: bytes, *, password: str = "", **options) -> Job:
        """Open and check a file, and register a job for it. PDF worker only.

        Raises ``intake.PasswordNeeded`` or ``ValueError``.
        """
        pdf_bytes, total = intake.prepare(data, password)
        allowed = Job.__dataclass_fields__
        job = Job(job_id=uuid.uuid4().hex, filename=filename, pdf_bytes=pdf_bytes,
                  total_pages=total, pages=[PageResult(page=i + 1) for i in range(total)],
                  **{k: v for k, v in options.items() if k in allowed})
        with self._lock:
            self._evict_locked(time.monotonic())
            held = sum(len(j.pdf_bytes) for j in self._jobs.values())
            if held and held + len(pdf_bytes) > MAX_TOTAL_BYTES:
                raise ValueError(
                    "The app is already holding {} MB of files. Remove some, then add "
                    "this one again.".format(held // (1024 * 1024)))
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.last_access = now
            if now - self._last_sweep >= _SWEEP_MIN_INTERVAL:
                self._evict_locked(now)
            return job

    def cancel(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is not None:
            job.cancel_event.set()

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        job.cancel_event.set()
        return True

    def of_client(self, client: str) -> list:
        with self._lock:
            return [j for j in self._jobs.values() if client and j.client == client]

    # --- live updates --------------------------------------------------------
    def _broadcast(self, job: Job, event: dict) -> None:
        job.rev += 1
        for q in list(job.subscribers):
            q.put_nowait(event)
        if job.client in self._clients:
            tagged = dict(event, job_id=job.job_id, rev=job.rev)
            for q in list(self._clients[job.client]):
                q.put_nowait(tagged)

    def _send_page(self, job: Job, page: PageResult) -> None:
        page.rev += 1
        self._broadcast(job, {
            "type": "progress", "processed": job.processed_pages,
            "total": job.total_pages, "page": page.to_dict(),
        })

    async def client_events(self, client: str, have: Optional[dict] = None):
        """Every update for every file of one browser tab. Never ends by itself.

        ``have`` maps job ids to the revision the tab already knows; those files
        are not sent again. Yields ``None`` now and then as a keep-alive.
        """
        have = have or {}
        q: asyncio.Queue = asyncio.Queue()
        self._clients.setdefault(client, []).append(q)
        try:
            jobs = self.of_client(client)
            for job in jobs:
                if have.get(job.job_id) != job.rev:
                    yield {"type": "snapshot", "job": job.to_dict()}
            yield {"type": "ready", "jobs": [j.job_id for j in jobs]}
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), timeout=_HEARTBEAT)
                except asyncio.TimeoutError:
                    yield None
        finally:
            queues = self._clients.get(client, [])
            if q in queues:
                queues.remove(q)
            if not queues:
                self._clients.pop(client, None)
                # The tab is gone (or reloading): the idle clock starts now.
                now = time.monotonic()
                for job in self.of_client(client):
                    job.last_access = now

    async def events(self, job_id: str):
        """Updates for a single job, ending when it does (for scripts)."""
        job = self.get(job_id)
        if job is None:
            yield {"type": "error", "error": "not found"}
            return
        q: asyncio.Queue = asyncio.Queue()
        job.subscribers.append(q)
        try:
            for p in list(job.pages):
                if p.status in ("done", "error"):
                    yield {"type": "progress", "processed": job.processed_pages,
                           "total": job.total_pages, "page": p.to_dict()}
            if job.status in _TERMINAL:
                yield {"type": job.status, "error": job.error}
                return
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if job.status in _TERMINAL and q.empty():
                        yield {"type": job.status, "error": job.error}
                        return
                    continue
                yield event
                if event.get("type") in _TERMINAL:
                    return
        finally:
            if q in job.subscribers:
                job.subscribers.remove(q)

    # --- reading -------------------------------------------------------------
    async def _read_page(self, job: Job, doc, index: int, **override) -> dict:
        """Read one page with the job's settings (or overrides)."""
        loop = asyncio.get_running_loop()
        opts = dict(mode=job.mode, lang=job.lang, handwriting=job.handwriting,
                    force_ocr=job.force_ocr)
        strict = override.pop("strict", False)
        stop = None if strict else job.cancel_event.is_set
        online = override.pop("online", job.online)
        key = override.pop("online_key", None) or job.online_key
        model = override.pop("online_model", None) or job.online_model
        opts.update(override)

        note = None
        if online and key:
            kind, value = await loop.run_in_executor(
                WORKER, lambda: extractor.prepare_online(doc.load_page(index), **opts))
            if kind == "done":
                return value
            if job.online_failures < 2:
                from pipeline import online_ocr
                jpeg, had_text = value
                light = []
                try:
                    text = await loop.run_in_executor(
                        _NET_POOL, lambda: online_ocr.transcribe_jpeg(
                            jpeg, api_key=key, model=model or None,
                            should_stop=stop, on_backup=lambda: light.append(1)))
                    job.online_failures = 0
                    result = extractor.online_result(text, had_text)
                    if light:
                        result["note"] = LIGHT_NOTE
                    return result
                except RuntimeError as exc:
                    if strict:  # the user asked for Gemini, not for something else
                        raise
                    job.online_failures += isinstance(exc, online_ocr.QuotaError)
                    note = str(exc)
            else:
                note = "The Gemini limit was reached earlier in this file."
            value = jpeg = None
            note = "Gemini could not read this page, so it was read without it. " + note

        result = await loop.run_in_executor(
            WORKER, lambda: extractor.extract_page(doc.load_page(index), **opts))
        if note:
            result["note"] = note
        return result

    @staticmethod
    def _store(page: PageResult, result: dict) -> None:
        page.source = result.get("source")
        page.confidence = result.get("confidence")
        page.note = result.get("note")
        page.rotation = result.get("rotation") or 0
        page.replaced = bool(result.get("replaced"))
        page.over_scan = bool(result.get("over_scan"))
        page.raw_lines = [dict(ln) for ln in _tidy(result.get("lines") or [])]
        for ln in page.raw_lines:
            ln["text"] = whole_characters(ln["text"])
            if ln.get("cells"):
                ln["cells"] = [whole_characters(c) for c in ln["cells"]]
        page.columns = _table_columns(page.raw_lines)
        page.hidden = 0
        page.edited = False
        page.show(list(page.raw_lines))
        page.status = "done"
        page.error = None

    @staticmethod
    def _store_error(page: PageResult, exc: Exception) -> None:
        page.source = None
        page.confidence = None
        page.raw_lines, page.lines, page.text = [], [], ""
        page.status = "error"
        page.error = str(exc) or type(exc).__name__

    async def _open(self, job: Job, urgent: bool = False):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            WORKER.urgent if urgent else WORKER,
            lambda: fitz.open(stream=job.pdf_bytes, filetype="pdf"))

    async def _close(self, doc) -> None:
        try:
            await asyncio.get_running_loop().run_in_executor(WORKER, doc.close)
        except Exception:
            pass

    async def run(self, job: Job) -> None:
        """Read every page. The job always ends in a terminal state."""
        job.status = "processing"
        try:
            try:
                doc = await self._open(job)
            except Exception as exc:
                job.status, job.error = "error", "corrupt: {}".format(exc)
                self._broadcast(job, {"type": "error", "error": job.error})
                return
            try:
                gate = asyncio.Semaphore(ONLINE_PAGES_AT_ONCE if job.online else 1)

                async def one(index: int) -> None:
                    async with gate:
                        if job.cancel_event.is_set():
                            return
                        page = job.pages[index]
                        try:
                            self._store(page, await self._read_page(job, doc, index))
                        except Exception as exc:  # one bad page never stops the rest
                            self._store_error(page, exc)
                        job.processed_pages += 1
                        self._send_page(job, page)

                if job.online:
                    await asyncio.gather(*(one(i) for i in range(job.total_pages)))
                else:
                    for i in range(job.total_pages):
                        if job.cancel_event.is_set():
                            break
                        await one(i)
            finally:
                await self._close(doc)

            if job.cancel_event.is_set() and job.processed_pages < job.total_pages:
                job.status = "cancelled"
                self._broadcast(job, {"type": "cancelled"})
                return
            self.apply_headers(job)
            job.status = "done"
            self._broadcast(job, {"type": "done"})
        except Exception as exc:
            job.status, job.error = "error", str(exc)
            self._broadcast(job, {"type": "error", "error": job.error})
        finally:
            # Start the idle clock when the work ends, not when it began.
            job.last_access = time.monotonic()

    # --- changes made by the user --------------------------------------------
    def _headers(self, pages) -> list:
        """For each page, the set of its line numbers that repeat through the file."""
        views = [p.raw_lines or [] for p in pages]

        def protected(v, k):
            # Never something the user wrote. Never an amount either: six receipts over
            # the same rent are six amounts, not a letterhead. Of a table, only the
            # titles in its first row may go.
            ln = v[k]
            return ln.get("mine") or _AMOUNT.search(ln["text"]) or (ln.get("cells") and (
                re.search(r"\d", ln["text"]) or (k and v[k - 1].get("table") == ln["table"])))

        try:
            _, kept = strip_running_headers_footers(
                ["\n".join("keep {} {} {}".format(n, k, ln["text"]) if protected(v, k) else ln["text"]
                           for k, ln in enumerate(v)) for n, v in enumerate(views)], return_kept=True)
        except Exception:
            return [set() for _ in views]
        out, titles = [], set()
        for v, keep in zip(views, kept):
            gone = set(range(len(v))) - set(keep) if v else set()
            for k in sorted(gone):
                # Column titles repeated on every page of a long table: keep the
                # first, or the table would lose its headings.
                if v[k].get("cells") and tuple(v[k]["cells"]) not in titles:
                    titles.add(tuple(v[k]["cells"]))
                    gone.discard(k)
            out.append({k for k in gone if v[k]["text"].strip()})  # blank lines do not count
        return out

    def apply_headers(self, job: Job) -> None:
        """Show or hide repeating headers, footers and page numbers. Nothing is
        thrown away, so this can be switched either way at any time."""
        pages = [p for p in job.pages if p.status == "done"]
        gone = self._headers(pages)
        job.header_lines = sum(len(g) for g in gone)
        for p, g in zip(pages, gone):
            hide = g if job.remove_headers else set()
            for k, ln in enumerate(p.raw_lines or []):
                ln["hide"], ln["repeats"] = k in hide, k in g
            view = _tidy([ln for ln in p.raw_lines or [] if not ln["hide"]])
            if len(hide) != p.hidden or [ln["text"] for ln in view] != p.text.split("\n"):
                changed = len(hide) != p.hidden or "\n".join(ln["text"] for ln in view) != p.text
                p.hidden = len(hide)
                p.show(view)
                if changed:
                    self._send_page(job, p)

    def set_headers(self, job: Job, remove: bool) -> None:
        job.remove_headers = remove
        self.apply_headers(job)
        self._broadcast(job, {"type": "headers", "remove_headers": remove,
                              "header_lines": job.header_lines})

    @staticmethod
    def _seen_as(page: PageResult, was: Optional[str]) -> list:
        """The lines the user had before them when the text read ``was``: the page as
        it is now, or as it was before its headers were hidden or shown."""
        raw = page.raw_lines or []
        for view in (page.lines or [], _tidy(raw),
                     _tidy([ln for ln in raw if not ln.get("repeats")])):
            if was is None or was == "\n".join(ln["text"] for ln in view):
                return view
        raise LookupError("this page has changed since you opened it")

    @staticmethod
    def _commit(page: PageResult, view: list, new: list) -> None:
        """Replace the lines of ``view`` by ``new``, a list of ``(line, number in view
        it comes from, or None)``. Lines that were not in view (hidden headers) keep
        their places between them."""
        raw = page.raw_lines or []
        number = {id(ln): i for i, ln in enumerate(view)}
        stays = {i for _, i in new if i is not None}
        last = max((k for k, ln in enumerate(raw) if id(ln) in number), default=len(raw))
        behind, tail, at = {}, [], None
        for k, ln in enumerate(raw):
            i = number.get(id(ln))
            if i is not None:
                at = i if i in stays else at
            elif k > last:
                tail.append(ln)
            else:
                behind.setdefault(at, []).append(ln)
        out = behind.get(None, [])
        for k, (ln, i) in enumerate(new):
            out.append(ln)
            if i is not None:
                out += behind.get(i, [])
        page.raw_lines = out + tail
        if view is page.lines:
            page.show([ln for ln, _ in new])  # exactly as typed
        else:
            page.show(_tidy([ln for ln in page.raw_lines if not ln.get("hide")]))
        page.hidden = sum(1 for ln in page.raw_lines if ln.get("hide") and ln["text"].strip())
        page.edited = True

    def edit_page(self, job: Job, number: int, text: str, was: Optional[str] = None) -> PageResult:
        """Take over the user's text. ``was`` is what the page said when the editor was
        opened; if it says something else by now, ``LookupError`` is raised."""
        page = job.pages[number - 1]
        if page.status == "error":
            # Nothing could be read here; now the user has typed it in.
            page.status, page.error, page.source = "done", None, "typed"
            page.raw_lines, page.confidence, page.note = [], None, None
            page.lines = []
        text = whole_characters(text.replace("\r\n", "\n"))
        try:
            view = self._seen_as(page, was)
        except LookupError:
            # A line of this page was checked while the editor was open.
            both = _merged(was, page.text, text)
            if both is None:
                raise
            view, text = page.lines or [], both
        old = {id(ln) for ln in view}
        new = _edited(view, text, page.columns or _table_columns(page.raw_lines or []))
        for ln, _ in new:
            if id(ln) not in old:
                ln["mine"] = True
        self._commit(page, view, new)
        self._send_page(job, page)
        return page

    def check_line(self, job: Job, number: int, index: int, was: str, text: str,
                   cells: Optional[list] = None) -> PageResult:
        """The user compared one doubtful line with the original and confirmed or
        corrected it. ``was`` guards against the page having changed meanwhile. For a
        table row, ``cells`` says what stands in each column, and ``text`` is not used."""
        page = job.pages[number - 1]
        lines = page.lines or []
        if index < 0 or index >= len(lines) or lines[index]["text"] != was:
            raise LookupError("this page has changed")
        columns = (page.columns or _table_columns(page.raw_lines or lines)).get(
            lines[index].get("table"))
        text = whole_characters(" ".join(text.split("\n")))
        same = text == was
        if cells is not None:
            old = lines[index].get("cells") or []
            if len(cells) != len(old) or not columns:
                raise ValueError("This row has {} columns.".format(len(old)))
            cells = [whole_characters(" ".join(c.split())) for c in cells]
            # Not by the text: behind a very long entry it is the same for two columns.
            same = cells == old
            text = was if same else _row_text(cells, columns)
        if same:
            lines[index]["confidence"] = 1.0
            page.show(lines)
        else:
            fresh = _corrected(lines[index], text, columns)
            if cells:
                # Also when all are empty: the row keeps its place, so that the lines below keep
                # their numbers and the table stays whole. It is not shown and not exported.
                fresh.update(cells=cells, table=lines[index]["table"])
            fresh.update(confidence=1.0, mine=True)
            self._commit(page, lines, [(fresh if i == index else ln, i)
                                       for i, ln in enumerate(lines)])
        self._send_page(job, page)
        return page

    async def redo_page(self, job: Job, number: int, **override) -> PageResult:
        """Read one page again with different settings. If that fails, the page
        stays exactly as it was."""
        page = job.pages[number - 1]
        page.busy = True
        self._send_page(job, page)
        job.online_failures = 0
        try:
            doc = await self._open(job)
            try:
                result = await self._read_page(job, doc, number - 1, **override)
            finally:
                await self._close(doc)
            if page.status != "done":
                job.processed_pages = max(job.processed_pages, sum(
                    1 for p in job.pages if p.status != "pending"))
            self._store(page, result)
            if job.status == "done":
                self.apply_headers(job)
        finally:
            page.busy = False
            job.last_access = time.monotonic()
            self._send_page(job, page)
        return page

    # --- pictures and files (PDF worker only) ---------------------------------
    def render_page_png(self, job_id: str, page_no: int, dpi: int = 150,
                        box=None) -> bytes:
        """A page, or a part of it given as page fractions, as PNG."""
        job = self.get(job_id)
        if job is None:
            raise KeyError("job not found")
        doc = fitz.open(stream=job.pdf_bytes, filetype="pdf")
        try:
            if page_no < 1 or page_no > doc.page_count:
                raise KeyError("page out of range")
            page = doc.load_page(page_no - 1)
            r, clip = page.rect, None
            if box is not None:
                x0, y0, x1, y1 = box
                clip = fitz.Rect(r.x0 + x0 * r.width, r.y0 + y0 * r.height,
                                 r.x0 + x1 * r.width, r.y0 + y1 * r.height) & r
                if clip.is_empty or clip.width < 1 or clip.height < 1:
                    raise ValueError("empty area")
            zoom = extractor.safe_zoom(clip or r, float(dpi), 5_000_000)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, clip=clip)
            return pix.tobytes("png")
        finally:
            doc.close()

    def resaved(self, job: Job) -> bytes:
        """The PDF written out afresh by PyMuPDF, which mends broken files."""
        doc = fitz.open(stream=job.pdf_bytes, filetype="pdf")
        try:
            return doc.tobytes(garbage=3, deflate=True)
        finally:
            doc.close()

    def page_pictures(self, job: Job, numbers) -> dict:
        """Pages as JPEG, for pages whose hidden text must be thrown away."""
        out = {}
        if not numbers:
            return out
        doc = fitz.open(stream=job.pdf_bytes, filetype="pdf")
        try:
            for n in numbers:
                page = doc.load_page(n - 1)
                zoom = extractor.safe_zoom(page.rect, 200, 6_000_000)
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False,
                                      colorspace=fitz.csRGB)
                out[n] = (pix.tobytes("jpeg", jpg_quality=85), pix.width, pix.height,
                          float(page.rect.width), float(page.rect.height))
        finally:
            doc.close()
        return out


manager = JobManager()
