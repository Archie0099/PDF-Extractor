"""Questions about a document, answered with Google Gemini.

The text of each page is turned into facts of the form (subject, predicate, object).
Names are the nodes of a graph, facts are its edges. Every node also gets a vector, so
a question finds nodes that mean something similar, and the edges lead on to what is
connected with them. Each answer comes with the facts behind it and their pages.

The text is sent to Google, so this is off until the user enters a Gemini key. It needs
no extra packages: the requests use the standard library, the vectors are numpy arrays.
"""

import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Shared with the Gemini reader, so that a key never ends up in an error message.
from pipeline.online_ocr import (
    BACKUP_MODEL,
    DEFAULT_MODEL,
    RETIRED_MODELS,
    _API_BASE,
    _API_KEY_HEADER,
    _clean_key,
    _friendly_http_error,
    is_configured,
    model_to_ask,
    replacement_model,
    use_backup,
    without_key,
)

# Gemini addresses, on the same server as in online_ocr
_GENERATE_URL = _API_BASE + "/{model}:generateContent"
_BATCH_EMBED_URL = _API_BASE + "/{model}:batchEmbedContents"
_EMBED_URL = _API_BASE + "/{model}:embedContent"  # one text at a time

# A Flash model: the free tier refuses Pro models. Retired ids are handled in online_ocr.
DEFAULT_TRIPLE_MODEL = DEFAULT_MODEL

# Google retires embedding models too: text-embedding-004 is gone for many keys. So the
# models a key really has are looked up and taken in this order (_pick_embedding_model).
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
EMBED_MODEL_PREFERENCE = (
    "gemini-embedding-001",   # current, about 3072 numbers a text
    "text-embedding-004",     # 768 numbers, retired for many keys
    "embedding-001",          # older still
)

# Gemini takes at most 100 texts in one request.
_EMBED_BATCH = 100

# More text than any normal page has. Protects against a broken text layer.
_MAX_PAGE_CHARS = 100_000

# The free tier is soon busy (429 or 503), so a request is tried a few times.
_RETRY_STATUSES = frozenset({429, 503})
_RETRY_ATTEMPTS = 4
_RETRY_BASE_DELAY = 1.5  # seconds, doubled each time

# Pages are sent side by side, which is several times faster than one after the other. All
# documents share this pool, so that a long one cannot use up the limit for everybody. The
# graph itself is built on one thread.
_BUILD_CONCURRENCY = 5
_EXTRACT_POOL = ThreadPoolExecutor(
    max_workers=_BUILD_CONCURRENCY, thread_name_prefix="kg-extract"
)

# What the model is asked. The answer has to be JSON of the shape below.
_TRIPLE_PROMPT = (
    "You are building a knowledge graph from a document. From the TEXT below, "
    "extract the key entities and the factual relationships between them.\n"
    "- entities: the important named things (people, organizations, places, "
    "dates, IDs, amounts, concepts). Give each a short canonical name and a "
    "TYPE (e.g. PERSON, ORG, PLACE, DATE, ID, AMOUNT, CONCEPT, OTHER).\n"
    "- triples: factual (subject, predicate, object) statements stated or "
    "clearly implied by the text. Use concise predicates (e.g. 'works at', "
    "'located in', 'has id', 'dated'). Subject and object should be entity "
    "names. Do NOT invent facts that are not supported by the text.\n"
    "Return only what the text supports; if the text is empty or has no "
    "extractable facts, return empty lists.\n\nTEXT:\n"
)

# The shape of the answer
_TRIPLE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "entities": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "type": {"type": "STRING"},
                },
                "required": ["name"],
            },
        },
        "triples": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "subject": {"type": "STRING"},
                    "predicate": {"type": "STRING"},
                    "object": {"type": "STRING"},
                },
                "required": ["subject", "predicate", "object"],
            },
        },
    },
    "required": ["triples"],
}


# Requests
class GeminiHTTPError(RuntimeError):
    """An error from Gemini, worded for the user and without the key.

    ``code`` is the HTTP status, for callers that treat some of them differently.
    """

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def _post_json(url: str, body: dict, api_key: str, *, timeout: float) -> dict:
    """Send ``body`` to Gemini and return the JSON of the reply.

    ``api_key`` comes from ``_clean_key``. Waits and tries again when Gemini is busy. Every
    failure becomes a one-line RuntimeError without the key.
    """
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            _API_KEY_HEADER: api_key,
        },
    )

    last_http_err: Optional[urllib.error.HTTPError] = None
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            break
        except urllib.error.HTTPError as err:
            last_http_err = err
            if err.code in _RETRY_STATUSES and attempt < _RETRY_ATTEMPTS - 1:
                time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
                continue
            raise GeminiHTTPError(
                without_key(_friendly_http_error(err), api_key), code=err.code) from None
        except urllib.error.URLError as err:
            raise RuntimeError(
                "Could not reach the Gemini API ({}). Check your internet "
                "connection.".format(err.reason)
            ) from None
        except TimeoutError:
            raise RuntimeError(
                "The Gemini request timed out after {}s.".format(timeout)
            ) from None
        except (OSError, http.client.HTTPException) as err:
            # The connection dropped while the reply came in. This has to stand below URLError
            # and TimeoutError, which are OSErrors too. Callers only expect a RuntimeError.
            raise RuntimeError(
                "The Gemini connection dropped while reading the response ({}); "
                "retry shortly.".format(err)
            ) from None
    else:  # pragma: no cover - loop always breaks or raises
        raise GeminiHTTPError(
            without_key(_friendly_http_error(last_http_err), api_key),
            code=getattr(last_http_err, "code", None),
        )

    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, AttributeError) as err:
        raise RuntimeError(
            "Gemini returned a response that was not valid JSON ({}). The "
            "service may be having problems; retry shortly.".format(err)
        ) from None
    if not isinstance(payload, dict):
        raise RuntimeError(
            "Gemini returned an unexpected response (not a JSON object); "
            "retry shortly."
        )
    return payload


def _resolve_model(model, default: str) -> str:
    """The model id without ``models/`` in front, or ``default`` if there is none."""
    name = (str(model).strip() if model else "") or default
    if name.startswith("models/"):
        name = name[len("models/"):]
    if name in RETIRED_MODELS:
        return default
    return name or default


# The embedding model found for each key (stored as a hash). Keys differ in what they may
# use, and on the public demo many visitors share this process. After a failed lookup
# nothing is stored, so the next build tries again.
_EMBED_MODEL_RESOLVED: dict = {}


def _list_embedding_models(api_key, *, timeout=30) -> list:
    """The models this key can use for embedding, as Google lists them."""
    api_key = _clean_key(api_key)
    request = urllib.request.Request(
        _API_BASE, method="GET", headers={_API_KEY_HEADER: api_key}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as err:
        raise RuntimeError(without_key(_friendly_http_error(err), api_key)) from None
    except urllib.error.URLError as err:
        raise RuntimeError(
            "Could not reach the Gemini API ({}). Check your internet "
            "connection.".format(err.reason)
        ) from None
    except TimeoutError:
        raise RuntimeError(
            "The Gemini request timed out after {}s.".format(timeout)
        ) from None
    except (OSError, http.client.HTTPException) as err:
        # The connection dropped, see _post_json.
        raise RuntimeError(
            "The Gemini connection dropped while reading the response ({}); "
            "retry shortly.".format(err)
        ) from None
    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, AttributeError):
        return []
    out = []
    for entry in (payload.get("models") or []):
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "batchEmbedContents" in methods or "embedContent" in methods:
            name = str(entry.get("name") or "")
            if name.startswith("models/"):
                name = name[len("models/"):]
            if name:
                out.append(name)
    return out


def _pick_embedding_model(api_key, requested=None, *, timeout=30) -> str:
    """The embedding model to use: ``requested`` if given, else the best one the key has.

    If the list cannot be fetched, the default is used for this time.
    """
    if requested:
        return _resolve_model(requested, DEFAULT_EMBED_MODEL)
    key_hash = hashlib.sha256(_clean_key(api_key).encode("utf-8")).hexdigest()
    cached = _EMBED_MODEL_RESOLVED.get(key_hash)
    if cached:
        return cached
    try:
        available = set(_list_embedding_models(api_key, timeout=timeout))
    except RuntimeError:
        available = set()
    chosen = next((m for m in EMBED_MODEL_PREFERENCE if m in available), None)
    if not chosen and available:
        # None of the known names: take one that has "embedding" in it, else any.
        chosen = next(
            (m for m in sorted(available) if "embedding" in m.lower()),
            sorted(available)[0],
        )
    if chosen:
        _EMBED_MODEL_RESOLVED[key_hash] = chosen
        return chosen
    return DEFAULT_EMBED_MODEL


# Reading the replies
def _response_text(payload: dict) -> str:
    """The text of a reply.

    Raises a RuntimeError that says what to do if Gemini refused or stopped early.
    """
    feedback = payload.get("promptFeedback") or {}
    block_reason = feedback.get("blockReason")
    candidates = payload.get("candidates") or []
    if not candidates:
        if block_reason:
            raise RuntimeError(
                "Gemini blocked the request (blockReason={}). The text tripped "
                "a safety filter; knowledge-graph extraction is unavailable for "
                "this page.".format(block_reason)
            )
        raise RuntimeError(
            "Gemini returned no candidates for knowledge-graph extraction."
        )
    candidate = candidates[0] or {}
    content = candidate.get("content") or {}
    parts = content.get("parts") or []
    return "".join(
        str(part.get("text") or "") for part in parts if isinstance(part, dict)
    )


def _parse_triple_payload(payload: dict) -> dict:
    """The entities and triples in a reply.

    The model answers with JSON as text. Empty or malformed rows are left out, and an answer
    that cannot be used gives empty lists, so one odd page does not fail the document.
    """
    text = _response_text(payload).strip()
    if not text:
        return {"entities": [], "triples": []}
    # Take off the ```json fence some models put around the answer, but no other
    # backticks: they may belong to the text.
    if text.startswith("```"):
        text = text[3:]
        if text[:4].lower() == "json":
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return {"entities": [], "triples": []}
    if not isinstance(obj, dict):
        # Some models send only the list of triples.
        obj = {"triples": obj} if isinstance(obj, list) else {}

    entities = []
    for e in obj.get("entities") or []:
        if not isinstance(e, dict):
            continue
        name = str(e.get("name") or "").strip()
        if not name:
            continue
        etype = str(e.get("type") or "").strip().upper() or "OTHER"
        entities.append({"name": name, "type": etype})

    triples = []
    for t in obj.get("triples") or []:
        if not isinstance(t, dict):
            continue
        subj = str(t.get("subject") or "").strip()
        pred = str(t.get("predicate") or "").strip()
        obj_ = str(t.get("object") or "").strip()
        if subj and pred and obj_:
            triples.append({"subject": subj, "predicate": pred, "object": obj_})
    return {"entities": entities, "triples": triples}


def _parse_embed_payload(payload: dict, expected: int) -> list:
    """The vectors in a reply, in the order of the request.

    Raises if there are not ``expected`` of them: they would belong to the wrong nodes.
    """
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, list):
        raise RuntimeError(
            "Gemini embedding response had no 'embeddings' list; cannot build "
            "the vector index."
        )
    if len(embeddings) != expected:
        raise RuntimeError(
            "Gemini returned {} embeddings for {} inputs (count mismatch).".format(
                len(embeddings), expected
            )
        )
    out = []
    for item in embeddings:
        values = (item or {}).get("values") if isinstance(item, dict) else None
        if not isinstance(values, list) or not values:
            raise RuntimeError("Gemini returned an empty embedding vector.")
        out.append([float(v) for v in values])
    return out


def _parse_single_embed_payload(payload: dict) -> list:
    """The vector in the reply to a request with one text."""
    emb = payload.get("embedding") if isinstance(payload, dict) else None
    values = emb.get("values") if isinstance(emb, dict) else None
    if not isinstance(values, list) or not values:
        raise RuntimeError("Gemini returned an empty embedding vector.")
    return [float(v) for v in values]


def _embed_item(wire_model: str, text: str, task_type: str) -> dict:
    """One text to embed, as both kinds of request want it."""
    return {
        "model": wire_model,
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
    }


# Facts and vectors for a text
def extract_triples(text: str, *, api_key, model=None, timeout: float = 120) -> dict:
    """The entities and triples in a page of text.

    Returns ``{"entities": [{"name", "type"}], "triples": [{"subject", "predicate",
    "object"}]}``. The caller adds the page number.
    """
    if not is_configured(api_key):
        raise RuntimeError(
            "Knowledge-graph extraction needs a Gemini API key but none was "
            "provided. Get a free key from https://aistudio.google.com/."
        )
    clean = str(text or "").strip()
    if not clean:
        return {"entities": [], "triples": []}
    if len(clean) > _MAX_PAGE_CHARS:
        clean = clean[:_MAX_PAGE_CHARS]

    api_key = _clean_key(api_key)
    model_id = model_to_ask(_resolve_model(model, DEFAULT_TRIPLE_MODEL))
    body = {
        "contents": [{"parts": [{"text": _TRIPLE_PROMPT + clean}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": _TRIPLE_SCHEMA,
        },
    }
    try:
        payload = _post_json(
            _GENERATE_URL.format(model=model_id), body, api_key, timeout=timeout
        )
    except GeminiHTTPError as exc:
        # The model was retired or the key cannot use it: try the best one it has.
        # If it is only overloaded, the light one will do.
        other = replacement_model(api_key, model_id) if exc.code == 404 else \
            BACKUP_MODEL if use_backup(model_id, exc.code) else None
        if other is None:
            raise
        payload = _post_json(
            _GENERATE_URL.format(model=other), body, api_key, timeout=timeout
        )
    return _parse_triple_payload(payload)


def embed_texts(
    texts,
    *,
    api_key,
    model=None,
    task_type: str = "RETRIEVAL_DOCUMENT",
    timeout: float = 120,
) -> np.ndarray:
    """Turn texts into vectors, one row for each.

    ``task_type`` is ``RETRIEVAL_DOCUMENT`` for nodes and ``RETRIEVAL_QUERY`` for a question,
    which gives better matches. ``model`` usually comes from :func:`_pick_embedding_model`.
    """
    if not is_configured(api_key):
        raise RuntimeError(
            "Knowledge-graph search needs a Gemini API key but none was provided."
        )
    items = [str(t or "") for t in texts]
    if not items:
        return np.zeros((0, 0), dtype=np.float32)

    api_key = _clean_key(api_key)
    model_id = _resolve_model(model, DEFAULT_EMBED_MODEL)
    wire_model = "models/" + model_id
    batch_url = _BATCH_EMBED_URL.format(model=model_id)
    single_url = _EMBED_URL.format(model=model_id)

    vectors: list = []
    use_batch = True
    for start in range(0, len(items), _EMBED_BATCH):
        chunk = items[start:start + _EMBED_BATCH]
        if use_batch:
            body = {"requests": [_embed_item(wire_model, t, task_type) for t in chunk]}
            try:
                payload = _post_json(batch_url, body, api_key, timeout=timeout)
                vectors.extend(_parse_embed_payload(payload, len(chunk)))
                continue
            except GeminiHTTPError as exc:
                # This model takes only one text at a time.
                if exc.code != 404:
                    raise
                use_batch = False
        for t in chunk:
            payload = _post_json(single_url, _embed_item(wire_model, t, task_type),
                                 api_key, timeout=timeout)
            vectors.append(_parse_single_embed_payload(payload))

    return np.asarray(vectors, dtype=np.float32)


# The graph
def _norm_key(name: str) -> str:
    """Names that differ only in case or spaces are the same node."""
    return re.sub(r"\s+", " ", str(name or "").strip()).casefold()


_WORD_RE = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)


def _tokens(text: str) -> set:
    return {t for t in _WORD_RE.findall(str(text or "").casefold()) if len(t) > 1}


@dataclass
class KnowledgeGraph:
    """The facts of one document, kept in memory together with its ``Job``.

    Entities are the nodes. Triples are the edges, and each knows its page. The browser only
    gets what the ``to_...`` methods return.
    """

    # Lists by node id
    nodes: list = field(default_factory=list)        # [{name, type, pages, degree}]
    triples: list = field(default_factory=list)      # [{subject_id, predicate, object_id, subject, object, page}]
    adjacency: dict = field(default_factory=dict)     # node_id -> [(neighbor_id, triple_index)]
    _index: dict = field(default_factory=dict, repr=False)  # norm_key -> node_id
    vectors: Optional[np.ndarray] = field(default=None, repr=False)  # one row for each node
    embed_model: Optional[str] = None
    # How the build went, so that the page can say what is missing
    pages_built: int = 0      # pages that were read
    pages_failed: int = 0     # pages that Gemini failed on
    embed_error: Optional[str] = None  # why there are no vectors

    # Building
    def _add_node(self, name: str, etype: str = "OTHER", page: Optional[int] = None) -> int:
        key = _norm_key(name)
        if not key:
            return -1
        nid = self._index.get(key)
        if nid is None:
            nid = len(self.nodes)
            self._index[key] = nid
            self.nodes.append(
                {"name": str(name).strip(), "type": (etype or "OTHER"), "pages": [], "degree": 0}
            )
            self.adjacency[nid] = []
        node = self.nodes[nid]
        # A later mention may know the type.
        if (not node["type"] or node["type"] == "OTHER") and etype and etype != "OTHER":
            node["type"] = etype
        if page is not None and page not in node["pages"]:
            node["pages"].append(page)
        return nid

    def _add_triple(self, subject: str, predicate: str, obj: str, page: Optional[int]) -> None:
        s_id = self._add_node(subject, page=page)
        o_id = self._add_node(obj, page=page)
        if s_id < 0 or o_id < 0 or s_id == o_id:
            return
        tindex = len(self.triples)
        self.triples.append(
            {
                "subject_id": s_id,
                "object_id": o_id,
                "predicate": str(predicate).strip(),
                "subject": self.nodes[s_id]["name"],
                "object": self.nodes[o_id]["name"],
                "page": page,
            }
        )
        # Can be followed both ways. The triple knows which way it points.
        self.adjacency[s_id].append((o_id, tindex))
        self.adjacency[o_id].append((s_id, tindex))
        self.nodes[s_id]["degree"] += 1
        self.nodes[o_id]["degree"] += 1

    def _node_embed_text(self, nid: int) -> str:
        """What is embedded for a node: its name, its type and a few of its facts."""
        node = self.nodes[nid]
        bits = ["{} ({})".format(node["name"], node["type"])]
        ctx = [
            "{} {} {}".format(t["subject"], t["predicate"], t["object"])
            for _, tindex in self.adjacency[nid][:3]
            for t in (self.triples[tindex],)
        ]
        if ctx:
            bits.append(". ".join(ctx))
        return ". ".join(bits)

    def set_vectors(self, vectors: Optional[np.ndarray], model: Optional[str] = None) -> None:
        """Set the vectors of the nodes, scaled to length 1."""
        if vectors is None or getattr(vectors, "size", 0) == 0:
            self.vectors = None
            return
        v = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = v / norms
        self.embed_model = model

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.triples)

    @property
    def has_vectors(self) -> bool:
        return self.vectors is not None and self.vectors.shape[0] == len(self.nodes)

    # Searching
    def _semantic_scores(self, query: str, query_vec: Optional[np.ndarray]):
        """How well each node fits the query (0 to 1), and whether vectors were used for it.

        Without vectors, or if the one of the query has another length, shared words count.
        """
        n = len(self.nodes)
        if n == 0:
            return np.zeros((0,), dtype=np.float32), False
        if self.has_vectors and query_vec is not None and getattr(query_vec, "size", 0):
            q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            qn = np.linalg.norm(q)
            if qn > 0 and q.shape[0] == self.vectors.shape[1]:
                sims = self.vectors @ (q / qn)  # cosine
                return ((sims + 1.0) / 2.0).astype(np.float32), True  # -1..1 to 0..1
        # Shared words
        q_tokens = _tokens(query)
        scores = np.zeros((n,), dtype=np.float32)
        if not q_tokens:
            return scores, False
        for i, node in enumerate(self.nodes):
            nt = _tokens(node["name"])
            if nt:
                scores[i] = len(q_tokens & nt) / float(len(q_tokens | nt))
        return scores, False

    def _multi_source_paths(self, seeds: list, hops: int) -> dict:
        """The shortest way from the nearest of ``seeds`` to every node within ``hops`` steps.

        Returns ``{node_id: (steps, seed_id, [triple_index, ...])}``.
        """
        result: dict = {}
        prev: dict = {}
        queue: deque = deque()
        for s in seeds:
            if s not in result:
                result[s] = (0, s, [])
                queue.append(s)
        while queue:
            u = queue.popleft()
            dist, src, _ = result[u]
            if dist >= hops:
                continue
            for nb_id, tindex in self.adjacency.get(u, []):
                if nb_id not in result:
                    prev[nb_id] = (u, tindex)
                    result[nb_id] = (dist + 1, src, [])
                    queue.append(nb_id)
        # Walk back from each node to its seed.
        for nid in list(result.keys()):
            dist, src, _ = result[nid]
            chain = []
            cur = nid
            while cur in prev:
                u, tindex = prev[cur]
                chain.append(tindex)
                cur = u
            chain.reverse()
            result[nid] = (dist, src, chain)
        return result

    def search(
        self,
        query: str,
        *,
        api_key=None,
        query_vec: Optional[np.ndarray] = None,
        embed_model=None,
        top_k: int = 6,
        hops: int = 2,
        max_results: int = 10,
        timeout: float = 60,
    ) -> dict:
        """Answer a query from the graph.

        The ``top_k`` nodes that fit best are the seeds. From there up to ``hops`` facts are
        followed, and everything reached is ranked by how well it fits and how near it is. Each
        answer has the chain of facts that led to it, with their pages.

        Nodes are compared by meaning if there is a ``query_vec``, or an ``api_key`` to get one,
        and by shared words otherwise.
        """
        query = str(query or "").strip()
        out = {
            "query": query,
            "answers": [],
            "seeds": [],
            "triples": [],
            "mode": "lexical",
        }
        if not query or not self.nodes:
            return out

        # If the query cannot be embedded, the search goes on by words.
        if query_vec is None and self.has_vectors and is_configured(api_key):
            try:
                mat = embed_texts(
                    [query],
                    api_key=api_key,
                    model=embed_model or self.embed_model,
                    task_type="RETRIEVAL_QUERY",
                    timeout=timeout,
                )
                if mat.size:
                    query_vec = mat[0]
            except RuntimeError:
                query_vec = None

        sem, used_vectors = self._semantic_scores(query, query_vec)
        out["mode"] = "semantic" if used_vectors else "lexical"
        if sem.size == 0 or float(sem.max()) <= 0:
            return out

        # Where to start
        order = np.argsort(-sem)
        seeds = [int(i) for i in order[:max(1, top_k)] if sem[int(i)] > 0]
        out["seeds"] = [self.nodes[i]["name"] for i in seeds]

        reach = self._multi_source_paths(seeds, hops=max(0, hops))

        # Everything within reach
        W_SEM, W_GRAPH, DECAY = 0.6, 0.4, 0.55
        scored = []
        for nid, (dist, src, chain) in reach.items():
            sim = float(sem[nid])
            graph_term = float(sem[src]) * (DECAY ** dist)
            score = W_SEM * sim + W_GRAPH * graph_term
            scored.append((score, dist, nid, src, chain))
        scored.sort(key=lambda x: (-x[0], x[1]))

        used_triples: dict = {}
        for score, dist, nid, src, chain in scored[:max(1, max_results)]:
            node = self.nodes[nid]
            path_triples = [self._triple_view(t) for t in chain]
            path_pages = sorted({t["page"] for t in path_triples if t["page"] is not None})
            # A seed has no path, so show some of its own facts.
            fact_idx = [tindex for _, tindex in self.adjacency.get(nid, [])][:6]
            facts = [self._triple_view(t) for t in fact_idx]
            for t in list(chain) + fact_idx:
                used_triples[t] = self._triple_view(t)
            out["answers"].append(
                {
                    "entity": node["name"],
                    "type": node["type"],
                    "score": round(float(score), 4),
                    "similarity": round(float(sem[nid]), 4),
                    "hops": int(dist),
                    "pages": sorted(node["pages"]),
                    "path": path_triples,
                    "path_pages": path_pages,
                    "facts": facts,
                }
            )

        # All facts used above, each of them once
        out["triples"] = list(used_triples.values())
        return out

    def _triple_view(self, tindex: int) -> dict:
        t = self.triples[tindex]
        return {
            "subject": t["subject"],
            "predicate": t["predicate"],
            "object": t["object"],
            "page": t["page"],
        }

    # For the browser and for the download
    def to_viz_dict(self, max_nodes: int = 120) -> dict:
        """Nodes and edges for the drawing.

        At most ``max_nodes``, those with the most connections. Says how many were left out.
        """
        order = sorted(
            range(len(self.nodes)), key=lambda i: self.nodes[i]["degree"], reverse=True
        )
        keep = set(order[:max_nodes])
        nodes = [
            {
                "id": i,
                "name": self.nodes[i]["name"],
                "type": self.nodes[i]["type"],
                "pages": sorted(self.nodes[i]["pages"]),
                "degree": self.nodes[i]["degree"],
            }
            for i in sorted(keep)
        ]
        edges = [
            {
                "source": t["subject_id"],
                "target": t["object_id"],
                "predicate": t["predicate"],
                "page": t["page"],
            }
            for t in self.triples
            if t["subject_id"] in keep and t["object_id"] in keep
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": len(self.nodes),
            "total_edges": len(self.triples),
            "truncated": len(self.nodes) > len(keep),
        }

    def to_export_dict(self) -> dict:
        """The whole graph, for the .kg.json download."""
        return {
            "entities": [
                {"name": n["name"], "type": n["type"], "pages": sorted(n["pages"])}
                for n in self.nodes
            ],
            "triples": [self._triple_view(i) for i in range(len(self.triples))],
            "node_count": len(self.nodes),
            "triple_count": len(self.triples),
            "embed_model": self.embed_model,
        }


def build_graph(
    pages,
    *,
    api_key,
    triple_model=None,
    embed_model=None,
    max_pages: Optional[int] = None,
    embed: bool = True,
    timeout: float = 120,
) -> KnowledgeGraph:
    """Build the graph of a document.

    ``pages`` is a list of ``(page_number, text)``, of which at most ``max_pages`` are sent.
    Without ``embed``, the graph can only be searched by words.

    A page that fails is skipped and counted in ``pages_failed``. If all of them fail, a
    RuntimeError says why. If only the vectors fail, the graph is kept and ``embed_error`` is
    set.
    """
    if not is_configured(api_key):
        raise RuntimeError(
            "Building a knowledge graph needs a Gemini API key. Enter your free "
            "key from https://aistudio.google.com/, or use the demo key."
        )

    usable = [(int(pn), str(txt or "")) for pn, txt in pages if str(txt or "").strip()]
    if max_pages is not None and max_pages > 0:
        usable = usable[:max_pages]

    graph = KnowledgeGraph()
    last_error: Optional[Exception] = None

    # Ask for the pages side by side, but add them in page order, so that the same document
    # always gives the same graph.
    def _extract_one(text):
        return extract_triples(text, api_key=api_key, model=triple_model, timeout=timeout)

    futures = [(page_no, _EXTRACT_POOL.submit(_extract_one, text)) for page_no, text in usable]
    results: dict = {}
    for page_no, fut in futures:
        # One page that is refused must not cost the others.
        try:
            results[page_no] = fut.result()
        except RuntimeError as exc:
            results[page_no] = exc
            last_error = exc

    for page_no, _text in usable:
        data = results.get(page_no)
        if not isinstance(data, dict):  # skipped
            graph.pages_failed += 1
            continue
        graph.pages_built += 1
        # Entities first, because they bring the types.
        for e in data.get("entities", []):
            graph._add_node(e["name"], e.get("type", "OTHER"), page=page_no)
        for t in data.get("triples", []):
            graph._add_triple(t["subject"], t["predicate"], t["object"], page=page_no)

    # Then it is the key, the quota or the connection. An empty graph would look as if the
    # document had no facts.
    if usable and graph.pages_failed == len(usable):
        raise last_error or RuntimeError(
            "Knowledge-graph extraction failed for every page."
        )

    if embed and graph.num_nodes:
        # Without vectors the graph can still be searched by words. It would be a pity to lose
        # the facts, which took most of the requests.
        try:
            resolved = _pick_embedding_model(api_key, embed_model, timeout=min(timeout, 30))
            node_texts = [graph._node_embed_text(i) for i in range(graph.num_nodes)]
            vectors = embed_texts(
                node_texts,
                api_key=api_key,
                model=resolved,
                task_type="RETRIEVAL_DOCUMENT",
                timeout=timeout,
            )
            graph.set_vectors(vectors, model=resolved)
        except RuntimeError as exc:
            graph.embed_error = str(exc)
            # Google retired the model since it was looked up. Forget it, so that the next build
            # looks again. Not for a used-up quota, and not for a model the caller chose.
            if (
                isinstance(exc, GeminiHTTPError)
                and exc.code == 404
                and not embed_model
            ):
                key_hash = hashlib.sha256(
                    _clean_key(api_key).encode("utf-8")
                ).hexdigest()
                _EMBED_MODEL_RESOLVED.pop(key_hash, None)

    return graph
