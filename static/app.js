"use strict";

/* Local PDF Extractor - page logic. No dependencies.

   One tab holds one live connection to the server (EventSource) that carries the
   updates for all of its files. The tab's id is kept in sessionStorage, so after
   a refresh the server sends everything back. */

(function () {
  // ---------- Basics ----------
  const $ = (id) => document.getElementById(id);
  const LOW = 0.85;                 // OCR lines below this are marked "to check"
  const FINISHED = ["done", "error", "cancelled"];

  const store = {
    get(area, key) { try { return area.getItem(key) || ""; } catch (_) { return ""; } },
    set(area, key, value) { try { area.setItem(key, value); } catch (_) {} },
  };

  function newId() {
    const b = new Uint8Array(16);
    crypto.getRandomValues(b);
    return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  }

  const client = store.get(sessionStorage, "pdfx_client") || newId();
  store.set(sessionStorage, "pdfx_client", client);

  function make(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-" + name);
    svg.appendChild(use);
    return svg;
  }

  const plural = (n, one, many) => n + " " + (n === 1 ? one : many || one + "s");

  function fromTemplate(id) {
    const root = $(id).content.firstElementChild.cloneNode(true);
    const el = { root };
    root.querySelectorAll("[data-r]").forEach((n) => { el[n.dataset.r] = n; });
    return el;
  }

  async function api(method, url, body) {
    const opts = { method };
    if (body instanceof FormData) opts.body = body;
    else if (body !== undefined) {
      opts.headers = { "Content-Type": "application/json" };
      opts.body = JSON.stringify(body);
    }
    let res;
    try {
      res = await fetch(url, opts);
    } catch (_) {
      const err = new Error("The app is not answering. Is it still running?");
      err.offline = true;
      throw err;
    }
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      const err = new Error(typeof data.detail === "string" ? data.detail : "Something went wrong (" + res.status + ").");
      err.status = res.status;
      err.code = data.code;
      throw err;
    }
    return res;
  }

  const jobUrl = (file, rest) => "/api/jobs/" + encodeURIComponent(file.id) + (rest || "");

  let toastTimer = null;
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), Math.max(2200, msg.length * 55));
  }

  function explain(message) {
    const d = String(message || "");
    if (/^corrupt/i.test(d)) return "This file is damaged or is not a PDF or picture, so it could not be opened.";
    if (/job not found/i.test(d)) return "The app has let go of this file (it was restarted, or the page had been closed for too long). Add it again to continue.";
    return d;
  }

  // ---------- Theme ----------
  $("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    store.set(localStorage, "theme", next);
    files.forEach((f) => { if (f.graph && !f.el.kgVizWrap.hidden) drawGraph(f); });
  });

  $("settingsBtn").addEventListener("click", () => {
    const open = document.body.classList.toggle("settings-open");
    $("settingsBtn").setAttribute("aria-expanded", String(open));
    if (open) $("settings").scrollIntoView({ block: "start" });
  });

  // ---------- Settings ----------
  const KEY_LS = "pdfx_gemini_key", MODEL_LS = "pdfx_gemini_model", LANG_LS = "pdfx_lang";
  let caps = { handwriting: false, online_demo: false, languages: [], max_upload_mb: 200 };

  function setModels(list, recommended) {
    const sel = $("onlineModel");
    const saved = store.get(localStorage, MODEL_LS);
    sel.replaceChildren(new Option("Best available (recommended)", ""));
    list.forEach((m) => sel.add(new Option(m + (m === recommended ? " (best)" : ""), m)));
    sel.value = list.includes(saved) ? saved : "";
  }

  const mode = () => document.querySelector('input[name="mode"]:checked').value;

  function langHint() {
    const l = caps.languages.find((x) => x.code === $("langSelect").value);
    $("langHint").hidden = !(l && l.download);
  }

  function initSettings() {
    $("onlineKey").value = store.get(localStorage, KEY_LS);
    setModels([], "");
    $("onlineKey").addEventListener("input", () => {
      store.set(localStorage, KEY_LS, $("onlineKey").value.trim());
      keyStatus("", "");
    });
    $("onlineModel").addEventListener("change", () => store.set(localStorage, MODEL_LS, $("onlineModel").value));
    $("onlineCheck").addEventListener("click", checkKey);
    $("langSelect").addEventListener("change", () => {
      store.set(localStorage, LANG_LS, $("langSelect").value);
      langHint();
    });
    document.querySelectorAll('input[name="mode"]').forEach((r) =>
      r.addEventListener("change", () => { $("modeHint").hidden = mode() !== "fast"; }));
    fetch("/api/capabilities").then((r) => r.json()).then((c) => {
      caps = c;
      const sel = $("langSelect");
      sel.replaceChildren(...c.languages.map((l) => new Option(l.label, l.code)));
      const saved = store.get(localStorage, LANG_LS);
      sel.value = c.languages.some((l) => l.code === saved) ? saved : "en";
      langHint();
      $("handwritingRow").hidden = !c.handwriting;
      $("onlineDemoNote").hidden = !c.online_demo;
    }).catch(() => {});
  }

  function keyStatus(msg, kind) {
    $("onlineStatus").textContent = msg;
    $("onlineStatus").className = "online-status" + (kind ? " " + kind : "");
  }

  async function checkKey() {
    const key = $("onlineKey").value.trim();
    if (!key) return keyStatus("Paste a key first.", "bad");
    const btn = $("onlineCheck");
    btn.disabled = true;
    keyStatus("Checking…", "");
    const form = new FormData();
    form.append("api_key", key);
    try {
      const data = await (await api("POST", "/api/online/validate", form)).json();
      setModels(data.supported || [], data.recommended);
      keyStatus("Key works", "good");
    } catch (err) {
      keyStatus(err.message.length > 140 ? err.message.slice(0, 140) + "…" : err.message, "bad");
    } finally {
      btn.disabled = false;
    }
  }

  const geminiKey = () => $("onlineKey").value.trim();
  const haveGemini = () => !!geminiKey() || caps.online_demo;

  // ---------- Menus ----------
  const menu = $("menu");
  let menuOwner = null;

  function openMenu(button, items) {
    if (menuOwner === button) return closeMenu(true);
    closeMenu(false);
    menuOwner = button;
    button.setAttribute("aria-expanded", "true");
    menu.replaceChildren(...items.map((it) => {
      const b = make("button", "menu-item");
      b.type = "button";
      b.setAttribute("role", "menuitem");
      b.appendChild(make("span", "menu-title", it.title));
      if (it.note) b.appendChild(make("span", "menu-note", it.note));
      b.disabled = !!it.disabled;
      b.addEventListener("click", () => { closeMenu(true); it.run(); });
      return b;
    }));
    menu.hidden = false;
    const r = button.getBoundingClientRect(), w = menu.offsetWidth, h = menu.offsetHeight;
    const vw = document.documentElement.clientWidth, vh = window.innerHeight;
    menu.style.left = Math.max(8, Math.min(r.right - w, vw - w - 8)) + "px";
    const below = r.bottom + 6;
    menu.style.top = (below + h > vh - 8 && r.top - h - 6 > 8 ? r.top - h - 6 : Math.min(below, Math.max(8, vh - h - 8))) + "px";
    const first = menu.querySelector("button:not(:disabled)");
    if (first) first.focus({ preventScroll: true });
  }

  function closeMenu(refocus) {
    if (!menuOwner) return;
    menuOwner.setAttribute("aria-expanded", "false");
    if (refocus) menuOwner.focus({ preventScroll: true });
    menuOwner = null;
    menu.hidden = true;
  }

  document.addEventListener("pointerdown", (e) => {
    if (menuOwner && !menu.contains(e.target) && !menuOwner.contains(e.target)) closeMenu(false);
  });
  window.addEventListener("scroll", () => closeMenu(false), { passive: true });
  window.addEventListener("resize", () => closeMenu(false));
  menu.addEventListener("keydown", (e) => {
    const items = Array.from(menu.querySelectorAll("button:not(:disabled)"));
    const i = items.indexOf(document.activeElement);
    if (e.key === "Escape") { e.preventDefault(); closeMenu(true); }
    else if (e.key === "Tab") closeMenu(false);
    else if (e.key === "ArrowDown") { e.preventDefault(); items[(i + 1) % items.length].focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
  });

  // ---------- Files ----------
  // file: { id, name, total, processed, status, rev, removeHeaders, pages: Map, el, source? }
  const files = new Map();
  const list = () => Array.from(files.values());
  const ready = () => list().filter((f) => f.id && f.pages.size);

  function addCard(name) {
    const el = fromTemplate("fileTpl");
    const file = {
      key: newId(), id: null, name, total: 0, processed: 0, status: "pending", rev: -1,
      removeHeaders: true, headerLines: 0, hidden: 0, pages: new Map(), el, times: [], graph: null,
    };
    el.name.textContent = name;
    el.name.title = name;
    el.cancel.addEventListener("click", () => stopFile(file));
    el.remove.addEventListener("click", () => removeFile(file));
    el.download.addEventListener("click", () => openMenu(el.download, downloadItems([file])));
    el.headers.addEventListener("click", () => toggleHeaders(file));
    el.review.addEventListener("click", () => startReview(file));
    el.unlock.addEventListener("submit", (e) => { e.preventDefault(); unlock(file); });
    setupGraph(file);
    files.set(file.key, file);
    $("filesContainer").appendChild(el.root);
    layoutChanged();
    return file;
  }

  function layoutChanged() {
    const any = files.size > 0;
    $("emptyState").hidden = any;
    $("toolbar").hidden = !any;
    const several = files.size > 1;
    list().forEach((f) => { f.el.download.hidden = !several || !f.pages.size; });
    const some = ready().length > 0;
    $("downloadBtn").disabled = !some;
    $("copyAllBtn").disabled = !some;
  }

  function setStatus(file, status) {
    file.status = status;
    const el = file.el, busy = status === "pending" || status === "processing";
    el.dot.className = "status-dot " + status;
    el.cancel.hidden = !busy || !file.id;
    el.progress.hidden = !busy;
    el.kgPanel.hidden = status !== "done" || !Array.from(file.pages.values()).some((p) => p.text.trim());
    refreshFile(file);
    layoutChanged();
  }

  function timeLeft(file) {
    const t = file.times;
    if (t.length < 3 || file.processed >= file.total) return "";
    const n = Math.min(8, t.length - 1);
    const per = (t[t.length - 1] - t[t.length - 1 - n]) / n;
    const s = Math.round(per * (file.total - file.processed) / 1000);
    if (s < 8) return "";
    return s < 90 ? ", about " + Math.ceil(s / 10) * 10 + " seconds left" : ", about " + Math.round(s / 60) + " minutes left";
  }

  function refreshFile(file) {
    const el = file.el;
    const pages = Array.from(file.pages.values());
    const label = {
      pending: file.id ? "Waiting" : "Opening",
      processing: "Reading page " + Math.min(file.processed + 1, file.total) + " of " + file.total + timeLeft(file),
      done: "Ready", error: "Could not be read", cancelled: "Stopped",
    }[file.status];
    if (el.status.textContent !== label) el.status.textContent = label;
    el.fill.style.width = (file.total ? Math.round((file.processed / file.total) * 100) : 0) + "%";

    const facts = [];
    if (file.total) facts.push(plural(file.total, "page"));
    if (file.status === "cancelled" && file.processed < file.total) facts.push("only " + file.processed + " read");
    const ocr = pages.filter((p) => ["ocr", "mixed"].includes(p.data.source)).length;
    if (ocr) facts.push(ocr === file.total ? "read by OCR" : ocr + " read by OCR");
    const tables = pages.reduce((n, p) => n + (p.data.tables || 0), 0);
    if (tables) facts.push(plural(tables, "table"));
    const bad = pages.filter((p) => p.data.status === "error").length;
    if (bad) facts.push(plural(bad, "page") + " failed");
    el.facts.textContent = facts.join(" · ");
    el.info.hidden = !file.total;

    file.hidden = pages.reduce((n, p) => n + (p.data.hidden || 0), 0);
    const finished = FINISHED.includes(file.status);
    el.headers.hidden = !finished || !(file.removeHeaders ? file.hidden : file.headerLines);
    el.headers.textContent = file.removeHeaders
      ? plural(file.hidden, "repeated header line") + " hidden. Show"
      : "Hide repeated headers";

    const doubt = pages.reduce((n, p) => n + p.low.length, 0);
    el.review.hidden = !doubt;
    el.review.textContent = "Check " + plural(doubt, "line");
  }

  // ---------- Adding files ----------
  function addFiles(chosen) {
    const all = Array.from(chosen);
    const good = all.filter((f) => /^(application\/pdf|image\/)/.test(f.type) || /\.(pdf|jpe?g|png|tiff?|bmp|webp|gif|heic|heif)$/i.test(f.name));
    if (all.length && !good.length) return toast("Only PDFs and pictures can be read.");
    if (good.length < all.length) toast(plural(all.length - good.length, "file") + " skipped: only PDFs and pictures can be read.");
    good.forEach((f) => {
      const file = addCard(f.name);
      file.source = f;
      if (f.size > caps.max_upload_mb * 1024 * 1024) {
        return failFile(file, "This file is over the " + caps.max_upload_mb + " MB limit.");
      }
      setStatus(file, "pending");
      queue.push(() => upload(file, ""));
    });
    pump();
  }

  // A few uploads at a time, so a big drop leaves connections free for clicks.
  const queue = [];
  let uploading = 0;
  function pump() {
    while (uploading < 2 && queue.length) {
      uploading++;
      queue.shift()().finally(() => { uploading--; pump(); });
    }
  }

  async function upload(file, password) {
    if (file.removed) return;
    const online = $("onlineToggle").checked;
    const form = new FormData();
    form.append("file", file.source, file.name);
    form.append("client", client);
    form.append("mode", mode());
    form.append("lang", $("langSelect").value);
    form.append("online", online);
    form.append("online_key", online ? geminiKey() : "");
    form.append("online_model", $("onlineModel").value);
    form.append("handwriting", $("handwritingToggle").checked);
    form.append("force_ocr", $("forceOcrToggle").checked);
    form.append("remove_headers", $("removeHeadersToggle").checked);
    if (password) form.append("password", password);
    file.removeHeaders = $("removeHeadersToggle").checked;
    let data;
    try {
      data = await (await api("POST", "/api/upload", form)).json();
    } catch (err) {
      if (err.code && err.code.startsWith("password")) return askPassword(file, err.code === "password_wrong");
      return failFile(file, explain(err.message));
    }
    if (file.removed) {
      fetch("/api/jobs/" + encodeURIComponent(data.job_id), { method: "DELETE" }).catch(() => {});
      return;
    }
    file.id = data.job_id;
    file.source = null;
    file.total = data.total_pages;
    file.el.unlock.hidden = true;
    // Updates may have arrived on the live connection before this reply did.
    const early = waiting.get(file.id) || [];
    waiting.delete(file.id);
    setStatus(file, "processing");
    early.forEach(onEvent);
  }

  function askPassword(file, wrong) {
    file.el.unlock.hidden = false;
    file.el.unlockLabel.textContent = wrong
      ? "That password did not work. Try again."
      : "This PDF is locked. Enter its password to open it.";
    file.el.dot.className = "status-dot cancelled";
    file.el.progress.hidden = true;
    file.el.status.textContent = "Locked";
    file.el.password.value = "";
    file.el.password.focus();
  }

  function unlock(file) {
    const pw = file.el.password.value;
    if (!pw) return;
    file.el.unlock.hidden = true;
    setStatus(file, "pending");
    queue.unshift(() => upload(file, pw));
    pump();
  }

  function failFile(file, message) {
    file.el.error.hidden = false;
    file.el.error.textContent = message;
    setStatus(file, "error");
  }

  async function stopFile(file) {
    file.el.cancel.disabled = true;
    file.el.status.textContent = "Stopping";
    try { await api("POST", jobUrl(file, "/cancel")); } catch (err) {
      toast(explain(err.message));
      file.el.cancel.disabled = false;
    }
  }

  function removeFile(file) {
    const work = Array.from(file.pages.values()).filter((p) => p.data.edited || !p.el.editor.hidden).length;
    if (work && !window.confirm("Remove " + file.name + "? Your changes to " + plural(work, "page") + " will be lost.")) return;
    file.removed = true;
    if (file.id) fetch(jobUrl(file), { method: "DELETE" }).catch(() => {});
    file.el.root.remove();
    files.delete(file.key);
    layoutChanged();
    updateMatches();
  }

  async function toggleHeaders(file) {
    const form = new FormData();
    form.append("remove", !file.removeHeaders);
    try { await api("POST", jobUrl(file, "/headers"), form); } catch (err) { toast(explain(err.message)); }
  }

  // ---------- Live connection ----------
  const waiting = new Map(); // events for uploads whose reply has not arrived yet
  let source = null, retry = 0;

  function connect() {
    if (source) source.close();
    const have = list().filter((f) => f.id && f.rev >= 0).map((f) => f.id + ":" + f.rev).join(",");
    source = new EventSource("/api/stream?client=" + client + (have.length < 7500 ? "&have=" + have : ""));
    source.onopen = () => { retry = 0; };
    source.onmessage = (e) => {
      let data;
      try { data = JSON.parse(e.data); } catch (_) { return; }
      onEvent(data);
    };
    source.onerror = () => {
      source.close();
      retry++;
      setTimeout(connect, Math.min(15000, 500 * 2 ** retry));
    };
  }

  function byId(id) { return list().find((f) => f.id === id); }

  function onEvent(ev) {
    if (ev.type === "snapshot") return restore(ev.job);
    if (ev.type === "ready") {
      // Files this tab shows that the server no longer has.
      list().forEach((f) => {
        if (f.id && !ev.jobs.includes(f.id) && !FINISHED.includes(f.status)) {
          failFile(f, "The app was restarted while reading this file. Add it again.");
        }
      });
      return;
    }
    const file = byId(ev.job_id);
    if (!file) {
      const q = waiting.get(ev.job_id) || [];
      q.push(ev);
      waiting.set(ev.job_id, q);
      if (waiting.size > 60) waiting.delete(waiting.keys().next().value);
      return;
    }
    if (typeof ev.rev === "number") file.rev = ev.rev;
    if (ev.type === "progress") {
      if (ev.processed > file.processed) file.times.push(performance.now());
      file.processed = ev.processed;
      file.total = ev.total;
      if (file.status === "pending") file.status = "processing";
      const first = !file.pages.size;
      applyPage(file, ev.page);
      if (first) layoutChanged();
      refreshFile(file);
    } else if (ev.type === "headers") {
      file.removeHeaders = ev.remove_headers;
      file.headerLines = ev.header_lines;
      refreshFile(file);
    } else if (ev.type === "error") {
      failFile(file, explain(ev.error));
    } else if (ev.type === "done" || ev.type === "cancelled") {
      setStatus(file, ev.type);
    }
    updateMatches(); // pages came or changed under a search that is already typed in
  }

  // The full state of a file: after a refresh, or after a lost connection.
  function restore(job) {
    let file = byId(job.job_id);
    if (!file) {
      if (uploading && !waiting.has(job.job_id) && list().some((f) => !f.id && f.name === job.filename)) {
        waiting.set(job.job_id, [{ type: "snapshot", job }]);
        return;
      }
      file = addCard(job.filename);
      file.id = job.job_id;
    }
    file.rev = job.rev;
    file.total = job.total_pages;
    file.processed = job.processed_pages;
    file.removeHeaders = job.remove_headers;
    file.headerLines = job.header_lines;
    job.pages.forEach((p) => { if (p.status !== "pending") applyPage(file, p); });
    if (job.status === "error") failFile(file, explain(job.error));
    else setStatus(file, job.status);
    updateMatches();
  }

  // ---------- Pages ----------
  const BADGES = {
    text: ["Exact text", "exact", "Copied from the PDF's own text."],
    mixed: ["Text + OCR", "ocr", "The page's own text, plus pictures read by OCR."],
    ocr: ["OCR", "ocr", "Read from the page image."],
    stored: ["Stored text", "ocr", "Text another program had stored in this scan. It was not checked."],
    online: ["Gemini", "online", "Read by Google Gemini."],
    handwriting: ["Handwriting", "online", "Read by the offline handwriting model."],
    typed: ["Typed by you", "exact", "You typed the text of this page."],
    blank: ["Blank", "blank", "Nothing is printed on this page."],
  };

  function applyPage(file, data) {
    let page = file.pages.get(data.page);
    if (!page) {
      page = buildPage(file, data.page);
      file.pages.set(data.page, page);
      // Pages nearly always arrive in order, so look from the end.
      let after = file.el.pages.lastElementChild;
      while (after && Number(after.dataset.n) > data.page) after = after.previousElementSibling;
      if (after) after.after(page.el.root); else file.el.pages.prepend(page.el.root);
    }
    page.data = data;
    page.text = data.status === "done" ? data.text || "" : "";
    page.lines = data.status === "done" && data.lines ? data.lines : null;
    page.low = page.lines ? page.lines.map((l, i) => i).filter((i) => {
      const l = page.lines[i];
      return typeof l.confidence === "number" && l.confidence < LOW && l.text.trim();
    }) : [];

    const el = page.el;
    let badge = BADGES[data.source] || ["", "blank", ""];
    if (data.status === "error") badge = ["Not read", "error", ""];
    if (data.busy) badge = ["Reading…", "blank", ""];
    let label = badge[0];
    if (!data.busy && (data.source === "ocr" || data.source === "mixed") && typeof data.confidence === "number") {
      label += " " + Math.round(data.confidence * 100) + "%";
    }
    if (data.edited && !data.busy) label += ", edited";
    el.badge.textContent = label;
    el.badge.className = "badge " + badge[1];
    el.badge.title = badge[2];
    el.toCheck.hidden = !page.low.length || data.busy;
    el.toCheck.textContent = page.low.length + " to check";
    el.note.hidden = !data.note;
    el.note.textContent = data.note || "";
    const off = data.busy || data.status !== "done";
    el.edit.disabled = data.busy;
    el.copy.disabled = off;
    el.redo.disabled = data.busy;
    el.root.classList.toggle("busy", !!data.busy);
    renderText(page);
  }

  function buildPage(file, number) {
    const el = fromTemplate("pageTpl");
    const page = { file, number, el, data: {}, text: "", lines: null, low: [], hits: 0 };
    el.root.dataset.n = number;
    el.num.textContent = "Page " + number;
    el.copy.addEventListener("click", () => copyText(page.text));
    el.original.addEventListener("click", () => toggleOriginal(page));
    el.edit.addEventListener("click", () => openEditor(page));
    el.editCancel.addEventListener("click", () => closeEditor(page));
    el.editSave.addEventListener("click", () => saveEditor(page));
    el.textarea.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); if (el.textarea.value === page.editing) closeEditor(page); }
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); saveEditor(page); }
    });
    el.textarea.addEventListener("input", () => fitEditor(el.textarea));
    el.toCheck.addEventListener("click", () => startReview(file, number));
    el.redo.addEventListener("click", () => openMenu(el.redo, redoItems(page)));
    return page;
  }

  function redoItems(page) {
    const items = [
      { title: "From the page image", note: (document.documentElement.hasAttribute("data-hosted") ? "Without Gemini" : "On this computer") + ", in the language chosen in Settings", run: () => redo(page, "ocr") },
      { title: "With Google Gemini", note: haveGemini() ? "Best for handwriting. Sends this page to Google" : "Add a free key under Settings first", disabled: !haveGemini(), run: () => redo(page, "online") },
    ];
    if (caps.handwriting) items.push({ title: "Offline handwriting model", note: "Slow. More whole words right on cursive, English only", run: () => redo(page, "handwriting") });
    items.push({ title: "As it was at first", note: "Undoes edits to this page", run: () => redo(page, "auto") });
    return items;
  }

  async function redo(page, method) {
    if (page.data.edited && !window.confirm("Reading page " + page.number + " again replaces the changes you made to it. Continue?")) return;
    const form = new FormData();
    form.append("method", method);
    if (method !== "auto") form.append("lang", $("langSelect").value);
    if (method === "online") {
      form.append("online_key", geminiKey());
      form.append("online_model", $("onlineModel").value);
    }
    try {
      await api("POST", jobUrl(page.file, "/pages/" + page.number + "/redo"), form);
    } catch (err) {
      toast(explain(err.message));
    }
  }

  // ----- text -----
  let query = null; // RegExp for the current search, or null
  let queryOnce = null; // the same without the "g" flag, for a yes/no test

  const put = (node, text) => node.appendChild(document.createTextNode(text));

  // Mark every match inside a node. A match may run across line breaks and
  // through several elements, so work on the joined text and mark each piece.
  function highlight(box) {
    const nodes = [], starts = [];
    let all = "", cell = null;
    const walk = document.createTreeWalker(box, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const here = walk.currentNode.parentNode.closest("td, th, .run");
      if (cell && here !== cell) all += "\n"; // cells and blocks are separate words
      cell = here;
      starts.push(all.length);
      nodes.push(walk.currentNode);
      all += walk.currentNode.data;
    }
    const found = Array.from(all.matchAll(query)).filter((m) => m[0]);
    // From the end, so that earlier positions stay valid while nodes are split.
    for (let k = found.length - 1, n = nodes.length - 1; k >= 0; k--) {
      const from = found[k].index, to = from + found[k][0].length;
      while (n > 0 && starts[n] >= to) n--;
      for (let i = n; i >= 0 && starts[i] + nodes[i].length > from; i--) {
        const a = Math.max(0, from - starts[i]), b = Math.min(nodes[i].length, to - starts[i]);
        if (a >= b) continue;
        // Split the text by hand. A Range for every match would stay alive, and the
        // browser corrects all of them on every later change: 30 pages froze for half
        // a minute.
        const hit = a ? nodes[i].splitText(a) : nodes[i];
        if (hit.length > b - a) hit.splitText(b - a);
        const mark = make("mark");
        if (starts[i] <= from) mark.dataset.first = ""; // one per match, for counting
        hit.replaceWith(mark);
        mark.appendChild(hit);
        // The text node now ends where the mark begins.
      }
    }
    return found.length;
  }

  function renderText(page) {
    const box = page.el.text, data = page.data;
    page.hits = 0;
    box.classList.remove("message");
    if (data.status === "error") {
      box.classList.add("message");
      box.replaceChildren(make("p", "", "This page could not be read: " + data.error), make("p", "hint", "Use Read again to try another way."));
      return;
    }
    if (!page.text.trim()) {
      box.classList.add("message");
      box.replaceChildren(make("p", "hint", data.busy ? "Reading this page again…" : "No text on this page."));
      return;
    }
    const frag = document.createDocumentFragment();
    if (!page.lines) {
      const block = make("div", "run");
      put(block, page.text);
      frag.appendChild(block);
    } else {
      let run = null, table = null, tableNo = null, headed = false;
      page.lines.forEach((ln, i) => {
        const low = page.low.includes(i);
        if (ln.cells && ln.table != null) {
          run = null;
          if (table === null || tableNo !== ln.table) {
            const wrap = make("div", "table-wrap");
            table = make("table", "grid");
            wrap.appendChild(table);
            frag.appendChild(wrap);
            tableNo = ln.table;
            headed = false;
          }
          const tr = make("tr");
          ln.cells.forEach((c) => {
            const cell = make(headed ? "td" : "th");
            if (/^[\s\d.,:%/()+\-₹$€£]*\d[\s\d.,:%/()+\-]*$/.test(c)) cell.className = "num";
            put(cell, c);
            tr.appendChild(cell);
          });
          headed = true;
          markLow(tr, page, i, low);
          table.appendChild(tr);
          return;
        }
        table = null;
        if (!run) { run = make("div", "run"); frag.appendChild(run); }
        else run.appendChild(document.createTextNode("\n"));
        if (low) {
          const s = make("span", "");
          put(s, ln.text);
          markLow(s, page, i, true);
          run.appendChild(s);
        } else put(run, ln.text);
      });
    }
    box.replaceChildren(frag);
    if (query) page.hits = highlight(box);
  }

  function markLow(node, page, index, low) {
    if (!low) return;
    node.classList.add("low");
    node.title = "The reader was only " + Math.round(page.lines[index].confidence * 100) + "% sure. Click to compare with the original.";
    const open = () => startReview(page.file, page.number, index);
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.setAttribute("aria-label", page.lines[index].text + ". Doubtful, press Enter to check");
    node.addEventListener("click", () => { if (!String(window.getSelection())) open(); });
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
    });
  }

  // ----- original page -----
  function toggleOriginal(page) {
    const el = page.el, show = el.image.hidden;
    el.image.hidden = !show;
    el.body.classList.toggle("split", show);
    el.original.setAttribute("aria-pressed", String(show));
    if (!show || el.image.firstElementChild) return;
    const msg = make("p", "hint", "Loading the page…");
    const img = new Image();
    img.alt = "Original page " + page.number;
    img.onload = () => el.image.replaceChildren(img);
    img.onerror = () => { el.image.replaceChildren(); msg.textContent = "The page could not be shown."; el.image.appendChild(msg); setTimeout(() => { if (msg.parentNode) msg.remove(); }, 4000); };
    el.image.replaceChildren(msg);
    img.src = jobUrl(page.file, "/pages/" + page.number + "/image?dpi=130");
  }

  // ----- editing -----
  function fitEditor(t) {
    t.style.height = "auto";
    t.style.height = Math.min(t.scrollHeight + 4, Math.max(240, window.innerHeight * 0.75)) + "px";
  }

  function openEditor(page) {
    const el = page.el;
    if (!el.editor.hidden) return el.textarea.focus();
    el.textarea.value = page.editing = page.text;
    el.editor.hidden = false;
    el.text.hidden = true;
    fitEditor(el.textarea);
    el.textarea.focus({ preventScroll: true });
    el.textarea.setSelectionRange(0, 0);
  }

  function closeEditor(page) {
    page.el.editor.hidden = true;
    page.el.text.hidden = false;
    page.el.edit.focus({ preventScroll: true });
  }

  async function saveEditor(page) {
    const value = page.el.textarea.value;
    if (value === page.editing) return closeEditor(page);
    page.el.editSave.disabled = true;
    try {
      const data = await (await api("PUT", jobUrl(page.file, "/pages/" + page.number), { text: value, was: page.editing })).json();
      applyPage(page.file, data);
      refreshFile(page.file);
      closeEditor(page);
      updateMatches();
      toast("Saved. Copies and downloads use your version" + (
        data.source === "text" ? ", except the searchable PDF, which keeps this page as it is."
          : data.source === "mixed" ? ". In the searchable PDF, only text that was read from a picture changes; the page's own text stays as it is."
            : "."));
    } catch (err) {
      toast("Not saved. " + explain(err.message)); // the editor stays open, nothing is lost
    } finally {
      page.el.editSave.disabled = false;
    }
  }

  // ---------- Checking doubtful lines ----------
  const review = $("review");
  let items = [], at = 0;

  function startReview(file, pageNo, index) {
    items = [];
    Array.from(file.pages.values()).sort((a, b) => a.number - b.number).forEach((p) =>
      p.low.forEach((i) => items.push({ page: p, index: i, was: p.lines[i].text })));
    at = 0;
    if (pageNo) {
      const k = items.findIndex((it) => it.page.number === pageNo && (index == null || it.index === index));
      if (k > 0) at = k;
    }
    if (!items.length) return;
    if (!review.open) review.showModal();
    showItem();
  }

  // Line numbers can shift if the page changes; find the line again by its text.
  function locate(it) {
    const lines = it.page.lines || [];
    if (lines[it.index] && lines[it.index].text === it.was) return it.index;
    return lines.findIndex((l) => l.text === it.was && typeof l.confidence === "number" && l.confidence < LOW);
  }

  function showItem() {
    while (at < items.length && locate(items[at]) < 0) at++;
    if (at >= items.length) {
      const left = items.length ? items[0].page.file : null;
      review.close();
      if (left) {
        const n = list().includes(left) ? Array.from(left.pages.values()).reduce((s, p) => s + p.low.length, 0) : 0;
        toast(n ? plural(n, "line") + " still to check." : "All lines checked.");
      }
      return;
    }
    const it = items[at], i = locate(it), ln = it.page.lines[i];
    $("reviewTitle").textContent = "Line " + (at + 1) + " of " + items.length + ", page " + it.page.number;
    $("reviewText").value = ln.text;
    const img = $("reviewImg"), msg = $("reviewImgMsg");
    img.hidden = true;
    msg.hidden = false;
    msg.textContent = "Loading the original…";
    if (ln.box) {
      const [x0, y0, x1, y1] = ln.box, h = y1 - y0, w = x1 - x0;
      const px = Math.max(0.012, w * 0.03), py = Math.max(0.003, h * 0.3);
      const box = [x0 - px, y0 - py, x1 + px, y1 + py].map((v) => Math.min(1, Math.max(0, v)).toFixed(4));
      const url = jobUrl(it.page.file, "/pages/" + it.page.number + "/image?dpi=220&box=" + box.join(","));
      img.onload = () => { img.hidden = false; msg.hidden = true; };
      img.onerror = () => { msg.textContent = "The original could not be shown."; };
      img.src = url;
    } else msg.textContent = "The position of this line is not known.";
    $("reviewText").focus();
    $("reviewText").select();
  }

  async function acceptItem() {
    const it = items[at];
    if (!it || $("reviewOk").disabled) return;
    const i = locate(it), text = $("reviewText").value;
    $("reviewOk").disabled = true;
    try {
      const res = await api("POST", jobUrl(it.page.file, "/pages/" + it.page.number + "/check"), { line: i, was: it.was, text });
      applyPage(it.page.file, await res.json());
      refreshFile(it.page.file);
      updateMatches();
      at++;
      showItem();
    } catch (err) {
      toast("Not saved. " + explain(err.message));
    } finally {
      $("reviewOk").disabled = false;
    }
  }

  $("reviewOk").addEventListener("click", acceptItem);
  $("reviewSkip").addEventListener("click", () => { at++; showItem(); });
  $("reviewClose").addEventListener("click", () => review.close());
  $("reviewText").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); acceptItem(); } });
  review.addEventListener("click", (e) => { if (e.target === review) review.close(); });

  // ---------- Search ----------
  let searchTimer = null, active = -1;

  function runSearch() {
    const q = $("searchInput").value.trim();
    // Any run of white space in the query matches any run in the text.
    const pattern = q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
    query = q ? new RegExp(pattern, "giu") : null;
    queryOnce = q ? new RegExp(pattern, "iu") : null;
    list().forEach((f) => f.pages.forEach((p) => {
      if (p.hits > 0 || (queryOnce && (p.lines || queryOnce.test(p.text)))) renderText(p);
    }));
    active = -1;
    updateMatches();
  }

  function updateMatches() {
    $("searchNav").hidden = !query;
    if (!query) return;
    const n = list().reduce((s, f) => s + Array.from(f.pages.values()).reduce((a, p) => a + p.hits, 0), 0);
    if (active >= n) active = n - 1;
    $("searchCount").textContent = !n ? "No matches" : active < 0 ? plural(n, "match", "matches") : active + 1 + " of " + n;
    $("searchPrev").disabled = $("searchNext").disabled = !n;
  }

  function step(delta) {
    const pieces = Array.from(document.querySelectorAll(".page-text mark"));
    const firsts = pieces.map((m, i) => ("first" in m.dataset ? i : -1)).filter((i) => i >= 0);
    if (!firsts.length) return;
    pieces.forEach((m) => m.classList.remove("active"));
    active = active < 0 ? (delta > 0 ? 0 : firsts.length - 1) : (active + delta + firsts.length) % firsts.length;
    pieces.slice(firsts[active], firsts[active + 1]).forEach((m) => m.classList.add("active"));
    pieces[firsts[active]].scrollIntoView({ block: "center" });
    updateMatches();
  }

  $("searchInput").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(runSearch, 140); });
  $("searchInput").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    clearTimeout(searchTimer);
    if (active < 0) runSearch();
    step(e.shiftKey ? -1 : 1);
  });
  $("searchPrev").addEventListener("click", () => step(-1));
  $("searchNext").addEventListener("click", () => step(1));

  // ---------- Copy and download ----------
  function copyText(text) {
    const done = () => toast("Copied");
    const old = () => {
      const t = make("textarea");
      t.value = text;
      t.style.cssText = "position:fixed;opacity:0";
      document.body.appendChild(t);
      t.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (_) {}
      t.remove();
      if (ok) done(); else toast("The browser did not allow copying.");
    };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, old);
    else old();
  }

  function plainText(which) {
    return which.map((f) => {
      const pages = Array.from(f.pages.values()).sort((a, b) => a.number - b.number)
        .map((p) => "--- Page " + p.number + " ---\n" + p.text);
      return (which.length > 1 ? "===== " + f.name + " =====\n\n" : "") + pages.join("\n\n");
    }).join("\n\n");
  }

  $("copyAllBtn").addEventListener("click", () => copyText(plainText(ready())));

  function save(blob, name) {
    const a = make("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }

  function downloadItems(which) {
    const tables = which.reduce((n, f) => n + Array.from(f.pages.values()).reduce((a, p) => a + (p.data.tables || 0), 0), 0);
    const go = (format) => () => download(which, format);
    return [
      { title: "Searchable PDF", note: "Looks the same, but the text can be found and copied", run: go("pdf") },
      { title: "Word", note: "Text and tables you can edit", run: go("docx") },
      { title: "Excel", note: tables ? plural(tables, "table") + ", one per sheet" : "No tables found", disabled: !tables, run: go("xlsx") },
      { title: "Plain text", run: go("txt") },
      { title: "Markdown", run: go("md") },
      { title: "JSON", note: "For other programs", run: go("json") },
    ];
  }

  $("downloadBtn").addEventListener("click", () => openMenu($("downloadBtn"), downloadItems(ready())));

  async function download(which, format) {
    const unread = which.reduce((n, f) => n + (FINISHED.includes(f.status) ? 0 : f.total - f.processed), 0);
    toast(unread ? "Still reading " + plural(unread, "page") + ". This download has what is ready so far." : "Preparing your download…");
    try {
      const res = await api("POST", "/api/export", { format, jobs: which.map((f) => f.id) });
      const m = /filename\*=UTF-8''([^;]+)/.exec(res.headers.get("Content-Disposition") || "");
      save(await res.blob(), m ? decodeURIComponent(m[1]) : "extraction." + format);
      const gone = Number(res.headers.get("X-Missing-Files") || 0);
      if (gone) toast(plural(gone, "file") + " could not be included, because the app no longer has them. Add them again.");
    } catch (err) {
      if (format === "txt" && (err.status === 404 || err.offline)) {
        // The text is still on this page even if the app has let go of the file.
        return save(new Blob([plainText(which)], { type: "text/plain;charset=utf-8" }), "extraction.txt");
      }
      toast(explain(err.message));
    }
  }

  // ---------- Dropping and choosing files ----------
  const input = $("fileInput");
  const choose = () => input.click();
  $("dropzone").addEventListener("click", choose);
  $("addBtn").addEventListener("click", choose);
  input.addEventListener("change", () => { addFiles(input.files); input.value = ""; });

  // Files can be dropped anywhere, at any time.
  let depth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth++; $("dropOverlay").hidden = false; });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("dragleave", (e) => { if (!hasFiles(e)) return; if (--depth <= 0) { depth = 0; $("dropOverlay").hidden = true; } });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    $("dropOverlay").hidden = true;
    addFiles(e.dataTransfer.files);
  });
  window.addEventListener("paste", (e) => {
    const pasted = Array.from((e.clipboardData && e.clipboardData.files) || []);
    if (pasted.length && !/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) addFiles(pasted);
  });

  window.addEventListener("beforeunload", (e) => {
    // Pages being edited are the only thing a refresh would lose.
    const open = Array.from(document.querySelectorAll(".page-editor:not([hidden]) textarea"));
    if (open.length || queue.length || uploading) { e.preventDefault(); e.returnValue = ""; }
  });

  // ---------- Questions about a document (knowledge graph) ----------
  const TYPE_COLOURS = {
    PERSON: "#7c3aed", ORG: "#0b8294", PLACE: "#0a7f57", DATE: "#a16207", ID: "#cf2f49",
    AMOUNT: "#2563eb", CONCEPT: "#9333ea", EVENT: "#be185d", OTHER: "#6b6b7b",
  };
  const colour = (t) => TYPE_COLOURS[String(t || "OTHER").toUpperCase()] || TYPE_COLOURS.OTHER;

  function setupGraph(file) {
    const el = file.el;
    el.kgBuildBtn.addEventListener("click", () => buildGraph(file));
    el.kgRebuildBtn.addEventListener("click", () => buildGraph(file));
    el.kgForm.addEventListener("submit", (e) => { e.preventDefault(); askGraph(file); });
    el.kgExportBtn.addEventListener("click", () => exportGraph(file));
    el.kgVizToggle.addEventListener("click", () => toggleGraph(file));
  }

  function graphStatus(file, msg, kind) {
    file.el.kgStatus.textContent = msg;
    file.el.kgStatus.className = "kg-status" + (kind ? " " + kind : "");
  }

  async function buildGraph(file) {
    const el = file.el, form = new FormData();
    if (!haveGemini()) {
      el.kgBuildNote.textContent = "This needs a free Gemini key. Add one in Settings, under Handwriting.";
      return;
    }
    form.append("job_id", file.id);
    form.append("online_key", geminiKey());
    form.append("online_model", $("onlineModel").value);
    el.kgBuildBtn.disabled = el.kgRebuildBtn.disabled = true;
    graphStatus(file, "Working…", "busy");
    el.kgBuildNote.textContent = "Reading the document. This can take a minute for a long one.";
    try {
      const data = await (await api("POST", "/api/graph/build", form)).json();
      file.graph = null;
      el.kgVizWrap.hidden = true;
      el.kgVizToggle.textContent = "Show graph";
      el.kgResults.replaceChildren();
      el.kgQueryWrap.hidden = !data.nodes;
      el.kgBuildBtn.hidden = !!data.nodes;
      graphStatus(file, data.nodes ? plural(data.edges, "fact") : "No facts found", data.nodes ? "good" : "");
      let note = data.nodes ? "" : "No names, amounts or facts were found in this text.";
      if (data.pages_failed) note += " " + plural(data.pages_failed, "page") + " could not be used (Gemini was busy or refused).";
      if (data.embed_error) note += " Searching by meaning is not available, so questions match on words only.";
      el.kgBuildNote.textContent = note.trim();
      if (data.nodes) el.kgQueryInput.focus();
    } catch (err) {
      graphStatus(file, "Failed", "bad");
      el.kgBuildNote.textContent = explain(err.message);
    } finally {
      el.kgBuildBtn.disabled = el.kgRebuildBtn.disabled = false;
    }
  }

  async function askGraph(file) {
    const el = file.el, q = el.kgQueryInput.value.trim();
    if (!q) return;
    const form = new FormData();
    form.append("job_id", file.id);
    form.append("query", q);
    form.append("online_key", geminiKey());
    el.kgAskBtn.disabled = true;
    el.kgResults.replaceChildren(make("p", "hint", "Searching…"));
    try {
      showAnswers(file, await (await api("POST", "/api/graph/query", form)).json());
    } catch (err) {
      el.kgResults.replaceChildren(make("p", "hint", explain(err.message)));
    } finally {
      el.kgAskBtn.disabled = false;
    }
  }

  function pageLinks(file, pages) {
    const span = make("span", "kg-pages");
    (pages || []).filter((p) => p != null).forEach((p) => {
      const b = make("button", "link-btn", "page " + p);
      b.type = "button";
      b.addEventListener("click", () => {
        const page = file.pages.get(p);
        if (page) page.el.root.scrollIntoView({ block: "start", behavior: "smooth" });
      });
      span.appendChild(b);
    });
    return span;
  }

  function factRow(file, t) {
    const row = make("div", "kg-fact");
    row.append(make("strong", "", t.subject), " ", make("em", "", t.predicate), " ", make("strong", "", t.object));
    if (t.page != null) row.append(" ", pageLinks(file, [t.page]));
    return row;
  }

  function showAnswers(file, data) {
    const box = file.el.kgResults;
    if (!data.answers || !data.answers.length) return box.replaceChildren(make("p", "hint", "Nothing matched. Try other words."));
    box.replaceChildren(...data.answers.map((a) => {
      const card = make("div", "kg-answer"), head = make("div", "kg-answer-head");
      const chip = make("span", "kg-type", (a.type || "OTHER").toLowerCase());
      chip.style.setProperty("--type", colour(a.type));
      head.append(make("span", "kg-entity", a.entity), chip, pageLinks(file, a.pages));
      card.appendChild(head);
      ((a.facts && a.facts.length ? a.facts : a.path) || []).slice(0, 6).forEach((t) => card.appendChild(factRow(file, t)));
      if (a.hops > 0 && a.path && a.path.length) {
        card.appendChild(make("p", "hint kg-via", "Connected to your question through:"));
        a.path.forEach((t) => card.appendChild(factRow(file, t)));
      }
      return card;
    }));
  }

  async function toggleGraph(file) {
    const el = file.el, show = el.kgVizWrap.hidden;
    el.kgVizWrap.hidden = !show;
    el.kgVizToggle.textContent = show ? "Hide graph" : "Show graph";
    if (!show) return;
    if (!file.graph) {
      el.kgVizNote.textContent = "Loading…";
      try {
        file.graph = await (await api("GET", "/api/graph/" + encodeURIComponent(file.id))).json();
        file.graph.layout = layoutGraph(file.graph);
      } catch (err) {
        el.kgVizNote.textContent = explain(err.message);
        file.graph = null;
        return;
      }
    }
    drawGraph(file);
  }

  // Force-directed layout in a unit square, from a fixed start so it is stable.
  function layoutGraph(g) {
    const nodes = g.nodes.map((n, i) => {
      const a = (2 * Math.PI * i) / Math.max(1, g.nodes.length);
      return { id: n.id, x: 0.5 + 0.35 * Math.cos(a), y: 0.5 + 0.35 * Math.sin(a), fx: 0, fy: 0, deg: n.degree || 0, name: n.name, type: n.type };
    });
    const index = new Map(nodes.map((n) => [n.id, n]));
    const edges = g.edges.map((e) => [index.get(e.source), index.get(e.target)]).filter((p) => p[0] && p[1]);
    const k = 0.9 / Math.sqrt(nodes.length || 1);
    let temp = 0.1;
    for (let it = 0; it < 220; it++) {
      nodes.forEach((a, i) => {
        a.fx = (0.5 - a.x) * 0.02;
        a.fy = (0.5 - a.y) * 0.02;
        nodes.forEach((b, j) => {
          if (i === j) return;
          let dx = a.x - b.x, dy = a.y - b.y, d2 = dx * dx + dy * dy;
          if (d2 < 1e-6) { dx = (i - j) * 1e-3; dy = 1e-3; d2 = 1e-6; }
          const f = (k * k) / d2;
          a.fx += dx * f;
          a.fy += dy * f;
        });
      });
      edges.forEach(([a, b]) => {
        const dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy) || 1e-4, f = d / k;
        a.fx -= dx * f; a.fy -= dy * f; b.fx += dx * f; b.fy += dy * f;
      });
      nodes.forEach((a) => {
        const sp = Math.hypot(a.fx, a.fy) || 1e-6, s = Math.min(sp, temp) / sp;
        a.x = Math.max(0.04, Math.min(0.96, a.x + a.fx * s));
        a.y = Math.max(0.05, Math.min(0.95, a.y + a.fy * s));
      });
      temp = Math.max(0.008, temp * 0.985);
    }
    return { nodes, edges };
  }

  function drawGraph(file) {
    const canvas = file.el.kgCanvas, { nodes, edges } = file.graph.layout;
    const w = Math.max(260, canvas.clientWidth), h = 400, dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d"), css = getComputedStyle(canvas);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const X = (v) => 26 + v * (w - 52), Y = (v) => 26 + v * (h - 52);
    ctx.strokeStyle = css.getPropertyValue("--border-strong");
    ctx.beginPath();
    edges.forEach(([a, b]) => { ctx.moveTo(X(a.x), Y(a.y)); ctx.lineTo(X(b.x), Y(b.y)); });
    ctx.stroke();
    const named = new Set(nodes.slice().sort((a, b) => b.deg - a.deg).slice(0, w < 500 ? 12 : 26));
    ctx.font = "12px " + css.getPropertyValue("--sans");
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    nodes.forEach((n) => {
      const r = 4 + Math.min(7, n.deg * 1.4);
      ctx.beginPath();
      ctx.arc(X(n.x), Y(n.y), r, 0, 2 * Math.PI);
      ctx.fillStyle = colour(n.type);
      ctx.fill();
      if (!named.has(n)) return;
      const label = n.name.length > 22 ? n.name.slice(0, 21) + "…" : n.name;
      const half = ctx.measureText(label).width / 2 + 4;
      ctx.fillStyle = css.getPropertyValue("--text");
      ctx.fillText(label, Math.max(half, Math.min(w - half, X(n.x))), Y(n.y) + r + 2);
    });
    const g = file.graph;
    file.el.kgVizNote.textContent = plural(g.total_nodes, "name") + ", " + plural(g.total_edges, "fact") +
      (g.truncated ? ". Showing the " + g.nodes.length + " most connected." : "");
  }

  async function exportGraph(file) {
    try {
      const data = await (await api("GET", "/api/graph/" + encodeURIComponent(file.id) + "?full=1")).json();
      delete data.status;
      save(new Blob([JSON.stringify({ filename: file.name, ...data }, null, 2)], { type: "application/json" }),
        file.name.replace(/\.[a-z0-9]+$/i, "") + ".graph.json");
    } catch (err) { toast(explain(err.message)); }
  }

  // ---------- Start ----------
  initSettings();
  connect();
})();
