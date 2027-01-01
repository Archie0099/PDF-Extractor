"use strict";

/* PDF Extractor - page logic. No dependencies.

   One tab holds one live connection to the server (EventSource) that carries the
   updates for all of its files. The tab's id is kept in sessionStorage, so after
   a refresh the server sends everything back.

   One file is on the screen at a time, the others are links under its name. */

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
    if (current && current.graph && !current.el.kgVizWrap.hidden) drawGraph(current);
  });

  // With files open, the settings are a panel under their button.
  function showSettings(open) {
    document.body.classList.toggle("settings-open", open);
    $("settingsBtn").setAttribute("aria-expanded", String(open));
    if (open) $("settings").focus({ preventScroll: true });
  }
  const settingsOpen = () => document.body.classList.contains("settings-open");
  $("settingsBtn").addEventListener("click", () => showSettings(!settingsOpen()));
  $("settings").addEventListener("keydown", (e) => {
    if (e.key === "Escape" && settingsOpen()) { showSettings(false); $("settingsBtn").focus(); }
  });
  $("settings").addEventListener("focusout", (e) => { // stepped out of it with the keyboard
    if (settingsOpen() && e.relatedTarget && !$("settings").contains(e.relatedTarget) && e.relatedTarget !== $("settingsBtn")) showSettings(false);
  });
  document.addEventListener("pointerdown", (e) => {
    if (settingsOpen() && !$("settings").contains(e.target) && !$("settingsBtn").contains(e.target)) showSettings(false);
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

  const HOSTED = document.documentElement.hasAttribute("data-hosted");
  const mode = () => $("modeSelect").value;
  const useGemini = () => $("handSelect").value.startsWith("gemini");
  const useModel = () => $("handSelect").value.endsWith("model"); // the optional offline one

  function setReaders() {
    const sel = $("handSelect"), was = sel.value;
    sel.replaceChildren(new Option(HOSTED ? "on this server" : "on this computer", ""));
    if (caps.handwriting) sel.add(new Option("with the offline handwriting model", "model"));
    sel.add(new Option("with Google Gemini", "gemini"));
    if (caps.handwriting) sel.add(new Option("with Gemini, or offline if that fails", "gemini-model"));
    sel.value = was;
  }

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
    $("modeSelect").addEventListener("change", () => { $("modeHint").hidden = mode() !== "fast"; });
    $("forceOcrToggle").addEventListener("change", () => {
      $("typedStay").hidden = $("forceOcrToggle").checked;
      $("typedGo").hidden = !$("forceOcrToggle").checked;
    });
    setReaders();
    $("handSelect").addEventListener("change", () => {
      $("modelHint").hidden = !useModel();
      if (useGemini() && !haveGemini()) $("keyBox").open = true;
    });
    fetch("/api/capabilities").then((r) => r.json()).then((c) => {
      caps = c;
      const sel = $("langSelect");
      sel.replaceChildren(...c.languages.map((l) => new Option(l.label, l.code)));
      const saved = store.get(localStorage, LANG_LS);
      sel.value = c.languages.some((l) => l.code === saved) ? saved : "en";
      langHint();
      setReaders();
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
      locked: false, scroll: 0, link: make("button", "t"),
    };
    el.name.textContent = name;
    el.name.title = name;
    el.cancel.addEventListener("click", () => stopFile(file));
    el.remove.addEventListener("click", () => removeFile(file));
    el.download.addEventListener("click", () => openMenu(el.download, downloadItems([file])));
    el.headers.addEventListener("click", () => toggleHeaders(file));
    el.review.addEventListener("click", () => startReview(file));
    el.unlock.addEventListener("submit", (e) => { e.preventDefault(); unlock(file); });
    el.moreInfo = make("span");
    file.link.type = "button";
    file.link.append(make("span", "link-name", name), el.moreInfo);
    file.link.title = name;
    file.link.addEventListener("click", () => { showFile(file); el.name.focus({ preventScroll: true }); });
    $("others").appendChild(file.link);
    setupGraph(file);
    files.set(file.key, file);
    $("filesContainer").appendChild(el.root);
    if (!current) showFile(file);
    layoutChanged();
    return file;
  }

  let current = null; // the file on the screen

  function showFile(file) {
    if (file === current) return;
    if (opened) closeNote(false);
    if (current) current.scroll = window.scrollY;
    current = file;
    files.forEach((f) => { f.el.root.hidden = f !== file; f.link.hidden = f === file; });
    if (!file) return;
    file.el.others.appendChild($("others"));
    window.scrollTo(0, file.scroll);
    if (file.id) store.set(sessionStorage, "pdfx_file", file.id);
    if (file.graph && !file.el.kgVizWrap.hidden) drawGraph(file); // it could not be measured while hidden
  }

  // What stands behind a file's name in the list of the others.
  function refreshLink(file) {
    const doubt = doubtful(file).length;
    const state = file.locked ? "locked" : {
      pending: file.id ? "waiting" : "opening",
      processing: "reading page " + Math.min(file.processed + 1, file.total) + " of " + file.total,
      done: doubt ? doubt + " to check" : "", error: "could not be read", cancelled: "stopped",
    }[file.status];
    const hits = query ? plural(hitsIn(file), "match", "matches") : "";
    const text = [state, hits].filter(Boolean).map((s) => ", " + s).join("");
    if (file.el.moreInfo.textContent !== text) file.el.moreInfo.textContent = text;
    file.link.classList.toggle("look", file.locked || !!doubt || file.status === "error");
  }

  function layoutChanged() {
    const any = files.size > 0;
    document.body.classList.toggle("has-files", any);
    if (!any) showSettings(false);
    const several = files.size > 1;
    $("others").hidden = !several;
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
    el.kgToggle.hidden = status !== "done" || !Array.from(file.pages.values()).some((p) => p.text.trim());
    if (el.kgToggle.hidden) showQuestions(file, false);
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
    if (file.total && FINISHED.includes(file.status)) facts.push(plural(file.total, "page"));
    if (file.status === "cancelled" && file.processed < file.total) facts.push("only " + file.processed + " read");
    const ocr = pages.filter((p) => ["ocr", "mixed"].includes(p.data.source)).length;
    if (ocr) facts.push(ocr === file.total ? "read by OCR" : ocr + " read by OCR");
    const tables = pages.reduce((n, p) => n + (p.data.tables || 0), 0);
    if (tables) facts.push(plural(tables, "table"));
    const bad = pages.filter((p) => p.data.status === "error").length;
    if (bad) facts.push(plural(bad, "page") + " failed");
    el.facts.textContent = facts.join(" · ");
    el.pageNav.hidden = file.pages.size < 2;

    file.hidden = pages.reduce((n, p) => n + (p.data.hidden || 0), 0);
    const finished = FINISHED.includes(file.status);
    el.headers.hidden = !finished || !(file.removeHeaders ? file.hidden : file.headerLines);
    el.headers.textContent = file.removeHeaders
      ? plural(file.hidden, "repeated header line") + " hidden. Show"
      : "Hide repeated headers";

    const doubt = pages.reduce((n, p) => n + p.low.length, 0);
    el.review.hidden = !doubt;
    el.review.textContent = "Check " + plural(doubt, "line");
    refreshLink(file);
  }

  // ---------- Adding files ----------
  function addFiles(chosen) {
    const all = Array.from(chosen);
    const good = all.filter((f) => /^(application\/pdf|image\/)/.test(f.type) || /\.(pdf|jpe?g|png|tiff?|bmp|webp|gif|heic|heif)$/i.test(f.name));
    if (all.length && !good.length) return toast("Only PDFs and pictures can be read.");
    if (good.length < all.length) toast(plural(all.length - good.length, "file") + " skipped: only PDFs and pictures can be read.");
    good.forEach((f, i) => {
      const file = addCard(f.name);
      if (!i) {
        showFile(file);
        file.el.name.focus({ preventScroll: true });
      }
      file.source = f;
      file.settings = settingsNow();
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

  // A file may wait for its turn. It is read with the settings from when it was added.
  const settingsNow = () => ({
    mode: mode(), lang: $("langSelect").value, online: useGemini(), online_key: useGemini() ? geminiKey() : "",
    online_model: $("onlineModel").value, handwriting: useModel(),
    force_ocr: $("forceOcrToggle").checked, remove_headers: $("removeHeadersToggle").checked,
  });

  async function upload(file, password) {
    if (file.removed) return;
    if (file.settings.online && !file.settings.online_key && !caps.online_demo) {
      return failFile(file, "Reading with Google Gemini needs a key. Add one in Settings, or choose to read handwriting " + (HOSTED ? "on this server." : "on this computer."));
    }
    const form = new FormData();
    form.append("file", file.source, file.name);
    form.append("client", client);
    Object.entries(file.settings).forEach(([name, value]) => form.append(name, value));
    if (password) form.append("password", password);
    file.removeHeaders = file.settings.remove_headers;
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
    if (file === current) store.set(sessionStorage, "pdfx_file", file.id);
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
    file.locked = true;
    file.el.unlock.hidden = false;
    file.el.unlockLabel.textContent = wrong
      ? "That password did not work. Try again."
      : "This PDF is locked. Enter its password to open it.";
    file.el.dot.className = "status-dot cancelled";
    file.el.progress.hidden = true;
    file.el.status.textContent = "Locked";
    file.el.password.value = "";
    if (file === current) file.el.password.focus();
    refreshLink(file);
  }

  function unlock(file) {
    const pw = file.el.password.value;
    if (!pw) return;
    file.locked = false;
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
    file.el.name.focus({ preventScroll: true }); // the button goes
    file.el.cancel.disabled = true;
    file.el.status.textContent = "Stopping";
    try { await api("POST", jobUrl(file, "/cancel")); } catch (err) {
      toast(explain(err.message));
      file.el.cancel.disabled = false;
    }
  }

  function removeFile(file) {
    const work = Array.from(file.pages.values()).filter((p) => p.data.edited || !p.el.editor.hidden || p.notes.some(changed)).length;
    if (work && !window.confirm("Remove " + file.name + "? Your changes to " + plural(work, "page") + " will be lost.")) return;
    file.removed = true;
    if (file.id) fetch(jobUrl(file), { method: "DELETE" }).catch(() => {});
    const all = list(), at = all.indexOf(file), next = all[at + 1] || all[at - 1] || null;
    if (file === current) showFile(next); // takes the list of files out of the card that goes
    if (!next) document.querySelector("main").appendChild($("others"));
    file.el.root.remove();
    file.link.remove();
    files.delete(file.key);
    layoutChanged();
    updateMatches();
    (next ? next.el.name : $("dropzone")).focus({ preventScroll: true });
  }

  async function toggleHeaders(file) {
    const form = new FormData();
    form.append("remove", !file.removeHeaders);
    try { await api("POST", jobUrl(file, "/headers"), form); } catch (err) { toast(explain(err.message)); }
  }

  // ---------- Live connection ----------
  const wanted = store.get(sessionStorage, "pdfx_file"); // the file that was on the screen before a refresh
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
      if (file.id === wanted) showFile(file);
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
      let link = file.el.pageLinks.lastElementChild;
      while (link && Number(link.dataset.n) > data.page) link = link.previousElementSibling;
      if (link) link.after(page.link); else file.el.pageLinks.prepend(page.link);
      if (originals) showOriginal(page, true);
    }
    if (data.rev < page.data.rev) return; // a late answer, the page has changed since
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
    const look = data.status === "error" ? "could not be read" : page.low.length ? plural(page.low.length, "line") + " to check" : "";
    page.link.classList.toggle("look", !!look);
    page.link.title = "Page " + page.number + (look ? ", " + look : "");
    page.link.setAttribute("aria-label", page.link.title);
    updateNotes(page);
    renderText(page);
    drawBoxes(page);
  }

  const cards = new WeakMap(); // page card in the document -> page

  // Pages out of sight have a guessed height until they are drawn, which happens just after
  // going there and pushes the target away. So hold on to it for a moment.
  let going = 0;
  function goTo(node, block) {
    const me = ++going;
    let left = 12;
    (function look() {
      if (me !== going) return;
      node.scrollIntoView({ block });
      if (--left) requestAnimationFrame(look);
    })();
  }
  ["wheel", "touchstart", "keydown", "pointerdown"].forEach((ev) => window.addEventListener(ev, () => { going++; }, { passive: true, capture: true }));

  function buildPage(file, number) {
    const el = fromTemplate("pageTpl");
    const page = { file, number, el, data: {}, text: "", lines: null, low: [], hits: 0, notes: [], parked: null, link: make("button", "", String(number)) };
    cards.set(el.root, page);
    el.root.dataset.n = page.link.dataset.n = number;
    el.num.textContent = number;
    page.link.type = "button";
    page.link.addEventListener("click", () => {
      goTo(el.root, "start");
      el.heading.focus({ preventScroll: true });
    });
    onScreen.observe(el.root);
    el.copy.addEventListener("click", () => copyText(page.text, unsaved([page])));
    el.original.addEventListener("click", () => showOriginal(page, el.image.hidden));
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
      { title: "From the page image", note: (HOSTED ? "Without Gemini" : "On this computer") + ", in the language chosen in Settings", run: () => redo(page, "ocr") },
      { title: "With Google Gemini", note: haveGemini() ? "Best for handwriting. Sends this page to Google" : "Add a free key under Settings first", disabled: !haveGemini(), run: () => redo(page, "online") },
    ];
    if (caps.handwriting) items.push({ title: "Offline handwriting model", note: "Slow. More whole words right on cursive, English only", run: () => redo(page, "handwriting") });
    items.push({ title: "As it was at first", note: "Undoes edits to this page", run: () => redo(page, "auto") });
    return items;
  }

  async function redo(page, method) {
    const typed = page.notes.filter(changed).length;
    if ((page.data.edited || typed) && !window.confirm("Reading page " + page.number + " again replaces the changes you made to it" +
      (typed ? ", also " + plural(typed, "correction") + " not saved yet" : "") + ". Continue?")) return;
    page.el.heading.focus({ preventScroll: true }); // the button is off while the page is being read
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

  // Text that is held in place by spaces, line under line, needs letters of one width. It
  // gives itself away by words that begin or end in the same column behind gaps of
  // different width. Gaps that are all the same are only gaps.
  function heldBySpaces(lines) {
    const out = lines.map(() => false);
    let from = 0, columns = new Map();
    for (let i = 0; i <= lines.length; i++) {
      if (i < lines.length && lines[i].trim()) {
        const line = lines[i].trimEnd(), gaps = Array.from(line.matchAll(/ {2,}/g)).filter((m) => line.slice(0, m.index).trim());
        gaps.forEach((m, k) => {
          const wide = m[0].length, end = k + 1 < gaps.length ? gaps[k + 1].index : line.length;
          for (const at of ["from " + (m.index + wide), "to " + end]) columns.set(at, (columns.get(at) || new Set()).add(wide));
        });
        continue;
      }
      if (Array.from(columns.values()).some((gaps) => gaps.size > 1)) out.fill(true, from, i);
      from = i + 1;
      columns = new Map();
    }
    return out;
  }

  function renderText(page) {
    const back = keepFocus(page);
    drawText(page);
    placeNotes(page);
    back();
  }

  function drawText(page) {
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
      const block = make("div", "run"), lines = page.text.split("\n"), fixed = heldBySpaces(lines);
      for (let i = 0, j; i < lines.length; i = j) {
        for (j = i + 1; j < lines.length && fixed[j] === fixed[i]; j++);
        const text = lines.slice(i, j).join("\n");
        if (i) put(block, "\n");
        if (fixed[i]) block.appendChild(make("span", "fixed", text)); else put(block, text);
      }
      frag.appendChild(block);
    } else {
      let run = null, table = null, tableNo = null, headed = false;
      const fixed = heldBySpaces(page.lines.map((l) => (l.cells ? "" : l.text)));
      page.lines.forEach((ln, i) => {
        const low = page.low.includes(i);
        if (ln.cells && ln.table != null) {
          if (!ln.cells.some(Boolean)) return; // a row the user has emptied
          run = null;
          if (table === null || tableNo !== ln.table) {
            const wrap = make("div", "table-wrap");
            table = make("table", "grid");
            wrap.appendChild(table);
            frag.appendChild(wrap);
            tableNo = ln.table;
            headed = false;
          }
          const tr = make("tr", "ln");
          tr.dataset.i = i;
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
        const s = make("span", fixed[i] ? "ln fixed" : "ln", ln.text);
        s.dataset.i = i;
        markLow(s, page, i, low);
        run.appendChild(s);
      });
    }
    box.replaceChildren(frag);
    if (query) page.hits = highlight(box);
  }

  function markLow(node, page, index, low) {
    if (!low) return;
    node.classList.add("low");
    node.title = "The reader was only " + Math.round(page.lines[index].confidence * 100) + "% sure. Click to compare with the original.";
    const open = () => openNote(page.notes.find((n) => n.index === index));
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.setAttribute("aria-label", page.lines[index].text + ". Doubtful, press Enter to check");
    node.addEventListener("click", () => { if (!String(window.getSelection())) open(); });
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
    });
  }

  // ----- original page -----
  // Run something once, when an element comes near the part of the page one can see.
  const pending = new WeakMap();
  const near = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    const fn = pending.get(e.target);
    near.unobserve(e.target);
    pending.delete(e.target);
    if (fn) fn();
  }), { rootMargin: "400px 0px" });
  function whenNear(node, fn) { pending.set(node, fn); near.unobserve(node); near.observe(node); }

  function showOriginal(page, show) {
    const el = page.el;
    el.image.hidden = !show;
    el.root.classList.toggle("split", show);
    el.original.setAttribute("aria-pressed", String(show));
    if (show && !el.image.querySelector("img")) {
      el.image.replaceChildren(make("p", "hint", "Loading the page…"));
      whenNear(el.image, () => loadOriginal(page));
    }
    const back = keepFocus(page);
    placeNotes(page); // the margin is taken now, or free again
    back();
  }

  function loadOriginal(page) {
    const box = page.el.image, img = new Image();
    img.alt = "Original page " + page.number;
    img.onload = () => {
      const shot = make("div", "shot");
      shot.appendChild(img);
      box.replaceChildren(shot);
      drawBoxes(page);
    };
    img.onerror = () => box.replaceChildren(make("p", "hint", "The page could not be shown. Press Original twice to try again."));
    img.src = jobUrl(page.file, "/pages/" + page.number + "/image?dpi=130");
  }

  // The places of the lines, over the picture of the page.
  function drawBoxes(page) {
    const shot = page.el.image.querySelector(".shot");
    if (!shot) return;
    shot.querySelectorAll(".hl").forEach((n) => n.remove());
    (page.lines || []).forEach((ln, i) => {
      if (!ln.box || !ln.text.trim()) return;
      const [x0, y0, x1, y1] = ln.box, hl = make("span", page.low.includes(i) ? "hl doubt" : "hl");
      hl.dataset.i = i;
      hl.style.cssText = "left:" + (x0 * 100 - 0.6) + "%;top:" + (y0 * 100 - 0.2) + "%;width:" + ((x1 - x0) * 100 + 1.2) + "%;height:" + ((y1 - y0) * 100 + 0.4) + "%";
      shot.appendChild(hl);
    });
  }

  // Originals beside all pages, for all files. The browser remembers the choice.
  let originals = store.get(localStorage, "pdfx_originals") === "1";
  $("originalsBtn").setAttribute("aria-pressed", String(originals));
  $("originalsBtn").addEventListener("click", () => {
    originals = !originals;
    store.set(localStorage, "pdfx_originals", originals ? "1" : "");
    $("originalsBtn").setAttribute("aria-pressed", String(originals));
    // Stay at the page one is reading, although everything above it changes its height.
    const top = $("originalsBtn").closest("header").offsetHeight;
    const at = current && Array.from(current.pages.values()).map((p) => p.el.root).find((r) => r.getBoundingClientRect().bottom > top + 40);
    const y = at && at.getBoundingClientRect().top;
    files.forEach((f) => f.pages.forEach((p) => showOriginal(p, originals)));
    if (at && y < top) window.scrollBy(0, at.getBoundingClientRect().top - Math.max(y, top - at.offsetHeight + 40));
  });

  // Pointing at a line, or stepping to it with the keyboard, shows it on both sides.
  let lit = [];
  function light(page, i, onPicture) {
    lit.forEach((n) => n.classList.remove("lit"));
    lit = page ? Array.from(page.el.root.querySelectorAll('.ln[data-i="' + i + '"], .hl[data-i="' + i + '"]')) : [];
    lit.forEach((n) => n.classList.add("lit"));
    // Bring its place into view if the picture is higher than the window.
    const spot = page && !onPicture && lit.find((n) => n.matches(".hl")), box = spot && page.el.image;
    if (box && box.scrollHeight > box.clientHeight + 1) {
      if (spot.offsetTop < box.scrollTop + 20 || spot.offsetTop + spot.offsetHeight > box.scrollTop + box.clientHeight - 20) {
        box.scrollTop = spot.offsetTop - box.clientHeight / 2;
      }
    }
  }
  ["pointerover", "focusin"].forEach((ev) => $("filesContainer").addEventListener(ev, (e) => {
    const line = e.target.closest(".ln, .hl, .line-note");
    if (line) light(cards.get(line.closest(".page-card")), line.dataset.i, line.matches(".hl"));
    else if (opened) light(opened.page, opened.index);
    else light(null);
  }));
  $("filesContainer").addEventListener("click", (e) => {
    const box = e.target.closest(".hl.doubt");
    if (!box) return;
    const page = cards.get(box.closest(".page-card"));
    openNote(page.notes.find((n) => String(n.index) === box.dataset.i));
  });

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
    placeNotes(page);
    el.textarea.focus({ preventScroll: true });
    el.textarea.setSelectionRange(0, 0);
  }

  function closeEditor(page) {
    page.el.editor.hidden = true;
    page.el.text.hidden = false;
    placeNotes(page);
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
  // Every doubtful line has a note with its picture and what was read. Notes stand in the
  // right margin, level with their lines. Where the margin is taken by the original, or the
  // screen is too narrow for one, a note opens right under its line instead.
  const wide = window.matchMedia("(min-width: 1051px)"); // the same width as in styles.css
  let opened = null;  // the note one is working on
  let holder = null;  // what carries it when it stands in the text

  const inMargin = (page) => wide.matches && page.el.image.hidden;
  const sorted = (file) => Array.from(file.pages.values()).sort((a, b) => a.number - b.number);
  const doubtful = (file) => sorted(file).flatMap((p) => p.notes);
  const changed = (note) => note.el.text.value !== note.shown;

  // A table row is shown with bars between its cells, so that empty ones can be seen and
  // filled, and the server is told what stands in each column.
  const barFor = (cells) => ["|", "||", "\u00a6"].find((bar) => !cells.some((c) => c.includes(bar))) || "|||";
  const asShown = (ln) => (ln.cells ? ln.cells.join(" " + barFor(ln.cells) + " ") : ln.text);

  // What to send for a note: ``{ text }``, ``{ text, cells }``, or null with a message.
  function correction(note) {
    const typed = note.el.text.value, cells = note.cells;
    if (!changed(note)) return { text: note.was };
    if (!cells) return { text: typed };
    if (cells.length === 1) return { text: typed, cells: [typed.trim()] };
    const now = typed.split(barFor(cells)).map((c) => c.trim());
    if (now.length === cells.length) return { text: typed, cells: now };
    toast("Not saved. This row has " + cells.length + " columns, so it needs " + plural(cells.length - 1, "bar") + " ( " + barFor(cells) + " ) between them. An empty cell stays empty.");
    return null;
  }

  // True if the keyboard is not in use anywhere else than inside ``place``.
  const nobodyTypes = (place) => document.activeElement === document.body || place.contains(document.activeElement);

  function buildNote(page, ln) {
    const el = fromTemplate("noteTpl"), note = { page, el, key: "", index: -1, was: ln.text, cells: ln.cells, shown: "", pieces: 0 };
    note.shown = el.text.value = asShown(ln);
    note.shown = el.text.value; // as the field gives it back
    el.bars.hidden = !(ln.cells && ln.cells.length > 1);
    el.text.setAttribute("aria-label", "What the line says, page " + page.number);
    el.text.addEventListener("focus", () => { if (opened !== note) openNote(note, true); });
    el.head.addEventListener("click", (e) => { if (opened !== note && !el.close.contains(e.target)) openNote(note); });
    el.text.addEventListener("input", () => { fitNote(note); headNote(note); });
    el.text.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); acceptNote(note); } });
    el.root.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); closeNote(true); } });
    el.ok.addEventListener("click", () => acceptNote(note));
    el.skip.addEventListener("click", () => nextNote(page.file, page.number, note.index));
    el.close.addEventListener("click", () => closeNote(true));
    return note;
  }

  // Bring the notes of a page up to date with its doubtful lines. A note that stays keeps
  // its field, so nothing that is being typed gets lost. A line is known by its text and its
  // place on the page: two lines can read the same, and line numbers shift.
  function updateNotes(page) {
    if (page.data.busy) { // kept aside: if the reading fails, the page comes back as it was
      page.parked = page.parked || page.notes;
      page.notes = [];
      if (opened && opened.page === page) closeNote(false);
      return;
    }
    const left = page.parked || page.notes;
    page.parked = null;
    const old = left.slice();
    page.notes = page.low.map((i) => {
      const ln = page.lines[i], key = ln.text + "\n" + (ln.box || ["line", i]).join();
      const k = left.findIndex((n) => n.key === key);
      const note = k < 0 ? buildNote(page, ln) : left.splice(k, 1)[0];
      note.key = key;
      note.index = note.el.root.dataset.i = i;
      return note;
    });
    if (opened && old.includes(opened) && !page.notes.includes(opened)) closeNote(false);
    page.notes.forEach(headNote);
  }

  function headNote(note) {
    const all = opened === note ? doubtful(note.page.file) : [];
    note.el.sure.textContent = Math.round(note.page.lines[note.index].confidence * 100) + "% sure";
    note.el.count.textContent = (all.length > 1 ? ", line " + (all.indexOf(note) + 1) + " of " + all.length : "") +
      (note.el.text.readOnly ? ", saving" : changed(note) ? ", not saved yet" : "");
  }

  function placeNotes(page) {
    const el = page.el, margin = inMargin(page), box = el.notes;
    const shown = margin ? page.notes : [];
    if (holder && holder.page === page) { holder.node.remove(); holder = null; }
    const roots = new Set(shown.map((n) => n.el.root));
    Array.from(box.children).forEach((n) => { if (!roots.has(n)) n.remove(); });
    let at = box.firstElementChild;
    shown.forEach((n) => { // only what is not in its place is moved: moving takes the focus away
      if (n.el.root === at) at = at.nextElementSibling; else box.insertBefore(n.el.root, at);
      if (!n.pieces) whenNear(n.el.shot, () => loadShot(n));
    });
    if (!margin && opened && opened.page === page) putInText(opened);
    if (margin) levelNotes(page);
  }

  function putInText(note) {
    const el = note.page.el, line = !el.text.hidden && el.text.querySelector('.ln[data-i="' + note.index + '"]');
    let node = make("div", "note-row");
    if (line && line.tagName === "TR") {
      node = make("tr", "note-row");
      const cell = make("td");
      cell.colSpan = Math.max(1, ...Array.from(line.parentNode.children, (r) => r.children.length));
      cell.appendChild(note.el.root);
      node.appendChild(cell);
      line.after(node);
    } else {
      node.appendChild(note.el.root);
      if (!line) el.slot.appendChild(node); // the page is being edited
      else (line.nextSibling || line).after(node); // behind the line break
    }
    holder = { page: note.page, node };
  }

  // Level with the line, or below the note before it. Where that would carry notes far away
  // from their lines, all but the open one are cut down to one line of text.
  const NOTE_HEIGHT = 170, TOO_FAR = 300;
  function levelNotes(page) {
    if (!page.visible || !inMargin(page) || !page.notes.length) return;
    const box = page.el.notes, from = box.getBoundingClientRect().top;
    const want = page.notes.map((n) => {
      const line = page.el.text.querySelector('.ln[data-i="' + n.index + '"]');
      return { node: n.el.root, top: line ? Math.max(0, line.getBoundingClientRect().top - from - 4) : 0 };
    });
    let y = 0, far = 0;
    want.forEach((w) => { y = Math.max(y, w.top); far = Math.max(far, y - w.top); y += NOTE_HEIGHT; });
    box.classList.toggle("dense", far > TOO_FAR);
    want.forEach((w) => { w.high = w.node.offsetHeight; });
    y = 0;
    want.forEach((w, k) => {
      const gap = Math.max(k ? (far > TOO_FAR ? 0 : 18) : 0, w.top - y);
      w.node.style.marginTop = gap + "px";
      y += gap + w.high;
    });
  }
  const onScreen = new IntersectionObserver((entries) => entries.forEach((e) => {
    const page = cards.get(e.target);
    page.visible = e.isIntersecting;
    if (page.visible) { page.notes.forEach(fitNote); levelNotes(page); }
  }), { rootMargin: "200px 0px" });
  window.addEventListener("resize", () => {
    files.forEach((f) => f.pages.forEach((p) => { if (p.visible) { p.notes.forEach(fitNote); levelNotes(p); } }));
    if (current && current.graph && !current.el.kgVizWrap.hidden) drawGraph(current);
  });
  wide.addEventListener("change", () => files.forEach((f) => f.pages.forEach((p) => {
    const back = keepFocus(p);
    placeNotes(p);
    back();
  })));

  function fitNote(note) {
    const t = note.el.text;
    if (!t.offsetParent) return;
    t.style.height = "auto";
    t.style.height = t.scrollHeight + 2 + "px";
  }

  // The picture of the line. A long line would be too small to read in a narrow place, so
  // it is shown in up to three pieces below each other.
  function loadShot(note) {
    const box = note.el.shot, line = note.page.lines && note.page.lines[note.index];
    if (!line) return;
    if (!line.box) {
      note.pieces = 1;
      return box.replaceChildren(make("p", "hint", "The position of this line is not known."));
    }
    const [x0, y0, x1, y1] = line.box, w = x1 - x0, py = Math.max(0.003, (y1 - y0) * 0.3);
    const pieces = Math.min(3, Math.max(1, Math.ceil((w * 560) / (box.clientWidth || 260))));
    if (pieces === note.pieces) return;
    note.pieces = pieces;
    const from = x0 - Math.max(0.012, w * 0.03), size = (w + 2 * Math.max(0.012, w * 0.03)) / pieces;
    if (!box.firstChild) box.replaceChildren(make("p", "hint", "Loading the original…"));
    const pictures = Array.from({ length: pieces }, (_, k) => {
      const img = new Image(), over = 0.02; // a word cut in two is whole in one of the pieces
      img.alt = k ? "" : "This line in the original document";
      const part = [from + k * size - (k ? over : 0), y0 - py, from + (k + 1) * size + (k < pieces - 1 ? over : 0), y1 + py];
      img.src = jobUrl(note.page.file, "/pages/" + note.page.number + "/image?dpi=220&box=" + part.map((v) => Math.min(1, Math.max(0, v)).toFixed(4)).join(","));
      return img;
    });
    Promise.all(pictures.map((img) => new Promise((ok, no) => { img.onload = ok; img.onerror = no; }))).then(
      () => { if (note.pieces === pieces) box.replaceChildren(...pictures); },
      () => { note.pieces = 0; box.replaceChildren(make("p", "hint", "The original could not be shown.")); },
    ).then(() => levelNotes(note.page));
  }

  // ``there``: the user has clicked into the note already, so leave the focus alone.
  function openNote(note, there) {
    if (!note) return;
    const page = note.page;
    showFile(page.file);
    if (opened && opened !== note) closeNote(false);
    opened = note;
    note.el.root.classList.add("on");
    placeNotes(page);
    headNote(note);
    loadShot(note);
    fitNote(note);
    levelNotes(page);
    light(page, note.index);
    if (there) return;
    note.el.text.focus({ preventScroll: true });
    note.el.text.select();
    intoView(note.el.root);
  }

  function closeNote(refocus) {
    const note = opened;
    if (!note) return;
    opened = null;
    note.el.root.classList.remove("on");
    if (holder) { holder.node.remove(); holder = null; }
    light(null);
    if (note.page.notes.includes(note)) headNote(note);
    levelNotes(note.page);
    const line = refocus && note.page.el.text.querySelector('.ln[data-i="' + note.index + '"]');
    if (!line) return;
    line.focus({ preventScroll: true });
    intoView(line);
  }

  function intoView(node) {
    const r = node.getBoundingClientRect(), top = document.querySelector(".app-header").offsetHeight;
    if (r.top < top + 8 || r.bottom > window.innerHeight - 8) goTo(node, "center");
  }

  // The text of a page is drawn afresh now and then, also under a note that stands in it.
  function keepFocus(page) {
    const at = document.activeElement;
    if (!opened || opened.page !== page || !opened.el.root.contains(at)) return () => {};
    const from = at.selectionStart, to = at.selectionEnd;
    return () => {
      if (document.activeElement === at || !at.isConnected) return;
      at.focus({ preventScroll: true });
      if (typeof from === "number") at.setSelectionRange(from, to);
    };
  }

  function startReview(file, pageNo) {
    const all = doubtful(file);
    openNote(all.find((n) => !pageNo || n.page.number === pageNo) || all[0]);
  }

  function nextNote(file, pageNo, index) {
    const all = doubtful(file);
    const next = all.find((n) => n.page.number > pageNo || (n.page.number === pageNo && n.index > index));
    if (next) return openNote(next);
    closeNote(false);
    toast(all.length ? plural(all.length, "line") + " still to check." : "All lines checked.");
    (all.length ? file.el.review : file.el.name).focus({ preventScroll: true });
  }

  async function acceptNote(note) {
    const page = note.page, index = note.index, el = note.el;
    if (el.ok.disabled) return;
    const what = correction(note);
    if (!what) return;
    if (opened && opened !== note) closeNote(false);
    el.ok.disabled = el.text.readOnly = true;
    headNote(note);
    try {
      const res = await api("POST", jobUrl(page.file, "/pages/" + page.number + "/check"), { line: index, was: note.was, ...what });
      const data = await res.json();
      // Go on to the next line, unless the user has turned to something else meanwhile.
      const goOn = current === page.file && (!opened || opened === note) && nobodyTypes(el.root);
      applyPage(page.file, data);
      refreshFile(page.file);
      updateMatches();
      if (goOn) nextNote(page.file, page.number, index);
    } catch (err) {
      toast("Not saved. " + explain(err.message));
    } finally {
      el.ok.disabled = el.text.readOnly = false;
      if (page.notes.includes(note)) headNote(note);
    }
  }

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

  const hitsIn = (file) => Array.from(file.pages.values()).reduce((a, p) => a + p.hits, 0);

  function updateMatches() {
    files.forEach(refreshLink);
    $("searchNav").hidden = !query;
    if (!query) return;
    const n = list().reduce((s, f) => s + hitsIn(f), 0);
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
    const hit = pieces[firsts[active]];
    showFile(list().find((f) => f.el.root.contains(hit)));
    goTo(hit, "center");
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
  function copyText(text, but) {
    const done = () => toast("Copied." + (but || ""));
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

  // Corrections typed into a note or an open page, but not saved.
  function unsaved(which) {
    const n = which.reduce((s, p) =>
      s + p.notes.filter(changed).length + (!p.el.editor.hidden && p.el.textarea.value !== p.editing ? 1 : 0), 0);
    return n ? " Without " + plural(n, "correction") + " not saved yet." : "";
  }

  $("copyAllBtn").addEventListener("click", () => copyText(plainText(ready()), unsaved(ready().flatMap(sorted))));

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
    toast((unread ? "Still reading " + plural(unread, "page") + ". This download has what is ready so far." : "Preparing your download.") + unsaved(which.flatMap(sorted)));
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
    // Pages being edited and corrections not saved yet are all that a refresh would lose.
    const open = Array.from(document.querySelectorAll(".page-editor:not([hidden]) textarea"));
    const typed = list().some((f) => doubtful(f).some(changed));
    if (open.length || typed || queue.length || uploading) { e.preventDefault(); e.returnValue = ""; }
  });

  // ---------- Questions about a document (knowledge graph) ----------
  const TYPE_COLOURS = {
    PERSON: "#7c3aed", ORG: "#0b8294", PLACE: "#0a7f57", DATE: "#a16207", ID: "#cf2f49",
    AMOUNT: "#2563eb", CONCEPT: "#9333ea", EVENT: "#be185d", OTHER: "#6b6b7b",
  };
  const colour = (t) => TYPE_COLOURS[String(t || "OTHER").toUpperCase()] || TYPE_COLOURS.OTHER;

  function showQuestions(file, show) {
    file.el.kgPanel.hidden = !show;
    file.el.kgToggle.setAttribute("aria-expanded", String(show));
    if (show && file.graph && !file.el.kgVizWrap.hidden) drawGraph(file);
  }

  function setupGraph(file) {
    const el = file.el;
    el.kgToggle.addEventListener("click", () => showQuestions(file, el.kgPanel.hidden));
    el.kgBuildBtn.addEventListener("click", () => buildGraph(file));
    el.kgRebuildBtn.addEventListener("click", () => buildGraph(file));
    el.kgForm.addEventListener("submit", (e) => { e.preventDefault(); askGraph(file); });
    el.kgExportBtn.addEventListener("click", () => exportGraph(file));
    el.kgVizToggle.addEventListener("click", () => toggleGraph(file));
  }

  function graphStatus(file, msg, kind) {
    file.el.kgStatus.textContent = msg ? ", " + msg[0].toLowerCase() + msg.slice(1) : "";
    file.el.kgStatus.className = "kg-status" + (kind ? " " + kind : "");
  }

  async function buildGraph(file) {
    const el = file.el, form = new FormData();
    if (!haveGemini()) {
      el.kgBuildNote.textContent = "This needs a free Gemini key. Add one in Settings, under Google Gemini key.";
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
      if (data.nodes && nobodyTypes(el.kgPanel)) el.kgQueryInput.focus();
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
      const b = make("button", "t plain", "page " + p);
      b.type = "button";
      b.addEventListener("click", () => {
        const page = file.pages.get(p);
        if (page) page.link.click();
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
