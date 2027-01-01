// Uses the real page in a real browser, the way a person would. Not part of pytest.
//
//   python tests/ui/make_samples.py samples
//   (start the app on port 8000)
//   npm install playwright && npx playwright install chromium
//   node tests/ui/use_app.js http://localhost:8000/ samples [folder-for-screenshots] [part ...]
//
// Parts: basics, many, search, corrections, spaces, margin, originals, settings, texts, phone. All of them if none is named.
const { chromium } = require('playwright');
const fs = require('fs');
const [, , URL_, DIR, SHOTS, ...ONLY] = process.argv;
let failed = 0;
const ok = (name, good, extra = '') => { if (!good) failed++; console.log(good ? 'ok  ' : 'FAIL', name, extra); };

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true });
  const errors = [];
  const open = async (files = [], done = files.length) => { // a new tab, with these files read
    const tab = await ctx.newPage();
    tab.on('pageerror', (e) => errors.push(e.message));
    tab.on('dialog', (d) => d.accept());
    await tab.goto(URL_);
    if (files.length) await tab.setInputFiles('#fileInput', files.map((f) => `${DIR}/${f}`));
    if (done) await ready(tab, done);
    return tab;
  };
  const shot = async (tab, n) => { if (SHOTS) await tab.screenshot({ path: `${SHOTS}/${n}.png` }); };
  const ready = (tab, n) => tab.waitForFunction((k) => document.querySelectorAll('.status-dot.done').length >= k, n, { timeout: 300000 });
  const page = (n) => `.file-card:not([hidden]) .page-card:nth-child(${n})`;
  // One file is on the screen at a time, the others are links under its name.
  const show = async (tab, name) => { const link = tab.locator(`.others button:has-text("${name}")`); if (await link.isVisible()) await link.click(); };

  const fits = async (tab, what) => ok('fits a phone: ' + what, await tab.evaluate(() => document.documentElement.scrollWidth <= 360 && Array.from(document.querySelectorAll('button, input, select, textarea')).every((n) => { const r = n.getBoundingClientRect(); return !r.width || n.closest('.others, .table-wrap, .page-links, .sr') || (r.left >= 0 && r.right <= 360.5); })));

  const parts = {};

  parts.basics = async () => {
    const p = await open(['report.pdf']);
    await shot(p, '1-result');
    ok('table is shown as a table', await p.locator(`${page(2)} table tr`).count() === 5);

    await p.click(`${page(2)} [data-r=original]`);
    await p.waitForSelector('.page-image img');
    await shot(p, '2-original');

    for (const [title, ext] of [['Searchable PDF', 'pdf'], ['Word', 'docx'], ['Excel', 'xlsx'], ['Plain text', 'txt'], ['Markdown', 'md'], ['JSON', 'json']]) {
      await p.click('#downloadBtn');
      const [dl] = await Promise.all([p.waitForEvent('download', { timeout: 60000 }), p.click(`.menu-item:has-text("${title}")`)]);
      ok('download ' + title, fs.statSync(await dl.path()).size > 100 && dl.suggestedFilename().endsWith('.' + ext), dl.suggestedFilename());
    }

    await p.click('[data-r=review]');
    await p.waitForSelector('.line-note.on img', { timeout: 30000 });
    await shot(p, '3-check');
    await p.keyboard.type('CORRECTED LINE');
    await p.keyboard.press('Enter');
    await p.waitForFunction(() => document.querySelector('.pages').textContent.includes('CORRECTED LINE'), null, { timeout: 10000 }).catch(() => {});
    ok('checked line is corrected', (await p.textContent('.pages')).includes('CORRECTED LINE'));
    await p.keyboard.press('Escape');

    await p.click(`${page(1)} [data-r=edit]`);
    await p.fill(`${page(1)} textarea`, 'My own words about zebra crossings');
    await p.click(`${page(1)} [data-r=editSave]`);
    await p.waitForSelector(`${page(1)} .badge:has-text("edited")`);
    await p.fill('#searchInput', 'ZEBRA   crossings');
    await p.waitForTimeout(400);
    ok('search', /1 match/.test(await p.textContent('#searchCount')));
    await p.fill('#searchInput', '');
    await p.reload();
    await ready(p, 1);
    ok('refresh keeps files and edits', (await p.textContent('.pages')).includes('zebra'));

    const names = ['locked.pdf', 'broken.pdf', 'photo.jpg', 'headers.pdf'];
    const dt = await p.evaluateHandle((files) => {
      const d = new DataTransfer();
      files.forEach(([n, b64]) => d.items.add(new File([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], n, { type: n.endsWith('jpg') ? 'image/jpeg' : 'application/pdf' })));
      return d;
    }, names.map((n) => [n, fs.readFileSync(`${DIR}/${n}`).toString('base64')]));
    await p.dispatchEvent('body', 'drop', { dataTransfer: dt });
    await p.waitForSelector('[data-r=unlock]:not([hidden])', { timeout: 120000 });
    await ready(p, 3);
    const card = (n) => p.locator(`.file-card:has(h2:text-is("${n}"))`);
    await card('locked.pdf').locator('[data-r=password]').fill('1234');
    await p.keyboard.press('Enter');
    await ready(p, 4);
    ok('one file is shown, the others are links', await p.locator('.file-card:visible').count() === 1 && await p.locator('.others button:visible').count() === 4);
    ok('locked PDF opens', (await card('locked.pdf').textContent()).includes('Account statement'));
    ok('broken file is explained', (await card('broken.pdf').locator('.file-error').textContent()).includes('damaged'));
    ok('sideways photo is read', (await card('photo.jpg').textContent()).includes('SHREE AGRO'));
    ok('headers are hidden', !(await card('headers.pdf').locator('.pages').textContent()).includes('NORTHERN'));
    await show(p, 'headers.pdf');
    ok('a link goes to its file', await card('headers.pdf').isVisible() && await p.evaluate(() => document.activeElement.textContent) === 'headers.pdf');
    await card('headers.pdf').locator('[data-r=headers]').click();
    await p.waitForTimeout(700);
    ok('headers come back', (await card('headers.pdf').locator('.pages').textContent()).includes('NORTHERN'));
  };

  parts.many = async () => {
    const q = await open([1, 2, 3, 4, 5, 6, 7, 8].map((i) => `scan${i}.pdf`), 0);
    await q.waitForTimeout(1500);
    const answered = await Promise.race([q.evaluate(async () => (await fetch('/api/capabilities')).status), new Promise((r) => setTimeout(() => r(0), 20000))]);
    ok('page still answers with 8 files open', answered === 200);
    await ready(q, 8);
    await q.setViewportSize({ width: 360, height: 740 });
    await fits(q, 'eight files');
  };

  parts.search = async () => {
    // Search: while files are still being read, in a long file, and with odd characters.
    const s = await open();
    const count = () => s.textContent('#searchCount'), marks = () => s.locator('.page-text mark').count();
    await s.fill('#searchInput', 'paddy').catch(() => {});
    await s.setInputFiles('#fileInput', [`${DIR}/scan1.pdf`, `${DIR}/scan2.pdf`]);
    await s.waitForSelector('.page-card', { timeout: 60000 });
    await s.fill('#searchInput', 'paddy');
    await s.waitForFunction(() => document.querySelectorAll('.status-dot.done').length === 2, null, { timeout: 120000 });
    await s.waitForTimeout(400);
    ok('count follows pages that come in', /^2 matches/.test(await count()) && await marks() === 2, await count());
    await s.setInputFiles('#fileInput', [`${DIR}/contract.pdf`]);
    await s.waitForFunction(() => document.querySelectorAll('.status-dot.done').length === 3, null, { timeout: 120000 });
    await s.setViewportSize({ width: 900, height: 860 });
    ok('labels stay on one line, also beside 60 page buttons', await s.evaluate(() => Array.from(document.querySelectorAll('.app-header .t, .page-nav > :first-child')).every((n) => n.offsetHeight < 45)));
    await s.setViewportSize({ width: 1280, height: 860 });
    for (const word of ['total', 'e']) {
      await s.fill('#searchInput', '');
      await s.waitForTimeout(400);
      const from = Date.now();
      await s.click('#searchInput');
      await s.keyboard.type(word, { delay: 250 });
      await s.waitForTimeout(200);
      await s.evaluate(() => document.body.offsetHeight);
      const took = Date.now() - from - 250 * word.length;
      ok('typing "' + word + '" in a long file does not freeze the page', took < 5000 && await marks() > 4000, took + ' ms, ' + await count());
    }
    await s.fill('#searchInput', '<b>&amp;');
    await s.waitForTimeout(500);
    ok('text that looks like HTML is found and stays text', /^2400 matches/.test(await count()), await count());
    await s.click('#searchNext');
    await s.click('#searchNext');
    ok('stepping', /^2 of 2400/.test(await count()) && await s.locator('mark.active').count() === 1, await count());
    await s.fill('#searchInput', '');
  };

  parts.corrections = async () => {
    // Corrections: a page with typed text and a picture, and a line checked beside an open editor.
    const m = await open(['mixed.pdf', 'report.pdf']);
    const mc = (n) => m.locator(`.file-card:has(h2:text-is("${n}"))`);
    await mc('mixed.pdf').locator('[data-r=edit]').click();
    const box = mc('mixed.pdf').locator('.page-editor textarea');
    await box.fill((await box.inputValue()).replace('1,152,718.00', '1,152,817.00'));
    await mc('mixed.pdf').locator('[data-r=editSave]').click();
    await m.waitForTimeout(500);
    ok('says what the searchable PDF will not take over', /own text stays as it is/.test(await m.textContent('#toast')));
    await show(m, 'report.pdf');
    const third = mc('report.pdf').locator('.page-card').nth(2);
    await third.locator('[data-r=edit]').click();
    const area = third.locator('.page-editor textarea');
    await area.fill((await area.inputValue()) + '\nA line of my own');
    await mc('report.pdf').locator('[data-r=review]').click();
    await m.keyboard.type('CHECKED BESIDE THE EDITOR');
    await m.keyboard.press('Enter');
    await m.waitForTimeout(600);
    await m.keyboard.press('Escape');
    await third.locator('[data-r=editSave]').click();
    await m.waitForTimeout(600);
    const now = await third.textContent();
    ok('checking a line does not block an open editor', now.includes('CHECKED BESIDE THE EDITOR') && now.includes('A line of my own') && !(await area.isVisible()));
  };

  parts.spaces = async () => {
    // Text lined up with spaces gets letters of one width, other text does not.
    const w = await open(['report.pdf']);
    const write = async (text) => {
      await w.click(`${page(1)} [data-r=edit]`);
      await w.fill(`${page(1)} .page-editor textarea`, text);
      await w.click(`${page(1)} [data-r=editSave]`);
      await w.waitForFunction(() => document.querySelector('.page-editor').hidden);
      return w.locator(`${page(1)} .fixed`).allTextContents();
    };
    const lined = await write('Stock of the week\n\nRice      20 bags\nWheat    105 bags\nMaize     30 bags\n\nCounted by hand');
    ok('lined up text keeps its columns', lined.length === 1 && lined[0] === 'Rice      20 bags\nWheat    105 bags\nMaize     30 bags', JSON.stringify(lined));
    const loose = await write('Example Institute    2023 - 2027\nComputer Science    Grade 8.1\nWeather logger    March 2025');
    ok('gaps alone do not change the letters', loose.length === 0, JSON.stringify(loose));
  };

  parts.margin = async () => {
    // Checking in the margin. The rows of this table have empty cells, and all but one are in doubt.
    const c = await open();
    const sent = [];
    c.on('request', (r) => { if (r.url().endsWith('/check')) sent.push(r.postDataJSON()); });
    await c.setInputFiles('#fileInput', [`${DIR}/list.pdf`]);
    await ready(c, 1);
    const cells = (word) => c.locator(`tr.ln:has-text("${word}")`).evaluate((r) => Array.from(r.children, (x) => x.textContent));
    const notes = c.locator('.notes .line-note'), count0 = await notes.count();
    ok('every doubtful line has a note in the margin', count0 >= 4 && count0 === await c.locator('.low').count(), count0 + ' notes');
    const level = await c.evaluate(() => Array.from(document.querySelectorAll('.notes .line-note'), (n) => n.getBoundingClientRect().top - document.querySelector(`.ln[data-i="${n.dataset.i}"]`).getBoundingClientRect().top));
    ok('notes stand level with their lines, or below the note before', Math.abs(level[0]) < 12 && level.every((d) => d > -12), level.map(Math.round).join(' '));
    await c.locator('tr.low:has-text("Labour")').focus();
    await c.keyboard.press('Enter');
    const field = c.locator('.line-note.on textarea');
    ok('Enter on a doubtful line opens its note', await field.evaluate((x) => x === document.activeElement) && /^Labour \| 37 \| {2}\| \S/.test(await field.inputValue()), await field.inputValue());
    await field.fill('Labour | 38 |  | 18,300.00');
    await c.keyboard.press('Enter');
    await c.waitForFunction(() => /Labour38/.test(document.querySelector('.pages').textContent));
    ok('a corrected row keeps its empty cells', JSON.stringify(await cells('Labour')) === '["Labour","38","","18,300.00"]', JSON.stringify(await cells('Labour')));
    ok('the server is told what stands in each column', sent.length === 1 && JSON.stringify(sent[0].cells) === '["Labour","38","","18,300.00"]', JSON.stringify(sent[0] && sent[0].cells));
    await c.waitForFunction(() => document.activeElement.tagName === 'TEXTAREA', null, { timeout: 5000 }).catch(() => {});
    ok('Enter goes on to the next doubtful line', /1,?\.?171/.test(await field.inputValue()), await field.inputValue());
    await field.fill('Total |  |  | 1,171,018.00 typed');
    await c.evaluate(async () => { // another line of this page is saved meanwhile
      const id = sessionStorage.getItem('pdfx_file'), job = await (await fetch('/api/jobs/' + id)).json(), line = job.pages[0].lines.findIndex((l) => l.confidence < 0.85);
      await fetch(`/api/jobs/${id}/pages/1/check`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ line, was: job.pages[0].lines[line].text, text: job.pages[0].lines[line].text }) });
    });
    await c.waitForFunction((n) => document.querySelectorAll('.low').length === n, count0 - 2);
    ok('typing survives an update of the page', await field.inputValue() === 'Total |  |  | 1,171,018.00 typed' && await field.evaluate((x) => x === document.activeElement));
    ok('says what is not saved yet', /not saved yet/.test(await c.locator('.line-note.on .note-head').textContent()));
    await c.click('#downloadBtn');
    await Promise.all([c.waitForEvent('download'), c.click('.menu-item:has-text("Plain text")')]);
    ok('a download says that a correction is missing', /Without 1 correction not saved yet/.test(await c.textContent('#toast')), await c.textContent('#toast'));
    await field.focus();
    await c.keyboard.press('Escape');
    ok('Escape goes back to the line', await c.locator('.line-note.on').count() === 0 && await c.evaluate(() => document.activeElement.matches('tr.low')));
    const untouched = c.locator('tr.low:has-text("422")'), before = await untouched.textContent();
    await untouched.click();
    await c.keyboard.press('Enter');
    await c.waitForFunction((n) => document.querySelectorAll('.low').length === n, count0 - 3);
    ok('confirming a line sends it unchanged', sent[1].text === sent[1].was && !sent[1].cells && (await c.textContent('.grid')).includes(before));
  };

  parts.originals = async () => {
    // Originals beside the text.
    const c = await open(['list.pdf']);
    await c.click('#originalsBtn');
    await c.waitForSelector('.shot img', { timeout: 30000 });
    ok('no notes in the margin while the original is there', await c.locator('.notes .line-note').count() === 0);
    const fourth = c.locator('tr.ln').nth(3); // misprinted, so go by its place
    await fourth.hover();
    const spot = await c.locator('.hl.lit').boundingBox(), pic = await c.locator('.shot').boundingBox(), at = (spot.y + spot.height / 2 - pic.y) / pic.height;
    ok('pointing at a line shows it in the original', Math.abs(at - (120 + 72 - 4) / 842) < 0.02, at.toFixed(3));
    await c.locator('.hl.doubt').last().click();
    ok('a doubtful place in the original opens its note under the line', await c.locator('tr.low + tr.note-row textarea').evaluate((x) => x === document.activeElement));
    await shot(c, '4-originals');
    await c.keyboard.press('Escape');
    await c.evaluate(() => scrollTo(0, 120));
    for (const id of ['#settingsBtn', '#settingsBtn', '#downloadBtn']) await c.click(id);
    ok('buttons in the bar do not move the page', await c.evaluate(() => scrollY) === 120 && await c.isVisible('#menu'));
    await c.keyboard.press('Escape');

    // Several files: search goes from file to file, a refresh comes back to the same one.
    await c.setInputFiles('#fileInput', [`${DIR}/headers.pdf`]);
    await ready(c, 2);
    ok('a new file is shown at once, with its originals', await c.locator('h2:text-is("headers.pdf")').isVisible() && await c.locator('.page-card.split:visible').count() === 5);
    await c.click('.page-links:visible button:text-is("5")');
    await c.waitForTimeout(500);
    ok('page buttons go to the page', await c.evaluate(() => { const r = document.querySelector('.file-card:not([hidden]) .page-card:nth-child(5)').getBoundingClientRect(); return r.top >= 0 && r.top < innerHeight / 2 && document.activeElement.tagName === 'H3'; }));
    await c.fill('#searchInput', await fourth.locator('> *').first().evaluate((x) => x.textContent));
    await c.waitForFunction(() => /1 match/.test(document.querySelector('.others').textContent));
    await c.keyboard.press('Enter');
    ok('search goes to the file with the match', await c.locator('h2:text-is("list.pdf")').isVisible() && await c.locator('mark.active').isVisible());
    await c.fill('#searchInput', '');
    await c.reload();
    await ready(c, 2);
    ok('a refresh keeps the file on the screen and the originals', await c.locator('h2:text-is("list.pdf")').isVisible() && await c.locator('.page-card.split:visible').count() === 1);
    await c.click('#originalsBtn'); // the browser remembers it
  };

  parts.settings = async () => {
    // Settings reach the server.
    const c = await open(['headers.pdf']);
    await c.evaluate(() => { // note down what the page sends
      const real = window.fetch;
      window.uploads = [];
      window.fetch = (url, o) => { if (url === '/api/upload') window.uploads.push(Object.fromEntries(Array.from(o.body).filter((x) => typeof x[1] === 'string'))); return real(url, o); };
    });
    await c.click('#settingsBtn');
    await c.selectOption('#modeSelect', 'fast');
    await c.selectOption('#langSelect', 'latin');
    await c.click('summary:text("More options")');
    await c.uncheck('#removeHeadersToggle');
    await c.check('#forceOcrToggle');
    await c.keyboard.press('Escape');
    ok('Escape closes the settings', !await c.isVisible('#settings') && await c.evaluate(() => document.activeElement.id) === 'settingsBtn');
    await c.setInputFiles('#fileInput', [`${DIR}/scan1.pdf`]);
    const used = await c.evaluate(() => ['mode', 'lang', 'online', 'handwriting', 'force_ocr', 'remove_headers'].map((n) => window.uploads[0][n]).join());
    ok('settings are used for the next file', used === 'fast,latin,false,false,true,false', used);
    await c.click('#settingsBtn');
    await c.selectOption('#handSelect', 'gemini');
    ok('choosing Gemini asks for the key', await c.isVisible('#onlineKey'));
    await c.setInputFiles('#fileInput', [`${DIR}/scan2.pdf`]);
    ok('without a key nothing is sent, and the page says why', await c.evaluate(() => window.uploads.length) === 1 && /needs a key/.test(await c.locator('.file-card:visible .file-error').textContent()));
    const names0 = await c.locator('.others button').count();
    await c.locator('.file-card:visible [data-r=remove]').click();
    ok('removing a file shows the next one', await c.locator('.file-card:visible').count() === 1 && await c.locator('.others button').count() === names0 - 1);
    while (await c.locator('.file-card:visible').count()) await c.locator('.file-card:visible [data-r=remove]').click();
    ok('after the last one the start page is back', await c.isVisible('#dropzone') && await c.isVisible('#modeSelect'));
  };

  parts.texts = async () => {
    // What the page says about where files go, at home and on the public site.
    const says = async (hosted) => {
      const h = await ctx.newPage();
      h.on('pageerror', (e) => errors.push(e.message));
      if (hosted) await h.route(URL_, async (r) => { const res = await r.fetch(); await r.fulfill({ response: res, body: (await res.text()).replace('<html ', '<html data-hosted ') }); });
      await h.goto(URL_);
      await h.evaluate(() => document.querySelectorAll('details').forEach((d) => { d.open = true; }));
      const text = await h.evaluate(() => document.body.innerText + ' ' + Array.from(document.querySelectorAll('option'), (o) => o.textContent).join(' '));
      await h.close();
      return text.replace(/\s+/g, ' ');
    };
    const home = await says(false), site = await says(true);
    ok('at home: private, and no word of a server', /Files are read on this computer/.test(home) && /Typed pages stay on this computer/.test(home) && !/server|public demo/.test(home));
    ok('on the public site: files go to a server, nothing is "on this computer"', /Files are sent to its server/.test(site) && /half an hour after you close the page/.test(site) && /on this server/.test(site) && !/on this computer|Nothing is sent/.test(site));
    ok('both say what goes to Google', [home, site].every((x) => /sends the image of every scanned page to Google/.test(x)));
  };

  parts.phone = async () => {
    // A phone, 360 px wide.
    const m = await open();
    await m.setViewportSize({ width: 360, height: 740 });
    await fits(m, 'start page');
    await m.setInputFiles('#fileInput', [`${DIR}/report.pdf`, `${DIR}/scan1.pdf`]);
    await ready(m, 2);
    await fits(m, 'a file with a table');
    await m.locator('.low:visible').first().click();
    ok('on a phone the note opens under its line', await m.locator('.page-text .note-row textarea').evaluate((x) => x === document.activeElement));
    await fits(m, 'checking a line');
    await shot(m, '5-phone');
    await m.click('#settingsBtn');
    await fits(m, 'settings');
    await m.keyboard.press('Escape');
    await m.click('.file-card:visible [data-r=kgToggle]');
    ok('questions open', await m.isVisible('[data-r=kgBuildBtn] >> visible=true'));
    await fits(m, 'questions');
    await m.click('#downloadBtn');
    await fits(m, 'menu');
  };

  for (const [name, run] of Object.entries(parts)) {
    if (ONLY.length && !ONLY.includes(name)) continue;
    await run();
    for (const tab of ctx.pages()) await tab.close(); // eight files in several tabs are a lot for a small computer
  }

  ok('no script errors', !errors.length, errors.join(' | '));
  await browser.close();
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.log('FAIL', e.message.slice(0, 500)); process.exit(1); });
