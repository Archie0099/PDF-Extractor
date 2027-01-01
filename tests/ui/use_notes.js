// Checks doubtful lines, and what can go wrong while someone works on them. Not part of pytest.
//
//   python tests/ui/made_up_reader.py <folder> 8001      (makes the files and starts the app)
//   node tests/ui/use_notes.js http://localhost:8001/ <folder> [part ...]
//
// Parts: rows, odd, twins, late, again, slow, dense, phone, settings, places. All of them if none is named.
const { chromium } = require('playwright');
const [, , URL_, DIR, ...ONLY] = process.argv;
let failed = 0;
const ok = (name, good, extra = '') => { if (!good) failed++; console.log(good ? 'ok  ' : 'FAIL', name, extra); };

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true });
  ctx.setDefaultTimeout(8000);
  const errors = [];
  const open = async (...files) => {
    const p = await ctx.newPage();
    p.asked = [];
    p.on('pageerror', (e) => errors.push(e.message));
    p.on('dialog', (d) => { p.asked.push(d.message()); if (p.say === 'no') d.dismiss(); else d.accept(); });
    await p.goto(URL_);
    if (files.length) await p.setInputFiles('#fileInput', files.map((f) => `${DIR}/${f}`));
    await p.waitForFunction((n) => document.querySelectorAll('.status-dot.done').length >= n, files.length, { timeout: 60000 });
    return p;
  };
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const lines = (p) => p.evaluate(async () => (await (await fetch('/api/jobs/' + sessionStorage.getItem('pdfx_file'))).json()).pages[0].lines);
  const low = (p, k) => p.locator('.low').nth(k);
  const field = (p) => p.locator('.line-note.on textarea');
  const active = (p) => p.evaluate(() => { const a = document.activeElement; return a.id || a.dataset.r || a.tagName; });
  const slow = (p, what, ms) => p.route(what, async (r) => { await wait(ms); await r.continue(); });

  const parts = {};

  // A table row shows its cells with bars between them.
  parts.rows = async () => {
    const p = await open('table.pdf');
    const row = async (k) => (await lines(p))[1 + k].cells;
    const write = async (word, text) => { await p.locator('tr.ln').nth(word).click(); const was = await field(p).inputValue(); await field(p).fill(text); await p.keyboard.press('Enter'); await wait(350); return was; };
    ok('a row shows its empty cells', await write(3, 'Transport |  |  | 18,300.00') === ' |  |  | 18,300.00');
    ok('a name added in front stands in the first column', (await row(3)).join('/') === 'Transport///18,300.00', (await row(3)).join('/'));
    await write(5, 'Total | 905 |  | 1,171,018.00');
    ok('an amount added in the middle stands where it was put', (await row(5)).join('/') === 'Total/905//1,171,018.00', (await row(5)).join('/'));
    await write(4, 'Labour |  | 37 | 18,300.00');
    ok('an entry can be moved to another column', (await row(4)).join('/') === 'Labour//37/18,300.00', (await row(4)).join('/'));
    await write(2, 'Gunny bags | 409 | 12.50 | 300.00 | 373,826.00');
    ok('one bar too many is not saved, and the page says why', (await row(2)).join('/') === 'Gunny bags/409//373,826.00' && /4 columns/.test(await p.textContent('#toast')), await p.textContent('#toast'));
    ok('and what was typed is still there', await field(p).inputValue() === 'Gunny bags | 409 | 12.50 | 300.00 | 373,826.00');
    await write(2, 'Gunny bags | 409 | 914.00 | 373,826.00');
    ok('then it can be saved', (await row(2)).join('/') === 'Gunny bags/409/914.00/373,826.00');
    await write(1, 'Paddy PR-126 425 1384.00 584,048.00');
    ok('a row typed without bars is not guessed at', (await row(1)).join('/') === 'Paddy PR-126/422/1384.00/584,048.00' && /4 columns/.test(await p.textContent('#toast')), (await row(1)).join('/'));
    await field(p).fill('Paddy PR-126 | 422 | 1384.00 | 584,048.00');
    await p.keyboard.press('Enter');
    await wait(350);
    const text = (await lines(p)).slice(1, 7).map((l) => l.text), at = text[1].indexOf('1384.00') + 7;
    ok('the text keeps its columns', text[2].indexOf('914.00') + 6 === at && text[4].indexOf('37') + 2 === at, '\n' + text.join('\n'));
  };

  // Rows with bars in their own text, and a row that is emptied.
  parts.odd = async () => {
    const p = await open('bars.pdf', 'table.pdf');
    for (const [k, from, to] of [[1, '30.00', '30.09'], [2, '10.00', '10.09']]) {
      await p.locator('.file-card:not([hidden]) tr.ln').nth(k).click();
      await field(p).fill((await field(p).inputValue()).replace(from, to));
      await p.keyboard.press('Enter');
      await wait(350);
      const row = (await lines(p))[1 + k].cells;
      ok('a cell with bars in it can stay as it is, row ' + k, row.length === 3 && row[2] === to, JSON.stringify(row));
    }
    await p.click('.others button:has-text("table.pdf")');
    const card = p.locator('.file-card:not([hidden])');
    await card.locator('[data-r=edit]').click();
    const area = card.locator('.page-editor textarea');
    await area.fill((await area.inputValue()).replace('Purchase list', 'My heading'));
    await card.locator('[data-r=review]').click();
    await field(p).fill(' |  |  | ');
    await p.keyboard.press('Enter');
    await wait(400);
    await p.keyboard.press('Escape');
    await card.locator('[data-r=editSave]').click();
    await wait(400);
    const text = await card.locator('.page-text').textContent();
    ok('an edit can be saved after a row was emptied beside it', /My heading/.test(text) && !/Qty/.test(text) && !await area.isVisible(), await p.textContent('#toast'));
    ok('the emptied row is not shown, and the table stays whole', await card.locator('table').count() === 1 && await card.locator('tr.ln').count() === 5);
  };

  // Two lines that were read the same are told apart by their places.
  parts.twins = async () => {
    const p = await open('twins.pdf');
    const notes = p.locator('.page-card:first-child .line-note');
    const second = await notes.nth(1).evaluate((n) => n.dataset.i);
    await notes.nth(1).locator('textarea').fill('Rice bags 28');
    await p.click('[data-r=headers]');
    await p.waitForFunction((i) => document.querySelectorAll('.page-card:first-child .line-note')[1].dataset.i !== i, second);
    await p.locator('.line-note textarea').evaluateAll((all) => all.find((t) => t.value === 'Rice bags 28').focus());
    await p.keyboard.press('Enter');
    await wait(400);
    const text = (await lines(p)).slice(0, 3).map((l) => l.text).join(' / ');
    ok('a correction goes to its own line, not to its twin', text === 'NORTHERN GRAIN STORE / Rice bags 20 / Rice bags 28', text);
  };

  // An answer that comes late must not undo a newer correction on the screen.
  parts.late = async () => {
    const p = await open('lines.pdf');
    let first = true;
    await p.route('**/check', async (r) => { const late = first; first = false; const a = await r.fetch(); if (late) await wait(1200); await r.fulfill({ response: a }); });
    await low(p, 0).click();
    await field(p).fill('First corrected');
    await p.keyboard.press('Enter');
    await p.keyboard.press('Escape');
    await p.waitForFunction(() => document.querySelectorAll('.low').length === 5);
    await low(p, 3).click();
    await field(p).fill('Later corrected');
    await p.keyboard.press('Enter');
    await wait(1700);
    const text = await p.textContent('.page-text');
    ok('a late answer does not undo a newer correction', /First corrected/.test(text) && /Later corrected/.test(text) && await p.locator('.low').count() === 4, text.replace(/\s+/g, ' ').slice(0, 160));
  };

  // Reading a page again must not swallow what was typed.
  parts.again = async () => {
    const p = await open('lines.pdf', 'fails.pdf');
    const type = async () => { await low(p, 1).click(); await field(p).fill('My correction'); };
    const again = async () => { await p.click('.file-card:not([hidden]) [data-r=redo]'); await p.click('.menu-item:has-text("From the page image")'); };
    await type();
    p.say = 'no';
    await again();
    ok('asks before a page with typed corrections is read again', p.asked.length === 1 && /1 correction/.test(p.asked[0]), p.asked.join());
    ok('no means no', await p.locator('.line-note textarea').nth(1).inputValue() === 'My correction');
    await p.click('.others button:has-text("fails.pdf")');
    await p.locator('.file-card:not([hidden]) .low').nth(1).click();
    await field(p).fill('My correction');
    p.say = 'yes';
    await again();
    await p.waitForSelector('.page-card.busy', { state: 'attached' });
    await p.waitForFunction(() => !document.querySelector('.page-card.busy'));
    await wait(200);
    ok('if the reading fails, the typed text is still there', (await p.locator('.file-card:not([hidden]) .line-note textarea').evaluateAll((all) => all.map((t) => t.value))).includes('My correction'));
    ok('the focus is still on the page', await active(p) !== 'BODY', await active(p));
  };

  // A slow answer must not take the keyboard away.
  parts.slow = async () => {
    const p = await open('lines.pdf');
    await slow(p, '**/check', 1200);
    await low(p, 0).click();
    await field(p).fill('First line, corrected');
    await p.keyboard.press('Enter');
    ok('the field is closed for typing while it is being saved', await field(p).evaluate((t) => t.readOnly));
    await p.keyboard.press('Escape');
    await p.click('#searchInput');
    await p.keyboard.type('good');
    await wait(1500);
    await p.keyboard.type(' line');
    ok('typing goes on where one was', await p.inputValue('#searchInput') === 'good line' && (await p.locator('.line-note textarea').evaluateAll((all) => all.map((t) => t.value).join())).indexOf('Doubtful line number 2 here') === 0, await p.inputValue('#searchInput'));
    ok('and the correction was saved', (await lines(p))[1].text === 'First line, corrected');
    await p.fill('#searchInput', '');
    await low(p, 0).click();
    await p.keyboard.press('Enter');
    await wait(1600);
    ok('who waits gets the next line', await active(p) === 'text' && /number 3/.test(await field(p).inputValue()), await field(p).inputValue());
    await p.setInputFiles('#fileInput', `${DIR}/twins.pdf`);
    await p.waitForSelector('.line-note:visible img');
    const sent = [];
    p.on('request', (r) => { if (r.url().endsWith('/check')) sent.push(1); });
    await p.locator('[data-r=ok]:visible').nth(1).click();
    await wait(300); // Firefox reports it a moment later
    ok('the first click on Correct counts', sent.length === 1, sent.length + ' sent');
    await wait(1500);

    // The same for the facts, which can take a minute.
    await p.route('**/api/capabilities', (r) => r.fulfill({ json: { handwriting: true, online_demo: true, languages: [{ code: 'en', label: 'English' }], max_upload_mb: 200 } }));
    await p.route('**/api/graph/build', async (r) => { await wait(900); await r.fulfill({ json: { nodes: 3, edges: 2 } }); });
    await p.reload();
    await p.waitForSelector('.low:visible');
    await p.click('[data-r=kgToggle]:visible');
    await p.click('[data-r=kgBuildBtn]:visible');
    await p.click('#searchInput');
    await p.keyboard.type('while');
    await wait(1200);
    await p.keyboard.type(' waiting');
    ok('finding the facts does not take the keyboard', await p.inputValue('#searchInput') === 'while waiting', await p.inputValue('#searchInput'));
    ok('the offline model can be chosen, also behind Gemini', (await p.locator('#handSelect option').evaluateAll((o) => o.map((x) => x.value).join())) === ',model,gemini,gemini-model');
  };

  // Many doubtful lines on one page.
  parts.dense = async () => {
    const p = await open('sixty.pdf');
    const apart = () => p.evaluate(() => { const n = document.querySelector('.line-note.on'), l = document.querySelector(`.ln[data-i="${n.dataset.i}"]`).getBoundingClientRect(), r = n.getBoundingClientRect(); return { gap: Math.round(r.top - l.top), seen: l.top > 0 && l.bottom < innerHeight && r.top > 0 && r.top < innerHeight }; });
    for (const k of [7, 39, 59]) {
      await low(p, k).click();
      await p.waitForSelector('.line-note.on img');
      await wait(150);
      const a = await apart();
      ok('note ' + (k + 1) + ' of 60 stands beside its line', a.seen && Math.abs(a.gap) < 60, JSON.stringify(a));
    }
    const high = await p.evaluate(() => [document.querySelector('.page-card').offsetHeight, document.querySelector('.page-text').offsetHeight]);
    ok('the page does not grow to many times its text', high[0] < high[1] * 1.5, high.join(' / '));
    await p.keyboard.press('Escape');
    ok('Escape goes back to a line that can be seen', await p.evaluate(() => { const r = document.activeElement.getBoundingClientRect(); return document.activeElement.matches('.low') && r.top > 60 && r.bottom < innerHeight; }));
  };

  parts.phone = async () => {
    const p = await open('wide.pdf');
    await p.setViewportSize({ width: 360, height: 740 });
    const inside = () => p.evaluate(() => Array.from(document.querySelectorAll('.line-note.on, .line-note.on *')).filter((n) => n.offsetWidth).every((n) => { const r = n.getBoundingClientRect(); return r.left >= 0 && r.right <= 361; }));
    await low(p, 2).click();
    ok('a note in a wide table fits a phone', await inside());
    await p.keyboard.press('Escape');
    await p.evaluate(() => { document.querySelector('.table-wrap').scrollLeft = 400; });
    await p.locator('tr.low').nth(3).locator('td').nth(6).click();
    ok('also when the table is scrolled to the side', await inside());
    await p.setViewportSize({ width: 1280, height: 860 });
    await wait(300);
    ok('a wider window keeps the keyboard in the note', await active(p) === 'text' && await field(p).isVisible(), await active(p));
  };

  parts.settings = async () => {
    const p = await open();
    await p.evaluate(() => document.querySelectorAll('details').forEach((d) => { d.open = true; }));
    const says = async () => (await p.locator('#settings').innerText()).replace(/\s+/g, ' ');
    ok('says that typed pages stay here, with the exception', /Typed pages stay on this computer, unless their own text is unreadable/.test(await says()));
    ok('does not say the key stays only in the browser', !/kept only in this browser/.test(await says()));
    await p.check('#forceOcrToggle');
    ok('says that typed pages go too when their text is ignored', /typed pages are sent too/.test(await says()) && !/Typed pages stay/.test(await says()));
    await p.uncheck('#forceOcrToggle');

    // What was set when a file was added counts, not what is set when its turn comes.
    await p.fill('#onlineKey', 'made-up-key');
    const sent = [];
    await p.exposeFunction('note', (x) => sent.push(x));
    await p.evaluate(() => { const real = window.fetch; window.fetch = async (u, o) => { if (u === '/api/upload') { window.note(o.body.get('online') + ' ' + o.body.get('online_key')); await new Promise((r) => setTimeout(r, 500)); } return real(u, o); }; });
    await p.setInputFiles('#fileInput', ['lines.pdf', 'fails.pdf', 'twins.pdf', 'table.pdf'].map((f) => `${DIR}/${f}`));
    ok('the first file has the focus', await active(p) === 'name', await active(p));
    await p.click('#settingsBtn');
    await p.selectOption('#handSelect', 'gemini');
    await p.waitForFunction(() => document.querySelectorAll('.status-dot.done').length === 4, null, { timeout: 20000 });
    ok('files that wait keep the settings they were added with', sent.length === 4 && sent.every((x) => x === 'false '), sent.join(', '));
    await p.selectOption('#handSelect', '');
    await p.locator('#settings summary').last().focus();
    for (let k = 0; k < 8 && await p.isVisible('#settings'); k++) await p.keyboard.press('Tab');
    ok('the panel closes when one steps out of it', !await p.isVisible('#settings'));
    await p.click('#settingsBtn');
    await p.click('h2:visible', { position: { x: 5, y: 5 } }).catch(() => {});
    ok('and when one clicks beside it', !await p.isVisible('#settings'));
  };

  parts.places = async () => {
    const p = await open('long.pdf', 'tall.pdf');
    for (const n of [100, 5, 61]) {
      await p.click(`.page-links:visible button:text-is("${n}")`);
      await wait(500);
      const top = await p.evaluate((k) => Math.round(document.querySelector(`.file-card:not([hidden]) .page-card:nth-child(${k})`).getBoundingClientRect().top), n);
      ok('the button for page ' + n + ' goes there', top >= 61 && top < 90, top);
      await p.evaluate(() => scrollTo(0, 0));
    }
    await p.click('.others button:has-text("tall.pdf")');
    await p.click('.file-card:not([hidden]) [data-r=original]');
    await p.waitForSelector('.shot img');
    const seen = [];
    for (const k of [3, 30, 60, 78]) {
      await p.locator('.file-card:not([hidden]) .ln').nth(k).hover();
      await wait(80);
      seen.push(await p.evaluate(() => { const h = document.querySelector('.hl.lit').getBoundingClientRect(), b = document.querySelector('.page-image:not([hidden])').getBoundingClientRect(); return h.top >= b.top - 1 && h.bottom <= b.bottom + 1; }));
    }
    ok('the original of a tall page follows the line', seen.every(Boolean), seen.join());
    await p.setInputFiles('#fileInput', require('fs').readdirSync(DIR).filter((f) => f.startsWith('A very long')).map((f) => `${DIR}/${f}`));
    await p.waitForFunction(() => document.querySelectorAll('.status-dot.done').length === 3);
    await p.click('.others button:has-text("tall.pdf")');
    await p.setViewportSize({ width: 360, height: 740 });
    ok('a very long name leaves room for the others', await p.locator('.others button:has-text("A very long")').evaluate((b) => b.getBoundingClientRect().width < 340));
    await p.setViewportSize({ width: 900, height: 740 });
    ok('and its state stays on one line', await p.locator('.others button:has-text("A very long")').evaluate((b) => b.offsetHeight < 48 && Array.from(b.children).pop().offsetHeight < 30));
    await p.click('.others button:has-text("A very long")');
    await p.locator('.low:visible').click();
    await p.evaluate(() => { navigator.clipboard.writeText = () => Promise.resolve(); });
    await p.keyboard.type('Half typed');
    await p.click('.file-card:not([hidden]) [data-r=copy]');
    await wait(100);
    ok('copying a page says that a correction is missing', /Without 1 correction not saved yet/.test(await p.textContent('#toast')), await p.textContent('#toast'));
  };

  for (const [name, run] of Object.entries(parts)) {
    if (ONLY.length && !ONLY.includes(name)) continue;
    try { await run(); } catch (e) { ok(name + ' ran to its end', false, e.message.split('\n')[0]); }
    for (const tab of ctx.pages()) await tab.close();
  }
  ok('no script errors', !errors.length, errors.join(' | '));
  await browser.close();
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.log('FAIL', e.message.slice(0, 500)); process.exit(1); });
