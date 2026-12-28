// Uses the real page in a real browser, the way a person would. Not part of pytest.
//
//   python tests/ui/make_samples.py samples
//   (start the app on port 8000)
//   npm install playwright && npx playwright install chromium
//   node tests/ui/use_app.js http://localhost:8000/ samples [folder-for-screenshots]
const { chromium } = require('playwright');
const fs = require('fs');
const [, , URL_, DIR, SHOTS] = process.argv;
let failed = 0;
const ok = (name, good, extra = '') => { if (!good) failed++; console.log(good ? 'ok  ' : 'FAIL', name, extra); };

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, acceptDownloads: true });
  const p = await ctx.newPage();
  const errors = [];
  p.on('pageerror', (e) => errors.push(e.message));
  p.on('dialog', (d) => d.accept());
  const shot = async (n) => { if (SHOTS) await p.screenshot({ path: `${SHOTS}/${n}.png` }); };
  const ready = (n) => p.waitForFunction((k) => document.querySelectorAll('.status-dot.done').length >= k, n, { timeout: 300000 });
  const page = (n) => `.page-card:nth-child(${n})`;

  await p.goto(URL_);
  await p.setInputFiles('#fileInput', [`${DIR}/report.pdf`]);
  await ready(1);
  await shot('1-result');
  ok('table is shown as a table', await p.locator(`${page(2)} table tr`).count() === 5);

  await p.click(`${page(2)} [data-r=original]`);
  await p.waitForSelector('.page-image img');
  await shot('2-original');

  for (const [title, ext] of [['Searchable PDF', 'pdf'], ['Word', 'docx'], ['Excel', 'xlsx'], ['Plain text', 'txt'], ['Markdown', 'md'], ['JSON', 'json']]) {
    await p.click('#downloadBtn');
    const [dl] = await Promise.all([p.waitForEvent('download', { timeout: 60000 }), p.click(`.menu-item:has-text("${title}")`)]);
    ok('download ' + title, fs.statSync(await dl.path()).size > 100 && dl.suggestedFilename().endsWith('.' + ext), dl.suggestedFilename());
  }

  if (await p.locator('[data-r=review]').first().isVisible()) {
    await p.locator('[data-r=review]').first().click();
    await p.waitForFunction(() => !document.getElementById('reviewImg').hidden, null, { timeout: 30000 });
    await shot('3-check');
    await p.fill('#reviewText', 'CORRECTED LINE');
    await p.keyboard.press('Enter');
    await p.waitForTimeout(800);
    await p.keyboard.press('Escape');
    ok('checked line is corrected', (await p.textContent('.pages')).includes('CORRECTED LINE'));
  }

  await p.click(`${page(1)} [data-r=edit]`);
  await p.fill(`${page(1)} textarea`, 'My own words about zebra crossings');
  await p.click(`${page(1)} [data-r=editSave]`);
  await p.waitForSelector(`${page(1)} .badge:has-text("edited")`);
  await p.fill('#searchInput', 'ZEBRA   crossings');
  await p.waitForTimeout(400);
  ok('search', /1 match/.test(await p.textContent('#searchCount')));
  await p.fill('#searchInput', '');
  await p.reload();
  await ready(1);
  ok('refresh keeps files and edits', (await p.textContent('.pages')).includes('zebra'));

  const names = ['locked.pdf', 'broken.pdf', 'photo.jpg', 'headers.pdf'];
  const dt = await p.evaluateHandle((files) => {
    const d = new DataTransfer();
    files.forEach(([n, b64]) => d.items.add(new File([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], n, { type: n.endsWith('jpg') ? 'image/jpeg' : 'application/pdf' })));
    return d;
  }, names.map((n) => [n, fs.readFileSync(`${DIR}/${n}`).toString('base64')]));
  await p.dispatchEvent('body', 'drop', { dataTransfer: dt });
  await p.waitForSelector('[data-r=unlock]:not([hidden])', { timeout: 120000 });
  await ready(3);
  const card = (n) => p.locator(`.file-card:has(h2:text-is("${n}"))`);
  await card('locked.pdf').locator('[data-r=password]').fill('1234');
  await p.keyboard.press('Enter');
  await ready(4);
  ok('locked PDF opens', (await card('locked.pdf').textContent()).includes('Account statement'));
  ok('broken file is explained', (await card('broken.pdf').locator('.file-error').textContent()).includes('damaged'));
  ok('sideways photo is read', (await card('photo.jpg').textContent()).includes('SHREE AGRO'));
  ok('headers are hidden', !(await card('headers.pdf').locator('.pages').textContent()).includes('NORTHERN'));
  await card('headers.pdf').locator('[data-r=headers]').click();
  await p.waitForTimeout(700);
  ok('headers come back', (await card('headers.pdf').locator('.pages').textContent()).includes('NORTHERN'));

  const q = await ctx.newPage();
  await q.goto(URL_);
  await q.setInputFiles('#fileInput', [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `${DIR}/scan${i}.pdf`));
  await q.waitForTimeout(1500);
  const answered = await Promise.race([q.evaluate(async () => (await fetch('/api/capabilities')).status), new Promise((r) => setTimeout(() => r(0), 20000))]);
  ok('page still answers with 8 files open', answered === 200);
  await q.waitForFunction(() => document.querySelectorAll('.status-dot.done').length === 8, null, { timeout: 300000 });

  // Search: while files are still being read, in a long file, and with odd characters.
  const s = await ctx.newPage();
  s.on('pageerror', (e) => errors.push(e.message));
  await s.goto(URL_);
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

  // Corrections: a page with typed text and a picture, and a line checked beside an open editor.
  const m = await ctx.newPage();
  m.on('pageerror', (e) => errors.push(e.message));
  await m.goto(URL_);
  await m.setInputFiles('#fileInput', [`${DIR}/mixed.pdf`, `${DIR}/report.pdf`]);
  await m.waitForFunction(() => document.querySelectorAll('.status-dot.done').length === 2, null, { timeout: 120000 });
  const mc = (n) => m.locator(`.file-card:has(h2:text-is("${n}"))`);
  await mc('mixed.pdf').locator('[data-r=edit]').click();
  const box = mc('mixed.pdf').locator('textarea');
  await box.fill((await box.inputValue()).replace('1,152,718.00', '1,152,817.00'));
  await mc('mixed.pdf').locator('[data-r=editSave]').click();
  await m.waitForTimeout(500);
  ok('says what the searchable PDF will not take over', /own text stays as it is/.test(await m.textContent('#toast')));
  const third = mc('report.pdf').locator('.page-card').nth(2);
  await third.locator('[data-r=edit]').click();
  const area = third.locator('textarea');
  await area.fill((await area.inputValue()) + '\nA line of my own');
  await mc('report.pdf').locator('[data-r=review]').click();
  await m.waitForTimeout(300);
  await m.fill('#reviewText', 'CHECKED BESIDE THE EDITOR');
  await m.keyboard.press('Enter');
  await m.waitForTimeout(500);
  await m.click('#reviewClose');
  await third.locator('[data-r=editSave]').click();
  await m.waitForTimeout(600);
  const now = await third.textContent();
  ok('checking a line does not block an open editor', now.includes('CHECKED BESIDE THE EDITOR') && now.includes('A line of my own') && !(await area.isVisible()));

  await q.setViewportSize({ width: 360, height: 740 });
  ok('fits a phone', await q.evaluate(() => document.documentElement.scrollWidth <= 360));
  if (SHOTS) await q.screenshot({ path: `${SHOTS}/4-phone.png` });
  ok('no script errors', !errors.length, errors.join(' | '));
  await browser.close();
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.log('FAIL', e.message.slice(0, 500)); process.exit(1); });
