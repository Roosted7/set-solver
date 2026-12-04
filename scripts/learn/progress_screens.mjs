// Progress screen test: loads docs/progress-demo.html in headless Chromium, renders several summary states
// in portrait / landscape / desktop, takes screenshots, exercises the interactions and fails on any
// console error, page error, horizontal overflow, text < 12 px, invalid example set or slow render.
//
// usage: node scripts/learn/progress_screens.mjs [outDir]
//   outDir defaults to <main checkout>/scratch/learn-progress (gitignored).
//   playwright-core: from node_modules, or <main checkout>/scratch/harness/node_modules (env HARNESS to override).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const docs = path.resolve(here, '../../docs');
const main = path.dirname(execSync('git rev-parse --path-format=absolute --git-common-dir', { cwd: here }).toString().trim());
const out = path.resolve(process.argv[2] || path.join(main, 'scratch/learn-progress'));
fs.mkdirSync(out, { recursive: true });

let chromium;
try { ({ chromium } = await import('playwright-core')); }
catch { ({ chromium } = await import(pathToFileURL(path.join(process.env.HARNESS || path.join(main, 'scratch/harness'), 'node_modules/playwright-core/index.mjs')).href)); }

const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.css': 'text/css' };
const srv = http.createServer((req, res) => {
  let p = path.join(docs, decodeURIComponent(req.url.split('?')[0]));
  if (p.endsWith('/')) p += 'index.html';
  fs.readFile(p, (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' }); res.end(d); });
}).listen(0);
const base = `http://localhost:${srv.address().port}/progress-demo.html`;

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/bin/chromium', headless: true });
const problems = [], notes = [];
const fail = msg => { problems.push(msg); console.log('FAIL', msg); };

const VIEWPORTS = { portrait: { width: 390, height: 844 }, landscape: { width: 844, height: 390 }, desktop: { width: 1280, height: 800 } };
const STATES = ['rich', 'demo', 'mid', 'early', 'new', 'empty', 'broken'];
const SHOOT = { rich: ['portrait', 'landscape', 'desktop'], demo: ['portrait'], mid: ['portrait'], early: ['portrait', 'landscape', 'desktop'], new: ['portrait'], empty: ['portrait'], broken: ['portrait'] };

async function newPage(vp, mobile) {
  const ctx = await browser.newContext({ viewport: VIEWPORTS[vp], deviceScaleFactor: 1, isMobile: mobile, hasTouch: mobile, acceptDownloads: true });
  const page = await ctx.newPage();
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') fail(`[${vp}] console ${m.type()}: ${m.text()}`); });
  page.on('pageerror', e => fail(`[${vp}] pageerror: ${e.message}`));
  page.on('requestfailed', r => fail(`[${vp}] request failed: ${r.url()}`));
  return { ctx, page };
}

// layout checks inside the overlay: no horizontal overflow, every text >= 12 px, nothing sticks out of a section
const checkLayout = (page, tag) => page.evaluate(tag => {
  const out = [], root = document.getElementById('progress'), sc = root.querySelector('.pg-scroll');
  if (sc.scrollWidth > sc.clientWidth + 1) out.push(`${tag}: horizontal overflow ${sc.scrollWidth} > ${sc.clientWidth}`);
  for (const el of root.querySelectorAll('*')) {
    if (el.closest('svg.cardart')) continue;
    const own = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    if (!own) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || el.closest('[hidden]')) continue;
    const fs = parseFloat(cs.fontSize);
    if (fs < 12) out.push(`${tag}: font ${fs}px on <${el.tagName.toLowerCase()} class="${el.getAttribute('class') || ''}"> "${el.textContent.trim().slice(0, 30)}"`);
  }
  for (const s of root.querySelectorAll('section')) {
    const r = s.getBoundingClientRect();
    for (const el of s.querySelectorAll('*')) {
      if (el.closest('svg.cardart') || el.closest('[hidden]')) continue;
      const b = el.getBoundingClientRect();
      if (b.width && (b.right > r.right + 1 || b.left < r.left - 1)) { out.push(`${tag}: <${el.tagName.toLowerCase()} class="${el.getAttribute('class') || ''}"> sticks out of its section`); break; }
    }
  }
  return out;
}, tag);

// screenshot of the visible screen, plus the whole scrolled content (viewport made as tall as the content)
async function shoot(page, name, vp) {
  await page.screenshot({ path: path.join(out, `${name}.png`) });
  const height = () => page.evaluate(() => { const r = document.getElementById('progress'); return r.querySelector('.pg-top').offsetHeight + r.querySelector('.pg-body').scrollHeight; });
  let h = await height();
  if (h > VIEWPORTS[vp].height + 4) {
    // off-screen cards have estimated heights (content-visibility) until shown: grow until the height is stable
    for (let i = 0, prev = 0; i < 5 && Math.abs(h - prev) > 1; i++) {
      await page.setViewportSize({ width: VIEWPORTS[vp].width, height: Math.min(h + 2, 8000) });
      await page.waitForTimeout(80);
      prev = h; h = await height();
    }
    await page.screenshot({ path: path.join(out, `${name}-full.png`) });
    await page.setViewportSize(VIEWPORTS[vp]);
    await page.waitForTimeout(30);
  }
}

// ---- all states x viewports ----
for (const vp of Object.keys(VIEWPORTS)) {
  const { ctx, page } = await newPage(vp, vp !== 'desktop');
  for (const st of STATES) {
    await page.goto(`${base}?state=${st}`);
    await page.waitForFunction(() => window.__ready && document.querySelector('#progress.open'));
    // the very first open in a fresh browser also pays for system font lookups (slow in headless Linux);
    // the budget applies to a normal open: close and open again
    // (other jobs on this machine make single timings noisy: take the median of 5 opens)
    const cold = await page.evaluate(() => window.__openMs);
    const ms = await page.evaluate(async () => {
      const t = [];
      for (let i = 0; i < 5; i++) {
        document.querySelector('#progress .pg-close').click();
        await new Promise(r => setTimeout(r, 30));
        window.__open(); t.push([window.__openMs, window.__renderMs]);
      }
      t.sort((a, b) => a[0] - b[0]);
      return [...t[0], t[2][0]];   // best and median: the best shows the screen's own cost, the median also other load
    });
    await page.waitForTimeout(250);   // fade-in
    notes.push(`${vp} ${st}: open ${ms[0].toFixed(1)} ms (render ${ms[1].toFixed(1)} ms, median open ${ms[2].toFixed(1)} ms; first open on this page ${cold.toFixed(1)} ms)`);
    if (ms[0] > 50) fail(`${vp} ${st}: openProgress took ${ms[0].toFixed(1)} ms (best of 5)`);
    for (const p of await checkLayout(page, `${vp} ${st}`)) fail(p);
    const sections = await page.$$eval('#progress section', s => s.map(x => x.className));
    const early = ['early', 'new', 'empty'].includes(st);
    if (early && !sections.includes('pg-welcome')) fail(`${vp} ${st}: no welcome card (${sections})`);
    if (early && sections.some(c => ['pg-speed', 'pg-patterns', 'pg-helps'].includes(c))) fail(`${vp} ${st}: charts shown to a new player (${sections})`);
    if (st === 'rich' && sections.length !== 7) fail(`${vp} rich: expected 7 parts, got ${sections}`);
    if (SHOOT[st].includes(vp)) await shoot(page, `${st}-${vp}`, vp);
  }
  await ctx.close();
}

// ---- interactions (portrait, rich) ----
{
  const { ctx, page } = await newPage('portrait', true);
  await page.goto(`${base}?state=rich`);
  await page.waitForFunction(() => window.__ready && document.querySelector('#progress.open'));
  await page.waitForTimeout(250);

  // every example set the screen can draw is a valid set of the right pattern
  const bad = await page.evaluate(async () => {
    const { exampleSet } = await import('./js/progress.js');
    const { PATTERNS, isSet, patternOf } = await import('./js/setinfo.js');
    const out = [];
    for (const p of PATTERNS) for (let seed = 0; seed < 200; seed++) {
      const s = exampleSet(p, seed * 7919 + 3);
      if (!s || new Set(s).size !== 3 || !isSet(...s) || patternOf(s) !== p) out.push(`${p}/${seed}: ${s}`);
    }
    if (exampleSet('SSSS') !== null || exampleSet('XYZW') !== null) out.push('invalid pattern accepted');
    return out;
  });
  bad.slice(0, 5).forEach(b => fail('exampleSet ' + b));

  // all drawn triples (missed, examples, coach) are valid sets
  const drawn = await page.evaluate(async () => {
    const { isSet } = await import('./js/setinfo.js');
    const names = ['1', '2', '3'], fills = ['open', 'solid', 'striped'], cols = ['red', 'green', 'purple'], shapes = ['diamond', 'oval', 'squiggle'];
    const lab = t => { const [n, f, c, s] = t.split(' '); return names.indexOf(n) * 27 + cols.indexOf(c) * 9 + shapes.indexOf(s) * 3 + fills.indexOf(f); };
    const out = [];
    for (const g of document.querySelectorAll('#progress .pg-cards, #progress .pg-other span')) {
      const ls = [...g.querySelectorAll('svg.cardart title')].map(t => lab(t.textContent));
      if (ls.length === 3 && !isSet(...ls)) out.push(ls.join(','));
    }
    return out;
  });
  drawn.forEach(d => fail('drawn triple is not a set: ' + d));

  // expand the fastest and the slowest pattern
  const rows = page.locator('#progress .pg-prow');
  await rows.first().click();
  await rows.last().click();
  if (await page.locator('#progress .pg-pat.open').count() !== 2) fail('pattern rows did not expand');
  if (await rows.first().getAttribute('aria-expanded') !== 'true') fail('aria-expanded not set');
  const ex1 = await page.locator('#progress .pg-pat.open').first().locator('.pg-ex').innerHTML();
  await page.locator('#progress .pg-pat.open').first().locator('.pg-link').click();
  const ex2 = await page.locator('#progress .pg-pat.open').first().locator('.pg-ex').innerHTML();
  if (ex1 === ex2) fail('"another example" did not change the cards');
  await rows.first().scrollIntoViewIfNeeded();
  await page.evaluate(() => document.querySelector('#progress .pg-pat.open').scrollIntoView({ block: 'start' }));
  await page.screenshot({ path: path.join(out, 'rich-portrait-expanded.png') });
  for (const p of await checkLayout(page, 'expanded')) fail(p);

  // missed: "show all"
  const before = await page.locator('#progress .pg-miss').count();
  await page.locator('#progress [data-act="more-missed"]').scrollIntoViewIfNeeded();
  const y0 = await page.evaluate(() => document.querySelector('#progress .pg-scroll').scrollTop);
  await page.locator('#progress [data-act="more-missed"]').click();
  const after = await page.locator('#progress .pg-miss').count();
  if (!(after > before)) fail(`show all missed: ${before} → ${after}`);
  if (await page.locator('#progress .pg-pat.open').count() !== 2) fail('show all lost the expanded rows');
  const y1 = await page.evaluate(() => document.querySelector('#progress .pg-scroll').scrollTop);
  if (Math.abs(y1 - y0) > 400) fail(`show all jumped the scroll position ${y0} → ${y1}`);

  // export
  const [dl] = await Promise.all([page.waitForEvent('download'), page.locator('#progress [data-act="export"]').click()]);
  const file = path.join(out, 'export.json');
  await dl.saveAs(file);
  try { JSON.parse(fs.readFileSync(file, 'utf8')); } catch { fail('export is not JSON'); }
  if (!/^set-learn-\d{4}-\d\d-\d\d\.json$/.test(dl.suggestedFilename())) fail('export file name ' + dl.suggestedFilename());

  // reset: confirm → cancel → confirm → erase → new-player screen
  await page.locator('#progress [data-act="reset"]').click();
  if (!await page.locator('#progress .pg-confirm').isVisible()) fail('reset confirm not shown');
  await page.locator('#progress .pg-confirm').scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(out, 'rich-portrait-reset-confirm.png') });
  await page.locator('#progress [data-act="reset-no"]').click();
  if (await page.locator('#progress .pg-confirm').isVisible()) fail('reset cancel did not hide the confirm');
  await page.locator('#progress [data-act="reset"]').click();
  await page.locator('#progress [data-act="reset-yes"]').click();
  await page.waitForTimeout(50);
  if (!await page.locator('#progress .pg-welcome').count()) fail('after reset: no welcome card');
  if (!/erased/.test(await page.locator('#progress .pg-flash').textContent())) fail('after reset: no message');
  if (await page.evaluate(() => document.querySelector('#progress .pg-scroll').scrollTop) !== 0) fail('after reset: not scrolled to the top');

  // import a file → back to the full screen
  await page.locator('#progress .pg-file').setInputFiles({ name: 'backup.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({ v: 0, hist: [], state: 'rich' })) });
  await page.waitForFunction(() => document.querySelector('#progress .pg-patterns'));
  if (!/Imported backup\.json/.test(await page.locator('#progress .pg-flash').textContent())) fail('import message missing');
  await page.screenshot({ path: path.join(out, 'rich-portrait-imported.png') });
  // a broken file → error message, screen stays
  await page.locator('#progress .pg-file').setInputFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from('{nope') });
  await page.waitForFunction(() => /Could not import/.test(document.querySelector('#progress .pg-msg')?.textContent || ''));
  await page.locator('#progress .pg-msg').scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(out, 'rich-portrait-import-error.png') });

  // close: Escape, Done button, back button (history)
  const len0 = await page.evaluate(() => history.length);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(50);
  if (await page.locator('#progress.open').count()) fail('Escape did not close');
  await page.evaluate(() => window.__open());
  await page.locator('#progress .pg-close').click();
  await page.waitForTimeout(50);
  if (await page.locator('#progress.open').count()) fail('Done did not close');
  await page.evaluate(() => window.__open());
  await page.goBack({ waitUntil: 'commit' }).catch(() => {});
  await page.waitForTimeout(100);
  if (await page.locator('#progress.open').count()) fail('back did not close');
  if (!page.url().includes('progress-demo.html')) fail('back left the page: ' + page.url());
  if (await page.evaluate(() => history.length) > len0 + 1) fail('history entries pile up');
  // focus returns to the opener
  await page.locator('#open').click();
  await page.keyboard.press('Escape');
  if (await page.evaluate(() => document.activeElement?.id) !== 'open') fail('focus not returned to the opener');
  // resize while open redraws the chart at the new width
  await page.evaluate(() => window.__open());
  await page.setViewportSize({ width: 600, height: 844 });
  await page.waitForTimeout(100);
  const cw = await page.evaluate(() => { const c = document.querySelector('#progress [data-chart="trend"]'); return [c.clientWidth, +c.querySelector('svg').getAttribute('width')]; });
  if (Math.abs(cw[0] - cw[1]) > 1) fail(`chart not redrawn on resize: ${cw}`);
  await ctx.close();
}

await browser.close(); srv.close();
console.log(notes.join('\n'));
console.log(`screenshots in ${out}`);
if (problems.length) { console.log(`${problems.length} problem(s)`); process.exit(1); }
console.log('progress screen: all checks passed');
