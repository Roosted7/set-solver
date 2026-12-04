// The calibration dialog, headless: a fake microphone loops a 2.2 s file with one "set!" (mic_calib.wav).
//  1. enableMic({calibrate:'ask'}) with nothing stored → dialog; Record → it should hear the shout → Use
//     → resolves {ok, calibrated:true}, set.voice.calib.v1 stored; then the looping "set!" must come
//     through as shout events (with the calibration applied).
//  2. fresh page: 'ask' → Skip → {calibrated:false}; 'ask' again → no dialog (skip remembered);
//     recalibrate() → dialog again → Skip.
// Screenshots (portrait 390x844 and landscape 844x390) go to <main checkout>/scratch/learn-mic/.
// usage: node scripts/learn/mic_calib_browser.mjs
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { serve, launch, SCRATCH } from './mic_lib.mjs';

const DOCS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../docs');
const PORTRAIT = { width: 390, height: 844 }, LANDSCAPE = { width: 844, height: 390 };
const { srv, port } = serve(DOCS);
const url = `http://localhost:${port}/__mic_test.html`;
const shot = async (page, name) => { const f = `${SCRATCH}/${name}.png`; await page.screenshot({ path: f }); console.log('  screenshot', f); };
const status = page => page.evaluate(() => document.querySelector('.micCal-st')?.innerText.replace(/\s+/g, ' ') ?? null);
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'OK  ' : 'FAIL'} ${what}`); if (!ok) fails++; };

// ---- 1. ask → Record → Use ----
{
  const { browser, page } = await launch(`${SCRATCH}/mic_calib.wav`, { loop: true, viewport: PORTRAIT });
  await page.goto(url); await page.waitForFunction(() => window.__ready);
  await page.evaluate(() => { window.__cal = mic.enableMic({ calibrate: 'ask' }).then(r => (window.__calRes = r)); });
  await page.waitForSelector('.micCal', { timeout: 10000 });
  await page.waitForTimeout(1800);   // let the meter and the rolling level history fill
  check(await page.evaluate(() => mic.micLevel() > 0), `meter moves (micLevel ${await page.evaluate(() => mic.micLevel().toFixed(2))})`);
  await shot(page, 'calib_portrait_1_idle');
  await page.click('.micCal button.go');   // Record
  await page.waitForTimeout(250);
  console.log('  while recording:', await status(page));
  await shot(page, 'calib_portrait_2_recording');
  await page.waitForFunction(() => [...document.querySelectorAll('.micCal-btns button')].some(b => b.textContent === 'Try again'), null, { timeout: 12000 });
  const st = await status(page);
  console.log('  result:', st);
  check(/Heard/.test(st), 'the shout was heard');
  await shot(page, 'calib_portrait_3_result');
  await page.setViewportSize(LANDSCAPE); await page.waitForTimeout(300);
  await shot(page, 'calib_landscape_3_result');
  const fits = await page.evaluate(() => { const r = document.querySelector('.micCal-card').getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth; });
  check(fits, 'dialog fits the landscape viewport');
  await page.setViewportSize(PORTRAIT);
  await page.click('.micCal button.go');   // Use
  const res = await page.evaluate(() => window.__cal.then(() => window.__calRes));
  check(res.ok && res.calibrated, `enableMic resolved ${JSON.stringify(res)}`);
  const stored = await page.evaluate(() => JSON.parse(localStorage.getItem('set.voice.calib.v1')));
  check(stored && Number.isFinite(stored.peak) && stored.durationMs > 100, 'calibration stored');
  console.log('  stored:', JSON.stringify({ ...stored, clip: stored?.clip ? `<${stored.clip.length} b64 chars>` : null, emb: stored?.emb ? `<${stored.emb.length}>` : null }));
  const info = await page.evaluate(() => mic.micInfo());
  console.log(`  detector after calibration: trigDb ${info.params.trigDb}, minAbsDb ${info.params.minAbsDb.toFixed(1)}`);
  check(!(await page.$('.micCal')), 'dialog closed');
  await page.evaluate(() => { window.__ev = []; });
  await page.waitForTimeout(5000);   // two more loops of the file
  const evs = await page.evaluate(() => window.__ev);
  const shouts = evs.filter(e => e.type === 'shout');
  console.log('  events after calibration:', evs.map(e => `${e.type}${e.p != null ? ` p=${e.p} sim=${e.sim ?? '-'} ${e.src}` : ''}`).join(' | '));
  check(shouts.length >= 2, `looping "set!" detected as shout after calibration (${shouts.length})`);
  await browser.close();
}

// ---- 2. ask → Skip; ask again → no dialog; recalibrate → dialog → Skip ----
{
  const { browser, page } = await launch(`${SCRATCH}/mic_calib.wav`, { loop: true, viewport: LANDSCAPE });
  await page.goto(url); await page.waitForFunction(() => window.__ready);
  await page.evaluate(() => { window.__cal = mic.enableMic({ calibrate: 'ask' }); });
  await page.waitForSelector('.micCal', { timeout: 10000 });
  await page.waitForTimeout(1200);
  await shot(page, 'calib_landscape_1_idle');
  await page.click('.micCal button:not(.go)');   // Skip
  const r1 = await page.evaluate(() => window.__cal);
  check(r1.ok && !r1.calibrated && !(await page.$('.micCal')), `skip → ${JSON.stringify(r1)}`);
  await page.evaluate(() => mic.disableMic());
  const r2 = await page.evaluate(() => mic.enableMic({ calibrate: 'ask' }));
  check(r2.ok && !(await page.$('.micCal')), `ask again after a skip → no dialog ${JSON.stringify(r2)}`);
  await page.evaluate(() => { window.__cal = mic.recalibrate(); });
  await page.waitForSelector('.micCal', { timeout: 5000 });
  check(true, 'recalibrate() opens the dialog');
  await page.click('.micCal button:not(.go)');
  const r3 = await page.evaluate(() => window.__cal);
  check(r3.ok && !r3.calibrated, `recalibrate → skip ${JSON.stringify(r3)}`);
  await page.evaluate(() => mic.disableMic());
  check(!(await page.evaluate(() => mic.micEnabled())), 'disableMic');
  await browser.close();
}
srv.close();
console.log(fails ? `${fails} check(s) failed` : 'all calibration checks passed');
process.exit(fails ? 1 : 0);
