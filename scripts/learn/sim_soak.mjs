// Soak test of learn mode in headless Chromium: the real app (docs/) with ?sim (simulated table, no camera,
// no models) and the auto-player racing the app, sped up with ts. Checks every recorded round against the
// simulator's ground truth (referee_check.mjs) and fails on page errors.
//
//   node scripts/learn/sim_soak.mjs [--rounds 300] [--auto 1] [--ts 8] [--seed 1] [--minutes 20] [--out dir] [--size 390x844]
import fs from 'node:fs';
import path from 'node:path';
import { serve, launch, repo } from './sim_browser.mjs';
import { analyze } from './referee_check.mjs';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const ROUNDS = +arg('rounds', 300), AUTO = arg('auto', '1'), TS = arg('ts', '8'), SEED = arg('seed', '1'), MINUTES = +arg('minutes', 20);
const OUT = arg('out', path.join(repo, 'scratch/learn-referee')), [VW, VH] = arg('size', '1280x800').split('x').map(Number);
fs.mkdirSync(OUT, { recursive: true });

const { srv, url } = serve(path.join(repo, 'docs'));
const browser = await launch();
const page = await browser.newPage({ viewport: { width: VW, height: VH } });
const errors = [];
page.on('pageerror', e => errors.push('pageerror: ' + e.message));
page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push('console: ' + m.text().slice(0, 300)); });
page.on('response', r => { if (r.status() >= 400 && !/favicon/.test(r.url())) errors.push(`http ${r.status()} ${r.url()}`); });
await page.addInitScript(() => { localStorage.setItem('set.learn.on', '1'); });
await page.goto(`${url}?sim&auto=${AUTO}&ts=${TS}&seed=${SEED}`);
await page.waitForFunction(() => window.__learn && window.__sim, null, { timeout: 30000 });

const t0 = Date.now();
let last = -1;
while (Date.now() - t0 < MINUTES * 60000) {
  await page.waitForTimeout(5000);
  const s = await page.evaluate(() => ({ n: window.__learn.log().results.length, state: window.__learn.state().state, stats: document.getElementById('stats').textContent.split('\n')[0], status: document.getElementById('status').textContent }));
  if (s.n !== last) { console.log(`${((Date.now() - t0) / 1000).toFixed(0)}s  rounds ${s.n}  ${s.state}  ${s.stats}  "${s.status}"`); last = s.n; }
  if (s.n >= ROUNDS) break;
  if (errors.length > 20) break;
}
const data = await page.evaluate(() => {
  const L = window.__learn.log(), R = window.__learn.state();
  return { results: L.results, events: L.events, truth: window.__sim.truth(), roundNo: R.roundNo, state: R.state,
    stepMs: performance.now && window.__last ? { nRead: window.__last.nRead, detMs: window.__last.detMs } : null,
    score: [document.getElementById('scoreYou').textContent, document.getElementById('scoreApp').textContent] };
});
await page.screenshot({ path: path.join(OUT, `soak_end_${SEED}.png`) });
const rep = analyze({ ...data, graceMs: 450, closeMs: 450 });
console.log(JSON.stringify(rep.stats, null, 1));
console.log('score shown:', data.score.join(' – '));
if (rep.disagreements.length) console.log('disagreements:\n  ' + rep.disagreements.join('\n  '));
if (errors.length) console.log('PAGE ERRORS:\n  ' + [...new Set(errors)].slice(0, 20).join('\n  '));
console.log(rep.ok && !errors.length ? 'OK' : 'PROBLEMS:\n  ' + rep.problems.slice(0, 40).join('\n  '));
fs.writeFileSync(path.join(OUT, `soak_${SEED}.json`), JSON.stringify({ stats: rep.stats, problems: rep.problems, disagreements: rep.disagreements, errors, ...data }));
await browser.close(); srv.close();
process.exit(rep.ok && !errors.length ? 0 : 1);
