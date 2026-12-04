// Screenshots of learn mode in the simulator, portrait and landscape: racing, a hint, the player's win,
// a wrong triple and the app's call. Scripted with the simulator's hooks (window.__sim) and a plan hook
// (window.__learn.test.planHook) that sets the app's time and the hints for each board.
//
//   node scripts/learn/sim_shots.mjs [--out dir] [--seed 3]
import fs from 'node:fs';
import path from 'node:path';
import { serve, launch, repo } from './sim_browser.mjs';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const OUT = arg('out', path.join(repo, 'scratch/learn-referee')), SEED = arg('seed', '3');
fs.mkdirSync(OUT, { recursive: true });
const { srv, url } = serve(path.join(repo, 'docs'));
const browser = await launch();
const errors = [];

async function run(name, width, height) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 2 });
  page.on('pageerror', e => errors.push(`${name}: ${e.message}`));
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(`${name}: ${m.text()}`); });
  await page.addInitScript(() => { localStorage.setItem('set.learn.on', '1'); });
  await page.goto(`${url}?sim&seed=${SEED}`);
  await page.waitForFunction(() => window.__learn && window.__sim);
  const shot = async what => { await page.screenshot({ path: path.join(OUT, `${what}_${name}.png`) }); console.log('saved', `${what}_${name}.png`); };
  const until = (fn, arg, ms = 30000) => page.waitForFunction(fn, arg, { timeout: ms, polling: 100 });
  const state = () => page.evaluate(() => window.__learn.state().state);

  // plans for the next boards: 1) long, with two hints; 2) long, no hints; then whatever the stub says
  await page.evaluate(async () => {
    const { patternOf, patternWords, cardWords } = await import('./js/setinfo.js');
    let n = 0;
    window.__learn.test.planHook = plan => {
      n++;
      if (plan.noSet) return plan;
      const s = plan.sets[0];
      plan.app = { t: 60, setIndex: 0 };
      plan.hints = n === 1 ? [
        { t: 2.5, level: 1, setIndex: 0, text: `Look for a set with ${patternWords(patternOf(s))}`, say: '', cards: [] },
        { t: 4.0, level: 2, setIndex: 0, text: `It uses the ${cardWords(s[0])}`, say: '', cards: [s[0]] }] : [];
      return plan;
    };
  });
  // 1. racing, then the hints
  await until(() => window.__learn.state().state === 'race');
  await page.waitForTimeout(1200);
  await shot('racing');
  await until(() => window.__learn.state().round?.hintsShown.length >= 2);
  await page.waitForTimeout(400);
  await shot('hint');
  // 2. the player takes a set: result card
  await page.evaluate(() => window.__sim.pick(window.__learn.state().round.sets[0]));
  await until(() => window.__learn.log().results.length >= 1);
  await page.waitForTimeout(600);
  await shot('player_win');
  // 3. next board: a wrong triple (two cards of a set and a third that doesn't fit)
  await until(() => window.__learn.state().state === 'race');
  await page.waitForTimeout(800);
  await page.evaluate(async () => {
    const { isSet } = await import('./js/setinfo.js');
    const r = window.__learn.state().round, s = r.sets[0], third = r.B.find(l => !s.includes(l) && !isSet(s[0], s[1], l));
    window.__sim.pick([s[0], s[1], third]);
  });
  await until(() => window.__learn.state().round?.wrong.length >= 1);
  await page.waitForTimeout(500);
  await shot('wrong');
  // 4. the cards are put back; then the app's time comes
  await until(() => [...window.__learn.state().round.cards.values()].every(c => !c.out), null, 20000);
  await page.evaluate(() => { window.__learn.state().round.callAt = performance.now(); });
  await until(() => window.__learn.state().state === 'called');
  await page.waitForTimeout(250);
  await shot('app_call');
  await page.waitForTimeout(1200);
  await shot('app_call_after');
  console.log(name, 'final state', await state(), await page.evaluate(() => document.getElementById('status').textContent));
  await page.close();
}

await run('portrait', 390, 844);
await run('landscape', 844, 390);
console.log(errors.length ? 'ERRORS:\n  ' + errors.join('\n  ') : 'no page errors');
await browser.close(); srv.close();
