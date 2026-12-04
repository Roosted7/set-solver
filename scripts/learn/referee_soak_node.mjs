// Fast soak of the learn-mode referee in node: the simulator's table + "camera" (docs/js/sim.js), the real
// tracker (tracker.js) and the real referee (learn.js) under a virtual clock, with the auto-player racing
// the app. Same code as the browser's ?sim mode, minus drawing. Checks the outcome with referee_check.mjs.
//
//   node scripts/learn/referee_soak_node.mjs [--rounds 500] [--speed 1] [--seed 1] [--step 100] [--lag 70] [--out file.json]
import { analyze } from './referee_check.mjs';
import fs from 'node:fs';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const N = +arg('rounds', 500), SPEED = +arg('speed', 1), SEED = +arg('seed', 1), STEP = +arg('step', 100), LAG = +arg('lag', 70);
const OUT = arg('out', null), VERBOSE = process.argv.includes('-v');

// virtual clock for every module (performance.now, Date.now, setTimeout)
const SEED_RND = () => SEED * 31 + 7;
let T = 10000;
Object.defineProperty(performance, 'now', { value: () => T, configurable: true, writable: true });
const d0 = 1.75e12; Date.now = () => d0 + T;   // fixed: runs are reproducible
// seeded Math.random before anything is imported (skill.js keeps a reference to it)
{ let a = (SEED_RND() * 2654435761) >>> 0; Math.random = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const timers = [];
globalThis.setTimeout = (f, ms = 0, ...a) => { timers.push({ at: T + ms, f, a }); return timers.length; };
globalThis.clearTimeout = () => {};

const docs = new URL('../../docs/js/', import.meta.url);
const tracker = await import(new URL('tracker.js', docs));
const learn = await import(new URL('learn.js', docs));
const sim = await import(new URL('sim.js', docs));
const mic = await import(new URL('mic.js', docs));
const { aabb, longSide, median } = await import(new URL('geometry.js', docs));
mic.onVoice(learn.learnVoice);

const table = new sim.Table(sim.rng32(SEED * 7 + 1));
const rnd = sim.rng32(SEED);
const pipe = sim.makePipeline(table, { now: () => T, sleep: async () => {}, rnd, lag: LAG, detMs: STEP });
const auto = new sim.AutoPlayer(table, { speed: SPEED, rnd: sim.rng32(SEED * 13 + 5), now: () => T, shout: () => mic.fakeShout() });
learn.setLearnOn(true);
if (VERBOSE) learn.onLearn((type, d) => { if (!['touch', 'release', 'hold', 'unhold', 'commit', 'uncommit'].includes(type) || VERBOSE) console.log((T / 1000).toFixed(2), type, JSON.stringify(d, (k, v) => (k === 'result' || k === 'hint' ? undefined : v))); });

// same search-region policy as main.js
let stepNo = 0;
function region(now) {
  const live = tracker.tracks.filter(t => tracker.isLive(t, now));
  if (stepNo % 2 === 0 || live.length < 3) return null;
  const L = median(live.map(t => longSide(t.box))), bb = live.map(t => aabb(t.box));
  let x1 = Math.min(...bb.map(b => b[0])) - 1.2 * L, y1 = Math.min(...bb.map(b => b[1])) - 1.2 * L;
  let x2 = Math.max(...bb.map(b => b[2])) + 1.2 * L, y2 = Math.max(...bb.map(b => b[3])) + 1.2 * L;
  x1 = Math.max(0, x1); y1 = Math.max(0, y1); x2 = Math.min(sim.W, x2); y2 = Math.min(sim.H, y2);
  if ((x2 - x1) * (y2 - y1) > 0.6 * sim.W * sim.H) return null;
  return [x1, y1, x2 - x1, y2 - y1];
}

const t0 = Date.now(), wall = process.hrtime.bigint();
const R = learn.learnState();
while (R.results.length < N && T < 10000 + N * 60000) {
  const dt = STEP * (0.85 + 0.3 * rnd());
  T += dt;
  for (;;) { const due = timers.filter(x => x.at <= T); if (!due.length) break; for (const x of due) { timers.splice(timers.indexOf(x), 1); x.f(...x.a); } }
  table.tick(T); auto.tick(T);
  const now = T;
  stepNo++;
  const reg = region(now);
  const dets = await pipe.detect(null, sim.W, sim.H, reg);
  tracker.updateTracks(dets, now, reg);
  const reads = tracker.pickReads(now, 8);
  if (reads.length) { const res = await pipe.classify(null, reads.map(t => t.box)); reads.forEach((t, i) => tracker.addReading(t, res[i], now)); }
  tracker.setStepMs(dt);
  learn.updateLearn(now);
  if (process.env.TRACE_ROUND && R.round?.no === +process.env.TRACE_ROUND) {
    const r = R.round, rel = x => ((x - r.tBoard) / 1000).toFixed(3);
    console.log(rel(now), R.state, 'commit', r.commitAt ? rel(r.commitAt) : '-', 'hold', r.holdOn, [...r.cards.values()].filter(c => !c.still || c.touchAt).map(c => `${c.label}${c.vis ? '' : '-'}${c.touchAt ? '*' : ''} ms${c.missSince ? rel(c.missSince) : ''}`).join(' '),
      '| table', table.on(now - LAG).filter(c => !table.visible(c, now - LAG) || table.pos(c, now - LAG).moving).map(c => c.label + (table.visible(c, now - LAG) ? '~' : '-')).join(' '));
  }
  // watchdog: nothing decided for 5 simulated minutes = stuck
  const lastAt = R.results.length ? R.results[R.results.length - 1].decidedAt : 10000;
  if (T - lastAt > 300000) {
    console.log('STUCK at', (T / 1000).toFixed(1), 'state', R.state, R.status, 'cand', R.cand, 'lastKey', R.lastKey);
    console.log(' table on', table.on(T).map(c => c.label).join('.'), 'deck', table.deck.length, 'pending', JSON.stringify(table.pending), 'busy', table.busy(T));
    console.log(' auto', auto.key, JSON.stringify(auto.queue), 'busyUntil', auto.busyUntil, 'reacted', auto.reacted);
    console.log(' tracks', tracker.tracks.map(t => `${t.label}${t.known ? '' : '?'}${t.seen ? '' : '-'}${tracker.isMoving(t) ? '~' : ''}u${t.unreadable}`).join(' '));
    break;
  }
}
const log = learn.learnLog();
const rep = analyze({ results: log.results, events: log.events, truth: auto.truth, roundNo: R.roundNo, state: R.state, graceMs: 350 + STEP, closeMs: Math.max(400, STEP + LAG + 150) });
console.log(`simulated ${((T - 10000) / 60000).toFixed(1)} min in ${(Number(process.hrtime.bigint() - wall) / 1e9).toFixed(1)} s, ${stepNo} steps, ${table.games} decks`);
console.log(JSON.stringify(rep.stats, null, 1));
if (rep.disagreements.length) console.log('disagreements:\n  ' + rep.disagreements.join('\n  '));
console.log(rep.ok ? 'OK' : 'PROBLEMS:\n  ' + rep.problems.slice(0, 40).join('\n  '));
if (OUT) fs.writeFileSync(OUT, JSON.stringify({ stats: rep.stats, problems: rep.problems, disagreements: rep.disagreements, results: log.results, events: log.events, truth: auto.truth }, null, 0));
process.exit(rep.ok ? 0 : 1);
