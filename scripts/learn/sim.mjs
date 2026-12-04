// Simulated games against the learn-mode app, with a synthetic player whose skill is known.
//   node scripts/learn/sim.mjs [winrate|recover|speedup|hints|timing|all] [--seeds N] [--rounds N]
// Results are printed and saved as JSON in <main checkout>/scratch/learn-skill/.
//
// Player: competing Weibull clocks per set with a known β, k, t0 (same model family, different values
// from the prior). Hints raise the hinted set's rate from the moment they are shown (×3 / ×10 / ×40).
// Referee: the player wins if their time < app call + GRACE; hints show only while nobody has won yet;
// the app wins → censorT = call + GRACE. Real dealing: 81-card deck, 12 on the table, +3 on a no-set board,
// the taken set is replaced; end of deck → new game. A long break every SESSION rounds.
import { mkdirSync, writeFileSync } from 'node:fs';
import { execSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { findSets, patternOf, PATTERNS, ATTRS, VALUES, setKey } from '../../docs/js/setinfo.js';
import * as skill from '../../docs/js/skill.js';
import { features, _internals as I } from '../../docs/js/skill.js';
import { mulberry32, gauss, shuffled, mean, sd, fmt } from './common.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
export const OUT = (() => {
  try { return join(dirname(resolve(HERE, execSync('git rev-parse --git-common-dir', { cwd: HERE }).toString().trim())), 'scratch/learn-skill'); }
  catch { return resolve(HERE, '../../scratch/learn-skill'); }
})();

const GRACE = 0.4, HINT_MULT = { 1: 3, 2: 10, 3: 40 }, SESSION = 40;
const expRand = r => { let u = 0; while (!u) u = r(); return -Math.log(u); };

// ---------- synthetic players ----------
// weak spots differ from the prior on purpose: shape and fill barely help, purple and striped are hard
export function makePlayer(kind = 'avg') {
  const b = new Float64Array(I.NF);
  const spec = {
    avg: { same: [0.9, 1.5, 0.3, 0.2], alldiff: -0.6, vals: { 'color.purple': -0.5, 'fill.striped': -0.4, 'number.3': 0.3 }, size: -1.0, k: 1.8, t0: 0.7, rating: 8 },
    novice: { same: [0.5, 1.2, 0.6, 0.6], alldiff: -0.2, vals: { 'shape.squiggle': -0.4 }, size: -1.8, k: 1.3, t0: 0.9, rating: 20 },
    expert: { same: [0.7, 0.9, 0.8, 0.5], alldiff: 0.0, vals: { 'color.green': 0.3 }, size: -1.2, k: 2.4, t0: 0.6, rating: 3.5 },
  }[kind];
  spec.same.forEach((v, a) => { b[I.F_SAME + a] = v; });
  b[I.F_ALLDIFF] = spec.alldiff; b[I.F_SIZE] = spec.size;
  for (const [key, v] of Object.entries(spec.vals)) { const [attr, val] = key.split('.'), a = ATTRS.indexOf(attr); b[I.F_VAL + a * 3 + VALUES[attr].indexOf(val)] = v; }
  const P = { kind, beta: b, k: spec.k, t0: spec.t0, ns: { mu: Math.log(spec.rating * 1.8), sig: 0.5 } };
  // β0 so that the rating (median on the fixed random boards) is spec.rating
  const th = new Float64Array(I.D); th.set(b); th[I.IK] = P.k;
  th[0] = 0; const r0 = trueRating({ ...P, beta: th });
  b[0] = P.k * Math.log((r0 - P.t0) / I.W_REF) - P.k * Math.log((spec.rating - P.t0) / I.W_REF);
  return P;
}
const asTheta = P => { const th = new Float64Array(I.D); th.set(P.beta); th[I.IK] = P.k; return th; };
export const trueRating = P => I.ratingOf(asTheta(P)) - I.T0 + P.t0;
export function truth(P) {
  const th = asTheta(P), k = P.k;
  const pat = Object.fromEntries(PATTERNS.map(p => [p, P.t0 + I.W_REF * (Math.LN2 / Math.exp(I.patternLogRate(th, p))) ** (1 / k)]));
  const attrs = ATTRS.map((attr, a) => Math.exp(-I.sameEff(th, a) / k));
  const vals = ATTRS.flatMap((attr, a) => VALUES[attr].map((_, v) => { const o = I.F_VAL + a * 3; return Math.exp(-(th[o + v] - (th[o] + th[o + 1] + th[o + 2]) / 3) / k); }));
  return { rating: trueRating(P), pat, attrs, vals, size: Math.exp(-th[I.F_SIZE] * Math.log(15 / 12) / k), k };
}
// true weakness of each set (log time ratio vs the player's average set), like the model's
const trueWeak = (P, X) => { const th = asTheta(P), avg = I.avgLogRate(th); return X.map(x => (avg - (dot(x, th) - th[I.F_SIZE] * x[I.F_SIZE])) / P.k); };
const dot = (x, th) => { let u = 0; for (let i = 0; i < I.NF; i++) u += x[i] * th[i]; return u; };

// ---------- one simulated player, many rounds ----------
export function simulate({ seed = 1, rounds = 400, target = 0.5, kind = 'avg', hints = 'on', speedupAt = -1, speedup = 2, abandonP = 0.02, wrongP = 0.01, timing = false, snapAt = [], tweak = null } = {}) {
  const r = mulberry32(seed * 7919 + 13), P = makePlayer(kind);
  tweak?.(P);
  let clock = Date.UTC(2026, 2, 1, 9) + seed * 1e7;
  skill.initSkill(null, { random: mulberry32(seed * 104729 + 7), now: () => clock });
  skill.resetSkill();
  skill.setTarget(target);
  let deck = shuffled(r), board = deck.splice(0, 12);
  const log = [], times = { plan: [], record: [], summary: [] }, snaps = {};
  let i = 0, lastBreak = 0;
  while (i < rounds) {
    const sets = findSets(board);
    if (!sets.length && !deck.length) { deck = shuffled(r); board = deck.splice(0, 12); continue; }   // end of the game
    if (speedupAt >= 0 && i === speedupAt) P.beta[0] += P.k * Math.log(speedup);
    if (i % SESSION === 0 && i !== lastBreak) { clock += 20 * 3600e3; lastBreak = i; }
    const t0 = performance.now();
    const plan = skill.planRound({ labels: board });
    if (timing) times.plan.push(performance.now() - t0);
    const base = { playerT: null, takenSet: null, censorT: null, appCalledT: null, hintsShown: [], wrong: [] };
    let res, entry = { i, nCards: board.length, nSets: sets.length, noSet: plan.noSet };
    if (plan.noSet) {
      const tn = 1 + Math.exp(P.ns.mu + P.ns.sig * gauss(r) + Math.log(board.length / 12));
      res = tn < plan.app.t ? { ...base, plan, winner: 'player', how: 'dealt', playerT: tn } : { ...base, plan, winner: 'app', how: 'call', censorT: plan.app.t, appCalledT: plan.app.t };
      clock += (Math.min(tn, plan.app.t) + 5) * 1000;
      board.push(...deck.splice(0, 3));
    } else if (r() < abandonP) {
      res = { ...base, plan, winner: 'none', how: 'abandoned' };
      entry.abandoned = true; clock += 5000;
    } else {
      const X = plan.sets.map(s => features(s, board.length)), th = asTheta(P), rates = X.map(x => Math.exp(dot(x, th)));
      const Lam = rates.reduce((a, b) => a + b, 0);
      // competing clocks (W scale), then hints: memoryless redraw of the hinted set from the hint on
      const ws = rates.map(l => I.W_REF * (expRand(r) / l) ** (1 / P.k)), shown = [];
      if (hints !== 'off') for (const h of plan.hints) {
        const wh = h.t - P.t0;
        if (Math.min(...ws) <= wh) break;
        shown.push({ t: h.t, level: h.level, setIndex: h.setIndex });
        ws[h.setIndex] = I.W_REF * ((wh / I.W_REF) ** P.k + expRand(r) / (rates[h.setIndex] * HINT_MULT[h.level])) ** (1 / P.k);
      }
      const sBest = ws.indexOf(Math.min(...ws)), T = P.t0 + ws[sBest];
      const wrong = r() < wrongP;
      entry.pAppExact = Math.exp(-Lam * (Math.max(plan.app.t + GRACE - P.t0, 0) / I.W_REF) ** P.k);   // P(app wins) without hints
      const hintsShown = hints === 'naive' ? [] : shown;    // 'naive' = hints help but the model is not told
      if (wrong) res = { ...base, plan, winner: 'app', how: 'wrong', wrong: [{ t: T, labels: [0, 1, 5] }] };
      else if (T < plan.app.t + GRACE) res = { ...base, plan, winner: 'player', how: 'grab', playerT: T, takenSet: plan.sets[sBest], hintsShown };
      else res = { ...base, plan, winner: 'app', how: 'call', censorT: plan.app.t + GRACE, appCalledT: plan.app.t, hintsShown };
      const tw = trueWeak(P, X);
      Object.assign(entry, {
        scored: true, appWon: res.winner === 'app', playerT: T, appT: plan.app.t, expected: plan.expected.median,
        hintsPlanned: plan.hints.length, hintsShown: shown.length, hintedWin: shown.length > 0 && res.winner === 'player',
        weakMaxTrue: Math.max(...tw), hintWeakTrue: plan.hints.length ? tw[plan.hints[0].setIndex] : null,
        hintIsTrueWeakest: plan.hints.length ? tw[plan.hints[0].setIndex] === Math.max(...tw) : null,
        hintPattern: plan.hints.length ? patternOf(plan.sets[plan.hints[0].setIndex]) : null, boardPatterns: plan.sets.map(patternOf),
      });
      clock += (Math.min(T, plan.app.t) + 5) * 1000;
      const gone = res.winner === 'player' ? plan.sets[sBest] : plan.sets[plan.app.setIndex];
      board = board.filter(l => !gone.includes(l));
      if (board.length < 12) board.push(...deck.splice(0, 3));
    }
    const t1 = performance.now();
    entry.rating = skill.recordRound(res).record.rating;
    if (timing) times.record.push(performance.now() - t1);
    if (snapAt.includes(i)) snaps[i] = skill.summary();
    if (timing && i % 10 === 0) { const t2 = performance.now(); skill.summary(); times.summary.push(performance.now() - t2); }
    log.push(entry);
    i++;
  }
  return { P, log, snaps, summary: skill.summary(), times, truth: truth(P), u: skill.summary().model.u };
}

// ---------- experiments ----------
const save = (name, obj) => { mkdirSync(OUT, { recursive: true }); writeFileSync(join(OUT, name), JSON.stringify(obj, null, 1)); };
const rate = arr => arr.length ? arr.filter(e => e.appWon).length / arr.length : NaN;
const args = Object.fromEntries(process.argv.slice(3).map((a, i, all) => a.startsWith('--') ? [a.slice(2), all[i + 1]] : null).filter(Boolean));
const SEEDS = +(args.seeds ?? 8);

function expWinrate() {
  console.log('\n== (a) realised app-win rate, scored rounds 50–400 ==');
  const out = {};
  for (const kind of ['avg', 'novice', 'expert']) for (const target of [0.25, 0.5, 0.75]) {
    const rows = [];
    for (let seed = 1; seed <= SEEDS; seed++) {
      const { log, u } = simulate({ seed, target, kind, rounds: 400 });
      const sc = log.filter(e => e.scored && e.i >= 50);
      rows.push({ seed, rate: rate(sc), n: sc.length, early: rate(log.filter(e => e.scored && e.i < 50)), u });
    }
    const rates = rows.map(x => x.rate), worst = Math.max(...rates.map(x => Math.abs(x - target)));
    out[`${kind}@${target}`] = rows;
    console.log(`${kind.padEnd(6)} target ${target}: mean ${fmt(mean(rates), 3)}  sd ${fmt(sd(rates), 3)}  worst |err| ${fmt(worst, 3)}  ${worst <= 0.05 ? 'OK' : 'MISS'}   rounds<50: ${fmt(mean(rows.map(x => x.early)), 3)}   u ${fmt(mean(rows.map(x => x.u)), 2)}   per seed: ${rates.map(x => fmt(x, 2)).join(' ')}`);
  }
  save('winrate.json', out);
}

function expRecover() {
  console.log('\n== (b) recovery of the player\'s effects after 300 rounds (target 0.5) ==');
  const out = {};
  for (const kind of ['avg', 'novice', 'expert']) {
    const res = Array.from({ length: SEEDS }, (_, s) => simulate({ seed: 100 + s, kind, rounds: 300 }));
    const tr = res[0].truth, S = res.map(x => x.summary);
    console.log(`-- ${kind}: true rating ${fmt(tr.rating)} s, k ${tr.k}`);
    console.log(`   rating  est ${fmt(mean(S.map(s => s.rating.median)))} ± ${fmt(sd(S.map(s => s.rating.median)))}   k est ${fmt(mean(S.map(s => s.model.k)))} ± ${fmt(sd(S.map(s => s.model.k)))}`);
    const attr = ATTRS.map((a, j) => { const e = S.map(s => s.attributes[j].sameFactor), cover = S.filter(s => s.attributes[j].lo <= tr.attrs[j] && tr.attrs[j] <= s.attributes[j].hi).length; return { a, truth: tr.attrs[j], est: mean(e), sd: sd(e), cover }; });
    console.log('   same-factor  ' + attr.map(x => `${x.a} ${fmt(x.truth)}→${fmt(x.est)}±${fmt(x.sd)} (in 80% CI ${x.cover}/${SEEDS})`).join('   '));
    const vals = S[0].values.map((v, j) => ({ v: `${v.attr}.${v.value}`, truth: tr.vals[j], est: mean(S.map(s => s.values[j].factor)), sd: sd(S.map(s => s.values[j].factor)) }));
    const strong = vals.filter(x => Math.abs(Math.log(x.truth)) > 0.1);
    console.log('   values with a real effect: ' + strong.map(x => `${x.v} ${fmt(x.truth)}→${fmt(x.est)}±${fmt(x.sd)}`).join('   '));
    const nullv = vals.filter(x => Math.abs(Math.log(x.truth)) <= 0.1);
    console.log(`   null values: mean |log factor| ${fmt(mean(nullv.map(x => Math.abs(Math.log(x.est)))), 3)} (max ${fmt(Math.max(...nullv.map(x => Math.abs(Math.log(x.est)))), 3)})`);
    console.log(`   board size factor/3 cards: ${fmt(tr.size)}→${fmt(mean(S.map(s => s.boardSize.factorPer3)))}±${fmt(sd(S.map(s => s.boardSize.factorPer3)))}`);
    // pattern medians: rank correlation + relative error
    const pe = PATTERNS.map(p => ({ p, truth: tr.pat[p], est: mean(S.map(s => s.patterns.find(x => x.pattern === p).median)), conf: S.filter(s => s.patterns.find(x => x.pattern === p).confident).length }));
    const rank = arr => { const o = arr.map((v, j) => [v, j]).sort((a, b) => a[0] - b[0]), rk = []; o.forEach(([, j], n) => { rk[j] = n; }); return rk; };
    const ra = rank(pe.map(x => x.truth)), rb = rank(pe.map(x => x.est)), n = pe.length;
    const rho = 1 - 6 * ra.reduce((s, v, j) => s + (v - rb[j]) ** 2, 0) / (n * (n * n - 1));
    console.log(`   pattern medians: Spearman ρ ${fmt(rho, 3)}, mean |log(est/true)| ${fmt(mean(pe.map(x => Math.abs(Math.log(x.est / x.truth)))), 3)}, confident ${fmt(mean(pe.map(x => x.conf)) / SEEDS * 100, 0)} %`);
    console.log('   ' + pe.map(x => `${x.p} ${fmt(x.truth, 1)}/${fmt(x.est, 1)}`).join('  '));
    out[kind] = { truth: tr, attr, vals, patterns: pe, rho, rating: S.map(s => s.rating), k: S.map(s => s.model.k) };
  }
  save('recover.json', out);
}

function expSpeedup() {
  console.log('\n== (c) player becomes 2× faster at round 150 ==');
  const N = Math.max(SEEDS * 8, 64), out = {};
  for (const target of [0.25, 0.5, 0.75]) {
    const runs = Array.from({ length: N }, (_, s) => simulate({ seed: 500 + s, target, rounds: 230, speedupAt: 150 }));
    // per round index: exact P(app wins) (no hints) and realised rate, averaged over runs
    const at = i => runs.map(x => x.log.find(e => e.i === i)).filter(e => e?.scored);
    const curve = [];
    for (let i = 130; i < 230; i++) { const e = at(i); curve.push({ i, p: mean(e.map(x => x.pAppExact)), won: rate(e) }); }
    const ma = j => mean(curve.slice(Math.max(0, j - 2), j + 3).map(c => c.p));
    const pre = mean(curve.filter(c => c.i < 150).map(c => c.p)), right = curve.find(c => c.i === 150).p;
    let back = null;
    for (let j = 20; j < curve.length; j++) if (Math.abs(ma(j) - pre) < 0.05) { back = curve[j].i - 150; break; }
    const blocks = [[140, 150], [150, 155], [155, 160], [160, 165], [165, 170], [170, 180], [180, 200], [200, 230]].map(([a, b]) => ({ a, b, p: mean(curve.filter(c => c.i >= a && c.i < b).map(c => c.p)), won: mean(curve.filter(c => c.i >= a && c.i < b).map(c => c.won)) }));
    // how fast the estimated rating follows (vs the true halving)
    console.log(`target ${target}: P(app) before ${fmt(pre, 3)}, right after ${fmt(right, 3)}, back within 0.05 after ${back} rounds`);
    console.log('   ' + blocks.map(b => `[${b.a},${b.b}) ${fmt(b.p, 2)}/${fmt(b.won, 2)}`).join('  ') + '   (exact P(app) / realised)');
    out[target] = { curve, blocks, back, pre };
  }
  // the model's own estimate around the change (target 0.5): rating per round, attribute effects before/after
  const runs = Array.from({ length: Math.max(SEEDS * 3, 24) }, (_, s) => simulate({ seed: 900 + s, target: 0.5, rounds: 200, speedupAt: 150, snapAt: [149, 165, 199] }));
  const tr1 = runs[0].truth.rating, tr0 = (tr1 - runs[0].P.t0) * 2 + runs[0].P.t0;   // truth() is taken after the change
  const rAt = i => mean(runs.map(x => x.log.find(e => e.i >= i)?.rating).filter(Boolean));
  console.log(`   estimated rating (true ${fmt(tr0)} s → ${fmt(tr1)} s at 150): ` + [149, 152, 155, 158, 160, 165, 170, 180, 199].map(i => `@${i} ${fmt(rAt(i))}`).join('  '));
  const att = i => ATTRS.map((a, j) => `${a} ${fmt(mean(runs.map(x => x.snaps[i].attributes[j].sameFactor)))}`).join(' ');
  console.log(`   same-factors  @149: ${att(149)}   @165: ${att(165)}   @199: ${att(199)}   (truth ${runs[0].truth.attrs.map(x => fmt(x)).join(' ')})`);
  out.rating = [140, 145, 149, 150, 151, 152, 153, 154, 155, 156, 158, 160, 162, 165, 170, 180, 190, 199].map(i => ({ i, rating: rAt(i) }));
  save('speedup.json', out);
  return out;
}

function expHints() {
  console.log('\n== (d) hints ==');
  const out = {};
  for (const target of [0.25, 0.5, 0.75]) {
    const runs = Array.from({ length: SEEDS }, (_, s) => simulate({ seed: 300 + s, target, rounds: 400 }));
    const L = runs.flatMap(x => x.log.filter(e => e.scored && e.i >= 20));
    const planned = L.filter(e => e.hintsPlanned), shown = L.filter(e => e.hintsShown);
    const weakB = L.filter(e => e.weakMaxTrue > 0.3), strongB = L.filter(e => e.weakMaxTrue <= 0.3);
    const rPlan = a => a.filter(e => e.hintsPlanned).length / a.length;
    const chance = mean(planned.map(e => 1 / e.nSets));
    console.log(`target ${target}: hints planned in ${fmt(100 * planned.length / L.length, 1)} % of rounds, shown in ${fmt(100 * shown.length / L.length, 1)} %; solved after a hint ${fmt(100 * L.filter(e => e.hintedWin).length / Math.max(1, shown.length), 0)} %`);
    console.log(`   planned on boards with a truly weak set (>1.35× slower than avg): ${fmt(100 * rPlan(weakB), 1)} %  vs other boards ${fmt(100 * rPlan(strongB), 1)} %`);
    console.log(`   hinted set is the truly weakest on the board: ${fmt(100 * planned.filter(e => e.hintIsTrueWeakest).length / planned.length, 0)} % (random pick ${fmt(100 * chance, 0)} %); true weakness of hinted sets ${fmt(mean(planned.map(e => e.hintWeakTrue)), 2)} vs all sets on those boards`);
    const pc = {}; for (const e of planned) pc[e.hintPattern] = (pc[e.hintPattern] || 0) + 1;
    console.log('   hinted patterns: ' + Object.entries(pc).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([p, n]) => `${p} ${fmt(100 * n / planned.length, 0)}%`).join(' '));
    let maxIn9 = 0;
    for (const x of runs) for (let j = 0; j + 9 <= x.log.length; j++) maxIn9 = Math.max(maxIn9, x.log.slice(j, j + 9).filter(e => e.hintsShown).length);
    console.log(`   max hinted rounds in any 9 consecutive: ${maxIn9}`);
    out[target] = { planned: planned.length / L.length, shown: shown.length / L.length, weakBoards: rPlan(weakB), otherBoards: rPlan(strongB), hitWeakest: planned.filter(e => e.hintIsTrueWeakest).length / planned.length, chance, maxIn9 };
  }
  // bias: same seeds with hints on (censored at the hint), off, and 'naive' (hinted wins fed as normal finds).
  // Stress setting so the effect is measurable: a hint whenever the timing allows, no rate limit, target 0.25.
  const nB = Math.max(2 * SEEDS, 16);
  console.log(`   bias check (stress: hint whenever timing allows, target 0.25, 300 rounds, avg player, ${nB} seeds): estimate vs truth`);
  const cmp = {}, saved = { ...I.CFG };
  Object.assign(I.CFG, { hintBase: 1, hintPmax: 1, hintMax: 9 });
  for (const mode of ['off', 'on', 'naive']) {
    const S = Array.from({ length: nB }, (_, s) => simulate({ seed: 700 + s, target: 0.25, rounds: 300, hints: mode }));
    const tr = S[0].truth;
    const err = S.map(x => {
      const s = x.summary;
      const pat = mean(PATTERNS.map(p => Math.log(s.patterns.find(q => q.pattern === p).median / tr.pat[p])));
      const weak = ['DDDD', 'DDSD', 'DDDS', 'SDDD'].map(p => Math.log(s.patterns.find(q => q.pattern === p).median / tr.pat[p]));
      return { rating: Math.log(s.rating.median / tr.rating), pat, weak: mean(weak), shown: x.log.filter(e => e.hintsShown).length / x.log.length };
    });
    cmp[mode] = { rating: mean(err.map(e => e.rating)), ratingSd: sd(err.map(e => e.rating)), pat: mean(err.map(e => e.pat)), weak: mean(err.map(e => e.weak)), shown: mean(err.map(e => e.shown)) };
    console.log(`   hints ${mode.padEnd(5)}: shown ${fmt(100 * cmp[mode].shown, 0)} %, log(rating est/true) ${fmt(cmp[mode].rating, 3)} ± ${fmt(cmp[mode].ratingSd / Math.sqrt(nB), 3)} (se), mean log(pattern est/true) ${fmt(cmp[mode].pat, 3)}, weak patterns (DDDD, DDSD, DDDS, SDDD) ${fmt(cmp[mode].weak, 3)}`);
  }
  Object.assign(I.CFG, saved);
  out.bias = cmp;
  save('hints.json', out);
}

function expTiming() {
  console.log('\n== (e) timing ==');
  const { times } = simulate({ seed: 1, rounds: 400, timing: true });
  const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(p * (s.length - 1))]; };
  const line = (name, a) => console.log(`   ${name.padEnd(12)} median ${fmt(q(a, 0.5), 3)} ms   p95 ${fmt(q(a, 0.95), 3)} ms   max ${fmt(Math.max(...a), 2)} ms`);
  console.log('   in-memory store, 400 rounds:');
  line('planRound', times.plan); line('recordRound', times.record); line('summary', times.summary);
  // with persistence and a full 5000-round history
  return import('./common.mjs').then(({ MemStore }) => {
    const st = new MemStore();
    let clock = Date.UTC(2026, 5, 1);
    skill.initSkill(st, { random: mulberry32(5), now: () => clock });
    const r = mulberry32(6), tp = [], trec = [], tsum = [];
    const t0 = performance.now();
    for (let i = 0; i < 5000; i++) {
      const board = shuffled(r).slice(0, 12);
      let a = performance.now(); const plan = skill.planRound({ labels: board }); if (i > 4950) tp.push(performance.now() - a);
      clock += 15000;
      const win = r() < 0.5;
      a = performance.now();
      skill.recordRound(plan.noSet || !win ? { plan, winner: 'app', how: 'call', censorT: plan.app.t, appCalledT: plan.app.t, hintsShown: [], wrong: [] }
        : { plan, winner: 'player', how: 'grab', playerT: Math.max(1, plan.expected.median * (0.5 + r())), takenSet: plan.sets[0], hintsShown: [], wrong: [] });
      if (i > 4950) trec.push(performance.now() - a);
    }
    const total = performance.now() - t0;
    // cold = first call after loading (scans the whole history once), fresh = after a round (model changed), cached = nothing changed
    skill.initSkill(st, { random: mulberry32(7), now: () => clock });
    let a = performance.now(); skill.summary(); const cold = performance.now() - a;
    const fresh = [], cached = [];
    for (let i = 0; i < 30; i++) {
      const p = skill.planRound({ labels: shuffled(r).slice(0, 12) }); clock += 15000;
      skill.recordRound({ plan: p, winner: 'app', how: 'call', censorT: p.app.t, appCalledT: p.app.t, hintsShown: [], wrong: [] });
      a = performance.now(); skill.summary(); fresh.push(performance.now() - a);
      a = performance.now(); skill.summary(); cached.push(performance.now() - a);
    }
    console.log(`   with localStorage-like persistence, history of ${skill.history().length} rounds (${(st.size / 1e6).toFixed(2)} M chars stored; 5000 rounds took ${(total / 1000).toFixed(1)} s):`);
    line('planRound', tp); line('recordRound', trec);
    console.log(`   summary      cold (first call, whole history) ${fmt(cold, 1)} ms`);
    line('summary new', fresh); line('summary same', cached);
    save('timing.json', { times, tp, trec, cold, fresh, cached });
  });
}

// ---------- CLI ----------
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const what = process.argv[2] || 'all';
  console.log(`seeds ${SEEDS}; output in ${OUT}`);
  if (what === 'winrate' || what === 'all') expWinrate();
  if (what === 'recover' || what === 'all') expRecover();
  if (what === 'speedup' || what === 'all') expSpeedup();
  if (what === 'hints' || what === 'all') expHints();
  if (what === 'timing' || what === 'all') await expTiming();
}
