// Unit checks for docs/js/skill.js:  node scripts/learn/test_skill.mjs
import { findSets, patternOf, PATTERNS, setKey } from '../../docs/js/setinfo.js';
import * as skill from '../../docs/js/skill.js';
import { features, roundLL, newtonUpdate, _internals as I } from '../../docs/js/skill.js';
import { MemStore, mulberry32, gauss, randomBoard, check, done, fmt, mean } from './common.mjs';

const r = mulberry32(42);
const D = I.D;
// each attribute: exactly one value is "best" (vsBest factor 1), the others ≥ 1 at the posterior mean
const ATTRS_OK = values => ['number', 'color', 'shape', 'fill'].every(a => {
  const vs = values.filter(v => v.attr === a);
  return vs.length === 3 && vs.every(v => v.vsBest && v.vsBest.lo <= v.vsBest.factor && v.vsBest.factor <= v.vsBest.hi && v.vsBest.factor >= 1 - 1e-9) && vs.filter(v => v.vsBest.factor === 1).length >= 1;
});

// ---------- features ----------
{
  const x = features([0, 1, 2], 12);   // 1 red diamond open/solid/striped: same number, colour, shape
  check('features SSSD', patternOf([0, 1, 2]) === 'SSSD' && x[0] === 1 && x[1] && x[2] && x[3] && !x[4] && !x[5] && x[6] && x[9] && x[12] && x[18] === 0);
  const y = features([0, 40, 80], 15);
  check('features DDDD + board size', patternOf([0, 40, 80]) === 'DDDD' && y[5] === 1 && [1, 2, 3, 4].every(i => !y[i]) && Math.abs(y[18] - Math.log(15 / 12)) < 1e-12);
  const all = findSets([...Array(81).keys()]);
  let ok = all.length === 1080;
  for (const s of all) {
    const p = patternOf(s), f = features(s), nS = [...p].filter(c => c === 'S').length;
    const sameSum = f[1] + f[2] + f[3] + f[4], valSum = f.slice(6, 18).reduce((a, b) => a + b, 0);
    if (sameSum !== nS || valSum !== nS || (f[5] === 1) !== (nS === 0)) ok = false;
    for (let a = 0; a < 4; a++) if ((p[a] === 'S') !== (f[1 + a] === 1)) ok = false;
  }
  check('features consistent with patternOf on all 1080 sets', ok);
}

// ---------- likelihood gradient / Hessian vs finite differences ----------
{
  let gErr = 0, hErr = 0;
  for (let trial = 0; trial < 40; trial++) {
    const n = [12, 12, 15, 9][trial % 4], board = randomBoard(r, n), sets = findSets(board);
    if (!sets.length) { trial--; continue; }
    const X = sets.map(s => features(s, n)), th = I.priorPost().m.map((v, i) => v + 0.3 * gauss(r));
    th[I.IK] = 1 + r() * 1.5;
    const taken = r() < 0.3 ? -1 : Math.floor(r() * sets.length), w = 0.3 + r() * 20;
    const g = new Float64Array(D), J = new Float64Array(D * D);
    roundLL(th, X, taken, w, g, J);
    const e = 1e-5;
    for (let i = 0; i < D; i++) {
      const a = th.slice(), b = th.slice(); a[i] += e; b[i] -= e;
      const num = (roundLL(a, X, taken, w) - roundLL(b, X, taken, w)) / (2 * e);
      gErr = Math.max(gErr, Math.abs(num - g[i]) / Math.max(1, Math.abs(g[i])));
      const ga = new Float64Array(D), gb = new Float64Array(D), Ja = new Float64Array(D * D), Jb = new Float64Array(D * D);
      roundLL(a, X, taken, w, ga, Ja); roundLL(b, X, taken, w, gb, Jb);
      for (let j = 0; j < D; j++) hErr = Math.max(hErr, Math.abs(-(ga[j] - gb[j]) / (2 * e) - J[j * D + i]) / Math.max(1, Math.abs(J[j * D + i])));
    }
  }
  check('gradient matches finite differences', gErr < 1e-6, `max rel err ${gErr.toExponential(2)}`);
  check('negative Hessian matches finite differences', hErr < 1e-5, `max rel err ${hErr.toExponential(2)}`);
}

// ---------- Newton update finds the posterior mode (skew correction off) ----------
{
  I.CFG.skew = false;
  let worst = 0, pdOk = true;
  for (let trial = 0; trial < 20; trial++) {
    const board = randomBoard(r, 12), sets = findSets(board);
    if (!sets.length) { trial--; continue; }
    const X = sets.map(s => features(s, 12)), post = I.priorPost(), m0 = post.m.slice(), Pinv = I.spdInv(post.P);
    const taken = r() < 0.4 ? -1 : Math.floor(r() * sets.length), w = [0.3, 2, 8, 30, 80][trial % 5];
    newtonUpdate(post, X, taken, w);
    const g = new Float64Array(D), J = new Float64Array(D * D);
    roundLL(post.m, X, taken, w, g, J);
    for (let i = 0; i < D; i++) { let s = g[i]; for (let j = 0; j < D; j++) s -= Pinv[i * D + j] * (post.m[j] - m0[j]); worst = Math.max(worst, Math.abs(s)); }
    for (let i = 0; i < D; i++) if (!(post.P[i * D + i] > 0)) pdOk = false;
  }
  check('Newton update reaches a stationary point', worst < 1e-6, `max |∇| ${worst.toExponential(2)}`);
  check('posterior covariance stays positive', pdOk);
  I.CFG.skew = true;
  // skew correction: in a 1-D case (only β0 free) compare with the exact posterior mean by quadrature
  let errMode = 0, errCorr = 0;
  for (const [taken, w, v] of [[-1, 6, 1.44], [0, 2, 1.44], [-1, 20, 0.3], [0, 5, 0.3], [-1, 3, 0.25], [0, 12, 0.6]]) {
    const X = [features([0, 1, 2]), features([3, 40, 77])], mk = () => { const p = I.priorPost(); p.P.fill(0); for (let i = 0; i < D; i++) p.P[i * D + i] = 1e-10; p.P[0] = v; return p; };
    const m0 = mk().m[0], th = mk().m;
    let Z = 0, M = 0;
    for (let b = m0 - 12 * Math.sqrt(v); b < m0 + 12 * Math.sqrt(v); b += 1e-3) { th[0] = b; const d = Math.exp(-((b - m0) ** 2) / (2 * v) + roundLL(th, X, taken, w)); Z += d; M += b * d; }
    const exact = M / Z;
    I.CFG.skew = false; const a = mk(); newtonUpdate(a, X, taken, w);
    I.CFG.skew = true; const b = mk(); newtonUpdate(b, X, taken, w);
    errMode = Math.max(errMode, Math.abs(a.m[0] - exact)); errCorr = Math.max(errCorr, Math.abs(b.m[0] - exact));
  }
  check('skew correction brings the update closer to the exact posterior mean', errCorr < 0.4 * errMode, `max error mode ${fmt(errMode, 3)} → corrected ${fmt(errCorr, 3)}`);
  // an observation never increases the variance of the overall speed
  const post = I.priorPost(), v0 = post.P[0];
  newtonUpdate(post, [features([0, 1, 2])], 0, 4);
  check('variance shrinks after an observation', post.P[0] < v0, `${fmt(v0, 3)} -> ${fmt(post.P[0], 3)}`);
}

// ---------- a simple scripted session ----------
let t = Date.UTC(2026, 0, 5, 9);
const now = () => t;
function play(n, rr, { fast = 1, allowHints = true } = {}) {
  for (let i = 0; i < n; i++) {
    const board = randomBoard(rr, 12), plan = skill.planRound({ labels: board });
    t += 3000;
    if (plan.noSet) { skill.recordRound({ plan, winner: 'app', how: 'call', playerT: null, takenSet: null, censorT: plan.app.t, appCalledT: plan.app.t, hintsShown: [], wrong: [] }); continue; }
    const pt = 0.8 + (plan.expected.median - 0.8) * fast * Math.exp(0.5 * gauss(rr));
    const hs = allowHints ? plan.hints.filter(h => h.t < Math.min(pt, plan.app.t)) : [];
    t += Math.min(pt, plan.app.t) * 1000;
    if (pt < plan.app.t) skill.recordRound({ plan, winner: 'player', how: 'grab', playerT: pt, takenSet: plan.sets[Math.floor(rr() * plan.sets.length)], censorT: null, appCalledT: null, hintsShown: hs, wrong: [] });
    else skill.recordRound({ plan, winner: 'app', how: 'call', playerT: null, takenSet: null, censorT: plan.app.t + 0.4, appCalledT: plan.app.t, hintsShown: hs, wrong: [] });
  }
}

// ---------- brand-new player ----------
{
  skill.initSkill(new MemStore(), { random: mulberry32(1), now });
  const s = skill.summary();
  check('new player: rating ~14 s', Math.abs(s.rating.median - 14) < 0.2, `${s.rating.median} (${s.rating.lo}–${s.rating.hi})`);
  const meds = Array.from({ length: 200 }, () => { const b = randomBoard(r, 12); return findSets(b).length ? skill.planRound({ labels: b }).expected.median : null; }).filter(x => x).sort((a, b) => a - b);
  check('new player: board medians mostly 10–20 s', meds[100] > 10 && meds[100] < 20, `median ${fmt(meds[100], 1)}, p10 ${fmt(meds[20], 1)}, p90 ${fmt(meds[180], 1)}`);
  const pm = Object.fromEntries(s.patterns.map(p => [p.pattern, p.median]));
  check('prior: fewer differing attributes faster', pm.SSSD < pm.SSDD && pm.SSDD < pm.SDDD && pm.SDDD < pm.DDDD);
  check('prior: all-different slowest', s.patterns.at(-1).pattern === 'DDDD');
  const sf = Object.fromEntries(s.attributes.map(a => [a.attr, a.sameFactor]));
  check('prior: same colour is the strongest cue', sf.color < Math.min(sf.number, sf.shape, sf.fill) && Object.values(sf).every(f => f < 1), JSON.stringify(sf));
  check('prior: value effects neutral', s.values.every(v => Math.abs(v.factor - 1) < 1e-9));
  check('prior: bigger board slower per set', s.boardSize.factorPer3 > 1, `${s.boardSize.factorPer3}`);
  check('prior: no pattern is confident', s.patterns.every(p => !p.confident));
  check('new player: no hints in the first rounds', Array.from({ length: 50 }, () => skill.planRound({ labels: randomBoard(r, 12, 2) })).every(p => !p.hints.length));
}

// ---------- a few fast rounds move the estimate a lot ----------
{
  skill.initSkill(new MemStore(), { random: mulberry32(2), now });
  const r0 = skill.summary().rating.median, seq = [r0];
  for (let i = 0; i < 5; i++) {
    const plan = skill.planRound({ labels: randomBoard(r, 12, 3) });
    skill.recordRound({ plan, winner: 'player', how: 'grab', playerT: 3, takenSet: plan.sets[0], hintsShown: [], wrong: [] });
    seq.push(skill.summary().rating.median);
  }
  check('3–5 fast rounds (3 s) move a new player substantially', seq[3] < 0.6 * r0 && seq[5] < 0.5 * r0, seq.map(x => fmt(x, 1)).join(' → '));
}

// ---------- shapes, persistence, replay ----------
const store = new MemStore();
skill.initSkill(store, { random: mulberry32(3), now });
play(40, mulberry32(4));
t += 3 * 3600e3;                    // new session
play(40, mulberry32(5), { fast: 0.7 });
{
  // a no-set board and odd rounds
  const ns = randomBoard(r, 12, 0), m0 = I.posteriorMean();
  const plan = skill.planRound({ labels: ns });
  check('no-set plan', plan.noSet && plan.sets.length === 0 && plan.app.setIndex === -1 && plan.app.t >= 1 && plan.hints.length === 0 && plan.expected.median > 1, `app.t ${fmt(plan.app.t)} exp ${fmt(plan.expected.median)}`);
  const ns0 = { ...I.state().ns }, sc0 = skill.summary();
  const fb = skill.recordRound({ plan, winner: 'player', how: 'dealt', playerT: 6, takenSet: null, hintsShown: [], wrong: [] });
  const ns1 = { ...I.state().ns };
  check('no-set: observed fast time lowers μ', ns1.m < ns0.m && ns1.n === ns0.n + 1);
  check('no-set: not scored, β untouched', skill.summary().you === sc0.you && skill.summary().app === sc0.app && I.posteriorMean().every((v, i) => v === m0[i]));
  check('no-set: feedback vs no-set expectation', fb.feedback?.text?.includes('faster'), fb.feedback?.text);
  const plan2 = skill.planRound({ labels: ns });
  skill.recordRound({ plan: plan2, winner: 'app', how: 'call', playerT: null, takenSet: null, censorT: 90, appCalledT: 90, hintsShown: [], wrong: [] });
  check('no-set: censored long time raises μ', I.state().ns.m > ns1.m && I.state().ns.n === ns1.n);
  // abandoned / wrong: no timing update
  const m1 = I.posteriorMean(), P1 = I.state().post.P.slice();
  const p3 = skill.planRound({ labels: randomBoard(r, 12, 2) });
  skill.recordRound({ plan: p3, winner: 'none', how: 'abandoned', playerT: null, takenSet: null, censorT: null, appCalledT: null, hintsShown: [], wrong: [] });
  check('abandoned: model untouched', I.posteriorMean().every((v, i) => v === m1[i]) && I.state().post.P.every((v, i) => v === P1[i]));
  const p4 = skill.planRound({ labels: randomBoard(r, 12, 2) });
  const before = skill.summary();
  skill.recordRound({ plan: p4, winner: 'app', how: 'wrong', playerT: null, takenSet: null, censorT: 5, appCalledT: null, hintsShown: [], wrong: [{ t: 4, labels: [0, 1, 5] }] });
  check('wrong-only: mean untouched, scored', I.posteriorMean().every((v, i) => v === m1[i]) && skill.summary().app === before.app + 1);
  // 1-set board: app always calls that set; a 3-card end-of-deck board works
  const one = randomBoard(r, 12, 1);
  check('1-set board: setIndex 0, hints on set 0', Array.from({ length: 30 }, () => skill.planRound({ labels: one })).every(p => p.app.setIndex === 0 && p.hints.every(h => h.setIndex === 0)));
  const tiny = skill.planRound({ labels: [0, 1, 2] });
  check('3-card board', tiny.sets.length === 1 && tiny.app.t > I.T0 && tiny.expected.median > I.T0 && tiny.expected.median < 30, `exp ${fmt(tiny.expected.median)}`);
  const empty = skill.planRound({ labels: [] });
  check('empty board', empty.noSet && Number.isFinite(empty.app.t));
}
{
  // hinted find is censored at the first hint, not learned as a find
  let plan = null;
  for (let i = 0; i < 5000 && !plan; i++) { const p = skill.planRound({ labels: randomBoard(r, 12) }); if (p.hints.length >= 2) plan = p; }
  check('hints planned eventually', !!plan);
  if (plan) {
    const h = plan.hints;
    const okT = h.every((x, i) => x.t <= plan.app.t - 2 + 1e-9 && (!i || x.t > h[i - 1].t)) && h[0].t >= plan.expected.median;
    check('hint times ordered, after the median, ≥ 2 s before the app', okT, h.map(x => x.t).join(', ') + ` | app ${fmt(plan.app.t)} | med ${fmt(plan.expected.median)}`);
    check('hint texts', /^Look for a set (with the same|where everything)/.test(h[0].text) && h[0].say.startsWith('Hint: ') && /^It uses the (one|two|three) /.test(h[1].text) && h[1].cards.length === 1 && plan.sets[h[1].setIndex].includes(h[1].cards[0]),
      `"${h[0].text}" / "${h[1].text}"`);
    const pt = h[0].t + 1;
    const { record, feedback } = skill.recordRound({ plan, winner: 'player', how: 'grab', playerT: pt, takenSet: plan.sets[h[0].setIndex], hintsShown: [h[0]], wrong: [] });
    check('hinted win → censored at the first hint', record.obs === 'censored' && record.obsT === h[0].t && record.winner === 'player', `${record.obs} @ ${record.obsT}`);
    check('hinted win feedback', feedback?.text === 'found it with a hint');
  }
}
{
  // feedback texts
  const plan = skill.planRound({ labels: randomBoard(r, 12, 3) }), med = plan.expected.median;
  const f1 = skill.recordRound({ plan, winner: 'player', how: 'grab', playerT: med * 0.5, takenSet: plan.sets[0], hintsShown: [], wrong: [] }).feedback;
  const p2 = skill.planRound({ labels: randomBoard(r, 12, 3) });
  const f2 = skill.recordRound({ plan: p2, winner: 'player', how: 'voice', playerT: p2.expected.median * 1.35, takenSet: p2.sets[1], hintsShown: [], wrong: [] }).feedback;
  const p3 = skill.planRound({ labels: randomBoard(r, 12, 3) });
  const f3 = skill.recordRound({ plan: p3, winner: 'app', how: 'call', playerT: null, takenSet: null, censorT: 9, appCalledT: 8.6, hintsShown: [], wrong: [] }).feedback;
  check('feedback texts', /s faster than expected$/.test(f1?.text) && f2?.text === 'a bit slower than usual' && f3 === null, `"${f1?.text}" / "${f2?.text}" / ${f3}`);
}
{
  const s = skill.summary();
  const keys = o => Object.keys(o).sort().join(',');
  const want = {
    top: 'app,appRate,appRateRecent,attributes,boardSize,hints,model,noSet,patterns,rating,ratingHistory,recentMissed,rounds,session,target,values,weakest,you',
    session: 'app,hints,rounds,startedAt,you', rating: 'hi,lo,median',
    pattern: 'avgFoundT,confident,found,hi,lo,median,missed,nSame,onBoard,pattern,words',
    attr: 'attr,hi,lo,sameFactor', value: 'attr,factor,hi,lo,n,value', board: 'factorPer3,hi,lo', noSet: 'median,n', hints: 'rounds,solvedAfter',
    missed: 'appT,at,nCards,otherSets,pattern,set,words', model: 'k,t0,nObs,version',
  };
  const has = (o, w) => w.split(',').every(k => k in o);
  check('summary shape', has(s, want.top) && has(s.session, want.session) && has(s.rating, want.rating) && s.patterns.length === 15 && s.patterns.every(p => has(p, want.pattern))
    && s.attributes.length === 4 && s.attributes.every(a => has(a, want.attr)) && s.values.length === 12 && s.values.every(v => has(v, want.value))
    && has(s.boardSize, want.board) && has(s.noSet, want.noSet) && has(s.hints, want.hints) && s.recentMissed.length > 0 && s.recentMissed.every(m => has(m, want.missed))
    && has(s.model, want.model) && s.ratingHistory.length >= 1 && s.weakest.length <= 3 && s.weakest.every(w => w.pattern && w.words && w.reason));
  check('summary: patterns sorted fastest first, intervals bracket the median', s.patterns.every((p, i) => (!i || p.median >= s.patterns[i - 1].median) && p.lo <= p.median && p.median <= p.hi));
  check('summary: counts add up', s.you + s.app <= s.rounds && s.session.rounds <= s.rounds && s.patterns.reduce((a, p) => a + p.found, 0) <= s.you);
  check('rating history entries', s.ratingHistory.every(d => /^\d{4}-\d\d-\d\d$/.test(d.day) && d.lo <= d.median && d.median <= d.hi && d.rounds > 0), JSON.stringify(s.ratingHistory));
  const ci = I.ratingCI(I.state().post.m, I.state().post.P);
  check('delta-method rating interval ≈ posterior-sample interval', Math.abs(Math.log(ci.lo / s.rating.lo)) < 0.15 && Math.abs(Math.log(ci.hi / s.rating.hi)) < 0.15,
    `delta ${fmt(ci.lo)}–${fmt(ci.hi)} vs samples ${s.rating.lo}–${s.rating.hi}`);
  check('extras: attributes/boardSize confident + n, values vsBest', s.attributes.every(a => typeof a.confident === 'boolean' && a.n >= 0) && typeof s.boardSize.confident === 'boolean'
    && ATTRS_OK(s.values));
  const appWins = skill.history().filter(h => h.scored && h.winner === 'app');
  check('patterns[].missed = app won with this pattern on the board', s.patterns.every(p => p.missed === appWins.filter(h => h.sets.some(x => patternOf(x) === p.pattern)).length));
  check('recentMissed only real sets', s.recentMissed.every(x => findSets(x.set).length === 1 && x.otherSets.every(o => findSets(o).length === 1)));
  console.log('     weakest:', JSON.stringify(s.weakest));

  // reload from the same store
  const m = I.posteriorMean(), json = JSON.stringify(s), hjson = JSON.stringify(skill.history());
  skill.initSkill(store, { random: mulberry32(9), now });
  check('reload: same posterior and summary', I.posteriorMean().every((v, i) => v === m[i]) && JSON.stringify(skill.summary()) === json);
  // export → import into an empty store
  const ex = skill.exportJSON(), st2 = new MemStore();
  skill.initSkill(st2, { now });
  check('export → import: same summary and history', skill.importJSON(ex) === true && JSON.stringify(skill.summary()) === json && JSON.stringify(skill.history()) === hjson);
  check('import garbage → false, state kept', skill.importJSON('{"nope":1') === false && skill.importJSON('[]') === false && JSON.stringify(skill.summary()) === json);
  // model lost / old version → rebuilt from history
  const st3 = new MemStore({ ...Object.fromEntries([...store.m].filter(([k]) => k.startsWith(I.K_HIST))), [I.K_SKILL]: JSON.stringify({ v: 0, junk: true }) });
  skill.initSkill(st3, { now });
  const m3 = I.posteriorMean();
  let diff = 0; for (let i = 0; i < D; i++) diff = Math.max(diff, Math.abs(m3[i] - m[i]));
  check('replay from history reproduces the model', diff < 1e-9, `max diff ${diff.toExponential(2)}`);
  // corrupt everything
  const st4 = new MemStore({ [I.K_SKILL]: '{bad json', [I.K_HIST]: '"nope"', [I.K_TARGET]: '"x"' });
  let ok = true; try { skill.initSkill(st4, { now }); ok = skill.summary().rounds === 0 && skill.getTarget() === 0.5; } catch (e) { ok = false; console.log(e); }
  check('corrupt storage → clean start', ok);
  const st5 = new MemStore({ [I.K_SKILL]: JSON.stringify({ v: 1, post: { m: [1, 2], P: [] } }) });
  skill.initSkill(st5, { now });
  check('wrong-size model → clean start', skill.summary().rounds === 0);
  // target
  skill.setTarget(0.9);
  check('target clamped + persisted', skill.getTarget() === 0.75 && st5.getItem(I.K_TARGET) === '0.75');
  skill.initSkill(st5, { now });
  check('target reloads', skill.getTarget() === 0.75);
  skill.resetSkill();
  check('resetSkill clears history, keeps target', skill.history().length === 0 && skill.summary().rounds === 0 && skill.getTarget() === 0.75);
}
{
  // session: newGame and the 30-minute rule
  skill.initSkill(new MemStore(), { random: mulberry32(11), now });
  play(6, mulberry32(12));
  const s1 = skill.summary().session;
  skill.newGame();
  const s2 = skill.summary().session;
  play(2, mulberry32(13));
  const v0 = I.state().post.P[0];
  t += 31 * 60e3;
  skill.planRound({ labels: randomBoard(r, 12, 2) });
  const s3 = skill.summary().session;
  check('newGame resets the session score', s1.rounds === 6 && s2.rounds === 0 && s2.you === 0 && s2.app === 0);
  check('30 min idle → new session, β0 variance bumped', s3.rounds === 0 && I.state().post.P[0] > v0 + 0.2);
}
{
  // history cap
  skill.initSkill(new MemStore(), { random: mulberry32(14), now });
  play(3, mulberry32(15));
  const o = JSON.parse(skill.exportJSON()), rec = o.history.at(-1);
  o.history = Array.from({ length: I.HIST_MAX - 1 }, (_, i) => ({ ...rec, id: i + 1, at: rec.at - (I.HIST_MAX - i) * 1000 }));
  const st = new MemStore(); skill.initSkill(st, { random: mulberry32(16), now });
  skill.importJSON(JSON.stringify(o));
  play(2, mulberry32(17));
  const n = skill.history().length, keys = [...st.m.keys()].filter(k => k.startsWith(I.K_HIST + '.'));
  check('history capped, oldest chunk dropped', n <= I.HIST_MAX && n > I.HIST_MAX - 500 && keys.length === 9 && !st.m.has(I.K_HIST + '.0'), `${n} records in ${keys.length} sealed chunks + open, ${(st.size / 1e6).toFixed(2)} M chars stored`);
  // a round rewrites only the open chunk
  const before = new Map(st.m); play(1, mulberry32(18));
  const changed = [...st.m.keys()].filter(k => st.m.get(k) !== before.get(k));
  check('a round rewrites only the open chunk + model', changed.every(k => k === I.K_HIST || k === I.K_SKILL), changed.join(', '));
  const h1 = JSON.stringify(skill.history());
  skill.initSkill(st, { random: mulberry32(16), now });
  check('chunked history reloads identically', JSON.stringify(skill.history()) === h1);
}
{
  // storage quota: the oldest history goes first, nothing throws, the model is still saved
  class Quota extends MemStore { setItem(k, v) { const old = this.m.get(k)?.length || 0; if (this.size - old + String(v).length > 400e3) throw new Error('QuotaExceededError'); super.setItem(k, v); } }
  const st = new Quota();
  skill.initSkill(st, { random: mulberry32(19), now });
  let ok = true; try { play(2500, mulberry32(20)); } catch (e) { ok = false; console.log(e); }
  const n = skill.history().length;
  skill.initSkill(st, { random: mulberry32(19), now });
  check('quota: keeps working, drops oldest history', ok && n < 2500 && n > 300 && skill.history().length === n && skill.summary().rounds >= 2500, `${n} records kept, ${(st.size / 1e3).toFixed(0)} k chars`);
}
done();
