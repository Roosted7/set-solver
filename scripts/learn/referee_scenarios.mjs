// Deterministic scenario tests of the learn-mode referee (node): one board each, scripted hands, a fixed
// plan (the app's time and hints set through learnTest.planHook), then checks on the recorded round.
// Uses the real tracker.js + learn.js and the simulator's table/camera (sim.js) under a virtual clock.
//
//   node scripts/learn/referee_scenarios.mjs [--step 100] [--lag 70] [-v]
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const STEP = +arg('step', 100), LAG = +arg('lag', 70), VERBOSE = process.argv.includes('-v');

const SEED_RND = () => 5;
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
const { findSets, isSet } = await import(new URL('setinfo.js', docs));
mic.onVoice(learn.learnVoice);
const R = learn.learnState();
if (VERBOSE) learn.onLearn((type, d) => console.log('   ', ((T - (R.round?.tBoard || T)) / 1000).toFixed(2), type, JSON.stringify(d, (k, v) => (['result', 'hint', 'plan'].includes(k) ? undefined : v))));

const rnd = sim.rng32(5);
// a board: 12 labels in the 4x3 grid; noSet picks a board without a set
function makeBoard(noSet, count = 12) {
  for (let tries = 0; ; tries++) {
    const deck = [...Array(81).keys()].sort(() => rnd() - 0.5).slice(0, count);
    const n = findSets(deck).length;
    if (noSet ? n === 0 : n >= 1 && n <= 4) return deck;
  }
}

let gapOnce = 0;   // a pause before the next step (page suspended)
async function step(table, pipe) {
  T += STEP * (0.9 + 0.2 * rnd()) + gapOnce; gapOnce = 0;
  for (;;) { const due = timers.filter(x => x.at <= T); if (!due.length) break; for (const x of due) { timers.splice(timers.indexOf(x), 1); x.f(...x.a); } }
  table.tick(T);
  const dets = await pipe.detect(null, sim.W, sim.H, null);
  tracker.updateTracks(dets, T, null);
  const reads = tracker.pickReads(T, 12);
  if (reads.length) { const res = await pipe.classify(null, reads.map(t => t.box)); reads.forEach((t, i) => tracker.addReading(t, res[i], T)); }
  tracker.setStepMs(STEP);
  learn.updateLearn(T);
}

// run one scenario: actions at times relative to the board start (ms); returns the recorded round
async function scenario(name, { appT = 10, hints = [], noSet = false, count = 12, pre = null, lastN = 12, actions = [], until = r => r.recorded && R.state !== 'race', maxMs = 40000 }, check) {
  learn.setLearnOn(false); tracker.resetTracks(); T += 5000;
  learn.setLearnOn(true);
  R.lastBoardN = lastN;   // size of the previous round's board (a short board right after a full one waits longer)
  const table = new sim.Table(sim.rng32(1)); table.cards = []; table.pending = []; table.deck = [];
  const labels = makeBoard(noSet, count);
  labels.forEach((l, i) => table.place(l, [i % 4, Math.floor(i / 4)], T + 100 + i * 30));
  table.deck = [...Array(81).keys()].filter(l => !labels.includes(l)).sort(() => rnd() - 0.5);
  const pipe = sim.makePipeline(table, { now: () => T, sleep: async () => {}, rnd: sim.rng32(9), lag: LAG, detMs: STEP, miss: +arg('miss', 0.005) });
  learn.learnTest.planHook = plan => ({ ...plan, app: { t: appT, setIndex: plan.sets.length ? 0 : -1 }, hints: hints.map(h => ({ ...h, setIndex: 0, text: h.text || 'hint', say: '', cards: h.cards ? h.cards(plan.sets[0]) : [] })) });
  const start = T, ctx = { start, table, sets: findSets(labels), labels, on: l => table.on(T).find(c => c.label === l), T: () => ctx.at, at: T };
  let r = null, done = new Set();
  while (T - start < maxMs) {
    // pre: an action after the board was laid out but before the race starts (board read, waiting to be stable)
    if (pre && !pre.done && R.state === 'wait' && R.cand.split('.').length === count) { pre.done = true; ctx.at = T; pre.do(ctx); }
    await step(table, pipe);
    if (process.env.TRACE && name.includes(process.env.TRACE)) console.log('   ', (T / 1000).toFixed(2), R.state, R.cand.split('.').length, R.status, tracker.tracks.map(t => `${t.label}${t.known ? '' : '?'}${t.seen ? '' : '-'}${tracker.isMoving(t) ? '~' : ''}s${((T - t.stillSince) / 1000).toFixed(1)}`).join(' '));
    if (!r && R.round) r = R.round;
    // actions are scheduled at their exact time (the table is a function of time): run them during the
    // step before, with ctx.at = the action's time
    if (r) for (const [i, a] of actions.entries()) if (!done.has(i) && T + 1.3 * STEP >= r.tBoard + a.at) { done.add(i); ctx.at = Math.max(T, r.tBoard + a.at); a.do(ctx); if (process.env.TRACE && name.includes(process.env.TRACE)) console.log("    ACTION", i, "T", T - r.tBoard, "at", ctx.at - r.tBoard, JSON.stringify(table.cards.filter(c => c.covers.length).map(c => [c.label, c.covers.map(x => x.map(v => v - r.tBoard)), c.gone - r.tBoard]))); }
    if (r && until(r)) break;
  }
  const res = r && R.results.find(x => x.no === r.no);
  const problems = [];
  try { check(res, r, ctx, (cond, msg) => { if (!cond) problems.push(msg); }); } catch (e) { problems.push('check threw: ' + e.message); }
  console.log(`${problems.length ? 'FAIL' : 'ok  '}  ${name}` + (res ? `  -> ${res.winner}/${res.how} playerT ${res.playerT} appCalledT ${res.appCalledT} holds ${res.holds}` : '  -> no round') + (problems.length ? '\n        ' + problems.join('\n        ') : ''));
  return problems.length === 0;
}
const set0 = ctx => ctx.sets[0].map(ctx.on);
// "SET!" at an exact time: onset, then the shout verdict 250 ms later (what mic.js reports)
const shoutAt = t => { const ev = { type: 'onset', t }; setTimeout(() => learn.learnVoice(ev), t - T); setTimeout(() => learn.learnVoice({ type: 'shout', t, p: 1 }), t - T + 250); };
const nonSetCards = ctx => ctx.labels.filter(l => !ctx.sets.some(s => s.includes(l))).map(ctx.on);
const neighboursOf = (ctx, c, n) => ctx.table.on(ctx.T()).filter(o => o !== c).sort((a, b) => Math.hypot(a.x - c.x, a.y - c.y) - Math.hypot(b.x - c.x, b.y - c.y)).slice(0, n);

const S = STEP / 1000, G = 0.35 + S;   // grace window in s
const results = [];
const run = async (...a) => results.push(await scenario(...a));

await run('grab before the app: player wins, playerT ≈ first touch', { appT: 6, actions: [{ at: 3000, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd, { neighbours: false }) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'player' && res.how === 'grab', 'player should win by grab'); ok(Math.abs(res.playerT - 3) < 0.15 + 1.5 * S, `playerT ${res?.playerT} ≈ 3`); ok(res.takenSet.join() === ctx.sets[0].join(), 'takenSet'); });

await run('no one acts: app calls at its time (+grace)', { appT: 4 },
  (res, r, ctx, ok) => { ok(res?.winner === 'app' && res.how === 'call', 'app should win'); ok(res.appCalledT >= 4 && res.appCalledT < 4 + G + 2.5 * S, `appCalledT ${res?.appCalledT} in [4, ${(4 + G + 2.5 * S).toFixed(2)})`); ok(res.censorT === res.appCalledT, 'censorT = appCalledT'); });

await run('grab 0.2 s after the app\'s time (inside grace): player wins', { appT: 4, actions: [{ at: 4200, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd, { neighbours: false }) }] },
  (res, r, ctx, ok) => ok(res?.winner === 'player', 'player should win inside the grace window'));

await run('grab 1.2 s after the app\'s time: app wins, player takes it after', { appT: 4, until: () => R.state === 'wait', actions: [{ at: 5200, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd, { neighbours: false }) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app' && res.how === 'call', 'app should win'); ok(R.state === 'wait', 'round over after the take'); });

await run('hand hovers over 4 non-set cards at the app\'s time: no hold, app on time', { appT: 4, actions: [{ at: 3300, do: ctx => { const cs = nonSetCards(ctx).slice(0, 4); ctx.table.cover(cs.length ? cs : [], ctx.T(), 2000); } }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app', 'app should win'); ok(res.appCalledT < 4 + G + 2.5 * S, `called on time (${res?.appCalledT})`); ok(res.holds === 0, `no hold (${res?.holds})`); });

await run('a big hand covers a set card and all its neighbours: not a touch', { appT: 5, actions: [{ at: 3500, do: ctx => { const c = set0(ctx)[0]; ctx.table.cover([c, ...neighboursOf(ctx, c, 8)], ctx.T(), 1500); } }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app', 'app should win'); ok(!R.events.some(e => e.round === r.no && e.type === 'touch' && e.at < r.tBoard + 5000), 'no touch event'); ok(res.appCalledT < 5 + LAG / 1000 + G + 3.5 * S, `called once the hand is gone (${res?.appCalledT})`); });

await run('pointing at a set card across the app\'s time: hold, release, then app calls', { appT: 4, actions: [{ at: 3700, do: ctx => ctx.table.cover([set0(ctx)[0]], ctx.T(), 900) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app', 'app should win after the release'); ok(res.holds >= 1 && res.releases >= 1, `held and released (${res?.holds}/${res?.releases})`); ok(res.appCalledT > 4.6 && res.appCalledT < 4.6 + 0.3 + G + 3 * S, `call delayed to after the release (${res?.appCalledT})`); });

await run('a card slid toward the player and left there: still a touch (holds), then taken', { appT: 4, actions: [{ at: 3600, do: ctx => ctx.table.slide(set0(ctx)[0], ctx.T(), 300, 0, 80) }, { at: 4300, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd, { neighbours: false }) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'player', 'player should win (touched before the call)'); ok(Math.abs(res.playerT - 3.6) < 0.5, `playerT ${res?.playerT} ≈ 3.6`); });

await run('camera bump at the app\'s time: no touch', { appT: 4, actions: [{ at: 3800, do: ctx => ctx.table.bump(ctx.T()) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app' && res.appCalledT < 4 + G + 2.5 * S, `app on time (${res?.appCalledT})`); ok(!R.events.some(e => e.round === r.no && e.type === 'touch' && e.at < r.tBoard + 4800), 'no touch'); });

await run('wrong triple, put back, then the set: player wins, wrong recorded', { appT: 20, actions: [
  { at: 2000, do: ctx => { const s = set0(ctx), third = ctx.table.on(ctx.T()).find(c => !s.includes(c) && !isSet(s[0].label, s[1].label, c.label)); ctx.table.pick([s[0], s[1], third], ctx.T(), rnd, { neighbours: false }); } },
  { at: 8000, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd, { neighbours: false }) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'player' && res.how === 'grab', 'player wins after the wrong triple'); ok(res.wrong.length === 1 && res.wrong[0].labels.length === 3, 'one wrong triple'); ok(R.events.some(e => e.type === 'wrong' && e.round === r.no), 'wrong event'); ok(res.playerT > 7.5, `playerT from the second take (${res?.playerT})`); });

await run('player deals 3 while a set exists: app/dealt, then takes the shown set', { appT: 20, actions: [{ at: 3000, do: ctx => ctx.table.deal(3, ctx.T()) }, { at: 6000, do: ctx => { const s = R.round?.revealed?.set; if (s) ctx.table.pick(s.map(ctx.on), ctx.T(), rnd); } }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app' && res.how === 'dealt', 'app/dealt'); ok(Math.abs(res.censorT - 3.3) < 0.8, `censorT ≈ deal time (${res?.censorT})`); });

await run('no-set board, player deals first: none/dealt with the no-set time', { noSet: true, appT: 15, actions: [{ at: 6000, do: ctx => ctx.table.deal(3, ctx.T()) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'none' && res.how === 'dealt', 'none/dealt'); ok(Math.abs(res.playerT - 6.2) < 0.7, `playerT ≈ 6 (${res?.playerT})`); });

await run('no-set board, app first: "No set — deal 3 more"', { noSet: true, appT: 5, actions: [{ at: 7000, do: ctx => ctx.table.deal(3, ctx.T()) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'none' && res.how === 'call', 'none/call'); ok(res.appCalledT >= 5 && res.appCalledT < 5 + G + 2.5 * S, `called at ${res?.appCalledT}`); });

await run('shout, then take within 7 s: player/voice at the shout time', { appT: 5, actions: [{ at: 3000, do: ctx => shoutAt(ctx.at) }, { at: 6500, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'player' && res.how === 'voice', 'player/voice'); ok(Math.abs(res.playerT - 3) < 0.05 + S, `playerT = shout (${res?.playerT})`); });

await run('shout while the board is still being read, then take: player/voice', { appT: 1.2, pre: { do: ctx => shoutAt(ctx.at) }, actions: [{ at: 1500, do: ctx => ctx.table.pick(set0(ctx), ctx.T(), rnd) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'player' && res.how === 'voice', `player/voice (${res?.winner}/${res?.how})`); ok(res.playerT >= 0 && res.playerT < 0.5, `playerT = early shout (${res?.playerT})`); });

await run('shout, no take: false_call after ~7 s', { appT: 5, actions: [{ at: 3000, do: ctx => shoutAt(ctx.at) }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app' && res.how === 'false_call', 'app/false_call'); ok(res.appCalledT > 9.9 && res.appCalledT < 10.6, `called when the claim ran out (${res?.appCalledT})`); ok(Math.abs(res.censorT - 3) < 0.05 + S, 'censorT = shout'); });

await run('voice onset then reject: short hold only', { appT: 4, actions: [{ at: 3900, do: ctx => { const t = ctx.at; setTimeout(() => learn.learnVoice({ type: 'onset', t }), t - T); setTimeout(() => learn.learnVoice({ type: 'reject', t, p: 0.1 }), t - T + 300); } }] },
  (res, r, ctx, ok) => { ok(res?.winner === 'app', 'app wins'); ok(res.appCalledT < 3.9 + 0.65 + G + 2 * S, `call barely delayed (${res?.appCalledT})`); });

await run('hints at their times, never after the call; hinted card outlined', { appT: 6, hints: [{ t: 2, level: 1 }, { t: 4, level: 2, cards: s => [s[0]] }, { t: 5.9, level: 3, cards: s => [s[1]] }],
  actions: [{ at: 5000, do: ctx => ctx.table.cover([set0(ctx)[2]], ctx.T(), 2000) }] },
  (res, r, ctx, ok) => {
    // a hint due before the race started (the board took long to read) comes at the race start
    const due = t => Math.max(t, (r.startedAt - r.tBoard) / 1000);
    ok(res.hintsShown.length >= 2 && res.hintsShown.every((h, i) => h.t >= [2, 4][i] - 1e-6 && h.t - due([2, 4][i]) < 0.1 + S), `hints at 2 and 4 (${JSON.stringify(res.hintsShown)}, race from ${((r.startedAt - r.tBoard) / 1000).toFixed(2)})`);
    ok(res.hintsShown.every(h => h.t < res.appCalledT), 'all before the call');
    ok(res.hintsShown.length === 2, 'third hint (due during a hold, after the app\'s time) not shown');
  });

await run('end of the deck (9 cards after a short round): race starts after ~4 s stable; cards added = abandoned', { count: 9, lastN: 9, appT: 30, actions: [{ at: 4000, do: ctx => ctx.table.deal(3, ctx.T()) }] },
  (res, r, ctx, ok) => { ok(r && r.n === 9, 'a 9-card round'); ok(r && r.startedAt - r.tBoard > 3800, `started after ~4 s (${r && r.startedAt - r.tBoard} ms)`); ok(res?.how === 'abandoned', `abandoned (${res?.how})`); });

await run('9 cards right after a round on 12 (a deal in progress): no race for ~12 s', { count: 9, lastN: 12, appT: 30, maxMs: 30000, until: r => R.state === 'race', actions: [] },
  (res, r, ctx, ok) => { ok(r && r.startedAt - ctx.start > 11800, `race only after ~12 s (${r && Math.round(r.startedAt - ctx.start)} ms after the cards were laid down)`); });

await run('page suspended for 60 s mid-race: abandoned, no time from the gap', { appT: 20, actions: [{ at: 3000, do: () => { gapOnce = 60000; } }] },
  (res, r, ctx, ok) => { ok(res?.how === 'abandoned' && /paused/.test(res.reason), `abandoned (${res?.how} ${res?.reason})`); ok(res.censorT == null && res.appCalledT == null, 'no censorT / appCalledT'); });

await run('wrong triple kept in hand (holds a card of the only set): the app never calls it; round ends as wrong', { appT: 5, maxMs: 60000, until: r => r.recorded, actions: [
  { at: 2000, do: ctx => { const s = set0(ctx), third = ctx.table.on(ctx.T()).find(c => !s.includes(c) && !isSet(s[0].label, s[1].label, c.label)); ctx.table.pick([s[0], s[1], third], ctx.T(), rnd, { neighbours: false }); ctx.table.pending = []; } }] },
  (res, r, ctx, ok) => {
    if (r.sets.length > 1) { ok(true, 'board has another set (not this case)'); return; }
    ok(res?.how === 'wrong', `ended as wrong (${res?.winner}/${res?.how})`);
    ok(!R.events.some(e => e.round === r.no && e.type === 'call'), 'no call of a set in the player\'s hand');
  });

await run('Stop/Start after the app called: the same board does not race again', { appT: 3, maxMs: 30000, until: () => false,
  actions: [{ at: 4500, do: () => { learn.resetLearn('stopped'); tracker.resetTracks(); learn.resetLearn('restart'); } }] },
  (res, r, ctx, ok) => { const rounds = R.results.filter(x => x.key === r.key).length; ok(rounds === 1 && R.state === 'wait' && R.round == null, `one round on this board, waiting (${rounds}, ${R.state})`); });

const ok = results.every(Boolean);
console.log(ok ? `\nall ${results.length} scenarios OK` : `\n${results.filter(x => !x).length} of ${results.length} FAILED`);
process.exit(ok ? 0 : 1);
