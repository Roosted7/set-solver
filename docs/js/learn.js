// Learn mode: the referee (docs/LEARN_MODE.md §3). On every complete board the app secretly races the
// player: skill.planRound() draws when the app will call; the player wins by taking a set (or shouting
// "SET!" and then taking one) before that.
//
// updateLearn(now) runs once per processing step, after the card tracks were updated and read; `now` is
// that step's frame time (performance.now() ms). Round states:
//
//   wait ──board complete──▶ race ──player took a set / no-set board dealt / abandoned──▶ wait
//                             │
//                             └──app's time is up (not on hold) / dealt with a set / false call──▶ called
//   called ──player took a set, dealt, or 2 min passed──▶ wait
//
// Everything is decided by card *labels*, not track ids, so track churn (a card re-detected under a new
// track) doesn't matter. A hand in view is not a grab: only a card that belongs to a set on this board and
// disappears or moves while most cards around it are still seen counts as touched.
//
// The core is DOM-free (node tests run it); initLearnUI() renders score, hints and result cards and plays
// the sounds, driven by the events the core emits (onLearn).

import { tracks, isMoving, liveWindow, getStepMs } from './tracker.js';
import { shortSide, median } from './geometry.js';
import { findSets, isSet, setKey, explain, whyNot, cardShort } from './setinfo.js';
import { cardSVG } from './cardart.js';
import * as skill from './skill.js';

export const CFG = {
  STABLE_MS: 400,       // board complete: label multiset unchanged this long
  END_STABLE_MS: 4000,  // ... with fewer than 12 cards (end of the deck; longer than dealing 3 usually takes)
  END_AFTER_FULL_MS: 12000, // ... and this long right after a round on 12+ cards (that's a deal in progress)
  NO_CALL_MS: 20000,    // a wrong triple kept in hand that holds a card of every set: the round ends after this
  GAP_MS: 2000,         // processing paused this long (or 4 steps): the race can't be judged, abandon it
  LATE_MS: 5000,        // board start is never put more than this before the moment the board was read
  GRACE_MS: 350,        // a touch up to this long (+ one processing step) after the app's call still wins
  HOLD_AFTER_MS: 1500,  // a touch holds the app's call until this long after the last touch ...
  HOLD_MAX_MS: 3000,    // ... and for at most this long per round in total
  CAND_MS: 450,         // a set card that just went missing (not yet a confirmed touch) delays the reveal this long
  MERGE_MS: 300,        // back for less than this (or 2 steps) and gone again = the same touch
  TOUCH_STEPS: 2,       // not seen this many steps in a row (or displaced, below) = touched
  TOUCH_DISP: 0.35,     // displacement from its place, in card short sides, that counts as moved
  OFF_DISP: 0.12,       // ... and from which on it counts as leaving its place (timing of a push)
  SETTLE_MS: 800,       // after the view was disturbed (camera moved, board lost) no new touches this long
  NEIGH_R: 2.4,         // neighbours: card centres within this many short sides
  NEIGH_SEEN: 0.5,      // touch only if at least this fraction of the neighbours is still seen
  TAKE_MS: 800,         // a set is taken when its three labels have been gone this long
  TAKE_EXTRA_MS: 1200,  // a take in progress (three labels gone) holds the call this much longer
  WRONG_MS: 1500,       // three non-set labels gone this long = a wrong triple
  DEAL_MS: 600,         // new cards on the table this long = player dealt
  ABANDON_MS: 4000,     // board unexplained (many cards gone, cards swapped) this long = abandoned
  VOICE_HOLD_MS: 600,   // a voice onset holds the call while mic.js checks it
  CLAIM_MS: 7000,       // after "SET!" the player must take a set within this
  CALLED_MAX_MS: 120000,
};

// read by draw.js: outlines to draw by label, and whether to hide card names
export const learnView = { on: false, marks: [], hideLabels: false, dim: false, touches: [] };
export const learnTest = { planHook: null };   // tests only: adjust a plan before the round starts

const R = { on: false, state: 'off', status: '', cand: '', candSince: 0, lastKey: '', roundNo: 0, round: null,
  last: null, earlyShout: null, prevStep: 0, notBefore: 0, lastBoardN: null, events: [], results: [] };
const listeners = new Set();
export const onLearn = cb => { listeners.add(cb); return () => listeners.delete(cb); };
function emit(type, data = {}) {
  R.events.push({ type, at: Math.round(performance.now()), round: R.round?.no ?? null, ...brief(data) });
  if (R.events.length > 20000) R.events.splice(0, 5000);
  for (const cb of listeners) try { cb(type, data); } catch (e) { console.error(e); }
}
const brief = d => { const o = {}; for (const [k, v] of Object.entries(d)) if (v == null || typeof v !== 'object' || Array.isArray(v)) o[k] = v; return o; };
const sec = ms => Math.round(ms) / 1000;
export const learnLog = () => ({ events: R.events, results: R.results });
export const learnState = () => R;

export function setLearnOn(on) {
  on = !!on;
  if (on === R.on) return;
  const key = keptKey();
  if (!on && R.state === 'race') abandon(performance.now(), 'learn mode off');
  R.on = on; learnView.on = on;
  if (on) { try { skill.initSkill(); } catch (e) { console.error(e); } }
  toWait(); R.lastKey = key; R.prevStep = 0; R.notBefore = performance.now();
  R.state = on ? 'wait' : 'off';
  emit(on ? 'on' : 'off');
}
// after a reset: a board whose round was decided (the app called, nobody took its set yet) must not race
// again; an abandoned race may
const keptKey = () => (R.state === 'called' ? R.round.key : R.state === 'race' ? '' : R.lastKey);
export const learnOn = () => R.on;

// camera restarted / scanning stopped: a race in progress can't be judged
export function resetLearn(reason = 'reset') {
  if (!R.on) return;
  const key = keptKey();
  if (R.state === 'race') abandon(performance.now(), reason);
  toWait(); R.lastKey = key; R.prevStep = 0; R.notBefore = performance.now();
}

// the race can't be judged while nothing is processed (tab hidden, a dialog open): abandon it; the clock of
// the next race starts no earlier than resumeLearn()
export function pauseLearn(reason = 'paused', now = performance.now()) {
  if (!R.on) return;
  if (R.state === 'race') abandon(now, reason);
  R.cand = ''; R.notBefore = now;
}
export function resumeLearn() { R.prevStep = 0; R.notBefore = performance.now(); R.cand = ''; }

function toWait() {
  R.state = R.on ? 'wait' : 'off'; R.round = null; R.cand = '';
  learnView.marks = []; learnView.hideLabels = false; learnView.dim = false; learnView.touches = [];
}

// ---------------------------------------------------------------- per step
export function updateLearn(now) {
  if (!R.on) return;
  // a long gap between steps (page suspended, phone locked, main thread blocked): what happened meanwhile
  // wasn't seen, so a race in progress is abandoned and no time from the gap is ever counted
  const gap = R.prevStep ? now - R.prevStep : 0;
  R.prevStep = now;
  if (gap > Math.max(CFG.GAP_MS, 4 * getStepMs())) pauseLearn('paused ' + (gap / 1000).toFixed(1) + ' s', now);
  if (R.state === 'wait') waitForBoard(now);
  else if (R.state === 'race') race(now);
  else if (R.state === 'called') afterCall(now);
}
export const learnStatus = () => R.status;

// ---------------------------------------------------------------- waiting for a complete board
function waitForBoard(now) {
  const lw = liveWindow();
  // persistently unreadable tracks (a deck back, a hand) are not cards
  const cards = tracks.filter(t => t.hits >= 2 && now - t.seenAt < lw && !(t.unreadable >= 2 && !t.known));
  const known = cards.filter(t => t.known);
  const labels = known.map(t => t.label).sort((a, b) => a - b), n = labels.length;
  const dup = new Set(labels).size !== n, moving = cards.some(isMoving);
  if (!cards.length) R.status = R.last ? 'Deal the next cards' : 'Lay out 12 cards';
  else if (known.length < cards.length) R.status = `Reading cards… ${known.length}/${cards.length}`;
  else R.status = n < 12 ? `${n} cards on the table` : 'Reading the board…';
  // a card of the candidate board being read again (re-check, after a flicker) doesn't change the board
  const rereading = known.length < cards.length && R.cand && cards.length === R.candN && !moving && labels.every(l => R.candSet.has(l));
  if (rereading) return;
  if (known.length < cards.length || moving || dup || n < 3 || n % 3 || n > 21) { R.cand = ''; return; }
  const key = labels.join('.');
  if (key !== R.cand) { R.cand = key; R.candSince = now; R.candN = n; R.candSet = new Set(labels); return; }
  if (sameBoard(key, R.lastKey)) { R.status = R.last?.how === 'call' && R.last?.winner === 'none' ? 'No set — deal 3 more' : n < 12 ? `${n} cards on the table` : 'Waiting for the next board'; return; }
  const need = n >= 12 ? CFG.STABLE_MS : R.lastBoardN != null && R.lastBoardN < 12 ? CFG.END_STABLE_MS : CFG.END_AFTER_FULL_MS;
  if (now - R.candSince < need) return;
  startRound(now, known);
  race(now);
}

// the same board as the last round's: fewer than 3 cards differ (a new board after a take, a deal or the
// end of the deck differs by 3 or more; one misread card after a restart must not make it a new board)
function sameBoard(a, b) {
  if (!a || !b) return false;
  const A = new Set(a.split('.')), B = b.split('.');
  const common = B.filter(x => A.has(x)).length;
  return A.size + B.length - 2 * common < 3;
}

function startRound(now, cards) {
  const B = cards.map(t => t.label).sort((a, b) => a - b);
  const sets = findSets(B);
  let plan;
  try { plan = skill.planRound({ labels: B, sets, nCards: B.length }); }
  catch (e) { console.error('planRound failed', e); plan = null; }
  if (!plan || !plan.app) plan = { id: 'x' + Date.now(), nCards: B.length, sets, noSet: !sets.length, app: { t: 10, setIndex: sets.length ? 0 : -1 }, hints: [], expected: { median: 10, p25: 6, p75: 15 } };
  if (learnTest.planHook) plan = learnTest.planHook(plan) || plan;
  const pSets = plan.sets?.length ? plan.sets : sets;
  // board start: when the last card of this board settled (appeared or stopped moving)
  let tBoard = Math.max(R.notBefore || 0, ...cards.map(t => t.stillSince || t.seenAt));
  const late = tBoard < now - CFG.LATE_MS;
  tBoard = Math.min(now, Math.max(tBoard, now - CFG.LATE_MS));
  const cmap = new Map();
  for (const t of cards) cmap.set(t.label, {
    label: t.label, home: { cx: t.box.cx, cy: t.box.cy }, s: shortSide(t.box),
    inSet: pSets.some(s => s.includes(t.label)), neighbours: [],
    vis: true, still: true, disp: 0, goneSince: 0, goneSteps: 0, missSince: 0, missSteps: 0, backSteps: 9, prevMiss: 0, backAt: 0, offSince: 0, touchAt: 0, nTouch: 0, out: false,
  });
  for (const a of cmap.values()) for (const b of cmap.values())
    if (a !== b && Math.hypot(a.home.cx - b.home.cx, a.home.cy - b.home.cy) < CFG.NEIGH_R * a.s) a.neighbours.push(b.label);
  R.roundNo++;
  R.round = {
    no: R.roundNo, id: plan.id, plan, B, key: B.join('.'), sets: pSets, n: B.length, cards: cmap,
    tBoard, startedAt: now, late, callAt: tBoard + 1000 * plan.app.t,
    hintsShown: [], hintNext: 0, hint: null, hintCards: [], wrong: [],
    holdTotal: 0, holdOn: false, holdSince: 0, holdEndAt: 0, commitAt: 0, voiceHoldUntil: 0, claim: null,
    extraSince: 0, unexplainedSince: 0, revealed: null, recorded: false, prevNow: now, shift: [0, 0], nHolds: 0, nReleases: 0,
  };
  R.state = 'race'; R.status = 'Board read · clock running';
  learnView.marks = []; learnView.hideLabels = true; learnView.dim = true;
  emit('race', { n: B.length, nSets: pSets.length, appT: plan.app.t, tBoard: Math.round(tBoard), late, hints: plan.hints?.length || 0, key: R.round.key });
  const early = R.earlyShout; R.earlyShout = null;
  if (early && early.t >= tBoard && now - early.t < CFG.CLAIM_MS) claim(R.round, early.t);
}

// ---------------------------------------------------------------- card states during a round
function trackByLabel() {
  const best = new Map();
  const rank = t => (t.seen ? 8 : 0) + (t.known ? 4 : 0) + (isMoving(t) ? 0 : 2) + t.seenAt * 1e-9;
  for (const t of tracks) {
    if (t.hits < 2 || t.label < 0) continue;
    const o = best.get(t.label);
    if (!o || rank(t) > rank(o)) best.set(t.label, t);
  }
  return best;
}

function observe(now, r) {
  const idx = trackByLabel();
  // camera drift: median offset of the cards in view (robust to the few a hand moves)
  const offs = [];
  let movers = 0;
  for (const c of r.cards.values()) {
    const t = idx.get(c.label);
    if (t && t.seen) { offs.push([t.box.cx - c.home.cx, t.box.cy - c.home.cy]); if (isMoving(t)) movers++; }
  }
  if (offs.length >= 3) r.shift = [median(offs.map(o => o[0])), median(offs.map(o => o[1]))];
  // three or more cards moving at once: the camera moved (turned, zoomed), not a hand
  const camMove = movers >= 3;
  if (camMove) r.camMoves = (r.camMoves || 0) + 1;
  for (const c of r.cards.values()) {
    const t = idx.get(c.label);
    // a card that was gone counts as back only once it has been read again: a new card put down where it lay
    // first shows up under its old track (and label) until it is read
    c.vis = !!t && t.seen && (!c.goneSince || t.fresh);
    c.disp = c.vis ? Math.hypot(t.box.cx - c.home.cx - r.shift[0], t.box.cy - c.home.cy - r.shift[1]) / c.s : 0;
    c.still = c.vis && (!isMoving(t) || camMove);
    if (!c.vis) { c.goneSince ||= now; c.goneSteps++; } else { c.goneSince = 0; c.goneSteps = 0; }
    // a card that is back for a moment and then goes again (covered, back for a frame, slid away) is one
    // touch, timed from the first miss
    const merge = Math.max(CFG.MERGE_MS, 2 * getStepMs());
    if (!c.still) { c.missSince ||= c.prevMiss && now - c.backAt < merge ? c.prevMiss : now; c.missSteps++; c.backSteps = 0; }
    else { if (c.missSince) { c.prevMiss = c.missSince; c.backAt = now; } c.missSince = 0; c.missSteps = 0; c.backSteps++; }
    // off its place (relative to the camera drift) since when: a push, also one too slow to count as "moving"
    if (c.vis) { if (c.disp > CFG.OFF_DISP) c.offSince ||= c.missSince || (c.prevMiss && now - c.backAt < merge ? c.prevMiss : now); else c.offSince = 0; }
    // a wrong triple put back: on the table again (anywhere)
    if (c.out && c.still && c.backSteps >= 2) { c.out = false; c.home = { cx: t.box.cx - r.shift[0], cy: t.box.cy - r.shift[1] }; emit('back', { label: c.label }); }
  }
  // the whole view disturbed (camera moved, arm across the table, most cards lost): no new touches until it
  // has settled again (cards blurred out of detection by the motion come back meanwhile)
  const lost = [...r.cards.values()].filter(c => !c.still && !c.touchAt && !c.out).length;
  const gone = [...r.cards.values()].filter(c => !c.vis && !c.out).length;
  if (camMove || lost > 5 || gone > r.n / 2) r.disturbedAt = now;
  // out of view without a confirmed touch (e.g. under a resting hand): at most a set + 2 others for a take
  const hidden = [...r.cards.values()].filter(c => !c.vis && !c.out && !c.touchAt).length;
  if (hidden <= 5) r.clearSince ||= now; else r.clearSince = 0;
  const settling = now - (r.disturbedAt || -1e9) < Math.max(CFG.SETTLE_MS, 1.5 * getStepMs());
  // the view changed (camera moved, settled again; or 4+ cards off their places at once): the cards' places
  // are where they lie now, so a turned or zoomed camera doesn't look like pushed cards
  const offN = [...r.cards.values()].filter(c => c.vis && !c.touchAt && !c.out && c.disp > CFG.TOUCH_DISP).length;
  if (settling) r.rehome = true;
  if ((r.rehome && !settling) || offN >= 4) {
    for (const c of r.cards.values()) {
      const t = idx.get(c.label);
      if (c.vis && !c.touchAt && !c.out) { c.home = { cx: t.box.cx, cy: t.box.cy }; c.disp = 0; c.offSince = 0; }
    }
    r.shift = [0, 0]; r.rehome = false;
    if (offN >= 4) r.disturbedAt = now;
  }
  for (const c of r.cards.values()) {
    if (c.out) continue;
    if (c.touchAt) {
      // released: lies still near its place again (same label) for two steps
      if (c.still && c.disp < CFG.TOUCH_DISP && c.backSteps >= 2) { c.touchAt = 0; r.nReleases++; emit('release', { label: c.label }); }
      continue;
    }
    // gone for two steps (covered / picked up), or pushed clearly off its place (timed from when it left
    // it); merely "moving" (jitter, a nudged phone) is not enough
    const pushed = c.vis && c.disp > CFG.TOUCH_DISP && c.offSince;
    const start = Math.min(c.missSince || Infinity, pushed ? c.offSince : Infinity);
    if (!c.inSet || start === Infinity || settling) continue;
    const confirmed = c.goneSteps >= CFG.TOUCH_STEPS || pushed;
    if (confirmed && localMiss(c, r)) { c.touchAt = Math.max(start, r.startedAt); c.nTouch++; emit('touch', { label: c.label, ts: Math.round(c.touchAt), steps: c.missSteps, gone: c.goneSteps, disp: +c.disp.toFixed(2) }); }
  }
  learnView.touches = [...r.cards.values()].filter(c => c.touchAt).map(c => c.label);
  return idx;
}

// most of the cards around it still seen (neighbours that are themselves being taken don't count)
function localMiss(c, r) {
  let n = 0, seen = 0;
  for (const L of c.neighbours) {
    const o = r.cards.get(L);
    if (o.touchAt || o.out) continue;
    n++; if (o.vis) seen++;
  }
  return n === 0 || seen >= CFG.NEIGH_SEEN * n;
}

// a set of this board whose three labels have been gone long enough
function findTake(now, r, ms = CFG.TAKE_MS) {
  let best = null;
  for (const S of r.sets) {
    const cs = S.map(L => r.cards.get(L));
    if (cs.some(c => !c || !c.goneSince || c.out)) continue;
    const lastGone = Math.max(...cs.map(c => c.goneSince));
    // gone long enough, and the rest of the board back in view meanwhile (a hand resting over a patch of
    // cards that happens to include a set is not a take)
    if (now - Math.max(lastGone, r.clearSince || now) < ms) continue;
    const firstT = Math.min(...cs.map(c => c.touchAt || c.missSince || c.goneSince));
    const nT = cs.filter(c => c.touchAt).length;
    if (!best || nT > best.nT || (nT === best.nT && firstT < best.firstT)) best = { S, firstT, nT, lastGone };
  }
  return best;
}

// new cards (not part of this board) lying on the table: `fresh` ones in a new spot (dealt), `swapped`
// ones where a board card that is gone used to lie
function extras(r, idx) {
  const homes = [...r.cards.values()].filter(c => !c.vis || c.out);
  const out = [], swapped = [];
  for (const t of tracks) {
    if (!t.seen || !t.known || t.hits < 2 || isMoving(t) || r.cards.has(t.label) || t.born < r.startedAt - 500) continue;
    if (idx.get(t.label) !== t) continue;
    const near = homes.find(c => Math.hypot(t.box.cx - c.home.cx - r.shift[0], t.box.cy - c.home.cy - r.shift[1]) < 0.6 * c.s);
    (near ? swapped : out).push(t);
  }
  return { fresh: out, swapped };
}

// ---------------------------------------------------------------- the race
function race(now, r = R.round) {
  const dt = Math.min(500, now - r.prevNow); r.prevNow = now;
  const idx = observe(now, r);
  const stepMs = getStepMs(), G = CFG.GRACE_MS + stepMs;
  const limit = r.commitAt ? r.commitAt + G : Infinity;   // touches after this are too late to stop the call

  // 1. a set taken: the player's, unless the app's call was already due before their first touch
  const take = findTake(now, r);
  if (take) {
    if (r.claim) return playerWins(now, r, take, 'voice', r.claim.t);
    if (take.firstT <= limit) return playerWins(now, r, take, 'grab', take.firstT);
    return reveal(now, r, 'call');
  }
  // 2. three cards taken that are not a set: say so, the round goes on (only while nothing else on the
  // table changes: three labels gone while new cards appear is a new deal, not a wrong triple)
  let ex = extras(r, idx);
  const gone = [...r.cards.values()].filter(c => c.goneSince && !c.out);
  if (gone.length === 3 && !ex.fresh.length && !ex.swapped.length && gone.every(c => now - c.goneSince >= CFG.WRONG_MS) && !isSet(...gone.map(c => c.label))) {
    const labels = gone.map(c => c.label).sort((a, b) => a - b);
    const t0 = Math.min(...gone.map(c => c.touchAt || c.missSince || c.goneSince));
    r.wrong.push({ t: sec(t0 - r.tBoard), labels });
    for (const c of gone) { c.out = true; c.touchAt = 0; }
    emit('wrong', { labels, why: whyNot(labels), t: sec(t0 - r.tBoard) });
  }
  // 3. new cards on the table
  ex = extras(r, idx);
  const missing = [...r.cards.values()].filter(c => !c.vis && !c.out);
  const outN = [...r.cards.values()].filter(c => c.out).length;
  if (ex.fresh.length && missing.length <= 1) {
    r.extraSince ||= Math.max(r.startedAt, Math.min(...ex.fresh.map(t => t.born)));
    if (now - r.extraSince >= CFG.DEAL_MS && !(outN && ex.swapped.length)) return dealt(now, r, r.extraSince);
  } else r.extraSince = 0;
  // a wrong triple not put back but replaced by new cards: the round ends there
  if (outN && ex.swapped.length >= 1 && ex.swapped.length + ex.fresh.length >= Math.min(outN, 2)) {
    r.swapSince ||= now;
    if (now - r.swapSince >= CFG.DEAL_MS) return wrongEnds(now, r);
  } else r.swapSince = 0;
  // 4. board unexplained (most cards gone, camera moved, cards swapped) for a while: abandon
  // a take in progress: a set's three labels gone while the rest of the board is in view
  const takeProg = missing.length <= 5 && r.sets.some(S => S.every(L => { const c = r.cards.get(L); return c.goneSince && !c.out; }));
  // cards replaced by other cards (a new deal, cards swapped): no call on this board until it is resolved
  const replacing = ex.fresh.length + ex.swapped.length >= 2 && missing.length >= 2 && !takeProg;
  const unexplained = (missing.length >= 4 && !takeProg) || (missing.length >= 1 && ex.swapped.length >= 1 && !outN) || missing.length >= 7 || replacing;
  if (unexplained) { r.unexplainedSince ||= now; if (now - r.unexplainedSince >= CFG.ABANDON_MS) return abandon(now, 'board changed'); }
  else r.unexplainedSince = 0;
  // 5. voice claim ran out
  if (r.claim && now > r.claim.t + CFG.CLAIM_MS && !takeProg) return reveal(now, r, 'false_call');

  // 6. hold: confirmed touches (bounded), fresh candidates, a take in progress, a voice onset or claim
  const act = [...r.cards.values()].filter(c => c.touchAt && c.touchAt <= limit);
  const lastTouch = act.length ? Math.max(...act.map(c => c.touchAt)) : 0;
  const touchHold = act.length > 0 && now - lastTouch < CFG.HOLD_AFTER_MS && r.holdTotal < CFG.HOLD_MAX_MS;
  if (touchHold && now >= r.callAt) r.holdTotal += dt;   // the budget counts only time the call is actually delayed
  // a set card that just went missing may be the start of a touch: the reveal waits until that is settled
  // (it doesn't hold the commit: a single missed detection must not shift the app's time)
  const candWin = Math.max(CFG.CAND_MS, CFG.TOUCH_STEPS * stepMs);
  const cand = [...r.cards.values()].some(c => c.inSet && !c.touchAt && !c.out && localMiss(c, r) && (
    (c.missSince && c.missSince <= limit && now - c.missSince < candWin) ||       // missing right now
    (c.prevMiss && c.prevMiss <= limit && now - c.backAt < 0.5 * stepMs)));       // back this very step: may go again
  let takeHold = false;
  if (takeProg) {
    const S = r.sets.filter(S => S.every(L => { const c = r.cards.get(L); return c.goneSince && !c.out; }))
      .find(S => S.some(L => { const c = r.cards.get(L); return (c.touchAt || c.missSince) <= limit; }));
    if (S) takeHold = now - Math.max(...S.map(L => r.cards.get(L).goneSince)) < CFG.TAKE_MS + CFG.TAKE_EXTRA_MS;
  }
  const voiceHold = r.voiceHoldUntil > now;
  const blind = missing.length > r.n / 2 && !takeProg;   // most of the board out of sight: nothing to call on
  const noCall = !r.plan.noSet && r.sets.length > 0 && !appSet(r);   // every set has a card in the player's hand
  if (noCall) { r.noCallSince ||= now; if (now - r.noCallSince > CFG.NO_CALL_MS) return wrongEnds(now, r); } else r.noCallSince = 0;
  const hold = touchHold || takeHold || voiceHold || blind || replacing || noCall || !!r.claim;
  if (hold && !r.holdOn) { r.holdOn = true; r.nHolds++; emit('hold', { touch: touchHold, take: takeHold, voice: voiceHold, blind, replacing, noCall, claim: !!r.claim }); }
  if (!hold && r.holdOn) { r.holdOn = false; r.holdEndAt = now; emit('unhold', {}); }
  if (hold) { if (r.commitAt) emit('uncommit', {}); r.commitAt = 0; }

  // 7. hints at their times; never once the app's call is due, nor while the player is acting
  const hints = r.plan.hints || [];
  if (r.hintNext < hints.length && !r.commitAt && !hold && now < r.callAt) {
    const h = hints[r.hintNext];
    if (now >= r.tBoard + 1000 * h.t) {
      r.hintNext++;
      r.hint = h; r.hintCards = [...new Set([...r.hintCards, ...(h.cards || [])])];
      r.hintsShown.push({ t: sec(now - r.tBoard), level: h.level, setIndex: h.setIndex });
      learnView.marks = r.hintCards.length ? [{ labels: r.hintCards, kind: 'hint' }] : [];
      emit('hint', { hint: h, level: h.level, text: h.text, t: sec(now - r.tBoard) });
    }
  }

  // 8. the app's call: commit when its time is up and nothing holds it; reveal after the grace window
  if (!hold && !r.commitAt && now >= r.callAt) { r.commitAt = Math.max(r.callAt, r.holdEndAt, r.startedAt); emit('commit', { at: Math.round(r.commitAt) }); }
  if (r.commitAt && !hold && !cand && now >= r.commitAt + G) return reveal(now, r, 'call');
  R.status = r.claim ? 'You called SET! — take it' : 'Board read · clock running';
}

// the set the app calls: its planned one, unless a card of it is out (a wrong triple in the player's hand)
function appSet(r) {
  if (r.plan.noSet || !r.sets.length) return null;
  const onTable = s => s && s.every(L => !r.cards.get(L)?.out);
  const planned = r.sets[r.plan.app.setIndex];
  return onTable(planned) ? planned : r.sets.find(onTable) || null;
}

function playerWins(now, r, take, how, tPlayer) {
  const playerT = sec(Math.max(0, tPlayer - r.tBoard));
  record(r, { winner: 'player', how, playerT, takenSet: take.S, censorT: null, appCalledT: null });
  R.status = 'Your set!';
  learnView.marks = []; endRound(r);
}

// the app calls: its set (or "no set") is shown and said; the round is decided (recorded now)
function reveal(now, r, why) {
  const plan = r.plan, set = plan.noSet || plan.app.setIndex < 0 ? null : appSet(r) || r.sets[plan.app.setIndex] || r.sets[0] || null;
  const appCalledT = sec(now - r.tBoard);
  r.revealed = { set, at: now, why };
  if (!set) {   // no-set boards are not scored (a "SET!" shouted at one is still recorded as a false call)
    record(r, { winner: 'none', how: why === 'false_call' ? 'false_call' : 'call', playerT: null, takenSet: null, censorT: appCalledT, appCalledT });
    R.status = 'No set — deal 3 more';
  } else {
    const censorT = why === 'false_call' ? sec(r.claim.t - r.tBoard) : appCalledT;
    record(r, { winner: 'app', how: why, playerT: null, takenSet: null, censorT, appCalledT });
    R.status = why === 'false_call' ? 'No set taken — app’s point' : 'App: SET!';
  }
  learnView.marks = set ? [{ labels: set, kind: 'set' }] : []; learnView.hideLabels = false; learnView.dim = false;
  R.state = 'called';
  emit('call', { set, why, appCalledT, noSet: !set });
}

// player added cards: on a no-set board that's their "no set" time; with a set on the board, the app's point
function dealt(now, r, ts) {
  if (r.n < 12) return abandon(now, 'cards added to a short board');
  const t = sec(ts - r.tBoard);
  if (!r.sets.length || r.plan.noSet) {
    record(r, { winner: 'none', how: 'dealt', playerT: t, takenSet: null, censorT: null, appCalledT: null });
    R.status = 'Right, no set';
    return endRound(r);
  }
  const set = appSet(r) || r.sets[r.plan.app.setIndex] || r.sets[0];
  r.revealed = { set, at: now, why: 'dealt' };
  record(r, { winner: 'app', how: 'dealt', playerT: null, takenSet: null, censorT: t, appCalledT: null });
  learnView.marks = [{ labels: set, kind: 'set' }]; learnView.hideLabels = false; learnView.dim = false;
  R.state = 'called'; R.status = 'There was a set!';
  emit('call', { set, why: 'dealt', appCalledT: null, noSet: false });
}

// a wrong triple was not put back (new cards instead): the round ends with it
function wrongEnds(now, r) {
  const set = r.sets.length ? r.sets[r.plan.app.setIndex] || r.sets[0] : null;
  const w = r.wrong[r.wrong.length - 1];
  record(r, { winner: set ? 'app' : 'none', how: 'wrong', playerT: null, takenSet: null, censorT: w ? w.t : sec(now - r.tBoard), appCalledT: null });
  R.status = 'Not a set — round over';
  endRound(r);
}

function abandon(now, reason) {
  const r = R.round;
  if (!r || r.recorded) return toWait();
  record(r, { winner: 'none', how: 'abandoned', playerT: null, takenSet: null, censorT: null, appCalledT: null }, reason);
  R.lastKey = '';
  toWait();
}

function endRound(r) {
  R.lastKey = r.key;
  emit('end', { how: R.last?.how });
  toWait();
}

// after the app called (or "there was a set!"): wait for the player to take a set / deal, then next board
function afterCall(now, r = R.round) {
  const idx = observe(now, r);
  const take = findTake(now, r);
  const ex = extras(r, idx);
  const outN = [...r.cards.values()].filter(c => c.out).length;
  if (ex.fresh.length || (outN && ex.swapped.length)) r.extraSince ||= now; else r.extraSince = 0;
  const newCards = r.extraSince && now - r.extraSince >= CFG.DEAL_MS;
  const shownGone = r.revealed.set?.some(L => r.cards.get(L)?.out);   // part of a wrong triple not put back
  const missing = [...r.cards.values()].filter(c => !c.vis && !c.out).length;
  if (missing >= 4) r.unexplainedSince ||= now; else r.unexplainedSince = 0;
  if (take || (newCards && (!r.revealed.set || outN || shownGone)) || (r.unexplainedSince && now - r.unexplainedSince > CFG.ABANDON_MS) || now - r.revealed.at > CFG.CALLED_MAX_MS) {
    if (take) emit('taken', { set: take.S, app: r.revealed.set ? setKey(take.S) === setKey(r.revealed.set) : false });
    learnView.marks = [];
    return endRound(r);
  }
}

function record(r, res, reason) {
  if (r.recorded) { console.error('learn: round recorded twice', r.no); return; }
  r.recorded = true;
  const result = { plan: r.plan, ...res, hintsShown: r.hintsShown.slice(), wrong: r.wrong.map(w => ({ t: w.t, labels: w.labels.slice() })) };
  let out = null;
  try { out = skill.recordRound(result); } catch (e) { console.error('recordRound failed', e); }
  const feedback = out?.feedback || null;
  R.last = { no: r.no, winner: res.winner, how: res.how };
  if (res.how !== 'abandoned') R.lastBoardN = r.n;
  R.results.push({ no: r.no, id: r.plan.id, key: r.key, n: r.n, nSets: r.sets.length, appT: r.plan.app.t, appSet: r.plan.app.setIndex,
    noSet: !!r.plan.noSet, hints: (r.plan.hints || []).map(h => h.t), tBoard: Math.round(r.tBoard), startedAt: Math.round(r.startedAt),
    late: r.late, decidedAt: Math.round(performance.now()), holds: r.nHolds, releases: r.nReleases, holdMs: Math.round(r.holdTotal), reason: reason || null,
    ...res, hintsShown: result.hintsShown, wrong: result.wrong, feedback: feedback?.text || null });
  learnView.hideLabels = false; learnView.dim = false;
  emit('result', { result, feedback, shown: r.revealed?.set || null, reason: reason || null, how: res.how, winner: res.winner, no: r.no });
}

// mic.js events: {type:'onset'|'shout'|'reject', t}
export function learnVoice(ev) {
  if (!R.on) return;
  const r = R.round;
  // a "SET!" while the board is still being read: kept, it counts once the race starts (if it came after
  // the board was laid out)
  if (R.state === 'wait') { if (ev.type === 'shout') R.earlyShout = ev; return; }
  if (R.state !== 'race' || !r) return;
  const G = CFG.GRACE_MS + getStepMs();
  if (r.commitAt && ev.t > r.commitAt + G) return;    // after the app's call: too late
  if (ev.t < r.tBoard) return;                         // before this board was laid out
  if (ev.type === 'onset') r.voiceHoldUntil = Math.max(r.voiceHoldUntil, performance.now() + CFG.VOICE_HOLD_MS);
  else if (ev.type === 'reject') r.voiceHoldUntil = 0;
  else if (ev.type === 'shout') claim(r, ev.t);
}
function claim(r, t) {
  if (r.claim) return;
  r.claim = { t }; r.voiceHoldUntil = 0;
  R.status = 'You called SET! — take it';
  emit('claim', { t: sec(t - r.tBoard) });
}

// for window.__last (inspectable in the replay harness)
export function learnDebug(now = performance.now()) {
  const r = R.round;
  const o = { on: R.on, state: R.state, status: R.status, rounds: R.roundNo, results: R.results.length, last: R.last };
  if (!r) return o;
  const cs = [...r.cards.values()];
  return { ...o, round: r.no, n: r.n, nSets: r.sets.length, el: sec(now - r.tBoard), appT: r.plan.app.t, hold: r.holdOn, commit: !!r.commitAt,
    claim: !!r.claim, touched: cs.filter(c => c.touchAt).map(c => cardShort(c.label)), gone: cs.filter(c => c.goneSince && !c.out).map(c => cardShort(c.label)),
    moving: cs.filter(c => c.vis && !c.still).map(c => cardShort(c.label)), out: cs.filter(c => c.out).length, hints: r.hintsShown.length, wrong: r.wrong.length };
}

// ================================================================ UI (browser only)
const STORE = { on: 'set.learn.on', mic: 'set.learn.mic' };
const get = k => { try { return localStorage.getItem(k); } catch { return null; } };
const put = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
const fmt = t => t == null ? '' : `${t < 10 ? t.toFixed(1) : t.toFixed(0)} s`;
const ATTR_NAME = { number: 'number', color: 'colour', shape: 'shape', fill: 'fill' };

// mic.js is loaded at startup (initLearnUI), whether or not learn mode is on; the referee listens from then
// on. It must be loaded before any tap that turns the mic on: enableMic creates its AudioContext before its
// first await, which iOS only allows inside the tap itself.
let mic = null, micOn = false, micBusy = false, micLoad = null;
function loadMic() {
  return micLoad ||= import('./mic.js').then(m => { if (!mic) { mic = m; mic.onVoice(learnVoice); } return mic; })
    .catch(e => { micLoad = null; throw e; });
}
export const getMic = loadMic;

export function initLearnUI({ playSound, say, soundMode, unlockAudio = () => {} }) {
  const $ = id => document.getElementById(id);
  const speak = text => { if (soundMode() !== 'off') say(text); };   // Sound = off: learn mode is silent too
  loadMic().catch(() => {});
  const app = $('app'), banner = $('banner');
  const show = (el, on) => { el.hidden = !on; };
  let bannerTimer = 0;
  const flash = (text, cls = '') => {
    banner.textContent = text; banner.className = 'show ' + cls;
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => { banner.className = cls; bannerTimer = setTimeout(() => { banner.className = ''; }, 300); }, 1400);
  };

  // ---- controls
  const sync = () => {
    app.classList.toggle('learn', R.on);
    $('learnBtn').classList.toggle('on', R.on);
    $('learnBtn').setAttribute('aria-pressed', R.on);
    $('micBtn').classList.toggle('on', micOn);
  };
  $('learnBtn').addEventListener('click', () => {
    unlockAudio();
    setLearnOn(!R.on); put(STORE.on, R.on ? '1' : '0');
    // off: the mic goes off too (its button is hidden), but the preference stays for next time
    if (!R.on && micOn) { micOn = false; try { mic?.disableMic(); } catch {} }
    if (R.on) { refreshScore(); if (get(STORE.mic) === '1' && !micOn) toggleMic(true); }
    sync(); render();
  });
  const slider = $('learnTarget');
  const syncTarget = () => {
    const v = Math.round(skill.getTarget() * 100);
    slider.value = v; $('targetVal').textContent = `${v} %`;
    let rec = null; try { const r = skill.recentAppRate(); if (r.n >= 5) rec = r.rate; } catch {}
    $('recentRate').textContent = rec == null ? '' : `lately ${Math.round(rec * 100)} %`;
  };
  slider.addEventListener('input', () => { skill.setTarget(+slider.value / 100); $('targetVal').textContent = `${Math.round(skill.getTarget() * 100)} %`; });
  slider.addEventListener('change', syncTarget);
  async function toggleMic(on) {
    if (!on) { micOn = false; put(STORE.mic, '0'); sync(); try { (await loadMic()).disableMic(); } catch {} return; }
    if (micBusy) return;
    micBusy = true;
    try {
      // no await before enableMic when mic.js is already loaded (see loadMic)
      const res = await (mic ? mic.enableMic({ calibrate: 'ask' }) : loadMic().then(m => m.enableMic({ calibrate: 'ask' })));
      micOn = !!res?.ok;
      if (!micOn) flash('🎤 off', 'small');
      if (!micOn && res?.error) R.status = 'Microphone: ' + res.error;
    } catch (e) { micOn = false; console.error(e); R.status = 'Microphone: ' + e.message; }
    micBusy = false;
    put(STORE.mic, micOn ? '1' : '0'); sync();
  }
  $('micBtn').addEventListener('click', () => { unlockAudio(); toggleMic(!micOn); });
  $('progressBtn').addEventListener('click', async () => {
    try { (await import('./progress.js')).openProgress(); } catch (e) { console.error(e); }
  });
  $('score').addEventListener('click', () => {
    pauseLearn('new-game dialog');   // nothing is processed while the dialog is open
    const yes = confirm('Start a new game? The score goes back to 0 – 0.');
    resumeLearn();
    if (!yes) return;
    try { skill.newGame(); } catch (e) { console.error(e); }
    refreshScore();
  });
  // the tab hidden / phone locked: the race can't be judged
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseLearn('hidden'); else resumeLearn(); });
  // progress.js imported or reset the history
  window.addEventListener('set-learn-changed', () => refreshScore());

  // ---- score, indicator, hint, result card
  function refreshScore() {   // cheap getters: summary() is for the progress screen
    let s = { you: 0, app: 0 };
    try { s = skill.sessionScore() || s; } catch {}
    $('scoreYou').textContent = s.you; $('scoreApp').textContent = s.app;
    syncTarget();
  }
  // indicator and hint follow the referee's state (called every step; touches the DOM only on changes)
  let shown = '';
  function render() {
    if (micOn && mic && !mic.micEnabled()) { micOn = false; sync(); }   // mic.js turned itself off (track ended)
    const r = R.round, racing = R.state === 'race';
    const ind = racing ? (r?.claim ? 'You called SET! — take it' : 'board read · clock running') : R.state === 'called' ? R.status : '';
    const hint = racing && r?.hint ? r.hint.text || '' : '';
    const key = ind + '|' + hint + '|' + racing;
    if (key === shown) return;
    shown = key;
    const el = $('raceInd');
    el.textContent = ind; el.classList.toggle('live', racing && !r?.claim);
    $('hintText').textContent = hint; show($('hintBox'), !!hint);
  }
  let resultAt = 0, hideTimer = 0;
  function showCard(html, cls, ms = 0) {
    const el = $('resultCard');
    el.className = 'rc ' + cls; el.innerHTML = html; show(el, true); resultAt = performance.now();
    clearTimeout(hideTimer);
    if (ms) hideTimer = setTimeout(() => show(el, false), ms);
  }
  function hideCardSoon() {
    clearTimeout(hideTimer);
    const wait = Math.max(0, 2500 - (performance.now() - resultAt));
    hideTimer = setTimeout(() => show($('resultCard'), false), wait);
  }
  // "why it's a set": one row per attribute: "all red", "all different", or what breaks it: "two red + one green"
  const COLOR_HEX = { red: '#ff6b6b', green: '#3ddc78', purple: '#c08cff' };
  const PLURAL = { diamond: 'diamonds', oval: 'ovals', squiggle: 'squiggles' };
  const val = (attr, v, n = 1) => attr === 'color' ? `<span style="color:${COLOR_HEX[v]}">${v}</span>` : attr === 'shape' && n > 1 ? PLURAL[v] : v;
  function whyRows(labels) {
    return explain(labels).map(r => {
      let kind = r.kind === 'same' ? `all ${val(r.attr, r.values[0], 3)}` : 'all different';
      if (!r.ok) {
        const cnt = {}; for (const v of r.values) cnt[v] = (cnt[v] || 0) + 1;
        const [[v2], [v1]] = Object.entries(cnt).sort((x, y) => y[1] - x[1]);
        kind = `two ${val(r.attr, v2, 2)} + one ${val(r.attr, v1)}`;
      }
      return `<tr class="${r.ok ? '' : 'bad'}"><td>${ATTR_NAME[r.attr]}</td><td class="k">${kind}</td><td class="ok">${r.ok ? '✓' : '✗'}</td></tr>`;
    }).join('');
  }
  function cardBlock(labels, head, sub) {
    const cards = labels.map(l => cardSVG(l, { w: 34 })).join('');
    return `<div class="rcHead">${head}${sub ? `<span class="rcSub">${sub}</span>` : ''}</div>` +
      `<div class="rcBody"><div class="rcCards">${cards}</div><table class="rcWhy">${whyRows(labels)}</table></div>`;
  }
  function onEvent(type, d) {
    if (type === 'race') hideCardSoon();
    else if (type === 'hint') { if (d.hint.say) speak(d.hint.say); }
    else if (type === 'claim') flash('SET?', 'you');
    else if (type === 'wrong') {
      showCard(cardBlock(d.labels || [], `<b class="bad">Not a set</b>`, `<span class="whyNot">${d.why || ''}</span>`), 'wrong', 8000);
      speak('Not a set.');
    } else if (type === 'call') {
      if (d.noSet) { flash('No set', 'small'); speak('No set. Deal three more.'); }
      else if (d.why === 'dealt') { flash('There was a set!', 'small'); speak('There was a set.'); }
      else if (d.why === 'false_call') { flash('No set taken', 'small'); speak('No set taken.'); }
      else {
        flash('SET!');
        playSound(soundMode());
        if (navigator.vibrate) try { navigator.vibrate(120); } catch {}
      }
    } else if (type === 'result') {
      refreshScore();
      const res = d.result, plan = res.plan, fb = d.feedback?.text || '';
      const appSet = d.shown || (plan.noSet || plan.app.setIndex < 0 ? null : (plan.sets || [])[plan.app.setIndex]);
      if (res.how === 'abandoned') { /* nothing to show */ }
      else if (res.winner === 'player') { showCard(cardBlock(res.takenSet, `<b class="you">You!</b> ${fmt(res.playerT)}`, fb), 'you'); flash('You!', 'you small'); }
      else if (res.winner === 'app' && appSet) {
        const head = res.how === 'dealt' ? `<b class="app">There was a set</b>` : res.how === 'false_call' ? `<b class="app">App’s point</b> no set taken`
          : res.how === 'wrong' ? `<b class="app">App’s point</b>` : `<b class="app">App</b> ${fmt(res.appCalledT)}`;
        showCard(cardBlock(appSet, head, fb), 'app');
      } else if (plan.noSet) {
        const head = res.how === 'dealt' ? `<b class="you">Right — no set</b> ${fmt(res.playerT)}` : `<b class="app">No set</b> on these ${plan.nCards} cards`;
        showCard(`<div class="rcHead">${head}${fb ? `<span class="rcSub">${fb}</span>` : ''}</div>`, 'none');
      }
    } else if (type === 'off') { show($('resultCard'), false); }
    render();
  }
  onLearn(onEvent);
  const pending = get(STORE.on) === '1';
  setLearnOn(pending);
  sync(); render();
  if (pending) refreshScore();   // (learn mode off: don't touch the skill model at startup)
  // the microphone needs a user gesture: re-enable it on the first tap if it was on. A click listener on the
  // window runs after the button's own handler, so a first tap on 🎓 that turns learn mode off doesn't turn the
  // mic on, and taps on 🎓 / 🎤 handle the mic themselves.
  if (get(STORE.mic) === '1') {
    const once = e => {
      window.removeEventListener('click', once);
      if (e.target?.closest?.('#learnBtn, #micBtn')) return;
      if (R.on && !micOn && get(STORE.mic) === '1') { unlockAudio(); toggleMic(true); }
    };
    window.addEventListener('click', once);
  }
  return { render, refreshScore };
}
