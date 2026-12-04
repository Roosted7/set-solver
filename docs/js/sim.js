// Simulator (?sim): a table of cards drawn with cardart.js, no camera, no models. The "detector" and the
// "reader" below return what a camera would see of the simulated table (a little lag, jitter, missed boxes,
// rare misreads), so tracker.js, sets.js and learn.js run exactly the same code as with a real camera.
//
// URL: ?sim [&auto=SPEED] [&ts=N] [&seed=N] [&lag=MS] [&det=MS]
//   click a card: touch it (it slides toward you); click it again: put it back; a third touched card: the
//   three are taken (3 new cards are dealt ~1 s later; a non-set is put back after ~2.5 s)
//   keys: D deal 3 more · S shout "SET!" (mic.fakeShout) · A auto-player on/off · N new deck · H hand over cards
//   auto=SPEED  auto-player that races the app (1 = a typical player, 2 = twice as fast) for soak tests
//   ts=N        run N× faster than real time (scales performance.now, Date.now and timers)
//   res=F       resolution of the drawn table (default 1, 0.5 when ts > 1)
//
// The table and the auto-player are plain objects driven by an explicit clock (no DOM), so they also run in node.

import { cardSVG } from './cardart.js';
import { findSets, isSet, patternOf, setKey } from './setinfo.js';
import { learnState, getMic } from './learn.js';

const P = new URLSearchParams(globalThis.location?.search || '');
export const TS = Math.max(0.1, +P.get('ts') || 1);
const RES = +P.get('res') || (TS > 1 ? 0.5 : 1);
if (TS !== 1 && globalThis.window) installClock(TS);

// Everything (performance.now, Date.now, timers) runs TS× faster, consistently for every module.
function installClock(k) {
  const pn = performance.now.bind(performance), dn = Date.now, st = window.setTimeout.bind(window), si = window.setInterval.bind(window);
  const p0 = pn(), d0 = dn();
  Object.defineProperty(performance, 'now', { value: () => p0 + (pn() - p0) * k, configurable: true, writable: true });
  Date.now = () => d0 + (dn() - d0) * k;
  window.setTimeout = (f, ms = 0, ...a) => st(f, ms / k, ...a);
  window.setInterval = (f, ms = 0, ...a) => si(f, ms / k, ...a);
}

// ---------------------------------------------------------------- geometry of the table (source pixels)
export const W = 1280, H = 960;
const CW = 130, CH = 195, PX = 168, PY = 225;
const COLS = [0, 1, 2, 3, 4, -1, 5];          // 12 cards use columns 0..3, then 4, -1, 5
const slotXY = (k, r) => [W / 2 + (k - 1.5) * PX, H / 2 + (r - 1) * PY];

export function rng32(seed) {   // mulberry32
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const U = (rnd, a, b) => a + (b - a) * rnd();
const gauss = rnd => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

// ---------------------------------------------------------------- the table
// A card's motion is a function of time (keyframed), so any past moment can be "filmed" (detection lag).
export class Table {
  constructor(rnd) { this.rnd = rnd; this.cards = []; this.deck = []; this.nextId = 1; this.pending = []; this.games = 0; this.bumps = []; this.newDeck(0); }
  newDeck(t) {
    const d = [...Array(81).keys()];
    for (let i = d.length - 1; i > 0; i--) { const j = Math.floor(this.rnd() * (i + 1)); [d[i], d[j]] = [d[j], d[i]]; }
    this.deck = d; this.games++;
    for (const c of this.cards) if (c.gone > t) c.gone = t;
    this.pending = []; this.bumps = []; this.deal(12, t + 300, 140);
  }
  // cards on the table at time t (dealt, not yet taken)
  on(t) { return this.cards.filter(c => c.born <= t && t < c.gone); }
  freeSlot(t) {
    const used = new Set(this.cards.filter(c => c.gone > t).map(c => c.k + ',' + c.r));
    for (const k of COLS) for (let r = 0; r < 3; r++) if (!used.has(k + ',' + r)) return [k, r];
    return null;
  }
  // deal n cards one after another; each slides in from the side and settles in a free slot
  deal(n, t, gap = 220) {
    const out = [];
    for (let i = 0; i < n && this.deck.length; i++) {
      const at = t + i * gap, slot = this.freeSlot(at);
      if (!slot) break;
      out.push(this.place(this.deck.pop(), slot, at));
    }
    return out;
  }
  place(label, [k, r], at) {
    const [x, y] = slotXY(k, r);
    const c = { id: this.nextId++, label, k, r, x: x + gauss(this.rnd) * 4, y: y + gauss(this.rnd) * 4, a: gauss(this.rnd) * 0.035,
      born: at, arrive: at + 260, from: [x + U(this.rnd, 120, 220), y - U(this.rnd, 60, 160)], moves: [], covers: [], gone: Infinity, sel: false };
    this.cards.push(c);
    return c;
  }
  // offset from the resting place at time t (and whether the card is moving)
  pos(c, t) {
    if (t < c.arrive) { const f = Math.max(0, (t - c.born) / (c.arrive - c.born)); return { x: c.from[0] + (c.x - c.from[0]) * f, y: c.from[1] + (c.y - c.from[1]) * f, moving: true }; }
    let dx = 0, dy = 0, moving = false;
    for (const m of c.moves) {
      if (t < m.t0) continue;
      const f = Math.min(1, (t - m.t0) / (m.t1 - m.t0));
      dx += m.dx * f; dy += m.dy * f; if (f < 1) moving = true;
    }
    return { x: c.x + dx, y: c.y + dy, moving };
  }
  covered(c, t) { return c.covers.some(([a, b]) => a <= t && t < b); }
  visible(c, t) { return c.born <= t && t < c.gone && !this.covered(c, t); }
  slide(c, t0, dur, dx, dy) { c.moves.push({ t0, t1: t0 + dur, dx, dy }); }
  // a hand picks the cards up one by one: covered, slides toward the player, lifted away
  pick(cards, t, rnd = this.rnd, { neighbours = true } = {}) {
    let tt = t, last = t;
    const order = [...cards].sort(() => rnd() - 0.5);
    for (const c of order) {
      const dc = U(rnd, 0.1, 0.28) * 1000;
      c.covers.push([tt, tt + dc]);
      this.slide(c, tt + dc, 180, 0, 0.3 * CH);
      c.gone = tt + dc + 230;
      if (neighbours && rnd() < 0.3) {   // the hand also passes over a neighbour
        const nb = this.on(tt).filter(o => !cards.includes(o) && Math.hypot(o.x - c.x, o.y - c.y) < 1.4 * PY);
        if (nb.length) { const o = nb[Math.floor(rnd() * nb.length)]; o.covers.push([tt - 80, tt + U(rnd, 150, 380)]); }
      }
      last = c.gone; tt += U(rnd, 0.25, 0.55) * 1000;
    }
    const labels = cards.map(c => c.label);
    if (isSet(...labels)) {
      // the player deals new cards after a take, up to 12 on the table
      if (this.on(last + 1).length < 12) this.pending.push({ at: last + 1000, kind: 'deal3' });
    } else this.pending.push({ at: last + U(rnd, 1800, 2600), kind: 'putback', labels: cards.map(c => [c.label, c.k, c.r]) });
    return { first: t, last };
  }
  cover(cards, t, dur) { for (const c of cards) c.covers.push([t, t + dur]); }
  // the phone on its stand gets bumped: the view shifts and zooms a little (over ~250 ms) and stays there
  bump(t) { this.bumps.push({ t0: t, t1: t + 250, dx: U(this.rnd, -45, 45), dy: U(this.rnd, -35, 35), z: U(this.rnd, -0.06, 0.06) }); }
  view(t) {   // camera offset and zoom at time t
    let dx = 0, dy = 0, z = 0;
    for (const b of this.bumps) { if (t < b.t0) continue; const f = Math.min(1, (t - b.t0) / (b.t1 - b.t0)); dx += b.dx * f; dy += b.dy * f; z += b.z * f; }
    return { dx, dy, z };
  }
  // where the camera sees a point of the table
  seen(p, t) { const v = this.view(t); return { x: W / 2 + (p.x - W / 2) * (1 + v.z) + v.dx, y: H / 2 + (p.y - H / 2) * (1 + v.z) + v.dy, k: 1 + v.z }; }
  // the scheduled player actions (deal after a take, put a wrong triple back), and end of the deck
  tick(t) {
    for (const p of this.pending.filter(p => p.at <= t)) {
      this.pending.splice(this.pending.indexOf(p), 1);
      if (p.kind === 'deal3') this.deal(3, t);
      if (p.kind === 'putback') p.labels.forEach(([l, k, r], i) => this.place(l, [k, r], t + i * 200));
    }
    this.cards = this.cards.filter(c => c.gone > t - 4000);
    const on = this.on(t);
    if (!this.pending.length && !this.deck.length && on.every(c => t > c.arrive) && !findSets(on.map(c => c.label)).length) {
      this.endedAt ||= t;
      if (t - this.endedAt > 3000) { this.endedAt = 0; this.newDeck(t); }
    } else this.endedAt = 0;
  }
  busy(t) { return this.pending.length > 0 || this.cards.some(c => c.born <= t + 50 && t < c.gone && (t < c.arrive + 60 || this.covered(c, t) || c.moves.some(m => t < m.t1 + 60))); }
  hit(x, y, t) {   // card under a point
    return this.on(t).reverse().find(c => {
      const p = this.pos(c, t), dx = x - p.x, dy = y - p.y, ca = Math.cos(-c.a), sa = Math.sin(-c.a);
      return Math.abs(dx * ca - dy * sa) < CW / 2 && Math.abs(dx * sa + dy * ca) < CH / 2;
    });
  }
}

// ---------------------------------------------------------------- simulated detector + reader
export function makePipeline(table, { now = () => performance.now(), sleep = ms => new Promise(r => setTimeout(r, ms)), rnd, lag = 70, detMs = 75, miss = 0.02 } = {}) {
  let frameT = 0;
  const detStats = { ms: detMs }, clsStats = { msPerCrop: 1.5, ms: 0 };
  async function detect(src, w, h, region) {
    frameT = now() - lag;   // what the camera saw
    const out = [];
    for (const c of table.cards) {
      if (!table.visible(c, frameT)) continue;
      const p = table.seen(table.pos(c, frameT), frameT);
      if (region && !(p.x > region[0] && p.x < region[0] + region[2] && p.y > region[1] && p.y < region[1] + region[3])) continue;
      if (rnd() < miss) continue;   // missed box
      out.push({ cx: p.x + gauss(rnd) * 1.3, cy: p.y + gauss(rnd) * 1.3, w: CW * p.k * (1 + gauss(rnd) * 0.01), h: CH * p.k * (1 + gauss(rnd) * 0.01), a: c.a + gauss(rnd) * 0.008, score: 0.9 });
    }
    const ms = detMs * U(rnd, 0.85, 1.15);
    await sleep(ms); detStats.ms = detStats.ms * 0.8 + ms * 0.2;
    return out;
  }
  async function classify(src, boxes) {
    const res = boxes.map(b => {
      let best = null, bd = 0.5 * CW;
      for (const c of table.cards) {
        if (!table.visible(c, frameT)) continue;
        const p = table.seen(table.pos(c, frameT), frameT), d = Math.hypot(p.x - b.cx, p.y - b.cy);
        if (d < bd) { bd = d; best = { c, moving: p.moving }; }
      }
      const lp = new Float64Array(12).fill(Math.log(0.02));
      if (!best) return { lp, readable: 0.05 };
      const at = [Math.floor(best.c.label / 27), Math.floor(best.c.label / 9) % 3, Math.floor(best.c.label / 3) % 3, best.c.label % 3];
      if (rnd() < 0.01) { const h = Math.floor(rnd() * 4); at[h] = (at[h] + 1 + Math.floor(rnd() * 2)) % 3; }   // rare misread
      for (let h = 0; h < 4; h++) lp[h * 3 + at[h]] = Math.log(0.96);
      return { lp, readable: best.moving ? 0.3 : 0.97 };
    });
    const ms = 1.5 * boxes.length;
    if (ms) await sleep(ms);
    clsStats.ms = ms; clsStats.msPerCrop = 1.5;
    return res;
  }
  return { detect, classify, detStats, clsStats, frameT: () => frameT };
}

// ---------------------------------------------------------------- auto-player
// Finds sets like a person: every set on the board has its own find time (easy patterns are found sooner,
// more cards = slower), the first one found wins the race; hints make the hinted set quicker. Then grabs it
// with a hand (cover, slide, lift). Sometimes points at a card, waves a hand over the table, shouts first,
// takes a wrong triple, gives up and deals 3 more. Writes the ground truth into `truth`.
export class AutoPlayer {
  constructor(table, { speed = 1, rnd, now, shout = () => {}, ref = learnState } = {}) {
    Object.assign(this, { table, speed, rnd, now, shout, ref });
    this.on = true; this.key = ''; this.queue = []; this.truth = []; this.reacted = -1; this.hintSeen = null; this.busyUntil = 0; this.cur = null;
  }
  medianFor(set, n) {   // seconds to find this particular set if it were alone
    const p = patternOf(set), nd = [...p].filter(ch => ch === 'D').length;
    return (5 + 5 * nd - (p[1] === 'S' ? 2.5 : 0)) * Math.sqrt(n / 12) / this.speed;
  }
  firstFind(sets, n, boost = null) {
    let best = null;
    for (const s of sets) {
      const m = this.medianFor(s, n) / (boost && setKey(boost.set) === setKey(s) ? boost.k : 1);
      const t = -Math.log(this.rnd() + 1e-12) * m / Math.LN2;
      if (!best || t < best.t) best = { t, set: s };
    }
    return best;
  }
  newBoard(t, cards) {
    const labels = cards.map(c => c.label), sets = findSets(labels), n = labels.length, rnd = this.rnd;
    const t0 = Math.max(...cards.map(c => c.arrive));
    this.queue = []; this.hintSeen = null;
    this.cur = { key: this.key, t0, n, sets, truthIdx: this.truth.length };
    this.truth.push({ key: this.key, t0: Math.round(t0), n, nSets: sets.length, events: [] });
    if (!sets.length) {
      const tn = 0.8 + Math.exp(Math.log(12 * Math.sqrt(n / 12) / this.speed) + 0.35 * gauss(rnd));
      this.queue.push({ at: t0 + tn * 1000, kind: 'deal' });
      return;
    }
    const f = this.firstFind(sets, n);
    const T = t0 + (0.8 + f.t) * 1000;
    const r = rnd();
    const kind = r < 0.04 ? 'wrong' : r < 0.16 ? 'voice' : r < 0.18 ? 'falsecall' : 'grab';
    this.queue.push({ at: T, kind, set: f.set, main: true });
    if (rnd() < 0.04) this.queue.push({ at: t0 + U(rnd, 5000, 10000), kind: 'giveup' });
    if (rnd() < 0.15) { const s = sets[Math.floor(rnd() * sets.length)]; this.queue.push({ at: t0 + U(rnd, 0.2, 0.7) * (T - t0), kind: 'point', label: s[Math.floor(rnd() * 3)] }); }
    if (rnd() < 0.2) this.queue.push({ at: t0 + U(rnd, 0.1, 0.9) * (T - t0), kind: 'hover' });
    if (rnd() < 0.08) this.queue.push({ at: t0 + U(rnd, 0.1, 0.9) * (T - t0), kind: 'bump' });
    this.queue.sort((a, b) => a.at - b.at);
  }
  log(ev) { if (this.cur) this.truth[this.cur.truthIdx].events.push({ ...ev, at: Math.round(ev.at), rel: +((ev.at - this.cur.t0) / 1000).toFixed(3) }); }
  tick(t) {
    if (!this.on || t < this.busyUntil) return;
    const R = this.ref(), table = this.table, rnd = this.rnd;
    // the app called (or "there was a set" / "no set"): react like a person
    if (R.state === 'called' && R.round?.revealed && this.reacted !== R.round.no) {
      this.reacted = R.round.no; this.queue = [];
      const set = R.round.revealed.set, at = t + U(rnd, 700, 1400), key = table.on(t).map(c => c.label).sort((a, b) => a - b).join('.');
      this.queue.push(set ? { at, kind: 'takeShown', set, tries: 0, round: R.round.no } : { at, kind: 'deal', key });
      this.log({ at: t, kind: 'heard', what: set ? 'set' : 'noset' });
    }
    if (table.busy(t) && !this.queue.length) return;
    const on = table.on(t);
    const key = on.map(c => c.label).sort((a, b) => a - b).join('.');
    if (!table.busy(t) && key !== this.key && R.state !== 'called') { this.key = key; if (on.length) this.newBoard(t, on); }
    // a hint: the hinted set gets quicker to find (memoryless: draw the remaining time again)
    const h = R.state === 'race' ? R.round?.hint : null;
    if (h && h !== this.hintSeen && this.cur?.sets.length) {
      this.hintSeen = h;
      const set = R.round.sets[h.setIndex];
      const main = this.queue.find(q => q.main);
      if (set && main) {
        const f = this.firstFind(this.cur.sets, this.cur.n, { set, k: [1, 2.5, 4, 6][h.level] || 2 });
        const at = t + (0.4 + f.t) * 1000;
        if (at < main.at) { main.at = at; main.set = f.set; this.queue.sort((a, b) => a.at - b.at); }
      }
      this.log({ at: t, kind: 'hint', level: h.level });
    }
    const q = this.queue[0];
    if (!q || t < q.at) return;
    this.queue.shift();
    if (q.key && q.key !== key) return;   // a reaction to a board that is gone
    if (q.round && !(R.state === 'called' && R.round?.no === q.round)) return;   // ... or to a call that is over
    const byLabel = l => on.find(c => c.label === l);
    switch (q.kind) {
      case 'grab': case 'wrong': case 'takeShown': {
        let cards = q.set.map(byLabel);
        if (cards.some(c => !c)) {   // not all on the table right now (e.g. a wrong triple still in hand): try again
          if (q.kind === 'takeShown' && q.tries++ < 15) this.queue.unshift({ ...q, at: t + 1000 });
          break;
        }
        if (q.kind === 'wrong') {   // two cards of the set and a wrong third
          const others = on.filter(c => !cards.includes(c) && !isSet(cards[0].label, cards[1].label, c.label));
          if (!others.length) break;
          cards = [cards[0], cards[1], others[Math.floor(rnd() * others.length)]];
        }
        const g = table.pick(cards, t, rnd);
        this.busyUntil = g.last + 300;
        this.log({ at: t, kind: q.kind, set: cards.map(c => c.label).sort((a, b) => a - b) });
        if (q.kind === 'wrong') this.queue.push({ at: g.last + 3200, kind: 'grab', set: q.set, main: true });   // finds the real one after
        else this.queue = [];
        break;
      }
      case 'voice':
        this.shout(); this.log({ at: t, kind: 'shout', set: q.set });
        this.queue.unshift({ at: t + U(rnd, 600, 1200), kind: 'grab', set: q.set, main: true });
        break;
      case 'falsecall':
        this.shout(); this.log({ at: t, kind: 'falsecall' });
        this.queue.unshift({ at: t + 9000, kind: 'grab', set: q.set, main: true });
        break;
      case 'deal': case 'giveup':
        table.deal(3, t); this.log({ at: t, kind: q.kind }); this.queue = q.kind === 'deal' ? [] : this.queue.filter(x => !x.main);
        this.busyUntil = t + 1000;
        break;
      case 'point': {
        const c = byLabel(q.label);
        if (c) { table.cover([c], t, U(rnd, 400, 900)); this.log({ at: t, kind: 'point', label: q.label }); }
        break;
      }
      case 'bump': table.bump(t); this.log({ at: t, kind: 'bump' }); break;
      case 'hover': {   // a hand over 2-4 neighbouring cards
        const c0 = on[Math.floor(rnd() * on.length)];
        if (!c0) break;
        const near = on.filter(c => Math.hypot(c.x - c0.x, c.y - c0.y) < 1.3 * PY).slice(0, 2 + Math.floor(rnd() * 3));
        table.cover(near, t, U(rnd, 300, 800)); this.log({ at: t, kind: 'hover', n: near.length });
        break;
      }
    }
  }
}

// ---------------------------------------------------------------- browser: rendering, input, pipeline
const SEED = +P.get('seed') || 1;
const rnd = rng32(SEED);
export const table = new Table(rng32(SEED * 7 + 1));
const pipe = makePipeline(table, { rnd, lag: +(P.get('lag') ?? 70), detMs: +(P.get('det') ?? 75) });
export const pipeline = {
  modelsReady: Promise.resolve({}), backendText: () => 'simulator',
  detect: pipe.detect, classify: pipe.classify, detStats: pipe.detStats, clsStats: pipe.clsStats,
};
// through learn.js, which subscribes the referee to mic events when it loads mic.js
const shout = () => { getMic().then(m => m.fakeShout()).catch(e => console.error(e)); };
export const auto = new AutoPlayer(table, { speed: +P.get('auto') || 1, rnd: rng32(SEED * 13 + 5), now: () => performance.now(), shout });
auto.on = P.has('auto');

let canvas = null, ctx = null, bg = null;
const imgs = [];
export function frame() {
  const t = performance.now();
  table.tick(t); auto.tick(t);
  if (!canvas) return null;
  ctx.setTransform(RES, 0, 0, RES, 0, 0);
  ctx.drawImage(bg, 0, 0, W, H);
  const hands = [];
  for (const c of table.cards) {
    if (!(c.born <= t && t < c.gone)) continue;
    const p = table.seen(table.pos(c, t), t);
    ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(c.a); ctx.scale(p.k, p.k);
    ctx.fillStyle = '#00000055'; ctx.fillRect(-CW / 2 + 2, -CH / 2 + 4, CW, CH);   // cheap shadow (blur is slow headless)
    const im = imgs[c.label];
    if (im) ctx.drawImage(im, -CW / 2, -CH / 2, CW, CH);
    else { ctx.fillStyle = '#fdfdfb'; ctx.fillRect(-CW / 2, -CH / 2, CW, CH); }
    ctx.restore();
    if (table.covered(c, t)) hands.push(p);
  }
  for (const p of hands) drawHand(p);
  return canvas;
}
function drawHand(p) {
  ctx.save();
  ctx.fillStyle = '#d9a27ee8'; ctx.strokeStyle = '#a8704c'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(p.x - 45, H + 10); ctx.lineTo(p.x - 38, p.y + 40); ctx.lineTo(p.x + 42, p.y + 40); ctx.lineTo(p.x + 60, H + 10); ctx.closePath(); ctx.fill();
  ctx.beginPath(); ctx.ellipse(p.x, p.y + 10, 70, 82, 0.15, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  ctx.restore();
}

export function setup({ stage, bar }) {
  // the picture only (detection works on table coordinates): a smaller backing store keeps headless runs fast
  canvas = document.createElement('canvas'); canvas.id = 'simCanvas'; canvas.width = W * RES; canvas.height = H * RES;
  Object.assign(canvas.style, { position: 'absolute', inset: '0', width: '100%', height: '100%', objectFit: 'contain', cursor: 'pointer' });
  stage.insertBefore(canvas, document.getElementById('overlay'));
  ctx = canvas.getContext('2d');
  bg = document.createElement('canvas'); bg.width = W; bg.height = H;
  const b = bg.getContext('2d'), gr = b.createRadialGradient(W / 2, H / 2, 100, W / 2, H / 2, W * 0.75);
  gr.addColorStop(0, '#1f5a3c'); gr.addColorStop(1, '#0f2f20'); b.fillStyle = gr; b.fillRect(0, 0, W, H);
  // rasterize each card once (drawing an SVG image every frame is slow)
  for (let l = 0; l < 81; l++) {
    const im = new Image();
    im.onload = () => { const cv = document.createElement('canvas'); cv.width = CW; cv.height = CH; cv.getContext('2d').drawImage(im, 0, 0, CW, CH); imgs[l] = cv; };
    im.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(cardSVG(l, { w: CW, title: false }));
  }
  canvas.addEventListener('click', e => {
    const r = canvas.getBoundingClientRect(), s = Math.min(r.width / W, r.height / H);
    const x = (e.clientX - r.left - (r.width - W * s) / 2) / s, y = (e.clientY - r.top - (r.height - H * s) / 2) / s;
    const c = table.hit(x, y, performance.now());
    if (c) touch(c);
  });
  bar.innerHTML = '';
  const sb = document.createElement('div'); sb.id = 'simBar';
  const btn = (txt, f, title) => { const e = document.createElement('button'); e.textContent = txt; e.title = title; e.onclick = f; sb.appendChild(e); return e; };
  btn('Deal 3', deal3, 'D: deal 3 more cards');
  btn('“SET!”', shout, 'S: pretend you shouted SET!');
  const ab = btn('Auto', () => { auto.on = !auto.on; ab.classList.toggle('on', auto.on); }, 'A: auto-player on/off');
  ab.classList.toggle('on', auto.on);
  btn('New deck', () => table.newDeck(performance.now()), 'N: shuffle a new deck');
  bar.appendChild(sb);
  window.addEventListener('keydown', e => {
    if (e.target.closest?.('input,select,textarea')) return;
    const k = e.key.toLowerCase();
    if (k === 'd') deal3(); else if (k === 's') shout(); else if (k === 'a') ab.click();
    else if (k === 'n') table.newDeck(performance.now()); else if (k === 'h') hover();
  });
}

// manual play: click = touch (slides toward you), click again = put back, third touched card = take the three
const selected = [];
function touch(c) {
  const t = performance.now();
  if (c.sel) { c.sel = false; selected.splice(selected.indexOf(c), 1); table.slide(c, t, 250, 0, -0.3 * CH); return; }
  c.sel = true; selected.push(c); table.slide(c, t, 250, 0, 0.3 * CH);
  if (selected.length === 3) {
    const cards = selected.splice(0);
    cards.forEach((x, i) => { x.sel = false; x.covers.push([t + 250 + i * 120, t + 400 + i * 120]); x.gone = t + 400 + i * 120; });
    const last = t + 400 + 240;
    if (isSet(...cards.map(x => x.label))) { if (table.on(last + 1).length < 12) table.pending.push({ at: last + 1000, kind: 'deal3' }); }
    else table.pending.push({ at: last + 2500, kind: 'putback', labels: cards.map(x => [x.label, x.k, x.r]) });
  }
}
function deal3() { table.deal(3, performance.now()); }
function hover() {
  const t = performance.now(), on = table.on(t), c0 = on[Math.floor(rnd() * on.length)];
  if (c0) table.cover(on.filter(c => Math.hypot(c.x - c0.x, c.y - c0.y) < 1.3 * PY).slice(0, 3), t, 900);
}

if (globalThis.window) window.__sim = {
  table, auto, pipe, TS, W, H, deal3, shout, hover,
  touch: label => { const c = table.on(performance.now()).find(c => c.label === label); if (c) touch(c); return !!c; },
  pick: labels => { const t = performance.now(), on = table.on(t), cs = labels.map(l => on.find(c => c.label === l)); if (cs.some(c => !c)) return false; table.pick(cs, t); return true; },
  cover: (labels, ms) => { const t = performance.now(), on = table.on(t); table.cover(on.filter(c => labels.includes(c.label)), t, ms); },
  onTable: () => table.on(performance.now()).map(c => c.label),
  truth: () => auto.truth,
};
