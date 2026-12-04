// Progress screen (learn mode): a full-screen overlay showing what the player model has learned,
// rendered from skill.summary(): score vs the target, speed and its trend, the 15 kinds of sets
// fastest → slowest, what helps (same color…), coaching, and the sets the app found first.
// Creates its own DOM + CSS on first open. Every summary field is optional: a missing or odd field
// drops that part, never the screen. Charts are plain SVG / CSS, drawn at the real pixel width.

import { summary, exportJSON, importJSON, resetSkill, getTarget } from './skill.js';
import { ATTRS, VALUES, PATTERNS, patternWords, attrsOf, labelOf } from './setinfo.js';
import { cardsSVG } from './cardart.js';

const EARLY = 12;        // fewer rounds than this: a friendly explanation instead of (empty) charts
const MISSED_SHOWN = 6;  // missed sets shown before "show all"
const NB = '\u00a0';   // no-break space: "7.4 s", "48 %"

// ---------- formatting ----------
const num = x => (typeof x === 'number' && Number.isFinite(x) ? x : null);
const arr = x => (Array.isArray(x) ? x : []);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const f1 = x => (num(x) == null ? '–' : x.toFixed(1));
const sec = x => `${f1(x)}${NB}s`;
const pct = x => (num(x) == null ? '–' : `${Math.round(x * 100)}${NB}%`);
const cap = s => (s ? s[0].toUpperCase() + s.slice(1) : '');
const okPat = p => typeof p === 'string' && /^[SD]{4}$/.test(p) && p !== 'SSSS';
const list = a => (a.length < 2 ? a[0] || '' : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
// time ratio > 1 → "30 % longer" / "2.1× as long";  speed-up > 1 → "1.9× faster"
const longer = r => (r < 1.95 ? `${Math.round((r - 1) * 100)}${NB}% longer` : `${r.toFixed(1)}×${NB}as long`);
const faster = r => (r < 1.1 ? `${Math.round((1 - 1 / r) * 100)}${NB}% quicker` : `${r.toFixed(1)}×${NB}faster`);
const valueName = (attr, v) => (attr === 'number' ? `${v}-symbol` : v);
const GROUP = {   // "say, the reds" — matches the shared value of the example set drawn next to it
  number: v => `the cards with ${['one symbol', 'two symbols', 'three symbols'][v]}`,
  color: v => `the ${VALUES.color[v]}s`, shape: v => `the ${VALUES.shape[v]}s`, fill: v => `the ${VALUES.fill[v]} cards`,
};
const INK = { red: '#e0242f', green: '#13a14b', purple: '#8a4fd6' };   // purple a bit lighter than cardart: readable on black

function ago(t) {
  const d = (Date.now() - t) / 1000;
  if (!(d >= 0)) return '';
  if (d < 90) return 'just now';
  if (d < 3600) return `${Math.round(d / 60)}${NB}min ago`;
  if (d < 86400) return `${Math.round(d / 3600)}${NB}h ago`;
  if (d < 2 * 86400) return 'yesterday';
  return new Date(t).toLocaleDateString('en', { month: 'short', day: 'numeric' });
}
function dayName(day) {
  const m = /^(\d{4})-(\d\d)-(\d\d)$/.exec(day || '');
  if (!m) return '';
  const d = new Date(+m[1], m[2] - 1, +m[3]), today = new Date(); today.setHours(0, 0, 0, 0);
  const diff = Math.round((today - d) / 864e5);
  return diff === 0 ? 'today' : diff === 1 ? 'yesterday' : d.toLocaleDateString('en', { month: 'short', day: 'numeric' });
}

// ---------- example sets ----------
function rng(seed) {   // mulberry32: deterministic examples, so a re-render shows the same cards
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// a random valid set with pattern p ('SDDS'…), as 3 labels; null for an invalid pattern
export function exampleSet(p, seed = Math.random() * 2 ** 31) {
  if (!okPat(p)) return null;
  const r = rng(seed | 0), cards = [[], [], []];
  for (let i = 0; i < 4; i++) {
    if (p[i] === 'S') { const v = Math.floor(r() * 3); for (const c of cards) c.push(v); continue; }
    const perm = [0, 1, 2];
    for (let j = 2; j > 0; j--) { const k = Math.floor(r() * (j + 1)); [perm[j], perm[k]] = [perm[k], perm[j]]; }
    cards.forEach((c, k) => c.push(perm[k]));
  }
  return cards.map(labelOf);
}
const variant = {};   // pattern → how often "another example" was tapped
const exampleOf = p => exampleSet(p, PATTERNS.indexOf(p) * 7919 + (variant[p] || 0) * 104729 + 17);

// N C S F chips: filled = same on all three cards, outlined = all different
// (always shown next to the words, so hidden from screen readers)
function chips(p) {
  if (!okPat(p)) return '';
  return '<span class="pg-chips" aria-hidden="true">' + ATTRS.map((a, i) =>
    `<i class="${p[i] === 'S' ? 's' : 'd'}" title="${a}: ${p[i] === 'S' ? 'same' : 'all different'}">${'NCSF'[i]}</i>`).join('') + '</span>';
}
const LEGEND = '<span><span class="pg-chips"><i class="s">C</i></span> same on all three cards</span>' +
  '<span><span class="pg-chips"><i class="d">N</i></span> all different</span><span>N C S F: number, color, shape, fill</span>';

function describe(p) {
  const same = ATTRS.filter((_, i) => p[i] === 'S'), diff = ATTRS.filter((_, i) => p[i] === 'D');
  if (!same.length) return 'Every attribute is different on the three cards.';
  return `Same ${list(same)} on all three cards; ${list(diff)} all different.`;
}
function tip(p, ex) {
  const same = ATTRS.filter((_, i) => p[i] === 'S'), diff = ATTRS.filter((_, i) => p[i] === 'D');
  if (!same.length) return 'Pick any two cards that differ in everything — that fixes the third card. Then check whether it is on the table.';
  const a = same[0], v = ex ? attrsOf(ex[0])[ATTRS.indexOf(a)] : 0, rest = same.slice(1);
  return `Take one ${a} at a time (say, ${GROUP[a](v)}) and look in that group for three cards that ` +
    `${rest.length ? `also share their ${list(rest)} and ` : ''}differ in ${list(diff)}.`;
}

// ---------- DOM ----------
let root, scroller, body, isOpen = false, pushed = false, lastFocus = null, flash = '', charts = {}, rafId = 0;
const expanded = new Set();
let showAllMissed = false, lastRenderMs = 0, current = {};
export const progressRenderMs = () => lastRenderMs;   // for tests

const CSS = `
#progress{--pf:var(--fg,#f2f2f2);--pd:var(--dim,#9a9a9a);--pa:var(--accent,#ffd400);--pl:var(--line,#ffffff24);
  --card:#111;--slow:#8fb2dc;--mute:#6b6b6b;--grid:#ffffff14;--band:#ffffff2b;
  position:fixed;inset:0;z-index:50;display:none;flex-direction:column;background:#000;color:var(--pf);
  font:15px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-text-size-adjust:100%;text-align:left}
#progress.open{display:flex;animation:pg-in .14s ease-out}
@keyframes pg-in{from{opacity:0}}
@media (prefers-reduced-motion:reduce){#progress.open{animation:none}}
#progress *{box-sizing:border-box}
#progress:focus{outline:none}
#progress button{font:inherit;color:var(--pf);background:#1b1b1b;border:1px solid var(--pl);border-radius:999px;
  padding:7px 14px;min-height:38px;cursor:pointer;transform:none}
#progress button:focus-visible{outline:2px solid var(--pa);outline-offset:2px}
#progress .pg-top{display:flex;align-items:center;gap:12px;border-bottom:1px solid var(--pl);
  padding:calc(env(safe-area-inset-top) + 8px) calc(env(safe-area-inset-right) + 16px) 8px calc(env(safe-area-inset-left) + 16px)}
#progress .pg-top h2{margin:0;font-size:18px;font-weight:700;flex:1}
#progress .pg-top .pg-close{font-weight:600}
#progress .pg-scroll{flex:1;min-height:0;overflow-y:auto;overflow-x:hidden;overscroll-behavior:contain;-webkit-overflow-scrolling:touch}
#progress .pg-body{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:12px;
  padding:12px calc(env(safe-area-inset-right) + 12px) calc(env(safe-area-inset-bottom) + 28px) calc(env(safe-area-inset-left) + 12px)}
#progress .pg-col{display:contents}
@media (min-width:720px){
  #progress .pg-body{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start;gap:14px}
  #progress .pg-col{display:flex;flex-direction:column;gap:14px;min-width:0}
}
#progress section{background:var(--card);border:1px solid var(--pl);border-radius:16px;padding:14px 14px 16px;min-width:0;
  content-visibility:auto;contain-intrinsic-size:auto 420px}
#progress .pg-flash{order:0;grid-column:1/-1;border-radius:12px;padding:10px 14px;background:#ffd40014;border:1px solid #ffd40055;color:var(--pa);font-size:14px}
#progress h3{margin:0 0 2px;font-size:16px;font-weight:700}
#progress p{margin:8px 0 0}
#progress .dim{color:var(--pd)}
#progress .sub{color:var(--pd);font-size:13px;margin-top:2px}
#progress b{font-weight:600}

#progress .pg-big{font-size:30px;font-weight:700;letter-spacing:.3px;font-variant-numeric:tabular-nums;line-height:1.15}
#progress .pg-big .dash{color:var(--pd);font-weight:400;margin:0 2px}
#progress .pg-split{position:relative;display:flex;height:12px;margin:16px 0 4px;gap:2px}
#progress .pg-split span{display:block;height:100%}
#progress .pg-split .you{background:var(--pa);border-radius:4px 0 0 4px}
#progress .pg-split .app{background:#5d5d5d;border-radius:0 4px 4px 0}
#progress .pg-split .tgt{position:absolute;top:-5px;bottom:-5px;width:2px;margin-left:-1px;background:var(--pf);border-radius:1px}
#progress .pg-splitlab{display:flex;justify-content:space-between;font-size:13px;color:var(--pd);font-variant-numeric:tabular-nums}

#progress .pg-rating{display:flex;align-items:baseline;gap:12px;margin-top:6px}
#progress .pg-rating .pg-big{color:var(--pa)}
#progress .pg-chart{width:100%;margin-top:10px;min-height:150px}
#progress .pg-chart svg{display:block;overflow:visible}
#progress .pg-chart text{font:12px system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;fill:var(--pd);font-variant-numeric:tabular-nums}

#progress .pg-chips{display:inline-flex;gap:2px;vertical-align:middle;flex:0 0 auto}
#progress .pg-chips i{font-style:normal;font-size:12px;font-weight:700;width:15px;height:19px;line-height:17px;text-align:center;
  border-radius:4px;border:1px solid #5c5c5c;color:#a6a6a6}
#progress .pg-chips i.s{background:#e9e9e9;border-color:#e9e9e9;color:#000}
#progress .pg-legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;color:var(--pd);margin:10px 0 0;align-items:center}
#progress .pg-legend>span{display:inline-flex;gap:6px;align-items:center}
#progress .pg-legend .swb{display:inline-block;width:20px;height:12px;border-radius:3px;background:var(--band);position:relative}
#progress .pg-legend .swb:after{content:"";position:absolute;left:0;width:12px;top:3px;bottom:3px;background:var(--pa);border-radius:0 3px 3px 0}

#progress .pg-axis,#progress .pg-prow{display:grid;grid-template-columns:66px minmax(0,1fr) 60px;column-gap:10px}
#progress .pg-axis{font-size:12px;color:var(--pd);margin:10px 0 2px;padding:0 6px;font-variant-numeric:tabular-nums}
#progress .pg-ticks{position:relative;height:16px;grid-column:1/3}
#progress .pg-ticks span{position:absolute;transform:translateX(-50%);white-space:nowrap}
#progress .pg-ticks span:first-child{transform:none}
#progress .pg-pat{border-top:1px solid #ffffff0d}
#progress .pg-prow{width:100%;background:none;border:0;border-radius:10px;padding:8px 6px;min-height:0;text-align:left;
  row-gap:6px;align-items:center;grid-template-areas:"c w v" "t t n"}
#progress .pg-prow:hover{background:#ffffff08}
#progress .pg-prow .pg-chips{grid-area:c}
#progress .pg-pw{grid-area:w;font-size:14px;min-width:0}
@media (max-width:420px){#progress .pg-pw{font-size:13px}}
#progress .pg-pw em{display:block;font-style:normal;font-size:12px;color:var(--pd)}
#progress .pg-pn{grid-area:n;font-size:12px;color:var(--pd);text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
#progress .pg-pv{grid-area:v;font-size:14px;font-weight:600;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
#progress .pg-track{grid-area:t;position:relative;height:14px;
  background:linear-gradient(90deg,var(--grid) 1px,transparent 1px) 0 0/var(--tk,20%) 100% repeat-x}
#progress .pg-band{position:absolute;top:0;bottom:0;background:var(--band);border-radius:3px}
#progress .pg-bar{position:absolute;left:0;top:3px;bottom:3px;background:var(--pa);border-radius:0 4px 4px 0}
#progress .unsure .pg-band{background:#ffffff17}
#progress .unsure .pg-bar{background:none;border:1.5px dashed #8a8a8a;border-left:0}
#progress .unsure .pg-pv{color:var(--pd);font-weight:500}
#progress .pg-more{display:none;padding:4px 6px 14px}
#progress .open .pg-more{display:flex;gap:14px;align-items:flex-start}
#progress .pg-ex{display:flex;gap:6px;flex:0 0 auto;background:none;border:0;padding:0;min-height:0;border-radius:6px}
#progress .pg-ex svg,#progress .pg-cards svg{display:block;flex:0 0 auto}
#progress .pg-more .txt{font-size:13px;color:#cfcfcf;min-width:0}
#progress .pg-more .txt p{margin:0 0 6px}
#progress .pg-link{background:none !important;border:0 !important;padding:0 !important;min-height:0 !important;color:var(--pa) !important;
  font-size:13px !important;text-decoration:underline;text-underline-offset:3px}

#progress .pg-ehead{display:flex;justify-content:space-between;font-size:12px;color:var(--pd);margin:12px 0 0}
#progress .pg-eff{margin-top:10px}
#progress .pg-eff .t{font-size:14px}
#progress .pg-etrack{position:relative;height:14px;margin-top:5px;
  background:linear-gradient(var(--pd),var(--pd)) 50% 0/1px 100% no-repeat,linear-gradient(90deg,transparent 1px,var(--grid) 1px,var(--grid) 2px,transparent 2px) 0 50%/100% 1px no-repeat}
#progress .pg-etrack .band{position:absolute;top:0;bottom:0;border-radius:3px;background:var(--band)}
#progress .pg-etrack .bar{position:absolute;top:3px;bottom:3px;background:var(--mute)}
#progress .pg-etrack .bar.fast{background:var(--pa)}
#progress .pg-etrack .bar.slow{background:var(--slow)}
#progress .pg-etrack .bar.r{border-radius:0 4px 4px 0}
#progress .pg-etrack .bar.l{border-radius:4px 0 0 4px}
#progress .pg-vgroup{margin-top:14px}
#progress .pg-vrow{display:grid;grid-template-columns:92px minmax(0,1fr);column-gap:10px;align-items:center;margin-top:4px;font-size:13px}
#progress .pg-vhead{font-size:12px;color:var(--pd);margin-top:10px}
#progress .pg-vrow .lab{display:flex;align-items:center;gap:6px;white-space:nowrap}
#progress .pg-vrow .sw{width:10px;height:10px;border-radius:50%;flex:0 0 auto}
#progress .pg-etrack .dot{position:absolute;top:50%;width:12px;height:12px;margin:-6px 0 0 -6px;border-radius:50%;
  background:var(--mute);box-shadow:0 0 0 2px var(--card)}
#progress .pg-etrack .dot.fast{background:var(--pa)}
#progress .pg-etrack .dot.slow{background:var(--slow)}
#progress .pg-line{margin-top:12px;padding-top:10px;border-top:1px solid #ffffff12;font-size:14px}

#progress .pg-weak{display:flex;gap:12px;margin-top:14px;align-items:flex-start}
#progress .pg-weak .pg-cards{display:flex;gap:4px;flex:0 0 auto}
#progress .pg-tip{font-size:13px;color:#cfcfcf;margin-top:4px}

#progress .pg-misses{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:4px 16px;margin-top:6px}
#progress .pg-miss{display:flex;gap:12px;align-items:center;padding:10px 0;border-top:1px solid #ffffff0d;min-width:0}
#progress .pg-miss .pg-cards{display:flex;gap:4px;flex:0 0 auto}
#progress .h{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#progress .pg-miss .h{font-size:14px}
#progress .pg-miss .m{font-size:13px;color:var(--pd);margin-top:3px}
#progress .pg-other{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:center;margin-top:5px;font-size:12px;color:var(--pd)}
#progress .pg-other span{display:inline-flex;gap:2px}

#progress .pg-btns{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
#progress .pg-btns .warn{color:#ff8a80}
#progress .pg-confirm{margin-top:12px;padding:12px;border:1px solid #ff8a8055;border-radius:12px;background:#ff8a800d;font-size:14px}
#progress .pg-confirm .pg-btns{margin-top:10px}
#progress .pg-confirm .danger{background:#c62f2f;border-color:#c62f2f;color:#fff;font-weight:600}
#progress .pg-msg{margin-top:10px;font-size:14px;color:var(--pa);min-height:1px}
#progress .pg-msg:empty{display:none}
#progress .pg-model{font-size:12px;margin-top:12px}

#progress .pg-meter{height:10px;border-radius:5px;background:#2a2a2a;margin:14px 0 6px;overflow:hidden}
#progress .pg-meter span{display:block;height:100%;background:var(--pa);border-radius:5px}
#progress ul{margin:8px 0 0;padding-left:20px}
#progress li{margin:3px 0}
#progress .pg-kex{display:grid;gap:10px;margin-top:12px}
#progress .pg-kind{display:flex;gap:12px;align-items:center}
#progress .pg-kind .pg-cards{display:flex;gap:4px}
`;

function ensureDom() {
  if (root) return;
  const st = document.createElement('style');
  st.id = 'progress-css'; st.textContent = CSS;
  document.head.appendChild(st);
  root = document.createElement('div');
  root.id = 'progress';
  root.tabIndex = -1;
  root.setAttribute('role', 'dialog'); root.setAttribute('aria-modal', 'true'); root.setAttribute('aria-labelledby', 'pg-title');
  root.innerHTML = `<div class="pg-top"><h2 id="pg-title">Your progress</h2><button class="pg-close" data-act="close">Done</button></div>
    <div class="pg-scroll"><div class="pg-body"></div></div>
    <input type="file" accept="application/json,.json" hidden class="pg-file">`;
  document.body.appendChild(root);
  scroller = root.querySelector('.pg-scroll'); body = root.querySelector('.pg-body');
  root.addEventListener('click', onClick);
  root.querySelector('.pg-file').addEventListener('change', onImport);
}

export function openProgress() {
  ensureDom();
  if (!isOpen) {
    isOpen = true; lastFocus = document.activeElement;
    root.classList.add('open');
    document.addEventListener('keydown', onKey);
    addEventListener('resize', onResize);
    addEventListener('popstate', onPop);
    // back gesture / Android back button closes the screen instead of leaving the app
    try { history.pushState({ ...(history.state || {}), progress: 1 }, ''); pushed = true; } catch { pushed = false; }
    expanded.clear(); showAllMissed = false;
  }
  render();
  scroller.scrollTop = 0;
  root.focus({ preventScroll: true });
}

export function closeProgress() {
  if (!isOpen) return;
  isOpen = false;
  root.classList.remove('open');
  document.removeEventListener('keydown', onKey);
  removeEventListener('resize', onResize);
  removeEventListener('popstate', onPop);
  cancelAnimationFrame(rafId);
  if (pushed) { pushed = false; history.back(); }
  if (lastFocus && document.contains(lastFocus)) try { lastFocus.focus({ preventScroll: true }); } catch {}
}

function onPop() { pushed = false; closeProgress(); }
function onKey(e) { if (e.key === 'Escape') { e.preventDefault(); closeProgress(); } }
function onResize() { cancelAnimationFrame(rafId); rafId = requestAnimationFrame(drawCharts); }

function render() {
  const t0 = performance.now();
  let s;
  try { s = summary(); } catch (e) { console.warn('progress: summary() failed', e); }
  if (!s || typeof s !== 'object') s = {};
  current = s; charts = {};
  body.innerHTML = build(s);
  drawCharts();
  lastRenderMs = performance.now() - t0;
}

// one card per part; a part that throws is left out (logged), the rest still shows
function safe(fn, s) {
  try { return fn(s) || ''; } catch (e) { console.warn('progress: part failed', fn.name, e); return ''; }
}

function build(s) {
  const rounds = num(s.rounds) ?? 0, early = rounds < EARLY;
  // [order on a phone, column on wide screens, part]
  const parts = early
    ? [[1, 0, scoreCard], [2, 0, welcomeCard], [3, 1, kindsCard], [4, 1, missedCard], [5, 0, dataCard]]
    : [[1, 0, scoreCard], [2, 0, speedCard], [3, 0, coachCard], [4, 1, patternsCard], [5, 0, helpsCard], [6, 1, missedCard], [7, 0, dataCard]];
  const cols = ['', ''];
  for (const [order, col, fn] of parts) {
    const h = safe(fn, s);
    if (h) cols[col] += `<section class="pg-${fn.name.replace('Card', '')}" style="order:${order}">${h}</section>`;
  }
  const msg = flash; flash = '';   // result of an import / reset, shown on top (the whole screen changed)
  return (msg ? `<div class="pg-flash" role="status">${esc(msg)}</div>` : '') + `<div class="pg-col">${cols[0]}</div><div class="pg-col">${cols[1]}</div>`;
}

// ---------- parts ----------
function scoreCard(s) {
  const se = s.session && typeof s.session === 'object' ? s.session : {};
  const rounds = num(s.rounds) ?? 0, you = num(s.you) ?? 0, app = num(s.app) ?? 0;
  let target = num(s.target);
  if (target == null) try { target = num(getTarget()); } catch {}
  const sr = num(se.rounds) ?? 0, sy = num(se.you) ?? 0, sa = num(se.app) ?? 0;
  let h = '';
  if (sr > 0) {
    const st = num(se.startedAt), hints = num(se.hints);
    const since = st ? ` since ${new Date(st).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}` : '';
    h += `<div class="sub">This session${since}</div><div class="pg-big">You ${sy} <span class="dash">–</span> ${sa} App</div>`;
    h += `<div class="sub">${sr} round${sr === 1 ? '' : 's'}${hints ? ` · ${hints} hint${hints === 1 ? '' : 's'}` : ''}</div>`;
  } else if (rounds > 0) {
    h += `<div class="sub">All time</div><div class="pg-big">You ${you} <span class="dash">–</span> ${app} App</div><div class="sub">No rounds yet this session.</div>`;
  } else return '';   // a new player: the welcome card says it all
  if (rounds > 0) {
    let rate = num(s.appRate);
    if (rate == null && you + app > 0) rate = app / (you + app);
    if (rate != null) {
      rate = clamp(rate, 0, 1);
      const recent = num(s.appRateRecent);
      h += `<div class="pg-split" role="img" aria-label="you won ${pct(1 - rate)}, the app ${pct(rate)}${target != null ? `, target ${pct(target)}` : ''}">` +
        (rate < 1 ? `<span class="you" style="flex:${1 - rate}"></span>` : '') + (rate > 0 ? `<span class="app" style="flex:${rate}"></span>` : '') +
        (target != null ? `<span class="tgt" style="left:${(1 - target) * 100}%" title="target"></span>` : '') + '</div>';
      h += `<div class="pg-splitlab"><span>You ${you}</span><span>${rounds} rounds</span><span>App ${app}</span></div>`;
      h += `<p>The app won <b>${pct(rate)}</b>${target != null ? ` — target ${pct(target)}` : ''}` +
        `${recent != null && Math.abs(recent - rate) >= 0.02 ? ` <span class="dim">(lately ${pct(recent)})</span>` : ''}.</p>`;
      h += `<p class="sub">The white line is the target. The app adjusts its speed to stay near it, so as you get faster, so does the app.</p>`;
    }
  }
  return h;
}

function speedCard(s) {
  const r = s.rating && typeof s.rating === 'object' ? s.rating : {};
  const hist = arr(s.ratingHistory).filter(d => d && num(d.median) != null && d.median > 0);
  if (num(r.median) == null && !hist.length) return '';
  let h = '<h3>Your speed</h3>';
  if (num(r.median) != null) {
    h += `<div class="pg-rating"><span class="pg-big">${sec(r.median)}</span><span>to find a set on a typical 12-card board` +
      (num(r.lo) != null && num(r.hi) != null ? `<br><span class="dim">likely between ${f1(r.lo)} and ${f1(r.hi)}${NB}s</span>` : '') + '</span></div>';
  }
  if (hist.length >= 2) {
    const a = hist[0], b = hist[hist.length - 1], d = a.median - b.median, when = dayName(a.day);
    const on = when ? (when === 'yesterday' ? ' yesterday' : ` on ${when}`) : ' at the start';
    h += `<p>${d >= 0.3 ? `<b>${f1(d)}${NB}s faster</b> than${on}.` : d <= -0.3 ? `${f1(-d)}${NB}s slower than${on} — the model follows your form of the day.` : `About as fast as${on}.`}</p>`;
    charts.trend = { hist, rating: r };
    h += `<div class="pg-chart" data-chart="trend" role="img" aria-label="speed per day: ${esc(hist.map(x => `${x.day} ${f1(x.median)} s`).join(', '))}"></div>`;
    h += `<div class="sub">Higher on the chart = faster (less time). One point per day you played.</div>`;
  } else {
    h += `<p class="sub">A trend line shows up once you have played on two different days.</p>`;
  }
  return h;
}

function coachCard(s) {
  const weak = arr(s.weakest).filter(w => w && okPat(w.pattern)).slice(0, 3);
  const hs = s.hints && typeof s.hints === 'object' ? s.hints : {};
  const hr = num(hs.rounds) ?? 0, hsol = num(hs.solvedAfter);
  if (!weak.length && !hr) return '';
  let h = '<h3>Practice next</h3>';
  if (weak.length) h += `<div class="sub">The kinds of sets that cost you the most.</div>`;
  for (const w of weak) {
    const ex = exampleOf(w.pattern);
    h += `<div class="pg-weak"><div class="pg-cards">${ex ? cardsSVG(ex, { w: 30 }) : ''}</div><div>` +
      `<div class="h">${chips(w.pattern)}<b>${esc(cap(w.words || patternWords(w.pattern)))}</b></div>` +
      (w.reason ? `<div class="sub">${esc(cap(String(w.reason)))}</div>` : '') +
      `<div class="pg-tip">${esc(tip(w.pattern, ex))}</div></div></div>`;
  }
  h += `<p class="pg-line">` + (hr
    ? `Hints: you got one in ${hr} round${hr === 1 ? '' : 's'}${hsol != null ? ` and found the set after it in <b>${hsol}</b>${hr ? ` (${pct(hsol / hr)})` : ''}` : ''}.`
    : 'No hints so far. The app gives one when it is in no hurry, mostly for kinds of sets you find hard.') + '</p>';
  return h;
}

function patternsCard(s) {
  const pats = arr(s.patterns).filter(p => p && okPat(p.pattern));
  if (!pats.length) return '';
  pats.sort((a, b) => (num(a.median) ?? 1e9) - (num(b.median) ?? 1e9));
  const meds = pats.map(p => num(p.median)).filter(x => x != null && x > 0);
  const maxMed = meds.length ? Math.max(...meds) : 10;
  const his = pats.map(p => num(p.hi) ?? num(p.median)).filter(x => x != null && x > 0);
  let top = Math.min(his.length ? Math.max(...his) : maxMed, maxMed * 1.5);   // a wild interval can't squash all bars
  const step = [1, 2, 2.5, 5, 10, 20, 30, 60].find(st => top / st <= 5) || 120;
  top = Math.max(step, Math.ceil(top / step - 0.02) * step);
  const X = v => clamp(v / top * 100, 0, 100);
  let ticks = '';
  for (let v = 0; v <= top + 1e-9; v += step) ticks += `<span style="left:${X(v)}%">${v}${v + step > top + 1e-9 ? `${NB}s` : ''}</span>`;
  const unsure = pats.filter(p => p.confident === false).length;
  let h = `<h3>Kinds of sets</h3><div class="sub">Fastest first. The time is how long you would take if it were the only set on 12 cards. Tap a row for an example.</div>`;
  h += `<div class="pg-legend">${LEGEND}</div><div class="pg-legend"><span>✓ you found it · ✗ the app found it first</span>` +
    `<span><i class="swb"></i> typical time and likely range</span></div>`;
  h += `<div class="pg-axis"><div class="pg-ticks">${ticks}</div></div>`;
  for (const p of pats) {
    const med = num(p.median), lo = num(p.lo), hi = num(p.hi), open = expanded.has(p.pattern);
    const found = num(p.found), missed = num(p.missed), sure = p.confident !== false;
    const words = p.words || patternWords(p.pattern);
    const counts = found != null || missed != null ? `✓${found ?? 0} ✗${missed ?? 0}` : '';
    const band = lo != null && hi != null && hi > lo ? `<span class="pg-band" style="left:${X(lo)}%;width:${X(hi) - X(lo)}%"></span>` : '';
    const bar = med != null && med > 0 ? `<span class="pg-bar" style="width:${X(med)}%"></span>` : '';
    h += `<div class="pg-pat${sure ? '' : ' unsure'}${open ? ' open' : ''}" data-pat="${p.pattern}">` +
      `<button class="pg-prow" data-act="pat" aria-expanded="${open}" title="${counts ? `you found ${found ?? 0}, the app ${missed ?? 0} first` : ''}">` +
      `${chips(p.pattern)}<span class="pg-pw">${esc(words)}${sure ? '' : '<em>needs more rounds</em>'}</span>` +
      `<span class="pg-pn">${counts}</span><span class="pg-track" style="--tk:${X(step)}%">${band}${bar}</span>` +
      `<span class="pg-pv">${med != null ? (sure ? '' : '~') + sec(med) : '–'}</span></button>` +
      `<div class="pg-more">${open ? patternMore(p) : ''}</div></div>`;
  }
  if (unsure) h += `<p class="sub">${unsure} kind${unsure === 1 ? '' : 's'} of sets ${unsure === 1 ? 'has' : 'have'} come up too rarely to be sure (dashed); those times lean on what is typical for most players.</p>`;
  return h;
}

function patternMore(p) {
  const ex = exampleOf(p.pattern), med = num(p.median), lo = num(p.lo), hi = num(p.hi);
  const onBoard = num(p.onBoard), found = num(p.found), missed = num(p.missed), avg = num(p.avgFoundT);
  let t = `<p>${esc(describe(p.pattern))}</p>`;
  if (med != null) t += `<p>If it is the only set on 12 cards you need about <b>${sec(med)}</b>${lo != null && hi != null ? ` (likely ${f1(lo)}–${f1(hi)}${NB}s)` : ''}.</p>`;
  if (onBoard != null) t += `<p>On the table in ${onBoard} round${onBoard === 1 ? '' : 's'}${found != null ? `: you found ${found}` : ''}${missed != null ? `${found != null ? ' and' : ':'} the app found ${missed} first` : ''}.` +
    `${avg != null && found ? ` When you found one it took you ${sec(avg)} on average.` : ''}</p>`;
  return `<button class="pg-ex" data-act="another" title="another example">${ex ? cardsSVG(ex, { w: 46 }) : ''}</button>` +
    `<div class="txt">${t}<button class="pg-link" data-act="another">Another example</button></div>`;
}

// effect bars: center = no difference, right = faster, left = slower (log scale)
function effectTrack(f, lo, hi, L, dot) {
  const X = v => 50 + clamp(Math.log(1 / v) / L, -1, 1) * 50;   // v = time multiplier
  const cls = hi != null && hi < 1 ? 'fast' : lo != null && lo > 1 ? 'slow' : '';
  let h = '';
  if (lo != null && hi != null && hi > lo) { const a = X(hi), b = X(lo); h += `<span class="band" style="left:${a}%;width:${b - a}%"></span>`; }
  if (dot) h += `<span class="dot ${cls}" style="left:${X(f)}%"></span>`;
  else { const x = X(f); h += `<span class="bar ${cls} ${x >= 50 ? 'r' : 'l'}" style="left:${Math.min(x, 50)}%;width:${Math.abs(x - 50)}%"></span>`; }
  return `<div class="pg-etrack">${h}</div>`;
}

function helpsCard(s) {
  const at = arr(s.attributes).filter(a => a && ATTRS.includes(a.attr) && num(a.sameFactor) > 0);
  const vals = arr(s.values).filter(v => v && ATTRS.includes(v.attr) && num(v.factor) > 0);
  const bs = s.boardSize && typeof s.boardSize === 'object' ? s.boardSize : {}, ns = s.noSet && typeof s.noSet === 'object' ? s.noSet : {};
  if (!at.length && !vals.length && num(bs.factorPer3) == null && !num(ns.n)) return '';
  let h = '<h3>What helps you</h3>';
  if (at.length) {
    const L = clamp(Math.max(Math.log(2), ...at.flatMap(a => [a.sameFactor, num(a.lo), num(a.hi)].filter(x => x > 0).map(x => Math.abs(Math.log(x))))), 0, Math.log(4));
    at.sort((a, b) => a.sameFactor - b.sameFactor);
    h += `<div class="sub">Sets where all three cards share it, compared with sets where it is all different.</div>`;
    h += `<div class="pg-ehead"><span>← slower</span><span>no difference</span><span>faster →</span></div>`;
    for (const a of at) {
      const f = a.sameFactor, lo = num(a.lo), hi = num(a.hi);
      const claim = hi != null && hi < 1 ? `you find these <b>${faster(1 / f)}</b>` : lo != null && lo > 1 ? `these take you <b>${longer(f)}</b>` : '<span class="dim">no clear difference yet</span>';
      h += `<div class="pg-eff"><div class="t">Same ${a.attr}: ${claim}</div>${effectTrack(f, lo, hi, L, false)}</div>`;
    }
  }
  const groups = ATTRS.map(a => vals.filter(v => v.attr === a)).filter(g => g.length >= 2);
  if (groups.length) {
    const L = clamp(Math.max(Math.log(1.5), ...vals.flatMap(v => [v.factor, num(v.lo), num(v.hi)].filter(x => x > 0).map(x => Math.abs(Math.log(x))))), 0, Math.log(3));
    h += `<p class="pg-line" style="margin-bottom:0"><b>Which values</b> <span class="sub">— among sets that share an attribute, does its value matter?</span></p>` +
      `<div class="pg-vrow pg-vhead"><span></span><span style="display:flex;justify-content:space-between"><span>← slower</span><span>average</span><span>faster →</span></span></div>`;
    for (const g of groups) {
      const attr = g[0].attr, fast = g.reduce((m, v) => (v.factor < m.factor ? v : m)), slow = g.reduce((m, v) => (v.factor > m.factor ? v : m));
      let claim;
      if (num(slow.lo) != null && num(fast.hi) != null && slow.lo > fast.hi)
        claim = `All-${esc(valueName(attr, slow.value))} sets take you <b>${longer(slow.factor / fast.factor)}</b> than all-${esc(valueName(attr, fast.value))} ones.`;
      else {
        const off = g.find(v => num(v.lo) > 1) || g.find(v => num(v.hi) != null && v.hi < 1);
        claim = off ? (off.lo > 1
          ? `All-${esc(valueName(attr, off.value))} sets take you <b>${longer(off.factor)}</b> than your average same-${attr} set.`
          : `You spot all-${esc(valueName(attr, off.value))} sets <b>${faster(1 / off.factor)}</b> than your average same-${attr} set.`)
          : `<span class="dim">No clear difference between ${esc(list(g.map(v => valueName(attr, v.value))))} yet.</span>`;
      }
      h += `<div class="pg-vgroup"><div class="t" style="font-size:14px"><b>${cap(attr)}.</b> ${claim}</div>`;
      for (const v of g) {
        const sw = attr === 'color' && INK[v.value] ? `<i class="sw" style="background:${INK[v.value]}"></i>` : '';
        const tt = `${v.value}: ${f1(v.factor)}× your average time${num(v.lo) != null ? ` (likely ${f1(v.lo)}–${f1(v.hi)})` : ''}${num(v.n) != null ? `, ${v.n} sets` : ''}`;
        h += `<div class="pg-vrow" title="${esc(tt)}"><span class="lab">${sw}${esc(attr === 'number' ? `${v.value} symbol${v.value === '1' ? '' : 's'}` : v.value)}</span>${effectTrack(v.factor, num(v.lo), num(v.hi), L, true)}</div>`;
      }
      h += '</div>';
    }
  }
  const f = num(bs.factorPer3), blo = num(bs.lo), bhi = num(bs.hi);
  if (f != null && f > 0) {
    h += `<p class="pg-line"><b>More cards.</b> ` + (blo != null && blo > 1
      ? `With 3 more cards on the table, each set takes you ${longer(f)} to spot — there are usually more sets though.`
      : bhi != null && bhi < 1 ? `With 3 more cards on the table you spot each set ${faster(1 / f)}.`
      : '<span class="dim">No clear effect of the number of cards yet.</span>') + '</p>';
  }
  const nn = num(ns.n);
  if (nn) h += `<p class="pg-line"><b>No set on the table.</b> ${num(ns.median) != null ? `You need about ${sec(ns.median)} to see that there is none (${nn} board${nn === 1 ? '' : 's'}).` : `You have had ${nn} board${nn === 1 ? '' : 's'} without a set.`}</p>`;
  return h;
}

function missedCard(s) {
  const ms = arr(s.recentMissed).filter(m => m && arr(m.set).length === 3 && m.set.every(l => Number.isInteger(l) && l >= 0 && l < 81));
  if (!ms.length) return '';
  const shown = showAllMissed ? ms : ms.slice(0, MISSED_SHOWN);
  let h = `<h3>Sets you missed</h3><div class="sub">The app found these first. Newest first.</div><div class="pg-misses">`;
  for (const m of shown) {
    const p = okPat(m.pattern) ? m.pattern : null, meta = [];
    if (num(m.appT) != null) meta.push(`app ${sec(m.appT)}`);
    if (num(m.nCards)) meta.push(`${m.nCards} cards`);
    if (num(m.at)) meta.push(ago(m.at));
    const others = arr(m.otherSets).filter(o => arr(o).length === 3);
    h += `<div class="pg-miss"><div class="pg-cards">${cardsSVG(m.set, { w: 34 })}</div><div style="min-width:0">` +
      `<div class="h">${p ? chips(p) : ''}<span>${esc(m.words || (p ? patternWords(p) : ''))}</span></div>` +
      `<div class="m">${meta.join(' · ')}</div>` +
      (others.length ? `<div class="pg-other">also there: ${others.slice(0, 4).map(o => `<span>${cardsSVG(o, { w: 16, title: false })}</span>`).join('')}</div>` : '') +
      '</div></div>';
  }
  h += '</div>';
  if (ms.length > shown.length) h += `<p><button class="pg-link" data-act="more-missed">Show all ${ms.length}</button></p>`;
  return h;
}

function dataCard(s) {
  const m = s.model && typeof s.model === 'object' ? s.model : null;
  return `<h3>Your data</h3><div class="sub">Everything is stored in this browser only. Export a backup, or move it to another device.</div>` +
    `<div class="pg-btns"><button data-act="export">Export</button><button data-act="import">Import…</button><button class="warn" data-act="reset">Reset…</button></div>` +
    `<div class="pg-confirm" hidden><b>Erase all learn-mode data?</b> Your rounds, speed model and score are deleted. This cannot be undone.` +
    `<div class="pg-btns"><button class="danger" data-act="reset-yes">Erase</button><button data-act="reset-no">Cancel</button></div></div>` +
    `<div class="pg-msg" role="status"></div>` +
    (m ? `<div class="pg-model dim">Model${m.version != null ? ` v${esc(m.version)}` : ''}${num(m.nObs) != null ? ` · ${m.nObs} observations` : ''}` +
      `${num(m.k) != null ? ` · k ${m.k.toFixed(2)}` : ''}${num(m.t0) != null ? ` · t₀ ${sec(m.t0)}` : ''}</div>` : '');
}

function welcomeCard(s) {
  const rounds = num(s.rounds) ?? 0;
  let target = num(s.target);
  if (target == null) try { target = num(getTarget()); } catch {}
  return `<h3>${rounds ? 'Keep playing — almost there' : 'Play a few rounds first'}</h3>` +
    `<p>In learn mode the app races you on every board. It learns how fast you find each kind of set, and plays just fast enough to win about ${target != null ? pct(target) : 'half'} of the rounds.</p>` +
    `<p>After about ${EARLY} rounds this screen shows:</p><ul><li>your speed, and how it improves</li><li>which kinds of sets you spot fast, and which slowly</li>` +
    `<li>what helps you: same color? same shape?</li><li>the sets the app found before you</li></ul>` +
    `<div class="pg-meter" role="progressbar" aria-valuemin="0" aria-valuemax="${EARLY}" aria-valuenow="${Math.min(rounds, EARLY)}"><span style="width:${Math.min(rounds / EARLY, 1) * 100}%"></span></div>` +
    `<div class="sub">${rounds} of ${EARLY} rounds played</div>`;
}

function kindsCard() {
  const ex = [['SSDS', 'Easy: three things the same'], ['DSDD', 'Medium: only the color the same'], ['DDDD', 'Hardest for most players: all different']];
  return `<h3>Kinds of sets</h3><p>In a set, each of number, color, shape and fill is either the same on all three cards or all different. ` +
    `That makes 15 kinds of sets. They are shown as four chips:</p>` +
    `<div class="pg-legend">${LEGEND}</div>` +
    `<div class="pg-kex">${ex.map(([p, t]) => `<div class="pg-kind"><div class="pg-cards">${cardsSVG(exampleOf(p), { w: 34 })}</div>` +
      `<div><div class="h">${chips(p)} ${esc(patternWords(p))}</div><div class="sub">${t}</div></div></div>`).join('')}</div>` +
    `<p class="sub">The app tracks your time for each kind, so it can tell you which ones to practice.</p>`;
}

// ---------- charts (drawn after layout, at the real width) ----------
function drawCharts() {
  if (!isOpen || !root) return;
  const el = root.querySelector('[data-chart="trend"]');
  if (el && charts.trend) {
    const w = Math.round(el.clientWidth) || 320;   // 0 only if not laid out (yet)
    if (+el.dataset.w !== w) { el.innerHTML = trendSVG(charts.trend.hist, charts.trend.rating, w); el.dataset.w = w; }
  }
}

function niceStep(range, maxTicks) {
  const raw = range / maxTicks, mag = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map(m => m * mag).find(st => range / st <= maxTicks) || 10 * mag;
}

function trendSVG(hist, rating, W) {
  const H = 160, L = 40, R = 52, T = 24, B = 24, pw = Math.max(40, W - L - R), ph = H - T - B;
  const ms = hist.map(d => d.median), last = hist[hist.length - 1];
  const rl = num(rating.lo), rh = num(rating.hi), withCI = rl != null && rh != null && rh > rl;
  let lo = Math.min(...ms, withCI ? rl : Infinity), hi = Math.max(...ms, withCI ? rh : -Infinity);
  if (hi - lo < 1) { lo -= 0.5; hi += 0.5; }
  const step = niceStep(hi - lo, 4);
  lo = Math.max(0, Math.floor(lo / step) * step); hi = Math.ceil(hi / step) * step;
  const y = v => T + (v - lo) / (hi - lo) * ph;   // inverted: less time (faster) is higher up
  const x = i => L + (hist.length === 1 ? pw / 2 : i / (hist.length - 1) * pw);
  let g = '';
  for (let v = lo; v <= hi + 1e-9; v += step) {
    const yy = y(v).toFixed(1), lab = Number.isInteger(v) ? v : v.toFixed(1);
    g += `<line x1="${L}" x2="${L + pw}" y1="${yy}" y2="${yy}" stroke="#ffffff14"/><text x="${L - 8}" y="${yy}" dy="4" text-anchor="end">${lab}${NB}s</text>`;
  }
  g += `<text x="${L}" y="${T - 10}" style="fill:var(--pf)">↑ faster</text>`;
  const pts = hist.map((d, i) => [x(i), y(d.median)]);
  const line = pts.map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)} ${b.toFixed(1)}`).join('');
  g += `<path d="${line}L${pts[pts.length - 1][0].toFixed(1)} ${T + ph}L${pts[0][0].toFixed(1)} ${T + ph}Z" fill="#ffd400" fill-opacity=".08"/>`;
  g += `<path d="${line}" fill="none" stroke="var(--pa)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  const [lx, ly] = pts[pts.length - 1];
  if (withCI) g += `<path d="M${lx} ${y(rl)}V${y(rh)}M${lx - 4} ${y(rl)}h8M${lx - 4} ${y(rh)}h8" stroke="var(--pa)" stroke-opacity=".55" stroke-width="1.5"/>`;
  pts.forEach(([a, b], i) => {
    const d = hist[i], rr = i === pts.length - 1 ? 5 : 3.5;
    g += `<circle cx="${a.toFixed(1)}" cy="${b.toFixed(1)}" r="${rr}" fill="var(--pa)" stroke="var(--card)" stroke-width="2"><title>${esc(dayName(d.day) || d.day)}: ${sec(d.median)}${num(d.rounds) != null ? ` (${d.rounds} rounds)` : ''}</title></circle>`;
  });
  g += `<text x="${lx + 10}" y="${ly}" dy="4" style="fill:var(--pf);font-weight:600">${sec(last.median)}</text>`;
  const d0 = dayName(hist[0].day), d1 = dayName(last.day);
  if (d0) g += `<text x="${x(0)}" y="${H - 4}" text-anchor="${hist.length === 1 ? 'middle' : 'start'}">${esc(d0)}</text>`;
  if (d1 && hist.length > 1) g += `<text x="${lx}" y="${H - 4}" text-anchor="end">${esc(d1)}</text>`;
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true">${g}</svg>`;
}

// ---------- actions ----------
function onClick(e) {
  const t = e.target.closest('[data-act]');
  if (!t || !root.contains(t)) return;
  const act = t.dataset.act, pat = t.closest('.pg-pat');
  if (act === 'close') closeProgress();
  else if (act === 'pat' && pat) {
    const p = pat.dataset.pat, open = !expanded.has(p);
    open ? expanded.add(p) : expanded.delete(p);
    pat.classList.toggle('open', open);
    t.setAttribute('aria-expanded', open);
    pat.querySelector('.pg-more').innerHTML = open ? patternMore(patternEntry(p)) : '';
  } else if (act === 'another' && pat) {
    const p = pat.dataset.pat;
    variant[p] = (variant[p] || 0) + 1;
    pat.querySelector('.pg-more').innerHTML = patternMore(patternEntry(p));
    pat.querySelector('.pg-link')?.focus({ preventScroll: true });
  } else if (act === 'more-missed') {   // in place: a full re-render would lose the scroll position
    showAllMissed = true;
    const sec = t.closest('section');
    sec.innerHTML = missedCard(current);
    sec.querySelectorAll('.pg-miss')[MISSED_SHOWN]?.scrollIntoView({ block: 'nearest' });
  }
  else if (act === 'export') doExport();
  else if (act === 'import') root.querySelector('.pg-file').click();
  else if (act === 'reset') { const c = root.querySelector('.pg-confirm'); c.hidden = false; c.querySelector('[data-act="reset-no"]').focus(); }
  else if (act === 'reset-no') root.querySelector('.pg-confirm').hidden = true;
  else if (act === 'reset-yes') {
    try { resetSkill(); flash = 'All learn-mode data erased.'; } catch (err) { flash = 'Could not reset: ' + (err?.message || err); }
    dataChanged();
    rerender();
  }
}
const patternEntry = p => arr(current.patterns).find(x => x && x.pattern === p) || { pattern: p };

function rerender() {   // after the data changed: start at the top, where the message is
  expanded.clear(); showAllMissed = false;
  render(); scroller.scrollTop = 0;
}

function doExport() {
  try {
    const blob = new Blob([exportJSON()], { type: 'application/json' }), a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `set-learn-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    setMsg('Exported. Keep the file to import it later or on another device.');
  } catch (err) { setMsg('Could not export: ' + (err?.message || err)); }
}

async function onImport(e) {
  const f = e.target.files?.[0];
  e.target.value = '';
  if (!f) return;
  let ok = false;
  try { ok = importJSON(await f.text()) !== false; }   // importJSON returns false for JSON that isn't an export
  catch (err) { setMsg('Could not import this file: ' + (err?.message || err)); return; }
  if (!ok) { setMsg(`Could not import ${f.name}: it is not a learn-mode export.`); return; }
  flash = `Imported ${f.name}.`;
  dataChanged();
  rerender();
}

// the main screen shows the score and target too: tell it the data changed
const dataChanged = () => { try { window.dispatchEvent(new CustomEvent('set-learn-changed')); } catch {} };

function setMsg(text) { const m = root.querySelector('.pg-msg'); if (m) m.textContent = text; }
