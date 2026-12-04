// Player-skill model for learn mode (contract: docs/LEARN_MODE.md §2). Pure logic, no DOM; runs in node too.
//
// Every set s on the board has a find rate for this player
//   log λ_s = x_sᵀβ   x = [1, same N/C/S/F, all-different, same-with-value (12), log(nCards/12)]
// and the find time is T = T0 + W with P(W > w) = exp(-Λ·(w/W_REF)^k), Λ = Σ λ_s: competing Weibull clocks
// with a common shape, so the set found first is s with probability λ_s/Λ.
// θ = (β, k) has a Gaussian posterior, updated once per round with a few Newton steps (Laplace / assumed
// density filtering). k is learned jointly with β instead of fixed or gridded: the Weibull log-likelihood
//   y·(x_takenᵀβ + log k + k·log(w/W_REF)) − Σ_s exp(x_sᵀβ + k·log(w/W_REF))
// is jointly concave in (β, k) (log k is concave, the rest is linear or −exp(linear)), so one Gaussian over
// all 20 parameters is a sound approximation, and k settles slowly on its own as its variance shrinks.
// For fixed k this is exactly the Poisson regression with exposure (w/W_REF)^k from the contract.
// W_REF sits near a typical find time so that β0 (overall speed) and k are nearly uncorrelated.
// Two refinements found necessary in simulation (scripts/learn/README.md): a first-order skewness correction
// of each Laplace step (plain modes drift 5–8 % towards "too fast"), and extra β0 variance when recent rounds
// are persistently surprising, so a real change of speed is followed in ~8 rounds without a jumpy estimate.

import { findSets, patternOf, patternWords, PATTERNS, ATTRS, VALUES, attrsOf, cardWords, setKey } from './setinfo.js';

export const SKILL_VERSION = 1;
const K_SKILL = 'set.learn.skill.v1', K_HIST = 'set.learn.history.v1', K_TARGET = 'set.learn.target';

// ---- model constants ----
const T0 = 0.8;              // s, fastest see-and-reach time; nobody grabs a set sooner than this after the board settles
const W_REF = 5;             // s, time unit of the exposure (w/W_REF)^k
const W_MIN = 0.25;          // s, smallest exposure (touches right at, or even before, the board settled)
const NF = 19, IK = 19, D = 20;                       // features, index of k, parameters
const F_SAME = 1, F_ALLDIFF = 5, F_VAL = 6, F_SIZE = 18;
const K_MIN = 0.7, K_MAX = 4;
// Tunables (mutable only so the simulations can explore them; the app never changes them).
const CFG = {
  // Drift = variance added per round. β0 (overall speed) wanders: warm-up, fatigue, practice. What is hard
  // for you relative to other sets changes slowly, so the rest gets almost nothing.
  qB0: 0.03, qSession: 0.3, qRest: 1e-4, qK: 2e-5,
  // app controller c = p/(1-p)·exp(u + bal): slow integral correction of model errors (grace period, hints,
  // misfit), and a subtle nudge per app-win the session is away from the target
  eta: 0.07, balGain: 0.1, balMax: 0.3,
  // P(hint | the timing allows) = base + slope·(how much slower the weakest set on the board is than your average,
  // log time ratio), and at most hintMax rounds with hints shown in any HINT_WINDOW rounds
  hintBase: 0.35, hintSlope: 1.0, hintPmax: 0.85, hintMax: 3,
  hintQ: 0.55,              // first hint at this quantile of the player's predicted time for the board
  skew: true,               // skewness correction of each Laplace step (skewCorrect)
  // extra β0 variance when the last few rounds were persistently faster/slower than predicted
  adapt: 0.15, adaptZ: 1, adaptA: 0.3, adaptClip: 1,
};
const U_MAX = 1.5, SESSION_GAP = 30 * 60e3;
const APP_MAX = 150;         // s, the app always calls eventually
// No-set boards: log(T − NS_T0) ~ N(μ + log(n/12), NS_SIG²), Gaussian posterior on μ
const NS_T0 = 1, NS_SIG = 0.5, NS_PRIOR = { m: Math.log(24), v: 0.5 }, NS_Q = 0.01, NS_Q_SESSION = 0.1;
// Hints
const HINT_MIN_ROUNDS = 5, HINT_WINDOW = 9;
const HINT_LEAD = 1.5;
const HIST_MAX = 5000;

// Priors (log-rate units; a rate factor r is a time factor r^(-1/k) ≈ r^-0.6). Population-like guesses:
// sets with more "same" attributes are easier, same colour pops out most, all-different is slowest beyond what
// the additive model gives, values don't matter until shown otherwise, and each set gets slower on a bigger
// board (≈ +23 % time per set from 12 to 15 cards, which on average hold twice as many sets). k ≈ 1.6: reaction-
// time-like hazard that rises after t0. β0 is set so a brand-new player's typical 12-card board has a median of
// 14 s (single sets: 12 s for three-same up to ~53 s for all-different), with sd 1.2 so 3–5 rounds move it 2–3×.
const PRIOR_SAME = [0.6, 1.0, 0.6, 0.45], PRIOR_SD_SAME = 0.5;
const PRIOR_ALLDIFF = -0.3, PRIOR_SD_ALLDIFF = 0.5, PRIOR_SD_VAL = 0.25, PRIOR_SIZE = -1.5, PRIOR_SD_SIZE = 0.6;
const PRIOR_K = 1.6, PRIOR_SD_K = 0.25, PRIOR_SD_B0 = 1.2;
const PRIOR_B0 = -3.8319;   // solved by scripts/learn/calibrate_prior.mjs for a 14.0 s rating

// ---- numerics ----
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export function mulberry32(seed) {
  return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
function quantile(sorted, q) { const i = q * (sorted.length - 1), a = Math.floor(i), b = Math.min(a + 1, sorted.length - 1); return sorted[a] + (sorted[b] - sorted[a]) * (i - a); }
const q1090 = arr => { const s = Float64Array.from(arr).sort(); return [quantile(s, 0.1), quantile(s, 0.9)]; };
const r2 = x => Math.round(x * 100) / 100;

// Cholesky of an n×n row-major SPD matrix (tiny floor keeps it going if rounding made it semi-definite)
function chol(A, n = D) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i * n + j];
    for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
    L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * n + j];
  }
  return L;
}
function cholSolve(L, b, n = D) {
  const y = Float64Array.from(b);
  for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) y[i] -= L[i * n + k] * y[k]; y[i] /= L[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) y[i] -= L[k * n + i] * y[k]; y[i] /= L[i * n + i]; }
  return y;
}
function spdInv(A, n = D) {
  const L = chol(A, n), out = new Float64Array(n * n), e = new Float64Array(n);
  for (let j = 0; j < n; j++) { e.fill(0); e[j] = 1; const c = cholSolve(L, e, n); for (let i = 0; i < n; i++) out[i * n + j] = c[i]; }
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) out[i * n + j] = out[j * n + i] = (out[i * n + j] + out[j * n + i]) / 2;
  return out;
}
// standard normal: log Φ(z) and φ(z)/Φ(z) (erfc approximation, rel. error ~1e-7; asymptotic tail)
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
const logPhi = z => z < -30 ? -0.5 * z * z - Math.log(-z) - 0.9189385 : Math.log(0.5 * erfc(-z / Math.SQRT2));
const millsInv = z => z < -8 ? -z - 1 / z : Math.exp(-0.5 * z * z - 0.9189385 - logPhi(z));

// ---- features ----
export function features(set, nCards = 12) {
  const x = new Float64Array(NF), [A, B, C] = set.map(attrsOf);
  x[0] = 1;
  let nSame = 0;
  for (let a = 0; a < 4; a++) if (A[a] === B[a] && A[a] === C[a]) { x[F_SAME + a] = 1; x[F_VAL + a * 3 + A[a]] = 1; nSame++; }
  if (!nSame) x[F_ALLDIFF] = 1;
  x[F_SIZE] = Math.log(clamp(nCards || 12, 3, 21) / 12);
  return x;
}
const dotF = (x, th) => { let u = 0; for (let i = 0; i < NF; i++) if (x[i]) u += x[i] * th[i]; return u; };
const kOf = th => clamp(th[IK], K_MIN, K_MAX);
// mean log-rate of the attribute effects for attr a (same, averaged over its 3 values)
const sameEff = (th, a) => th[F_SAME + a] + (th[F_VAL + a * 3] + th[F_VAL + a * 3 + 1] + th[F_VAL + a * 3 + 2]) / 3;
// log-rate of a pattern on a 12-card board, averaged over its values
function patternLogRate(th, p) {
  let u = th[0];
  for (let a = 0; a < 4; a++) if (p[a] === 'S') u += sameEff(th, a);
  return p === 'DDDD' ? u + th[F_ALLDIFF] : u;
}
// log-rate of the average set (a random set has each attribute same with prob 26/80, all-different 16/80)
function avgLogRate(th) { let u = th[0] + 0.2 * th[F_ALLDIFF]; for (let a = 0; a < 4; a++) u += 0.325 * sameEff(th, a); return u; }
const medianOf = (logRate, k) => T0 + W_REF * (Math.LN2 / Math.exp(logRate)) ** (1 / k);
const quantileT = (Lam, k, q) => T0 + W_REF * (-Math.log(1 - q) / Lam) ** (1 / k);

// ---- likelihood of one round ----
// X: features of the sets on the board, taken: index of the set found (-1 = censored), w: exposure time (s).
// Returns the log-likelihood; with g/J also its gradient and negative Hessian (J is PSD: concave).
export function roundLL(th, X, taken, w, g = null, J = null) {
  const k = th[IK], l = Math.log(w / W_REF), h = Math.exp(Math.min(k * l, 50));
  let ll = 0, Lh = 0;
  if (g) { g.fill(0); J.fill(0); }
  for (let s = 0; s < X.length; s++) {
    const x = X[s], u = dotF(x, th), lh = Math.exp(Math.min(u, 50)) * h, y = s === taken ? 1 : 0;
    Lh += lh; ll += y * u - lh;
    if (!g) continue;
    for (let i = 0; i < NF; i++) if (x[i]) {
      g[i] += (y - lh) * x[i];
      for (let j = 0; j < NF; j++) if (x[j]) J[i * D + j] += lh * x[i] * x[j];
      J[i * D + IK] += lh * l * x[i]; J[IK * D + i] += lh * l * x[i];
    }
  }
  const y = taken >= 0 ? 1 : 0;
  ll += y * (Math.log(k) + k * l);
  if (g) { g[IK] = y * (1 / k + l) - Lh * l; J[IK * D + IK] = y / (k * k) + Lh * l * l; }
  return ll;
}

// Laplace update: posterior mode of N(m, P)·L(θ) by damped Newton, covariance = inverse Hessian at the mode
export function newtonUpdate(post, X, taken, w) {
  const { m, P } = post, Pinv = spdInv(P), g = new Float64Array(D), J = new Float64Array(D * D), A = new Float64Array(D * D);
  const obj = th => {
    let q = 0;
    for (let i = 0; i < D; i++) { const di = th[i] - m[i]; if (!di) continue; for (let j = 0; j < D; j++) q += di * Pinv[i * D + j] * (th[j] - m[j]); }
    return roundLL(th, X, taken, w) - 0.5 * q;
  };
  let th = Float64Array.from(m), f = obj(th);
  for (let it = 0; it < 12; it++) {
    roundLL(th, X, taken, w, g, J);
    const grad = new Float64Array(D);
    for (let i = 0; i < D; i++) { let s = g[i]; for (let j = 0; j < D; j++) s -= Pinv[i * D + j] * (th[j] - m[j]); grad[i] = s; }
    for (let i = 0; i < D * D; i++) A[i] = Pinv[i] + J[i];
    const step = cholSolve(chol(A), grad);
    let s = 1, cand, fc;
    for (;;) {
      cand = th.map((v, i) => v + s * step[i]); cand[IK] = clamp(cand[IK], K_MIN, K_MAX);
      fc = obj(cand);
      if (fc >= f - 1e-12 || s < 1e-3) break;
      s *= 0.5;
    }
    if (!(fc >= f - 1e-12)) break;
    let moved = 0; for (let i = 0; i < D; i++) moved = Math.max(moved, Math.abs(cand[i] - th[i]));
    th = cand; f = fc;
    if (moved < 1e-7) break;
  }
  roundLL(th, X, taken, w, g, J);
  for (let i = 0; i < D * D; i++) A[i] = Pinv[i] + J[i];
  const Pn = spdInv(A);
  if (CFG.skew) th = skewCorrect(th, Pn, X, taken, w);
  post.m = th; post.P = Pn;
}

// The posterior of a Poisson-type likelihood is left-skewed in the log-rate, so its mode (Laplace) sits above
// its mean; filtering round after round with modes would drift towards "too fast". First-order correction:
// mean ≈ mode + ½·Σ·v, v_j = Σ_kl T_jkl Σ_kl with T the third derivatives of the log-likelihood
// (−λ_s h·z_s⊗z_s⊗z_s, z_s = (x_s, log(w/W_REF)), plus 2y/k³ from log k).
function skewCorrect(th, Pn, X, taken, w) {
  const k = th[IK], l = Math.log(w / W_REF), h = Math.exp(Math.min(k * l, 50)), v = new Float64Array(D), z = new Float64Array(D);
  for (const x of X) {
    z.set(x); z[IK] = l;
    let q = 0;
    for (let i = 0; i < D; i++) if (z[i]) for (let j = 0; j < D; j++) if (z[j]) q += z[i] * Pn[i * D + j] * z[j];
    const a = Math.exp(Math.min(dotF(x, th), 50)) * h * q;
    for (let i = 0; i < D; i++) v[i] -= a * z[i];
  }
  if (taken >= 0) v[IK] += 2 / k ** 3 * Pn[IK * D + IK];
  const out = Float64Array.from(th);
  for (let i = 0; i < D; i++) { let s = 0; for (let j = 0; j < D; j++) s += Pn[i * D + j] * v[j]; out[i] += clamp(0.5 * s, -0.3, 0.3); }
  out[IK] = clamp(out[IK], K_MIN, K_MAX);
  return out;
}

// Martingale residual of this round under the current mean (taken − Λ·H): mean 0, variance ≈ E[Λ·H] when the
// model is right. Its running average drifting away from 0 means the overall speed changed: open up β0.
function surprise(X, taken, w) {
  const th = S.post.m, h = (w / W_REF) ** kOf(th), LH = Math.min(X.reduce((s, x) => s + Math.exp(dotF(x, th)), 0) * h, 5);
  const a = CFG.adaptA, ad = S.ad;
  ad.e = (1 - a) * ad.e + a * clamp((taken >= 0) - LH, -CFG.adaptClip, CFG.adaptClip);   // clipped: one odd round alone can't trigger it
  ad.v = (1 - a) * ad.v + a * clamp(LH, 0.05, CFG.adaptClip);
  const z = Math.abs(ad.e) / Math.sqrt(ad.v * a / (2 - a));
  if (z > CFG.adaptZ) S.post.P[0] += CFG.adapt * (z - CFG.adaptZ);
}

function drift(post, q0) {
  post.P[0] += q0;
  for (let i = 1; i < NF; i++) post.P[i * D + i] += CFG.qRest;
  post.P[IK * D + IK] += CFG.qK;
}

function priorPost() {
  const m = new Float64Array(D), P = new Float64Array(D * D), sd = new Float64Array(D);
  m[0] = PRIOR_B0; sd[0] = PRIOR_SD_B0;
  for (let a = 0; a < 4; a++) { m[F_SAME + a] = PRIOR_SAME[a]; sd[F_SAME + a] = PRIOR_SD_SAME; }
  m[F_ALLDIFF] = PRIOR_ALLDIFF; sd[F_ALLDIFF] = PRIOR_SD_ALLDIFF;
  for (let i = 0; i < 12; i++) sd[F_VAL + i] = PRIOR_SD_VAL;
  m[F_SIZE] = PRIOR_SIZE; sd[F_SIZE] = PRIOR_SD_SIZE;
  m[IK] = PRIOR_K; sd[IK] = PRIOR_SD_K;
  for (let i = 0; i < D; i++) P[i * D + i] = sd[i] ** 2;
  return { m, P };
}

// ---- no-set model: 1-D Gaussian posterior on μ, observed or right-censored lognormal times ----
function nsUpdate(ns, t, nCards, censored) {
  const lw = Math.log(Math.max(t - NS_T0, 0.5)) - Math.log(clamp(nCards, 3, 21) / 12), s2 = NS_SIG ** 2;
  if (!censored) { const v = 1 / (1 / ns.v + 1 / s2); ns.m = v * (ns.m / ns.v + lw / s2); ns.v = v; return; }
  // censored: maximise −(μ−m)²/2v + log Φ((μ − lw)/σ), concave
  let mu = ns.m, H = 1 / ns.v;
  for (let it = 0; it < 20; it++) {
    const z = (mu - lw) / NS_SIG, r = millsInv(z);
    const g = -(mu - ns.m) / ns.v + r / NS_SIG;
    H = 1 / ns.v + r * (z + r) / s2;
    const step = g / H; mu += step;
    if (Math.abs(step) < 1e-9) break;
  }
  ns.m = mu; ns.v = 1 / H;
}

// ---- rating: median find time on a fixed sample of random 12-card boards (comparable over time) ----
let RB = null;
function ratingBoards() {
  if (RB) return RB;
  const r = mulberry32(20261204);
  RB = [];
  while (RB.length < 64) {
    const deck = [...Array(81).keys()];
    for (let i = 0; i < 12; i++) { const j = i + Math.floor(r() * (81 - i)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
    const sets = findSets(deck.slice(0, 12));
    if (sets.length) RB.push(sets.map(s => features(s, 12)));
  }
  return RB;
}
// median of the mixture over the boards: solve mean_b exp(−Λ_b·h) = ½ for y = log h, h = (w/W_REF)^k
function ratingY(lams) {
  let lo = -40, hi = 40, y = Math.log(Math.LN2 * lams.length / lams.reduce((a, b) => a + b, 0));
  for (let it = 0; it < 60; it++) {
    const h = Math.exp(y); let f = -0.5, df = 0;
    for (const L of lams) { const e = Math.exp(-L * h); f += e / lams.length; df -= L * h * e / lams.length; }
    if (f > 0) lo = y; else hi = y;
    let ny = df < 0 ? y - f / df : (lo + hi) / 2;
    if (!(ny > lo && ny < hi)) ny = (lo + hi) / 2;
    if (Math.abs(ny - y) < 1e-10) { y = ny; break; }
    y = ny;
  }
  return y;
}
const boardLams = th => ratingBoards().map(X => X.reduce((s, x) => s + Math.exp(dotF(x, th)), 0));
function ratingOf(th) { return T0 + W_REF * Math.exp(ratingY(boardLams(th)) / kOf(th)); }
// rating at the posterior mean with an 80 % interval by the delta method (cheap enough for every round):
// log W = y/k + log W_REF, dy/dβ from implicit differentiation of the median equation
function ratingCI(th, P) {
  const k = kOf(th), B = ratingBoards(), lams = boardLams(th), y = ratingY(lams), h = Math.exp(y), n = B.length;
  const g = new Float64Array(D); let dFy = 0;
  B.forEach((X, b) => {
    const e = Math.exp(-lams[b] * h) / n; dFy -= lams[b] * h * e;
    for (const x of X) { const c = -h * e * Math.exp(dotF(x, th)); for (let i = 0; i < NF; i++) if (x[i]) g[i] += c * x[i]; }
  });
  for (let i = 0; i < NF; i++) g[i] = -g[i] / dFy / k;
  g[IK] = -y / (k * k);
  let v = 0; for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) v += g[i] * P[i * D + j] * g[j];
  const lw = Math.log(W_REF) + y / k, d = 1.2816 * Math.sqrt(Math.max(v, 0));
  return { median: T0 + Math.exp(lw), lo: T0 + Math.exp(lw - d), hi: T0 + Math.exp(lw + d) };
}

// ---- state ----
let store = null, rand = Math.random, clock = () => Date.now();
let S = null, hist = [], target = 0.5, ver = 0, cache = {};

function freshState() {
  const post = priorPost();
  return {
    v: SKILL_VERSION, post, ns: { ...NS_PRIOR, n: 0 }, ctrl: { u: 0, n: 0 },
    session: { you: 0, app: 0, rounds: 0, hints: 0, startedAt: clock() },
    totals: { rounds: 0, you: 0, app: 0, hintRounds: 0, hintSolved: 0, nObs: 0 },
    days: [], lastAt: 0, nextId: 0, ad: { e: 0, v: 0.5 },
  };
}
const finiteArr = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
function reviveState(o) {
  if (!o || o.v !== SKILL_VERSION || !o.post || !finiteArr(o.post.m, D) || !finiteArr(o.post.P, D * D)) return null;
  const s = freshState();
  s.post = { m: Float64Array.from(o.post.m), P: Float64Array.from(o.post.P) };
  if (o.ns && [o.ns.m, o.ns.v, o.ns.n].every(Number.isFinite) && o.ns.v > 0) s.ns = { m: o.ns.m, v: o.ns.v, n: o.ns.n };
  if (o.ctrl && Number.isFinite(o.ctrl.u)) s.ctrl = { u: clamp(o.ctrl.u, -U_MAX, U_MAX), n: +o.ctrl.n || 0 };
  for (const key of ['session', 'totals']) if (o[key] && typeof o[key] === 'object')
    for (const f of Object.keys(s[key])) if (Number.isFinite(o[key][f])) s[key][f] = o[key][f];
  if (Array.isArray(o.days)) s.days = o.days.filter(d => d && typeof d.day === 'string' && Number.isFinite(d.median));
  s.lastAt = +o.lastAt || 0; s.nextId = +o.nextId || 0;
  if (o.ad && Number.isFinite(o.ad.e) && o.ad.v > 0) s.ad = { e: o.ad.e, v: o.ad.v };
  return s;
}
const validRec = r => r && typeof r === 'object' && Number.isFinite(r.at) && Array.isArray(r.sets) && Number.isFinite(r.nCards);
const serial = () => JSON.stringify({ ...S, post: { m: Array.from(S.post.m), P: Array.from(S.post.P) } });

function persist() {
  if (!store) return;
  try { store.setItem(K_SKILL, serial()); } catch {}
  persistHist();
}
function readJSON(key) { try { const s = store?.getItem(key); return s ? JSON.parse(s) : null; } catch { return null; } }

// History storage: sealed chunks of HIST_CHUNK records under `${K_HIST}.${i}` (i = first..next-1) and the newest,
// open chunk under K_HIST as {first, next, recs}. A round rewrites only the open chunk instead of ~1.5 M chars.
const HIST_CHUNK = 500;
let hk = { first: 0, next: 0, open: 0, sizes: [] };
function loadHist() {
  let o = readJSON(K_HIST);
  const out = [];
  hk = { first: 0, next: 0, open: 0, sizes: [] };
  if (Array.isArray(o)) o = { first: 0, next: 0, recs: o };   // plain array: accepted too
  if (!o || !Array.isArray(o.recs) || !Number.isInteger(o.first) || !Number.isInteger(o.next) || o.next - o.first > 100) return out;
  for (let i = o.first; i < o.next; i++) {
    const c = readJSON(`${K_HIST}.${i}`), recs = Array.isArray(c) ? c.filter(validRec) : [];
    out.push(...recs); hk.sizes.push(recs.length);
  }
  const recs = o.recs.filter(validRec);
  Object.assign(hk, { first: o.first, next: o.next, open: recs.length });
  return out.concat(recs);
}
function persistHist() {
  if (!store) return;
  for (let tries = 0; tries < 5; tries++) {
    try {
      while (hk.open >= HIST_CHUNK) {   // seal a full chunk
        const a = hist.length - hk.open;
        store.setItem(`${K_HIST}.${hk.next}`, JSON.stringify(hist.slice(a, a + HIST_CHUNK)));
        hk.next++; hk.open -= HIST_CHUNK; hk.sizes.push(HIST_CHUNK);
      }
      store.setItem(K_HIST, JSON.stringify({ first: hk.first, next: hk.next, recs: hist.slice(hist.length - hk.open) }));
      return;
    } catch { if (!dropOldestChunk()) return; }   // quota: give up the oldest history first
  }
}
function dropOldestChunk() {
  if (!hk.sizes.length) return false;
  try { store?.removeItem(`${K_HIST}.${hk.first}`); } catch {}
  hist = hist.slice(hk.sizes.shift()); hk.first++;
  return true;
}
function rewriteHist() {   // after import / reset / rebuild
  for (let i = hk.first; i < hk.next; i++) try { store?.removeItem(`${K_HIST}.${i}`); } catch {}
  hk = { first: 0, next: 0, open: hist.length, sizes: [] };
  persistHist();
}

// st defaults to globalThis.localStorage (read inside: touching it can throw where storage is blocked);
// opts.random / opts.now replace Math.random / Date.now (tests, simulations)
export function initSkill(st, opts = {}) {
  if (st === undefined) try { st = globalThis.localStorage; } catch { st = null; }
  store = st && typeof st.getItem === 'function' ? st : null;
  if (opts.random) rand = opts.random;
  if (opts.now) clock = opts.now;
  hist = loadHist();
  const t = +readJSON(K_TARGET);
  target = Number.isFinite(t) && t > 0 ? clamp(t, 0.25, 0.75) : 0.5;
  S = reviveState(readJSON(K_SKILL));
  if (!S) { S = freshState(); if (hist.length) replay(); }   // missing / corrupt / old model: rebuild it from the history
  ver++;
}
function ensureInit() { if (!S) initSkill(); }

export const getTarget = () => (ensureInit(), target);
export function setTarget(p) {
  ensureInit();
  target = clamp(+p || 0.5, 0.25, 0.75);
  try { store?.setItem(K_TARGET, JSON.stringify(target)); } catch {}
  return target;
}

// a new session (> 30 min since the last board): today's speed may differ, open up β0
function touch(at) {
  if (S.lastAt && at - S.lastAt > SESSION_GAP) {
    S.post.P[0] += CFG.qSession; S.ns.v += NS_Q_SESSION; ver++;
    S.session = { you: 0, app: 0, rounds: 0, hints: 0, startedAt: at };
  }
  S.lastAt = Math.max(S.lastAt, at);
}

function factor() {
  if (cache.ver !== ver) cache = { ver, L: chol(S.post.P) };
  return cache;
}
function samplePosterior(r = rand) {
  const { L } = factor(), z = Array.from({ length: D }, () => gauss(r)), th = Float64Array.from(S.post.m);
  for (let i = 0; i < D; i++) for (let j = 0; j <= i; j++) th[i] += L[i * D + j] * z[j];
  th[IK] = kOf(th);
  return th;
}

const sessionBalance = p => clamp(CFG.balGain * (p * (S.session.you + S.session.app) - S.session.app), -CFG.balMax, CFG.balMax);

// ---- planning a round ----
export function planRound({ labels = [], sets, nCards } = {}) {
  ensureInit();
  sets = (sets ?? findSets(labels)).map(s => [...s].sort((a, b) => a - b));
  nCards = nCards || labels.length || 12;
  const at = clock(); touch(at);
  const p = target, u = S.ctrl.u, bal = sessionBalance(p), c = p / (1 - p) * Math.exp(u + bal);
  const base = { id: ++S.nextId, nCards, sets, at, c, target: p, u, bal };
  const mk = kOf(S.post.m);
  if (!sets.length) {
    // when the app says "no set": the no-set time model, sped up by c like the race
    const ls = Math.log(clamp(nCards, 3, 21) / 12), mu = S.ns.m + ls;
    const lw = mu + Math.sqrt(S.ns.v) * gauss(rand) + NS_SIG * gauss(rand) - Math.log(c) / mk;
    const sd = Math.sqrt(NS_SIG ** 2 + S.ns.v);
    return { ...base, noSet: true, app: { t: Math.min(NS_T0 + Math.exp(lw), APP_MAX), setIndex: -1 }, hints: [],
      expected: { median: NS_T0 + Math.exp(mu), p25: NS_T0 + Math.exp(mu - 0.674 * sd), p75: NS_T0 + Math.exp(mu + 0.674 * sd) } };
  }
  const X = sets.map(s => features(s, nCards));
  // the app: a plausible version of this player (θ from the posterior), c times as fast
  const th = samplePosterior(), k = th[IK], rates = X.map(x => Math.exp(dotF(x, th))), Lam = rates.reduce((a, b) => a + b, 0);
  let e = 0; while (!e) e = rand();
  const appT = Math.min(T0 + W_REF * (-Math.log(e) / (c * Lam)) ** (1 / k), APP_MAX);
  let pick = rand() * Lam, setIndex = 0;
  while (setIndex < sets.length - 1 && (pick -= rates[setIndex]) > 0) setIndex++;
  // what we expect from the player (posterior mean)
  const m = S.post.m, mLam = X.reduce((s, x) => s + Math.exp(dotF(x, m)), 0);
  const expected = { median: quantileT(mLam, mk, 0.5), p25: quantileT(mLam, mk, 0.25), p75: quantileT(mLam, mk, 0.75) };
  const plan = { ...base, noSet: false, app: { t: appT, setIndex }, hints: [], expected };
  plan.hints = planHints(plan, X, mLam, mk);
  return plan;
}

// how much slower than their own average set the player is on each set (log time ratio, + = weaker)
function weakness(X, th = S.post.m) {
  const k = kOf(th), avg = avgLogRate(th);
  return X.map(x => (avg - (dotF(x, th) - th[F_SIZE] * x[F_SIZE])) / k);
}

// Hints only when the drawn app time leaves room after the player's usual time, more often when a set on the
// board is of a kind the player is weak at, and never more than ~1 round in 3.
function planHints(plan, X, mLam, mk) {
  if (S.totals.nObs < HINT_MIN_ROUNDS) return [];
  const recent = hist.slice(-3 * HINT_WINDOW).filter(r => r.how !== 'abandoned').slice(-(HINT_WINDOW - 1));
  if (recent.filter(r => r.hints?.length).length >= CFG.hintMax) return [];
  const med = quantileT(mLam, mk, 0.5), first = Math.max(quantileT(mLam, mk, CFG.hintQ), 3), gap = Math.max(3, 0.3 * med);
  const last = plan.app.t - HINT_LEAD;
  if (first > last) return [];
  const wk = weakness(X), si = wk.indexOf(Math.max(...wk));
  if (rand() >= clamp(CFG.hintBase + CFG.hintSlope * wk[si], 0, CFG.hintPmax)) return [];
  const set = plan.sets[si], pat = patternOf(set);
  // name the cards that are in no other set on the board first, so the hint can't point elsewhere
  const others = plan.sets.filter((_, i) => i !== si).flat();
  const cards = [...set].sort((a, b) => others.filter(l => l === a).length - others.filter(l => l === b).length);
  const same = ATTRS.filter((_, i) => pat[i] === 'S');
  const list = j => same.length > 1 ? same.slice(0, -1).join(', ') + j + same.at(-1) : same[0];
  const steps = [
    { text: pat === 'DDDD' ? 'Look for a set where everything is different' : `Look for a set with the same ${list(' & ')}`,
      say: pat === 'DDDD' ? 'Hint: look for a set where everything is different.' : `Hint: look for a set with the same ${list(' and ')}.`, cards: [] },
    { text: `It uses the ${cardWords(cards[0])}`, say: `It uses the ${cardWords(cards[0])}.`, cards: [cards[0]] },
    { text: `…and the ${cardWords(cards[1])}`, say: `And the ${cardWords(cards[1])}.`, cards: [cards[0], cards[1]] },
  ];
  const out = [];
  for (let lv = 0, t = first; lv < 3 && t <= last; lv++, t += gap) out.push({ t: r2(t), level: lv + 1, setIndex: si, ...steps[lv] });
  return out;
}

// ---- recording a round ----
export function recordRound(r) {
  ensureInit();
  const plan = r.plan, at = clock();
  touch(at);
  const sets = plan.sets.map(s => [...s].sort((a, b) => a - b));
  const how = r.how, winner = r.winner, abandoned = how === 'abandoned';
  const hints = (r.hintsShown || []).filter(h => Number.isFinite(+h.t)).map(h => ({ t: r2(+h.t), level: h.level, setIndex: h.setIndex })).sort((a, b) => a.t - b.t);
  const firstHint = hints.length ? hints[0].t : Infinity;
  const taken = r.takenSet ? sets.findIndex(s => setKey(s) === setKey(r.takenSet)) : -1;
  const cens = r.censorT ?? r.appCalledT ?? null;
  // what we learned about the player's timing
  let obs = null, obsT = null;
  if (!abandoned && how !== 'wrong') {
    if (plan.noSet) {
      if (r.playerT != null && (how === 'dealt' || winner === 'player')) { obs = 'event'; obsT = r.playerT; }
      else if (cens != null) { obs = 'censored'; obsT = cens; }
    } else if (winner === 'player' && taken >= 0 && r.playerT != null) {
      // a find after a hint is not a normal find: we only know they hadn't found it by the first hint
      if (firstHint < r.playerT) { obs = 'censored'; obsT = firstHint; } else { obs = 'event'; obsT = r.playerT; }
    } else if (winner !== 'player' && cens != null) { obs = 'censored'; obsT = Math.min(cens, firstHint); }
  }
  const rec = {
    v: SKILL_VERSION, id: plan.id, at, nCards: plan.nCards, sets, noSet: !!plan.noSet,
    app: { t: r2(plan.app?.t ?? 0), setIndex: plan.app?.setIndex ?? -1 }, c: +(+plan.c || 0).toFixed(4), target: plan.target ?? target,
    winner, how, playerT: r.playerT == null ? null : r2(r.playerT), taken, takenSet: taken >= 0 ? sets[taken] : (r.takenSet ?? null),
    censorT: cens == null ? null : r2(cens), hints, wrong: (r.wrong || []).length,
    scored: !plan.noSet && !abandoned && (winner === 'player' || winner === 'app'),
    obs, obsT: obsT == null ? null : r2(obsT), expected: r2(plan.expected?.median ?? 0), rating: null,
  };
  learn(rec);
  if (!abandoned) {
    const ss = S.session; ss.rounds++;
    if (rec.scored) winner === 'app' ? ss.app++ : ss.you++;
    if (hints.length) ss.hints++;
  }
  hist.push(rec); hk.open++;
  persist();
  while (hist.length > HIST_MAX && dropOldestChunk());
  if (hist.length > HIST_MAX) hist = hist.slice(-HIST_MAX);   // no store: nothing sealed
  const hinted = firstHint < (r.playerT ?? Infinity);
  return { record: rec, feedback: winner === 'player' || (plan.noSet && obs === 'event') ? feedbackFor(plan, r.playerT, hinted) : null };
}

// apply one history record to the model, controller and totals (also used to rebuild from history)
function learn(rec) {
  touch(rec.at);
  if (rec.how !== 'abandoned') {
    if (rec.noSet) {
      if (rec.obs) { S.ns.v += NS_Q; nsUpdate(S.ns, rec.obsT, rec.nCards, rec.obs === 'censored'); S.ns.n += rec.obs === 'event'; }
    } else {
      drift(S.post, CFG.qB0);
      if (rec.obs) {
        const X = rec.sets.map(s => features(s, rec.nCards)), w = Math.max(rec.obsT - T0, W_MIN), taken = rec.obs === 'event' ? rec.taken : -1;
        if (CFG.adapt) surprise(X, taken, w);
        newtonUpdate(S.post, X, taken, w);
        S.totals.nObs++;
      }
    }
    const T = S.totals; T.rounds++;
    if (rec.scored) {
      const appWon = rec.winner === 'app' ? 1 : 0;
      appWon ? T.app++ : T.you++;
      S.ctrl.u = clamp(S.ctrl.u + CFG.eta * (rec.target - appWon), -U_MAX, U_MAX); S.ctrl.n++;
    }
    if (rec.hints?.length) { T.hintRounds++; if (rec.winner === 'player') T.hintSolved++; }
  }
  ver++;
  const rt = ratingCI(S.post.m, S.post.P);
  rec.rating = r2(rt.median);
  const day = localDay(rec.at), last = S.days.at(-1);
  if (rec.how !== 'abandoned') {
    const snap = { median: rec.rating, lo: r2(rt.lo), hi: r2(rt.hi) };
    if (last?.day === day) { Object.assign(last, snap); last.rounds++; } else S.days.push({ day, ...snap, rounds: 1 });
    if (S.days.length > 1000) S.days.shift();
  }
}
const localDay = ms => { const d = new Date(ms); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };

function replay() {
  const keep = hist; S = freshState();
  for (const rec of keep) learn(rec);
  S.session = { you: 0, app: 0, rounds: 0, hints: 0, startedAt: clock() };
  persist();
}

function feedbackFor(plan, playerT, hinted) {
  const med = plan.expected?.median;
  if (playerT == null || !(med > 0)) return null;
  const ratio = playerT / med, d = med - playerT;
  let text = null;
  if (hinted) text = 'found it with a hint';
  else if (ratio < 0.85 && d >= 0.8) text = `${d.toFixed(1)} s faster than expected`;
  else if (ratio < 0.93) text = 'a bit faster than usual';
  else if (ratio > 1.6 && -d >= 2) text = `${(-d).toFixed(1)} s slower than usual`;
  else if (ratio > 1.2) text = 'a bit slower than usual';
  return text ? { expectedMedian: r2(med), ratio: +ratio.toFixed(3), text } : null;
}

// ---- history, game, persistence ----
export const history = () => (ensureInit(), hist.slice());
// cheap getters for the learn-mode UI (summary() is for the progress screen and costs ~100 ms)
export function sessionScore() { ensureInit(); return { you: S.session.you, app: S.session.app, rounds: S.session.rounds }; }
export function recentAppRate(n = 30) {   // share of the last n scored rounds the app won (as summary().appRateRecent)
  ensureInit();
  let k = 0, a = 0;
  for (let i = hist.length - 1; i >= 0 && k < n; i--) { if (!hist[i].scored) continue; k++; if (hist[i].winner === 'app') a++; }
  return { rate: k ? a / k : null, n: k };
}
export function newGame() { ensureInit(); S.session = { you: 0, app: 0, rounds: 0, hints: 0, startedAt: clock() }; persist(); }
export function resetSkill() { ensureInit(); S = freshState(); hist = []; ver++; rewriteHist(); persist(); }
export const exportJSON = () => (ensureInit(), JSON.stringify({ v: SKILL_VERSION, skill: JSON.parse(serial()), history: hist, target }));
export function importJSON(str) {
  ensureInit();
  let o; try { o = typeof str === 'string' ? JSON.parse(str) : str; } catch { return false; }
  if (!o || typeof o !== 'object') return false;
  const h = Array.isArray(o.history) ? o.history.filter(validRec).slice(-HIST_MAX) : [], s = reviveState(o.skill);
  if (!s && !h.length) return false;
  hist = h; rewriteHist();
  if (s) S = s; else replay();
  if (Number.isFinite(o.target)) target = clamp(o.target, 0.25, 0.75);
  try { store?.setItem(K_TARGET, JSON.stringify(target)); } catch {}
  ver++; persist();
  return true;
}

// ---- summary for the progress screen ----
const N_SAMPLES = 200;
let ZS = null;
function summarySamples() {
  const c = factor();
  if (c.samples) return c.samples;
  if (!ZS) { const r = mulberry32(81); ZS = Array.from({ length: N_SAMPLES }, () => Float64Array.from({ length: D }, () => gauss(r))); }
  // fixed z's: the summary doesn't jitter between calls, only when the model changes
  return (c.samples = ZS.map(z => {
    const th = Float64Array.from(S.post.m);
    for (let i = 0; i < D; i++) for (let j = 0; j <= i; j++) th[i] += c.L[i * D + j] * z[j];
    th[IK] = kOf(th);
    return { th, rating: ratingOf(th) };
  }));
}

// counts from the history, kept incrementally (a fresh scan of 5000 rounds would dominate summary());
// patterns via a same-attribute bitmask instead of building strings for ~15k sets on the first scan
const ATT = Int8Array.from({ length: 324 }, (_, i) => attrsOf(i >> 2)[i & 3]);
const MASK_PAT = []; PATTERNS.forEach(p => { MASK_PAT[[...p].reduce((m, ch, a) => m | (ch === 'S' ? 8 >> a : 0), 0)] = p; });
const quickPattern = s => { let m = 0; for (let a = 0; a < 4; a++) if (ATT[s[0] * 4 + a] === ATT[s[1] * 4 + a]) m |= 8 >> a; return MASK_PAT[m]; };
let HS = null;
function histStats() {
  if (!HS || HS.first !== hist[0] || HS.n > hist.length || hist[HS.n - 1] !== HS.last) {
    HS = { first: hist[0], n: 0, last: null, val: new Array(12).fill(0), bigBoards: 0,
      pat: Object.fromEntries(PATTERNS.map(p => [p, { onBoard: 0, found: 0, missed: 0, appCalled: 0, sumT: 0 }])) };
  }
  const { pat, val } = HS;
  for (; HS.n < hist.length; HS.n++) {
    const r = hist[HS.n];
    if (!r.scored) continue;
    const pats = r.sets.map(quickPattern);
    pats.forEach((p, j) => { if (pats.indexOf(p) === j) { pat[p].onBoard++; if (r.winner === 'app') pat[p].missed++; } });
    if (r.nCards !== 12) HS.bigBoards++;
    for (const s of r.sets) for (let a = 0; a < 4; a++) if (ATT[s[0] * 4 + a] === ATT[s[1] * 4 + a]) val[a * 3 + ATT[s[0] * 4 + a]]++;
    if (r.winner === 'player' && r.taken >= 0) { const p = pats[r.taken]; pat[p].found++; if (r.playerT != null) pat[p].sumT += r.playerT; }
    if (r.winner === 'app' && r.app?.setIndex >= 0) pat[pats[r.app.setIndex]].appCalled++;
  }
  HS.last = hist[HS.n - 1] ?? null;
  const recentMissed = [], recent = [];
  for (let i = hist.length - 1; i >= 0 && (recentMissed.length < 20 || recent.length < 30); i--) {
    const r = hist[i];
    if (!r.scored) continue;
    if (recent.length < 30) recent.push(r.winner === 'app' ? 1 : 0);
    if (recentMissed.length >= 20 || r.winner !== 'app' || !(r.app?.setIndex >= 0)) continue;
    const set = r.sets[r.app.setIndex], pattern = patternOf(set);
    recentMissed.push({ at: r.at, nCards: r.nCards, set, pattern, words: patternWords(pattern), appT: r.app.t, otherSets: r.sets.filter((_, j) => j !== r.app.setIndex) });
  }
  return { pat, val, bigBoards: HS.bigBoards, recentMissed, appRateRecent: recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : null };
}

export function summary() {
  ensureInit();
  const smp = summarySamples(), m = S.post.m, mk = kOf(m), hs = histStats(), T = S.totals;
  const time = (th, lr) => medianOf(lr, th[IK]);
  const avgMed = time(m, avgLogRate(m));
  const patterns = PATTERNS.map(pattern => {
    const st = hs.pat[pattern], median = medianOf(patternLogRate(m, pattern), mk);
    const [lo, hi] = q1090(smp.map(({ th }) => time(th, patternLogRate(th, pattern))));
    // confident = we know how this pattern compares with your other sets (overall speed is the rating's job)
    const [rlo, rhi] = q1090(smp.map(({ th }) => (avgLogRate(th) - patternLogRate(th, pattern)) / th[IK]));
    return { pattern, words: patternWords(pattern), nSame: [...pattern].filter(ch => ch === 'S').length, median: r2(median), lo: r2(Math.min(lo, median)), hi: r2(Math.max(hi, median)),
      onBoard: st.onBoard, found: st.found, missed: st.missed, appCalled: st.appCalled, avgFoundT: st.found ? r2(st.sumT / st.found) : null,
      confident: Math.exp(rhi - rlo) < 1.5, ratio: median / avgMed };
  }).sort((a, b) => a.median - b.median);
  const [rlo, rhi] = q1090(smp.map(s => s.rating)), rating = ratingOf(m);
  const f3 = x => +x.toFixed(3), narrow = (lo, hi) => hi / lo < 1.35;
  const attributes = ATTRS.map((attr, a) => {
    const f = th => Math.exp(-sameEff(th, a) / th[IK]), [lo, hi] = q1090(smp.map(({ th }) => f(th)));
    return { attr, sameFactor: f3(f(m)), lo: f3(lo), hi: f3(hi), confident: narrow(lo, hi), n: hs.val.slice(a * 3, a * 3 + 3).reduce((x, y) => x + y, 0) };
  });
  const values = ATTRS.flatMap((attr, a) => {
    const o = F_VAL + a * 3, best = [0, 1, 2].reduce((b, v) => (m[o + v] > m[o + b] ? v : b), 0);   // highest rate = fastest
    return VALUES[attr].map((value, v) => {
      const f = th => Math.exp(-(th[o + v] - (th[o] + th[o + 1] + th[o + 2]) / 3) / th[IK]);
      const fb = th => Math.exp(-(th[o + v] - th[o + best]) / th[IK]);   // pairwise vs your best value of this attribute
      const [lo, hi] = q1090(smp.map(({ th }) => f(th))), [blo, bhi] = v === best ? [1, 1] : q1090(smp.map(({ th }) => fb(th)));
      return { attr, value, factor: f3(f(m)), lo: f3(lo), hi: f3(hi), n: hs.val[a * 3 + v], vsBest: { factor: f3(fb(m)), lo: f3(blo), hi: f3(bhi), best: VALUES[attr][best] } };
    });
  });
  const size = th => Math.exp(-th[F_SIZE] * Math.log(15 / 12) / th[IK]), [blo, bhi] = q1090(smp.map(({ th }) => size(th)));
  // weakest = slowest relative to your own average; "the app beat you" when it wins clearly more often than the target there
  const weakest = patterns.filter(p => p.onBoard >= 3 && p.ratio > 1.15).sort((a, b) => b.ratio - a.ratio).slice(0, 3).map(p => {
    const reason = p.missed >= 3 && p.missed / p.onBoard >= Math.min(0.9, target + 0.15) ? `the app beat you on ${p.missed} of ${p.onBoard}` : `${p.ratio.toFixed(1)}× slower than your average set`;
    return { pattern: p.pattern, words: p.words, reason };
  });
  const scoredN = T.you + T.app;
  return {
    rounds: T.rounds, you: T.you, app: T.app, appRate: scoredN ? T.app / scoredN : null, appRateRecent: hs.appRateRecent, target,
    session: { you: S.session.you, app: S.session.app, rounds: S.session.rounds, startedAt: S.session.startedAt, hints: S.session.hints },
    rating: { median: r2(rating), lo: r2(Math.min(rlo, rating)), hi: r2(Math.max(rhi, rating)) },
    ratingHistory: S.days.map(d => ({ ...d })),
    patterns: patterns.map(({ ratio, ...p }) => p),
    attributes, values,
    boardSize: { factorPer3: f3(size(m)), lo: f3(blo), hi: f3(bhi), confident: narrow(blo, bhi), n: hs.bigBoards },
    noSet: { median: r2(NS_T0 + Math.exp(S.ns.m)), n: S.ns.n },
    hints: { rounds: T.hintRounds, solvedAfter: T.hintSolved },
    weakest,
    recentMissed: hs.recentMissed,
    model: { k: +mk.toFixed(3), kSd: +Math.sqrt(S.post.P[IK * D + IK]).toFixed(3), t0: T0, nObs: T.nObs, version: SKILL_VERSION, u: +S.ctrl.u.toFixed(3) },
  };
}

// internals for the node tests / simulations (scripts/learn)
export const _internals = {
  T0, W_REF, D, NF, IK, F_SAME, F_ALLDIFF, F_VAL, F_SIZE, priorPost, ratingOf, avgLogRate, patternLogRate, weakness, sameEff, spdInv, HIST_MAX, CFG, ratingCI,
  state: () => S, posteriorMean: () => Float64Array.from(S.post.m), K_SKILL, K_HIST, K_TARGET,
};
