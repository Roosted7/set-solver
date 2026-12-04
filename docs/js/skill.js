// STUB — replaced by the skill-model agent. API and data shapes are the contract in docs/LEARN_MODE.md.
// This stub returns plausible values so the referee and the progress screen can be built in parallel.

import { findSets, patternOf, patternWords, PATTERNS, cardWords, ATTRS, VALUES } from './setinfo.js';

export const SKILL_VERSION = 0;
let target = 0.5, hist = [], session = { you: 0, app: 0, rounds: 0, hints: 0, startedAt: Date.now() }, rid = 0;

export function initSkill() {}
export const getTarget = () => target;
export const setTarget = p => { target = Math.min(0.75, Math.max(0.25, +p || 0.5)); };

export function planRound({ labels, sets = findSets(labels), nCards = labels.length }) {
  const median = 8, c = target / (1 - target);
  const t = 1 + (-Math.log(Math.random()) / c) ** (1 / 1.6) * median / Math.log(2) ** (1 / 1.6);
  const setIndex = sets.length ? Math.floor(Math.random() * sets.length) : -1;
  const hints = [];
  if (sets.length && t > 9) {
    const s = sets[0];
    hints.push({ t: 6, level: 1, setIndex: 0, text: `Look for a set with ${patternWords(patternOf(s))}`, say: `Hint: ${patternWords(patternOf(s))}.`, cards: [] });
    if (t > 12) hints.push({ t: 9, level: 2, setIndex: 0, text: `It uses the ${cardWords(s[0])}`, say: `It uses the ${cardWords(s[0])}.`, cards: [s[0]] });
  }
  return { id: ++rid, nCards, sets, noSet: !sets.length, app: { t, setIndex }, hints, expected: { median, p25: 5, p75: 12 }, c, target };
}

export function recordRound(r) {
  if (r.winner === 'player') session.you++; else if (r.winner === 'app') session.app++;
  session.rounds++;
  const rec = { v: 0, at: Date.now(), ...r };
  hist.push(rec);
  const ratio = r.playerT ? r.playerT / r.plan.expected.median : null;
  return { record: rec, feedback: ratio ? { expectedMedian: r.plan.expected.median, ratio, text: ratio < 1 ? `${(r.plan.expected.median - r.playerT).toFixed(1)} s faster than expected` : '' } : null };
}

export const history = () => hist;
export function resetSkill() { hist = []; session = { you: 0, app: 0, rounds: 0, hints: 0, startedAt: Date.now() }; }
export const exportJSON = () => JSON.stringify({ v: 0, hist });
export function importJSON() {}
export function newGame() { session = { you: 0, app: 0, rounds: 0, hints: 0, startedAt: Date.now() }; }

// Demo summary with the exact shape of the real one.
export function summary() {
  const nd = p => [...p].filter(ch => ch === 'D').length;
  const patterns = PATTERNS.map((pattern, i) => {
    const median = 3 + nd(pattern) * 2.5 + (pattern[1] === 'S' ? -1.5 : 0) + (i % 3) * 0.4;
    return { pattern, words: patternWords(pattern), nSame: 4 - nd(pattern), median, lo: median * 0.7, hi: median * 1.45,
      onBoard: 40 - i * 2, found: 18 - i, missed: 4 + (i % 4), avgFoundT: median * 0.9, confident: i < 11 };
  }).sort((a, b) => a.median - b.median);
  const day = d => new Date(Date.now() - d * 864e5).toISOString().slice(0, 10);
  return {
    rounds: 212, you: 104, app: 96, appRate: 0.48, appRateRecent: 0.53, target,
    session: { ...session },
    rating: { median: 7.4, lo: 6.6, hi: 8.3 },
    ratingHistory: [12, 11, 10.2, 9.6, 9.1, 8.2, 7.9, 7.4].map((m, i) => ({ day: day(7 - i), median: m, rounds: 20 + i * 3 })),
    patterns,
    attributes: [['number', 0.78], ['color', 0.52], ['shape', 0.74], ['fill', 0.85]].map(([attr, f]) => ({ attr, sameFactor: f, lo: f * 0.85, hi: f * 1.15 })),
    values: ATTRS.flatMap(attr => VALUES[attr].map((value, k) => ({ attr, value, factor: [0.92, 1, 1.12][k], lo: [0.8, 0.88, 0.97][k], hi: [1.05, 1.13, 1.3][k], n: 30 - k * 5 }))),
    boardSize: { factorPer3: 1.18, lo: 1.05, hi: 1.32 },
    noSet: { median: 14.2, n: 9 },
    hints: { rounds: 23, solvedAfter: 17 },
    weakest: [{ pattern: 'DDDD', words: 'all different', reason: '2.4× slower than your average set' },
      { pattern: 'SDDD', words: 'same number', reason: 'the app beat you on 7 of 9' }],
    recentMissed: [
      { at: Date.now() - 6e5, nCards: 12, set: [4, 41, 78], pattern: patternOf([4, 41, 78]), words: patternWords(patternOf([4, 41, 78])), appT: 9.8, otherSets: [] },
      { at: Date.now() - 9e5, nCards: 15, set: [0, 13, 26], pattern: patternOf([0, 13, 26]), words: patternWords(patternOf([0, 13, 26])), appT: 14.1, otherSets: [[1, 2, 0]] },
    ],
    model: { k: 1.6, t0: 0.8, nObs: 212, version: SKILL_VERSION },
  };
}
