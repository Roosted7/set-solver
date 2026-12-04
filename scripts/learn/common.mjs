// Shared helpers for the learn-mode node tests and simulations.
import { findSets } from '../../docs/js/setinfo.js';
export { mulberry32 } from '../../docs/js/skill.js';

// Map-backed stand-in for localStorage
export class MemStore {
  constructor(init) { this.m = new Map(init ? Object.entries(init) : []); }
  getItem(k) { return this.m.has(k) ? this.m.get(k) : null; }
  setItem(k, v) { this.m.set(k, String(v)); }
  removeItem(k) { this.m.delete(k); }
  get size() { let n = 0; for (const v of this.m.values()) n += v.length; return n; }
}

export function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
export function shuffled(r, n = 81) {
  const a = [...Array(n).keys()];
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
// a random board of n cards with exactly `want` sets (want = null: any)
export function randomBoard(r, n = 12, want = null) {
  for (;;) { const b = shuffled(r).slice(0, n); if (want == null || findSets(b).length === want) return b; }
}

let fails = 0, passes = 0;
export function check(name, ok, detail = '') {
  if (ok) passes++; else fails++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? '  — ' + detail : ''}`);
}
export function done() { console.log(`\n${passes} passed, ${fails} failed`); if (fails) process.exitCode = 1; }

export const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
export const sd = a => { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(1, a.length - 1)); };
export const fmt = (x, d = 2) => x == null || Number.isNaN(x) ? '-' : (+x).toFixed(d);
