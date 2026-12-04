// Solves the prior β0 so that a brand-new player's rating (median find time on the fixed random
// 12-card boards) is TARGET seconds, and prints what the prior implies per pattern.
//   node scripts/learn/calibrate_prior.mjs [target=14]
import { PATTERNS, patternWords } from '../../docs/js/setinfo.js';
import { _internals as I } from '../../docs/js/skill.js';

const TARGET = +(process.argv[2] ?? 14);
const m = I.priorPost().m, k = m[I.IK];
// rating(β0) = T0 + W_REF·exp((y' − β0)/k): solve with β0 = 0, then shift
m[0] = 0;
const r0 = I.ratingOf(m), y0 = k * Math.log((r0 - I.T0) / I.W_REF);
const b0 = y0 - k * Math.log((TARGET - I.T0) / I.W_REF);
m[0] = b0;
console.log(`PRIOR_B0 = ${b0.toFixed(4)}  -> rating ${I.ratingOf(m).toFixed(2)} s (k = ${k})`);
const med = lr => I.T0 + I.W_REF * (Math.LN2 / Math.exp(lr)) ** (1 / k);
console.log('single-set median on 12 cards (prior mean):');
for (const p of PATTERNS) console.log(`  ${p}  ${patternWords(p).padEnd(28)} ${med(I.patternLogRate(m, p)).toFixed(1)} s`);
console.log(`average set: ${med(I.avgLogRate(m)).toFixed(1)} s`);
