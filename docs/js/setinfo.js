// Pure SET helpers shared by the learn mode (no DOM, importable from node tests).
//
// Card label 0..80: number*27 + color*9 + shape*3 + fill   (same encoding as tracker.js attrsOf)
// Pattern of a set: 4 chars in attribute order N C S F, 'S' = all same, 'D' = all different.
// 15 valid patterns ('SSSS' would be three identical cards).

export const ATTRS = ['number', 'color', 'shape', 'fill'];
export const VALUES = {
  number: ['1', '2', '3'],
  color: ['red', 'green', 'purple'],
  shape: ['diamond', 'oval', 'squiggle'],
  fill: ['open', 'solid', 'striped'],
};
const NUM_WORDS = ['one', 'two', 'three'];
const SHAPE_PLURAL = { diamond: 'diamonds', oval: 'ovals', squiggle: 'squiggles' };

export const attrsOf = id => [Math.floor(id / 27), Math.floor(id / 9) % 3, Math.floor(id / 3) % 3, id % 3];
export const labelOf = ([n, c, s, f]) => n * 27 + c * 9 + s * 3 + f;

export function isSet(a, b, c) {
  const A = attrsOf(a), B = attrsOf(b), C = attrsOf(c);
  return A.every((v, i) => (v + B[i] + C[i]) % 3 === 0);
}

// the third card that completes a set with a and b
export function thirdCard(a, b) {
  const A = attrsOf(a), B = attrsOf(b);
  return labelOf(A.map((v, i) => (6 - v - B[i]) % 3));
}

// all sets among a list of labels (duplicates ignored), each as sorted label triple
export function findSets(labels) {
  const L = [...new Set(labels)].sort((a, b) => a - b), out = [];
  for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) for (let k = j + 1; k < L.length; k++)
    if (isSet(L[i], L[j], L[k])) out.push([L[i], L[j], L[k]]);
  return out;
}

export const setKey = s => [...s].sort((a, b) => a - b).join('.');

export function patternOf(set) {
  const [A, B, C] = set.map(attrsOf);
  return A.map((v, i) => (v === B[i] && v === C[i] ? 'S' : 'D')).join('');
}

// the 15 patterns, ordered by number of differing attributes, then attribute order
export const PATTERNS = (() => {
  const out = [];
  for (let m = 0; m < 16; m++) {
    const p = [0, 1, 2, 3].map(i => ((m >> (3 - i)) & 1 ? 'D' : 'S')).join('');
    if (p !== 'SSSS') out.push(p);
  }
  const nd = p => [...p].filter(c => c === 'D').length;
  return out.sort((a, b) => nd(a) - nd(b) || (a < b ? 1 : -1));
})();

// "same color & shape", "all different"
export function patternWords(p) {
  const same = ATTRS.filter((_, i) => p[i] === 'S');
  return same.length ? 'same ' + same.join(' & ') : 'all different';
}

// the value shared by a set for each 'S' attribute: {color:'red', ...}
export function sharedValues(set) {
  const [A, B, C] = set.map(attrsOf), out = {};
  ATTRS.forEach((a, i) => { if (A[i] === B[i] && A[i] === C[i]) out[a] = VALUES[a][A[i]]; });
  return out;
}

// "two striped red ovals"
export function cardWords(id) {
  const [n, c, s, f] = attrsOf(id);
  const shape = VALUES.shape[s], fill = VALUES.fill[f];
  return `${NUM_WORDS[n]} ${fill} ${VALUES.color[c]} ${n ? SHAPE_PLURAL[shape] : shape}`;
}

// short on-screen name: "2 striped red oval"
export function cardShort(id) {
  const [n, c, s, f] = attrsOf(id);
  return `${n + 1} ${VALUES.fill[f]} ${VALUES.color[c]} ${VALUES.shape[s]}`;
}

// Why three cards are (or are not) a set, one row per attribute:
// [{attr, values:[v,v,v], ok, kind:'same'|'different'|'two'}]
export function explain(labels) {
  const [A, B, C] = labels.map(attrsOf);
  return ATTRS.map((attr, i) => {
    const vals = [A[i], B[i], C[i]], distinct = new Set(vals).size;
    return { attr, values: vals.map(v => VALUES[attr][v]), ok: distinct !== 2, kind: distinct === 1 ? 'same' : distinct === 3 ? 'different' : 'two' };
  });
}

// one-line reason a triple is not a set: "two red and one green"
export function whyNot(labels) {
  const bad = explain(labels).filter(r => !r.ok);
  return bad.map(r => {
    const cnt = {};
    for (const v of r.values) cnt[v] = (cnt[v] || 0) + 1;
    const [[v2], [v1]] = Object.entries(cnt).sort((a, b) => b[1] - a[1]);
    if (r.attr === 'number') return `two cards with ${v2} and one with ${v1}`;
    if (r.attr === 'fill') return `two ${v2} and one ${v1} fill`;
    return `two ${v2} and one ${v1}`;
  }).join(', ');
}
