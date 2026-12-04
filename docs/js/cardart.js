// Small SVG drawings of cards, for explanations, hints and the progress screen.
// cardSVG(label, {w}) -> SVG markup string (portrait card, 1–3 shapes stacked).

import { attrsOf } from './setinfo.js';

const INK = ['#e0242f', '#13a14b', '#6a2bb5'];   // red, green, purple
const SHAPES = [
  // diamond, oval, squiggle — each drawn in a 70 x 30 box at (15, 0)
  'M15 15 L50 1 L85 15 L50 29 Z',
  'M30 1 H70 A14 14 0 0 1 70 29 H30 A14 14 0 0 1 30 1 Z',
  'M19 22 C17 8 31 1 45 6 C55 10 62 12 72 5 C81 0 88 6 85 14 C82 25 67 31 54 25 C44 20 37 20 28 27 C23 31 20 29 19 22 Z',
];
let uid = 0;

export function cardSVG(label, { w = 44, title = true } = {}) {
  const [n, c, s, f] = attrsOf(label);
  const h = Math.round(w * 1.5), ink = INK[c], id = 'cs' + (++uid);
  const count = n + 1, gap = 38, top = 75 - (count * 30 + (count - 1) * (gap - 30)) / 2;
  const fill = f === 1 ? ink : f === 2 ? `url(#${id})` : 'none';
  let shapes = '';
  for (let i = 0; i < count; i++)
    shapes += `<path d="${SHAPES[s]}" transform="translate(0 ${(top + i * gap).toFixed(1)})" fill="${fill}" stroke="${ink}" stroke-width="3" stroke-linejoin="round"/>`;
  const pat = f === 2 ? `<defs><pattern id="${id}" width="5" height="4" patternUnits="userSpaceOnUse"><rect width="1.6" height="4" fill="${ink}"/></pattern></defs>` : '';
  const t = title ? `<title>${['1', '2', '3'][n]} ${['open', 'solid', 'striped'][f]} ${['red', 'green', 'purple'][c]} ${['diamond', 'oval', 'squiggle'][s]}</title>` : '';
  return `<svg class="cardart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 150" width="${w}" height="${h}" role="img">${t}${pat}` +
    `<rect x="2" y="2" width="96" height="146" rx="10" fill="#fdfdfb" stroke="#00000030" stroke-width="2"/>${shapes}</svg>`;
}

// a row of cards, e.g. a set
export const cardsSVG = (labels, opts) => labels.map(l => cardSVG(l, opts)).join('');
