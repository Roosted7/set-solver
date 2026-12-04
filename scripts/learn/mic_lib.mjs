// Shared helpers for the mic.js tests: wav reading, matching detected onsets to the known events, report,
// and the browser harness (static server + Chromium with a fake microphone playing a wav).
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// the main checkout (also when run from a git worktree): scratch output and the playwright harness live there
const here = path.dirname(fileURLToPath(import.meta.url));
export const REPO = (() => {
  try { return path.dirname(execSync('git rev-parse --path-format=absolute --git-common-dir', { cwd: here }).toString().trim()); }
  catch { return path.resolve(here, '../..'); }
})();
export const SCRATCH = `${REPO}/scratch/learn-mic`;

export const TEST_PAGE = `<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>:root{--fg:#f2f2f2;--dim:#9a9a9a;--accent:#ffd400;--panel:#1b1b1b;--line:#ffffff24}
html,body{margin:0;height:100%;background:#000;color:var(--fg);font:15px/1.3 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
#fake{position:fixed;inset:0;display:grid;place-items:center;color:#333;font-size:40px;font-weight:900;letter-spacing:2px}</style></head>
<body><div id="fake">camera view</div>
<script type="module">
import * as mic from './js/mic.js'; import * as sound from './js/sound.js';
window.mic = mic; window.sound = sound; window.__ev = [];
mic.onVoice(e => window.__ev.push({ ...e, at: performance.now() }));
window.__ready = true;
</script></body></html>`;

export function serve(docs) {
  const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.onnx': 'application/octet-stream', '.json': 'application/json', '.css': 'text/css' };
  const srv = http.createServer((req, res) => {
    const u = decodeURIComponent(req.url.split('?')[0]);
    if (u === '/__mic_test.html') { res.writeHead(200, { 'content-type': 'text/html' }); return res.end(TEST_PAGE); }
    let p = path.join(docs, u); if (p.endsWith('/')) p += 'index.html';
    fs.readFile(p, (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' }); res.end(d); });
  }).listen(0);
  return { srv, port: srv.address().port };
}

export async function launch(wav, { loop = false, viewport = { width: 390, height: 844 } } = {}) {
  const require = createRequire(import.meta.url);
  const { chromium } = require(`${REPO}/scratch/harness/node_modules/playwright-core`);
  const browser = await chromium.launch({
    executablePath: '/usr/bin/chromium', headless: true,
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${wav}${loop ? '' : '%noloop'}`,
      '--autoplay-policy=no-user-gesture-required'],
  });
  const page = await browser.newPage({ viewport });
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log('[page]', m.type(), m.text().slice(0, 300)); });
  page.on('pageerror', e => console.log('[pageerror]', e.message));
  return { browser, page };
}

export function readWav(file) {
  const b = fs.readFileSync(file);
  let o = 12, sr = 0, ch = 1, bits = 16, data = null;
  while (o + 8 <= b.length) {
    const id = b.toString('ascii', o, o + 4), n = b.readUInt32LE(o + 4);
    if (id === 'fmt ') { ch = b.readUInt16LE(o + 10); sr = b.readUInt32LE(o + 12); bits = b.readUInt16LE(o + 22); }
    if (id === 'data') data = b.subarray(o + 8, o + 8 + n);
    o += 8 + n + (n & 1);
  }
  if (bits !== 16) throw new Error('16-bit PCM only');
  const x = new Float32Array(data.length / 2 / ch);
  for (let i = 0; i < x.length; i++) x[i] = data.readInt16LE(2 * i * ch) / 32768;
  return { sr, x };
}

const isSet = k => k.startsWith('set');
const q = (a, p) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const f1 = x => Number.isFinite(x) ? x.toFixed(1) : '-';

// detected: [{ t (s, on the file's timeline after alignment), type: 'shout'|'reject'|null, ...extra }]
// Matches each known event to the first detection within [t - 0.12, t + 0.3] s.
export function score(events, detected, { offset = 0, label = '' } = {}) {
  const used = new Set(), rows = [];
  const inside = new Set();   // later onsets inside the same sound (second syllable, riffle clicks)
  for (const e of events) {
    let best = -1;
    detected.forEach((d, i) => { if (!used.has(i) && d.t - offset >= e.t - 0.12 && d.t - offset <= e.t + Math.max(0.3, e.durMs / 1000) && best < 0) best = i; });
    if (best >= 0) used.add(best);
    detected.forEach((d, i) => { if (!used.has(i) && d.t - offset > e.t && d.t - offset <= e.t + e.durMs / 1000 + 0.15) { used.add(i); inside.add(i); (e.inside ||= []).push(d); } });
    rows.push({ e, d: best >= 0 ? detected[best] : null });
  }
  const extra = detected.filter((_, i) => !used.has(i));
  const kinds = [...new Set(events.map(e => e.kind))];
  const out = [`== ${label}`];
  out.push('kind        n  onset  shout  reject   later onsets in the same sound (shout/reject)');
  for (const k of kinds) {
    const r = rows.filter(x => x.e.kind === k), on = r.filter(x => x.d), sh = on.filter(x => x.d.type === 'shout');
    const ins = r.flatMap(x => x.e.inside || []), insS = ins.filter(d => d.type === 'shout').length;
    out.push(`${k.padEnd(10)} ${String(r.length).padStart(2)}  ${String(on.length).padStart(5)}  ${String(sh.length).padStart(5)}  ${String(on.length - sh.length).padStart(6)}   ${ins.length ? `${ins.length} (${insS}/${ins.length - insS})` : '-'}`);
  }
  const setRows = rows.filter(x => isSet(x.e.kind) && x.d), errs = setRows.map(x => 1000 * (x.d.t - offset - x.e.t));
  const med = q(errs, 0.5);
  out.push(`onset error vs truth (set!, ms): median ${f1(med)}  spread around median: p10 ${f1(q(errs, 0.1) - med)} p90 ${f1(q(errs, 0.9) - med)}  max |dev| ${f1(Math.max(...errs.map(e => Math.abs(e - med))))}`);
  // interval check: consecutive detected set! onsets vs the known intervals
  const iv = [];
  for (let i = 1; i < setRows.length; i++) iv.push(1000 * ((setRows[i].d.t - setRows[i - 1].d.t) - (setRows[i].e.t - setRows[i - 1].e.t)));
  const within = iv.filter(v => Math.abs(v) <= 50).length;
  out.push(`interval error between consecutive set! onsets (ms): mean |err| ${f1(iv.reduce((a, v) => a + Math.abs(v), 0) / (iv.length || 1))}  max ${f1(Math.max(0, ...iv.map(Math.abs)))}  within 50 ms: ${within}/${iv.length}`);
  out.push(`onsets outside any known sound: ${extra.length}${extra.length ? '  at ' + extra.map(d => (d.t - offset).toFixed(2) + (d.type ? '/' + d.type[0] : '')).join(' ') : ''}`);
  const lat = rows.filter(x => x.d && x.d.lat != null).map(x => x.d.lat);
  if (lat.length) out.push(`decision latency (onset → shout/reject event, ms): median ${f1(q(lat, 0.5))}  p90 ${f1(q(lat, 0.9))}  max ${f1(Math.max(...lat))}`);
  const olat = rows.filter(x => x.d && x.d.onsetLat != null).map(x => x.d.onsetLat);
  if (olat.length) out.push(`onset report latency (sound start → onset event, ms): median ${f1(q(olat, 0.5))}  p90 ${f1(q(olat, 0.9))}  max ${f1(Math.max(...olat))}`);
  const misses = rows.filter(x => isSet(x.e.kind) && (!x.d || x.d.type !== 'shout'));
  for (const x of misses) out.push(`  missed ${x.e.kind} @${x.e.t.toFixed(2)} ${x.e.voice} ${x.e.peakDb} dB: ${x.d ? `${x.d.type} ${x.d.why || ''} dur ${x.d.durMs} voiced ${x.d.voicedMs}` : 'no onset'}`);
  const fps = rows.filter(x => !isSet(x.e.kind) && x.d?.type === 'shout');
  for (const x of fps) out.push(`  accepted ${x.e.kind}${x.e.word ? ' "' + x.e.word + '"' : ''} @${x.e.t.toFixed(2)}: dur ${x.d.durMs} voiced ${x.d.voicedMs} p ${x.d.p}`);
  return { text: out.join('\n'), rows, extra, errs, iv };
}

// offset (s) that best aligns detections to events: the median difference of the matches found with a coarse offset
export function align(events, detected) {
  let best = { n: -1, off: 0 };
  for (const d of detected) for (const e of events) {
    const off = d.t - e.t; let n = 0;
    for (const e2 of events) if (detected.some(d2 => Math.abs(d2.t - off - e2.t) < 0.1)) n++;
    if (n > best.n) best = { n, off };
  }
  const diffs = [];
  for (const e of events.filter(e => isSet(e.kind))) { const d = detected.find(d => Math.abs(d.t - best.off - e.t) < 0.1); if (d) diffs.push(d.t - e.t); }
  return diffs.length ? q(diffs, 0.5) : best.off;
}
