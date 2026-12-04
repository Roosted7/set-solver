// Cut model clips exactly the way the app does: feed 16 kHz streams through mic.js's OnsetDetector and
// take det.clip(n0, CLIP_SAMPLES, ONSET_OFFSET) at the moment mic.js decides (160-320 ms after the onset;
// the rest of the clip is room tone, as in the app).
//
//   node scripts/voice/mic_clips.mjs <mic.js path> <streams.f32> <streams.json> <out.f32> <out.json> <clip> <onset> [decideMs]
//
// streams.f32: N streams of equal length (float32), streams.json: {len, items:[{name, at}]} where `at` is
// the sample where the source clip was placed (for comparing onsets). One clip per stream: the first
// onset that gets decided at or after `at - 1600` (earlier ones are noise blips and are reported).
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [micPath, sF, sJ, oF, oJ, clipS, onsetS, decideS] = process.argv.slice(2);
const { OnsetDetector } = await import(pathToFileURL(micPath).href);
const CLIP = +clipS, ONSET = +onsetS;
const meta = JSON.parse(fs.readFileSync(sJ));
const buf = fs.readFileSync(sF);
const all = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
const L = meta.len, N = meta.items.length;
const out = new Float32Array(N * CLIP), info = [];
for (let i = 0; i < N; i++) {
  const x = all.subarray(i * L, (i + 1) * L), it = meta.items[i];
  const det = new OnsetDetector(decideS ? { decideMs: +decideS } : {});
  let got = null, early = 0;
  det.onDecide = ev => {
    if (got) return;
    if (ev.n0 < it.at - 1600) { early++; return; }
    got = { n0: ev.n0, ageMs: (det.n - ev.n0) / 16, feat: ev.feat, clip: det.clip(ev.n0, CLIP, ONSET) };
  };
  for (let s = 0; s < L && !got; s += 160) det.push(x.subarray(s, Math.min(L, s + 160)));
  if (got) out.set(got.clip, i * CLIP);
  info.push({ name: it.name, found: !!got, early, n0rel: got ? got.n0 - it.at : null, ageMs: got ? Math.round(got.ageMs) : null,
              durMs: got?.feat?.durMs ?? null, voicedMs: got?.feat?.voicedMs ?? null, sustainMs: got?.feat?.sustainMs ?? null });
}
fs.writeFileSync(oF, Buffer.from(out.buffer));
fs.writeFileSync(oJ, JSON.stringify(info));
console.log('clips', N, 'found', info.filter(r => r.found).length);
