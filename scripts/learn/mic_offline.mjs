// Runs mic.js's onset detector + decision directly on the test wavs (no browser): sample-exact onset
// accuracy against the generated truth, and what the burst-shape logic alone achieves.
// usage: node scripts/learn/mic_offline.mjs [dir]   (wavs from mic_make_audio.mjs)
import path from 'node:path';
import fs from 'node:fs';
import { Resampler, OnsetDetector, decideShout, MIC_SR } from '../../docs/js/mic.js';
import * as voice from '../../docs/js/voice.js';
import { readWav, score, SCRATCH } from './mic_lib.mjs';

const DIR = path.resolve(process.argv[2] || SCRATCH);

async function run(name, mode, srIn) {
  const { sr, x } = readWav(path.join(DIR, name + '.wav'));
  let input = x, rate = sr;
  if (srIn && srIn !== sr) {   // also exercise the fractional (44.1 kHz) path: 48 k → 44.1 k → 16 k
    const r = new Resampler(sr, srIn), y = []; r.process(x, v => y.push(v)); input = Float32Array.from(y); rate = srIn;
  }
  const rs = new Resampler(rate, MIC_SR), det = new OnsetDetector(), found = [], pend = [];
  const sec = n => n / MIC_SR;
  det.onOnset = ev => { const d = { t: sec(ev.n0), type: null, onsetLat: 1000 * (sec(ev.kTrig * 160 + 256) - sec(ev.n0)) }; ev.d = d; found.push(d); };
  det.onDecide = ev => {
    const f = ev.feat, clip = det.clip(ev.n0, voice.CLIP_SAMPLES, voice.ONSET_OFFSET);
    pend.push((async () => {
      const m = mode === 'energy' ? null : await voice.scoreClip(clip);
      const r = decideShout(f, m, null, voice.VOICE_THRESHOLDS, voice.similarity);
      Object.assign(ev.d, { type: r.shout ? 'shout' : 'reject', p: r.p, why: r.why.join(','), durMs: f.durMs, voicedMs: f.voicedMs, sibilantMs: f.sibilantMs, lat: 1000 * (sec(ev.decideK * 160 + 256) - sec(ev.n0)) });
    })());
  };
  const B = 480;
  for (let i = 0; i < input.length; i += B) {
    const out = []; rs.process(input.subarray(i, i + B), v => out.push(v)); det.push(Float32Array.from(out));
  }
  await Promise.all(pend);
  const truth = JSON.parse(fs.readFileSync(path.join(DIR, name + '.json'), 'utf8'));
  return score(truth.events, found, { label: `${name} offline, ${mode}${srIn ? ', via ' + srIn + ' Hz' : ''}` });
}

for (const name of ['mic_room', 'mic_noisy']) {
  // the real voice model needs onnxruntime-web (browser): mic_browser.mjs covers it
  console.log((await run(name, 'energy')).text + '\n');
}
console.log((await run('mic_room', 'energy', 44100)).text);
