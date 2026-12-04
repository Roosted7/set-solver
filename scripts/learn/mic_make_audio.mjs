// Test audio for mic.js: a room-noise bed with "set!" shouts at known times plus distractors
// (claps, knocks, card riffles, other spoken words), and loud / quiet speakers.
// Speech comes from espeak-ng (piped through sox to 48 kHz); everything else is synthesised here.
//
// usage: node scripts/learn/mic_make_audio.mjs [outDir]   (default: <main checkout>/scratch/learn-mic)
// writes  mic_room.wav  + mic_room.json    quiet room (pink noise ≈ -56 dBFS rms)
//         mic_noisy.wav + mic_noisy.json   noisy room (pink ≈ -44 dBFS + distant babble)
//         mic_calib.wav + mic_calib.json   2.2 s loop with one "set!" (for the calibration dialog)
// Each .json lists the events: { t: onset (s, first 1 ms block within 40 dB of the clip's peak), kind, word, voice, peakDb, durMs }.
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { SCRATCH } from './mic_lib.mjs';

const SR = 48000;
const OUT = path.resolve(process.argv[2] || SCRATCH);
fs.mkdirSync(OUT, { recursive: true });

let seed = 12345;
const rnd = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const pick = a => a[Math.floor(rnd() * a.length)];
const db = x => 10 ** (x / 20);

function tts(text, voice, speed, pitch) {
  const cmd = `espeak-ng -v ${voice} -s ${speed} -p ${pitch} -a 180 --stdout ${JSON.stringify(text)} | sox -V1 -G -t wav - -t raw -r ${SR} -c 1 -b 16 -e signed-integer -`;
  const b = execSync(cmd, { maxBuffer: 1 << 26 });
  const x = new Float32Array(b.length / 2);
  for (let i = 0; i < x.length; i++) x[i] = b.readInt16LE(2 * i) / 32768;
  return trim(x);
}
// cut to [onset - 20 ms, end + 20 ms] where onset/end = 1 ms blocks within 40 dB of the loudest block
function trim(x) {
  const B = SR / 1000, e = [];
  for (let i = 0; i + B <= x.length; i += B) { let s = 0; for (let j = 0; j < B; j++) s += x[i + j] ** 2; e.push(Math.sqrt(s / B)); }
  const mx = Math.max(...e), thr = mx * 0.01;
  const a = e.findIndex(v => v >= thr), b = e.length - 1 - [...e].reverse().findIndex(v => v >= thr);
  const pad = 20;
  return { x: x.slice(Math.max(0, (a - pad) * B), Math.min(x.length, (b + 1 + pad) * B)), on: Math.min(a, pad) * B, durMs: b - a + 1 };
}
const normPeak = (x, peakDb) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); const g = db(peakDb) / (m || 1); return x.map(v => v * g); };

// ---- synthetic distractors (onset at sample 0) ----
function clap(peakDb) {
  const n = Math.round(0.12 * SR), x = new Float32Array(n), tau = (6 + 10 * rnd()) / 1000;
  let hp = 0, prev = 0;
  for (let i = 0; i < n; i++) {
    const w = gauss(), t = i / SR, env = Math.min(1, t / 0.0006) * Math.exp(-t / tau) + 0.15 * Math.exp(-t / 0.04) * (t > 0.002);
    hp = 0.94 * (hp + w - prev); prev = w;   // high-pass ~450 Hz: claps are bright
    x[i] = hp * env;
  }
  return { x: normPeak(x, peakDb), on: 0, durMs: Math.round(tau * 4000) };
}
function knock(peakDb) {
  const n = Math.round(0.18 * SR), x = new Float32Array(n), modes = Array.from({ length: 3 }, () => [120 + 380 * rnd(), (12 + 25 * rnd()) / 1000, 0.4 + 0.6 * rnd()]);
  for (let i = 0; i < n; i++) {
    const t = i / SR; let v = 0;
    for (const [f, tau, a] of modes) v += a * Math.sin(2 * Math.PI * f * t) * Math.exp(-t / tau);
    if (t < 0.002) v += 0.8 * gauss() * (1 - t / 0.002);
    x[i] = v * Math.min(1, t / 0.0004);
  }
  return { x: normPeak(x, peakDb), on: 0, durMs: 60 };
}
function riffle(peakDb) {
  const L = 0.5 + 0.4 * rnd(), n = Math.round((L + 0.05) * SR), x = new Float32Array(n), k = 30 + Math.floor(25 * rnd());
  for (let c = 0; c < k; c++) {
    const at = Math.round((c / k) * L * SR + gauss() * 0.004 * SR), len = Math.round((0.001 + 0.002 * rnd()) * SR), a = 0.3 + 0.7 * rnd();
    let prev = 0;
    for (let i = 0; i < len && at + i < n; i++) { if (at + i < 0) continue; const w = gauss(); x[at + i] += a * (w - prev) * (1 - i / len); prev = w; }
  }
  return { x: normPeak(x, peakDb), on: 0, durMs: Math.round(L * 1000) };
}

// ---- noise bed ----
function bed(nSamples, rmsDb, babble) {
  const x = new Float32Array(nSamples);
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;   // Paul Kellet's pink filter
  for (let i = 0; i < nSamples; i++) {
    const w = gauss();
    b0 = 0.99886 * b0 + w * 0.0555179; b1 = 0.99332 * b1 + w * 0.0750759; b2 = 0.969 * b2 + w * 0.153852;
    b3 = 0.8665 * b3 + w * 0.3104856; b4 = 0.55 * b4 + w * 0.5329522; b5 = -0.7616 * b5 - w * 0.016898;
    x[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362; b6 = w * 0.115926;
  }
  let s = 0; for (const v of x) s += v * v;
  const g = db(rmsDb) / Math.sqrt(s / nSamples);
  for (let i = 0; i < nSamples; i++) {
    const t = i / SR, mod = db(2 * Math.sin(2 * Math.PI * 0.11 * t) + 1.2 * Math.sin(2 * Math.PI * 0.37 * t + 1));
    x[i] = x[i] * g * mod + db(rmsDb - 8) * (Math.sin(2 * Math.PI * 50 * t) + 0.5 * Math.sin(2 * Math.PI * 100 * t));
  }
  if (babble) {   // distant conversation: a few voices reading sentences, low-passed, at babble.rmsDb
    const lines = ['so I was thinking we could go there tomorrow', 'did you see the game last night', 'pass me the cards please', 'it is your turn now I think', 'we need more chips for the party', 'where did you put the remote'];
    const voices = ['en-us+m3', 'en-gb+f2', 'en-us+f4', 'en+m5'];
    const bb = new Float32Array(nSamples);
    for (const v of voices) {
      let at = Math.round(rnd() * SR);
      while (at < nSamples) {
        const s1 = tts(pick(lines), v, 150 + 40 * rnd(), 30 + 40 * rnd()).x;
        for (let i = 0; i < s1.length && at + i < nSamples; i++) bb[at + i] += s1[i];
        at += s1.length + Math.round((0.3 + 1.5 * rnd()) * SR);
      }
    }
    let lp = 0, e = 0;
    for (let i = 0; i < nSamples; i++) { lp += 0.25 * (bb[i] - lp); bb[i] = lp; e += lp * lp; }
    const gb = db(babble.rmsDb) / Math.sqrt(e / nSamples);
    for (let i = 0; i < nSamples; i++) x[i] += bb[i] * gb;
  }
  return x;
}

function writeWav(file, x) {
  const b = Buffer.alloc(44 + 2 * x.length);
  b.write('RIFF', 0); b.writeUInt32LE(36 + 2 * x.length, 4); b.write('WAVE', 8); b.write('fmt ', 12);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(SR, 24); b.writeUInt32LE(2 * SR, 28);
  b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(2 * x.length, 40);
  let clipped = 0;
  for (let i = 0; i < x.length; i++) { const v = Math.max(-1, Math.min(1, x[i])); if (v !== x[i]) clipped++; b.writeInt16LE(Math.round(v * 32767), 44 + 2 * i); }
  fs.writeFileSync(file, b);
  return clipped;
}

const SET_VOICES = ['en-us+m3', 'en-gb+f3', 'en-us+m1', 'en+f2', 'en-gb+m7', 'en-us+f4', 'en-029+m2', 'en-gb-scotland+f1'];
const WORDS = ['yes', 'no', 'seven', 'wait', 'let', 'sad', 'get', 'ten', 'hello', 'that one', 'sit', 'mine'];

function program(nSet, nLoud, nQuiet, nClap, nKnock, nRiffle, nWord) {
  const list = [
    ...Array(nSet).fill('set'), ...Array(nLoud).fill('set_loud'), ...Array(nQuiet).fill('set_quiet'),
    ...Array(nClap).fill('clap'), ...Array(nKnock).fill('knock'), ...Array(nRiffle).fill('riffle'), ...Array(nWord).fill('word'),
  ];
  for (let i = list.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [list[i], list[j]] = [list[j], list[i]]; }
  return list;
}

function make(name, { kinds, bedDb, babble, levels, start = 3, gap = 2.4, tail = 2 }) {
  const items = [];
  let t = start;
  for (const kind of kinds) {
    let s, word = null, voice = null, peakDb;
    if (kind.startsWith('set')) {
      voice = pick(SET_VOICES); word = pick(['set!', 'set!', 'SET!', 'set']);
      peakDb = levels[kind] + 2 * gauss();
      s = tts(word, voice, 170 + 40 * rnd(), 45 + 35 * rnd());
    } else if (kind === 'word') {
      voice = pick(SET_VOICES); word = pick(WORDS); peakDb = levels.set + 3 * gauss();
      s = tts(word, voice, 160 + 40 * rnd(), 40 + 30 * rnd());
    } else if (kind === 'clap') { peakDb = levels.clap + 3 * gauss(); s = clap(peakDb); }
    else if (kind === 'knock') { peakDb = levels.knock + 3 * gauss(); s = knock(peakDb); }
    else { peakDb = levels.riffle + 3 * gauss(); s = riffle(peakDb); }
    if (kind.startsWith('set') || kind === 'word') s.x = normPeak(s.x, peakDb);
    const at = t + (rnd() - 0.5) * 0.6;
    items.push({ kind, word, voice, peakDb: +peakDb.toFixed(1), durMs: s.durMs, t: +at.toFixed(4), s });
    t += gap;
  }
  const n = Math.round((t + tail) * SR), x = bed(n, bedDb, babble);
  for (const it of items) {
    const o = Math.round(it.t * SR) - it.s.on;
    for (let i = 0; i < it.s.x.length; i++) if (o + i >= 0 && o + i < n) x[o + i] += it.s.x[i];
    delete it.s;
  }
  const clipped = writeWav(path.join(OUT, name + '.wav'), x);
  fs.writeFileSync(path.join(OUT, name + '.json'), JSON.stringify({ sr: SR, durS: n / SR, bedDb, babble, levels, events: items }, null, 1));
  const counts = {}; for (const it of items) counts[it.kind] = (counts[it.kind] || 0) + 1;
  console.log(`${name}.wav  ${(n / SR).toFixed(1)} s  ${JSON.stringify(counts)}  clipped samples: ${clipped}`);
}

const LEVELS = { set: -12, set_loud: -3, set_quiet: -30, clap: -10, knock: -12, riffle: -18 };
make('mic_room', { kinds: program(14, 4, 4, 5, 4, 3, 8), bedDb: -56, levels: LEVELS });
make('mic_noisy', { kinds: program(10, 3, 3, 4, 3, 3, 6), bedDb: -44, babble: { rmsDb: -42 }, levels: LEVELS });
make('mic_calib', { kinds: ['set'], bedDb: -56, levels: LEVELS, start: 0.6, gap: 0.4, tail: 1.2 });   // 2.2 s, played in a loop
