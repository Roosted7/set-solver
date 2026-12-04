// Microphone: hears the player shout "SET!" and reports the moment the shout started
// (contract: docs/LEARN_MODE.md §4).
//
// Pipeline: own getUserMedia stream → AudioWorklet (ScriptProcessor fallback) resampling to 16 kHz →
// main thread: OnsetDetector (10 ms frames, band levels over an adaptive noise floor, 4 s ring buffer)
// reports an onset as soon as a sound rises, then asks for a decision when the sound is over or
// ≤ 320 ms after its start → voice.scoreClip on the clip the model expects (+ the calibration's
// embedding, loudness and duration) → onVoice events. Until the voice model is loaded (or when it
// fails or is too slow) the decision uses the burst shape alone (duration, voicing, sustain, an "s" at
// the start). Onsets inside the app's own sound (sound.audioBusyUntil) are dropped.
//
// Timing: every 16 kHz sample has an exact AudioContext frame position (the resampler has no group
// delay; quanta the engine skips are filled with silence). Frames are mapped to performance.now() by
// the earliest arrival of the capture messages (a running minimum, so main-thread jank never leaks in)
// minus the input latency the browser reports. Intervals between onsets are sample-exact; the absolute
// offset is good to roughly ±10-20 ms.
//
// iOS Safari: the AudioContext is created and resumed synchronously inside the user gesture (before the
// first await). While the mic is open iOS switches the audio session to play-and-record, which can make
// the app's own sound (speech, beeps) noticeably quieter until the mic is closed again.
// AudioWorklet needs a secure context (https or localhost) — so does getUserMedia.

import { audioBusyUntil } from './sound.js';

export const MIC_SR = 16000;
const HOP = 160, WIN = 256;                 // 10 ms hop, 16 ms window
const RING = MIC_SR * 4;                    // 4 s of audio
const FH = 512;                             // frames of per-frame history (5 s)
const BANDS = [[2, 16], [16, 48], [48, 126]];   // FFT bins (62.5 Hz): 125 Hz-1 kHz, 1-3 kHz, 3-7.9 kHz
const NB = BANDS.length;
const CAL_KEY = 'set.voice.calib.v1', SKIP_KEY = 'set.voice.calibSkipped.v1', LAT_KEY = 'set.voice.latencyMs';
const DEFAULT_CLIP = { n: 16000, off: 2400 }, DEFAULT_THR = { p: 0.5, pCalibrated: 0.35, sim: 0.6 };

// Tuning. Levels are dB of the mean square (a full-scale sine is -3 dB).
export const MIC_PARAMS = {
  warmMs: 400,          // no onsets until the noise floor has settled
  trigDb: 12,           // full-band rise over the noise floor (or the recent minimum) that starts a sound
  bandTrigDb: 16,       // the same in any one band (catches the "s" of "set" in the 3-8 kHz band)
  lowDb: 6,             // backtrack threshold: the sound started where it first rose this far
  offDb: 8,             // still sounding while this far above the floor the sound rose from
  minAbsDb: -60,        // never trigger on anything quieter than this
  hangMs: 110,          // this much quiet ends a sound (bridges the closure before the final "t")
  minDecideMs: 160, decideMs: 320,   // decide when the sound is over (≥ min) or at decideMs at the latest
  backMs: 300,          // furthest backtrack from the trigger frame to the start of the sound
  retrigMs: 250, retrigPeakDb: 10,   // a new onset inside a still-ringing sound: ≥ 250 ms on and nearly as loud
  maxEventMs: 3000,
  busyPreMs: 20, busyPostMs: 150,    // own sound: ignore onsets in [start - pre, audioBusyUntil + post]
  modelTimeoutMs: 80,   // scoreClip slower than this → decide on the burst shape (keeps the decision < 400 ms)
};

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const cosine = (a, b) => {
  if (!a || !b || a.length !== b.length) return null;
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / Math.sqrt(na * nb || 1);
};

// fill out[have..] with room tone (audio from before the clip), crossfading over the last 5 ms
function padWithTone(out, have, tone) {
  const need = out.length - have;
  if (need > 0 && tone.length >= 160) {
    const F = Math.min(80, have), T = j => tone[j % tone.length];
    for (let i = 0; i < F; i++) { const w = (i + 1) / (F + 1), j = have - F + i; out[j] = out[j] * (1 - w) + T(i) * w; }
    for (let i = 0; i < need; i++) out[have + i] = T(F + i);
  }
  return out;
}
// the clip a live decision would have scored, cut from stored calibration audio (raw, onset at rawOff),
// for the current model's clip shape: real audio up to the decision time, room tone after it
function calibClip(c, spec) {
  const raw = decClip(c.raw || c.clip), rawOff = c.raw ? c.rawOff : DEFAULT_CLIP.off;
  const s = rawOff - spec.off, upto = rawOff + Math.round(c.decideMs ?? MIC_PARAMS.decideMs) * MIC_SR / 1000;
  const out = new Float32Array(spec.n), have = clamp(Math.min(raw.length, upto) - s, 0, spec.n);
  for (let i = 0; i < have; i++) out[i] = s + i >= 0 ? raw[s + i] : 0;
  return padWithTone(out, have, raw.subarray(0, Math.max(0, s)));
}

// ---------- resampling (also runs inside the AudioWorklet: keep it self-contained) ----------
// Windowed-sinc low-pass + resample to outRate with 64 precomputed fractional phases; works for 44.1,
// 48 kHz or anything else. Output sample n sits exactly at input position n·step (no delay to correct).
export class Resampler {
  constructor(inRate, outRate) {
    const step = this.step = inRate / outRate, fc = 0.45 / step, R = this.R = 64;
    const half = this.half = Math.ceil(8 / (2 * fc)), L = 2 * half;
    this.tab = new Float32Array(R * L);
    for (let p = 0; p < R; p++) {
      let s = 0;
      for (let j = 0; j < L; j++) {
        const x = j - half + 1 - p / R, a = 2 * Math.PI * fc * x;
        const w = Math.abs(x) < half ? 0.42 + 0.5 * Math.cos(Math.PI * x / half) + 0.08 * Math.cos(2 * Math.PI * x / half) : 0;
        s += this.tab[p * L + j] = (x === 0 ? 1 : Math.sin(a) / a) * w;
      }
      for (let j = 0; j < L; j++) this.tab[p * L + j] /= s;
    }
    this.buf = new Float32Array(16384); this.base = -half; this.len = half;   // buf[0] = input index base; zeros before the start
    this.n = 0;
  }
  process(x, emit) {
    if (this.len + x.length > this.buf.length) { const b = new Float32Array(2 * (this.len + x.length)); b.set(this.buf.subarray(0, this.len)); this.buf = b; }
    this.buf.set(x, this.len); this.len += x.length;
    const { step, half, R, tab, buf } = this, L = 2 * half;
    for (;;) {
      const u = this.n * step; let i0 = Math.floor(u), p = Math.round((u - i0) * R);
      if (p === R) { i0++; p = 0; }
      if (i0 + half - this.base >= this.len) break;
      const o = i0 - half + 1 - this.base, t = p * L;
      let s = 0;
      for (let j = 0; j < L; j++) s += buf[o + j] * tab[t + j];
      emit(s); this.n++;
    }
    const keep = Math.floor(this.n * step) - half - this.base;
    if (keep > 4096) { buf.copyWithin(0, keep, this.len); this.len -= keep; this.base += keep; }
  }
}

const WORKLET_SRC = `${Resampler.toString()}
registerProcessor('set-mic', class extends AudioWorkletProcessor {
  constructor() {
    super(); this.rs = new Resampler(sampleRate, ${MIC_SR}); this.f0 = -1; this.next = -1; this.gap = 0; this.on = true;
    this.out = new Float32Array(${HOP}); this.m = 0; this.zero = new Float32Array(128);
    this.emit = y => {
      this.out[this.m++] = y;
      if (this.m === ${HOP}) {
        this.port.postMessage({ x: this.out, f: this.end, f0: this.f0, step: this.rs.step, gap: this.gap }, [this.out.buffer]);
        this.out = new Float32Array(${HOP}); this.m = 0;
      }
    };
    this.port.onmessage = e => { if (e.data === 'stop') this.on = false; };
  }
  process(inputs) {
    if (this.f0 < 0) this.f0 = this.next = currentFrame;
    // quanta the engine didn't run us for (it happens around start-up): silence, so that 16 kHz sample n
    // always sits at context frame f0 + n·step
    let g = Math.min(currentFrame - this.next, 10 * sampleRate);
    if (g > 0) this.gap += g;
    for (; g > 0; g -= 128) { this.end = currentFrame; this.rs.process(g >= 128 ? this.zero : this.zero.subarray(0, g), this.emit); }
    const inp = inputs[0], x = inp && inp.length ? inp[0] : this.zero;   // no input yet: keep the timeline going
    this.end = this.next = currentFrame + x.length;
    this.rs.process(x, this.emit);
    return this.on;
  }
});`;

// ---------- FFT (radix 2, in place) ----------
function makeFFT(N) {
  const bits = Math.log2(N), rev = new Uint16Array(N), cs = new Float32Array(N / 2), sn = new Float32Array(N / 2);
  for (let i = 0; i < N; i++) { let r = 0; for (let k = 0; k < bits; k++) r |= ((i >> k) & 1) << (bits - 1 - k); rev[i] = r; }
  for (let i = 0; i < N / 2; i++) { cs[i] = Math.cos(2 * Math.PI * i / N); sn[i] = -Math.sin(2 * Math.PI * i / N); }
  return (re, im) => {
    for (let i = 0; i < N; i++) {
      const r = rev[i];
      if (r > i) { let t = re[i]; re[i] = re[r]; re[r] = t; t = im[i]; im[i] = im[r]; im[r] = t; }
    }
    for (let size = 2; size <= N; size <<= 1) {
      const h = size >> 1, st = N / size;
      for (let i = 0; i < N; i += size) for (let j = 0; j < h; j++) {
        const wr = cs[j * st], wi = sn[j * st], a = i + j, b = a + h;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  };
}

// ---------- onset detection (pure: also used by the Node tests in scripts/learn/mic_*.mjs) ----------
// push() 16 kHz samples. Callbacks (synchronous, from inside push):
//   onOnset(ev)   a sound started: ev.n0 = sample index of its start
//   onDecide(ev)  time to judge it: ev.feat = burst features so far (≤ decideMs after the start)
//   onEnd(ev)     the sound is over: ev.endFeat = final features
export class OnsetDetector {
  constructor(params = {}) {
    this.P = { ...MIC_PARAMS, ...params };
    this.ring = new Float32Array(RING); this.n = 0; this.k = 0;
    this.fft = makeFFT(WIN); this.re = new Float32Array(WIN); this.im = new Float32Array(WIN);
    this.hann = Float32Array.from({ length: WIN }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / WIN));
    this.norm = 2 / (WIN * this.hann.reduce((a, w) => a + w * w, 0));   // bin power → mean square
    this.band = new Int8Array(WIN / 2).fill(-1);
    BANDS.forEach(([a, b], i) => { for (let j = a; j < b; j++) this.band[j] = i; });
    this.lv = new Float32Array(FH).fill(-120); this.bd = new Float32Array(FH * NB).fill(-120);
    this.floor = null; this.ev = null; this.prev = null; this.ids = 0; this.levelDb = -120;
    this.onOnset = this.onDecide = this.onEnd = null;
  }

  push(x) {
    for (let i = 0; i < x.length; i++) this.ring[(this.n + i) % RING] = x[i];
    this.n += x.length;
    while (this.k * HOP + WIN <= this.n) this._frame(this.k++);
  }

  // samples [a, b) of the absolute timeline (zeros where not available)
  read(a, b, dst = new Float32Array(Math.max(0, b - a))) {
    const lo = Math.max(0, this.n - RING);
    for (let i = a; i < b; i++) dst[i - a] = i >= lo && i < this.n ? this.ring[i % RING] : 0;
    return dst;
  }

  // The clip the voice model expects: len samples with the onset at `off`. Audio that hasn't arrived yet
  // (the decision comes before the clip is full) is filled with room tone from just before the clip,
  // i.e. what the model would most likely have heard after a short shout. `upto`: use audio only up to
  // this sample (the calibration cuts its clip as a live decision would have seen it).
  clip(n0, len = DEFAULT_CLIP.n, off = DEFAULT_CLIP.off, upto = this.n) {
    const s = n0 - off, have = clamp(Math.min(this.n, upto) - s, 0, len), out = new Float32Array(len);
    this.read(s, s + have, out);
    const need = len - have, lo = Math.max(0, this.n - RING, s - need - 80);
    return padWithTone(out, have, this.read(lo, s));
  }

  _lv(k) { return this.lv[k % FH]; }
  _bd(k, b) { return this.bd[(k % FH) * NB + b]; }
  // frame k is this far above `base` ([full, band0..]) in full band or any band
  _rise(k, base) {
    const pen = this.P.bandTrigDb - this.P.trigDb;   // single bands need a few dB more (fewer bins, noisier)
    let r = this._lv(k) - base[0];
    for (let b = 0; b < NB; b++) r = Math.max(r, this._bd(k, b) - base[b + 1] - pen);
    return r;
  }

  _frame(k) {
    const P = this.P, re = this.re, im = this.im, s0 = k * HOP, h = k % FH;
    let m = 0;
    for (let i = 0; i < WIN; i++) m += (re[i] = this.ring[(s0 + i) % RING]);
    m /= WIN;
    for (let i = 0; i < WIN; i++) { re[i] = (re[i] - m) * this.hann[i]; im[i] = 0; }
    this.fft(re, im);
    let tot = 0; const bands = [0, 0, 0];
    for (let j = 2; j < 126; j++) { const p = re[j] * re[j] + im[j] * im[j]; tot += p; bands[this.band[j]] += p; }
    const db = v => 10 * Math.log10(v * this.norm + 1e-12);
    const L = this.lv[h] = this.levelDb = db(tot), cur = [L];
    for (let b = 0; b < NB; b++) cur.push(this.bd[h * NB + b] = db(bands[b]));

    // adaptive noise floor (dB): follows quiet frames quickly, loud ones slowly (~2.5 s), and not at all
    // during the first second of a sound, so a shout doesn't raise it
    const warm = k < P.warmMs / 10;
    if (!this.floor) this.floor = cur.slice();
    else {
      const frozen = this.ev && k - this.ev.k0 < 100;
      for (let i = 0; i <= NB; i++) {
        const d = cur[i] - this.floor[i];
        this.floor[i] += warm ? 0.2 * d : d < 0 ? 0.12 * d : frozen ? 0 : 0.004 * d;
      }
    }
    if (warm) return;

    // base = the floor, or the minimum of the last 120 ms if higher (a new sound inside a ringing one)
    const base = new Array(NB + 1);
    for (let i = 0; i <= NB; i++) {
      let mn = Infinity;
      for (let j = k - 12; j < k; j++) mn = Math.min(mn, i ? this._bd(j, i - 1) : this._lv(j));
      base[i] = Math.max(this.floor[i], mn);
    }
    const trig = this._rise(k, base) >= P.trigDb && L >= P.minAbsDb;

    const ev = this.ev;
    if (ev) {
      if (this._rise(k, ev.base) >= P.offDb) ev.last = k;
      if (L > ev.peak) { ev.peak = L; ev.peakK = k; }
      const age = k - ev.k0, quiet = k - ev.last;
      if (!ev.decided && ((quiet >= P.hangMs / 10 && age >= P.minDecideMs / 10) || age >= P.decideMs / 10)) this._decide(ev, k);
      const retrig = ev.decided && trig && age >= P.retrigMs / 10 && L >= ev.peak - P.retrigPeakDb;
      if (quiet < P.hangMs / 10 && age < P.maxEventMs / 10 && !retrig) return;
      this._end(ev, k);
      if (!retrig) return;
      let kMin = k - 1;   // the new sound starts after the dip between the two
      for (let j = k - 12; j < k; j++) if (this._lv(j) < this._lv(kMin)) kMin = j;
      this._start(k, base, Math.max(kMin, ev.k0 + 1));
    } else if (trig) {
      const p = this.prev;
      this._start(k, base, p ? p.last + 1 : 0);
    }
  }

  _start(k, base, lo) {
    let j = k;
    lo = Math.max(lo, k - this.P.backMs / 10, k - FH + 2);
    while (j - 1 >= lo && this._rise(j - 1, base) >= this.P.lowDb) j--;
    const ev = this.ev = { id: ++this.ids, k0: j, kTrig: k, n0: this._refine(j, k), base, floor: this.floor[0], floorB: this.floor.slice(), peak: this._lv(k), peakK: k, last: k, decided: false };
    this.onOnset?.(ev);
  }

  // Sub-frame start: first 2 ms block of the pre-emphasised signal clearly (9 dB) above the blocks before it.
  _refine(k0, kTrig) {
    const B = 32, a = k0 * HOP - 384, nb = (384 + WIN) / B, x = this.read(a - 1, k0 * HOP + WIN), e = [];
    for (let b = 0; b < nb; b++) {
      let s = 0;
      for (let i = 1 + b * B; i <= (b + 1) * B; i++) { const d = x[i] - 0.95 * x[i - 1]; s += d * d; }
      e.push(s);
    }
    const ref = e.slice(0, 10).sort((p, q) => p - q)[5], thr = ref * 8 + 1e-12;
    for (let b = 10; b < nb - 1; b++) if (e[b] > thr && e[b + 1] > thr) return a + b * B;
    return Math.min(k0 * HOP + WIN / 2, kTrig * HOP + WIN);
  }

  // Burst features of event ev up to frame k.
  features(ev, k) {
    const last = Math.min(ev.last, k);
    let sus = 0, sib = 0;
    for (let j = ev.k0; j <= last; j++) if (this._lv(j) >= ev.peak - 10) sus++;
    // sibilant start (the "s" of "set"): 3-8 kHz band at least as loud as 125-1000 Hz and well above its floor
    for (let j = ev.k0; j <= Math.min(last, ev.k0 + 15); j++) {
      const hf = this._bd(j, 2);
      if (hf - this._bd(j, 0) >= -3 && hf - ev.floorB[3] >= 10) sib++;
    }
    const a = ev.n0, b = Math.max(a + HOP, last * HOP + WIN / 2 + HOP / 2), x = this.read(a, b);
    let e = 0; for (let i = 0; i < x.length; i++) e += x[i] * x[i];
    return {
      durMs: Math.round((b - a) / MIC_SR * 1000), ended: k - ev.last >= this.P.hangMs / 10,
      peakDb: +ev.peak.toFixed(1), floorDb: +ev.floor.toFixed(1), peakExcess: +(ev.peak - ev.floor).toFixed(1),
      rmsDb: +(10 * Math.log10(e / x.length + 1e-12)).toFixed(1),
      sustainMs: sus * 10, voicedMs: this._voiced(ev.k0, last, ev.peak - 25) * 20, sibilantMs: sib * 10,
      attackMs: (ev.peakK - ev.k0) * 10, endN: last * HOP + WIN / 2 + HOP / 2,
    };
  }

  // Voiced frames (every 2nd frame): normalised autocorrelation has a peak ≥ 0.5 at a pitch of 70-615 Hz.
  // Shouts have a vowel; claps, knocks, card riffles and most bangs don't.
  _voiced(k0, k1, minLv) {
    const N = 320, T0 = 26, T1 = 230, x = this._vb ||= new Float32Array(N + T1 + 1);
    let cnt = 0;
    for (let k = k0; k <= k1; k += 2) {
      if (this._lv(k) < minLv) continue;
      const a = k * HOP + WIN / 2 - N / 2;
      this.read(a, a + x.length, x);
      let m = 0; for (let i = 0; i < x.length; i++) m += x[i];
      m /= x.length; for (let i = 0; i < x.length; i++) x[i] -= m;
      let e0 = 0; for (let i = 0; i < N; i++) e0 += x[i] * x[i];
      let eT = 0; for (let i = T0 - 1; i < T0 - 1 + N; i++) eT += x[i] * x[i];
      let best = 0, r1 = 0, r2 = 0;
      for (let t = T0 - 1; t <= T1; t++) {
        if (t > T0 - 1) eT += x[t + N - 1] * x[t + N - 1] - x[t - 1] * x[t - 1];
        let c = 0; for (let i = 0; i < N; i++) c += x[i] * x[i + t];
        const r = c / Math.sqrt(e0 * eT + 1e-20);
        if (t >= T0 + 1 && r1 > r2 && r1 >= r && r1 > best) best = r1;   // local maximum at t-1
        r2 = r1; r1 = r;
      }
      if (best >= 0.5) cnt++;
    }
    return cnt;
  }

  _decide(ev, k) { ev.decided = true; ev.decideK = k; ev.feat = this.features(ev, k); this.onDecide?.(ev); }
  _end(ev, k) {
    if (!ev.decided) this._decide(ev, k);
    ev.endFeat = this.features(ev, k); this.prev = ev; this.ev = null;
    this.onEnd?.(ev);
  }
}

// ---------- the decision (pure) ----------
// f: burst features; m: {p, emb} from the voice model or null (not loaded → burst shape only);
// cal: stored calibration or null; thr: VOICE_THRESHOLDS.
export function decideShout(f, m, cal, thr = DEFAULT_THR, sim = cosine) {
  const durMin = cal ? clamp(0.45 * cal.durationMs, 90, 250) : m ? 80 : 110;
  const durMax = cal ? clamp(2.5 * cal.durationMs + 150, 600, 1500) : 900;
  const durOk = f.durMs >= durMin && (!f.ended || f.durMs <= durMax);
  const loudOk = !cal || f.peakDb >= cal.peak - 20;
  const voiceOk = f.voicedMs >= (m ? 20 : 40), susOk = f.sustainMs >= (m ? 30 : 50);
  const why = [!durOk && `dur ${f.durMs}`, !loudOk && `quiet ${f.peakDb}`, !voiceOk && `unvoiced ${f.voicedMs}`, !susOk && `short ${f.sustainMs}`].filter(Boolean);
  if (!m) {
    // no model: also insist on the "s" at the start (rejects most other words and all distant chatter we tried)
    const sibOk = !(f.sibilantMs < (cal?.sibilantMs != null ? clamp(0.5 * cal.sibilantMs, 10, 30) : 30));
    if (!sibOk) why.push(`no s ${f.sibilantMs}`);
    const ok = durOk && loudOk && voiceOk && susOk && sibOk;
    return { shout: ok, p: ok ? 0.7 : 0.15, sim: null, src: 'energy', why };
  }
  const s = m.emb && cal?.emb ? sim(m.emb, cal.emb) : null;
  const plain = m.p >= thr.p;
  const calOk = !!cal && m.p >= thr.pCalibrated && loudOk && durOk && (s === null || s >= thr.sim);
  const burst = f.durMs >= 80 && (voiceOk || m.p >= 0.9) && susOk;   // lenient: the model has the say
  if (!plain && !calOk) why.push(`p ${m.p.toFixed(2)}${s === null ? '' : ` sim ${s.toFixed(2)}`}`);
  return { shout: burst && (plain || calOk), p: m.p, sim: s, src: 'model', why };
}

// ---------- audio clock → performance.now() ----------
// offset = arrival time of a capture message - the context time of its last frame. Its minimum over the
// last ~8 s is the true offset plus a constant (messaging is never faster than real time).
class Clock {
  constructor(sr) { this.sr = sr; this.reset(); this.lags = []; }
  reset() { this.blocks = []; this.cur = Infinity; this.t0 = -1e9; this.high = 0; }
  add(now, frame) {
    const off = now - frame / this.sr * 1000, est = this.offset();
    if (est < Infinity) { this.lags.push(off - est); if (this.lags.length > 300) this.lags.shift(); }
    this.high = off > est + 150 ? this.high + 1 : 0;
    if (this.high >= 25) { this.reset(); this.t0 = now; }   // context was suspended or restarted: frames jumped
    this.cur = Math.min(this.cur, off);
    if (now - this.t0 >= 1000) {
      if (this.cur < Infinity) this.blocks.push(this.cur);
      if (this.blocks.length > 8) this.blocks.shift();
      this.cur = Infinity; this.t0 = now;
    }
  }
  offset() { return Math.min(this.cur, ...this.blocks); }
  // how much later than the earliest arrival the audio reaches the main thread (p50/p90/max, ms)
  lag() { const s = [...this.lags].sort((a, b) => a - b), q = p => +(s[Math.floor(p * (s.length - 1))] ?? 0).toFixed(1); return { p50: q(0.5), p90: q(0.9), max: q(1) }; }
  toPerf(frame) { return frame / this.sr * 1000 + this.offset(); }
}

// ---------- live state ----------
const listeners = new Set();
const emit = ev => { for (const cb of [...listeners]) { try { cb(ev); } catch (e) { console.error(e); } } };
let M = null;              // live capture state while enabled
let calib;                 // stored calibration (undefined = not loaded yet, null = none)
let V = null, voiceState = 'none', voiceLoad = null;
let level = 0, scoreChain = Promise.resolve();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const lsGet = k => { try { return globalThis.localStorage?.getItem(k) ?? null; } catch { return null; } };
const lsSet = (k, v) => { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} };
const clipSpec = () => ({ n: V?.CLIP_SAMPLES || DEFAULT_CLIP.n, off: V?.ONSET_OFFSET ?? DEFAULT_CLIP.off });
const thresholds = () => ({ ...DEFAULT_THR, ...(V?.VOICE_THRESHOLDS || {}) });

function startVoice() {
  if (voiceLoad) return voiceLoad;
  voiceState = 'loading';
  return voiceLoad = (async () => {
    try {
      V = await import('./voice.js');
      if (V.VOICE_SR && V.VOICE_SR !== MIC_SR) throw new Error(`voice model wants ${V.VOICE_SR} Hz`);
      await V.loadVoice();
      voiceState = 'ready';
      refreshCalibEmbedding();
    } catch (e) { console.warn('mic: voice model unavailable, deciding on the burst shape alone', e); voiceState = 'failed'; }
  })();
}

// one model run at a time; null when it fails or takes longer than timeoutMs
function score(clip, timeoutMs = 0) {
  const run = scoreChain.then(() => V.scoreClip(clip)).catch(e => { console.warn('mic: scoreClip failed', e); return null; });
  scoreChain = run.then(() => {});
  return timeoutMs ? Promise.race([run, sleep(timeoutMs).then(() => null)]) : run;
}

// ---------- calibration storage ----------
const encClip = f => {
  const b = new Uint8Array(f.length * 2), v = new DataView(b.buffer);
  for (let i = 0; i < f.length; i++) v.setInt16(2 * i, clamp(Math.round(f[i] * 32767), -32768, 32767), true);
  let s = ''; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192));
  return btoa(s);
};
const decClip = s => {
  const bin = atob(s), v = new DataView(new ArrayBuffer(bin.length)), out = new Float32Array(bin.length / 2);
  for (let i = 0; i < bin.length; i++) v.setUint8(i, bin.charCodeAt(i));
  for (let i = 0; i < out.length; i++) out[i] = v.getInt16(2 * i, true) / 32767;
  return out;
};
function loadCalib() {
  if (calib !== undefined) return calib;
  calib = null;
  try {
    const c = JSON.parse(lsGet(CAL_KEY) || 'null');
    if (c && Number.isFinite(c.peak) && Number.isFinite(c.durationMs)) calib = { ...c, emb: c.emb ? Float32Array.from(c.emb) : null };
  } catch {}
  return calib;
}
function saveCalib(c) {
  calib = c;
  lsSet(CAL_KEY, c ? JSON.stringify({ ...c, emb: c.emb ? Array.from(c.emb, x => +x.toFixed(5)) : null }) : null);
  if (M?.det) applyCalib(M.det);
}
// the stored clip is re-embedded whenever the model loads, so a retrained model never compares
// against an embedding from an older one
async function refreshCalibEmbedding() {
  const c = loadCalib();
  if (!(c?.raw || c?.clip) || voiceState !== 'ready') return;
  const r = await score(calibClip(c, clipSpec()));
  if (r && calib === c) saveCalib({ ...c, emb: r.emb || null, p: r.p });
}
// tune the detector to this player: trigger relative to how far above the room their shout was
function applyCalib(det) {
  const P = { ...MIC_PARAMS }, c = loadCalib();
  if (c) {
    P.trigDb = clamp(c.peak - c.noiseFloor - 22, 9, 18); P.bandTrigDb = P.trigDb + 4;
    P.minAbsDb = Math.max(MIC_PARAMS.minAbsDb, c.peak - 30);
  }
  det.P = P;
}

// ---------- public API ----------
// Call from a user gesture. calibrate: 'ask' (offer the one-"SET!" calibration if none is stored and it
// wasn't skipped before), 'force' (always), 'never'.
// Dev options: capture: 'script' forces the ScriptProcessor path; model: false never loads the voice model;
// sampleRate forces the context rate (tests of the 44.1 kHz path).
export async function enableMic({ calibrate = 'ask', capture = 'auto', model = true, sampleRate } = {}) {
  if (M) {
    const r = await M.ready;
    if (!r.ok) return r;
    return { ok: true, calibrated: calibrate === 'force' ? await runCalibration() : !!loadCalib() };
  }
  // inside the gesture, before any await: create and resume the context (iOS)
  let ctx;
  try { ctx = new (globalThis.AudioContext || globalThis.webkitAudioContext)(sampleRate ? { sampleRate } : undefined); ctx.resume().catch(() => {}); }
  catch (e) { return { ok: false, calibrated: false, error: 'No Web Audio: ' + e.message }; }
  const m = M = { ctx, live: false, busy: [], busyLast: 0, pollPrev: performance.now(), dialog: null, cleanup: [] };
  m.ready = setup(m, capture, model);
  const r = await m.ready;
  if (!r.ok) return r;
  const want = calibrate === 'force' || (calibrate === 'ask' && !loadCalib() && !lsGet(SKIP_KEY));
  return { ok: true, calibrated: want ? await runCalibration() : !!loadCalib() };
}

async function setup(m, capture, model) {
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('microphone needs https');
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false } });
    m.stream = stream; m.track = stream.getAudioTracks()[0];
    if (M !== m) throw new Error('disabled');
    const st = m.track.getSettings?.() || {};
    try { m.src = m.ctx.createMediaStreamSource(stream); }
    catch (e) {
      // a context whose rate differs from the mic's may refuse the source (Firefox): recreate it at the
      // mic's rate (allowed now: the page had a gesture and is capturing)
      if (!st.sampleRate) throw e;
      m.ctx.close().catch(() => {});
      m.ctx = new (globalThis.AudioContext || globalThis.webkitAudioContext)({ sampleRate: st.sampleRate });
      m.ctx.resume().catch(() => {});
      m.src = m.ctx.createMediaStreamSource(stream);
    }
    const ctx = m.ctx;
    const lat = st.latency, extra = +lsGet(LAT_KEY) || 0;
    m.inLatMs = (lat > 0 && lat < 0.5 ? lat * 1000 : 20) + extra;   // mic → capture buffer; tunable via localStorage
    m.clock = new Clock(ctx.sampleRate);
    m.det = new OnsetDetector(); applyCalib(m.det);
    wire(m);
    await setupCapture(m, capture);
    if (M !== m) throw new Error('disabled');
    if (model) startVoice();
    const resume = () => { if (M === m && ctx.state !== 'running' && ctx.state !== 'closed') ctx.resume().catch(() => {}); };
    ctx.onstatechange = () => { m.clock.reset(); resume(); };
    for (const [tgt, evn] of [[document, 'visibilitychange'], [window, 'pointerdown'], [window, 'keydown']]) {
      tgt.addEventListener(evn, resume); m.cleanup.push(() => tgt.removeEventListener(evn, resume));
    }
    m.track.addEventListener('ended', () => { if (M === m) { console.warn('mic: track ended'); disableMic(); } });
    m.live = true;
    return { ok: true };
  } catch (e) {
    if (M === m) disableMic(); else m.stream?.getTracks().forEach(t => t.stop());
    return { ok: false, calibrated: false, error: e?.name && e.name !== 'Error' ? `${e.name}: ${e.message}` : String(e?.message || e) };
  }
}

async function setupCapture(m, mode) {
  const ctx = m.ctx;
  m.sink = ctx.createGain(); m.sink.gain.value = 0; m.sink.connect(ctx.destination);   // keeps the node pulled; silent
  if (mode !== 'script' && ctx.audioWorklet && globalThis.AudioWorkletNode) {
    try {
      const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: 'text/javascript' }));
      try { await ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
      m.node = new AudioWorkletNode(ctx, 'set-mic', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1], channelCount: 1, channelCountMode: 'explicit' });
      m.node.port.onmessage = e => { m.gap = e.data.gap; ingest(m, e.data.x, e.data.f, e.data.f0, e.data.step); };
      m.src.connect(m.node).connect(m.sink);
      m.backend = 'worklet';
      return;
    } catch (e) { console.warn('mic: AudioWorklet unavailable, using ScriptProcessor', e); }
  }
  const sp = m.node = ctx.createScriptProcessor(2048, 1, 1), rs = new Resampler(ctx.sampleRate, MIC_SR);
  let frames = 0;
  sp.onaudioprocess = e => {
    const x = e.inputBuffer.getChannelData(0), out = [];
    frames += x.length; rs.process(x, y => out.push(y));
    ingest(m, Float32Array.from(out), frames, 0, rs.step);
  };
  m.src.connect(sp).connect(m.sink);
  m.backend = 'script';
}

// context frame of 16 kHz sample n → performance.now()
const toPerf = (m, n) => m.clock.toPerf(m.f0 + n * m.step) - m.inLatMs;

function ingest(m, x, frameEnd, f0, step) {
  if (M !== m) return;
  const now = performance.now();
  m.clock.add(now, frameEnd); m.f0 = f0; m.step = step;
  pollBusy(m, now);
  m.det.push(x);
  const v = clamp((m.det.levelDb + 66) / 60, 0, 1);
  level = v > level ? v : 0.85 * level + 0.15 * v;
  if (m.dialog) m.dialog.tick();
}

// Own-sound windows. A new one starts after the previous poll at the earliest, so taking that poll's time
// as its start never lets the app hear itself, even when the main thread was busy for a while.
function pollBusy(m, now) {
  const bu = audioBusyUntil();
  if (bu > m.busyLast) {
    if (m.busyLast <= m.pollPrev || !m.busy.length) m.busy.push({ s: m.pollPrev, e: bu });
    else m.busy[m.busy.length - 1].e = bu;
    m.busyLast = bu;
    if (m.busy.length > 8) m.busy.shift();
  }
  m.pollPrev = now;
}
const busyAt = (m, t) => m.busy.some(b => t >= b.s - m.det.P.busyPreMs && t <= b.e + m.det.P.busyPostMs);

function wire(m) {
  const det = m.det;
  det.onOnset = ev => {
    ev.t = toPerf(m, ev.n0);
    if (m.dialog) return;                              // the calibration takes this sound, the game doesn't
    if (busyAt(m, ev.t)) { ev.ignored = true; return; }
    ev.emitted = true;
    emit({ type: 'onset', t: ev.t });
  };
  det.onDecide = ev => { if (ev.emitted) judge(m, ev); };
  det.onEnd = ev => m.dialog?.onEnd(ev);
}

async function judge(m, ev) {
  const f = ev.feat, c = clipSpec();
  let res = null;
  if (voiceState === 'ready') res = await score(m.det.clip(ev.n0, c.n, c.off), m.det.P.modelTimeoutMs);
  if (M !== m) return;
  const d = decideShout(f, res && Number.isFinite(res.p) ? res : null, loadCalib(), thresholds(), V?.similarity || cosine);
  const extra = { src: d.src, why: d.why.join(', '), durMs: f.durMs, peakDb: f.peakDb, voicedMs: f.voicedMs, sibilantMs: f.sibilantMs, ms: res?.ms,
    lat: Math.round(performance.now() - ev.t), audioMs: Math.round((m.det.n - ev.n0) / 16) };
  emit(d.shout ? { type: 'shout', t: ev.t, p: d.p, sim: d.sim ?? 0, ...extra } : { type: 'reject', t: ev.t, p: d.p, ...extra });
}

export function disableMic() {
  const m = M; if (!m) return;
  M = null; level = 0;
  m.dialog?.close(false);
  try { m.node?.port?.postMessage('stop'); } catch {}
  try { m.src?.disconnect(); m.node?.disconnect(); m.sink?.disconnect(); } catch {}
  m.stream?.getTracks().forEach(t => t.stop());
  m.ctx?.close().catch(() => {});
  m.cleanup.forEach(f => f());
  try { if (navigator.audioSession) navigator.audioSession.type = 'auto'; } catch {}   // iOS: back to normal output volume
}
export const micEnabled = () => !!M?.live;
export async function recalibrate() {
  if (!M) return enableMic({ calibrate: 'force' });
  const r = await M.ready;
  return r.ok ? { ok: true, calibrated: await runCalibration() } : r;
}
export const micLevel = () => level;
// debugging / tests: capture path, clock, levels
export const micInfo = () => M && {
  backend: M.backend, sampleRate: M.ctx.sampleRate, gapFrames: M.gap, inLatMs: M.inLatMs, offsetMs: M.clock?.offset(), lagMs: M.clock?.lag(), voice: voiceState,
  calibrated: !!loadCalib(), floorDb: M.det?.floor?.[0], levelDb: M.det?.levelDb, params: M.det?.P, n: M.det?.n,
};
export const forgetCalibration = () => { saveCalib(null); lsSet(SKIP_KEY, null); };

// cb(ev): {type:'onset', t} as soon as a sound starts,
//         then {type:'shout', t, p, sim} or {type:'reject', t, p} once it has been checked (≤ ~0.4 s later).
// t is the performance.now() time of the start of the sound. Extra fields (src, why, durMs, lat...) are for debugging.
export function onVoice(cb) { listeners.add(cb); return () => listeners.delete(cb); }

// dev helper (also handy in the simulator): pretend the player shouted now
export function fakeShout() {
  const t = performance.now();
  for (const cb of listeners) cb({ type: 'onset', t });
  setTimeout(() => { for (const cb of listeners) cb({ type: 'shout', t, p: 1, sim: 0 }); }, 250);
}

// ---------- calibration dialog ----------
const CSS = `
.micCal{position:fixed;inset:0;z-index:60;display:flex;align-items:center;justify-content:center;
  padding:max(12px,env(safe-area-inset-top)) max(12px,env(safe-area-inset-right)) max(12px,env(safe-area-inset-bottom)) max(12px,env(safe-area-inset-left));
  background:#000000b8;-webkit-backdrop-filter:blur(4px);backdrop-filter:blur(4px);
  font:15px/1.35 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--fg,#f2f2f2)}
.micCal *{box-sizing:border-box}
.micCal-card{width:min(420px,100%);max-height:100%;overflow:auto;display:grid;gap:12px;padding:18px;
  background:#161616f7;border:1px solid var(--line,#ffffff24);border-radius:18px;box-shadow:0 12px 48px #000c}
.micCal-head{display:grid;gap:8px;align-content:start}
.micCal h2{margin:0;font-size:19px;font-weight:750}
.micCal h2 b,.micCal-txt b{color:var(--accent,#ffd400)}
.micCal-txt{margin:0;color:var(--dim,#9a9a9a)}
.micCal-meter{position:relative;height:12px;border-radius:6px;overflow:hidden;
  background:linear-gradient(90deg,#2fbf62,#9bd84a 45%,var(--accent,#ffd400) 72%,#ff5a4f)}
.micCal-mask{position:absolute;top:0;right:0;bottom:0;width:100%;background:#2a2a2a}
.micCal-tick{position:absolute;top:0;bottom:0;width:2px;margin-left:-1px;background:#fff;opacity:.6}
.micCal-wave{display:block;width:100%;height:64px;border-radius:10px;background:#0b0b0b;border:1px solid #ffffff14}
.micCal-st{min-height:2.7em;font-weight:600}
.micCal-st small{display:block;font-weight:400;color:var(--dim,#9a9a9a);margin-top:2px}
.micCal-st.ok{color:#6fe39a}.micCal-st.warn{color:var(--accent,#ffd400)}.micCal-st.bad{color:#ff8a7a}
.micCal-btns{display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end}
.micCal button{font:inherit;color:var(--fg,#f2f2f2);background:var(--panel,#1b1b1b);border:1px solid var(--line,#ffffff24);
  border-radius:999px;padding:9px 18px;min-height:42px;cursor:pointer}
.micCal button:active{transform:scale(.97)}
.micCal button.go{background:var(--accent,#ffd400);color:#000;border-color:var(--accent,#ffd400);font-weight:700}
@media (orientation:landscape) and (max-height:540px){
  .micCal-card{width:min(700px,100%);grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:10px 18px;padding:14px 16px}
  .micCal-head{grid-column:1;grid-row:1/span 4}
  .micCal-card>:not(.micCal-head){grid-column:2}
  .micCal-wave{height:56px}
}`;

const dbToMeter = db => clamp((db + 66) / 60, 0, 1);
const plausible = f => f && f.durMs >= 100 && f.durMs <= 1500 && f.voicedMs >= 40 && f.sustainMs >= 40 && f.peakExcess >= 12;

function runCalibration() {
  const m = M;
  if (!m?.live || typeof document === 'undefined') return Promise.resolve(!!loadCalib());
  if (m.dialog) return m.dialog.promise;
  if (!document.getElementById('micCalStyle')) {
    const st = document.createElement('style'); st.id = 'micCalStyle'; st.textContent = CSS; document.head.appendChild(st);
  }
  const root = document.createElement('div');
  root.className = 'micCal'; root.setAttribute('role', 'dialog'); root.setAttribute('aria-modal', 'true');
  root.innerHTML = `<div class="micCal-card">
    <div class="micCal-head"><h2>🎤 Voice <b>“SET!”</b></h2>
      <p class="micCal-txt">Say <b>SET!</b> once, like you would in the game. The app learns how loud you are and how you sound, so it can tell your shout from other noise.</p></div>
    <div class="micCal-meter"><div class="micCal-mask"></div><div class="micCal-tick"></div></div>
    <canvas class="micCal-wave"></canvas>
    <div class="micCal-st" aria-live="polite"></div>
    <div class="micCal-btns"></div></div>`;
  document.body.appendChild(root);
  const q = s => root.querySelector(s), mask = q('.micCal-mask'), tick = q('.micCal-tick'), cv = q('.micCal-wave'), stEl = q('.micCal-st'), btns = q('.micCal-btns');
  const det = m.det;
  let resolve, raf = 0, rec = null, result = null, view = null;   // view: frames to draw {k0, k1, hi}
  const d = m.dialog = { promise: new Promise(r => { resolve = r; }) };

  const status = (cls, html) => { stEl.className = 'micCal-st ' + cls; stEl.innerHTML = html; };
  const buttons = list => {
    btns.innerHTML = '';
    for (const [label, cls, fn] of list) { const b = document.createElement('button'); b.textContent = label; b.className = cls; b.onclick = fn; btns.appendChild(b); }
  };
  const idle = () => {
    rec = null; result = null; view = null;
    status('', 'Tap <b>Record</b>, then shout.<small>Recording stops by itself after the shout.</small>');
    buttons([['Skip', '', () => close(false, true)], ['Record', 'go', record]]);
  };
  const record = () => {
    rec = { n0: det.n, k0: Math.floor(det.n / HOP), until: det.n + 3 * MIC_SR, events: [] };
    view = null;
    status('warn', 'Listening… say <b>SET!</b>');
    buttons([['Skip', '', () => close(false, true)]]);
  };
  d.onEnd = ev => { if (rec && !rec.done && ev.n0 >= rec.n0 - HOP) rec.events.push(ev); };
  d.tick = () => {
    if (!rec || rec.done) return;
    const n = det.n, ongoing = det.ev && det.ev.n0 >= rec.n0;
    const good = rec.events.find(e => plausible(e.endFeat));
    if ((good && !ongoing && n >= good.endFeat.endN + 0.35 * MIC_SR) || (n >= rec.until && !ongoing) || n >= rec.until + MIC_SR) {
      rec.done = true; rec.k1 = det.k - 1; finish(rec);
    }
  };
  async function finish(r) {
    const evs = r.events.filter(e => e.endFeat);
    const best = evs.filter(e => plausible(e.endFeat)).sort((a, b) => b.endFeat.peakDb - a.endFeat.peakDb)[0];
    view = { k0: r.k0, k1: r.k1, hi: best ? [best.k0, Math.round((best.endFeat.endN - WIN / 2) / HOP)] : null };
    if (!best) {
      const loud = evs.sort((a, b) => b.endFeat.peakDb - a.endFeat.peakDb)[0];
      status('bad', loud ? 'That didn’t sound like a shout.<small>Say “SET!” once, short and clear.</small>' : 'Didn’t hear anything.<small>Try again a bit louder (or closer to the phone).</small>');
      buttons([['Skip', '', () => close(false, true)], ['Try again', 'go', record]]);
      return;
    }
    status('warn', 'Checking…');
    buttons([['Skip', '', () => close(false, true)]]);
    const c = clipSpec(), PRE = MIC_SR / 2, POST = MIC_SR;
    for (let i = 0; i < 40 && det.n < best.n0 + Math.max(POST, c.n - c.off); i++) await sleep(50);
    // a live decision comes when the sound is over (+ the quiet that ends it), within [minDecideMs, decideMs]
    const decideMs = clamp(best.endFeat.durMs + det.P.hangMs, det.P.minDecideMs, det.P.decideMs);
    const raw = det.read(best.n0 - PRE, best.n0 + POST);
    const clip = calibClip({ raw: encClip(raw), rawOff: PRE, decideMs }, c);
    if (voiceState === 'loading') await Promise.race([voiceLoad, sleep(6000)]);
    const res = voiceState === 'ready' ? await score(clip) : null;
    if (m.dialog !== d || rec !== r) return;
    const f = best.endFeat, thr = thresholds();
    result = { emb: res?.emb || null, peak: f.peakDb, rms: f.rmsDb, durationMs: f.durMs, noiseFloor: f.floorDb, p: res?.p ?? null, at: Date.now(), sibilantMs: f.sibilantMs, raw: encClip(raw), rawOff: PRE, decideMs };
    const facts = `${(f.durMs / 1000).toFixed(2)} s, ${Math.round(f.peakExcess)} dB above the room` + (res ? `, score ${res.p.toFixed(2)}` : '');
    if (res && res.p < thr.pCalibrated) status('warn', `Heard a sound, but it didn’t sound much like “SET!”.<small>${facts}. Try again, or use it anyway.</small>`);
    else if (f.peakExcess < 18) status('warn', `Heard you, but quietly.<small>${facts}. In the game, shout at least this loud.</small>`);
    else status('ok', `✓ Heard your “SET!”<small>${facts}${res ? '' : ' (voice model not loaded yet)'}.</small>`);
    buttons([['Skip', '', () => close(false, true)], ['Try again', '', record], ['Use', 'go', () => { saveCalib({ ...result, emb: result.emb ? Float32Array.from(result.emb) : null }); close(true); }]]);
  }
  function close(used, skipped = false) {
    if (m.dialog !== d) return;
    m.dialog = null; cancelAnimationFrame(raf); root.remove();
    if (skipped && !loadCalib()) lsSet(SKIP_KEY, '1');
    resolve(used || !!loadCalib());
  }
  d.close = close;

  // level meter (with a tick where a sound starts to count) and the last 3 s / the recording as bars
  const draw = () => {
    raf = requestAnimationFrame(draw);
    mask.style.width = `${(1 - level) * 100}%`;
    if (det.floor) tick.style.left = `${dbToMeter(det.floor[0] + det.P.trigDb) * 100}%`;
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1), W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr);
    if (!W || !H) return;
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const g = cv.getContext('2d'), kNow = det.k - 1;
    const k1 = view ? view.k1 : kNow, k0 = view ? view.k0 : rec ? rec.k0 : kNow - 299, span = view ? Math.max(1, k1 - k0 + 1) : 300;
    const fl = det.floor ? det.floor[0] : -90, bw = W / span;
    g.clearRect(0, 0, W, H);
    for (let k = Math.max(k0, kNow - FH + 2, 0); k <= Math.min(k1, kNow); k++) {
      const a = clamp((det._lv(k) - fl + 3) / 45, 0.02, 1) * (H - 6);
      g.fillStyle = view?.hi && k >= view.hi[0] && k <= view.hi[1] ? '#ffd400' : rec && !view ? '#d8d8d8' : '#6a6a6a';
      g.fillRect((k - k0) * bw, (H - a) / 2, Math.max(1, bw - (bw > 3 ? 1 : 0)), a);
    }
  };
  idle(); draw();
  return d.promise;
}
