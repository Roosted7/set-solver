// mic.js end to end in headless Chromium: a fake microphone plays a test wav (mic_make_audio.mjs),
// the page enables the mic with calibrate:'never' and logs every onVoice event.
// Checks: every "set!" → onset + shout, what the distractors give, and onset timing (intervals between
// detected onsets vs the known intervals in the file). With --busy it also plays the app's own beep
// (sound.js) over two "set!"s: one that starts 150 ms before the shout (must be ignored) and one that
// starts 80 ms after it (the player was first: must be kept).
//
// usage: node scripts/learn/mic_browser.mjs [mic_room|mic_noisy] [--energy] [--script] [--sr 44100] [--busy] [--calib]
//   --energy  never load the voice model (burst-shape decision only); default uses docs/js/voice.js
//   --script  force the ScriptProcessor fallback;  --sr  force the AudioContext sample rate
//   --calib   start with a stored calibration like the one the dialog makes for the normal-level test voice
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { serve, launch, score, align, SCRATCH } from './mic_lib.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(here, '../../docs');
const args = process.argv.slice(2), name = args.find(a => !a.startsWith('--') && !/^\d+$/.test(a)) || 'mic_room';
const opt = {
  model: !args.includes('--energy'), capture: args.includes('--script') ? 'script' : 'auto',
  sampleRate: args.includes('--sr') ? +args[args.indexOf('--sr') + 1] : undefined, busy: args.includes('--busy'), calib: args.includes('--calib'),
};
const label = [name, opt.model ? 'voice.js' : 'energy-only', opt.capture === 'script' ? 'ScriptProcessor' : 'worklet', opt.sampleRate ? opt.sampleRate + ' Hz' : '', opt.calib ? 'calibrated' : '', opt.busy ? 'busy test' : ''].filter(Boolean).join(', ');
const truth = JSON.parse(fs.readFileSync(`${SCRATCH}/${name}.json`, 'utf8'));
const CALIB = { emb: null, peak: -20, rms: -26.5, durationMs: 290, noiseFloor: -60, p: 0.6, at: Date.now(), sibilantMs: 70 };

const { srv, port } = serve(DOCS);
const { browser, page } = await launch(`${SCRATCH}/${name}.wav`);
if (opt.calib) await page.addInitScript(c => localStorage.setItem('set.voice.calib.v1', c), JSON.stringify(CALIB));
await page.goto(`http://localhost:${port}/__mic_test.html`);
await page.waitForFunction(() => window.__ready);
const res = await page.evaluate(o => mic.enableMic({ calibrate: 'never', model: o.model, capture: o.capture, sampleRate: o.sampleRate }), opt);
const tStart = Date.now();
console.log(`[${label}] enable:`, JSON.stringify(res));
if (!res.ok) process.exit(1);

const toDet = evs => evs.filter(e => e.type === 'onset').map(o => {
  const d = evs.find(e => e.t === o.t && e.type !== 'onset');
  return { t: o.t / 1000, type: d?.type || null, p: d?.p, why: d?.why, durMs: d?.durMs, voicedMs: d?.voicedMs, src: d?.src, lat: d ? d.at - o.t : null, onsetLat: o.at - o.t };
});

let plan = [];
if (opt.busy) {
  await page.waitForTimeout(30000);
  const det = toDet(await page.evaluate(() => window.__ev));
  const off = align(truth.events, det), nowFile = (await page.evaluate(() => performance.now())) / 1000 - off;
  const later = truth.events.filter(e => e.kind === 'set' && e.t > nowFile + 4);
  plan = [{ e: later[0], dt: -150, expect: 'ignored' }, { e: later[2], dt: 80, expect: 'kept' }].map(p => ({ ...p, at: (p.e.t + off) * 1000 + p.dt }));
  console.log(`[${label}] busy test: beeps at`, plan.map(p => `${p.e.t.toFixed(2)} s ${p.dt > 0 ? '+' : ''}${p.dt} ms`).join(', '));
  await page.evaluate(ats => { sound.unlockAudio(); for (const at of ats) setTimeout(() => sound.playSound('beep'), at - performance.now()); }, plan.map(p => p.at));
}
await page.waitForTimeout(Math.max(0, truth.durS * 1000 + 2500 - (Date.now() - tStart)));
const evs = await page.evaluate(() => window.__ev), info = await page.evaluate(() => mic.micInfo());
await browser.close(); srv.close();

const det = toDet(evs), off = align(truth.events, det);
const covered = plan.filter(p => p.expect === 'ignored').map(p => p.e);
const r = score(truth.events.filter(e => !covered.includes(e)), det, { offset: off, label });
console.log(r.text);
console.log(`capture: ${info.backend} @ ${info.sampleRate} Hz, input latency used ${info.inLatMs} ms, clock offset ${info.offsetMs?.toFixed(1)} ms, delivery lag ${JSON.stringify(info.lagMs)} ms, voice ${info.voice}, floor ${info.floorDb?.toFixed(1)} dB`);
for (const p of plan) {
  const hit = det.find(d => Math.abs(d.t - off - p.e.t) < 0.15);
  console.log(`busy test: beep ${p.dt > 0 ? '+' : ''}${p.dt} ms vs "set!" @${p.e.t.toFixed(2)} → ${hit ? `onset kept (${hit.type})` : 'ignored'}  — expected ${p.expect}: ${(hit ? 'kept' : 'ignored') === p.expect ? 'OK' : 'FAIL'}`);
}
fs.writeFileSync(`${SCRATCH}/${label.replace(/[^a-z0-9]+/gi, '_')}.events.json`, JSON.stringify({ label, info, offset: off, events: evs }, null, 1));
