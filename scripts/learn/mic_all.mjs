// Runs every mic.js test: generates the wavs if missing, the offline detector test, the headless-Chromium
// variants (three at a time, each ~110 s of real-time audio) and the calibration dialog test.
// usage: node scripts/learn/mic_all.mjs        output: stdout (+ events/screenshots in <main checkout>/scratch/learn-mic)
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SCRATCH } from './mic_lib.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const run = args => new Promise(res => {
  const p = spawn(process.execPath, args.map((a, i) => i ? a : path.join(here, a)));
  let out = '';
  p.stdout.on('data', d => out += d); p.stderr.on('data', d => out += d);
  p.on('close', code => res({ code, out: out.split('\n').filter(l => !/404 \(Not Found\)|ScriptProcessorNode is deprecated/.test(l)).join('\n') }));
});

if (!fs.existsSync(`${SCRATCH}/mic_room.wav`)) console.log((await run(['mic_make_audio.mjs'])).out);
console.log((await run(['mic_offline.mjs'])).out);
const batches = [
  [['mic_browser.mjs', 'mic_room', '--busy'], ['mic_browser.mjs', 'mic_noisy'], ['mic_browser.mjs', 'mic_room', '--energy'], ['mic_browser.mjs', 'mic_noisy', '--energy']],
  [['mic_browser.mjs', 'mic_room', '--energy', '--calib'], ['mic_browser.mjs', 'mic_room', '--energy', '--sr', '44100'], ['mic_browser.mjs', 'mic_room', '--energy', '--script']],
];
let failed = 0;
for (const b of batches) for (const r of await Promise.all(b.map(run))) { console.log(r.out); failed += r.code !== 0; }
const cal = await run(['mic_calib_browser.mjs']);
console.log(cal.out); failed += cal.code !== 0;
console.log(failed ? `${failed} run(s) failed` : 'all runs finished');
