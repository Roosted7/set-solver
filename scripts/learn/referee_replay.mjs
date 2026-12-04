// Replay a real game video through the real app in learn mode (headless Chromium, the video as camera,
// models on WASM) and log what the referee saw: every step's window.__last (incl. __last.learn), the
// referee's event log and recorded rounds, and a screenshot every few seconds.
//
//   node scripts/learn/referee_replay.mjs <video.mjpeg> <outDir> [seconds=90] [localStorage JSON]
// e.g. node scripts/learn/referee_replay.mjs scratch/game.mjpeg scratch/learn-referee/replay 90 '{"set.learn.on":"1","set.debug":"on"}'
import fs from 'node:fs';
import path from 'node:path';
import { serve, launch, repo } from './sim_browser.mjs';

const [video, out, secs = '90', ls = '{"set.learn.on":"1"}'] = process.argv.slice(2);
if (!out) { console.error('usage: node referee_replay.mjs <video.mjpeg> <outDir> [seconds] [localStorage JSON]'); process.exit(1); }
const SHOT_EVERY = +(process.env.SHOT_EVERY || 3000);
fs.mkdirSync(out, { recursive: true });
const { srv, url } = serve(process.env.DOCS || path.join(repo, 'docs'));
const browser = await launch(['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${path.resolve(video)}`]);
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
page.on('pageerror', e => console.log('[pageerror]', e.message));
page.on('console', m => { if (m.type() === 'error') console.log('[page]', m.text().slice(0, 200)); });
await page.addInitScript(lsJson => {
  for (const [k, v] of Object.entries(JSON.parse(lsJson))) localStorage.setItem(k, v);
  try { delete Navigator.prototype.gpu; } catch {}   // no WebGPU adapter headless
  window.__log = []; window.__camOpen = 0;
  const gum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  navigator.mediaDevices.getUserMedia = async c => { const s = await gum(c); window.__camOpen = performance.now(); return s; };
  let last;
  Object.defineProperty(window, '__last', {
    get: () => last,
    set: v => {
      last = v;
      const cards = (v.cards || []).map(c => [c.name, c.cert ?? null, c.seen ?? true, c.box]);
      window.__log.push({ ...v, cards, t: performance.now() - window.__camOpen, status: document.getElementById('status')?.textContent || '' });
    },
  });
}, ls);
await page.goto(url, { waitUntil: 'commit' });
await page.waitForFunction(() => /loaded/i.test(document.getElementById('loadMsg')?.textContent || ''), null, { timeout: 180000 });
await page.click('#introBtn');
const t0 = Date.now();
let n = 0;
while (Date.now() - t0 < +secs * 1000) {
  await page.waitForTimeout(SHOT_EVERY);
  const tt = await page.evaluate(() => ((performance.now() - window.__camOpen) / 1000).toFixed(1));
  await page.screenshot({ path: path.join(out, `t${String(n++).padStart(3, '0')}_${tt}s.png`) });
}
const data = await page.evaluate(() => ({ log: window.__log, learn: window.__learn?.log(), camOpen: window.__camOpen }));
fs.writeFileSync(path.join(out, 'replay.json'), JSON.stringify(data));
console.log('steps', data.log.length, 'rounds', data.learn?.results.length, 'events', data.learn?.events.length);
await browser.close(); srv.close();
