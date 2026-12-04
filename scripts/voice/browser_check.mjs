// Run docs/js/voice.js in Chromium (WebGPU and WASM) on clips exported by eval.py, check that p / emb match
// onnxruntime in Python, and time scoreClip() alone and while the camera models run in a loop.
//
//   NODE_PATH=<dir with playwright-core> node scripts/voice/browser_check.mjs <docsDir> <clipsDir> [--headful]
//
// clipsDir: clips.f32 (N x CLIP_SAMPLES float32) + clips.json ([{name, p, emb}] from Python onnxruntime).
// Uses the system chromium (/usr/bin/chromium). onnxruntime-web is loaded from the jsdelivr CDN by runtime.js.
import { createRequire } from 'node:module';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PW || 'playwright-core');
const [docs, clipsDir] = process.argv.slice(2);
const headful = process.argv.includes('--headful');

const page_html = `<!doctype html><meta charset=utf-8><body><script type=module>
window.__run = async (eps, withCamera) => {
  const v = await import('./js/voice.js');
  const rt = await import('./js/runtime.js');
  const meta = await (await fetch('/__clips/clips.json')).json();
  const buf = new Float32Array(await (await fetch('/__clips/clips.f32')).arrayBuffer());
  const t0 = performance.now();
  const info = await v.loadVoice({ eps });
  const loadMs = performance.now() - t0;
  const N = v.CLIP_SAMPLES, out = [];
  for (let i = 0; i < meta.length; i++) {
    const r = await v.scoreClip(buf.subarray(i * N, (i + 1) * N));
    out.push({ name: meta[i].name, p: r.p, emb: Array.from(r.emb), ms: r.ms });
  }
  // timing: 60 runs alone
  const times = [];
  for (let k = 0; k < 60; k++) times.push((await v.scoreClip(buf.subarray(0, N))).ms);
  // timing while the camera models are busy (detector + classifier in a loop, like the live app)
  let busy = null;
  if (withCamera) {
    const m = await rt.modelsReady;
    let stop = false; const det = [];
    const loop = (async () => {
      const x = new rt.ort.Tensor('float32', new Float32Array(3 * 640 * 640), [1, 3, 640, 640]);
      const c = new rt.ort.Tensor('float32', new Float32Array(8 * 3 * 144 * 96), [8, 3, 144, 96]);
      while (!stop) { const a = performance.now(); await m.det.run({ [m.det.inputNames[0]]: x }); await m.cls.run({ [m.cls.inputNames[0]]: c }); det.push(performance.now() - a); }
    })();
    const vt = [];
    for (let k = 0; k < 40; k++) { await new Promise(r => setTimeout(r, 37)); const a = performance.now(); await v.scoreClip(buf.subarray(0, N)); vt.push(performance.now() - a); }
    stop = true; await loop;
    busy = { voiceWall: vt, cameraStep: det };
  }
  return { info, loadMs, backends: rt.backendText(), out, times, busy, isolated: self.crossOriginIsolated };
};
window.__ready = true;
</script>`;

const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.onnx': 'application/octet-stream', '.json': 'application/json' };
const srv = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/__voice_test.html') { res.writeHead(200, { 'content-type': 'text/html' }); return res.end(page_html); }
  const p = u.startsWith('/__clips/') ? path.join(clipsDir, path.basename(u)) : path.join(docs, u);
  fs.readFile(p, (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' }); res.end(d); });
}).listen(0);
const port = srv.address().port;

const med = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const pct = (a, q) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(s.length * q))]; };
const ref = JSON.parse(fs.readFileSync(path.join(clipsDir, 'clips.json')));

for (const eps of [['webgpu'], ['wasm']]) {
  const browser = await chromium.launch({
    executablePath: '/usr/bin/chromium', headless: !headful,
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--window-size=400,300'],
  });
  const page = await browser.newPage();
  page.on('pageerror', e => console.log('[pageerror]', e.message));
  page.on('console', m => { if (m.type() === 'error' || /fail/i.test(m.text())) console.log('[page]', m.text().slice(0, 200)); });
  await page.goto(`http://localhost:${port}/__voice_test.html`);
  await page.waitForFunction(() => window.__ready);
  const adapter = await page.evaluate(async () => { const a = await navigator.gpu?.requestAdapter(); return a ? `${a.info.vendor} ${a.info.architecture} ${a.info.description || ''}` : 'none'; });
  let r;
  try { r = await page.evaluate(([e, c]) => window.__run(e, c), [eps, !process.argv.includes('--no-camera')]); }
  catch (e) { console.log(eps[0], 'FAILED', e.message.slice(0, 300)); await browser.close(); continue; }
  let dp = 0, de = 0;
  for (let i = 0; i < r.out.length; i++) {
    dp = Math.max(dp, Math.abs(r.out[i].p - ref[i].p));
    for (let j = 0; j < ref[i].emb.length; j++) de = Math.max(de, Math.abs(r.out[i].emb[j] - ref[i].emb[j]));
  }
  console.log(`\n== requested ${eps[0]} | got voice=${r.info.backend} | all: ${r.backends} | GPU adapter: ${adapter} | crossOriginIsolated=${r.isolated}`);
  console.log(`load+warm-up ${r.loadMs.toFixed(0)} ms; scoreClip alone: median ${med(r.times).toFixed(2)} ms, p90 ${pct(r.times, 0.9).toFixed(2)} ms`);
  if (r.busy) console.log(`with camera models looping: voice wall median ${med(r.busy.voiceWall).toFixed(1)} ms p90 ${pct(r.busy.voiceWall, 0.9).toFixed(1)} ms; camera step median ${med(r.busy.cameraStep).toFixed(0)} ms p90 ${pct(r.busy.cameraStep, 0.9).toFixed(0)} ms (n=${r.busy.cameraStep.length})`);
  console.log(`parity vs python onnxruntime: max |dp| ${dp.toExponential(2)}, max |demb| ${de.toExponential(2)}`);
  const sim = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const calib = r.out.find(o => o.name.startsWith('calib'));
  for (const o of r.out) console.log(`  ${o.name.padEnd(34)} p=${o.p.toFixed(3)}${calib ? ` sim=${sim(o.emb, calib.emb).toFixed(2)}` : ''} ${o.ms.toFixed(1)} ms`);
  await browser.close();
}
srv.close();
