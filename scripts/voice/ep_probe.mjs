// Load ONNX files straight into onnxruntime-web (WebGPU and WASM EPs) in Chromium and run them once on a
// test waveform: checks that every op is supported on both backends and prints the first outputs + timing.
//
//   PW=<playwright-core dir> node scripts/voice/ep_probe.mjs <dir with .onnx files> name1[:len] [name2 ...] [--headful] [--camera]
// len = input samples (default 7680). --camera first creates detector_v3 / classifier_v3 sessions on WebGPU
// (copied into <dir>) and runs them once, like runtime.js does before voice.js loads.
import { createRequire } from 'node:module';
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PW || 'playwright-core');
const [dir, ...rest] = process.argv.slice(2);
const names = rest.filter(a => !a.startsWith('--'));
const html = `<!doctype html><script type=module>
const ort = await import('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs');
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
window.__camera = async () => {
  const det = await ort.InferenceSession.create('/detector_v3.onnx', { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
  const cls = await ort.InferenceSession.create('/classifier_v3.onnx', { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
  await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * 640 * 640), [1, 3, 640, 640]) });
  await cls.run({ [cls.inputNames[0]]: new ort.Tensor('float32', new Float32Array(4 * 3 * 144 * 96), [4, 3, 144, 96]) });
  return 'camera models on webgpu ok';
};
window.__test = async (spec, ep) => {
  const [name, len = '7680'] = spec.split(':'), N = +len;
  try {
    const s = await ort.InferenceSession.create('/' + name + '.onnx', { executionProviders: [ep], graphOptimizationLevel: 'all' });
    const x = new Float32Array(N); for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.1) * 0.1 * (i > 2400);
    const feed = () => ({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, N]) });
    const out = await s.run(feed());
    const t = []; for (let i = 0; i < 100; i++) { const a = performance.now(); await s.run(feed()); t.push(performance.now() - a); }
    t.sort((a, b) => a - b);
    return name + ' ' + ep + ' ok ' + Object.entries(out).map(([k, v]) => k + '[' + v.dims + ']=' + Array.from(v.data.slice(0, 3)).map(z => z.toFixed(4))).join(' ') + ' | min ' + t[0].toFixed(2) + ' p25 ' + t[25].toFixed(2) + ' median ' + t[50].toFixed(2) + ' ms';
  } catch (e) { return name + ' ' + ep + ' FAIL ' + String(e.message || e).slice(0, 400); }
};
window.__ready = 1;
</script>`;
const srv = http.createServer((req, res) => {
  if (req.url === '/') { res.writeHead(200, { 'content-type': 'text/html' }); return res.end(html); }
  fs.readFile(path.join(dir, path.basename(req.url)), (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200); res.end(d); });
}).listen(0);
const b = await chromium.launch({ executablePath: '/usr/bin/chromium', headless: !process.argv.includes('--headful'),
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
const p = await b.newPage();
p.on('console', m => { if (m.type() === 'error') console.log('[page]', m.text().slice(0, 300)); });
await p.goto(`http://localhost:${srv.address().port}/`);
await p.waitForFunction(() => window.__ready);
console.log('adapter', await p.evaluate(async () => { const a = await navigator.gpu?.requestAdapter(); return a ? `${a.info.vendor} ${a.info.architecture}` : 'none'; }));
if (process.argv.includes('--camera')) console.log(await p.evaluate(() => window.__camera().catch(e => 'camera FAIL ' + e.message)));
for (const n of names) for (const ep of ['webgpu', 'wasm']) console.log(await p.evaluate(([n, ep]) => window.__test(n, ep), [n, ep]));
await b.close(); srv.close();
