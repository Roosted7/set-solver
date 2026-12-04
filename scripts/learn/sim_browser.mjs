// Shared bits for the browser tests: playwright-core (from PLAYWRIGHT_DIR, scripts/v3/replay or the
// scratch harness), a static server for docs/, and a headless Chromium.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
export const repo = path.resolve(here, '../..');
const candidates = [process.env.PLAYWRIGHT_DIR, path.join(repo, 'scripts/v3/replay/node_modules'), path.join(repo, 'scratch/harness/node_modules'),
  path.resolve(repo, '../../../scratch/harness/node_modules')].filter(Boolean);
let pw = null;
for (const dir of candidates) {
  try { const req = createRequire(path.join(dir, 'x.js')); pw = await import(pathToFileURL(req.resolve('playwright-core'))); break; } catch {}
}
if (!pw) throw new Error('playwright-core not found; set PLAYWRIGHT_DIR to a node_modules folder that has it');
export const chromium = (pw.chromium || pw.default.chromium);

const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml' };
export function serve(docs) {
  const srv = http.createServer((req, res) => {
    let p = path.join(docs, decodeURIComponent(req.url.split('?')[0]));
    if (p.endsWith('/')) p += 'index.html';
    // ISOLATE=1: cross-origin isolation, so onnxruntime-web may use WASM threads (closer to a phone's speed)
    const iso = process.env.ISOLATE ? { 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'credentialless' } : {};
    fs.readFile(p, (e, d) => { if (e) { res.writeHead(404); return res.end(); } res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream', ...iso }); res.end(d); });
  }).listen(0);
  return { srv, url: `http://localhost:${srv.address().port}/` };
}
export const launch = (args = []) => chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/bin/chromium', headless: true,
  args: ['--autoplay-policy=no-user-gesture-required', ...args] });
