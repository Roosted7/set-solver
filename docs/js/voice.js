// "SET!" keyword model (contract: docs/LEARN_MODE.md §5; data, training and metrics: scripts/voice/README.md).
// Scores a short 16 kHz clip around a sound onset: how likely is it someone saying / shouting "SET!"?
// The ONNX graph takes the raw waveform (the log-mel front-end is inside it), so the browser and the
// training code cannot disagree about features. Outputs: p = P("set"), emb = L2-normalised 48-d embedding
// (trained so that the same speaker's "SET!"s are close and other words / sounds are far), used with the
// one-shot calibration.
// runtime.js (onnxruntime-web from the CDN) is imported in loadVoice, so the constants below can be
// imported anywhere, e.g. by node tests
let RT = null;

export const VOICE_SR = 16000;
export const ONSET_OFFSET = 2400;                 // 0.15 s of audio before the onset ...
export const CLIP_SAMPLES = ONSET_OFFSET + 5280;  // ... and 0.33 s after it (mic.js decides <= 320 ms after the onset)
// Recommended decision (held-out real speakers, scripts/voice/README.md):
//   shout if p >= p, or (calibrated && similarity(emb, calibEmb) >= sim && p >= pCalibrated)
// p = 0.6 on clips cut by mic.js: 86 % of real English "set" (read speech), 2 % of other words, 0.3-0.6 % of
// noises / table sounds. The calibrated path adds ~3-8 points of recall for the calibrated player.
export const VOICE_THRESHOLDS = { p: 0.6, pCalibrated: 0.3, sim: 0.5 };
export const VOICE_MODEL = 'models/voice_set.onnx';

// Execution provider: WASM, measured (Chromium, onnxruntime-web 1.31.1, README "Browser"). The model is tiny
// (1 MB, ~12 M multiply-adds): single-threaded WASM scores a clip in ~2-7 ms, WebGPU took ~10-33 ms (upload,
// ~80 kernel dispatches, readback), and a WebGPU voice run that overlapped a running detector / classifier
// run failed inside onnxruntime ("BufferManager::Download ... map_async"). WASM also keeps the GPU free for
// the camera models. loadVoice({ eps: ['webgpu', 'wasm'] }) still tries the GPU first if wanted.
const DEFAULT_EPS = ['wasm'];

let session = null, loading = null;

// opts.eps overrides the execution providers (e.g. ['webgpu', 'wasm']); used by the benchmark script.
export function loadVoice(opts = {}) {
  if (loading && !opts.eps) return loading;
  const p = (async () => {
    RT ||= await import('./runtime.js');
    await RT.modelsReady.catch(() => {});   // sessions are created one at a time (see runtime.js)
    const s = await RT.createSession('voice', VOICE_MODEL, opts.eps || DEFAULT_EPS);
    for (let i = 0; i < 2; i++) await run(s, new Float32Array(CLIP_SAMPLES));   // warm-up (allocations / shaders)
    session = s;
    return { backend: RT.backends.voice };
  })();
  loading = p;
  p.catch(() => { if (loading === p) loading = null; });   // allow a retry after a failed load
  return p;
}

// one run at a time on the session
let chain = Promise.resolve();
function run(s, x) {
  const r = chain.then(() => s.run({ audio: new RT.ort.Tensor('float32', x, [1, CLIP_SAMPLES]) }));
  chain = r.catch(() => {});
  return r;
}

// clip: Float32Array(CLIP_SAMPLES) at VOICE_SR, range -1..1, onset at ONSET_OFFSET. Longer clips are cut,
// shorter ones zero-padded at the end. The level does not matter (the model normalises it).
export async function scoreClip(clip) {
  if (!session) await loadVoice();
  let x = clip;
  if (!(x instanceof Float32Array) || x.length !== CLIP_SAMPLES) {
    x = new Float32Array(CLIP_SAMPLES);
    x.set(clip.length > CLIP_SAMPLES ? clip.subarray(0, CLIP_SAMPLES) : clip);
  }
  const t0 = performance.now();
  const out = await run(session, x);
  return { p: out.p.data[0], emb: Float32Array.from(out.emb.data), ms: performance.now() - t0 };
}

// cosine similarity (model embeddings are unit length; stored or averaged ones may not be)
export function similarity(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / Math.sqrt(na * nb || 1);
}
