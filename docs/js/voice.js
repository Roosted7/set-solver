// STUB — replaced by the voice-model agent (contract: docs/LEARN_MODE.md, "voice.js").
// Scores a short 16 kHz clip around a sound onset: how likely is it someone shouting "SET!"?

export const VOICE_SR = 16000;
export const CLIP_SAMPLES = 16000;          // 1.0 s
export const ONSET_OFFSET = 2400;           // the onset sits 0.15 s into the clip
export const VOICE_THRESHOLDS = { p: 0.5, pCalibrated: 0.35, sim: 0.6 };

export async function loadVoice() { return { backend: 'stub' }; }

// clip: Float32Array(CLIP_SAMPLES) at VOICE_SR, range -1..1
export async function scoreClip(clip) {
  // stub: a short, loud burst counts as a shout
  let e = 0; for (let i = 0; i < clip.length; i++) e += clip[i] * clip[i];
  const rms = Math.sqrt(e / clip.length);
  return { p: rms > 0.02 ? 0.6 : 0.1, emb: null, ms: 0 };
}

export function similarity(a, b) {
  if (!a || !b) return 0;
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / Math.sqrt(na * nb || 1);
}
