// STUB — replaced by the microphone agent (contract: docs/LEARN_MODE.md, "mic.js").
// Listens for the player shouting "SET!" and reports the moment the shout started.

let enabled = false;
const listeners = new Set();

// Call from a user gesture. calibrate: 'ask' (offer the one-"SET!" calibration if none is stored),
// 'force' (always), 'never'.
export async function enableMic({ calibrate = 'ask' } = {}) { enabled = true; return { ok: true, calibrated: false }; }
export function disableMic() { enabled = false; }
export const micEnabled = () => enabled;
export async function recalibrate() { return { ok: true, calibrated: false }; }
export const micLevel = () => 0;

// cb(ev): {type:'onset', t} as soon as a loud sound starts,
//         then {type:'shout', t, p, sim} or {type:'reject', t, p} once it has been checked.
// t is a performance.now() timestamp of the start of the sound.
export function onVoice(cb) { listeners.add(cb); return () => listeners.delete(cb); }

// dev helper (also handy in the simulator): pretend the player shouted now
export function fakeShout() {
  const t = performance.now();
  for (const cb of listeners) cb({ type: 'onset', t });
  setTimeout(() => { for (const cb of listeners) cb({ type: 'shout', t, p: 1, sim: 0 }); }, 250);
}
