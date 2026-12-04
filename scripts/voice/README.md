# "SET!" keyword model (`docs/models/voice_set.onnx`, `docs/js/voice.js`)

A small on-device model that decides whether a sound that mic.js just detected is someone saying or
shouting **"SET!"**. It runs in the browser with onnxruntime-web; the log-mel front-end is part of the
ONNX graph, so the input is the raw 16 kHz waveform and the browser cannot compute features differently
from training.

**In short** (details below): 1.0 MB, 157 k parameters, input 0.15 s before + 0.33 s after the onset.
WASM in Chromium: ~2-7 ms per clip (WebGPU: 10-33 ms, and unreliable next to the camera models — so WASM).
On held-out *real* speakers, clips cut by mic.js's own onset detector, `p ≥ 0.6`: 86 % of English "set"
(71 % of the 21 Dutch ones), 14 % of real confusable words (said, sat, sit, sets, sex, ...), 2 % of other
words, ≤ 0.6 % of noises and table sounds. Recommended `VOICE_THRESHOLDS = { p: 0.6, pCalibrated: 0.3, sim: 0.5 }`.

## How it is used (contract: `docs/LEARN_MODE.md` §4-5)

```js
import { loadVoice, scoreClip, similarity, CLIP_SAMPLES, ONSET_OFFSET, VOICE_THRESHOLDS } from './voice.js';
await loadVoice();                          // waits for runtime.modelsReady, then creates the session + warm-up
const { p, emb, ms } = await scoreClip(clip);   // clip: Float32Array(CLIP_SAMPLES), onset at ONSET_OFFSET
// shout if p >= T.p, or (calibrated && similarity(emb, calib.emb) >= T.sim && p >= T.pCalibrated)
```

* `ONSET_OFFSET = 2400` (0.15 s before the onset), `CLIP_SAMPLES = 7680` (0.33 s after it). mic.js decides
  160-320 ms after the onset and fills the not-yet-recorded rest of the clip with room tone
  (`OnsetDetector.clip()`); training does the same (`augment.room_tone`), and `app_eval.py` evaluates on
  clips cut by mic.js's own `OnsetDetector`.
* `emb`: 48-d, L2-normalised. Trained with a supervised-contrastive loss in which the same speaker's "SET!"
  clips are positives and *everything else* (other speakers' "set", the same speaker's other words, noises)
  is pushed away. So `similarity(emb, calibEmb)` is high for the calibrated player's "SET!" and low for
  their "sit"/"seven"/"yes" and for other sounds.

## Model

`model.py`, 157 k parameters, 1.0 MB fp32 ONNX (opset 17, incl. the 0.26 MB DFT basis), ~8 M multiply-adds per clip.

1. **Front-end (in the graph):** framing by a constant-index `Gather` (256-sample Hann windows every 160
   samples, 47 frames) → `MatMul` with a fixed DFT basis → power → `MatMul` with 32 mel filters (80-7800 Hz)
   → `log` → subtract the clip's maximum and clamp at -60 dB (gain invariant) → scale to [-1, 1].
   Gather+MatMul rather than a strided Conv1d: onnxruntime-web's WASM GEMM is much faster than its
   400-tap Conv1d.
2. **Network:** three strided 3×3 conv layers over (mel, time) (some tolerance to pitch / vocal-tract
   shifts: kids, women, men), then frequency folded into channels and three residual blocks of dilated
   1-D convolutions over time (20 ms steps, dilation 1/2/4, receptive field > the clip), mean+max pooling,
   two heads: `p` (sigmoid) and `emb`. Only dense convolutions: a depthwise BC-ResNet of half the
   multiply-adds was ~3× slower in WASM.
3. Ops in the exported graph: Gather, MatMul, Conv, Relu, Add, Mul, Sub, Div, Log, Clip, ReduceMax,
   ReduceMean, ReduceL2, Concat, Gemm, Sigmoid, Transpose/Reshape/Slice/Expand — all supported by both
   the WebGPU and the WASM execution providers (verified with `ep_probe.mjs` and `browser_check.mjs`).

## Data

Everything is downloaded / generated into `data/voice/` of the main checkout (gitignored) by the scripts
below. Clips are aligned on a sound onset (`common.onset_main`: walk back from the loudest frame to where
the level first rose above the noise floor, i.e. the start of the /s/), then stored as 1.5 s rows with the
onset at 0.5 s (`prep_clips.py` → `data/voice/packs/{train,val,test}.npy/.json`, `noise.npy`).

| Source | What | Used as | Split |
|---|---|---|---|
| **MSWC** (Multilingual Spoken Words, `fetch_data.py mswc`) | real Common Voice speakers, 1 s word clips. en: all 3 291 "set" clips + ~110 confusable or similar words (said, sat, sit, sets, settle, setting, seven, yes, less, bet, get, net, step, stop, sex, six, ten, test, ...) + a 6 % sample of every other word in the shards that hold them; nl: "set" (21 clips), zet, zit, zat, zes, zeven, nee, net, het, wat, ... + other words | real positives and negatives | MSWC's own speaker-disjoint train / dev / test; 60 MSWC-train speakers with ≥ 2 "set" clips moved to test (calibration test); all 21 Dutch "set" clips test only |
| **Piper TTS** (`gen_tts.py`) | 37 usable voice models, ~1 100 speakers (LibriTTS-R 904, VCTK 109, ARCTIC 18, ARU 12, L2-ARCTIC 24 non-native, 5 Dutch + 3 Flemish/Dutch held out, German thorsten-emotional, ~20 single-speaker en voices). "Set!", "SET!", "set", raw phonemes /sɛt/, /sɛːt/, /sɛʔ/, /sɛtʰ/; ~110 confusable words / calls per language and ~40 game phrases; random length / noise scales | positives, hard negatives | every 7th speaker of multi-speaker models + 8 whole voices (incl. all of L2-ARCTIC) are validation only |
| **espeak-ng** | 74 voice variants × en-us/en-gb/scottish/rp/caribbean/nyc/nl/af/de, random pitch and speed | a few % of positives / negatives (robotic, but different) | 8 variants validation only |
| **Google Speech Commands v2** (HF mirror `danjacobellis/speech_commands_v2`, opus) | 35 isolated words, ~2 600 speakers (yes, seven, six, stop, bed, ...) | negatives | GSC train / validation / test lists |
| **ESC-50** | 2 000 environmental clips (clapping, door knock, coughing, laughing, sneezing, keyboard, mouse click, footsteps, clock alarm, ...): windows at detected event onsets; ambient classes also feed the background-noise pool | negatives, background | folds 1-3 / 4 / 5 |
| **Procedural** (`sounds.py`) | claps, table knocks, card riffle shuffles and bridges, dealing (swish + slap), beeps / notification tones incl. sound.js's own two-tone beep, "sss"/"shh"/"tsk" hisses, clicks, thumps / scrapes, whistles, breaths; coloured noise | negatives, background | separate seeds |

Dropped: Piper's MLS-based multi-speaker voices (`nl_NL-mls`, `de_DE-mls`) babble for up to 2.5 s on a
single word; TTS "set" renders whose active part is > 0.85 s or < 0.12 s (`augment.BAD_VOICES`, `*_dur.npy`).

Packs: train 153 k clips (10.4 k "set" from ~2 900 speakers), val 35.6 k (2 040 "set", 562 speakers),
test 38.4 k — all real or procedural audio: 535 "set" clips of 404 real speakers (514 English, 21 Dutch),
8 139 real confusable words, 16 407 other real words, 11 001 GSC words, 851 ESC-50 events, 1 500
procedural sounds.

**Onset alignment vs. the app.** `app_eval.py` runs the test clips (in 3 s of room noise) through
mic.js's `OnsetDetector`: it finds an onset for 98.5 % of the real "set" clips, and puts it a median 4 ms
after our training onset (25-75 %: 0…+8 ms, 5-95 %: -42…+38 ms) — inside the training jitter. It decides
a median 332 ms after the onset (5 %: 272 ms), so a 0.33 s post-onset window holds real audio nearly
always; the rest is mic.js's room-tone fill, which training also simulates.

**Augmentation** (`augment.py`, on the GPU, per batch): onset placed between the /s/ and the vowel ±40 ms
(30 %: -100 … +70 ms; this matches where mic.js puts the onset, see below), speed 0.8-1.25 (pitch + tempo),
random EQ / tilt / low-pass / high-pass / phone band (300-3400 Hz), reverb (synthetic RIRs, RT60
0.12-0.8 s), shouting (tanh drive) and hard clipping, background (noise pool, babble of 2-4 other
utterances, table sounds) at -5…30 dB SNR (positives ≥ 2 dB), crude noise suppression (spectral
subtraction, like the browser's), gain -30…+12 dBFS, mic self-noise, mic.js room-tone fill after a random
cut 160-330 ms after the onset, SpecAugment-style masks. Extra negatives: noise only, babble only,
"set" with the onset far too late (it ended before the onset) or too early (only its start in the clip),
onsets in the middle of words.

**Batches:** 24 speakers × 3 "set" clips + up to 2 negatives of the same speakers + ~110 negatives by
category weight (`train.NEG_W`). Loss: BCE + 0.2 × supervised contrastive (τ = 0.1) on the embedding.

## Metrics

Model `runs/voice/v320w/best.pt` (step 19 500 of 30 000, picked on validation), exported to
`docs/models/voice_set.onnx`. All numbers below are on the **test** split: real speakers never seen in
training (MSWC test + 60 held-out MSWC-train speakers; 404 speakers, 535 "set" clips: 514 English, 21 Dutch),
GSC test, ESC-50 fold 5, procedural sounds with their own seed. Caveat: the real "set" clips (and the real
confusables) are words cut out of *read sentences* by forced alignment — often unstressed and
coarticulated with the next word — so they are harder than a shouted "SET!"; expect better recall in the
game. Three conditions: **app** = `app_eval.py` (item in 3 s of room noise at 15-35 dB SNR, onset found
and clip cut by mic.js's `OnsetDetector`, incl. its room-tone fill); **clean** / **noisy** = `eval.py`
(onset jitter only, or training-style augmentation: reverb, EQ, babble / table sounds at -5-30 dB, clipping).

| `p ≥` | cond. | "set" EN | "set" NL (21) | confusables EN | confusables NL | GSC yes/seven/six/stop/... | other real words | GSC other words | ESC-50 | procedural |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | app | 88.5 % | 76 % | 16.0 % | 8.6 % | 7.2 % | 2.7 % | 0.6 % | 1.1 % | 0.3 % |
| **0.6** | **app** | **85.6 %** | **71 %** | **13.8 %** | **5.9 %** | **4.7 %** | **2.1 %** | **0.3 %** | **0.6 %** | **0.3 %** |
| 0.7 | app | 80.9 % | 57 % | 11.0 % | 3.6 % | 3.1 % | 1.4 % | 0.2 % | 0.6 % | 0.3 % |
| 0.5 | clean | 88.5 % | 81 % | 15.5 % (EN+NL) | | 6.0 % | 2.8 % | 0.5 % | 0.5 % | 0.1 % |
| 0.6 | noisy | 77.6 % | 81 % | 13.6 % | 5.3 % | 5.1 % | 2.7 % | 0.5 % | 0.2 % | 0.4 % |

Per word (real MSWC / GSC, noisy, `p ≥ 0.65`): yes 0 %, nee 0 %, stop 2 %, less 2 %, ten 3 %, bet 0 %, net 0 %,
six 7 %, get 8 %, zat 3 %, zeven 9 %, zes 9 %, zit 10 %, seven 15 %, step 18 %, sad 22 %, sit 24 %, settle 27 %,
setting 28 %, setup 30 %, sex 30 %, sent 36 %, zet 40 %, said 45 %, sat 46 %, sets 55 %.
Words that *start* with "set" (sets, settle, setting, set up) and words that differ only in the final
consonant (sex, sent, sec, ...) cannot be told apart reliably in 0.33 s; they are down-weighted in training
(`--w-prefix 0.15 --w-final 0.4`) so that they do not cost recall on real "SET!"s.

TTS validation voices (held-out speakers + 8 held-out voices, isolated words, clean, `p ≥ 0.5`): LibriTTS-R
99 %, VCTK 93 %, ARCTIC 100 %, Cori 98 %, Kristin 93 %, Flemish / Dutch held-out voices 94-96 %, ryan 52 %,
L2-ARCTIC (non-native, synthetic) 41 % — the last two are the weakest spots (accented / unusual renders).

**Calibration (one "SET!" enrolled, `similarity`).** Held-out speakers, enrollment clip in the clean
condition, test clips noisy. Cosine similarity quantiles (5 / 50 / 95 %):

| | same speaker, "set" | same speaker, other words | other speakers, "set" | all negatives |
|---|---|---|---|---|
| real (66 speakers, 131 pairs) | 0.10 / 0.44 / 0.75 | -0.36 / 0.06 / 0.55 | -0.17 / 0.23 / 0.58 | -0.42 / -0.10 / 0.35 |
| TTS (191 speakers, 1 283 pairs) | 0.30 / 0.73 / 0.90 | -0.32 / 0.16 / 0.76 | -0.21 / 0.13 / 0.70 | -0.41 / -0.12 / 0.31 |

With `p ≥ 0.6 or (sim ≥ 0.5 and p ≥ 0.3)`: the calibrated player's "set" 77.1 → 80.2 % (real) / 76.8 → 85.0 %
(TTS); the same player's other words 8.4 → 10.4 % / 12.3 → 15.9 %; all negatives 4.2 → 4.5 % / 5.1 → 5.4 %
(noisy condition; grid in `eval.py`'s report, `calibration_grid`). In the app the enrollment is recorded
in the same room with the same mic, so similarities should be higher than for MSWC's sentence clips.

**Onset window: 320 vs 450 ms.** Same recipe trained with 0.465 s after the onset (`runs/voice/v450`, not
committed), evaluated with mic.js `decideMs = 450`. At equal false accepts on the separable confusables
(5 % / 10 %): recall 73.8 → 75.7 % / 86.7 → 88.0 % (app), 63.9 → 69.5 % / 81.7 → 84.5 % (noisy); words
starting with "set" (sets, settle, setting, set up) 28 → 11 % / 43 → 20 % false accepts; final-consonant
words 10 → 7 %. So 450 ms is somewhat better — mainly against "sets"/"settle"/"set up" — but not
dramatically, for 130 ms more latency before the referee can release its hold. To switch: export
`runs/voice/v450/best.pt`, set `CLIP_SAMPLES = ONSET_OFFSET + 7440` and mic.js `decideMs: 450`.

## Browser (`browser_check.mjs`)

Chromium (system `/usr/bin/chromium`, Vulkan, NVIDIA RTX A2000 laptop GPU), onnxruntime-web 1.31.1 from
jsdelivr via `runtime.js`, not cross-origin isolated (so WASM is single-threaded, as on GitHub Pages).
`browser_check.mjs` imports `voice.js` in a page that also loads the camera models, scores 12 test clips
and compares with Python onnxruntime: max |Δp| ≤ 1.2e-7, max |Δemb| ≤ 3.1e-7 on both backends.
The machine was heavily shared during all runs (load average 35-55, other GPU jobs), so absolute times are
pessimistic; minima are closer to an idle machine.

| | WASM (1 thread) | WebGPU |
|---|---|---|
| `scoreClip`, model alone (`ep_probe.mjs`, 100 runs) | min 1.6 ms, median 2.7 ms | min 9.7 ms, median 24.9 ms |
| `scoreClip` via voice.js, camera models loaded | median 6.8-7.5 ms, p90 12-13.5 ms | median 32.8 ms, p90 43 ms |
| while detector + classifier run in a loop | median 6.7 ms, p90 12.4 ms; camera loop unaffected | **fails**: `BufferManager::Download … map_async_result.status`, "memory access out of bounds" |
| load + 2 warm-up runs (after the camera models) | ~8 s (mostly CDN / shared-machine) | ~9 s |

**End to end with mic.js** (the mic agent's `scripts/learn/mic_browser.mjs`: Chromium fake microphone
playing espeak "set!"s, other words, claps, knocks and riffles in a room-noise bed; voice.js loaded after
the camera models): every "set" that got an onset was accepted — quiet room 18/18 (p 0.965-0.991), noisy
room with babble 13/13 (p ≥ 0.915) — and every other sound was rejected — 21 (p ≤ 0.32) and 33 incl. 23
babble onsets (p ≤ 0.14). Onset → shout/reject event: median 366-384 ms (decision at ≤ 320 ms + model +
messaging). The misses were "set"s for which mic.js found no onset (quiet ones under babble).

Decision: **WASM** (`DEFAULT_EPS` in voice.js). The model is too small to profit from the GPU (per-run
upload / dispatch / readback dominates), and concurrent runs of a second WebGPU session next to the
camera pipeline broke inside onnxruntime-web. `loadVoice({ eps: ['webgpu', 'wasm'] })` still exists for
experiments. Both backends run every op of the graph (`ep_probe.mjs`).

## Retrain

```bash
V=.venv/bin/python            # torch + CUDA, numpy, scipy, onnx, onnxruntime; pip install soundfile piper-tts pyarrow
$V -I scripts/voice/fetch_data.py all        # ~15 GB streamed, ~4 GB kept (MSWC shards are filtered while streaming)
$V -I scripts/voice/gen_tts.py --procs 12    # Piper + espeak-ng renders (~32 k clips)
$V -I scripts/voice/prep_clips.py            # packs (~11 GB)
$V -I scripts/voice/train.py --name v320w --post 5280 --w-prefix 0.15 --w-final 0.4   # 30 k steps, ~1 h (RTX A2000, shared)
$V    scripts/voice/export.py --ckpt runs/voice/v320w/best.pt   # -> docs/models/voice_set.onnx (+ parity check)
$V -I scripts/voice/eval.py --clips runs/voice/browser_clips # held-out metrics + clips for the browser check
$V -I scripts/voice/app_eval.py --mic docs/js/mic.js         # clips cut by mic.js's OnsetDetector
PW=scratch/harness/node_modules/playwright-core node scripts/voice/browser_check.mjs docs runs/voice/browser_clips
```

Other tools: `bench_cpu.py` (single-thread onnxruntime timing of variants), `export_parts.py` +
`ep_probe.mjs` (load any ONNX file on WebGPU and WASM in Chromium), `sounds.py` (procedural table sounds).

## Licenses of downloaded data / tools

Nothing downloaded is committed; only the trained weights (`docs/models/voice_set.onnx`) are.

* **MSWC** — CC BY 4.0 (Mazumder et al., "Multilingual Spoken Words Corpus", NeurIPS 2021; audio from
  Mozilla Common Voice, CC0). Via `huggingface.co/datasets/MLCommons/ml_spoken_words`.
* **Google Speech Commands v2** — CC BY 4.0 (Warden 2018). Via the opus re-encode
  `huggingface.co/datasets/danjacobellis/speech_commands_v2` (download.tensorflow.org was too slow here).
* **ESC-50** — CC BY-NC 3.0 (Piczak 2015, clips from freesound.org). **Non-commercial.**
* **Piper** (`piper-tts` 1.9, GPL-3.0, used as a tool) and its voices (`huggingface.co/rhasspy/piper-voices`,
  licence per voice in `data/voice/piper_voices/*.MODEL_CARD`): most are CC0 / CC BY / CC BY-SA / public
  domain (LibriTTS-R, VCTK, ARCTIC, ARU, all Dutch voices, ...), but some are **non-commercial**:
  en_GB-alan ("all rights reserved, not for commercial use"), en_GB-semaine, en_US-hfc_female / hfc_male,
  en_US-ryan (CC BY-NC-SA), en_US-l2arctic (CC BY-NC; validation only).
* **espeak-ng** — GPL-3.0, used as a tool.
* openWakeWord's pretrained front-end models were considered but not used (separate ONNX files, more
  compute; its own wake-word models are CC BY-NC-SA).

Whether a model trained on synthetic speech / non-commercial clips inherits those terms is not settled;
for a commercial release retrain without ESC-50 and the non-commercial voices (drop them in
`prep_clips.py` / `gen_tts.py`; MSWC, GSC, the CC0 / CC BY voices and the procedural sounds remain).

## Limitations

* **No real shouted "SET!" recordings.** Real positives are read-speech words from Common Voice (MSWC);
  shouting is simulated (TTS + pitch/speed, drive, clipping, gain). Recall on real game shouts is untested;
  a handful of recordings from the players would be the most valuable next data (enrollment clips could be
  collected with consent).
* **Kids**: no child speakers in the data; only speed / pitch perturbation (0.8-1.25) approximates them.
* **Dutch**: only 5 Dutch / 3 Flemish TTS voices for training (Piper's 52-speaker Dutch MLS voice is broken
  for single words) and 21 real Dutch "set" clips (test only, 71-81 % recall). **"zet" is accepted 40-80 %
  of the time** — for many Dutch speakers /z/ is devoiced and "zet" *is* "set" acoustically. "zes", "zei"
  are also weak spots. The calibration path helps the player's own "SET!" but does not fix "zet".
* Confusables that are "set" + more (sets, settle, setting, set up) or differ only after the vowel (sex,
  sent, said) are often accepted within a 0.33 s window; see the 450 ms comparison.
* **The app's own TTS "Set!"** is a perfectly good "set" for the model (it is trained on TTS voices); mic.js
  must keep gating onsets by `audioBusyUntil()`. The two-tone beep is in the negatives and is rejected.
* The embedding separates the player's "SET!" from their other words, but different speakers' "set" are
  only moderately apart (median cosine 0.23 vs 0.44 on real speakers): it is a "this player's SET"
  detector, not a speaker verifier.
* Some training data is non-commercial (ESC-50, a few Piper voices) — see licenses above.
