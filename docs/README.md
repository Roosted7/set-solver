# SET! — on-device Set solver (web, v3)

Runs entirely in the phone's browser: no server, no upload. Two small models run with
onnxruntime-web on WebGPU (WebAssembly as fallback):

- **Card detector:** YOLO26n-OBB, which finds each card as a rotated box at 640 px.
- **Card reader:** MobileNetV4-small, which reads number, colour, shape and fill from a 96×144 crop
  and also says whether the crop is a fully visible card.

Both are trained from scratch-made synthetic tables (`src/synth/`, `scripts/v3/`). Your own game
videos can be added as extra training data and are used as the test set.

## Run it on your phone

The camera only works over **https** (or `localhost`). GitHub Pages serves this `docs/` folder.
Locally: `python3 -m http.server 8000` in this folder, then open `http://localhost:8000`.

## How it decides (v3)

- **Every card on its own.** Each card is tracked and read separately. A set is called as soon as
  *its own three cards* are read reliably. A hand, a card being dealt, or a misread card elsewhere on
  the table no longer blocks everything.
- **Reliable reading.** A card counts as known when its last two readings agree and the combined
  certainty is high. The reader is calibrated, so "90% sure" means roughly that. A card that was
  covered, moved, or swapped is read again before it is trusted.
- **Compute where it matters.** New, uncovered and moved cards are read first. Known cards get a
  quick re-check about every 0.7 s. Reading may take up to half as long as detecting (at least
  40 ms), so a fast phone reads every card that needs it each step and a slow one a few.
- **No lock-in.** The detector searches the whole frame every other step and a region around the
  cards in between, so it can't get stuck on part of the table. It always runs at 640 px; the
  320/480 fallbacks are gone because they couldn't see the cards.
- **Sets stay up** until one of their cards is picked up. Several sets are shown in different colours.
- Models are loaded one after another, so both get WebGPU. Settings → bottom line shows the backend
  per model.

## Learn mode: play against the app (🎓)

For one player. Put the phone on a stand and tap 🎓. When the board is complete (12 cards, or 15/18
after a board without a set) the app silently starts a race: it draws its own "find time" from a model
of *your* speed and only calls a set when that time is up, unless you take one first. Your only
settings: **how often the app should win (25–75 %)** and **🎤 voice**. 📈 opens your progress.

- **Your speed, per kind of set.** Each set on the board has its own "find rate" for you, depending on
  which attributes are the same or all different (and which colour/shape/fill/number they share), and
  on how many cards lie on the table. The model is updated after every round (Bayesian, with rounds the
  app won counted as "not found yet by then"), drifts with your form, and is stored in this browser
  (export/import on the progress screen).
- **The app is a copy of you.** It plays with your own speed times `c = p/(1−p)`, so it wins with
  probability *p* on any board: fast on easy boards, slow on hard ones, and it tends to find the
  sets a person finds first. A slow correction keeps the real win rate on target.
- **Grabs, not hands.** Only cards that belong to a set count as touched when they move or get covered;
  a hand passing over the table does nothing. Your time is your first touch of the set you take. If you
  are within a short grace window of the app's call, the point is yours.
- **Hints** come when the app's random time leaves room, mostly for the kinds of sets you are slow at:
  first the kind ("look for a set with the same colour"), then one card, then a second card. Rounds
  with hints teach the model only "not found by the first hint".
- **After each round** a card shows who won, your time vs. what was expected, and why the three cards
  are a set (or why yours were not).
- **🎤 voice:** shout "SET!" and take the set. The app hears when the shout *started*, so the check
  (a 1 MB on-device keyword model, ~7 ms per clip) costs you nothing. When turning it on you can record
  one "SET!" to tune it to your voice, or skip that. While the microphone is open, iOS may make the
  app's own sound quieter.
- **Try it without cards:** `index.html?sim` shows a simulated table (click cards to take them; D deals
  3, S shouts "SET!", A starts an auto-player).

Design and module contracts: `LEARN_MODE.md`. Tests and simulations: `../scripts/learn/README.md`
(skill model), `../scripts/voice/README.md` (voice model).

## How well it works (test video, 1080p, warm indoor light)

Whole app replayed with the video as camera (headless Chromium on single-threaded WASM, about 3
steps/s, so a phone is faster). Last 36 s of the video were never used for training.

| | v1 | v2 | v3 |
|---|---|---|---|
| Sets on the table ≥1.5 s that got called | 2 of 10 | 0 of 10 | 9 of 10 |
| Wrong "Set!" calls | most calls | none (no calls) | 0 of 11 |
| Median time to call | 8.3 s | – | 1.0 s |
| Single-frame card reads correct (test part) | 76% | 76% | 99% |

The one missed set had its third card still in the dealer's hand.

## Files

- `index.html`: layout and settings
- `js/main.js`: main loop (detect → track → read → call)
- `js/runtime.js`: onnxruntime-web set-up and model loading
- `js/detect.js`: detector pre- and post-processing
- `js/classify.js`: straight card crops (GPU canvas) and the reader
- `js/tracker.js`: card tracks, evidence, what to read next
- `js/sets.js`: calling sets
- `js/draw.js`: overlay and set list
- `js/camera.js`, `js/sound.js`, `js/geometry.js`: camera, sound and geometry helpers
- Learn mode: `js/learn.js` (referee + its UI), `js/skill.js` (player model, the app's timing, hints),
  `js/mic.js` (microphone, onsets, calibration), `js/voice.js` (keyword model), `js/progress.js`
  (progress screen), `js/sim.js` (simulated table), `js/setinfo.js` / `js/cardart.js` (SET helpers,
  card drawings)
- `models/`: `detector_v3.onnx`, `classifier_v3.onnx`, `voice_set.onnx`

## Notes

- onnxruntime-web is loaded from the jsDelivr CDN.
- Licences: the original repo is MIT. The detector is an Ultralytics YOLO26 model, and Ultralytics
  models are AGPL-3.0. That's fine for a personal demo; check it before distributing anything.
  The voice model was trained partly on non-commercial data (ESC-50, some Piper voices); see
  `../scripts/voice/README.md`.
