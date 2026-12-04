# Learn mode — play SET against the app

Single-player mode. The phone (on a stand) watches the table. When the board is complete it secretly
starts a race: it draws its own "find time" from a model of *this* player's speed and calls a set when
that time runs out, unless the player is faster. The player sets one number: how often the app should
win (25–75 %). The app learns the player's speed per kind of set, stores it in the browser, gives
hints on the kinds of sets the player is weak at, and shows a progress screen.

UI inputs (only these): **🎓 learn mode on/off**, **"App wins N %" slider (25–75)**, **🎤 voice "SET!" on/off**.
Plus a **📈 progress** button (opens the progress screen).

---

## 1. Files and owners

No build step, plain ES modules, no new dependencies (onnxruntime-web comes from the CDN via `runtime.js`).
Code style: match the existing modules (compact, commented where the *why* isn't obvious).

| File | Owner | What |
|---|---|---|
| `docs/js/setinfo.js` | shared (done) | Pure SET helpers: `attrsOf`, `isSet`, `findSets`, `patternOf`, `PATTERNS`, `patternWords`, `sharedValues`, `cardWords`, `cardShort`, `explain`, `whyNot`, `thirdCard`, `setKey`. |
| `docs/js/cardart.js` | shared (done) | `cardSVG(label, {w})`, `cardsSVG(labels, opts)` — SVG card drawings. |
| `docs/js/sound.js` | shared (done) | added `say(text, opts)` (speech) and `audioBusyUntil()` (performance.now() until which the app's own sound may play). |
| `docs/js/runtime.js` | shared (done) | exports `createSession(name, url, eps?)`. |
| `docs/js/skill.js` | skill agent | Player model, the app's timing, hint planning, history, summary. Pure logic (no DOM). |
| `scripts/learn/*.mjs` | skill agent (+ mic agent: `mic_*.mjs`) | Node tests / simulations. |
| `docs/js/voice.js`, `docs/models/voice_*.onnx`, `scripts/voice/*` | voice agent | "SET!" keyword model + browser inference. |
| `docs/js/mic.js` | mic agent | Microphone capture, onset detection, calibration dialog, events. |
| `docs/js/learn.js`, `docs/js/sim.js`, `docs/js/main.js`, `sets.js`, `draw.js`, `tracker.js`, `docs/index.html` | referee agent | Round state machine, integration, UI controls, hint display, simulator. |
| `docs/js/progress.js` | progress agent | Progress screen overlay (creates its own DOM + CSS from JS). |

Only the owner edits a file. `skill.js`, `voice.js`, `mic.js`, `progress.js` currently hold **stubs**
with the final API so everyone can build against them. Do not edit this document; report contract
problems in your final summary instead. Extra fields/exports are fine; removing or renaming is not.

Conventions:
- Card labels 0..80 (`number*27 + color*9 + shape*3 + fill`); a set is a sorted label triple.
- Attribute order everywhere: number, color, shape, fill. Values: number 1/2/3, color red/green/purple,
  shape diamond/oval/squiggle, fill open/solid/striped.
- Pattern of a set: 4 chars N C S F, `S` = same, `D` = different (15 patterns, `SSSS` impossible).
- Inside the referee, times are `performance.now()` ms. Everything passed to/from `skill.js` is
  **seconds since the board became complete** (t = 0 at board start).
- localStorage keys start with `set.learn.` (skill + UI) or `set.voice.` (mic/voice).

---

## 2. skill.js — the player model and the app's timing

### API

```js
initSkill(store = globalThis.localStorage)   // load persisted state; idempotent. Node tests pass a Map-like {getItem,setItem,removeItem}.
getTarget() / setTarget(p)                    // app win target, clamped 0.25..0.75, persisted (set.learn.target)
planRound({ labels, sets?, nCards? }) -> RoundPlan   // called once when a board becomes complete
recordRound(result: RoundResult) -> { record, feedback }   // called once when the round is decided
summary() -> Summary
history() -> RoundRecord[]                    // oldest first
newGame()                                     // reset the session score (a new session also starts after 30 min idle)
resetSkill(); exportJSON() -> string; importJSON(str)
SKILL_VERSION
```

```js
RoundPlan = {
  id, nCards, sets: [[l,l,l], ...], noSet: bool,
  app: { t, setIndex },        // when the app calls (seconds after board start) and which set (-1 when noSet: then t = when it says "no set")
  hints: [{ t, level: 1|2|3, setIndex, text, say, cards: [label...] }],   // planned hints, all with t < app.t; may be empty
  expected: { median, p25, p75 },   // the player's predicted find time for this board (seconds)
  c, target,
}
RoundResult = {
  plan: RoundPlan,
  winner: 'player' | 'app' | 'none',
  how: 'grab' | 'voice' | 'call' | 'dealt' | 'wrong' | 'false_call' | 'abandoned',
  playerT: number|null,        // player's find time: first touch of the taken set's cards, or the voice onset
  takenSet: [l,l,l]|null,      // set the player took
  censorT: number|null,        // when the player did not win: last time we know they had not found a set
  appCalledT: number|null,
  hintsShown: [{ t, level, setIndex }],
  wrong: [{ t, labels }],      // wrong triples taken during the round
}
feedback = { expectedMedian, ratio, text } | null   // e.g. "2.1 s faster than expected"
```

Meaning of `how`: grab = player took a set first; voice = player shouted first and then took a set;
call = app called first (player took it afterwards or not); dealt = player added cards (with a set on the
board → app wins, censored; on a no-set board → player's no-set time); wrong = player took a non-set
(app gets the point only if the referee says so — see §3); false_call = shouted but took no set;
abandoned = board changed in a way that isn't a round result (camera moved, cards shuffled) → not scored, not learned from.

### Model (summary; the skill agent owns the details)

- Each set *s* on the board has a find rate for this player:
  `log λ_s = β0 + Σ_a β_same[a]·[a same] + β_alldiff·[DDDD] + Σ β_val[a][v]·[a same with value v] + β_n·log(nCards/12)`.
- Time to find any set: `T = t0 + W`, `P(W > w) = exp(-Λ w^k)`, `Λ = Σ_s λ_s` (Weibull proportional hazards;
  the set found first is s with probability λ_s/Λ).
- Likelihood per round is a Poisson regression with exposure `(T - t0)^k`: taken set counts 1, others 0;
  censored rounds (app won, player dealt, or a hint was shown — censor at the first hint) count 0 for all sets.
  Concave → Gaussian posterior updated with a few Newton steps per round (Laplace / assumed density filtering).
- Drift: process noise on β0 every round, a larger jump at session start ("today"), tiny noise on the rest.
- Priors: population-like defaults (fewer differing attributes → faster, same color is the strongest cue,
  all-different slowest; value effects 0 with small variance; more cards → slower per set).
- App: sample θ from the posterior, rates `c·λ_s`, draw the app's time from the same Weibull with total `c·Λ`
  and its set ∝ λ_s. With `c = p/(1-p)` the app wins with probability p. A slow integral correction
  `u += η(target − appWon)` (c = p/(1−p)·e^u) fixes model errors, plus mild balancing within a session so
  the session score stays near the target.
- Hints (planRound): only when the drawn app time leaves room (hint time ≥ the player's ~65th percentile
  for this board and well before app.t), more often for patterns/values the player is weak at, never too often.
  Level 1 = the category ("Look for a set with the same color"), level 2 = one card ("It uses the two
  striped red ovals", `cards:[l]`), level 3 = a second card. Texts via `setinfo.js`.
- No-set boards: separate small model for "time to see there is no set"; app.t = when the app says "no set". Unscored.

### Summary shape (the progress screen renders exactly this; see the stub for example values)

```js
{
  rounds, you, app, appRate, appRateRecent, target,
  session: { you, app, rounds, startedAt, hints },
  rating: { median, lo, hi },                       // predicted median find time (s) on a typical 12-card board, 80% interval
  ratingHistory: [{ day: 'YYYY-MM-DD', median, rounds }],
  patterns: [{ pattern, words, nSame, median, lo, hi, onBoard, found, missed, avgFoundT, confident }],  // 15, fastest first; median = time if it is the only set on a 12-card board
  attributes: [{ attr, sameFactor, lo, hi }],       // time multiplier when attr is same vs different (< 1 = faster)
  values: [{ attr, value, factor, lo, hi, n }],     // when attr is same with this value: multiplier vs that attr's average
  boardSize: { factorPer3, lo, hi },
  noSet: { median, n },
  hints: { rounds, solvedAfter },
  weakest: [{ pattern, words, reason }],            // up to 3, for coaching text
  recentMissed: [{ at, nCards, set, pattern, words, appT, otherSets }],   // last 20 app wins, newest first
  model: { k, t0, nObs, version },
}
```

---

## 3. Referee — learn.js (+ main.js / sets.js / draw.js / tracker.js / index.html)

When learn mode is off, the app behaves exactly as now.

**Board complete.** ≥ 12 live cards (or the 15/18 after a no-set board; or any multiple of 3 ≥ 3 that has been
stable 2.5 s, for the end of the deck), all known, none moving, label multiset unchanged for ~400 ms.
Board start `t_board` = when the last card of this board settled (appeared or stopped moving), not when
the app finished reading it. The app's call can never come before the board is read.

**During the race** nothing about sets is shown or said. A small neutral indicator says the board is read
and the clock is running. Card outlines may stay (dim), no labels.

**Grab detection (a hand in view is not a grab).** A *touch* is a card that belongs to at least one set
on the board starting to move or being covered while the cards around it are still seen. Only touches of
set cards count. A touch puts the app's call **on hold** (max ~1.5 s after the last touch, ~3 s total);
if the touched cards come back unchanged the hold ends and the app may call at once if its time passed.
A set is **taken** when its three labels are gone from the board for ~0.8 s (decide by labels, not
track ids). Player's time = earliest touch of the taken cards in this round.

**Who wins.** Player if their touch (or voice onset) is before the app's call + grace (~0.35 s + one
processing step). Otherwise the app. After the app calls, it outlines its set and says/beeps "SET!";
the player then takes those cards (that ends the round, still the app's point).

**Voice.** `onset` → hold the call (up to ~0.6 s) while mic.js checks it. `shout` → the player claims at
the onset time; they must take a set within ~7 s, else `false_call` (app's point). `reject` → release.

**Other outcomes.** Three cards taken that are not a set → "Not a set: two red and one green" with the
explanation card; round continues (recorded in `wrong`). Player adds cards while a set exists → reveal
"There was a set!" (app's point, censored). No-set board → at `plan.app.t` say "No set — deal 3 more";
if the player deals first that is their no-set time. Board scrambled / camera moved → `abandoned`.

**Hints.** Execute `plan.hints` at their times: show the text, say it (`sound.say`), outline the
hinted cards in a distinct "hint" style. Never after the app called.

**After each round** show a result card: winner, time, `feedback.text`, and a "why it's a set" explanation
of the set (cards via `cardart.js`, rows via `setinfo.explain`). Big readable score "You 5 – 3 App".

**Controls** (persisted): 🎓 toggle, "App wins N %" slider 25–75 (shows the recent real rate), 🎤 toggle
(`mic.enableMic({calibrate:'ask'})`), 📈 button (`progress.openProgress()`). Tap the score → new game.

**Simulator** (`?sim` in the URL): replaces camera + models with a simulated table drawn with `cardart`,
feeding tracks directly, so the whole learn loop can be tested on a desktop. Click cards to touch/take them,
keys for "deal 3", "fake shout" (`mic.fakeShout`), and an auto-player (configurable speed/preferences) for soak tests.

---

## 4. mic.js — microphone

```js
enableMic({ calibrate: 'ask'|'force'|'never' }) -> Promise<{ ok, calibrated, error? }>   // from a user gesture
disableMic(); micEnabled(); recalibrate(); micLevel() -> 0..1
onVoice(cb) -> unsubscribe   // cb({type:'onset', t}) then cb({type:'shout', t, p, sim}) or cb({type:'reject', t, p})
fakeShout()                  // dev helper
```

- Own `getUserMedia({audio})` stream (echoCancellation on), AudioWorklet capture, 16 kHz ring buffer.
- Onset detection over an adaptive noise floor; `t` = performance.now() of the sound's start, corrected for
  input latency. Ignore onsets while `sound.audioBusyUntil()` is in the future (+ a margin).
- Check each onset with `voice.scoreClip()` on the clip the model expects; with a calibration, also use
  `similarity()` to the calibration embedding and the calibration's loudness/duration.
- Calibration dialog (own DOM): when enabling with no calibration stored, ask "Say SET! once, like in the
  game" with Record and Skip; show a level meter and whether it was heard; store in `set.voice.calib.v1`.
  Skipping is fine (defaults are used).

## 5. voice.js — "SET!" model

```js
VOICE_SR = 16000; CLIP_SAMPLES; ONSET_OFFSET; VOICE_THRESHOLDS = { p, pCalibrated, sim }
loadVoice() -> Promise<{ backend }>       // await modelsReady first, then runtime.createSession (WebGPU, WASM fallback)
scoreClip(Float32Array(CLIP_SAMPLES)) -> Promise<{ p, emb, ms }>   // p = P("SET!"), emb = L2-normalised embedding
similarity(a, b) -> cosine
```

Small on-device model (target < 2 MB, < 15 ms per clip), feature extraction inside the ONNX graph (raw
waveform in) so training and browser match exactly. Must reject other words, claps, knocks, card sounds.

## 6. progress.js — progress screen

```js
openProgress(); closeProgress()
```

Full-screen overlay (own DOM + CSS, dark like the app, portrait and landscape) rendering `summary()`:
score and win rate vs target; speed rating with a trend; the 15 patterns fastest → slowest with intervals
and counts (uncertain ones marked "needs more rounds"); attribute and value effects as plain sentences
and bars; weakest patterns as coaching text; recently missed sets drawn with `cardart`; export / import /
reset (with confirm).
