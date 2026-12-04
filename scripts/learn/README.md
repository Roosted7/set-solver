# Learn mode: player-skill model tests

Node (≥ 22) tests and simulations for `docs/js/skill.js` (contract: `docs/LEARN_MODE.md` §2). No dependencies.

```sh
node scripts/learn/test_skill.mjs                 # unit checks, < 1 s
node scripts/learn/sim.mjs all --seeds 8          # simulations (a)–(e); or winrate | recover | speedup | hints | timing
node scripts/learn/calibrate_prior.mjs 14         # re-solve the prior β0 for a 14 s novice rating
```

`sim.mjs` prints its results and saves JSON in `<main checkout>/scratch/learn-skill/` (gitignored).
`common.mjs` holds a `localStorage` stand-in (`MemStore`), a seeded RNG and board helpers.

## The model in short

- **Per set:** `log λ_s = x_sᵀβ` with 19 features: an intercept, 4 "attribute is the same" indicators, all-different,
  12 "same with value v" indicators, and `log(nCards/12)`.
- **Find time:** `T = t0 + W` with `P(W > w) = exp(−Λ (w/5 s)^k)` and `Λ = Σ λ_s`. The 5 s reference keeps β0 and k
  nearly uncorrelated.
- **Shape and offset:**
  - **k is learned together with β.** The full Weibull log-likelihood is jointly concave in (β, k), so k is
    parameter 20 of the same Gaussian posterior. It settles on its own as its variance shrinks; no grid is needed.
  - **t0 = 0.8 s is fixed.** It is the fastest see-and-reach time; learning it as well would trade against k.
- **Update:** each round runs a Laplace/ADF step (damped Newton on log prior + log likelihood). There is no timing
  update for abandoned rounds or rounds that ended on a wrong triple. A find after a hint is censored at the first
  hint, and exposures below 0.25 s are clamped.
- **Skewness correction:** the Laplace mode of a Poisson-type update sits above the posterior mean in log-rate.
  Filtering with modes drifted the estimate about 5–8 % towards "too fast", so each step adds the first-order
  correction `½·Σ·T[Σ]` (T = third derivatives of the log-likelihood). In a 1-D check against quadrature this cuts
  the error of a single update from 0.13 to 0.002.
- **Drift:**
  - β0 gets +0.03 variance per round, +0.3 at a new session (more than 30 min idle).
  - All other parameters get 1e-4 per round, and k gets 2e-5.
  - On top, β0 gets extra variance when an EWMA of the clipped martingale residual (taken − Λ·H) shows the player
    has been persistently faster or slower than predicted. The clipping means one odd round alone cannot trigger it.
- **Priors** are set so a brand-new player's typical 12-card board has a median of 14 s:

  | Parameter | Prior (log-rate units) | Effect on time (k = 1.6) |
  |---|---|---|
  | same number / colour / shape / fill | 0.6 / 1.0 / 0.6 / 0.45, sd 0.5 | × 0.69 / 0.54 / 0.69 / 0.76 |
  | all-different (extra) | −0.3, sd 0.5 | slowest pattern |
  | each value | 0, sd 0.25 | none |
  | log(nCards/12) | −1.5, sd 0.6 | +23 % per set for 12 → 15 cards |
  | k | 1.6, sd 0.25 | |
  | β0 | −3.83, sd 1.2 | 3–5 rounds move the rating 2–3× |

  This gives single-set medians on 12 cards of 12 s (same number, colour and shape) to 53 s (all different).
  On random boards, the first boards' predicted medians are 15 s at the median and 9–31 s from p10 to p90.
- **No-set boards:** `log(T − 1 s) ~ N(μ + log(n/12), 0.5²)`, with a Gaussian posterior on μ (prior median 25 s) and
  censored updates when the app says "no set" first. These rounds are unscored.
- **App:**
  - θ is drawn from the posterior; the app's time comes from the same Weibull with rate `c·Λ(θ)`, and its set is
    picked ∝ λ_s(θ).
  - `c = p/(1−p)·exp(u + bal)`. u is the persisted integral correction `u += 0.07·(target − appWon)` over scored
    rounds, clamped to ±1.5. bal = clamp(0.1·(target·n − appWins), ±0.3) over the current session.
- **Hints:**
  - Only when the drawn app time leaves room: the first hint comes at or after the player's 65th percentile for
    this board (and at least 3 s), later levels every max(3 s, 0.3·median), and all at least 2 s before `app.t`.
  - P(hint | room) = 0.2 + 1.0·(log time ratio of the weakest set on the board vs the player's own average set),
    capped at 0.85.
  - At most 3 rounds with hints shown in any 9; none before 5 timing observations.
  - Hints target the weakest set. Level 2 and 3 name cards that are in no other set on the board first.

## Results

All simulations use real dealing (81-card deck, +3 on a no-set board, end of deck → new game), a 0.4 s referee grace
for the player, 2 % abandoned rounds, 1 % wrong-triple rounds, and a 20 h break every 40 rounds. The synthetic
players deliberately differ from the prior:

| Player | Rating | k | t0 | Notes |
|---|---|---|---|---|
| avg | 8 s | 1.8 | 0.7 s | shape and fill barely help, purple and striped slow, three of anything a bit faster |
| novice | 20 s | 1.3 | 0.9 s | |
| expert | 3.5 s | 2.4 | 0.6 s | |

Results are from `node scripts/learn/sim.mjs all --seeds 8` on 2026-12-04.

### Unit checks (`test_skill.mjs`): 58/58 pass

- **Features and likelihood**
  - Features agree with `patternOf` on all 1080 sets.
  - Gradient and negative Hessian match finite differences (rel. error ~1e-10).
  - The Newton step reaches a stationary point (|∇| ~1e-15).
  - The skew-corrected step matches the exact 1-D posterior mean by quadrature (error 0.002, vs 0.13 for the plain mode).
- **Priors**
  - A new player has a rating of 14 s and a board median of 14.7 s (p10–p90 8.8–31 s).
  - The pattern order is right, same colour is the strongest cue, and bigger boards are slower per set.
  - Three fast rounds take a new player from 14 s to 3.8 s.
- **Board edge cases**
  - The no-set path: an observed time lowers μ, a censored one raises it, the round is unscored, and β is untouched.
  - Abandoned rounds leave the model untouched; wrong-only rounds leave the mean untouched but are scored.
  - 1-set, 3-card and empty boards work.
- **Hints:** times, texts and cards are right, and a hinted win is censored at the first hint.
- **Feedback:** the texts are right.
- **Summary**
  - The shape matches the contract, plus the extras.
  - The delta-method daily rating interval matches the sampled one (9.73–18.66 vs 9.72–19.14 s).
  - `patterns[].missed` and `recentMissed` are correct and contain only real sets.
- **Persistence**
  - Reload, export/import, rebuilding the model from history after a corrupt or old model (exact), corrupt
    storage, and target clamping all work.
  - The session resets on `newGame` and after 30 min idle.
  - Chunked history: a round rewrites only the open chunk, reload is identical, the cap at 5000 drops the oldest
    chunk, and on a quota error the oldest history goes first without throwing.

### (a) App-win rate vs target, scored rounds 50–400 (8 seeds each)

| Player | Target 0.25 | Target 0.5 | Target 0.75 |
|---|---|---|---|
| avg | 0.256 (worst 0.027) | 0.504 (0.014) | 0.740 (0.015) |
| novice | 0.253 (0.019) | 0.497 (0.020) | 0.741 (0.015) |
| expert | 0.251 (0.016) | 0.494 (0.024) | 0.732 (0.031) |

Each cell is the mean over seeds, with the worst |error| of a single seed in brackets. All 72 runs are within
±3.1 points. Seed-to-seed sd is 0.005–0.013, below binomial noise, because the integral term cancels accumulated
error.

The integral term ends at u ≈ +0.3…+0.7 for the expert at 0.5–0.75: the 0.4 s grace is large against a 3.5 s
player. Rounds 1–49 are a bit further off (expert at 0.75: 0.66) while u builds up.

### (b) Effects after 300 rounds (target 0.5, 8 seeds; truth → estimate ± sd over seeds)

- **avg:** rating 8.0 → 8.8 ± 2.1 s; k 1.8 → 1.90 ± 0.12.
  - Same-factors:

    | Attribute | Truth | Estimate | Truth inside the 80 % interval |
    |---|---|---|---|
    | number | 0.57 | 0.61 ± 0.07 | 7/8 seeds |
    | colour | 0.48 | 0.47 ± 0.04 | 7/8 |
    | shape | 0.85 | 0.82 ± 0.07 | 7/8 |
    | fill | 0.96 | 0.98 ± 0.11 | 6/8 |

  - Values: purple 1.20 → 1.07, striped 1.16 → 1.09, number 3 0.89 → 0.94. The signs are right but the effects
    are shrunk by the value prior (sd 0.25). Null values average |log factor| 0.03.
  - Pattern medians: Spearman ρ 0.996 with the truth, mean |log error| 0.09, 94 % marked confident.
- **novice:** rating 20.0 → 20.3 ± 6.7 s; k 1.3 → 1.48.
  - Same-factors: 0.68/0.40/0.70/0.63 → 0.66/0.43/0.72/0.69.
  - Pattern medians: ρ 0.971, 45 % confident. A slow player gives fewer observations per minute.
- **expert:** rating 3.5 → 3.7 ± 0.6 s; k 2.4 → 2.24.
  - k is biased low because the true t0 is 0.6 s, not 0.8 s.
  - Same-factors: 0.75/0.66/0.72/0.81 → 0.75/0.65/0.71/0.82.
  - Pattern medians: ρ 1.000, 100 % confident.
- **Board-size factor per +3 cards:** 1.13 → 1.19, 1.36 → 1.29, 1.12 → 1.15 (avg, novice, expert). Few boards are
  not 12 cards, so the estimate stays near the prior.

### (c) Player becomes 2× faster at round 150 (64 runs per target, avg player)

These numbers average the exact P(app wins) for each plan over all runs. The realised rate tracks it.

| Target | P(app) before | Rounds 150–155 | 155–160 | 160–165 | 165–170 | 170–200 | 5-round mean back within 0.05 |
|---|---|---|---|---|---|---|---|
| 0.25 | 0.27 | 0.14 | 0.23 | 0.24 | 0.24 | 0.23 | after 5 rounds |
| 0.5 | 0.51 | 0.33 | 0.41 | 0.43 | 0.48 | 0.50 | after 15 rounds |
| 0.75 | 0.74 | 0.58 | 0.68 | 0.69 | 0.70 | 0.72 | after 8 rounds |

The "back after" count has about ±3 rounds of Monte-Carlo noise: other runs of the same settings gave 11/8/8.

The model's rating, at target 0.5 over 24 runs, moves 8.14 → 6.34 → 4.89 → 4.32 s at rounds 149, 152, 155 and
158 (truth 8.0 → 4.35). It has adapted within about 8 rounds. The same-factors do not move:
0.57/0.47/0.80/0.92 at round 149 and 0.57/0.48/0.79/0.93 at round 165.

How the drift was tuned (`scratch/learn-skill/drift.mjs`, 24–48 runs): plain β0 noise trades adaptation against
steadiness.

| Drift setting | Rounds back (targets 0.25/0.5/0.75) | Stationary RMS log-rating error (avg/novice/expert) |
|---|---|---|
| q 0.03 | 12/15/12 | 0.21/0.30/0.13 |
| q 0.08 | 7/9/9 | |
| Adaptive inflation, unclipped | 6/8/5 | 0.26/0.37/0.15 |
| Adaptive inflation, clipped (chosen) | 8–15 | 0.24/0.32/0.15 |

Unclipped, single slow rounds of the heavy-tailed novice set the inflation off. Clipping fixes that, at a small
cost in speed.

### (d) Hints (8 seeds × 400 rounds, avg player)

| Target | Hints planned | Hints shown | Solved after a hint | Planned on boards with a truly weak set¹ vs other boards |
|---|---|---|---|---|
| 0.25 | 31 % | 10.9 % | 91 % | 43 % vs 12 % |
| 0.5 | 13 % | 4.7 % | 74 % | 18 % vs 5 % |
| 0.75 | 2 % | 0.4 % | 70 % | 3 % vs 0.5 % |

¹ A set more than 1.35× slower than the player's average set.

- **Targeting:** the hinted set is the truly weakest set on the board in 94–99 % of hinted rounds; a random pick
  would be 43–47 %. The hinted patterns are DDDD 66–70 %, then same-fill and same-shape (DDDS, DDSD), which are
  this player's weak attributes.
- **Rate limit:** never more than 3 hinted rounds in any 9 consecutive rounds.
- **Frequency:** hints are rare when the app is strong. "First hint at the player's 65th percentile, 2 s before the
  app" rarely fits when the app wins 75 %. Raising `CFG.hintBase` or lowering the percentile would show more.
- **No bias from hinted rounds.** Stress setting: a hint whenever the timing allows, target 0.25, 16 seeds; values
  are log(estimate/truth).

  | Mode | Hints shown | Rating | All patterns | Weak patterns |
  |---|---|---|---|---|
  | Hints off | 0 % | +0.048 ± 0.040 | +0.036 | +0.010 |
  | Hints on (censored at the first hint) | 17 % | +0.025 ± 0.048 | +0.007 | +0.025 |
  | Naive (hinted wins learned as finds) | 20 % | −0.004 | −0.056 | **−0.153** |

  Censoring keeps the estimates where they are without hints. Learning hinted wins as normal finds would make
  the player look 15 % faster on exactly the patterns the hints target.

### (e) Speed

Measured in node 26 on a desktop that was heavily loaded by other jobs (load average 30–50 on 16 cores).

| Call | No storage, 400 rounds | Persisted, 4,500-round history (1.56 M chars) |
|---|---|---|
| `planRound` | 0.05 ms median | 0.06 ms median |
| `recordRound` | 0.25 ms median | 1.2 ms median, 2.9 ms p95 |
| `summary()` after a round | 5.6 ms median, 16 ms max | 9.5 ms median, 21 ms p95 |
| `summary()` unchanged | | 2.5 ms |
| `summary()` first call | | 15–60 ms |

- With persistence, each round rewrites only the open history chunk of at most 500 records. Before this change,
  `recordRound` took 48 ms because it re-serialised all 1.5 M chars of history every round.
- The first `summary()` call scans the history once, then the counts are kept incrementally.

## Known limitations

- Hinted rounds only teach "not found by the first hint". Very weak patterns therefore learn a bit more slowly when
  hints are frequent.
- Value effects are deliberately shrunk (prior sd 0.25). A real 20 % value effect shows up as about 7–9 % after
  300 rounds.
- t0 is fixed at 0.8 s. A player whose true minimum is much lower gets a slightly low k (expert: 2.24 instead of
  2.4, rating 6 % slow).
- A sudden speed change still costs about 10 rounds of off-target results. A faster setting makes the rating
  jumpier for a stable player; see (c).
- The controller makes the long-run rate exact but needs about 50 rounds to absorb fixed biases such as the
  referee's grace period.
- Board-size and no-set effects see little data in normal play and stay close to their priors.
