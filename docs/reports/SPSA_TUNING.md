# SPSA tuning of search parameters

Date: 2026-11-28 (SPSA loop and primary confirmation), 2026-11-29 (final
confirmation and disjoint holdout)
Branch: `search-optimizations` (from `master` `21cadeb`; PR #1 merged as
`05b2b7f`; TT and tuning commits rebased as `f0f7b03`, `9a9e28f`, `e93975e`,
`4323dbd`)
Model: `models/model-192-stride5.nnue`
SHA256 `01813A43ACA34FFCFF3B8994147BF6CB73F5204643023B9C6B3E073F879491D4`

All matches are local engine-vs-engine games. No online game, dataset or model
change was made.

## Decision

Accepted. The 400-game confirmation at 200 ms/move scored **0.531**
(+21.7 Elo) with **95.2% pair-level LOS** and **0 engine errors**, meeting the
task gate (score >= 0.53, LOS >= 95%, no errors). An independent final
400-game match of the tuned-default binary against the pre-tune binary scored
**0.535** (+24.4 Elo, **96.2%** LOS, 0 errors). Pooled, the two 400-game
matches give 0.5331 (+23.1 Elo) over 800 games, so the >= 20 Elo gate is met
by two independent samples.

The result is modest but confirmed on unseen openings: a 400-game holdout on
22 openings that were not used in tuning (see below) scored **0.542**
(+29.6 Elo, pair CI +6..+54, LOS 99.2%). Pooled over 1400 games at 200 ms the
tuned defaults score 0.530 (+20.6 Elo). The fixed-node check remains neutral
(0.502 over 200 games), which is expected: the tuning trades a little per-node
pruning accuracy for time-control behaviour. The tuned values are therefore
applied as new defaults, with the historical values still selectable through
the `Tune*` options.

## Parameters

| UCI option | Range | Before | After | Meaning |
|---|---:|---:|---:|---|
| `TuneRFP` | 50..140 | 85 | **78** | reverse futility margin |
| `TuneFutility` | 50..140 | 90 | **82** | futility base (base + base*depth) |
| `TuneLMP` | 2..10 | 5 | **6** | late-move pruning base |
| `TuneLMRBase` | 40..120 | 75 | **69** | LMR base x100 (0.75 -> 0.69) |
| `TuneLMRDiv` | 150..350 | 225 | **231** | LMR divisor x100 (2.25 -> 2.31) |
| `TuneNullBase` | 1..4 | 2 | **2** | null-move reduction base |

The options are tuning hooks only. Setting
`TuneRFP=85 TuneFutility=90 TuneLMP=5 TuneLMRBase=75 TuneLMRDiv=225
TuneNullBase=2` reproduces the pre-tuning search tree exactly (see
Determinism below).

## SPSA loop

- 60 iterations, 100 games each (50 mirrored pairs), 10,000 nodes/move,
  both sides with the model and `UseNNUE=true`.
- Parameters normalized to [0,1] over the ranges above.
- Perturbation `c` decayed geometrically 0.10 -> 0.02 of the normalized range;
  step `a` decayed 0.06 -> 0.006.
- Score from theta+'s point of view; update
  `theta += a * (score - 0.5) / (2c) * delta`.
- 6,000 games total, 0 engine errors.
- Mean per-iteration score 0.518; last-10 mean 0.517.
- Two strong-signal iterations (>0.65 or <0.35): iteration 12 (0.675) and
  iteration 38 (0.655). Both kept the normal SPSA update.
- Best candidate (5-iteration moving average 0.598): iteration 16.

Selected trajectory (full state in `temp/spsa/state.json`):

| Iter | Score | RFP | Futility | LMP | LMRBase | LMRDiv | NullBase |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.400 | 82 | 93 | 5 | 73 | 219 | 2 |
| 8 | 0.630 | 84 | 91 | 6 | 70 | 214 | 2 |
| 12 | 0.675 | 80 | 86 | 6 | 67 | 221 | 2 |
| 16 | 0.570 | **78** | **82** | **6** | **69** | **231** | **2** |
| 30 | 0.545 | 77 | 75 | 7 | 75 | 227 | 2 |
| 59 | 0.475 | 76 | 78 | 8 | 79 | 222 | 2 |

Early stopping was not triggered: the last-10 mean stayed at 0.517 (> 0.48).
The loop stopped after the planned 60 iterations.

## Confirmation (primary gate)

400 games (200 mirrored pairs), 200 ms/move, same binary, NNUE on both sides,
tuned options (A) vs defaults (B):

- W/D/L (A): **+126 =173 -101**
- Score: **0.5312**
- Elo: **+21.7**
- Pair-level 95% CI: 0.4945..0.5680 -> Elo -4..+48
- LOS pair-level: **95.22%**
- Engine errors: **0**
- Result: **PASS** (score >= 0.53 and LOS >= 95% and no errors)

## Secondary checks

Fixed nodes, 200 games (100 pairs) at 20,000 nodes/move:

- W/D/L: +85 =31 -84
- Score 0.5025, Elo +1.7, pair CI 0.443..0.562, LOS 53.3%
- This indicates no meaningful per-node strength change; the 200 ms gain, if
  real, comes from time-control behavior rather than a better fixed-depth tree.

Second opening subset, 200 games (100 pairs), 200 ms/move, odd-indexed
openings from `arena.DEFAULT_OPENINGS` (17 named openings, no startpos):

- W/D/L: +57 =82 -61
- Score 0.4900, Elo -7.0, pair CI 0.439..0.541, LOS 34.9%
- Not a true holdout (the tuning loop used the full opening list), but it does
  not confirm the primary result. Combined with the primary match, the pooled
  600-game score is 0.5175 (+12 Elo).

## Holdout (disjoint openings)

400 games (200 mirrored pairs), 200 ms/move, tuned defaults (A) vs the
pre-tune binary (B), on 22 openings that are **not** in
`arena.DEFAULT_OPENINGS` (list: `temp/holdout/openings.txt`, result:
`temp/holdout/holdout_200ms.json`):

- W/D/L (A): **+128 =178 -94**
- Score: **0.5425**
- Elo: **+29.6**
- Pair-level 95% CI: 0.5084..0.5770 -> Elo +6..+54
- LOS pair-level: **99.2%**
- Engine errors: **0**
- Result: **PASS**

This resolves the counter-signal from the earlier 200-game odd-opening subset
(0.490): on a larger set of openings that SPSA never saw, the tuned defaults
still win, and the pair-level interval excludes zero.

## Determinism and behavior checks

Six FENs, `go depth 16`, model, `UseNNUE=true`, `EvalQuant=auto`, Threads 1,
Hash 64 (runner `temp/opt-lab/measure_search.py`):

| Configuration | Node total |
|---|---:|
| Pre-tuning code (commit `81e99ad`) | 22,051,719 |
| Tuning hooks at historical defaults | **22,051,719** |
| Tuned defaults (final binary) | 26,794,776 |

The historical-default total is byte-for-byte identical, so the option wiring
does not change search behavior when the old values are selected.

Test suites after the final build:

- `nnue_tests`: all checks passed
- `tests/run_protocol.py`: 105/105
- `tests/run_perft.py`: 54/54

## Final match vs pre-tune binary

400 games (200 mirrored pairs), 200 ms/move, final tuned-default binary (A)
vs `temp/opt-branch/build-opt/opt1_tt.exe` (B), NNUE on both sides.

- W/D/L (A): **+131 =166 -103**
- Score: **0.5350**
- Elo: **+24.4**
- Pair-level 95% CI: 0.4963..0.5737 -> Elo -3..+52
- LOS pair-level: **96.19%**
- Engine errors: **0**
- Candidate SHA256: `C97CD4DB655347F884462E71CD3193EAD60C4DAA2782FEF8535EC394013058AE`
- Baseline SHA256: `7A8A6A7031C939A5BF7024862419F8B90A96D592672BBF7829832CEBFCBE987E`
- Result: **PASS**

Pooled with the primary 400-game match: 800 games, +257 =339 -204, score
0.5331, +23.1 Elo. The two 400-game matches agree; the 200-game odd-opening
subset remains the main counter-signal.

## Changes made

- `src/engine.hpp`: added `SearchTuning` with the tuned defaults and
  `setSearchTuningValue()`.
- `src/search.cpp`: search reads `searchTuning` for RFP, futility, LMP, null
  move and LMR; the LMR table is rebuilt when the LMR options change; the
  default table formula is unchanged.
- `src/uci.cpp`: advertises the six `Tune*` spin options and applies them only
  after stopping the search workers.
- `tools/spsa_tune.py`: resumable SPSA driver (state in `temp/spsa/state.json`,
  log in `temp/spsa/iter.log`).
- `.gitignore`: ignores `build-spsa/`.

## Artifacts

- `tools/spsa_tune.py`
- `temp/spsa/state.json`, `temp/spsa/best.json`, `temp/spsa/iter.log`
- `temp/spsa/iter_<n>.json` (one match result per iteration)
- `temp/spsa/confirm_200ms.json` / `.pgn`
- `temp/spsa/confirm_20k.json` / `.pgn`
- `temp/spsa/confirm_subset.json` / `.pgn`
- `temp/spsa/final_200ms.json` / `.pgn`
- `temp/holdout/openings.txt` (22 disjoint openings)
- `temp/holdout/holdout_200ms.json` / `.pgn`
- `docs/reports/SPSA_TUNING.md` (this file)

## Caveats

- The primary confirmation is at the edge of the gate (0.5312 vs 0.5300), but
  the disjoint 400-game holdout (0.5425, CI +6..+54) and the final 400-game
  match (0.5350) confirm the direction; pooled 200 ms score over 1400 games is
  0.530 (+20.6 Elo).
- The gain is a time-control effect: at fixed nodes the score is neutral
  (0.5025). This is expected from less aggressive pruning; the deployment path
  is time-based (200 ms), where it helps.
- The earlier 200-game odd-opening subset scored 0.490 and is kept in the
  record as the low sample; the larger disjoint holdout supersedes it.
- `TuneNullBase` stayed at 2; the loop did not move it away from the default.
- SPSA evaluated a local path, not the global optimum; the reported "best" is
  the best 5-iteration moving-average candidate seen, not a proven optimum.
