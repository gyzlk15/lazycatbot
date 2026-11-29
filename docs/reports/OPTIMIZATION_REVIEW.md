# Optimization review (2026-11-28)

Scope: search, evaluation and build of the current code (master `21cadeb`
after PR #1 was merged as `05b2b7f`).
All measurements are local, single-threaded, `EvalQuant=auto`, Hash 64 MB.

Environment:

- CPU: Intel i5-12400 (6P/12T, AVX2 + AVX-VNNI, no AVX-512)
- Compiler: MSVC 14.51, `/O2 /arch:AVX2`
- Model: `models/model-192-stride5.nnue` (18.9 MB, int8 path)

Method: 6 fixed FENs, `go depth 16`, totals of nodes and wall time. Node counts
are deterministic, so they are the reliable metric; wall time on a desktop has
~4% run-to-run noise.

## Baseline (depth 16, 6 positions)

| Run | Nodes | Time | NPS |
|---|---:|---:|---:|
| 1 | 25,366,359 | 18,233 ms | 1.39M |
| 2 | 25,366,359 | 17,467 ms | 1.45M |
| 3 | 25,366,359 | 17,403 ms | 1.46M |

Bench for reference: classical 2.13M NPS, NNUE 192 int8 1.45M NPS
(`bench 10`, both runs at their own tree shape).

## 1. Transposition table key includes the halfmove clock (high impact)

`Position::transpositionKey()` returns `key ^ Zobrist::rule50[halfMove]`, so the
same position reached with a different 50-move counter maps to a different TT
slot. Standard engines keep the clock out of the key and handle rule-50
separately (the search already disables TT cutoffs at `halfMove >= 90`).

Experiment: `return key;` (guard unchanged), same build otherwise.

| Metric | Baseline | No rule50 | Delta |
|---|---:|---:|---:|
| Nodes at depth 16 | 25,366,359 | 22,051,719 | **-13.1%** |
| Time | 18,233 ms | 15,883 ms | -12.9% |
| NPS | 1.39M | 1.39M | unchanged |

Strength check, direct A/B at 20k nodes, same binary except the key
(candidate = patched, baseline = unpatched), NNUE on both sides:

| Games | W/D/L | Score | Elo | 95% pair CI | LOS |
|---:|---:|---:|---:|---:|---:|
| 100 | 49/20/31 | 0.590 | +63 | -6 .. +138 | 96% |
| **200** | **99/41/60** | **0.598** | **+69** | **+21 .. +119** | **99.8%** |

0 engine errors/restarts.

Rule-50 spot checks (halfmove 98/99 vs 0, mate-in-1, KP endgame): identical
best moves, no mate/draw inversion. Scores move slightly (21 -> 34 cp,
159 -> 153 cp), which is expected when TT hits differ.

Implementation notes:

- Return `key` from `transpositionKey()`; keep the `halfMove >= 90` cutoff guard.
- Optional safety: the packed TT data word has 3 spare bits; store
  `halfMove >> 4` there and skip cutoffs when the bucket differs (bounds clock
  mismatch to 15 plies) at the cost of part of the gain.
- Add regression tests for 50-move/repetition positions and rerun
  `run_protocol.py` / `run_robustness.py`.
- Re-run the A/B at 200 ms before shipping.

## 2. Whole-program optimization (LTO): no measurable gain

`CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON` (`/GL` + `/LTCG`), same nodes.

| Build | Times (3 runs) | Median |
|---|---|---:|
| Baseline | 18,406 / 17,476 / 17,403 ms | 17,476 ms |
| LTO | 17,799 / 17,192 / 18,004 ms | 17,799 ms |

Within noise. Worth revisiting with PGO (`/GENPROFILE` + `/USEPROFILE`), which
usually matters more than LTO for engines; needs a quiet benchmark run.

## 3. Lazy move ordering instead of `std::sort` per node: neutral

Replaced the full sort in `negamax`/`quiescence` with selection of the next best
move and dropped the `ScoredMove` copy.

| Metric | Baseline | Lazy order |
|---|---:|---:|
| Nodes | 25,366,359 | 25,597,810 (+0.9%) |
| Best time | 17,403 ms | 16,991 ms (-2.4%) |

Node count changes slightly because tie order differs; the speed gain is inside
run-to-run noise. Not worth the churn on its own, but it removes a 2 KB stack
copy per node if combined with other search work.

## 4. Other opportunities (not yet measured)

Ranked by expected value / effort:

1. **Qsearch TT probe** (low effort, expect 2-5% nodes). Quiescence never probes
   the TT today; a depth-0 probe with bound cutoffs and the TT move first is the
   standard fix.
2. **2-way TT buckets** (medium effort, expect 1-3% nodes). The table is
   single-slot 16 B. Two slots per bucket (32 B) improve retention and reduce
   depth-based evictions; keep the lock-free tag/data scheme.
3. **NNUE int8 FC1 blocking** (medium effort). The int8 path computes one output
   at a time and reduces 8 int32 lanes scalar per output (32 outputs x 8 lane
   adds per eval). Accumulating 8 outputs at once and doing one horizontal
   reduction per group should cut eval time; this is the largest CPU cost after
   the feature transformer.
4. **AVX-VNNI path** (medium effort, build-flag dependent). `VPDPBUSD` replaces
   `maddubs`+`madd` in FC1. Alder Lake and Zen 4+ support it. MSVC cannot target
   it per function; a GCC build with `-mavxvnni` plus runtime dispatch would.
   Local MSVC builds would not benefit.
5. **PGO build** (low effort, expect a few %). MSVC two-pass PGO trained on
   `bench`.
6. **Search features** (higher effort, need SPRT each): singular extensions,
   LMR for late captures/promotions, history-based quiet pruning, SEE ordering
   inside qsearch.
7. **Time management** (medium risk): best-move stability and soft-limit
   scaling; matters at 100 ms controls, needs a fresh match baseline.
8. **Micro**: early-out in `isDraw()` for `halfMove < 4`; avoid re-scoring the
   TT move in `scoreMoves`; pack move-ordering scores into 16 bits.

## Negative / neutral experiments (2026-11-28)

All node counts below are deterministic (single thread, depth 16, same 6
positions), so the differences are real tree changes, not measurement noise.

| Change | Result | Verdict |
|---|---|---|
| qsearch TT probe (reuse main-search entries) | 27,573,078 nodes (+25% vs 22,051,719), time +33% | reverted |
| 2-way TT buckets (32 B bucket) | 24,269,268 nodes (+10%) | reverted |
| Batched int8 FC1 (8 outputs per pass) | eval 247 -> 244 ns, search time unchanged, nodes identical | reverted |
| LTO (`/GL` + `/LTCG`) | within noise | not adopted |
| Lazy selection sort instead of `std::sort` | ~2% faster, nodes +0.9%, inside noise | not adopted |
| Capture LMR (SEE < 0 captures, depth >= 3) | nodes identical on the sample | no effect; not adopted |
| History pruning (history < -3000*depth) | nodes identical (threshold never reached) | no effect; not adopted |
| Aspiration window 16 (from 30) | 23,905,239 nodes (+8.4%) | reverted |
| Aspiration window 40 | 23,681,145 nodes (+7.4%) | reverted |
| LMP threshold `3 + depth^2/2` (from `5 + depth^2`) | 18,146,546 nodes (-17.7%) **but match 0.253, -189 Elo** | reverted |

The LMP experiment is the important lesson: cutting nodes is not evidence of
strength. A tighter late-move-pruning bound removed 17.7% of the nodes and lost
189 Elo in a 200-game direct match. Existing search parameters look tuned; any
further pruning change must be settled by matches, not node counts.

The engine's single-slot lock-free TT and its qsearch pruning are tuned
together; adding TT bounds in qsearch or retaining more entries changed move
ordering enough to cost nodes. Further search changes should be judged by
matches, not only by node counts.

## Recommendation

Ship the TT rule-50 key change first: it is small, measurable, and shows
+69 Elo (CI +21..+119) in a direct 200-game match and +23 Elo at 200 ms over
300 games. It is implemented on branch `nnue-pilot-opt` (commit `81e99ad`).
A round of search-feature experiments (qsearch TT, 2-way buckets, capture LMR,
history pruning, aspiration windows, LMP tightening, FC1 batching) produced no
positive result; the LMP experiment lost 189 Elo while cutting 17.7% of nodes.
The search parameters look tuned. Remaining credible directions: automated
parameter tuning (SPSA) with hundreds of games per iteration, singular
extensions implemented and tested as a full feature, PGO build, AVX-VNNI for
GCC builds, and — the largest lever — more training data on the A6000.

Reproduction artifacts: `temp/opt-lab/` (worktree, measurement scripts,
`base.json`, `alt.json`, `rule50_sprt_200.json`).

## Status

- 2026-11-28: item 1 implemented on branch `search-optimizations` (commit
  `f0f7b03`, base `21cadeb`; originally `81e99ad` on `nnue-pilot-opt`).
  - `transpositionKey()` returns the plain Zobrist key.
  - Entries store a 3-bit clock bucket (`halfMove >> 4`) in the spare data
    bits; TT cutoffs require a matching bucket, bounding the clock mismatch
    to 15 plies. The `halfMove >= 90` guard stays.
  - Nodes at depth 16: 22,051,719 (-13.1%), identical to the unsafe variant,
    so the bucket check costs nothing on the test set.
  - Direct 200-game match at 20k nodes: 0.608, +76 Elo, 95% CI +29..+126,
    LOS 99.9%, 0 errors.
  - `nnue_tests`, protocol 105/105, perft 54/54 pass.
  - 200 ms/move, 300 games total (100 + 200): **0.533, +23 Elo**
    (pair CI about -16..+62, LOS ~98%); the 200-game run alone was
    0.535/+24 (CI -16..+65, LOS ~89%). Positive but smaller than at fixed
    nodes, as expected: both engines get the same wall time, so extra TT hits
    buy depth only indirectly.
  - At fixed nodes the gain is unambiguous: 0.608, +76 Elo (CI +29..+126).
