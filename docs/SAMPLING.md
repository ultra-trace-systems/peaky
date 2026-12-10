# Peaky — Sampling (which real samples get assigned)

This document explains **how a many-sample batch is reduced to a small subset to
assign**: one selector, a greedy **presence set-cover** over the batch's m/z bins
with a marginal-gain stop, and the exact arithmetic it uses — followed by the
**residual stage** (§3b), a second, targeted selection over the bins the cover
left in no assigned file. It is a module
deep-dive companion to [`ARCHITECTURE.md`](ARCHITECTURE.md) (the whole pipeline,
the *Whole batch* flow), [`MERGE.md`](MERGE.md) (which combines the per-sample
ledgers this selects), and [`TIMESERIES.md`](TIMESERIES.md) (whose `build_matrix`
the selector bins on).

**Code:** `peaky/batch/sampling.py`. Pure pandas/numpy, no network. The selected
`sample_item_id`s feed `assign.run` one at a time — `match_compounds` is
per-sample, so a synthetic union spectrum can't be scored.

> Keep this in sync with the code. Every threshold below is a named constant in
> `sampling.py`; if you change one there, change it here. `BATCH_TOL_PPM` is the
> one BINNING tolerance — sample selection, the admission table and the trace
> index bin at it, and they must bin identically, so change it in one place only.
> It is also the default and the floor of the merge window
> (`assign_batch.DEFAULT_TOL_PPM` *is* it): a batch run with a time series merges
> at a window sized from its own measured mass scatter (`traces.MassScale`, never
> below this constant, never above 2× it — see [`MERGE.md`](MERGE.md) §3); without
> one it merges at this constant exactly.

---

## 1. What this stage does, and why it is the recall story

`assign.run` scores **one** sample, so an analyte present only during an event
window is never a candidate when the chosen file predates the spike. To get a peak
list representative of the *whole* batch, assign a small subset and merge it.

The merge ([`MERGE.md`](MERGE.md)) has **no prevalence filter**: a compound is in
the ledger iff some *assigned* sample contained it. Selection is therefore the
whole recall story — whatever is only in samples that were never assigned is
simply missing. That is what the selector optimises: **how many of the batch's
distinct m/z bins are present in at least one assigned sample.**

```
per-peak batch table (sample_item_id, mz, height[, datetime_utc, name])
        │  build_matrix → samples × m/z bins (presence = height > 0)
        ▼
 ┌──────────────── presence set-cover ──────────────────────────────────┐
 │ universe = bins present in ≥ MIN_PREVALENCE (2) samples  (no floor)  │
 │ repeat: pick the sample holding the most NOT-YET-COVERED bins        │
 │   stop when  k ≥ K_MIN (6)  and  next gain < MIN_GAIN (0.5 %)        │
 │   or   k = K_MAX (30)  → flagged  (the batch was still gaining)      │
 │   or   nothing left to cover  → pad to K_MIN with the richest TIC    │
 └──────────────────────────────────────────────────────────────────────┘
        ▼
 selected rows in pick order: pick, role, bins_new, coverage
 + .attrs['selection'] = {k, n_bins, achieved_coverage, stop_reason, …}
```

---

## 2. Inputs

- The **per-peak batch table**: `sample_item_id`, `mz`, `height` per peak
  (`sample_item_name`, `datetime_utc`, and a group column optional). The batch
  pipeline passes the full-batch time series it fetches anyway (`ts_peaks`); the
  pool passes the pooled table. A per-*sample* table (`samples.list`) cannot be
  binned and is refused (`is_per_peak` is the check).

---

## 3. The transformation, stage by stage

1. **`sample_table`.** Collapse to one row per sample: `sample_item_id`,
   `datetime_utc`, `sample_item_name`, `tic` (= Σ heights), `n_peaks`.

2. **Bin.** `timeseries.build_matrix` gap-clusters every peak by m/z at
   `BATCH_TOL_PPM` (6 ppm — passed explicitly; it is also the merge's tolerance,
   so a bin the selector covered is the bin the merge sees) and pivots to a
   samples × bins height matrix. Presence = `height > 0`.

3. **Universe (the prevalence gate).** A bin enters the universe if it is present
   in **≥ `MIN_PREVALENCE` (2) samples**. There is **no height floor**: the
   picker's own detection edge varies ~1000× between instruments and modes (TOF
   0.8 cps; Orbitrap EasyIC ~10; urea 122-600 ~150; a mode with the reagent ion in
   range ~800), so any absolute cps floor is a no-op on one mode and blinds the
   selector on another. The prevalence gate is the noise filter and has no units
   — a bin seen in exactly one sample is a singleton, and singletons are 6–14 % of
   Orbitrap bins and ~47 % of TOF bins. (If **no** bin reaches the prevalence — a
   1-sample batch, but also any batch whose samples share no m/z at this
   tolerance — the gate relaxes to 1 rather than leaving an empty universe that
   covers trivially and picks nothing.)

4. **Greedy cover.** Each pick is the sample with the most universe bins not yet
   covered (`bins_new`, the marginal gain); `coverage` is the cumulative fraction
   of the universe covered. Presence cover is *submodular*, so plain greedy is
   near-optimal and — unlike an arg-max-by-brightness ranking, whose winner sets
   are disjoint — it can trade redundancy: two near-identical rich samples are
   not both taken. **Tie-break:** equal-gain samples resolve to the first row of
   `build_matrix`'s matrix, which is pivoted on the sample id — i.e. the
   **lexicographically smallest `sample_item_id`**. The pick is therefore
   deterministic and independent of the input row order.

5. **Stop rule = marginal gain.** After `K_MIN` (6) picks, stop when the next
   sample would add **< `MIN_GAIN` (0.5 %) of the universe** → `stop_reason =
   'gain-floor'`, `next_gain` records the rejected fraction. The floor is
   `MIN_GAIN × n_bins` over the **gated** universe: the singletons the prevalence
   gate dropped are not coverable, so counting them would scale the floor by an
   irrelevant, instrument-dependent number. `K_MAX` (30) is a wall-clock
   **budget only**: a run that reaches it while the next gain is still ≥ the
   floor stops with `'k_max'` and is **warned** in the log, the report and
   `batch_summary.json` — it means the batch was still gaining and `--k-max`
   should be raised. When every universe bin is covered (or every sample is
   taken) the reason is `'exhausted'`. A *coverage-target* stop does not exist:
   measured on real batches it is trivially met behind a height floor and never
   met without one.

   **Stop-check precedence** (the order the loop tests them): *exhausted* →
   *gain-floor* → *k_max*. A pick that adds nothing is never taken, even below
   `K_MIN`; the budget is the last word, and only while the batch is still
   gaining above the floor.

6. **Pad.** If the greedy ended before `K_MIN` (a tiny batch, or the bins ran
   out), the richest remaining samples by `tic` are added with `role = 'pad'`
   and `bins_new = 0` — cheap cross-file corroboration, never fewer than
   `min(K_MIN, n)`. **Tie-break:** a *stable* sort on descending `tic`, so
   equal-TIC samples keep the matrix's (sorted-id) row order.

7. **Groups (pooling).** With `group_col`, the same single greedy runs over the
   whole pool and the meta additionally records `coverage_by_group` (the fraction
   of each group's own universe bins covered by the picks, whichever group they
   came from) and `picks_by_group`. Because the objective is presence, not
   brightness, a loud group cannot hog the picks; measured on a pooled 5-zone
   campaign every zone reached 87–93 % of its own bins, the smallest zone with
   zero explicit picks.

---

## 3b. The residual stage (targeted second selection)

> **Since the coverage rule (§3g)** the stage's universe is the rule's: every unit
> at S/N ≥ 5 somewhere (prevalence ≥ 1) that no assigned spectrum holds **at S/N ≥ 5**;
> its floor is that S/N (`--bright-sn`; `--residual-min-x-edge` is retired), a sample
> counts for a target at ≥ 50 % of its maximum **S/N**, and `RESIDUAL_K_MAX` is None (a
> cap that binds is flagged). The stamp, the sidelobe tiers and the per-file gate below
> stand; the history of the first version follows.

The gain stop leaves a tail: bins present in ≥ 2 samples that no assigned file
holds. Measured on a 6154-sample uronium campaign run (15 cover files at the gain-floor stop): **18 % of 4702 universe bins** (846). Almost
all of it is the noise-edge tail — 0.02 % of the universe's signal, median campaign
maximum 299 cps against a ~154 cps median picker edge, 96 % never above 1 kcps —
but **36 of those bins reach 1–3.4 kcps somewhere**, and nothing in the tail can
ever enter the ledger, because the merge only holds what an assigned file
contained. A whole-batch stamp cannot help either: it names ions the ledger
already has.

So `assign_batch.run` runs a **second, targeted selection after the cover's merge
and stamp** (`residual_universe` + `select_residual_cover`; switch `residual`,
CLI `--residual` / `--no-residual`, **on by default**):

1. **Residual universe** (`residual_universe`). The cover's own bins
   (`timeseries.bin_ids` at `BATCH_TOL_PPM` — the rule `build_matrix` pivots on,
   read off the long table so no dense matrix is built) and the cover's own
   prevalence gate. A universe bin is *residual* when it is
   - **(a) absent from every assigned file** (no cover file holds a peak in it),
   - **(b) unexplained by the whole-batch stamp**: no peak of the bin carries an
     `ion_formula` in the annotated time series — so an isotope satellite, a
     reagent line or an artifact the stamp already names is not re-targeted
     (once predicted satellites are stamped, those drop out here too), and
   - **(c) bright somewhere**: its maximum over the batch, as a multiple of *that
     sample's* own noise edge (`EDGE_Q` = the 1st percentile of the sample's
     heights, the statistic every height gate is a multiple of), is
     ≥ `RESIDUAL_MIN_X_EDGE` (5) — `--residual-min-x-edge`; `--residual-min-cps`
     is an absolute floor instead. The floor is **never below the run's own
     admission-gate multiple** (`height_cutoff_x_edge`, [`ASSIGNMENT.md`](ASSIGNMENT.md)):
     a bin no file would admit is not worth a file; the absolute gate
     (`--height-cutoff`) is a floor as well. On the campaign above the 36 bright
     bins sit ≥ 6.5× the median edge.
   Each survivor is then **tiered against a saturating neighbour** — a bin within
   `timeseries.SIDELOBE_DMZ` (12 mDa) that reaches `SIDELOBE_MIN_PARENT`
   (50 kcps) somewhere (its maximum, not the batch median the channel flagger
   uses: a plume ion saturates only in the samples where its sidelobe appears,
   and can sit a single mDa away at m/z 100) — as `flag_sidelobe_channels` tiers
   a merged channel ([`TIMESERIES.md`](TIMESERIES.md)): with ≥
   `SIDELOBE_MIN_PAIRS` (20) samples holding both, the neighbour's median over
   them ≥ 50 kcps and ≥ `SIDELOBE_FACTOR` (100×) the bin's, a height ratio
   **locked** across those samples (cv <
   `SIDELOBE_CV`, 0.08) makes it a **confirmed sidelobe** (`tier = 'sidelobe'`):
   dropped, since a file would only label it an artifact (`n_sidelobe`; the rows
   are still written to `residual_bins.csv`). A varying ratio means an
   independent ion → `'clean'`, `ratio_cv` recorded. With too few shared samples
   to measure, cleanup's static rule in the sample where the bin peaks (a
   neighbour there ≥ 50 kcps and ≥ 100× the bin) makes it a **suspect**
   (`'suspect'`, `n_suspect`): *kept*, because a real ion that merely sits near
   a bright peak does get assigned, but covered last (below).
2. **Residual cover** (`select_residual_cover`). A sample *counts* for a bin only
   where the bin's height (summed per sample and bin, as the matrix does) is
   ≥ `RESIDUAL_FRAC_OF_MAX` (50 %) of the bin's maximum — the bin is assigned
   where it stands tall, with its isotopes visible — **and** at or above that
   sample's own gate. Greedy over that relation: each pick is the sample counting
   for the most not-yet-covered residual bins, **clean bins first** — the gain is
   lexicographic, one clean bin outranks any number of suspects, so budget goes
   to suspects only once no sample adds a clean bin; stop at `RESIDUAL_K_MAX`
   (10) picks (`'k_max'`, `--residual-k-max`) or when the next sample adds no bin
   (`'exhausted'`); no bins → `'empty'`. Tie-break as the cover's (smallest
   `sample_item_id`). `bins_new` and `coverage` are of the **residual** universe.
3. **Assign + one merge.** The picks go through the same per-file path (serial
   or the process pool, the same cfg and offsets), then `align()` runs **once**
   over every per-file ledger — cover and residual together — so the merged
   ledger, the trace reconciliation and the time-series stamp include them.
   Merged rows carry **`stage`** (`cover` if any cover file holds the ion, else
   `residual`: the stage that first put it in the ledger); `n_files` still counts
   only files that contain the ion.

Measured on the campaign above (the 21-sample manual experiment this stage
replaces; `RESIDUAL_K_MAX` bounds the automatic run at 10): the 36 bright bins
needed 21 samples at 50 % of their maximum; assigning them gave **6 Assigned +
10 Candidate** (mostly "reagent-N isobar unresolved"), 8 isotope satellites of
parents the cover already assigns (the stamp explains those once it carries
predicted satellites), 1 sidelobe artifact and 11 unexplained — the bright end
of the residual, at ~4 min per extra file.

```
cover merge + stamp
        │  residual_universe: universe bins  ∖ present-in-an-assigned-file
        │                                     ∖ stamped  ∩  max ≥ floor × edge
        ▼
 ┌────────────── residual cover ────────────────────────────────────────┐
 │ sample counts for a bin iff height ≥ 50 % of the bin's max ∧ ≥ gate  │
 │ repeat: pick the sample counting for the most uncovered residual bins│
 │   stop at RESIDUAL_K_MAX (10) → 'k_max'  |  next adds none → 'exhausted'
 └──────────────────────────────────────────────────────────────────────┘
        ▼
 assign the picks (same per-file path) → ONE align over cover + residual files
 selected_samples.csv += picks (role 'residual'); residual_bins.csv; stage column
```

---

## 3c. The episode stage (short bright episodes get their own files)

> **Since the coverage rule (§3g)** the stage's two "× edge" bars read brightness: an episodic unit
> is detected at its peak at S/N ≥ `EPISODE_BRIGHT_SN` = 3 (was 3× edge; the neighbours'
> bar too) and qualifies at S/N ≥ `BRIGHT_SN` = 5 (was 5× edge, `--episode-min-x-edge`,
> retired). Its structure (lift, runs, episodes, peak sample, neighbours) is unchanged.

The cover counts a bin once: a plume that holds a dozen bins over four spectra is
covered by whichever plume spectrum the greedy happens to take, and the gain rule
never asks for a second. Everything the batch can later say about the plume's
ions -- the 13C line, an adduct partner, a second file agreeing -- then rests on
that one spectrum, often on its flank. The episode stage runs right after the
cover (`episodes=True`, the batch's default; `--no-episodes` reproduces the run without
it exactly; a pool's stage is off by default, below), on the cover's own bins (`timeseries.bin_ids` at `BATCH_TOL_PPM`)
and the residual stage's noise edge (`EDGE_Q` of each sample's heights):

1. **Episodic bin** (`episode_universe`): present (height > 0) in
   `EPISODE_MIN_N` (3) ≤ n ≤ max(`EPISODE_MAX_N` (19), ⌊`EPISODE_MAX_FRAC` (1 %)
   × samples⌋) samples; its maximum height ≥ `EPISODE_MIN_LIFT` (5) × its
   **baseline** -- the median over *every* sample of the bin's height there or,
   where it is absent, that sample's noise edge. An episodic bin is in at most
   max(19, 1 %) samples, so in any batch of more than 38 samples this median is
   the edge level: the lift is the maximum over the batch's typical edge, and
   the bin's own heights where present set the baseline only in a small batch.
   This one rule replaces the episode spec's two branches ("the median of the
   bin where present, or the batch's bin baseline when absent elsewhere"),
   which read literally give fewer episodes: on 36 field batches 235 episodic
   bins in 66 episodes against this rule's 736 in 140 (a plume that recurs at a
   similar height counts as an episode here, not there); and that maximum ≥ `EPISODE_BRIGHT_X_EDGE` (3) × the edge of
   the sample holding it (ties: the earliest sample).
2. **Episode**: by time overlap. A bin's **run** is the stretch of time-ordered
   samples (`sample_table` order) around its maximum in which it is present, one
   missing sample allowed (`EPISODE_GAP`); runs that overlap or touch (one gap
   allowed) are one episode. Its **peak sample** holds the most of the
   episode's bins at ≥ 3× edge (then the largest summed multiple, then the
   earliest); `max_sn` is the largest of its units' S/N at their maxima.
3. **The coverage rule** (`select_episode_samples`): every episodic bin whose
   peak reaches `EPISODE_MIN_X_EDGE` (5) × that sample's noise edge
   (`--episode-min-x-edge X`) **qualifies** and has its own peak spectrum in the
   selection; an episode holding a qualifying bin also wants its peak sample and
   up to `EPISODE_NEIGHBOURS` (2) neighbours -- samples inside the episode in
   which ≥ `EPISODE_NEIGHBOUR_FRAC` (50 %) of its bins still stand at ≥
   `EPISODE_BRIGHT_X_EDGE` (3) × edge, nearest the peak first (then more such
   bins, then brighter). An episode with no qualifying bin wants nothing. A
   wanted file the cover already took is free; every other is taken: **there is
   no budget** -- the stage guarantees that every episodic bin at ≥ 5× edge is
   assigned where it peaks, not a cost bound, and spends the wall time that
   takes (bins below 5× may be lost). The stage records, for information only,
   `est_extra_wall_s` (the share of the cover pool's wall the episode files took,
   the files being alike on average). `--k-episode-max N` (`k_episode_max=`,
   `K_EPISODE_MAX` = None) is an optional safety cap: the order is then every
   episode's peak sample, every qualifying bin's own peak sample, then the
   neighbours, episodes by descending `max_sn`; a cap that leaves a wanted
   file out stops the stage on `'k_max'` and is flagged (`episode_budget_warning`,
   a WARNING log line, the PDF's methods page) -- the coverage rule then does not
   hold for the run. The picks sit outside the cover's `k_max` / `min_gain` (they
   never stop or extend the cover) and are assigned with the cover's files
   (`stage` = cover; role `episode` in `selected_samples.csv`, numbered on after
   the cover's picks); the residual stage reads them as assigned files.
4. **Row flag** (`episode_row_flags`): in every file an episode wanted that is
   selected (its own pick or a cover file), the per-file ledger rows on an
   episodic bin -- by peak id against the batch series, by m/z within the batch
   tolerance for a row without one -- carry `episode = True`; all other rows of
   the batch's per-file ledgers `False`. The column is written only when the
   batch has such a file, so a batch without an episode writes the ledgers it
   always wrote. On this release the flag is **per-file only**: nothing reads it
   yet, the merged ledger does not carry it (`_M0_COLS` is a fixed list), and
   carrying it to the merged reading is left to the merge's episode evidence,
   which is not built yet.

The stage's yield is counted apart in `batch_summary.json['n_files_by_stage']`
(`{cover, episode, residual}`; the `episode` key only when the stage added a
file). Its files go through the cover's per-file path, so the merged rows they
bring read `stage` = cover in `merged_by_stage`.

Outputs: `tables/episodes.csv` (one row per episode: `episode`, `start`, `end`,
`start_time`, `end_time`, `n_spectra`, `peak_sample`, `n_qualifying` (its bins at
≥ 5× edge), `bin_peaks` (their own peak samples beside the episode's), `n_bins`,
`max_sn`, `bins_mz`, `wanted`, `files` (wanted files in the selection),
`picked` (taken by this stage), `over_budget` (left out by a cap); written
whenever the stage runs, header only when no episode) and
`batch_summary.json['selection']['episodes']` (the same records plus the
funnel: `min_sn` (the coverage threshold), `n_qualifying_bins`, `k` (files
added), `k_max` (the cap, `null` = none), `n_episodes`,
`n_episodes_qualifying`, `n_episodic_bins`, `n_wanted`, `n_free`,
`n_over_budget`, `stop_reason` ∈ `empty` / `exhausted` / `k_max`, `sample_ids`,
`est_extra_wall_s` / `assign_wall_s` (information only), `universe` = the
thresholds and counts). The trace-first path does not run it; a caller's own
`sample_ids=` does not either, except the pooled stage below.

**The pooled episode stage (`peaky pool --episodes`).** OFF by default
(`EPISODE_POOL_DEFAULT` = False; `--episodes` opts in, `--no-episodes` is the default
run): measured on a campaign pool with the evidence top-up on, the stage added files
but none of the level gains, broke one level and switched on the solvent-cluster
relabel. `peaky batch` keeps its own stage on (`EPISODE_DEFAULT`). A pool's cover takes a plume's bins
once, like a batch's, and the residual stage's targeted picks search only their
target units, so a pool without the stage read a short plume of one group in one
or two files where that group's own batch, with its episode stage, picked the
plume's peak file and neighbours. `run_pooled_batches` therefore hands
`assign_batch.run` the pool's cover with `episode_groups` = {sample id → its group}
(`pipeline.pool_sample_groups`), and the stage runs right after the cover
(`sampling.pool_episode_universe` + `select_episode_samples(group_of=,
k_group_max=)`):

- `--episode-scope group` (the default): each group's rows get
  `episode_universe` exactly as a batch of that group (its own samples, time order
  and presence bound), with the pool's units and brightness so one unit number is
  one unit everywhere. `pool` runs one universe over the whole pool; `both` runs
  the groups and then the pool over the units no group holds. The pool pass counts
  presence over the pool, so a line in two spectra of each of two groups is
  "episodic" there although no batch would call it so (on the two-group test pool
  it added six pair lines' files beside the plume's two): it exists for a plume
  that crosses groups, and is not the default.
- The picks follow the batch's rounds over every group's episodes together;
  `--k-episode-group-max N` caps the files added per group, `--k-episode-max N`
  the pool's total (both none by default: each group as its batch). The record
  adds `k_group_max` and `by_group` = {group: n_episodes, n_wanted, n_free, k,
  n_over_budget}; each episode names its `group` and `scope` (also columns of
  `tables/episodes.csv`); `universe.n_episodes_by_scope` counts the two passes.
- The picks are the run's episode files: `tables/selected_samples.csv` role
  `episode` (with their group, numbered after the cover, before the residual
  picks), the `episode` row flag (by unit membership: the pool's trimmed series
  carries no peak ids, `episodic_peaks_by_id`), and targeted as a batch's are
  (the units each newly holds plus its episodes' units). `--episode-full-search`
  assigns them in full instead: a line the cover already holds -- neither
  episodic nor newly held -- is otherwise not searched in them.
- `--no-episodes` (the default) gives the pool without the stage, byte for byte
  (`tests/test_pool_episodes.py`, golden cut on the code before it); `--episodes`
  gives the stage-on pool.

```
cover picks
        │  episode_universe: 3 ≤ n ≤ max(19, 1 %) ∧ lift ≥ 5 ∧ peak at S/N ≥ 3
        │                    runs (1 gap) → episodes by overlap
        │                    qualifying unit: peak at S/N ≥ 5 (--bright-sn)
        ▼
 ┌──────────── the coverage rule (no budget) ───────────────────────────┐
 │ every qualifying bin: its own peak spectrum                          │
 │ its episode: the peak sample + up to 2 neighbours (≥ 50 % at S/N ≥ 3)│
 │ a file already selected is free; an optional cap → 'k_max', flagged  │
 └──────────────────────────────────────────────────────────────────────┘
        ▼
 assigned with the cover's files; episodes.csv; per-file `episode` column
```

## 3d. Brightness: the S/N the line scorer reads (`brightness`, `BRIGHT_SN`)

The rule the stages are moving to: **every peak that reaches
S/N ≥ 5 (`BRIGHT_SN`) in any spectrum is assigned**. The residual and episode
floors above are multiples of the sample's noise edge (`EDGE_Q` of its
heights), which is not S/N and differs ~30× between instruments (S/N 5 sits at
1.6× edge on an Orbitrap batch). The definition: **a
row's brightness is the S/N the line scorer would judge that row at** — one
definition for selection and scoring. `brightness` imports the scorer's own
`local_scoring.assess_snr`, `poisson_snr` and its bars; nothing is copied:

- per spectrum, `assess_snr` decides what the table's `signal_to_noise` is: a
  S/N (`server`) or not (`poisson_fallback`). The test
  is read **within m/z bands**: the median, over 25 Th bands
  (`SNR_BAND_TH`) holding ≥ 20 peaks (`SNR_BAND_MIN_PEAKS`) whose heights spread
  ≥ half a decade between q10 and q90 (`SNR_BAND_MIN_DECADES`), of the
  within-band Spearman of S/N against height must reach
  `SNR_BAND_MIN_SPEARMAN` (0.65; the file-wide bar
  `SNR_MIN_SPEARMAN` 0.5 is recorded and decides nothing). A file that cannot
  judge itself — fewer than 3 such bands (`SNR_MIN_BANDS`), or < 30 peaks
  carrying a value — is **never** judged by its file-wide Spearman: it takes the
  batch's banded verdict (below) or, without one, keeps its column unjudged.
  `brightness` reads the verdicts through the batch view `assess_snr_batch`
  (the same function the TOF error model's gate is to call when that stack is
  merged);
- `server` → the row's server S/N. A row of such a file **without** a value has
  no S/N for the scorer either (it scores that line at NaN) and is **not
  bright** — no stand-in;
- `poisson_fallback` → `poisson_snr(height, edge)` = h / √(h + edge²) with the
  edge `assess_snr` returned, exactly what the scorer scores the file at;
- no S/N at all in a spectrum (`none`; the scorer runs without one) → the
  legacy edge multiple, labelled (`unit` `x_edge`; `≥ BRIGHT_SN` is then the old
  5× edge rule).

The pooled height/edge calibration of the first version is gone (it predicted
S/N 5-9 for 3,649 floor picks of a TOF file table, and ignored m/z).

**Why within bands.** A S/N is height over the *local* noise. On the TOF
campaign below the implied noise (height / S/N) falls ~55× from m/z < 300 to
m/z > 600 (22–100× over 124 files), so over a whole file the rank of S/N
against height is confounded by m/z: Spearman 0.40–0.53 (q10–q90), and the
file-wide test refused the column in 1,360 of 1,611 files. Inside 25 Th bands
the same column tracks height at a per-file median of 0.72–0.78 (1st–50th
percentile over 162 files). With S/N shuffled within each file (a column that
is no S/N) the banded median stays ≤ 0.10 at its 99th percentile on all three
tables. The height-spread condition keeps bands of floor picks out: the TOF
file table's bands above m/z 875 hold 20–46 picks within a factor 1.5–2.3 and
read −0.1 to 0.6, which would pull its median to 0.47 although its 6 bands with
a height spread read 0.99 (file-wide 0.71). An Orbitrap's noise is flat, so its
verdict and every value read from it are unchanged.

**The bar is 0.65, its own constant.** Real
columns clear it: the TOF campaign's files read ≥ 0.71 at the 1st percentile
over all 1,611, the Orbitrap ~1.0, the TOF file table 0.99 — but the margin at
the bottom is thin: the lowest TOF file reads 0.664 and 9 of the 1,611 read
below 0.70. At 0.5 the test accepted, in all of 162 strided TOF files,
a column that tracks height only in the top 30 % of each band (random below).
What the banded test **cannot** see is a scale factor between bands: ranks are
read inside each band, so S/N times a random 10^±2 per band passes on every
strided TOF and Orbitrap file. That is acceptable for brightness: the test asks
whether the column orders peaks like a S/N, and brightness then takes the
server's value at its word — no rank test checks a noise estimate's scale.
A step at peaky's own 25 Th band edges would have to come from the server's
noise model, which knows nothing of these bands; on the TOF campaign (162
strided files) the implied noise steps between adjacent 5 Th sub-bins by a
median 0.17 dex across a band edge and 0.15 dex inside a band (q90 0.53 /
0.50): the band edges barely stand out. At 0.65 a column tracking height only in the
top 30 % of each band (0.63–0.67, q10–q90) is refused in 61 of 162 strided TOF
files and 42 of 166 Orbitrap files, one tracking the top 20 % in all; all
1,611 real TOF files pass (1st percentile 0.711, lowest 0.664).

**Too few bands: the batch verdict, never the file-wide rho.**
The file-wide rho is the statistic the m/z confound breaks:
thinned to 60–200 peaks (under 3 qualifying bands), 116–130 of 162 strided TOF
files were refused by it and read at a counting S/N of ~0.1 (median 0.12);
with the batch verdict all 162 thinned files are `batch` / `server`. Now
`assess_snr_batch` first judges every file on its own, then forms the
**batch verdict** (`batch_verdict_of`): the median band rho of the files the
bands decided, against the same 0.65 bar, when ≥ 3 such files exist
(`SNR_BATCH_MIN_FILES`); every file that cannot judge itself takes it
(`decided_by` `batch`), otherwise stays unjudged on its server column
(`too_few_bands` / `too_few_peaks`). The median over files and not a pooled
within-band test: each file's band rho is free of that file's scale, while
pooling a band's peaks across files would rank heights of files of different
sensitivity — the confound the file-wide test had across m/z, now across
files — and hold every file in memory at once. `assess_snr(table)` alone is
unchanged for a file the bands decide; `assess_snr(table, batch_verdict=...)`
is what the batch view calls for the others. The per-file scorer reads the same
verdict: `assign_batch.run` registers the brightness record's
`batch_verdict` for its samples (`io_mascope.set_batch_snr_verdict`, handed to
spawned workers), so a sparse file is scored as the selection judged it. The
registration sits inside a try/finally (`assign_batch._clears_batch_snr_verdict`):
the ids the run registered are cleared whenever it exits, returned or raised,
and a stale verdict on the run's samples is cleared when it starts; the
pipeline's own `finally` clears its samples again. A stand-in registered with a
measured sample's snapshot (a decoy arm) is judged by the batch verdict that
sample was judged by, or one registered under its own id. The registry is one
per process, keyed by sample: concurrent MCP jobs on disjoint samples never
interfere; a job on a sample of a running batch shares that batch's verdict
(as it shares its axis correction).

What it gives on the stored tables (before → after the banded test):

| table | spectra: server / poisson | deciding Spearman | rows bright (≥ 5) | observables bright |
| --- | --- | --- | --- | --- |
| Orbitrap campaign, 1,991 spectra, 4.67 M rows | 1,991 / 0 → 1,991 / 0 | file 0.999 → band 1.000 | 88.5 % → 88.5 % (same values) | 3,509 → 3,509 of 4,112 |
| TOF campaign, 1,611 spectra, 2.77 M rows | 251 / 1,360 → **1,611 / 0** | file 0.39–0.52 → band 0.75–0.82 | 5.8 % → **34.4 %** | 1,227 → **2,404** of 14,347 |
| one TOF file table, 4,644 rows | 1 / 0 → 1 / 0 | file 0.71 → band 0.99 | 956 → 956 (20.6 %) | 956 → 956 |

(Observables counted at the run's width model, before the clump split of §3e.)
On the TOF file table 3,649 rows carry no S/N: not bright (all above m/z 1,011,
median 1.6× edge; Poisson would make none of them bright either).

**The fallback is not a S/N on that TOF.** Its heights are not counts (median
0.015, the edge 0.0004), so h / √(h + edge²) ≈ √h read the median picked peak
at S/N 0.13; before the banded test 97 % of the rows of the fallback files were
below S/N 1 and only 4,622 of 2.36 M reached 5. A batch where that happens
still gets the flag `poisson_units_suspect` (the median picked peak of the
fallback files below `POISSON_MIN_MEDIAN_SN` = 1 — a picked peak is a
detection), and the record keeps the fallback files' banded rho
(`poisson.spearman_within_mz_bands`).

**This changes TOF line scoring.** The scorer reads the same verdict
(`io_mascope`'s snapshot: `snr_source`, now with `snr_decided_by`,
`snr_spearman_file`, `snr_spearman_band`), so a TOF file whose column passes
only within bands is now scored at the server S/N instead of the counting S/N.
Its effect on the scorer's sigma and on the TOF stack's error-model gate is
verified with that stack, not here.

The record (`batch_summary.json['selection']['brightness']`, written by
`assign_batch.run` on every selection path — the cover, trace-first, a pooled
run's or a caller's own sample ids — whenever the batch's per-peak table is
there): `source` (`server` | `poisson_fallback`
| `mixed` | `edge` | `empty`), `unit`, `bright_sn`, `snr_min_spearman`,
`band_min_spearman`, `batch_verdict`,
`n_rows`, `n_samples`, `samples_by_source`, `rows_by_source`, `n_bright`,
`bright_by_source`, `n_server_rows_without_sn`, `spearman_q10_50_90` (the
scorer's file-wide test), `poisson` (fallback files: `median_sn`, `q99_sn`,
`share_below_sn1`, `units_suspect`, `spearman_within_mz_bands`),
`poisson_units_suspect`, `note`, and `spearman_file_q10_50_90`,
`spearman_band_q10_50_90`, `decided_by`. Cost: one `assess_snr` per spectrum,
21 s on 2.77 M rows (1,611 spectra) and 50 s on 4.67 M (1,991 spectra). **Not wired yet**: the residual and episode floors stay
multiples of the edge until the coverage-rule work package moves them onto
`BRIGHT_SN`.

Plumbing: the batch table `io_mascope.fetch_batch_peaks` loads carries
`signal_to_noise`, and `peaky batch` hands it to `assign_batch.run` whole. The
pooled run (`peaky pool`) trimmed its time series to four columns before the
assignment and dropped it; it now keeps it (`pipeline.TS_COLS`).

## 3e. Observables: the universe's unit (`unit_ids`, `timeseries.observable_ids`)

The stages above count `BATCH_TOL_PPM` (6 ppm) gap-rule bins. On a TOF one ion's
centroid wanders well past 6 ppm between spectra (R ≈ 7 700: HWHM ≈ 65 ppm at
m/z 200), so the gap rule splits it into several bins and every stage counts
it several times — the cover chases its sub-bins, and the residual stage calls
a sub-bin "absent from every assigned file" while the ion sits in one at the
next sub-bin. The unit is the **observable** — the same gap
rule with the gap at

    max(tol_ppm, 0.4 × HWHM(m)),   HWHM(m) = ½ (coef · m^exponent + offset)

from the batch's measured peak-width model (`chem.resolution.Resolution`;
`batch_summary['resolution']` is **FWHM in Th**, not a resolving power —
`r_at_200` = 200 / FWHM(200)). Below 0.4 HWHM two picked peaks are one
observable whatever the fit (Cubison & Jimenez 2015). On an Orbitrap 0.4 HWHM is
~1–2 ppm, the tolerance binds, and the observables **are** the bins.

**No observable is wider than one resolution element** (`OBSERVABLE_MAX_FWHM`
= 1). The 0.4 HWHM gap is pairwise and neighbours chain: on the TOF campaign the
gap rule alone made 261 observables wider than 0.5 Th (the widest 21.6 Th, 479
bins, 11,353 rows) and 813 (18.7 %) wider than 2 FWHM. After the gap rule, a
group wider than FWHM(m) at its centre is split at its largest internal step
that is also a 6 ppm bin boundary, recursively, until every piece spans
≤ FWHM(m). This rule never cuts inside a 6 ppm bin, so a 6 ppm bin that
itself chains wider than one FWHM stays whole here (up to 9.4 FWHM on the TOF
campaign). `observable_ids` takes `tol_ppm` explicitly (the batch's
`BATCH_TOL_PPM`).

**Multi-ion clumps are split into ions** (ions over
nesting). On the TOF campaign 381 of those wide 6 ppm bins merged
ions the picker resolves in every spectrum (a median 2.84 picks per spectrum,
6.5 FWHM wide, m/z 217–557) and held 62 % of the batch's rows; a pick of any
ion inside covered the whole bin, so no ion inside could become a residual
target. With the width model trusted, an observable may hold two **resolved**
picks of one spectrum — **≥ 2 model HWHM apart** (`CLUMP_MIN_SEP_HWHM`;
below) — in at most `CLUMP_MAX_SHARE` = 2 % of its spectra (the share
per observable is bimodal: at the 0.4 HWHM fit floor, of 1,018 observables with
any such spectrum, 460 hold it in > 20 %, 292 in < 2 %). A pick pairs with the
nearest pick of its spectrum at least 2 HWHM above it, so a close pick between
two ions does not hide them. Above the share the observable is cut into ions
(`timeseries.split_same_sample_clumps`), recursively:

1. candidates: the steps separating the most same-spectrum resolved pairs
   (≥ `CLUMP_MIN_PAIRS` = 2);
2. among them, the step whose two sides co-occur best in their spectra
   (spectra holding both over what independent presence predicts), then the
   lowest pooled density (picks within ±0.1 HWHM), then the largest step;
3. the cut is **made only where it divides two ions**: co-occurrence
   ≥ `CLUMP_MIN_COOCCUR` = 0.5 (then the best-co-occurring step is cut); when
   no step co-occurs that well, the lowest-density step is cut only if it sits
   in a valley of the pooled m/z (≤ 1/3 of the densest ±0.1 HWHM window on
   either side, each holding ≥ 10 picks: two ions that take turns). One ion whose
   centroid drifts across the run, cut in two, gives sides that exclude each
   other (an Orbitrap ion read in 1,292 spectra, 28 of them with a second pick:
   co-occurrence 0.08) — refused.

Pieces are contiguous m/z intervals but **no longer nest 6 ppm bins**.

**Two resolved picks are ≥ 2 model HWHM apart** (any instrument, the merge
too). The picker does not
deconvolve: two equal Gaussians closer than ~1.7 HWHM give one maximum, so a
closer same-spectrum pair is one ion read twice and never justifies a split.
The first version counted pairs from the 0.4 HWHM fit floor, and on the
Orbitrap campaign 39 of its 60 cut pairs sat < 1.7 HWHM apart (median 1.44,
from 0.57), at near-equal heights (median ratio 0.80), 1.7–6.7 ppm apart,
clustered at m/z 250–280 and 400–410 and present in every one of the 1,991
spectra — most likely an axis or segment artefact reading one ion twice (not
ringing sidelobes either: those sit ≥ 100× lower). The served Orbitrap profile
is rendered from the centroids, so it cannot say more; a raw-transient check was
not made.

Measured (no split → the 0.4 HWHM floor → the 2 HWHM bar):

| batch | observables (in ≥ 2 spectra) | multi-ion 6 ppm clumps | rows sharing their unit with another pick of their spectrum | units with a ≥ 2 HWHM second pick in > 2 % of their spectra (rows) | 6 ppm bins cut |
| --- | --- | --- | --- | --- | --- |
| TOF campaign | 14,347 (11,888) → 15,670 (13,211) → **15,694 (13,235)** | 381 → 0 → **9** | 63.0 % → 4.2 % → **6.7 %** | 564 (1.93 M) → 567 (0.65 M) → **475 (0.51 M)** | 0 → 497 → **490** |
| Orbitrap campaign | 4,112 (3,904) → 4,172 (3,964) → **4,132 (3,924)** | 6 → 1 → **1** | 0.70 % → 0.02 % → **0.32 %** | 18 (33 k) → 5 (1.7 k) → **4 (1.0 k)** | 0 → 54 → **15** |
| TOF file table (1 spectrum) | 4,642 → 4,642 → 4,642 | 0 | 0.09 % (two pairs < 0.4 HWHM) | 0 | 0 |

The 9 TOF clumps left (m/z 154–403) are in every spectrum with 1.5–2.0 picks
per spectrum 1.1–1.7 HWHM apart (median per clump; ≥ 2 HWHM in 0.1–1.7 % of
spectra) — the Orbitrap doublets' picture, one ion read twice by this rule; the
rise in rows sharing a unit (4.2 → 6.7 %) is those pairs. On the Orbitrap the
15 cut bins hold pairs 2.0–3.7 HWHM apart (q10–q90, median 2.27 = 6.9 ppm,
height ratio median 0.47). What remains on the TOF — 475 observables holding a
≥ 2 HWHM second pick in more than 2 % of their spectra — is a minority
neighbour inside the m/z range a persistent ion drifts over during the run:
every candidate cut splits the persistent ion (at the 0.4 floor its cut
co-occurrence read 0.13–0.43, q10–q90; no valley), so no m/z cut separates
them. A time-aware split (following each ion's trace) would; this rule does
not. The widest unit is 7.2 FWHM (one 6 ppm bin a single ion drifts across).

How the stages change against no split (the stored tables, the stages at
their current defaults, the residual on the cover + episode files without a
stamp; 0.4 floor → 2 HWHM bar):

| | TOF campaign | Orbitrap campaign |
| --- | --- | --- |
| cover | no split k 30 (`k_max`), 42.6 % of 11,888 → k 30, 48.3 % of 13,211 → **k 30, 48.3 % of 13,235**; 24 of 30 files in common either way | k 13 (gain floor), 86.6 % of 3,904 → 86.1 % of 3,964 (8 of 13 in common) → **86.6 % of 3,924 (10 of 13)** |
| episodes | 157 episodes, 844 files → 843 (841 in common) → **842 (840)** | 6 episodes, 9 files → 8 (8 in common) → **8 (8)** |
| residual | 81 targets, 10 files (`k_max`) → 81, 10 (9 in common) → **84, 10 (9)** | 7 targets, 6 files → 7, 5 (3 in common) → **8, 6 (5)** |

| batch (stored tables, the run's measured model) | gap at m/z 200 / 600 | bins: all / in ≥ 2 spectra | observables: all / in ≥ 2 | units > 1 FWHM | cover on bins | cover on observables |
| --- | --- | --- | --- | --- | --- | --- |
| Orbitrap campaign, 1,991 spectra | 6 / 6 ppm | 4,112 / 3,904 | 4,112 / 3,904 (identical ids) | — | k 13, 86.6 %, gain floor | identical (and the same episode and residual picks) |
| TOF campaign, 1,611 spectra, gap rule only (before the 1-FWHM cap) | 26 / 19 ppm | 25,514 / 17,686 | 4,352 / 2,721 | 1,007 (813 > 2 FWHM; widest 262 FWHM) | k 30 = `K_MAX`, 29.5 % | k 20, 53.4 % (bought by the chained units) |
| the same, with the 1-FWHM cap | 26 / 19 ppm | 25,514 / 17,686 | 14,347 / 11,888 | 1,430, every one a single 6 ppm bin (widest 9.4 FWHM); 1 > 0.5 Th | k 30 = `K_MAX`, 29.5 % | k 30 = `K_MAX`, 42.6 % |
| the same, with the clump split (below) | 26 / 19 ppm | 25,514 / 17,686 | **15,670 / 13,211** | 2,356 (widest 7.2 FWHM); none > 0.5 Th | k 30 = `K_MAX`, 29.5 % | k 30 = `K_MAX`, **48.3 %** |

On the same TOF batch the episode stage finds 1,725 episodic observables in 157
episodes (bins: 2,108 in 128). Grouping costs one sort plus the splits: 0.5 s
on 2.77 M rows.

**The width-model guard** (`width_model_check`). A wrong model decides
selection silently (before the cap, a TOF read at R(200) = 323 collapsed the
TOF batch to 673 observables, and the cover stopped at 6 spectra with 94.8 %
"coverage"). Before the universe is grouped, `assign_batch.run` checks the
model on the batch's own peaks (60 strided spectra), three ways:

1. R(200) inside the class's plausible range (`WIDTH_R200_RANGE`: TOF
   1,000–60,000, Orbitrap 5,000–2,000,000);
2. the closest picks: the 1st percentile of the within-spectrum
   nearest-neighbour spacing, each in the model's HWHM at that peak's m/z, at
   ≥ 0.3 HWHM (`tracefirst.SPACING_MIN_RATIO`);
3. **the resolution hole** (checks 1–2 alone passed models up to 4× too
   wide on the TOF campaign, 2.5× on the TOF file table, 6× on the Orbitrap
   batch). A picker does not report two maxima much closer than the true
   HWHM, so with the right model few peaks have their nearest neighbour
   < 1 model HWHM away compared with 1–2 HWHM away; a model f× too wide moves
   the plateau of real spacings (true 1–2f HWHM) under "1 model HWHM". The
   ratio, read over the peaks where the model sets the observable gap
   (0.4 model HWHM > 6 ppm; elsewhere the observables are the bins whatever
   the model), must be ≤ `WIDTH_HOLE_MAX` = 1/8. It is read only with ≥ 50
   peaks in the 1–2 HWHM reference (`WIDTH_HOLE_MIN_PEAKS`) and ≥ 5 % of the
   peaks within 2 HWHM (`WIDTH_HOLE_MIN_SHARE`): under a too-narrow model both
   counts sit inside the true hole and say nothing.

| model widened by f | 0.5 | 1 | 1.5 | 1.75 | 2 | 3 | 4 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TOF campaign: hole ratio (spacing p1) | not read (2.40) | **0.029** (1.20) | 0.073 | 0.140 ✗ | **0.249 ✗** (0.60) | 1.53 ✗ | 3.97 ✗ (0.30) | 11.9 ✗ (0.20 ✗) |
| TOF file table | not read (1.66) | **0.068** (0.83) | 0.111 | 0.245 ✗ | **0.496 ✗** (0.42) | 4.82 ✗ (0.28 ✗) | 26.6 ✗ | not read (0.14 ✗) |
| Orbitrap campaign | not read | not read (2.93) | not read | not read | not read (1.46) | not read | 0.312 ✗ (0.73) | 1.10 ✗ |

(✗ = refused.) The true models pass with margin (4.3× and 1.8× under the bar);
a 2× model fails on both TOFs (2.0× and 4.0× over the bar); the detectable
limit is ~1.75× on both TOFs. **Below that limit a wrong model passes and
changes the selection** (measured on the TOF campaign at 1.5×,
hole 0.073): with the clump cut at the 0.4 floor, 15,670 → 13,127 observables
(−16 %), the cover's coverage 48.3 → 54.3 % (+6 pp; 23 of 30 files in common),
bright units 3,500 → 3,413; with the 2 HWHM bar, 15,694 → 12,998 (−17 %),
48.3 → 53.9 % (+5.6 pp; 18 of 30 in common), bright units 3,477 → 3,186 (−8 %;
a 1.5× model also reads the 2 HWHM bar 1.5× wide, so fewer clumps are cut).
Coverage looks better while fewer bright ions are counted apart; the guard
does not see it. On the Orbitrap 0.4 HWHM stays under 6 ppm at
every peak up to 3× (the observables are identical to the bins there, so the
width is harmless and not judged) and a 4× model, the first that changes a
unit, is refused.

A model that fails is not used by the selection: bins,
`batch_summary.selection.width_model_untrusted` = the reason (the per-file runs
keep the model). A too-narrow model is not refused: its gap falls to the
tolerance and the observables become the bins, which cannot merge two ions.
The record is `selection.width_model`: `trusted`, `reason`, `class`,
`r_at_200`, `r200_range`, `nn_q_hwhm` / `nn_min_hwhm` (the spacing and its
bar), `hole_ratio` / `hole_max` (the hole and its bar), `n_hole_ref`,
`n_active` (peaks where the model sets the gap), `n_peaks_read`, `n_spectra`,
`hole_note` (why the hole was not read), `same_spectrum_merge_share` (active
peaks whose neighbour lies inside the observable gap) and `tol_ppm`. The guard
does not refit a model.

**Unit membership downstream.** An observable is up to one FWHM wide (more
where one 6 ppm bin is one drifting ion), so "a row on this unit" is
membership, never a distance to its centroid (`in_unit_spans`): the residual
universe carries each unit's m/z span over the batch (`mz_lo`, `mz_hi`) and
the trace-first residual scope keeps a residual file's M0 row when it lies
inside one (± the 6 ppm tolerance, ≥ 1.5 mDa); the episode universe records
per sample the spans of its episodic units (`episodic_spans`), and the row flag
matches a ledger row without a peak id by them. Since the clump split two units
can sit closer than 6 ppm, so the widening stops halfway to the batch's
neighbouring unit (`unit_territory`; residual rows carry `mz_lo_lim` /
`mz_hi_lim`, episodic spans the same two limits). On the TOF batch 14.8 % of
the residual observables have their brightest row in the target file more than
6 ppm from the centroid, and 10.4 % of the episodic observables' rows lie more
than one gap from it; membership keeps 100 % of both.

**Who reads the units, now that they do not nest bins** (the audit):

- **the merge** (`align`) clusters the per-file ledgers' M0 rows by single
  linkage at the merge window and never read the units; it chained resolved
  ions through readings drifting across files (TOF campaign run: 98 of 4,579
  merged clusters held two readings of one file, a median 2.0 HWHM apart), so
  it would re-join an ion the split separated. Given the selection's model it
  now cuts a cluster holding two resolved readings of one file (≥ 2 model HWHM
  apart, the same bar) by the same rule (one such file is enough).
  Single linkage can still re-join a split residual target with a neighbour
  that **no** file reads together with it (no same-file pair to cut on), via
  readings drifting across files — possible where split units sit within the
  merge window of each other, i.e. on an Orbitrap (2 HWHM ≈ 6 ppm); not counted
  on a real run, and no code acts on it. Offline on that run's 40 per-file ledgers:
  clusters with two readings of one file 98 → 10 at the 0.4 HWHM floor, → **78
  with the 2 HWHM bar** (68 more clusters whose same-file readings sit 0.4–2
  HWHM apart, under the bar); merged rows 4,587 →
  4,691 → **4,656** (Assigned 864 → 875 → **872**; `align` alone, no per-file
  offsets, no merge gates); on the Orbitrap run's 21: 1 → 0 → **1**, 2,280 →
  2,281 → **2,280** rows (the merge as before the split);
- **the admission occurrence** (`admission.bin_occurrence`) and **the trace
  index** (`traces.PeakIndex`) are windows of ±tol around a pick or a centre
  (nearest pick per spectrum), not bins, and take no unit, so the split
  changes nothing they read. Whether two ions the split separates share one of
  those windows depends on the instrument: on the TOF campaign the
  same-spectrum pairs that justified each cut are ≥ 2 HWHM apart, typically
  114–213 ppm (q10–q90), far outside any window — the bar is read **per pair,
  not per group**: of the 1,347 cut adjacent pieces, 21 hold their two sides a
  median < 1.7 HWHM apart in the spectra holding both (e.g. m/z 324.066; a
  minority of those spectra carries the resolved pair); on the Orbitrap
  campaign the cut pairs sit 5.0–11.2 ppm apart (q10–q90; 21 % under 6 ppm,
  95 % under 12 ppm), so a ±6 ppm admission window or a 12 ppm trace window can
  read both ions' picks together — exactly as before the split;
- **the residual stage** keys `covered_by` on the observable (unchanged); its
  `bin` column (the 6 ppm bin of the brightest row) can now repeat across rows
  — two split units of one bin — and is a label, not a key;
- **the trace-first residual scope** and **the episode row flag** read the
  spans with their territory limits (above).

Where the model comes from: `assign_batch.run` already measures it **once per
batch, before the cover** (`_width_model_for_batch`: the FWHM of ~10 isolated
peaks in the raw profile of one middling spectrum, a few small profile reads;
or the caller's `--resolving-power`), and hands it, after the guard, to the
cover, the episode stage and the residual stage as `resolution`. With **no
model** (no server, `--resolving-power none`, a failed measurement)
`observable_ids` **is** `bin_ids` and every stage picks and tabulates exactly
as before (its record says `unit: 'bin'`).

**Pooled runs.** The pooled run picks its cover before any model exists, so a
pool's cover stays on bins, while its residual stage (inside
`assign_batch.run`, which has the model) counts observables; `pipeline.run`'s
`assign_samples` is on bins too. `batch_summary.selection.units` records the
unit of each stage (`{cover, episodes, residual}`; `given` for a caller's own
list without a record), so a pooled run reads `{cover: bin, residual:
observable}`. Selecting a pool's cover on observables needs the model measured
before the pool's cover; not done.

The batch time series is untouched (`build_matrix`, the ts parquet).

What changes in the outputs: every run records `unit` (`'bin'` |
`'observable'`) in `batch_summary['selection']`, in
`['selection']['episodes']` (and its `universe`) and in
`['selection']['residual']`, plus `selection.units`, `selection.width_model`
and, when refused, `selection.width_model_untrusted`. When a model is in use,
`n_bins` and the other counts are observables; `tables/residual_bins.csv` gains
an `observable` column (the target; `covered_by` is keyed on it) while `bin`
stays a 6 ppm bin number of `build_matrix` (that of the observable's brightest
row; not unique since the clump split), and every residual row carries
`mz_lo` / `mz_hi` / `mz_lo_lim` / `mz_hi_lim`; the episode stage's `bin` is the
observable's number.

## 3f. Long files: time slices (virtual samples beside the file averages)

Mascope gives one averaged spectrum per file. Every stage above works on those
spectra, so inside a long file an event is diluted by (event length / file
length): a compound present for half an hour of an 18-hour file sits 36-fold
lower in the file's average and can miss S/N 5 there although it is far above
it while it is present. `peaky/batch/slices.py` cuts such a file into time
slices, each a **virtual sample** read from the server, so that the rule "every
peak that reaches S/N 5 in any spectrum is assigned where it is bright" can see
inside it.

**The planner** (`slices.plan_slices`, pure): from the batch sample table
(`t0`, `t1` per sample item -- its first and last scan, seconds from the file's
start -- as `io_mascope.fetch_batch_samples` gives them) a sample **longer than
`SLICE_ABOVE_MIN` (60) minutes** is cut into consecutive **`SLICE_MIN` (30)
minute** slices from ⌊t0⌋, the last ending at ⌈t1⌉ (whole seconds; every scan
in a slice). A tail shorter than `SLICE_TAIL_MIN_FRAC` (½) of a slice joins the
last slice (67 min → 30 + 37), a longer one is its own (80 min → 30 + 30 + 20).
A cut that would give one slice, or an unknown length, leaves the sample whole;
`--slice-above 0` or `--slice-min 0` turns slicing off. A slice is the virtual
sample `<sample_item_id>@<t0>-<t1>` (`slices.virtual_id` / `parse_virtual_id`),
dated the sample's `datetime_utc` (the file's start) + t0.

**The fetcher** (`io_mascope.fetch_slice_peaks`): per sliced sample, the
peaks of each slice come from the server's time-ranged read
(`samples.get_peaks(t_min=, t_max=, matches=False)`). That read is aggregated
from each peak's per-scan time series and **leaves out every peak whose series
the server has not computed yet**, with the warning "N peak(s) were excluded
because their timeseries have not been computed yet"
(`io_mascope.excluded_peak_count` reads it). So, once per sample,
`io_mascope.ensure_peak_timeseries` lists the peaks without a series (the
whole-file read against a ranged read over the whole file,
`timeseries_status`), tries the SDK's `compute_peak_timeseries` and, when it
raises -- it does on a server that refuses its listing read with HTTP 400
(areas = heights = False) -- asks for one `get_peak_timeseries(peak_id=)` per
missing peak, one request at a time, `TIMESERIES_PAUSE_S` (0.2 s) apart, a
transient block retried by status like the sample record. Every attempt goes
to a ledger (`<cache root>/<sample>/timeseries_ledger.v1.jsonl`): an
interrupted run resumes where it stopped (the server's own list is the truth,
so nothing computed is asked twice). A peak the server refuses (HTTP 400 /
404 / 409 / 422) is ledgered `refused` and not asked again
(`retry_failed=True` asks again); an HTTP 500 that outlasts the retries is
ledgered `failed-transient` and asked again on the next run; the API's own
HTTP 403 is about the sample (the token may not read it, or the id is stale),
so it stops the run (`SlicePermissionError`) with nothing ledgered. Then one
ranged read per slice (`fetch_window_peaks`), cached under
`<cache root>/<sample>/slices.v1/` only when the server warned of nothing.
The result has the columns of a batch peak table (`sample_item_id` = the
virtual id, `sample_item_name`, `datetime_utc`, `peak_id`, `mz`, `sparsity`,
`signal_to_noise`, `area`, `height`) plus `mz_server`,
`parent_sample_item_id`, `slice_t0`, `slice_t1`, `height_file`,
`signal_to_noise_file`, `sn_source`; a peak with zero height in a window is
not in that slice. `mz` carries the parent sample's batch axis correction
exactly as `fetch_peaks` applies it to the file's rows
(`set_axis_correction`), so a slice row and its file row sit on the same m/z;
`mz_server` is the server's value, which the caches hold. `attrs['slicing']`
holds per sample the time-series record, the cache state, how many slice
reads still left peaks out, and how many rows took each S/N path.

**The caches are keyed on the server's peak list.** Every call reads the
sample's whole peak list from the server (one request; it is also the file
table each slice's S/N is scaled by) and compares its fingerprint -- the
count and a SHA-256 of the sorted peak ids (`peak_list_fingerprint`) -- with
the one the cache was written under (`slices.v1/fingerprint.json`). A
re-pick on the server (or a cache from before the fingerprint, or
`--refresh-slice-cache` / `refresh=True`) discards every cached slice read
and the ledger lines of the peaks that vanished (a refresh also drops every
refusal), logs it once, and computes and reads what is missing; otherwise a
fully cached sample costs that one request. The sample record has no
peak-processing time: its `sample_item_utc_modified` is stamped by every
match, which leaves the peaks as they were, so it is not part of the key.
`fetch_peaks`' own `peaks.v2` cache is not reused as the file list: it is a
matches=True read (a row per server match) kept for good by design, and the
slice path needs the current list, which is one read anyway. Every cache
write goes to a temporary file in the same directory and is renamed into
place (`os.replace`), and an unreadable cache file is deleted and read again,
so a run killed mid-write never stops a later one. One run at a time works on
a sample: `<cache root>/<sample>/slices.lock` (`fcntl.flock`). A second run
**waits** for it (polling every 5 s, logging once) instead of skipping, since
a skipped sample would hand the selection a slice table without it -- a
silent recall loss -- while after the first run everything is cached; after
`SLICE_LOCK_WAIT_S` (2 h, 3× the measured first compute of the 18.2-h file)
it stops with `SliceCacheBusy`, naming the holder's pid.

**S/N of a slice.** The server's `signal_to_noise` in a time-ranged read is the
**whole file's**, not the window's, by design (the ranged read aggregates the
window's heights and areas but returns the stored per-peak S/N of the file):
on the 18.2-h Orbitrap file all 41,040 (peak, window) S/N of the 36 ranged
reads were bit-equal to the file read's, while a peak's window height over
its file height had a median of 0.33 and a 90th percentile of 2.6 (max 31),
and 26 % of the (peak, window) rows had zero height -- every window has peaks
absent from it, so a window's 10th percentile runs from 0 to 0.82 and its
90th from 0.67 to 10. A slice's S/N is therefore estimated as

    S/N_slice = S/N_file × (h_slice / h_file) × √(slice length / file length)

(white-noise averaging over fewer scans). `slices.slice_rows` decides it
**per peak** (`slices.sn_sources`), against that peak's own row of the file
read: by default the file's S/N, scaled (`sn_source = 'file_scaled'`); kept
as given only when the file's S/N is known and the window's differs from it
beyond `SN_SAME_RTOL` (1e-6; a server that measured the window, `'window'`);
NaN when the file's S/N is unknown (`'none'`) or the peak is not in the file
read at all (`'unmatched'` -- never the raw value, which on this server is the
unscaled file S/N, 6× too high in a 30-min slice of an 18-h file). A per-read
decision would let an empty join or one odd peak keep the unscaled S/N for
every row of the read.

**Cost and gain.** The time series cost 2-3 s per peak on the
18.2-h Orbitrap file and ~7 s on a 30-min TOF file; for the 18.2-h file
(1,140 peaks, 450 with a series before) computing the other 690 took
2,305 s (median 3.1 s per request, one at a time), and the 36 slice reads
about 100 s more: 40 min of wall time, once (a cached rerun reads only the
sample's peak list, the cache key). Its 36 slices hold a median 767 peaks each (660-1,105; a median
423 at S/N ≥ 5). **77 of its 1,140 peaks (6.8 %) reach S/N ≥ 5 only in a
slice** (1,047 do in the average), their best slice a median 13× the file
mean -- the estimate from 300 sampled peaks was 6.3 %, and on those 300 the
fetcher's slice S/N equals the estimate's (median ratio 1.00). Slicing
complements the average, it does not replace it: a steady peak's S/N falls by
√36 = 6 in a 30-min slice of an 18-h file (3 peaks at S/N ≥ 5 in the file
reach it in no slice), so the wiring has to keep the file beside its slices.
Slicing pays on files of hours; on
30-min TOF files only 1.7 % of the peaks vary enough for a 5-min slice to beat
the average (selection-audit `slice_summary.json`).

**Limits.** Only peaks of the file's averaged spectrum can be sliced: a peak
the server's picker did not find in the average has no time series and is in
no slice -- that needs the server to re-pick per slice (outside peaky). The
estimate assumes white noise; an Orbitrap's thresholded noise is not, so a
slice S/N near 5 is approximate.

**Wiring.** `peaky batch --slice-above MIN --slice-min MIN` (defaults
60 / 30; `assign_batch.run` has the same defaults and needs the roster's file
lengths `t0` / `t1`) plans the slices of every longer file and -- only when
the residual stage runs, AFTER the cover and the episode stage have picked
-- reads them (`io_mascope.fetch_slice_peaks`) for the long files
where a slice could hold a unit those picks do not hold
(`assign_batch._slice_candidates`): a peak on no held unit whose file S/N ×
√(L / l_min) reaches 5 (L the file length, l_min its shortest slice: a slice's
scaled S/N is S/N_file × h_slice / h_file × √(l / L) and h_slice ≤ h_file × L / l,
the file average being the length-weighted mean of its slices), or any such peak
in a file whose S/N column is not the server's (the counting S/N of a slice is
read at the slice's own edge, which the file table does not bound). Before any
read it logs and records the estimate -- files, peaks whose time series may need
computing (an upper bound: cached series cost nothing), server time at 2-7 s per
peak (`slices.TIMESERIES_S_PER_PEAK`) -- in `selection.slices.estimate`, with the
per-file bound in `selection.slices.candidates`; there is no cap. The slices join
the coverage rule's table (§3g) as virtual samples **beside** the file averages,
never replacing them; the cover and the episode stage read the averages only.
The rule counts a slice as its FILE (classes, `n_spectra`), and the merge keeps
one reading per file (the brightest; `slice_readings`). A slice's brightness
follows its file's S/N verdict (`sampling.brightness`): a 'server' file → the
file-scaled S/N above; a fallback file → the counting S/N of the slice's own
heights (what the scorer computes on a table whose column is not a S/N). A
slice the residual stage selects is assigned from its own peak table
(`assign.run(peaks=)`, scored at its file's `pattern_scoring` snapshot, its
`signal_to_noise` the brightness the selection read, the server's slice value
kept as `signal_to_noise_slice`) -- serially in the parent process, and
offline (the local scorer and grid, no cheminfo query) -- and its per-file
ledger rows carry `parent_sample_item_id`, `slice_t0`, `slice_t1`.
`batch_summary.selection.slices` records the plan, the candidates, the estimate
and the fetch (or why nothing was read: no file lengths, a failed read -- a
WARNING; a failed read leaves the rule on the averages, `incomplete`, and the
rule does not hold: `rule.slices_incomplete`); `run_manifest.json`
`extra.slicing` says `wired_into_selection: true`. Without the local scorer
(`PEAKY_LOCAL_SCORING=0`) a slice cannot be assigned: the residual stage never
picks one, and a unit bright only in slices is named
`slice_needs_local_scoring`.

## 3g. The coverage rule (`bright_rule`, `coverage_rule_record`)

**Every unit that reaches S/N ≥ 5 in any spectrum is held — bright AND
admissible in one row of a selected spectrum — or named with the reason it is
not**. The unit is the observable with a trusted width model, else
the 6 ppm bin; the S/N is the line scorer's (§3d); "admissible" is the file's
own admission rule (`admission.admit_labels`: height ≥ the file's gate OR
S/N ≥ the bright bar OR persistence), the SAME function each file's run admits
by, so a held unit is one its file searches (score_rule v4's "held").

- **Admission is additive in brightness**: a peak is
  eligible for formula search when `height ≥ gate` OR `brightness_sn ≥
  admit_bright_sn` (5, the batch's bright bar) OR it persists.
  `assign.run` stamps `brightness_sn` with `sampling.ledger_brightness` — the
  selection's policy (`assess_snr` with the batch verdict registered for the
  file; a slice carries the brightness the selection read) — and
  `admitted_by` reads `brightness` where only that path admits. The selection
  computes the same per row (`sampling.admissible_rows` with
  `file_gate_cps`: x_edge × the file's `passes.noise_edge`, one per peak id;
  the persistence lookup `admission.lookup_occurrence` only for the rows the
  first two paths leave out). A test runs both on one table and asserts the
  same label on every row.
- **The universe** (`bright_rule`): every unit with a row at S/N ≥ `BRIGHT_SN`
  in some spectrum — prevalence ≥ 1, so a unit bright in one spectrum enters
  and is tagged `single_spectrum`. Classes by the FILES it is bright in, in
  time order: *single*; *episode* (2 … max(19, 1 %) of them with a run of ≥ 2,
  one missing file allowed); *persistent* (the rest). A time slice is its file
  (`file_ids`): a unit bright in a file's average and its own slice is single.
- **The cover** is unchanged; `K_MAX` stays beside its gain stop but no longer
  bounds coverage.
- **The episode stage** reads S/N (§3c): detection bar `EPISODE_BRIGHT_SN` = 3
  (the 3σ detection limit — an episode's units must be *seen* in a neighbour,
  not bright there — and the former 3 : 5 ratio of the two bars), qualifying
  bar `BRIGHT_SN` = 5.
- **The residual stage** (§3b) targets every universe unit not held after the
  cover and the episode stage, not explained by the whole-batch stamp, not a
  confirmed sidelobe (and ≥ `--residual-min-cps` at its maximum when that
  absolute floor is given); each is covered through ONE row of a spectrum that
  is bright, ≥ 50 % of its maximum S/N and admissible there. No cap by default
  (`RESIDUAL_K_MAX` None; `--residual-k-max N` is a safety valve, flagged when
  it binds). Long files' slices join after the cover and the episode stage
  (§3f); without the local scorer a slice is never picked.
- **The record**, `batch_summary.selection.rule`: `n_universe`, `by_class`,
  `n_spectra` (files) and `n_virtual_samples`; `held` after each stage
  (cumulative, with the share and the classes); `spectra_added` per stage and
  `single_spectrum_only_picks` (`single_spectrum_only`, the one definition:
  picks whose newly held units are all single-spectrum; the residual stage's
  selection attrs count with it); `caps` and `cap_bound`; `not_held` (`n`,
  `by_reason`, `by_class`, the first 200 units; every unit in
  `tables/rule_not_held.csv`) with ONE reason each — `cap_bound`, `sidelobe`,
  `explained_by_stamp`, `below_min_cps`, `no_bright_spectrum_assignable`
  (bright only in rows its file's admission refuses: height, brightness and
  persistence all say no), `residual_stage_off`, `no_time_series`,
  `slice_needs_local_scoring`; `rule_holds`; `slices_incomplete` (a slice read
  failed: the rule does not hold); and `estimate`: the extra spectra holding
  the rest would take (a greedy cover of their bright spectra, gate and
  frac_of_max ignored — an upper bound, also per reason) and, in
  `estimate.wall`, its cost at the run's measured wall per spectrum per job
  (`s_per_spectrum_job`, from the cover's assignment) with the wall each
  stage's own spectra cost — wall-clock derived like `elapsed_s`, the one part
  of the record two identical runs do not share.
- **The whole universe**, `tables/rule_units.csv` (`rule_units_table`,
  `RULE_UNITS_COLS`): one row per universe unit in ascending m/z, held or not,
  so a trace can be joined to its unit (the unassigned record's join key: the
  pair (batch, `unit`) plus the span; unit ids are batch-local). The universe
  columns (`unit`, `unit_mz`, `mz_lo`, `mz_hi`, `klass`, `single_spectrum`,
  `n_present`, `n_bright`, `max_sn`, `max_cps`, `sample_at_max`), then
  `held` (the rule's held, as above); `held_by` — every selected spectrum that
  holds it, in stage then pick order, `;`-joined (a slice keeps its
  `<sid>@<t0>-<t1>` id); `held_stage` — the stage of the first holder
  (`cover` / `episode` / `residual`, `slice` for a time slice, `trace-first`
  for a trace-first run's first stage); `targeted` — every holder named is a
  targeted pick; `not_held_reason` — the code in `rule_not_held.csv`, empty
  when held; `stray_of` — see below. A **targeted pick** speaks for the batch
  only on its merge scope (§3h), so it is named a holder only through a bright,
  admissible row on one of its target spans (± `TARGET_TOL_PPM`, never past
  the unit limits: the merge scope's first step). `pick_targets` hands every
  pick each unit it newly holds, so this changes who is named, never `held`: a
  pick that holds a unit bright outside its targets (a unit an earlier pick
  already holds) is not listed for it. A held unit with no holder in scope is
  not expected; it would list its unfiltered holders, read `targeted` false
  and be counted in the table's `n_held_outside_scope`. **`stray_of`**: for a
  `single` unit, the `unit` of the nearest `persistent` unit whose median m/z
  lies within `STRAY_HWHM` (1.5) model HWHM of the single's bright reading (its
  tallest bright row) and that has no row in that reading's spectrum — the
  audit scorer's *stray single* (most likely centroid jitter of the
  neighbour, not an ion of its own), restricted to persistent neighbours.
  HWHM = 0.5 × the width model's FWHM (coef·m^exponent + offset). Empty for
  every other class, and everywhere when the batch has no trusted width model
  (the scorer's 6 ppm stand-in is not used). `rule_not_held.csv` is
  unchanged; its rows are exactly the table's rows with `held` false.
- **Row flag**: per-file ledger rows on a single-spectrum unit carry
  `single_spectrum = True`; the merged ledger (any reading flagged) and
  `tables/unidentified.csv` carry it.

**Measured with the brightness path** (a 60-spectrum slice of the TOF campaign table, the run's 20× gate,
persistence threshold 0.34; no stamp): the brightness path admits a median 67 more peaks per spectrum
(q10–q90 39–91; 3,092 of the 4,053 extra rows at m/z 400–600, 707 at 600–800), every bright row is
admissible, and `no_bright_spectrum_assignable` falls from 547 units (the path off) to 0: the rule holds,
at the cost of the residual stage's extra spectra (targeted assignment, §3h, is what makes them cheap).

**Measured before the brightness path** (held = bright in an assigned spectrum; `sampling` functions
only, no batch run, no server; the reference runs' admission gate: 1× edge on the Orbitrap campaign,
20× on the TOF campaign; *no stamp* — the stamp needs a merged ledger, so `explained_by_stamp` is not
measured and the residual stage targets an upper bound — with the reference runs' own stamp as a proxy
in brackets):

| | Orbitrap campaign (1,991 spectra) | TOF campaign (1,611 spectra) |
| --- | --- | --- |
| universe (S/N ≥ 5): persistent / episode / single | 3,527: 3,047 / 293 / 187 | 3,477: 2,090 / 216 / 1,171 |
| held after the cover | 2,966 (84.1 %), 13 spectra | 1,645 (47.3 %), 30 spectra (`K_MAX`) |
| … after the episode stage | 3,073 (87.1 %), +16 spectra (6 episodes) | 2,129 (61.2 %), +124 spectra (223 episodes, 12 single-spectrum-only) |
| … after the residual stage | **3,527 (100 %)**, +189 spectra (64 single-spectrum-only) [3,401, 96.4 %, +108] | 2,567 (73.8 %), +178 spectra (73 single-spectrum-only) [2,449, 70.4 %, +126] |
| not held | 0 [126 `explained_by_stamp`] | 910 `no_bright_spectrum_assignable` (747 single) [939 + 89 `explained_by_stamp`] |
| without the admission gate | the same | +762 residual spectra (555 single-spectrum-only), 100 % held |

On the TOF the run's batch-derived admission gate (20× the noise edge) refused
1,105 of the 1,348 targets in every spectrum where they reach S/N 5: the gate,
not the selection, stopped the rule there — the reason for the brightness path.

## 3h. Targeted assignment of the extra picks (`assign.run(target_windows=)`)

The cover's files are full assignments. Every **extra pick** — an episode
stage file, a residual stage file, a selected time slice — exists to hold a
few target units, and a full run of it costs as much as a cover file (the
Orbitrap campaign batch: ~6 min per spectrum per job; its coverage-rule fixture
selection needed +205 spectra beyond the cover, ~20 h per job). With
`targeted` on (the default; `--no-targeted` assigns every pick in full) each
extra pick is assigned TARGETED (`assignment/targeted.py`):

- **Targets** (`sampling.pick_targets`, in pick order): the units of the
  coverage rule the pick NEWLY holds (bright AND admissible there, held by no
  earlier file) — so the units the rule counts held through the pick are
  exactly the units it searches; a residual pick also its own `covered_by`
  targets (the residual cover takes a unit where it stands ≥ 50 % of its
  maximum, which an earlier pick holding it dimmer need not be); an episode
  file also its episode's units (`episodic_spans`: the episode evidence reads
  a second episode file's reading of the same ion). A pick with nothing to
  search stays a full run.
- **Search windows** (`targeted.search_windows`): each target's unit span ±
  `TARGET_TOL_PPM` (6), shifted by every partner step of the run's channels
  (differences of `certified_neutral.channel_offsets`: analyte + opened side
  channels + the reagent-cluster orders; ion-only channels), each with its
  isotope bands k × [0.99703, 1.00628] Da ± 2 mDa, k = 1 … 4, both ways (its
  own lines and the target as a lighter parent's line). One partner step, one
  envelope step. Plus **the series neighbourhood**: every sum of
  up to `cfg.series_max_iter` (3) signed steps of pass 2's units (CH2, H2O, O,
  CO, CO2, C2H2O; + C2H6OSi / CF2 with those families), under every partner
  step, ± 6 ppm, no isotope bands. Pass 2 grows a series one step per
  iteration from the M0 rows it holds, so a target it commits stands on a chain
  of neighbours it committed earlier; without them in the windows the chain
  broke on 3 of 10 real targets (below).
- **The seam: admission after the calibration.** Pass 0 and the pass-1 grid
  search the whole file — their commits are the calibration backbone, the calibration
  trend test, the isotope-response fit, the self-centre, the anchors of
  series growth and the occupants every competitor test reads, for ~5 s of a
  file's run. Every admission-gated proposer after the calibration (pass 2,
  pass 3 and its cluster resolvers, residual stage B, the pass-6 ladder, the
  siloxane ladder) admits only rows in a window (`admission.admissible` ANDs
  the ledger's `in_target`; pass 1 asks `targeted=False`); pass 7 finds its
  certificates over the whole residual and scores only those with a member in
  a window. Nothing else changes: the scorer's search window and sigma (on a
  TOF set from a measured error model elsewhere), the gates, isotope /
  competitor / neighbour scoring over every peak, axis and wave corrections,
  cleanup, tiers and the per-file level.
- **The ledger**: every peak kept; rows outside the searched set (windows
  closed over isotope / host / ion-only links) are role `unsearched` with no
  reading; `targeted` / `in_target` / `merge_scope` columns; `stats.targeted`.
- **The merge scope** (`targeted.merge_scope`). The windows are
  wide on purpose, so a targeted run also reads many lines it was not picked
  for -- with a restricted search (a series anchor outside every window, a
  rival never proposed). On the five real residual picks those readings
  differed from the full run's on 2 rows in 3 of the 5 picks (an isotope line
  read as an M0 Candidate, an Assigned 5a reading left unexplained, a formula
  swap), and in the merge they made a phantom row (a 37Cl line read as a
  siloxane cluster in 2 files), took a reader from a row 10 other files hold,
  and put a line in the unidentified table. So a targeted file speaks for the
  batch only on its **target units**: the searched rows on a target's unit span
  (± `TARGET_TOL_PPM`, never past halfway to the neighbouring unit: the
  membership test of trace-first's residual scope), closed to a fixed point
  over the M0 rows of the same neutral (partner / adduct rows) and the row
  links (isotope children and parent, composite host, ion-only acid).
  `assign.run` stamps it as `merge_scope`; the batch reads every targeted file
  through `targeted.merge_view`, in which every other row is `unsearched`
  with no reading. The per-file ledger (`per_file/<sid>_ledger.csv`) keeps
  those readings: they served the file's calibration and per-file evidence.
- **The merge**: an unsearched row (in the view) is a peak (the pooled level's
  isotope probes see it), never a reading, an unexplained line or a vote: the
  vote's input, the evidence levels' ledgers, the known-species pool, the
  protected neutrals, the stamp's identified rows, the vote-drop list, the
  sideband hold, the skeleton notes, the merged isotope guard, the episode
  evidence and the unidentified-lines and unexplained-blocked tables all read
  the view. Merged rows carry `n_files_searched` / `n_files_targeted` (align's
  `searched`: a full file always, a targeted file only within
  `TARGET_TOL_PPM` of a row of its merge scope, `targeted.scope_intervals`, or
  where it reads the ion), and "in all files" (`n_in_all_files`, shown as "in
  all files that searched it") divides by the files that searched the ion: a
  targeted file's silence about an ion outside its target units counts for
  nothing. The other absence readers count readings only (the vote,
  `n_files`, the pooled levels' `obs`, the episode evidence, the sideband hold,
  the skeleton notes). After the batch the time-series clustering's unassigned
  bins (`clustering.explained_mz`) and the PDF's pooled role tables read the
  view too; a targeted file's unsearched rows explain no bin and leave the role
  tables, and the mass-defect QC figure takes the brightest FULL file's ledger
  when the batch has one.
- **What reads the full targeted ledger, on purpose**: the per-file writers
  (the CSV itself, the isotopologue / element-signature / ringing-line rewrites,
  after which the view is rebuilt); the pooled tier calibration
  (`calpool.pool_calibration`: the mass errors of isotope-backed High/Good
  organic M0 rows, a property of the file's mass axis, not a reading the batch
  adopts); and the merge vote's evidence class, computed over the file's own
  facts as its run returned them (the closest to its full run's class) and
  kept only on the scope rows the vote reads. **A post-hoc re-level from disk**
  (`levels/context.source_inputs_from_run_dir`: `evidence.source_from_run_dir`,
  `scripts/level_ledger.py`, `peaky relevel`, a `--corroborate` partner run)
  reads each per-file ledger through `targeted.merge_view` (`context.level_view`)
  and so sees what the batch's level stage saw (`merge_view` is a no-op on a full
  file's ledger, and on a run made before the `merge_scope` column). Before it
  did, an offline re-level of a nitrate campaign pool counted the out-of-scope
  readings (per-pair file counts up to 44, 19 at most in the batch, pairs read
  only out of scope, a few levels moved); through the view its file counts, pair
  set and raw fact columns equal the batch's tables on every shared pair. The
  relevel's calibration lend still reads a receiving file's full ledger (its
  centre is a mass-axis measurement, as in the batch's calpool).
- **The record**: `batch_summary.selection.targeted` — per pick its stage,
  targets, windows, peaks in them, rows searched, pass-7 certificates scored of
  found; `wall` = the measured per-file wall times (wall-clock, like
  `elapsed_s`).

**Cost floor.** A targeted run still pays for everything that reads the whole
file: pass 0 / pass 1, the isotope-envelope and clamp stages, cleanup, the
tiers, the per-file level and the time-series stage. On the Orbitrap campaign
picks that floor is ~37 s per file (pass 1 4 s, cleanup 4 s, time series
13.5 s, isotope / clamp ~5 s; targeted 40-84 s against 238-305 s full). On a
TOF pick (one nitrate-campaign residual pick, a check run) cleanup alone
is ~23 s (23.5 s targeted, 21.1 s full) of a 68 s targeted run (248 s full):
the TOF floor is ~60 s per pick, cleanup the largest part.

**Measured** (synthetic, offline, `tests/test_targeted.py`): on a 178-peak nitrate-profile spectrum (two
homologous series) with three targets the targeted run has 62 peaks in its windows (2,972 windows, most of them
the series neighbourhood) and reads every target line, its isotope lines and its [M+NO3]- partner exactly as
the full run; a target's 13C line and its 10 ppm neighbour, both outside every window, still set its isotope
score and separability.

**Measured on real data** (Orbitrap campaign batch, Ur+ profile; each target its own targeted run, compared
with the same file's full run on role, neutral, adduct, ion, tier, evidence level and isotope parent of the
target line and of every merge-scope row):

| pass that committed the target in the full run | targets | identical, target windows | identical, + series neighbourhood |
|---|---|---|---|
| 2 (series growth, `gka-series`) | 2 | 0 (both Assigned → Candidate) | 2 |
| 3 (organosulfur family; siloxane family) | 2 | 2 | 2 |
| 4 (deep series, `residual:series`) | 2 | 1 (re-read, another formula) | 2 |
| 5 (known-neutral completion) | 1 | 1 | 1 |
| 7 (multi-channel certificates) | 3 | 3 | 3 |
| all | 10 | 7 | **10** |

Earlier, on five residual picks (pass-1 targets), 10 of 10 target lines read the same. No target of the
pass-6 ladder or the siloxane ladder was tested: neither committed a row in these five files. The series
neighbourhood costs time: its windows land on real peaks by construction (homologous offsets), so the
targeted runs held 47-874 of 2,232-2,434 peaks in their windows (median ~456, against 8-209 with the target
windows alone) and took 61-130 s (median ~103 s; a 1 GB test job shared the CPU) against 52-70 s with the target
windows and 238-305 s for the full runs (per target run 0.2-0.55). A depth of 2 (`series_max_iter` − 1, enough for
pass 2 alone) on five of the targets took 62-88 s (0.6-0.8 of depth 3) but read the pass-4 deep-series target
Candidate: pass 4 grows from a pass-2 member, one step further. On the five earlier residual picks (1-3
targets each) the final code reads all 10 target lines as the full run, in 54-226 s (the three-target pick:
226 s against 305 s full).

**Cost on the final code** (targeted wall time over the same file's full run): on the Orbitrap campaign batch
the five real picks sum to **0.42** of their full runs (557.8 s against 1,330.4 s), per pick 0.23-0.74 -- the
more targets, the more of the file the windows hold (the three-target pick 0.74). On two TOF picks of a
nitrate campaign 0.42-0.51 (104-129 s against 251 s). The target windows alone cost 0.20 (Orbitrap) and 0.28
(TOF); the series neighbourhood's windows hold many more peaks (above). A targeted run needs at
most ~2.8 GB, so two jobs fit a 12 GB box: +205 picks ~6.4 h on one job / ~3.2 h on two (all full: 15.2 h /
7.6 h). The Orbitrap targeted runs were timed with a test job sharing the CPU.

---

## 4. Constants reference

All in `peaky/batch/sampling.py`; the CLI (`--k-min`, `--k-max`, `--min-gain`,
`--bright-sn`, `--residual`, `--residual-min-cps`, `--residual-k-max`)
mirrors them for `batch` and `pool`; `--episodes` / `--k-episode-max` /
`--episode-evidence` are `batch` and `pool` (`--episodes` on in `batch`, off in `pool`; `pool` adds `--k-episode-group-max`,
`--episode-scope` and `--episode-full-search`), the slice flags are `batch` only (`--residual-min-x-edge` / `--episode-min-x-edge`
were retired with the coverage rule and stop with what replaced them).

| constant | value | role |
| --- | --- | --- |
| `MIN_PREVALENCE` | 2 | a bin enters the universe if present in ≥ this many samples |
| `K_MIN` | 6 | picks taken before the marginal-gain stop applies; pad target |
| `MIN_GAIN` | 0.005 | stop when the next pick adds < this fraction of the universe |
| `K_MAX` | 30 | budget; hitting it while still gaining → `stop_reason='k_max'` + warning |
| `BATCH_TOL_PPM` | 6.0 | m/z gap-clustering tolerance for the bins — the one tolerance for every batch-level binning (selection, admission, the trace index); recorded as `selection.tol_ppm`. The merge's default and floor (`assign_batch.DEFAULT_TOL_PPM = BATCH_TOL_PPM`); a run with a time series merges at `traces.MassScale.merge_ppm`, sized from its measured scatter between 1× and 2× this |
| `RESIDUAL_DEFAULT` | True | the residual stage runs unless `--no-residual`; off reproduces the cover-only run exactly |
| `RESIDUAL_FRAC_OF_MAX` | 0.5 | a sample counts for a residual target only at ≥ this share of the target's maximum S/N (§3g) |
| `TARGETED_DEFAULT` | True | the extra picks (episode, residual, slice) run targeted (§3h; `--no-targeted` assigns them in full) |
| `targeted.TARGET_TOL_PPM` / `ISO_K_MAX` / `ISO_STEP_LO` / `ISO_STEP_HI` / `ISO_PAD_DA` | 6 / 4 / 0.99703 / 1.00628 / 0.002 | a target span's widening; the isotope bands k × [lo, hi] Da ± pad, both ways (§3h) |
| `targeted.SERIES_DEPTH` | None (= `cfg.series_max_iter`, 3) | unit steps of a target's series neighbourhood (§3h) |
| `RESIDUAL_K_MAX` | None | an optional safety cap on the residual stage's files (`--residual-k-max N`); a cap that leaves a coverable target out → `stop_reason='k_max'`, `rule.cap_bound`, reason `cap_bound` |
| `EDGE_Q` | 0.01 | the noise edge: the 1st percentile of a sample's heights (= `passes.noise_edge`) |
| `EPISODE_DEFAULT` | True | the batch's episode stage (`peaky batch`, `run_batch`, `assign_batch.run`) runs unless `--no-episodes`; off reproduces the run without it exactly |
| `EPISODE_POOL_DEFAULT` | False | the pooled episode stage (`peaky pool`, `run_pooled_batches`) runs only with `--episodes`; off (the default) is the pool without it exactly |
| `K_EPISODE_MAX` | None | an optional safety cap on the episode stage's files (`--k-episode-max N`); none by default (the coverage rule); a cap that leaves a wanted file out → `stop_reason='k_max'` + warning |
| `K_EPISODE_GROUP_MAX` | None | the pooled stage's cap on the files added per group (`peaky pool --k-episode-group-max N`); `K_EPISODE_MAX` is then the pool's total |
| `POOL_EPISODE_SCOPE` / `POOL_EPISODE_SCOPES` | 'group' / group, pool, both | where a pool's episodes are found (`--episode-scope`) |
| `EPISODE_MIN_N` / `EPISODE_MAX_N` / `EPISODE_MAX_FRAC` | 3 / 19 / 0.01 | an episodic bin is present in 3 ≤ n ≤ max(19, ⌊1 % of the samples⌋) samples |
| `EPISODE_MIN_LIFT` | 5.0 | its maximum ≥ this × its baseline (median over every sample of its height, or the sample's edge where absent) |
| `EPISODE_BRIGHT_SN` | 3.0 | an episodic unit is detected at its maximum at ≥ this S/N, and a neighbour's units at it (the 3σ detection limit; was 3× edge) — it qualifies at `BRIGHT_SN` (was `EPISODE_MIN_X_EDGE` 5× edge) |
| `EPISODE_NEIGHBOURS` / `EPISODE_NEIGHBOUR_FRAC` | 2 / 0.5 | neighbours per episode; a neighbour holds ≥ this share of the episode's units at S/N ≥ 3 |
| `EPISODE_GAP` | 1 | missing samples a run, and two touching runs, may have between them |
| `BRIGHT_SN` | 5.0 | a peak is bright at ≥ this S/N — the line scorer's S/N of that row (section 3d); the coverage rule's universe, the episode stage's qualifying bar and the residual floor (`--bright-sn`, §3g) |
| `RULE_CLASSES` / `REASONS` | single / episode / persistent; cap_bound, sidelobe, explained_by_stamp, below_min_cps, no_bright_spectrum_assignable, residual_stage_off, no_time_series | the coverage rule's classes and not-held reasons (§3g) |
| `STRAY_HWHM` | 1.5 | `tables/rule_units.csv` `stray_of`: a single within this many model HWHM of a persistent unit absent from its spectrum (the audit scorer's stray single; trusted width model only; §3g) |
| `local_scoring.SNR_BAND_MIN_SPEARMAN` | 0.65 | imported, not copied: a spectrum's server S/N is used when its median within-band Spearman against height reaches this (else the counting S/N) |
| `local_scoring.SNR_MIN_SPEARMAN` | 0.5 | the file-wide bar: recorded beside the verdict, decides nothing since the banded test |
| `local_scoring.SNR_BAND_TH` / `SNR_BAND_MIN_PEAKS` / `SNR_BAND_MIN_DECADES` / `SNR_MIN_BANDS` | 25 Th / 20 / 0.5 / 3 | the banded test: band width; a band enters with ≥ 20 peaks whose heights spread ≥ 0.5 decades (q90/q10); fewer than 3 bands: the batch verdict, else unjudged |
| `local_scoring.SNR_BATCH_MIN_FILES` | 3 | band-decided files the batch verdict needs (the median of their band rho, against 0.65) |
| `POISSON_MIN_MEDIAN_SN` | 1.0 | a counting-S/N spectrum whose median picked peak reads below this has heights that are not counts (flagged) |
| `timeseries.OBSERVABLE_MAX_FWHM` | 1.0 | no observable wider than this many FWHM (section 3e) |
| `timeseries.CLUMP_MAX_SHARE` / `CLUMP_MIN_PAIRS` | 0.02 / 2 | an observable holding two resolved picks of one spectrum in more of its spectra is cut into ions; a cut must separate ≥ 2 such pairs |
| `timeseries.CLUMP_MIN_SEP_HWHM` | 2.0 | two picks of one spectrum are two resolved ions only this many model HWHM apart (closer: one ion read twice); the clump split and the merge's cut |
| `timeseries.CLUMP_MIN_COOCCUR` / `CLUMP_VALLEY_FRAC` / `CLUMP_VALLEY_HWHM` / `CLUMP_VALLEY_MIN_MODE` | 0.5 / 1/3 / 0.1 / 10 | a cut is made only where it divides two ions: sides co-occurring ≥ 0.5 of independent presence, or a valley (≤ 1/3 of the densest ±0.1 HWHM window on either side, each ≥ 10 picks) |
| `WIDTH_R200_RANGE` | TOF 1,000–60,000; Orbitrap 5,000–2,000,000 | plausible R(200) of a width model per class (the guard) |
| `WIDTH_NN_Q` / `WIDTH_NN_SPECTRA` | 0.01 / 60 | the guard's spacing quantile and spectra; the bar is `tracefirst.SPACING_MIN_RATIO` (0.3 HWHM) |
| `WIDTH_HOLE_MAX` / `WIDTH_HOLE_MIN_PEAKS` / `WIDTH_HOLE_MIN_SHARE` | 0.125 / 50 / 0.05 | the resolution hole: at most 1 peak with its neighbour < 1 model HWHM away per 8 at 1–2 HWHM; read with ≥ 50 in the reference and ≥ 5 % of the peaks within 2 HWHM |
| `slices.SLICE_ABOVE_MIN` | 60.0 | a file longer than this many minutes is cut into time slices that join the coverage rule (`--slice-above`, 0 = off; §3f) |
| `slices.SLICE_MIN` | 30.0 | slice length in minutes (`--slice-min`, 0 = off) |
| `slices.SLICE_TAIL_MIN_FRAC` | 0.5 | a tail shorter than this share of a slice joins the last slice |
| `io_mascope.TIMESERIES_PAUSE_S` | 0.2 | seconds between two per-peak time-series requests, and between slice reads |
| `slices.SN_SAME_RTOL` | 1e-6 | a window S/N this close to the peak's file S/N is the file's (scaled), else the window's |
| `io_mascope.SLICE_LOCK_WAIT_S` | 7200 | seconds a second run waits for a sample's slice lock before `SliceCacheBusy` |

---

## 5. Metrics, defined

- **`bins_new`** — universe bins this pick covered for the first time (the
  marginal gain that ranked it).
- **`coverage`** — cumulative fraction of the universe covered after this pick;
  the last row's value is `achieved_coverage`.
- **`next_gain`** — the fraction the *rejected* next pick would have added
  (0 for `exhausted`).
- **`n_bins` / `n_bins_total` / `n_bins_gated`** — universe size, all bins, and
  the singletons the prevalence gate removed.
- **`tic`** — Σ peak heights per sample; only used to rank pads.
- **`n_uncovered` / `n_explained` / `n_below_floor` / `n_residual`** (residual
  stage) — the funnel: universe bins in no assigned file; of those, the ones the
  stamp explains; the ones never reaching the floor; the ones targeted.
- **`max_sn`** — a residual target's largest S/N (the line scorer's, §3d) over
  the batch (`residual_bins.csv`; was `max_x_edge`, its maximum over its edge).
- **held** (the coverage rule, §3g) — a unit is held when it is at S/N ≥
  `BRIGHT_SN` in an assigned spectrum (present there below it is not held).
- **`coverage_of_residual`** — the fraction of the residual universe the extra
  picks cover (at ≥ `frac_of_max` of each bin's maximum).

---

## 6. Outputs

| artifact | content |
| --- | --- |
| `select_cover_samples` | selected `sample_table` rows in pick order: `pick`, `role ∈ {cover, pad}`, `bins_new`, `coverage` (+ the group column); `.attrs['selection']` = the meta dict |
| `select_cover_sample_ids` | just the `sample_item_id`s (pick order) |
| `tables/selected_samples.csv` | the chosen subset written by `assign_batch.run` (the pool writes it from its own selection table, plus `selection_provenance.csv` at the run root) |
| `batch_summary.json['selection']` | `method, k, n_samples, n_bins, n_bins_total, n_bins_gated, min_prevalence, tol_ppm, unit, achieved_coverage, stop_reason, next_gain, k_min, k_max, min_gain[, coverage_by_group, picks_by_group]` — also copied into `run_manifest.json['output']['counts']` |
| `k_max_warning(meta)` / `describe(meta)` | the warning text / one-line log summary the callers print |
| `bright_rule` | the coverage rule's universe (`BrightRule`: `universe` with `unit`, `unit_mz`, `mz_lo`, `mz_hi`, `n_present`, `n_bright`, `max_sn`, `max_cps`, `sample_at_max`, `klass`, `single_spectrum`; `pairs`; `held(samples)`) (§3g) |
| `residual_universe` | the residual targets (`bin`, `bin_mz`, `prevalence`, `n_bright`, `max_cps`, `max_sn`, `sample_at_max`, `klass`, `single_spectrum`, `tier` ∈ clean / suspect, `sidelobe_of`, `n_pairs`, `ratio_cv`, `mz_lo`, `mz_hi`, `mz_lo_lim`, `mz_hi_lim`); `.attrs['residual']` = the funnel (`n_universe`, `n_held`, `n_uncovered`, `n_present_only`, `n_explained`, `n_below_floor`, `n_sidelobe`, `n_suspect`, `n_residual`, `by_class`) + floor, `.attrs['not_targeted']` = {unit → reason}, `.attrs['sidelobes']` = the dropped rows (records), `.attrs['edge_cps']` = the per-sample edge ({id → cps}) |
| `select_residual_cover` | the extra picks, same shape as `select_cover_samples` with `role = 'residual'`; `.attrs['selection']` = {method 'residual-cover', k, n_bins, min_sn, frac_of_max, k_max, achieved_coverage, stop_reason, next_gain, n_unassignable, n_left_by_cap, n_single_spectrum_only_picks}, `.attrs['covered_by']` = {unit → pick}, `.attrs['unassignable']`, `.attrs['left_by_cap']` |
| `batch_summary.json['selection']['rule']` / `tables/rule_not_held.csv` | the coverage rule's record and its not-held units (§3g) |
| `tables/rule_units.csv` | the coverage rule's whole universe: every bright unit with its holders, first stage, `targeted`, not-held reason and `stray_of` (§3g) |
| `batch_summary.json['selection']['slices']` | the long-file slicing: the knobs, files / slices planned and read, the per-file fetch record, or `skipped` and why (§3f) |
| `tables/residual_bins.csv` | the targeted bins + `covered_by` (written by `assign_batch.run` when the stage is on); on observables (§3e) + `observable`, the key `covered_by` is read on |
| `episode_universe` | the episodic units (`bin`, `bin_mz`, `n_present`, `max_cps`, `max_sn`, `lift`, `baseline_cps`, `peak_sample`, `run_start`, `run_end`, `episode`); `.attrs['episodes']` = the episodes (records, incl. `wanted` and `n_bright`), `.attrs['episode_meta']` = the funnel + thresholds, `.attrs['episodic_peaks']` / `.attrs['episodic_spans']` = per sample, the peak ids on an episodic unit / the m/z spans [lo, hi] of the episodic units present |
| `select_episode_samples` | the new files, same shape as `select_cover_samples` with `role = 'episode'` and `episode` (the episode it was taken for); `.attrs['selection']` = the stage's record (§3c), `.attrs['flag_files']` = every selected file an episode wanted |
| `tables/episodes.csv` / `batch_summary.json['selection']['episodes']` | §3c |
| `batch_summary.json['selection']['residual']` | `unit, n_bins_residual, n_universe, n_held, n_uncovered, n_present_only, n_explained, n_below_floor, n_sidelobe, n_suspect, by_class, floor{min_sn, min_cps, edge_median_cps, source}, frac_of_max, k, k_max, coverage_of_residual, stop_reason, next_gain, n_unassignable, n_left_by_cap, n_single_spectrum_only_picks, sample_ids, virtual_sample_ids` (`skipped` when there was no time series) |

---

## 7. Evidence (2026-09-12, real batch tables)

Rare (< 5 % prevalence) ions of a dedicated zone run's ledger that are present
in the samples selected from the pooled 5-zone table (5036 samples):

| selector | k | rare ions present |
| --- | --- | --- |
| 5 time-spaced + max-TIC (the former default) | 6 | 54 % |
| brightest arg-max, `k_max` 10 + 2 endpoints (the former `--select brightest`) | 12 | 91 % — and its 0.85 coverage target was never reached on any real batch; `k_max` always bound |
| presence cover with a 1000 cps floor | 12 | 64 % |
| **presence cover, no floor, prevalence ≥ 2, gain stop** | **15** | **94 %** (99 % of all ledger ions) |

Where the gain stop lands: 9–18 on 265–995-sample field-campaign batches, 11 on
a 66-sample zero-air batch, 11 on a 265-sample chamber day, 15 on the 5036-sample
pool (in 10 s), 18 on a 230-sample TOF batch, 10–30 on the six parallel Orbitrap
modes of one instrument. Selection is deterministic (identical picks on re-run).

---

## 8. Properties, invariants & gotchas

- **Selection is the recall story.** The merge keeps whatever any assigned sample
  contained and nothing else; assigning more, better-chosen samples is the only
  way to find more.
- **No absolute cps anywhere in selection.** The universe is prevalence-gated,
  not height-gated — the same code covers a TOF (edge 0.8 cps) and an Orbitrap
  mode with the reagent ion in range (edge 800 cps).
- **Selection has no height gate; ASSIGNMENT does.** Once the selected samples
  are assigned, the height-gated passes gate each one on a multiple of *its own*
  noise edge (`height_cutoff_x_edge`; 1.0 = the bottom 1 % of picked peaks). That
  multiple is a property of the **peak picker**: a picker that stops at the edge
  wants 1.0 (rare real ions sit at 1–3× it), while a picker that picks *into* the
  noise admits almost everything it found at 1.0 — on one 230-spectrum TOF batch
  1.0 merged 4346 ions, 3307 of them single-file, where 5.0 kept 57 % of the
  picked peaks and 74 % of the assigned ones, i.e. a tighter candidate list. By
  default (`"auto"`) a batch run **derives** the multiple from the batch's own
  peaks — the smallest grid multiple whose admitted peaks are at most 20 %
  transient, which keeps a picker that stops at the edge at exactly 1.0 and
  raises one that picks into the noise ([`ASSIGNMENT.md`](ASSIGNMENT.md)); a site
  pins a number for its own instrument via a `--reagent-config` profile's
  `height_cutoff_x_edge` ([`REAGENTS.md`](REAGENTS.md) §3a); no bundled profile
  sets one.
- **A time grid / max-TIC add nothing.** The clock is uncorrelated with the air,
  and the first greedy pick is already the sample carrying the most distinct
  bins. That count is the objective, never brightness — *richest* (§3.6) means
  total ion current and ranks the **pads** only.
- **`k_max` is a budget, not a target.** If it binds, coverage is incomplete and
  the run says so; raise it rather than trusting the ledger to be complete.
- **Few-samples shortcut.** `n == 0` → empty; `n ≤ K_MIN` → take all.
- **An empty universe selects nothing.** No m/z bins at all, or no peak with a
  positive height anywhere (so not even the `≥ 1` prevalence fallback finds a
  bin) → an empty selection with `k = 0` and `achieved_coverage = 0.0`, never a
  padded subset whose coverage is NaN.
- **Both tie-breaks are deterministic.** Equal-gain cover picks go to the
  lexicographically smallest `sample_item_id`; equal-TIC pads keep that same
  order (stable sort). Shuffling the input rows cannot change the result.
- **Pick order is assignment order.** `assign_batch.run` assigns the ids in the
  order returned (and `align()` has order-sensitive tie-breaks), so the CSV's
  `pick` column is also the merge order — the residual picks continue the
  numbering after the cover's.
- **A confirmed sidelobe never costs a file; a mere suspect never loses one to a
  clean bin.** The ratio-lock test is the same one the channel flagger trusts;
  the static rule alone only orders the greedy.
- **The residual stage cannot re-target what the ledger explains.** Its universe
  is read off the annotated time series *after* the cover's stamp, so an ion the
  ledger names anywhere — analyte, satellite, reagent line, artifact — is not a
  target, and the stage only ever adds files for bins no assigned file holds.
- **A residual file is a full assignment.** The targeted sample is assigned like
  any cover file (every peak, the same gate), so its background ions corroborate
  the cover's rows (`n_files` grows) while the ions only it holds carry
  `stage = 'residual'`.
- **`--no-residual` is today's run.** Off, nothing changes: no `stage` column,
  no `residual` block, no `residual_bins.csv`, byte-identical material outputs.
- **The pool isotopologue gate changes no selection (the stamp rule).** On a
  pooled Orbitrap run the merged-ledger isotopologue gate reads its areas from
  the pool's area store (`PEAKY_POOL_GATE_AREA`, default on; [MERGE.md](MERGE.md)
  §3 step 4c, [HALOGEN_CLUSTERS.md](HALOGEN_CLUSTERS.md) §6). When the store was
  used and the gate stripped rows, every `_merge()` whose output feeds a
  selection stage -- the cover, the residual and every evidence top-up round --
  stamps the **pre-strip** ledger (the gate-off ledger, the hold on low-file
  promotions applied to it as to any merge), and the top-up planner reads that
  merge (`merged_pre_gate`). After the last selection stage one post-strip
  stamp follows, each stripped line carried as an observed `iso_child` row of
  its parent; the levels, the records and every later reader use it. So the
  stamped rows and stamp content that `residual_universe` and every top-up
  round read are identical with the gate on and off, and the cover, episode,
  residual and top-up picks are too. The cost is one extra stamp.

---

## 9. Code map

| function | role |
| --- | --- |
| `sample_table` | batch table → one row/sample (id, time, name, tic, n_peaks) |
| `unit_ids` / `timeseries.observable_ids` / `timeseries.observable_gap_ppm` / `timeseries.observable_fwhm` | OBSERVABLES: the selection's unit (observables, no wider than one FWHM, with a width model; else the 6 ppm bins exactly), the gap and the FWHM at m/z |
| `brightness` | BRIGHTNESS: the line scorer's S/N per row (per spectrum: the server value or the counting S/N; the edge multiple without any S/N); + the record |
| `edge_multiple` | height over the sample's noise edge |
| `width_model_check` | the width-model guard: is a model plausible enough to group the universe by? |
| `in_unit_spans` | unit membership: is an m/z on one of the units with these batch spans? |
| `is_per_peak` | does the table carry `mz` + `height` per row (what the cover needs)? |
| `select_cover_samples` | THE RULE: greedy presence set-cover with the marginal-gain stop (+ per-group coverage) |
| `select_cover_sample_ids` | id-list convenience wrapper |
| `residual_universe` | THE RESIDUAL STAGE, part 1: the universe bins in no assigned file, unexplained by the stamp, bright somewhere |
| `select_residual_cover` | THE RESIDUAL STAGE, part 2: greedy cover of those bins by the samples in which each stands at ≥ 50 % of its maximum |
| `describe_residual` | the one-line log summary of the funnel + the residual cover |
| `episode_universe` | THE EPISODE STAGE, part 1: the episodic bins and the episodes they form |
| `select_episode_samples` | THE EPISODE STAGE, part 2: the coverage rule -- every qualifying bin's peak spectrum, its episode's peak sample + neighbours; no budget, an optional cap |
| `episode_row_flags` | THE EPISODE STAGE, part 3: the per-file ledger's `episode` column |
| `episodes_table` / `episode_budget_warning` / `describe_episodes` | tables/episodes.csv, the cap warning, the log line |
| `timeseries.bin_ids` (reused, at `BATCH_TOL_PPM`) | the row-aligned bin rule `build_matrix` pivots on, read off the long table |
| `k_max_warning` / `describe` | the warning text / log line for a selection meta dict |
| `timeseries.build_matrix` (reused, at `BATCH_TOL_PPM`) | the samples × m/z-bin matrix the cover bins on |
| `slices.plan_slices` / `slice_edges` / `virtual_id` / `parse_virtual_id` | §3f: which samples are cut, the slice edges, the virtual sample ids |
| `slices.slice_sn` / `sn_sources` / `slice_rows` | §3f: a slice's S/N from the file's, each row's S/N path, a slice's batch-table rows |
| `slices.config_record` | §3f: the manifest's `extra.slicing` record |
| `io_mascope.timeseries_status` / `ensure_peak_timeseries` / `excluded_peak_count` | §3f: peaks without a time series, computing them (SDK, else per peak with a ledger), the server's exclusion count |
| `io_mascope.fetch_window_peaks` / `fetch_slice_peaks` | §3f: one cached time-ranged read; every slice of a plan as a batch-like peak table |
| `io_mascope.peak_list_fingerprint` / `sample_cache_lock` | §3f: the slice caches' key (the server's peak list); one run per sample |
