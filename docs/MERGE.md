# Peaky — Merge (cross-sample alignment + m/z jitter)

This document explains **how per-sample assignments become one merged peak list**
— the offset-aware m/z alignment, the consensus-row selection, and the file-to-file
**jitter** accounting. It is a module deep-dive companion to
[`ARCHITECTURE.md`](ARCHITECTURE.md) (the whole pipeline, the *Whole batch* flow),
[`SAMPLING.md`](SAMPLING.md) (which picks the files merged here), and
[`ASSIGNMENT.md`](ASSIGNMENT.md) (what each per-file ledger contains).

**Code:** `peaky/batch/assign_batch.py`. `align()` / `merge_union()` /
`jitter_report()` are **pure** (offline-tested); `run()` does the network
assignment loop and writes the run artifacts.

> Keep this in sync with the code. Every threshold below is a named constant or a
> literal in `assign_batch.py`; if you change one there, change it here.

---

## 1. What this stage does

`match_compounds` is per-sample — a synthetic union spectrum can't be scored — so
the batch path assigns each cover-selected file **separately** and then **combines
the real per-file ledgers by m/z**. The combine is **offset-aware**: each file
carries a median mass offset, alignment happens on offset-corrected m/z so a
genuine same-peak isn't split by per-file calibration drift, and the report
separates the *raw* mass spread from the *calibration-removed* (residual) spread —
that residual is the genuine peak-position noise the maintainer wanted to
investigate.

```
selected sample_ids (SAMPLING.md)
   │  for each: assign.run → per-file ledger (kept on disk) + estimate_offset
   ▼
 per_file = {sid → M0 rows [mz, neutral_formula, adduct, tier, ion_score]}
   │  align(offsets): _mz_adj = mz·(1 − offset_ppm/1e6)
   ▼  single-linkage gap-cluster _mz_adj at tol_ppm (6)
 one row per m/z cluster:
   consensus mz = mean(raw mz);  the files VOTE in two stages:
     which ION  -- the best per-file VOTE CLASS wins (neutral backed >
                   formula confirmed > unconfirmed; not the evidence level),
                   then most files (Assigned-file count, ion_score
                   break ties); a known species is decided after the vote
     which LABEL of it -- the reading Assigned, its nitrogen count not left
                   open, in the most files (a same-ion label split is the
                   reagent-N isobar: a file that could not fix it is undecided)
   the merged tier = the best per-file tier of the winning ion (any label)
   n_files, n_files_ion, n_files_winner, alternatives, tier_reason, srcs,
   ion_agree, formula_agree, mz_jitter_ppm_raw, mz_jitter_ppm_caldj
   │  reagent-water ladder (batch/reagent_water.py): rungs core.(H2O)n measured on
   │   the batch TS; a merged row on a passing rung leaves, the rung is stamped
   │  (positive urea, ONCE on the merged ledger: relabel_reagent_n_adducts, then
   │   prefer_amine_over_ammonium -- each writes what it did to tier_reason; a
   │   re-read changes the label, never the tier)
   ▼
 trace reconciliation (TIMESERIES.md §9): each row's anchor re-centred on its
 own trace (mz_trace), competing labels on one trace collapsed (trace_role),
 the stamp window sized to the batch's per-ion scatter
   │  (Orbitrap-class, areas in the TS) the isotopologue gate: a merged row on
   │   another merged ion's isotope line at its expected ratio leaves (step 4c)
   ▼
 merged_ledger.csv  +  jitter.csv  +  batch_summary.json  →  _batch_ts.parquet stamp
   ▼  rule K (label_twins.csv; labelled nitrate, Orbitrap-class): a reading on a
   │   14N line that is the 13C shadow of the ion above it is Candidate (step 6c)
   │  batch isotope checks (iso_checks.csv); (Orbitrap-class) a REQ veto on an
   │   element-signature line removes the reading, the series is re-stamped (step 6a)
   │  the isotopologue gate's lines recorded: per-file ledgers rewritten (the
   │   parent's iso_child, else unexplained), the parent rows' isotopologue_lines
   ▼  (TOF-class only) the ion-M+2 gates: a REQ-refuted winner and an 81Br doublet
      partner are Candidate, no re-vote (step 6b)
```

---

## 2. Inputs

- `per_file` — `{src → DataFrame}` of each file's **M0 (assigned-compound) rows**
  in the `_M0_COLS` schema (`mz`, `neutral_formula`, `adduct`, `tier`,
  `ion_score`, the admission / ion-only / resolvability provenance, and the
  reading's `vote_class` — computed in the parent from the file's own facts,
  read by the vote), extracted by `_m0`, which adds the vote's private
  `vote_tier` from the file's tier and `tier_reason` (step 4).
- `offsets` — `{src → median ppm}` from `io_mascope.estimate_offset`
  ([`DATA_IO.md`](DATA_IO.md)); missing → treated as 0.

---

## 3. The transformation, stage by stage

1. **Assign each selected file** (`run`). Loop the selected `sample_ids` (the
   cover's picks, then the episode stage's, [`SAMPLING.md`](SAMPLING.md) §3c),
   `A.run(sid, …)` each, write `per_file/<sid>_ledger.csv`, keep the M0 rows, and
   record the file's `estimate_offset`. When the batch has an episode file, every
   per-file ledger is written with an `episode` column (True on an episode file's
   rows on an episodic bin, `sampling.episode_row_flags`). The vote carries it to
   the merged row (`episode`, any of the bin's files' rows flagged -> flagged;
   `_M0_COLS`) and step 6g reads it; a batch without an episode file has neither
   column. The reagent's analyte channels are forced
   at batch level (`assign_kw.setdefault("adducts", prof.adducts)`) so a per-sample
   match gap can't flip polarity.

   **1a. The batch-pooled tier calibration** (`assignment/calpool.py`). Before a
   stage's files are folded in, every file whose own core could not calibrate the
   tier engine (fewer than `tiers.CAL_MIN_N` = 20 isotope-backed core rows: stats
   `degeneracy_cal` null -- a small scan window) is lent the batch's pooled core.
   The pool is decided ONCE, the first time a stage returns such a file, from
   every per-file ledger assigned so far: the rows the file core takes
   (`tiers.core_point`) with a carbon-bearing neutral and no reagent identity
   (and, for a reagent with a cluster library -- halide, urea, ammonium, NO+ --
   no line within 12 ppm of a library ion; a nitrate set has no library, so C >=
   1 and the identity test are its reagent exclusions); one row per distinct ion
   (the tallest); an ion only where it is isotope-backed in >= 2 files. It
   calibrates when it holds >= 15 distinct ions spanning >= 0.25 of the committed
   m/z range ((mu, sigma) as the file core's: median, scaled MAD, the 0.15-ppm
   floor; no mass trend). A TOF-class batch is not pooled (a TOF file's own
   calibration fits a mass trend; the constant model is untested there). Such a
   file is lent a width about its OWN centre (`calpool.lent_calibration`: the
   median ppm error of the rows its tier stage made Assigned, when it has >= 15,
   else the batch's centre): the files of one batch sit a few tenths of a ppm
   apart, as much as the pooled sigma, and a window centred on the pool would
   push a shifted file's correct rows past the z-tail. The width is the RUN sigma
   (the median of the per-file sigmas, the centre fallback their median mu) when
   any file of the batch calibrated alone -- the width the evidence levels already
   lend such a file; the pooled sigma also carries the spread between the files
   its ions came from -- and the pooled sigma (and mu) when none did. It is then
   re-tiered without a re-run (`calpool.apply_pool`): the degeneracy audit
   and the tier stage again on the ledger as its degeneracy stage found it (the
   batch's per-file run keeps that copy, `assign.run(keep_pool_inputs=True)`,
   and the batch drops it right after the pooled step, before the fold; once the
   batch's pool is known to lend nothing, later files keep none; a single-sample
   run keeps none), the verdicts carried onto every
   finished row a later stage did not rewrite (a row a later stage only demoted
   takes the calibrated words and keeps its tier), the O >= 11 below-assignability
   flag and the oxygen-monster demote, and its own evidence level, all in the
   lent window. Its stats read `tier_calibration: pooled`, its lent window as
   `degeneracy_cal`, which the pooled levels take as its window (§3, the level
   stage), and its NOx-skeleton cap record as the re-run tier stage left it. Not
   re-run: the off-calibration re-arbitration (a winner choice) and
   the pass engine's scoring (a Low / Suspect confidence stays); a row a
   post-tier re-read rewrote keeps its tier. The re-tiered ledger is what the
   merge vote reads (step 4): the degeneracy stamps and the O >= 11 flag move a
   pooled file's vote classes, so a pooled file can change which reading wins a
   line. A pool that falls short leaves the files uncalibrated (`none`): the log
   says so as a WARNING, `tier_calibration.pool.reason` says why, and so does the
   `levels_not_assessed_reason` when no file of the batch was levelled.
   `batch_summary['tier_calibration']` records the batch's weakest source in one
   word (`source`: `none` when any file stayed uncalibrated, else `pooled` when
   any was lent the pool, else `per_file`), the files per source and the pool;
   each merged row's `tier_calibration` is that of the row that donated its
   tier. The trace-first sample is not pooled (one averaged file); a pool is
   decided once, from the ledgers of the first stage that returns an
   uncalibrated file (and the stages before it).

   **1b. The calibration file** (`--tier-calibration CAL.JSON`,
   `assignment/calfile.py`). Only when the batch's pool lends nothing (it fell
   short, or the batch is TOF-class), a file still uncalibrated is lent the
   window of a calibration json -- a core pooled over finished runs by `peaky
   calibration pool` -- exactly as step 1a lends the pool's (`calpool.apply_pool`
   about the file's own centre; the json's width is the run sigma of its runs'
   files that calibrated alone, else its pooled sigma). A file that calibrates
   alone, and every file of a batch whose pool calibrates, is untouched: its
   tables are byte-identical to a run without the flag. The batch reads the json
   once (`calfile.choose`) against its own reagent profile, polarity, instrument
   class, scan range and days (read off the batch series: the median lowest peak
   m/z, the highest peak m/z, the UTC dates): `campaign` when reagent, polarity
   and scan range match; `lent` when the reagent and polarity match and the scan
   range does not, or -- only with `--tier-calibration-lent` -- when the reagent
   differs on the same polarity and instrument class over overlapping days (within
   one day). A lent window then passes a mass-accuracy transfer check
   (`calfile.transfer`): the batch's own unfloored core scatter (the campaign-rule
   core rows of its uncalibrated files about each file's own centre, >= 40 rows of
   >= 8 distinct ions in >= 2 files, `calfile.receiving_scatter`) must be at most
   1.5x the lending files' median unfloored scatter (`width.per_file_raw_sigma`,
   stored in the json; the floored per-file sigmas sit on the 0.15-ppm floor and
   cannot tell modes apart). A more precise receiver passes. The receiving side
   excludes what the lender side excludes (reagent identity and library lines, the
   alias-series hold, a 13C-shadow line of the run's label-twin table -- offline
   only: a batch decides its lending before its label-twin table exists). The check
   asks whether the lender's mass accuracy transfers to this batch; it is no
   control of over-grading, which does not move with the window's width. A
   campaign json -- one method's, the batch's own mode -- is not checked; a json
   pooled over mixed scan ranges (`scan_mixed`, `--allow-mixed`) is never read as
   `campaign`, only as `lent`, and is checked. A campaign or lent window's
   mass-error (z-tail) test floors its sigma at 0.03 mDa (`masscal.sigma_at`), as a
   fitted trend's is: the file ran no mass-error test of its own; the z-tail reason
   quotes the floored sigma where the floor bound. A polarity, class, reagent or transfer check that refuses leaves the
   files `none`; the log says why as a WARNING and `levels_calibration.file.reason`
   records it, and when the batch levelled nothing `levels_not_assessed_reason`
   adds it too. `--tier-calibration-force` (an explicit, recorded override; `peaky
   batch`, `peaky pool`, `peaky relevel`) lends a json of the batch's OWN reagent,
   polarity and instrument class at another scan range (or pooled over mixed scan
   ranges) even when the transfer check refuses it: `levels_calibration.file` then
   reads `read_as: lent` with `forced: true`, its `transfer` record keeps the
   check's numbers beside `overridden: true`, `overridden_by`, `verdict` (the
   refusal's text), `failed` (the conditions it failed: `lender_scatter`,
   `measurable`, `rows`, `ions`, `files`, `ratio`), `ratio_measured` and
   `content_check`, and `flatness` holds a per-m/z-bin reading of the receiving
   files' Assigned M0 rows about their own centres (`calfile.flatness`). When no
   file needs the json the force is not applied and the record reads as without the
   flag apart from `force_flag`.

   *The flatness reading* (forced path only; logged and recorded, it moves no
   level). Per bin of >= 30 rows: the median deviation (a WARNING beyond the lent
   sigma, naming the bin, median and n), the robust scatter (MAD x 1.4826) and the
   fraction outside +-3 sigma (`bin_scatter`); a SCATTER WARNING when the scatter
   exceeds the transfer check's ratio (1.5) times the lent sigma (`scatter_warnings`:
   rows wider than the lent window, which a median cannot see). `not_read` lists
   the lent files it did not read (fewer than the centring minimum of Assigned M0
   rows) with their row counts: the lend centres them on the json's mu, and nothing
   checks them. Its limits: it is a pooled reading, blind to a defect of some files
   only (a step in half the files is diluted) and to a step under about 2 sigma. On
   the batch path the transfer check and the flatness see the cover files only (the
   files that need the json when the batch decides, once); `peaky relevel` sees
   every uncalibrated file, so the two can read differently.

   *The content guard* (forced path only; it never runs without the flag). The force
   overrides the precision test only, never the json's identity: a forced lend first
   checks the json's own core against its header (`calfile.content_failures`):
   (a) every core ion's charge sign is the json's polarity; (b) every core adduct is
   one its reagent profile forms -- its channels, declared side and ion-only
   channels, and the unlabelled twin of a labelled channel; (d) every core row's ion
   is its neutral combined with its adduct, in elements and charge (peaky's adduct
   grammar, `tiers._ion_counts`, a built-in form's `chemistry.ADDUCT_GROUPS` first);
   (e) under an isotope-labelled reagent at least one core row sits on a labelled
   channel (the unlabelled twins stay allowed). Any failure refuses the forced lend
   with the reason. So a json of another reagent whose header was rewritten is
   refused, and so is one whose core ions' signs and adducts were rewritten too, an
   unlabelled-reagent core relabelled as the labelled reagent and a
   deprotonation-only core under a labelled reagent. A genuine labelled-reagent json
   from a low scan range whose core holds no labelled row is refused by (e) as well:
   its content cannot be told from a relabelled one. `content_check` records the
   verdict, the checks failed, `n_core`, `n_formula_consistent`, `n_labelled` and
   `labelled_fraction` (None for an unlabelled reagent), and (c) `receiver_overlap`:
   the json's core (neutral, adduct) rows found among the receiving files' Assigned
   readings, out of the core size (on the batch path, the cover files') -- recorded
   only, never a gate.

   Everything else is as without the flag: a campaign json, a file that calibrates
   alone or on the batch's pool, a polarity / class / reagent mismatch and an
   unusable json; a json of another reagent (`--tier-calibration-lent`) is never
   forced, and its refusal says so. `run_manifest.json` records `force_flag: true`
   under `input.tier_calibration` and in the fingerprinted `config.tier_calibration`
   (and under `relevel` for a re-levelled dir); without the flag neither key exists. `peaky calibration pool` refuses runs whose scan ranges differ
   unless `--allow-mixed` (the json then records their union, `scan_mixed`). The files' stats read
   `tier_calibration: campaign | lent` and their lent window as `degeneracy_cal`;
   `batch_summary['levels_calibration']` records the batch's weakest file source
   in one word (`per_file` / `pooled` / `campaign` / `lent` / `none`), the files
   per source and the json (sha256, path, its source runs and width, how it was
   read and why not, the files lent to); `run_manifest.json` records the json's
   sha256 under `input.tier_calibration` and its descriptor in the fingerprinted
   `config`. `peaky relevel <run dir> --tier-calibration CAL.JSON --out DIR` makes
   the same choice offline on a finished run and re-levels it (levels only: a
   finished run keeps no tier-time ledger, so nothing is re-tiered -- no z-tail,
   no degeneracy cap and no isotope-contradiction guard, which a batch runs on a
   lent file in `calpool.apply_pool`; the tiers of a re-levelled dir are the source
   run's, never a batch's with that json). The new dir's
   `run_manifest.json` is the run's own with the json's sha256 under
   `input.tier_calibration`, the counts read off the merged ledger (`merged_M0`,
   `merged_tiers`, `merged_claims`) re-counted, `output.merged_ledger_sha1` refreshed (the merged
   ledger's level columns are re-stamped, every other byte is the run's) and a
   `relevel` record (the source dir, the sha1 of its manifest and merged ledger,
   whether the ledger changed, the json's sha256, `tier_stage: "not re-run"`, the
   re-levelling code).
   A relevel that does not re-attach the run's partner (a `--corroborate` run dir
   its levels read: `calfile.recorded_partner`) says so: one stderr warning naming
   the partner and what is not applied, the note in `evidence_levels.same_air` and
   `relevel.partner` (`re_attached: false`), and the run's `cross_source`,
   `partners` and `same_air` moved under `evidence_levels.partner_record_of_run`
   (`n_corroborate` and `cross_set_strict`, which describe the merge vote, stay).
   A run without a partner relevels exactly as before.
   A relevelled dir holds the run's top-level files only (no `per_file/`, no
   series): it is no run dir to relevel again, and a later reader takes its record
   (`partner_record_of_run` included), not its levels.
   A relevel re-attaches the run's partner as the batch attached it: the
   `--corroborate` sources the run recorded (`evidence_levels.cross_source`, else
   `replay/run_args.json`; names matched on the run dir each source resolves to)
   rebuilt by `assign_batch._corroborate_partners` on the whole list in the run's
   order, the levels handed the other-source partners, the TOF same-air partner and
   the run's `tables/tof_axis.csv` (and no other table of the run dir: the batch's
   levels never looked there); the rebuilt same-air record (`partner`, `reagent`, the
   registration's `n_anchors`, `n_used`, `last_before`, `last_after`, `anchors`) and
   partner counts are compared with the run's and any difference is logged, warned
   on stderr and recorded (`relevel.partner.mismatch`). `cross_source` stays the
   list the run's merge vote read, and the run's same-air record is kept as
   `same_air.run_record`. A recorded partner that is absent, or a dir that holds no
   run, refuses the relevel (a ledger CSV is the vote's and never refuses);
   `--partner RUN_DIR` names where it has moved (recorded under
   `evidence_levels.partner_sources`; on a run whose levels read no partner it warns
   that it adds one), and `--without-partner` relevels without it, with the record
   above.

2. **Offset-correct for alignment** (`align`). For each file,
   `_mz_adj = mz · (1 − offset_ppm/1e6)`. This is used **only** to cluster; the
   reported masses stay raw.

3. **Gap-cluster** (`_cluster_mz`). Sort by `_mz_adj`; consecutive-gap
   single-linkage: `gaps = diff(mz)/mz · 1e6`, `cluster_id = cumsum(gaps >
   tol_ppm)`. One cluster ≈ one physical peak across files. **The window is the
   batch's measured merge window**, `traces.MassScale.merge_ppm`: `run` measures
   ONE mass scale before its first merge (`traces.measure_mass_scale` — the
   per-file anchors, offset-corrected, walked onto their trace by mean shift, one
   centre per trace, the third quartile of the per-trace scatter σ; the stamp's
   own estimator, measured once for both) and sizes the window as
   `max(tol, min(2·tol, 2.5·√2·σ))` with `tol` = `DEFAULT_TOL_PPM` (6.0 =
   `sampling.BATCH_TOL_PPM`, the tolerance the selector binned on — see
   [`SAMPLING.md`](SAMPLING.md)). The gap between two anchors is the difference
   of two draws, √2 wider than one draw about a centre, hence √2 × the stamp's
   2.5 σ. Floored at the binning tolerance and capped at twice it: a run with no
   time series (nothing to measure) clusters at the flat 6 ppm exactly; an
   Orbitrap (σ 0.2–0.3 ppm) sits on the floor and clusters at 6 ppm (measured on
   two Orbitrap channels: the merge is inert from 3 to 9.5 ppm — no 6 ppm cluster
   holds two picked peaks of one file, and a tighter window only cuts one ion's
   per-file cloud in two); a TOF (σ 3.7 ppm) clusters at 12 ppm (measured on a
   28-file batch: at 6 ppm the merge minted two rows for one ion 135 times —
   adjacent merged rows closer than the stamping window, 125 of them collapsed by
   the trace stage afterwards, and the vote in each split row never saw its rival;
   at 12 ppm none is left, and no cluster holds two picked peaks of one file —
   that starts at 15 ppm). `batch_summary['mass_scale']` records σ, the trace
   count and both windows; the log line is `[scale] …`. A pure `align()` caller
   passes the window it means (`tol_ppm`, default `DEFAULT_TOL_PPM`).

4. **The vote** (`_vote`), in two stages. A *reading* is a
   `(neutral_formula, adduct)` pair; its *ion* is the element composition of
   neutral + adduct (`_ion_key`, the tier engine's `_ion_counts`), so
   `C13H14O4 [M+NH4]+` and `C13H17NO4 [M+H]+` are one ion, `C13H18NO4+`.
   - **Which ion** sits at the m/z is what files can genuinely disagree on, and
     the **vote class, then the count**, decides it. Each ion takes the best
     **vote class** of its per-file readings (the `vote_class` column, computed
     in the parent by `evidence.vote_classes` over the file's facts, the
     `--corroborate` cross set and the batch's width model; [`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md) §13):
     **2 = neutral backed** — the formula confirmed and the neutral backed by
     two axes (one outside the channel), a curated identity or class, the acid
     branch, or the `--corroborate` source pinning the neutral on its own
     evidence (this reading itself at whatever strength); **1 = formula
     confirmed** — the formula or the ion pinned, the neutral not; **0 =
     unconfirmed** — exact mass alone or an assignment that argues with
     itself, or no class at all (a pure `align()` caller without the column:
     every reading is 0 and the vote is the pure count). An **aromatic-heteroatom**
     neutral at the dimer mass (`plausibility.aromatic_heteroatom`: C ≥ 20,
     DBE/C ≥ 0.5, N/S/P in the neutral) is class 0 whatever its file said: on a
     labelled-nitrate channel its `[M-H]-` sits sub-ppm on an oxygenated dimer's
     `[M+^NO3]-` (C8 S = H ^N O7, 0.27 mDa) and its isotope "confirmation" is no
     evidence over that reading (2026 chamber campaign: C28H30O7S `[M-H]-` was C20H30O11
     `[M+^NO3]-` by MS2). A series step the
     file's tier stage did not count -- on a 15N-nitrate run, a row whose
     C8S / C2F3 count has an untested 15N alias that takes the same steps
     (`fluorine.series_alias_holds`) -- confirms nothing here either. On a
     **TOF-class** width model the class reads only what a TOF resolves: 2 a
     curated identity or the `--corroborate` source, 1 an in-band ³⁷Cl / ⁸¹Br
     line, 0 a ¹³C / ³⁴S line, a ladder anchor, a second channel or the acid
     branch found in one file ([`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md) §13). On a
     **TOF-class batch** (`iso_checks.batch_class`) the ion's class 1 is also a fact
     about the peak, not one reading (`_tof_line_classes`): an ion's own heavy line
     counts only when **replicated** in ≥ 2 files of the cluster (1 in a 1- or 2-file
     cluster, `TOF_LINE_MIN_FILES`; the floor is max(1, min(2, n − 1)), a deliberate
     departure from a literal min(2, n) that would demand the line in both files of a
     2-file cluster and so hand a one-file-lined pair to ion_score), and the **reagent halogen's line** (⁸¹Br of a
     bromide reagent) does not separate two readings that both carry the reagent
     halogen: the files where any reagent-carrying reading saw it are pooled, and a
     replicated pool credits every reagent-carrying ion of the cluster class 1 (an
     unreplicated one, none). A halogen in the neutral only (a Cl2 `[M-H]-`) is
     credited by its own replicated line alone, and the pool never lifts an
     aromatic-heteroatom dimer-mass reading the vote holds at class 0. Class 2 is
     unchanged, and an Orbitrap or unknown-class batch reads the per-reading class as
     before (`_vote_class_rules`, the batch's resolved class). Measured on two
     field TOF batches re-voted offline: a Cl2 `[M-H]-` lined in 1 of 27 files no
     longer outranks a 14-file `[M+NO3]-`, a 4-file Si `[M+Br]-` lined in one file no
     longer outranks a 7-file `[M+Br]-`; no truth line lost. Pooling is needed with
     replication: replication alone hands a 9-file `[M+Br]-` lined in one file to a
     6-file `[M+Br]-` lined in five. **The vote class is
     not the evidence level and not the claim.** It is the decision peaky used
     before the evidence scale, kept private to the vote so that the scale —
     a reader's grade of the committed formula — never moves a reading; the
     vote reads `vote_class`, never `evidence_level` or `claim`, and the class
     is never printed as a level. The ion of the best class wins whatever the
     file count; among ions of one class the ion carried by the most **files**
     wins, then the number of files carrying it at **Assigned** tier
     (`TIER_RANK = {Assigned:2, Candidate:1}`, else 0), then the best
     `ion_score`, and last the ion's own text — so a full tie resolves
     identically whatever order the files arrived in (serial and parallel runs
     stay byte-identical). When the class decided against an ion carried by at
     least as many files, the row says so, naming the class: `evidence
     outranks the count: kept C9H16O6 [M+NO3]- (neutral backed in 2 of 12
     files) over the 9-file C14H21N [M+Br]- (unconfirmed)`. The count-first
     order (files, tier, score) is the
     one `collapse_trace_labels` applies to competing labels on one trace.
     Nothing is exempt from the count. A **known-species** identity used to be
     (the "curated exemption": an ion carrying a pass-0 or reference-list label
     ranked first once that label had reached Assigned somewhere); it is now
     decided once for the batch, by pooled evidence, after the vote — step 4b.
   - **Which label** of the winning ion is decided by corroboration, not by count:
     on a same-ion pair only a discriminating channel in that file (an N-free
     sibling, the joint NH4+urea pair, a series anchor) fixes the nitrogen count,
     and a file without one had nothing to decide with, so counting it would be
     counting silence. The tier answers "is the ion right?" and both labels are
     one ion, so the tier engine no longer caps an undecided file's reading
     (it is Assigned on its ion's evidence) and says instead that its split is
     open (`tiers.REAGENT_N_OPEN_MARK` in its `tier_reason`). The vote ranks by
     its own tier, **`vote_tier`** (`_m0`, never written): the reading's tier,
     but Candidate where the file left the split open. The label Assigned with
     its nitrogen count not left open in the most files wins (a discriminating
     channel fixed it there, or the file stored no same-ion alias); file count
     and score break ties. When that overrides a bigger count the row says so:
     `same ion C13H18NO4+ read two ways: kept C13H14O4 [M+NH4]+ (Assigned,
     nitrogen count not left open, in 5 of its 5 files) over the 6-file
     C13H17NO4 [M+H]+ (Assigned, nitrogen count not left open, in 0)` --
     `Assigned in` where no file of the winning ion left a split open. Frames
     without `vote_tier` (a pure `align()` caller) vote on the tier, as before.

   The winning reading's best per-file row (`vote_tier`, then `ion_score`, then
   `src`) supplies the merged `neutral_formula` / `adduct` / `ion_score` /
   `admitted_by` / `occurrence` / `resolvability` / `sep_hwhm` (the winner
   file's peak separability, when the run had a width model) / `ts_disposition` /
   `ts_cv_norm` (the winner file's time-series label, when the run had a time series:
   flatness labels a row and never tiers it, so the label has to survive the merge).
   The merged **`tier`** is the best per-file tier of the winning ION, whichever
   of its labels a file read it with (the best row's own, unless `vote_tier` set
   a file's reagent-N reading back or a file Assigned the ion under the label the
   vote did not keep): the tier answers "is the ion right?".
   The merged **`mz` is the mean of the cluster's
   raw m/z**. Also recorded: `n_files` (distinct srcs), `n_files_ion` (files
   carrying the winning ion), `n_files_winner` (files carrying the winning
   reading), `alternatives` (every losing reading, best first, e.g.
   `C15H25N [M+H]+ x1 Candidate 0.97`; empty when unanimous), `srcs`,
   `ion_agree` (one ion in the cluster), `formula_agree` (`≤ 1` distinct
   neutral), and the two jitter spreads (§5).

   *The nitrate acid cluster.* A file whose acid-cluster gate opened on a
   TOF-class run reads an anchor's +HNO₃ partner as Y `[M+HNO3+NO3]-`; a file
   whose gate stayed closed may read the same ion as the organonitrate
   (Y + HNO₃) `[M+NO3]-` ([REAGENTS.md](REAGENTS.md) §3b). Both are one ion
   (`_ion_key`), so they meet in one cluster and the label stage above decides
   the printed reading like any other same-ion split -- no precedence rule of its
   own; the other reading stays in `alternatives`. Where any file read the
   winning ion as a cluster the row carries **`n_files_cluster`** (those files);
   the column exists only on a batch where some file did, so a batch whose
   channel never acted (an Orbitrap or closed run) writes the merged ledger it
   wrote before. `batch_summary['acid_clusters']` counts the merged cluster rows
   (`merged_rows`) and the rows a file read as a cluster but the vote printed
   otherwise (`merged_kept_other_reading`).

   *Why a vote.* The previous rule ranked the Assigned-file count first, so one
   file's Assigned reading outvoted many files' Candidate reading of a different
   ion: on a 15-file uronium run, 12 of 73 split clusters were decided by a
   minority, and nothing on the merged row said so. *Why two stages.* Of those 73
   split clusters 43 were two labels of one ion and 30 were different ions; in 16
   of the 43 a pure count would hand the ion to a label nobody had corroborated
   over one some file had. *Why no exemption.* On the same run the D7
   cyclosiloxane urea adduct at m/z 579.171 and tricresyl phosphate at 429.157,
   each locked in one file by the known-species list (mass + own-twin gate),
   faced an O14 / N4O10 grid formula the per-file engine itself flags as
   implausible (Candidate in every file); sulfolane at 181.065, from the same
   list in one file, met fluorenone `C13H8O [M+H]+` Assigned in nine. A rank
   exemption got the first two right and the third right by the count alone;
   step 4b gets all three right by the evidence the other files hold — they
   could not test the siloxane's twin or the phosphate's second channel (that
   is silence), and they could and did test sulfolane's ³⁴S (a refutation).
   *Why the evidence before the count.* Once the merge window put one TOF
   ion's readings in one row (under the flat window they sat in rows of their
   own, 8–12 ppm apart, each looking unanimous), the count handed the peak to
   the reading fitted in the most files whatever the files' evidence for it:
   on a 28-file TOF batch the Orbitrap-confirmed `C9H16O6 [M+NO3]-` (Assigned,
   neutral backed, 2 files) lost to `C14H21N [M+Br]-` (unconfirmed, 9 files), the HOMs `C10H16O9`
   and `C10H18O9` to bromide adducts of N-compounds read in 3–4 files, and the
   roster's pinic acid `C9H14O4` a 1-vs-1 tie on `ion_score` to an
   organosilicon formula — none a reading a negative-mode CIMS should carry
   over the one the other instrument confirms. A per-file vote class measures THAT
   file's evidence for the reading; the file count measures persistence. The
   first says which reading is right, the second how often it was seen, and a
   reading no file could establish does not become right by being fitted in
   more of them. Replayed on the three regression channels' per-file ledgers
   before the rule was coded: 160 of the TOF's 885 multi-ion clusters change
   their winner (every one a lower-class many-file reading yielding to a
   higher-class one; the four cases above come back), 56 of the ¹⁵N-nitrate
   Orbitrap's 268 and 5 of the uronium Orbitrap's 10.

4. bis **A persistent ion's cluster with a plume solvent**
   (`batch/episode_evidence.read_solvent_clusters`; right after the vote, before
   the reagent-cluster strip; only in a batch with episode files). During an
   industrial-solvent episode (the plume solvents of
   `solvent_clusters.episode_solvents`: NMP C5H9NO, DMSO C2H6OS) every persistent
   ion can gain a cluster line at its m/z + the solvent's neutral mass. A merged
   row within 3 ppm of a persistent Assigned ion (its line in >= 50 % of the
   batch's spectra) + the solvent, whose presence (the spectra holding the line)
   lies >= 90 % inside the solvent's episode -- the
   spectra where one of the solvent's own ion forms (its reagent-profile forms and
   its proton-bound dimer) stands at >= 5x the edge and, for a form present in most
   spectra, >= 5x its median there (`SOLVENT_LIFT`; which keeps each form's episode
   to at most half the batch's spectra -- the union over the forms may exceed half;
   a solvent background in every spectrum is fine, its episodes are what count) -- and that is in <= 50 % of the batch's spectra,
   and that shares at least 4 of the episode's spectra with the parent and the
   solvent ion (fewer: nothing is read), is read as that ion's cluster: the
   parent's neutral, the adduct naming the solvent (`[M+(C5H9NO)H]+`,
   `[M+(C5H9NO)(CH4N2O)H]+`; `chemistry.cluster_shift` resolves such a label in any
   process), `solvent_cluster_of` = `<parent> + <solvent>`, the covalent reading
   first in `alternatives`, the note `solvent cluster: ...` -- the same ion
   composition, read as a cluster, not as a new neutral. The solvent's ion forms are
   read one by one and only the forms in an episode count (a form at its background
   in every spectrum still has its episodes). The reading rests on the composition
   and on co-occurrence with the solvent episode, so its tier is capped at
   Candidate with the note `solvent cluster of <parent>: co-occurs with the
   solvent` unless the track is SPECIFIC (`pair_test`): r(line, parent x solvent)
   >= 0.7 (`TRACK_R`), >= r(line, solvent alone) + 0.2 (`SPECIFIC_GAIN`), the
   parent varying over the episode (CV >= 0.3, `PARENT_CV_MIN`), on >= 6 episode
   spectra (`SPECIFIC_MIN_N`) -- then the parent's tier. A plain r >= 0.7 is not
   enough: with a flat persistent parent, parent x solvent is the solvent's own
   profile, and on two uronium batches of a field campaign 94-97 % of RANDOM
   persistent parents passed it beside an episode-confined line. A merged reading
   of ANOTHER ion composition at that mass is re-read as the cluster only on the
   specific test. The reagent-cluster strip below spares such a
   row (a 12-ppm match to a urea cluster is no reason to drop a line read as the
   parent's cluster). `tables/solvent_clusters.csv`,
   `merge_gates["solvent_clusters"]`.

4a. **The reagent-water ladder** (`batch/reagent_water.py`; right after the vote
   and the reagent-cluster guard, once per batch). The profile's `water_cores`
   (Br- / Br2-. / Br3- / HNO3.Br- on the bromide profile; NO3- / HNO3.NO3- /
   (HNO3)2.NO3- / NO2- on the nitrate one; the labelled cores on ¹⁵N-nitrate;
   none on the positive profiles) are looked for in the batch's OWN time series
   as core.(H2O)n, n = 1…45 (and a reagent-only core itself as n = 0, below),
   per acquisition segment (the spectra cut at gaps longer than max(60 min, 5×
   the median spacing); a segment under 10 spectra joins its neighbour). A rung passes when, in some segment, the core and every
   rung 1…n are present in ≥ 50 % of the spectra within the stamping window and
   the rung is ≥ 3× the presence of its decoy offsets (±0.02 / 0.035 / 0.05 Da;
   floor 0.02, inactive while the presence bar is 50 %). How far a ladder
   reaches is measured, not declared: on the five-day bromide/nitrate TOF batch
   it ends at n ≤ 8 (Br-) and n ≤ 5 (NO3-) before an instrument restart and runs
   past n = 15 after it. A merged analyte row within the window of a passing rung
   is the water cluster and leaves the merged ledger (on that batch 70 rows,
   C13H12O8 [M-H]- at Br-.(H2O)12 and C13H22N2O4 [M+NO3]- at NO3-.(H2O)15 among
   them); every passing rung becomes a
   reagent row of the stamp (with its isotopologue tag, so the ⁷⁹Br and ⁸¹Br
   rungs stay two tracks). A declared core with no analyte reading
   (`REAGENT_ONLY_CORES`: the (HNO3)2.NO3- dimer core and its ¹⁵N twin, on any
   instrument class) is tested too, as rung n = 0, by the same presence test
   (≥ 50 % of a segment's spectra and ≥ 3× its decoys; on a TOF-class model the
   mean presence of the width-scaled decoys): the core line itself becomes a
   reagent row of the stamp, and a merged analyte reading on it leaves as on any
   rung. NO3-, HNO3.NO3- and NO2- stay analyte readings (HNO3 and HNO2), so only
   their water rungs are tested. `tables/reagent_water.csv` lists the rungs and the
   readings each displaced; `batch_summary.json["merge_gates"]["reagent_water"]`
   the counts. The per-file ledgers are untouched. Two limits stand: a rung is
   measured per segment but stamped over the whole batch (and, on the fixed-offset
   test, stripped over it), and on the fixed-offset test a halogen rung can pass
   for one isotopologue while its twin fails the decoy gate on a neighbouring peak.

   **On a TOF the rung test changes** (the batch's width model is TOF-class: R <
   50 000 at m/z 200; an Orbitrap-class model, or none, keeps the test above
   exactly). Fixed Da offsets do not hold there: at m/z 450-700 the line is
   0.05-0.07 Da wide, the offsets sit inside it, and a TOF picker reports the
   line's own weak satellites (about a tenth of its height, ~1-1.5 FWHM below and
   ~0.5-1 FWHM above), so a bright rung fails its own decoys; and in a humid
   stretch one weak rung ends the contiguous ladder. On the bromide/nitrate TOF
   batch that left eight Br-.(H2O)n rungs between n = 21 and 35, NO3-.(H2O)29-34
   and HNO3.NO3-.(H2O)27/31 Assigned as C18-C36 organics (a "known" C30H58Cl4
   [M+Br]- was Br-.(H2O)31, its M+1 line at 0.02x where C30 needs 0.33x). Per
   segment, the TOF test passes a rung that is (a) present in ≥ 50 % of the
   spectra; (b) ≥ 3× the MEAN presence of up to twelve decoys at ±2, 2.5, 3,
   3.5, 4 and 5 FWHM(m) -- the local chance of a peak in the window -- skipping
   any decoy within 1.5 FWHM (+ the window) of another declared core or its
   rungs, which is another ladder rather than chance; (c) on its ladder: the
   ladder runs from the core through every rung present in ≥ 25 % of the spectra
   (a weak rung carries it past, an absent one ends it), and a rung beyond the
   contiguous part must co-vary with it -- median Pearson r of log height ≥ 0.8
   with the present rungs within ±2, over ≥ 8 shared spectra; and (d) carries no
   carbon: where the rung is bright enough that a C5 line's 13C would clear the
   picker's local floor (the 5th-percentile height within ±25 Da), its M+1/M0
   must stay under the cluster's own (2H/17O/15N) plus 5 × 1.07 % -- except where
   its M+1 position sits within 0.5 FWHM (+ the window) of a rung of another
   declared core present in the segment, where a TOF line is the blend of both and
   the test is not asked (the M+1 of Br-.(H2O)n lies 6 mDa from
   (HNO3)2.NO3-.(H2O)n-6). After the TOF test **the strip follows the segments**:
   a merged row on a passing rung leaves only when a file carrying its winning
   reading (`tables/jitter.csv`) lies in a segment where the rung passed; a
   reading carried only by files of segments where the rung did not pass reads
   another line at the rung's m/z, and stays, with a note on its `tier_reason`
   (the stamp still takes every passing rung over the whole batch). On the
   bromide/nitrate TOF batch C14H15N3O5 [M+NO3]- (m/z 367.091, Assigned) sits on
   Br-.(H2O)16, which passes only in the humid segment; its reading comes from
   three files of the dry segment, where the Br- ladder ends at n = 8 and the line
   at that m/z has no ⁸¹Br twin -- not the water cluster, and it stays.
   `merge_gates.reagent_water.rung_test` records the constants and the FWHM at
   m/z 200 and 600 (present only when the TOF test ran; `decoy_presence` in
   `tables/reagent_water.csv` is then the mean local decoy presence). Measured
   offline on the bromide/nitrate TOF batch's own time series and per-file
   readings: 121 → 181 passing rungs, every rung the fixed-offset test passed
   among them; the 72 rows the fixed-offset test stripped are stripped still, and
   54 more merged rows leave, 19 of them Assigned -- 18 of the batch's 19 Assigned
   organic readings at a water-cluster m/z (the rungs above, Br-.(H2O)8 =
   C4H7NO4Si [M+NO3]- and Br-.(H2O)13 = C13H18N2O2 [M+Br]-; the 19th, C13H18O11
   [M+Br]- at HBr.Br-.(H2O)15, has no declared core and no ladder in the data) and
   C4H11NO3S [M+Br]- on HNO3.Br-.(H2O)5, an ambiguous gap rung of weak lines (in
   the dry segment, where that ladder ends at n = 4, a ⁷⁹Br/⁸¹Br pair of about the
   same height sits 16-18 ppm below the rung).
   Two rows stay on a rung by the segment rule: C14H15N3O5 [M+NO3]- above and a
   one-file Candidate on HNO3.Br-.(H2O)7. No truth reading of the batch is among
   the strips; the nearest truth row sits 24 ppm (observed m/z) from a passing
   rung, against a 9.2 ppm window. The bright displaced rungs' M+1/M0 is
   0.00-0.05 (at most 3.3 carbon-equivalents) where the C13-C36 readings need
   0.15-0.41. Two low-resolution nitrate TOF batches pass the same rungs as
   before (a three-rung island 25 rungs above an absent ladder is not taken), and
   both Orbitrap batches are unchanged. Measured, the constants have room: the
   link presence at 0.2 or 0.3, and the carbon bar at 4 or 6, give the same rungs,
   and neither the decoy skip nor the carbon test changes a rung of that batch
   (they guard a crowded or a gap rung); co-variation at 0.9 passes three fewer,
   NO3-.(H2O)29 (r 0.87) among them. Lines at the decoy positions co-vary with a
   ladder at median r 0.25-0.33 (15-24 % reach 0.8, on 34 / 48 lines), its rungs
   at 0.96-0.99; over every present off-ladder line at m/z 300-900 against the two
   nearest present rungs the share reaching 0.8 is 0.23 in the humid segment and
   0.40 in the dry one, so the co-variation clause is weaker in a dry segment
   (every gap rung that passes on that batch is in the humid one). A halogen rung
   does not need its other isotopologue: HNO3.⁷⁹Br-.(H2O)6 and 8 pass as gap rungs
   while HNO3.⁸¹Br-.(H2O)6 and 8 are absent in that segment (a ⁷⁹Br/⁸¹Br partner
   test is an open item).

   **Source ions and reagent isotope lines** (`batch/source_ions.py`, measured with the ladder): the profile's
   `source_ions` (O2-., O2-.(H2O), O3-., CO3-., HCO3-; H2CO3.NO3- on nitrate) that pass the same presence and
   decoy test -- on a TOF in a window of 0.5 FWHM, since the smallest ions sit below the calibrated span -- and
   the M+1 (15N/17O/2H/13C) and M+2 (18O) lines of every reagent row at their natural ratio (within 2x) join the
   stamp as reagent / iso_child rows. A batch carrying the nitrate reagent over (`cfg.carried_channels`) also
   measures the carried nitrate's water ladder and stamps its HNO3.NO3- dimer. Nothing leaves the merged
   ledger; `tables/source_ions.csv` and `merge_gates.source_ions` record them, and the clusters' unassigned
   table reads the stamp, so a reagent row is no unknown there.


4b. **Known species, decided once** (`lock_known_species`; after the vote,
   before the polarity re-reads). Every file's known-species evidence is pooled
   (`known_evidence`): its `known:` commits with the route read off the row
   (`_known_route`: the commentary's "corroborated by" — ≥ 2 ion channels or a
   diagnostic ²⁹Si/³⁰Si / ³⁴S envelope; else the recorded satellites of an
   element the neutral contains — a chlorinated paraffin's ³⁷Cl envelope; else
   exact mass alone, the monoisotopic families' own rule), and the
   `known_lead` records pass 0 leaves on the claims it refuses
   ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §3.0) — `deferred` when that
   file could not test the claim, or tested it and found the diagnostic lines
   present and consistent though the scorer did not credit them; `refuted` when
   a line the file could show (predicted at 2× the gate) is absent or too small,
   or the own-⁸¹Br-twin ratio failed — judged on the ledger, never on the
   scorer's silence. Per (neutral, adduct), on the merged row within
   `tol_ppm` of the pooled m/z:
   - confirmed in ≥ 1 file and refuted in none → the row takes the known
     reading whatever the count (the confirmed files' best tier / `ion_score` /
     `admitted_by` / `occurrence`; the vote's winner moves to the head of
     `alternatives`; `n_files_winner` / `n_files_ion` = the confirmed files in
     the cluster), and `tier_reason` says so: `known species decided once for
     the batch: tetradecamethylcycloheptasiloxane (D7) (C14H42O7Si7
     [M+(CH4N2O)H]+) -- confirmed in 1 file (corroborated by a confirmed
     29Si/30Si envelope (single channel)); could not test it in 9 files (single
     channel; the Si twin is predicted below the detection floor); kept over the
     9-file C27H30O14 [M+H]+ reading (vote 1 of 10 files)`. A row the vote
     already gave to the species gains the note only. **Two lines for
     Assigned**: two independent lines of evidence beyond the exact mass, in
     some confirming file, are a second ion channel of the neutral in that
     ledger, or two of the neutral's own lines: its diagnostic satellites and
     its own ¹³C line (`n_channels ≥ 2 or n_satellites + n_c13 ≥ 2`, counted
     by `known_evidence` from the ledger; a reagent's ⁸¹Br twin on a `[M+Br]-`
     reading is not the neutral's). A species that **locks over the vote's
     reading** keeps the confirming files' best tier only with two lines,
     whatever its family; with fewer it is locked at Candidate (`…; capped
     Candidate (one ion channel and one satellite line in every confirming
     file: two independent lines are needed for Assigned)`) — overriding the
     majority on one line is the known-species decoy, a dimethylsilanediol
     trimer confirmed in 2 of 10 files (one ²⁹Si line, one exact mass) against
     an 8-file CHOS reading. Where the vote **already reads the species**, the
     cap applies to a species whose pass-0 rule demands corroboration
     (`directors.known_demands_corroboration`: the organophosphates, the
     organo(thio)phosphates, the indoor organosulfur, the cyclosiloxanes, the
     chlorinated paraffins, the silanediols — their Si M+1 gate —, H₂SO₄ and
     MSA): one line in every confirming file is capped at Candidate — the D7
     cyclosiloxane, J12: two files, the urea adduct alone, the ²⁹Si line alone,
     the ³⁰Si line never testable at that intensity — and so is exact mass
     alone in every one (`…; capped Candidate (exact mass alone in every
     confirming file: …)`). The note names the line it counted (`one satellite
     line`, or `its own 13C line alone`). The cap is **monotone**: a pool with
     more confirming lines never ranks below one with fewer (a pure exact-mass
     H₂SO₄ pool used to stay Assigned while a pool with one ³⁴S line was
     capped). A species whose family's rule is exact mass (the perfluoroacids,
     the nitroaromatics, the C0 acids, reactive iodine) is not capped where the
     vote reads it, at any line count.
   - confirmed somewhere and refuted somewhere → left to the vote; the row
     records the conflict (`known species sulfolane (…) confirmed in 1 file but
     refuted in 9 (…); left to the vote`), and where the vote's own winner is the
     conflicted species and it was refuted in more files than confirmed, the
     merged tier is capped at Candidate (`…; capped Candidate (refuted in more
     files than confirmed)`) — one file's Assigned cannot stand for the batch.
     Each group's reasons are the leads' `summary` (the reason without the
     file's numbers), with the file count per reason when there are several.
   - never confirmed → a `known-species lead: …; not locked` note on the row,
     nothing moves.
   - a species whose family's rule is exact mass alone (the perfluoroacids, the
     nitroaromatics, the C0 atmospheric acids, reactive iodine: no twin and no
     second channel demanded) carries nothing to pool beyond the count of files
     it fitted in, so it never overrides the vote — a PFCA `[M-H]-` on-cal in 2
     files of a ~4k TOF cannot displace an 11-file ⁸¹Br-corroborated CHOS
     `[M+Br]-` reading 6 ppm away; the row notes it (`mass-only known species …;
     the vote's 11-file … reading stands`) and the vote stands.
   The merged row a pooled reading belongs to is found by membership — the row
   whose own reading or whose `alternatives` lists it — and by the m/z window
   only for a reading no file committed: a minority reading's own m/z sits
   outside the merge window of a cluster whose mean the majority ion pulls
   6–8 ppm away, which is exactly where a lock matters.
   A reference-list rescue gets no such lock — its corroboration is a ¹³C line,
   which every carbon formula has — and a `certified:` neutral never did.
   `batch_summary.json["merge_gates"]["known"]` records the counts (`pooled`,
   `locked`, `confirmed_kept`, `conflict`, `lead_only`, `mass_only_outvoted`,
   `no_cluster`).

4c. **The isotopologue gate** (`iso_checks.satellite_rows`; inside the merge,
   after the trace reconciliation and before the stamp; `isotopologue_rows=True`,
   the default, `--no-isotopologue-gate` turns it off). Every per-file
   arbitration decides by score, and the vote counts M0 rows only, so a
   high-scoring reading on the ¹³C line of a lower-scoring parent can win its
   peak in every file and reach the merged ledger as an ion of its own. The gate
   runs on an Orbitrap-class batch (the batch's resolved `cfg.instrument_class`)
   with a width model and a time series that carries peak AREAS (heights read
   ~0.75× of areas on these lines, which would pull a mixed line into the band);
   otherwise it records why it was skipped. A pooled run's slim series carries
   no area column: under `PEAKY_POOL_GATE_AREA` (default `1`; P,
   [HALOGEN_CLUSTERS.md](HALOGEN_CLUSTERS.md) §6) the pooled loader keeps a
   float32 area store whenever the series has areas (the loader reads no roster
   column); the batch keeps it only when its `cfg.instrument_class` is Orbitrap
   (the width model's measured class; a TOF roster wins; the roster is the
   fallback when no width model is measured) and a series is there to align it
   with, and releases it at that step otherwise, and the gate reads its areas from it when the store's
   length and fingerprint match the series (else `skipped: "pool area store not
   aligned"`; `area_source: "pool area store"` when read). When the store was
   used and the gate stripped rows, every selection-feeding merge stamps the
   pre-strip ledger and one post-strip stamp follows the last selection stage
   (the stamp rule, [SAMPLING.md](SAMPLING.md) §8), so the gate changes no
   selection. A candidate on an M+4 blend's main component is judged (a4), and
   the 15N-label exemption covers the label element's N lines only (a5). Parents are every merged row with a
   parseable ion composition (not ion-only, not a collapsed trace label) and the
   per-file reagent ions; each parent's lines 0.4-4.1 Da above it with an
   expected share ≥ 1e-3 (components within one FWHM merged) are matched to the
   merged rows within max(1 ppm, 4 sigma) of the batch's mass scale. Per
   spectrum the row's area is divided by the sum of each parent's expected
   share × its area (each line the tallest peak in the window). Over the n ≥ 3
   spectra holding both: a median ratio of 0.4-1.4× with fewer than max(1,
   10 %) of the spectra above 2× is an **isotopologue** -- the row leaves the
   merged ledger, the parent's `tier_reason` names the line, the stamp gives the
   line to the parent, and the pooled pair is refuted as an isotope-check veto
   (check `SAT` in `tables/iso_checks.csv`, so the evidence level agrees, 5b); a
   median of 1.4-4×, or an in-band median that fails the tail test (a real ion
   present in some spectra), is **mixed**: a note on the row, no change. In band
   but **exempt** (a note): a known-species decision, a curated reading (the
   batch's curated set, `episode_evidence.curated_exempt`: the pass-0 registry
   for its polarity and context unless `--list-roles none`, and the acting
   reference lists only under `on` -- the same set the element-signature
   removal of step 6a spares), an ion-only row, an isotope-labelled reading, and a reading on a
   labelled pair's channel whose line is the label's element. Rows are judged in
   ascending m/z, so a stripped row is never a parent; the gate is stateless, so
   the second merge (cover + residual) strips a row a residual file re-adds. A
   single-sample `peaky assign` has no such gate.

   **The line is recorded, not dropped** (`iso_checks.reconcile_per_file` and
   `iso_checks.parent_lines`, after step 6a so a parent it removes is known; an
   isotopologue line is a valid assignment of the parent's isotopologue). In
   every per-file ledger that commits a stripped reading as an M0 on the line
   (the nearest M0 within the merge window of the gate's position, else the
   stripped reading within 3× that window), the row becomes the parent's
   `iso_child` under the gate's label where the file commits the parent's
   reading (`ledger.displace_to_isotopologue`: the row's own children follow it
   to the parent, labels combined; the parent's own `isotopologues` record is
   not refreshed), a `reagent` isotopologue of a reagent parent the file marks
   reagent (the row is cleared first, so ITS children are released, not moved), and is released to `unexplained`
   (`ledger.clear_assignment`) where the file does not commit the parent or the
   parent left the merged ledger in step 6a. An `iso_child` row's
   `iso_match_score` is the gate's own agreement, min(rho, 1/rho) of the batch
   area ratio. The commentary carries the `batch isotopologue gate` mark (a
   released row's inside the ledger's `CLEARED (` prefix) and names the parent
   ion, the label and what the row was; the reading's per-row evidence, resolvability and degeneracy columns
   are emptied; a locked row is rewritten and stays locked. Rows on the line in
   any other role, and every `mixed` / `exempt` line, are untouched. The
   rewritten ledgers replace `per_file/<sid>_ledger.csv`, the levels' per-file
   frames and the file's role / tier / resolvability counts in `batch_summary.json["per_file"]`
   (with an `isotopologue_gate` count), so the evidence levels -- which re-read
   those files -- no longer level the stripped pair from the rows on its line (its `SAT` veto row stays in
   `tables/iso_checks.csv`, reading no pooled pair), and a per-file publish or
   reader agrees with the merged ledger. The batch checks of step 6a (neutral
   pairs, label twins, iso checks) were measured on the ledgers as the files
   wrote them. On the merged ledger each parent row lists the lines it was given
   in `isotopologue_lines` (`13C 283.0501 (area x1.00 of predicted, 9 spectra;
   was C14H10O5 [M-H]-)`, `; `-joined in ascending m/z; empty elsewhere): one
   row per parent ion stays the merged ledger's contract, and the batch publish
   still sends M0 rows only (the server models the isotope family from the
   parent's formula). `merge_gates.isotopologue.per_file` counts the rewrites. `tables/isotopologue_rows.csv` lists every row read as an
   isotopologue, mixed or exempt line (a row whose median falls outside 0.4-4×
   is not listed) and `batch_summary.json["merge_gates"]["isotopologue"]` the
   counts; a stripped row whose parent step 6a later removes stays listed,
   annotated `parent removed`.

4d. **The isotopologue hold, the satellite note and the satellite-artefact hold** (`batch/sideband.py`; inside
   the merge, right after step 4c and after the positive re-reads of step 5,
   before the stamp). The tier reads the ion, so a reading one or two files
   Assigned on its own pattern and mass can reach the merged ledger Assigned from
   those files alone. A merged M0 reading Assigned in at most two of its files
   (`MAX_FILES`; the files' M0 rows of the same ion within the merge window) is
   judged in each of them:
   (b) **held at Candidate** when in EVERY such file a brighter Assigned M0 row
   whose ion carries C, N, O, S or Cl puts its 13C / 15N / 18O / 34S / 37Cl line
   on the row (within 1.5 ppm plus the file's calibrated sigma) and the row reads
   at most 1.5× that line's predicted height (`ISO_*`): `isotopologue risk: ...`
   in `tier_reason`;
   (a) **noted only** (`satellite risk: ...`, the tier untouched) when instead
   every such file shows, on an Orbitrap-class batch, a line at least 10×
   brighter within ±4.0 mDa that the row tracks (over the batch series' spectra
   holding both lines, each the tallest peak within 3 ppm, the row / partner
   height ratio within 2× of its median in at least 80 % of them; with fewer
   than 3 such spectra the files' own ratios must agree within 2×, and a single
   file with no series is judged on the geometry alone), or an isotopologue
   parent as in (b). The +3.9 mDa partners of uronium batches keep a constant
   offset over m/z that equals a formula spacing, so tracking alone decides
   nothing. The note becomes a **hold** (`satellite artefact: ...`, action
   `satellite_held`) only when the per-spectrum satellite test
   (`assignment/satellites.satellite_verdict`) calls the row an artefact of its
   brightest partner: over the batch series' spectra holding both lines the
   row's height is the partner's times one number -- slope k = sum(ps)/sum(p^2)
   through the origin, decided on R^2 = 1 - sum((s - k p)^2) / sum((s - mean s)^2)
   >= 0.9 (`SAT_FIT_R2`; the origin fit's residual over the centred variance: it
   demands proportionality and explained variation) on >= 5 spectra
   (`SAT_FIT_MIN_N`) --
   and it has no 13C line of its own there (the median, over the spectra where
   its carbon count predicts the line at >= 3x the spectrum's edge, of the line's
   height over that prediction outside 0.5-2x; untestable counts as none). The
   test reads any partner within ±4.0 mDa at >= 2x the row (`SAT_HOLD_MIN_X`) in
   every file, not only the 10x satellites of the note: the side band's amplitude
   is no fixed fraction of its parent. What the test proves: an explained line
   follows its parent PROPORTIONALLY; a line that fails does not follow its parent
   proportionally -- nothing more. A sub-linear artefact (height ~ parent^0.4, the
   measured exponent of the uronium partners) or one driven by the trap's ion load
   fails the same way, and the bar has little power even on true proportional
   companions (27 % of a field campaign's 13C children pass it); the log-log
   exponent and its R^2 are reported beside the fit. M0's decision kept the
   satellite clause a note until such a per-spectrum test existed: it is now live,
   and the clause holds only on its artefact verdict. `sideband_holds.csv` carries
   the fit (`fit_n`, `fit_slope`, `fit_r2`, `fit_r2_uncentred`, `fit_loglog_slope`,
   `fit_loglog_r2`, `own_13c_series`, `satellite_test`).
   A row with its own 13C line in every such file (a line at +1.00336 Da at
   0.5-2× the share its own carbon count predicts) is an M0 of its own: neither
   held nor noted. `tables/sideband_holds.csv` lists one row per held or noted
   file (`action`) with the partner's peak id, m/z, height and reading.
   `batch_summary.json["merge_gates"]["sideband"]` counts `tested`, `held`,
   `satellite_held`, `satellite_noted`, `own_13c_kept`. A single-sample `peaky assign` has neither.

5. **Positive urea re-reads, once per batch.** When `prof.polarity == "+"` two
   gates run on the merged ledger, and each writes its note to the merged row's
   `tier_reason` (the column is always present, `NA` where no gate spoke):
   - `cleanup.relabel_reagent_n_adducts(merged)` — a pure hydrocarbon read via
     `[M+NH4]⁺` / uronium becomes `[M+H]⁺` of the N-heterocycle unless the
     hydrocarbon shows its own `[M+H]⁺` **anywhere in the batch**. The per-file
     stage is switched off for batch runs (`assign_kw["reagent_n_relabel"] =
     False`, honoured by `assign.run`): its skip key is a presence test that flips
     with each file's S/N, which split one ion into two readings across the files
     (C15H22 `[M+NH4]⁺` in 14 files, C15H25N `[M+H]⁺` in the 15th) — a phantom
     disagreement, and a phantom minority for the vote.
   - `cleanup.prefer_amine_over_ammonium(merged, ts_peaks, r_min = amine_r_min
     (0.6))` re-reads an uncorroborated `[M+NH4]⁺` of a **weak** X (≤ 1 O or
     ≤ 4 C: a small or mono-oxygenated carbonyl, whose source-made amide is the
     same ion) as `[M+H]⁺` of the `+NH3` amine unless the adduct's trace tracks
     its parent; a weak X that tracks keeps the reading and its tier with a note
     that the split is open (the amide tracks too) when it has ≤ 6 C or no O
     (`nh4_weak_tracked`; a tracking mono-oxygenate of ≥ 7 C is confirmed), and a multifunctional X (≥ 2 O on ≥ 5 C) keeps its
     adduct reading by default -- except on a side channel (uronium), where X's
     parent channels absent from the time series still refute the adduct
     (`nh4_main`: `[M+NH4]⁺` is the profile's own adduct) — done at the
     **merged** level where cross-channel corroboration is complete.
   - `cleanup.note_implausible_urea_adducts(merged)` notes an
     `[M+(CH4N2O)H]⁺` of a pure hydrocarbon or of an X with ≥ 2 N (the same ion
     as protonated X + urea): the split is open, the reading and its tier stand
     (`merge_gates.urea.noted`).
   Both re-reads (the reagent-N re-read and the amine gate's) are the **same ion**
   as the reading they replace, so they move the label only: the row keeps the
   tier the vote gave the ion (until 0.10 both set it to Candidate, so one ion's
   tier followed each batch's 2-h trace test and flipped from batch to batch).
   Which neutral the ion is stays open, and the evidence level says so: the
   re-read row takes the level of the pooled pair it replaced (4b, the split
   open; 5a where that pair left a competitor),
   [`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md) §10.2. The tracking-weak keep and
   the urea-adduct note are not re-reads: they keep the reading and its tier and
   say that the split is open (the evidence level decides it). None of the
   three positive-mode gates caps a tier.
   `batch_summary.json["merge_gates"]` records the gates' counts beside the
   known-species decision's.
   After the label twins are measured (15N-labelled nitrate),
   `label_twins.demote_vetoed` reads every Assigned reading rule K refutes
   (`merge_gates.label_veto`: `capped`, `noted`). An `[X+NO3]-` line refuted as
   "cluster or organonitrate undecided" (above its cluster share, or without its
   15N partner) is the same ion as the organonitrate X + HNO3 `[M-H]-`: the row
   keeps the vote's tier and a note naming it (the pooled pair stays 5b). A
   refutation that names another ion -- the 13C shadow of a brighter ion, an
   `[Y+^NO3]-` reading whose 14N twin is absent -- caps the row Candidate.

6. **The residual stage** (`residual=True`, the default; [`SAMPLING.md`](SAMPLING.md)
   §3b). After the cover's merge and stamp, the universe bins in **no assigned
   file**, unexplained by the stamp and bright somewhere (≥ 5× that sample's
   noise edge, never below the run's gate) are covered by at most 10 more
   samples — each counting for a bin only where the bin stands at ≥ 50 % of its
   maximum — which go through the same per-file path. `align()` then runs
   **once** over every per-file ledger (cover + residual), and the guards, the
   trace reconciliation and the stamp are redone over that. Merged rows carry
   `stage` (`cover` if any cover file holds the ion, else `residual`);
   `selected_samples.csv` gains the picks (role `residual`),
   `tables/residual_bins.csv` the targeted bins, and
   `batch_summary.json['selection']['residual']` the record. Off, nothing changes.

6a. **The element-signature removal** (`iso_checks.remove_signature_vetoed`;
   after the residual stage's merge and the batch isotope checks, before the TOF
   gates; Orbitrap-class batches only, by the batch's resolved
   `cfg.instrument_class` -- a TOF roster with a declared high resolving power
   removes nothing, and REQ itself runs its TOF branch there). A `REQ` veto
   (`tables/iso_checks.csv`) whose absent line is
   an element-signature line -- ⁸¹Br, ³⁷Cl, ³⁴S, ²⁹Si or ³⁰Si, the element's own
   heavy isotope at its exact offset, absent in the spectra bright enough to show
   it -- is the batch's refutation of the element, so the reading leaves the
   merged ledger instead of only reading 5b. A curated formula (the batch's curated
   set: the pass-0 registry for its polarity and context unless `--list-roles
   none`, and the acting reference lists only under `on`) and a known-species
   decision stay; every other veto (rule C, HIGH, the TOF's
   whole-M+2 REQ, an all-light line) keeps its 5b. When a row leaves, the batch
   series is **re-stamped** from the merged ledger without it, with the stamp's
   own inputs, so `_batch_ts.parquet`, the levels' series and the TOF gates never
   name the removed reading. A reading can hold two merged rows (a split
   cluster, a collapsed loser on its trace); when the row a known-species
   decision marks stays, the reading has not left the merged ledger, and its
   pair reads `reading_left: false` -- nothing below treats it as gone
   (`iso_checks.gone_pairs`). The per-file ledgers **record the removal**
   (`iso_checks.release_signature_removed`, run after step 4c's rewrite by
   `iso_checks.record_per_file`): every M0 row that commits a reading that
   left, whatever its m/z, is released to `unexplained` (`ledger.clear_assignment`);
   its commentary carries the `batch element-signature removal` mark inside the
   ledger's `CLEARED (` prefix, names the refuted line (the REQ note) and what
   the row was, its per-reading columns are emptied, and a locked row stays
   locked. Its own isotope lines are released with it, each noted as a line of
   the refuted reading. A line step 4c gave to the removed reading is released
   too (see 4c). The rewritten ledgers replace `per_file/<sid>_ledger.csv`, the
   levels' frames and the file's counts (with an `element_signature_gate`
   count), so no pooled pair holds the removed reading (its `REQ` veto row stays
   in `tables/iso_checks.csv`) and a per-file publish names no reading the batch
   refuted. The re-stamp reads the per-file identified rows from the rewritten
   ledgers whenever either gate rewrote one, so no spectrum names a released
   reading's ion on its isotope lines (`merge_gates.isotopologue.restamped`
   when step 4c's rewrite alone triggered it).
   `batch_summary.json["merge_gates"]["element_signature"]` records `removed`,
   the `pairs` (each with `reading_left`), `restamped` and `per_file`
   (`released`, `children`, `files` per sample id, `problems` only on a
   ledger-invariant failure) when a row was removed (`skipped` off an
   Orbitrap-class batch). This is the batch half of the per-file
   element-evidence gate ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §3.6b).

6a'. **Ringing flags on isotope lines** (`iso_checks.release_ringing_lines`; right
   after the two rewrites above, before the levels and the re-stamp). cleanup's
   ringing rule marks an unexplained peak within `cleanup.RING_DMZ` (12 mDa) of a
   peak ≥ 50 000 cps and ≥ 100× brighter as an artifact, and one spectrum cannot
   tell a lobe from a real line there. Every such artifact that sits on a
   predicted isotope line of a committed M0 of its file (the evidence scale's
   line model, within max(1 mDa, 2 ppm), at 0.3–3.5× the predicted height) is
   judged over the batch series against that M0 and against its ringing parent
   (the brightest peak within the zone). It becomes the M0's `iso_child`
   (`ledger.attach_isotopologue`, the line's label; the commentary says so) when,
   over ≥ 20 spectra holding all three, it is not locked to the parent (ratio cv
   ≥ 0.08, `timeseries.flag_sidelobe_channels`' test), its ratio to the M0 has
   cv ≤ 0.30 and ≤ 0.7× its cv against the parent, and the median ratio is
   0.5–2× the predicted share; anything else stays an artifact. The ledgers it
   changes join the rewritten set: saved, re-levelled, recounted and re-stamped.
   Measured on an NH4⁺ composite of a 2026 chamber campaign: the ringing flag sat
   on 544 predicted lines of committed readings, mostly M+2 lines 9–12 mDa under
   a +H2 homologue's M0 (pinonic acid's 2×¹³C and ¹⁸O under C10H18O3 `[M+NH4]+`);
   202 were released (2×¹³C 97, ¹⁸O 77, ²H 25, ¹³C 3). With the predicted
   positions shifted 5 mDa the same rule releases 0 of 243.
   `batch_summary.json["merge_gates"]["ringing_lines"]` records `ran`, `checked`,
   `released`, `by_label` and `files`.

6b. **The TOF ion-M+2 gates** (`iso_checks.tof_m2_gates`; after the stamp and
   the batch isotope checks, TOF-class batches only -- the batch's resolved
   `cfg.instrument_class`, else a width model under the Orbitrap class's
   resolving power; without a width model nothing runs). Every batch isotope
   check reads that one class (`iso_checks.batch_class`), as the per-file stages
   and the isotopologue gate do. On a TOF an
   `[M+Br]-` reading's own ⁸¹Br line is the one line its composition
   guarantees, and the per-file twin test never asks for it (the reagent's
   halogen masks the neutral's window). Two demotions, Assigned → Candidate,
   with **no re-vote** (the winner and its reading stay; the row says why in
   `tier_reason`):
   - **REQ** -- the merged winner's pair is refuted by the TOF branch of the
     batch REQ check (the ion's own M+2 line, the reagent's halogen included,
     absent over the batch: `tables/iso_checks.csv`, [EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md)
     `iso_veto`). This includes a species the known-species lock (step 4b)
     decided: a "known" reading whose own envelope the batch refutes is not
     Assigned (`…; this overrules the known-species decision`). The lock runs
     before the stamp and cannot read REQ, so a lock that displaced the vote's
     winner is **demoted, not undone**: the row keeps the known reading, now
     Candidate, and the vote's reading the lock moved to the head of
     `alternatives` stays there (the note names it). On the bromide/nitrate TOF batch a 'known' C30 chlorinated paraffin
     `[M+Br]-` (one Br's M+2 line where BrCl4 predicts 2.3×, no ¹³C line) is the
     reagent's water cluster Br⁻(H₂O)₃₁: the TOF rung test of the reagent-water
     ladder (step 4a) strips it before the lock runs; without that rung, the
     per-file M+2 test holds it Candidate in every file and the lock only notes it.
   - **the ⁸¹Br doublet** (`doublets`) -- the row's line stands at 0.58-1.56×
     (0.6-1.6 × the ⁸¹Br/⁷⁹Br ratio) the line one ⁸¹Br spacing (1.99795 Da)
     below it in ≥ 50 % of the spectra showing it (each line the tallest within
     the merge window): it is that line's ⁸¹Br partner, not an M0 -- unless the
     reading's ion carries Br or Cl whose own M+2 line REQ sees in ≥ 50 % of its
     testable spectra (REQ's seen share `det_frac` over the pair's stamped
     spectra, read whatever REQ's verdict -- a pair stamped in one spectrum can
     be exempt on it). A known-species lock is left to REQ.
   The per-file half of the package is the tier pass's (`tiers.apply_tof_m2`,
   [ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md)), so the vote already counts a
   file whose own peak list refutes the reading as a Candidate file. Measured
   offline on the bromide/nitrate TOF batch (the built functions on the run's
   stored per-file ledgers and stamped series, the vote re-run on every touched
   cluster, the known-species lock re-run on it): merged Assigned 355 → about
   287 (the per-file test alone about 306; then REQ about 6 more and the doublet
   13, 11 halogen readings exempt; the two gates alone, without the per-file
   test, would take 46 and 15: 294), the batch's three known-false
   Assigned readings out, all 34 known-true readings kept (one loses two of its
   14 per-file Assigned files), the roster unchanged; on a nitrate-only
   low-resolution TOF nothing moves. `batch_summary.json["merge_gates"]["tof_m2"]`
   records `ran`, `req_demoted`, `known_demoted`, `doublet_demoted`,
   `doublet_exempt` (and `skipped` when it did not run).

6c. **The 13C-shadow gate** (`label_twins.shadow_gate`; right after rule K's
   table is measured on the stamped series, before step 6a; a 15N-labelled
   nitrate channel on an Orbitrap-class batch). A 14N line CxHyNOz- sits 8.106 mDa
   (13C + H - N) below the 13C line of P = C(x+1)H(y+1)Oz-; rule K calls it
   `shadow` when P's ion is committed and the line is a fixed fraction of that
   13C line rather than any ion of its own ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md)
   §3.2 `label_veto`; the test in `batch/label_twins.py`). Its pooled pair is
   rejected (5b), but the merged tier is the vote's, so every Assigned merged
   reading within the merge window of a shadow line is Candidate, with **no
   re-vote** (the winner and its reading stay; `tier_reason` names the parent and
   the statistics). On a 15N-labelled nitrate benchmark batch one known-false
   `[M+NO3]-` reading (C10H18NO7-, 0.11x the 13C line of C11H19O7-) leaves Assigned
   and nothing else moves; on six labelled-nitrate field batches no line is a
   shadow. `batch_summary.json["merge_gates"]["label_shadow"]` records `ran` (an
   in-scope table), `lines`, `demoted` and `demoted_rows` (`skipped` without a
   table).

6d. **The vote-drop recorder** (`batch/unidentified.DropLog` / `vote_drops`; inside
   the merge and right after the element-signature removal, before the per-file
   rewrite). `align` itself never drops a cluster, but the gates after it remove
   merged rows: the reagent-cluster strip, the reagent-water rungs (4a), the
   isotopologue strip (4c) and the element-signature removal (6a). Each removal is
   noted (the merged row's m/z and reading, the gate) in the merge call's own log
   (returned with the call's record; the last call is the run's). A per-file M0 row
   is a drop when **the merged row of its own cluster** was removed: its cluster is
   read off the vote's long form (`align`'s jitter, the cluster of every per-file row;
   a merged row's m/z is its cluster's mean), so the end of a single-linkage chain
   whose mean sits farther than the window from it is not a drop. Each drop is listed
   once in `tables/vote_drops.csv`: `file`, `peak_id`, `mz`, `neutral_formula`,
   `adduct`, `tier_in` (the file's tier), `reason` (the gate and the removed reading,
   e.g. `isotopologue strip (C9H10O7 [M-H]-)`; `trace-first scope (not on a residual
   bin)` for a residual file's row the scope kept out of the vote). Only for a row the
   long form does not hold, the window rule decides: no merged row within the merge
   window of its m/z, reason the nearest removal there or `no merged row at its m/z`. Read before the per-file rewrite turns the stripped readings'
   rows into iso_child / unexplained rows. A diagnostic: nothing reads it but the
   unidentified table below.

6e. **The merged isotope-contradiction guard** (`assignment/isoguard.guard_merged`
   via `assign_batch._merged_isotope_guard`; right after the pooled evidence levels
   are stamped). It finds the Assigned merged rows whose POOLED pair the levels' own
   isotope facts contradict:
   - the 13C carbon count (test c);
   - an absent own 34S / 37Cl line (test a);
   - a 34S / 37Cl line the row cannot explain while it carries no S / Cl (test b).

   See [ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §5.9 for the facts.

   **By default (mode `note`, `--isotope-guard`) it moves no tier:** each such row gets
   the note `isotope contradiction: <fact>` and is listed in the record. In the
   `demote` mode it is Candidate too. The per-file guard (stage `isotope_guard`) ran
   in the same mode on every file before the vote; this one reads every file's facts
   together, after `merged_notes` has said the per-file notes on the merged rows.

   Two filters apply in both modes. A fact binds only:
   - **when the batch's pooled 13C counts pass the reliability gate.** At least 0.9
     of the tested counts of at least 10 Assigned merged rows must agree. The gate
     reads the pooled counts alone, independent of the per-file gates. Otherwise the
     record carries `facts_unreliable` and nothing binds. Per file the same gate
     closes on 27 of the 60 guard-relevant files of a 12-batch field arm: the
     15N-nitrate 128-600 files, n_ref 4-9. On those batches the per-file guard is in
     effect off.
   - **when the per-row conditions, read in the source files, leave it standing.** A
     13C fact does not bind when at least half of the files that carry the row call
     it a blend or untested.

   `batch_summary.json["merge_gates"]["isotope_guard"]` is the guard's record
   (docs/OUTPUTS.md): `mode`, `tested`, `demoted`, `would_demote`, `by_fact`
   (`13C` / `absent` / `unexplained`), `held` (`gate` / `blend` / `untested`), the
   first 50 `rows` / `held_rows`, `facts_unreliable`, `agreement`, `n_ref`, `n_agree`
   and `per_file_noted`. The mode also sits in `batch_summary.json["isotope_guard_mode"]`,
   beside `episode_evidence_mode` (step 6g), and in `run_manifest.json`'s fingerprinted
   `config` (`isotope_guard`, a PassConfig field).

6g. **The episode evidence** (`batch/episode_evidence.judge`; right after step 6e;
   only in a batch with episode files). A merged M0 reading of an episodic bin in
   <= 3 files (`MAX_FILES`) is judged on its episode's own spectra -- the rows of
   the episode files (those whose row of the reading's ion is flagged) in the
   batch series, never the batch average. It is **Assigned from that episode**
   only when all of: (a) its error is inside each episode file's calibrated
   window (|ppm_error - mu| <= 3 sigma, the file's degeneracy calibration; no
   calibration, no window); (b) its own 13C line reads its carbon count within
   the levels' band max(1.5, 0.25 nC) in every episode file where its predicted
   S/N reaches 10 (at least one), and each S / Cl / Br it carries shows its own
   34S / 37Cl / 81Br line at 0.5-2x its prediction where testable (an untested
   heteroatom is no evidence); (c) no exact-alias rival is left that those facts
   cannot exclude -- the four 15N-label classes (Cl = C2H-4 ^N, C2F3 = H2 ^N O4,
   C8S = H ^N O7, C O H = N ^N: [M+CO3]- / [M+^NO3]-) on a labelled reagent, and
   the exotic rivals within 0.5 mDa the files' engine (`alternatives`) and the
   pooled levels (`competitors_left`) left open; a rival falls by its 13C count,
   an S / Cl / Br / Si line or the label's 14N twin; (d) no hold: neither step 4d's
   two holds (also read on the episode rows of a reading the hold never tested)
   nor the isotope-contradiction guard or its pooled facts (the guard's note
   `isotope contradiction`, which it writes in either `--isotope-guard` mode -- in
   `note` on a row it leaves Assigned -- and the pooled pair facts as the levels
   state them; for a PROMOTION every such hold counts, for a `measured` demotion
   only the gated verdict below); (e) an adduct partner
   of the same neutral in the same spectra (>= 3x the edge) or a second episode
   file reading the ion. Co-occurrence with other episode lines is never
   evidence; partners in another reagent's batch in the same minutes are not
   available inside one batch and are not read. Promotion is open only to ions of
   C H N O S Cl Br (never a radical or ion-only reading); a Candidate that passes
   is promoted. Otherwise the reading is not Assigned from its episode: a
   Candidate stays one, and what a reading the vote made Assigned becomes is the
   mode (`--episode-evidence`, `episode_evidence.MODE`): **promote-only** (the
   default) -- kept Assigned with the note: the step promotes and never demotes
   (on a 12-ledger field arm every demotion rule tried demoted true lines and
   caught no wrong one: the one wrong reading among them, a siloxane, has no
   measurement against it). **measured** -- Candidate only on a contradicting
   MEASUREMENT: (b)
   a 13C or S / Cl / Br line read and contradicting the formula; (c) a rival left
   that a measured isotope fact FAVOURS (its 13C count nearer the rival's in every
   testable file and inside the rival's band, or the line of an element only the
   rival carries -- 34S / 37Cl / 81Br / 30Si -- read at the rival's count, or the
   label's 14N twin at the rival's share; a rival left with untestable isotopes is
   untestable); (d) a hold. (a) and (e) are promotion criteria only and never
   demote (the per-file tier already judged the mass; a single file's 3-sigma
   window, +-0.45 ppm at the sigma floor, is too tight to overrule it), nor does
   "(b) untestable", a promotion closed by the elements or the radical / ion-only
   rule, or an untestable rival: a line too dim to test is no evidence either
   way. `measured` reads every one of these through the isotope guard's GATED
   verdict (step 6e, ASSIGNMENT_DETAIL §5.9; `assign_batch._guard_gate` hands it
   to the judge), so it demotes nothing the guard itself would not bind: (b) and
   (c) read only the facts of episode files whose own guard gate is open (a file
   with `facts_unreliable` -- or no guard record -- contributes none), with a 13C
   line the file's per-row condition calls a blend / untested made untestable;
   (d) reads the low-file hold's clauses, the merged guard's own binding note,
   the per-file note only when it bound in every file of the row (`k of k`), and
   the pooled facts only when the batch's pooled gate is open and the merged
   per-row condition leaves them standing (`isoguard.binding_facts`). Promotion
   reads every hold as before. **strict** -- Candidate on any failed clause. A curated neutral keeps the vote's tier in every mode;
   curated is ONE set, `episode_evidence.curated_exempt` (the pass-0 registry for
   the batch's polarity and context unless `--list-roles none`, union the priors
   of the acting reference lists only under `on`; a new CLI run runs `off`, so
   the lists add nothing), which a replay rebuilds from `batch_summary.json`
   (`curated_exempt_from_summary`, the lists by their recorded id and version).
   The mode is recorded in `batch_summary.json["episode_evidence_mode"]` and in
   `run_manifest.json`'s switches (`episode_evidence`).
   The note names the failed clauses, and where no isotope line was testable the
   claim column `episode_claim` reads `single episode, isotopes untestable` (the
   evidence level is untouched). The step runs after the stamp and the levels: a
   reading it promotes or demotes keeps its earlier tier in
   `per_file/_batch_ts.parquet`'s stamp and in the level tables.
   `tables/episode_evidence.csv` (one row per judged reading: the five clauses,
   `measured_failure`, `mode`, `prior_reason` = the row's `tier_reason` before the
   step, `measurement` = the contradicting measurement(s) that made it a measured
   failure, empty otherwise), `merge_gates["episode_evidence"]` (judged, assigned, promoted, demoted,
   kept_assigned, untestable, candidate, mode).

6f. **The unidentified bright lines** (`batch/unidentified.build`; last, just before
   the merged ledger is written). Every per-file row bright in its file (>= 5x the
   file's noise edge, `per_file[].noise_edge_cps`; or flagged `episode`) that no
   output explains -- `unexplained` at the end of the run, an `iso_child` /
   `artifact` whose parent the merged ledger does not hold Assigned (a reagent
   parent explains it), or an M0 row step 6d lists -- is binned by m/z (single
   linkage at the merge window, offset-corrected); a bin no merged row (any tier)
   holds becomes one row of `tables/unidentified.csv` with its `why`
   (`vote_dropped` > `absorbed_by_merge` > `orphan_iso_child` > `orphan_artifact` >
   `all_blocked` > `no_formula`) and the readings tried ([OUTPUTS.md](OUTPUTS.md)).
   A merged row within the window holds a bin unless a file holds the line as a
   separate pick from that row's: row j sits within the window of merged row x and
   the same file holds another pick q (not an artifact row) nearer x, at least
   `ABSORB_MIN_HWHM` (1) HWHM apart from j by the batch's width model (closer maxima
   of one line are a split centroid or a shoulder). Then the line -- an unidentified
   row or a vote loser of another ion than its merged row (the vote's single linkage
   chains such a line into a neighbour's cluster) -- gets its own row, `why =
   absorbed_by_merge`, the merged row as partner, built from the bin's members on the
   resolved side only (beyond the midpoint of the pair j-q, on j's side), so its `mz`
   is the resolved line's, not the merged line's. The vote losers bin apart from the
   other rows (they never lengthen a chain); a released bin of losers and a released
   regular bin beside the same merged row, within the window of each other, are one row. Without a width model nothing is read as
   absorbed. A line no file separates stays the merged ion, as the merge window reads
   it.
   `batch_summary.json["unidentified_bright"]` is the row count,
   `["unidentified"]` the counts by why and the vote-drop counts by reason.

7. **Pool the plausibility audit + write artifacts.** Per-file plausibility
   demotes are pooled and written; `merged_ledger.csv` (root), `jitter.csv`
   (tables/), `selected_samples.csv`, and `batch_summary.json` are emitted.
   Just before the merged ledger is written, after the evidence levels are
   stamped, a TOF-class run's Assigned rows take the **mass-only flag**
   (`assignment/mass_only.flag_merged`): `mass_only` / `mass_only_reason` from
   the same per-file ledgers the levels pooled — `True` where no file holding
   the reading at Assigned shows an attached isotope line of the neutral's own
   elements at 0.5-2x its expected height (a line of the reagent halogen only on
   an ion holding more of it than a reagent channel supplies), known species
   exempt. An annotation only: no tier, level, claim or reading moves
   ([OUTPUTS.md](OUTPUTS.md), `batch_summary.json['tof_flag']`).

8. **Jitter report** (`jitter_report`, standalone analysis). Per-file offset =
   median observed-vs-theoretical ppm of its assignments (`_theo_ppm`). Then:
   - **`by_formula`** — same `(neutral_formula, adduct)` in ≥ 2 files:
     `mz_jitter_raw` (raw ppm spread) vs `mz_jitter_resid` (spread after removing
     each file's offset) + `tier_stable`.
   - **`by_mz`** — offset-corrected m/z clusters exposing **formula
     disagreements** (same peak, different formula across files).

---

## 4. Constants reference

All in `peaky/batch/assign_batch.py`.

| constant | value | role |
| --- | --- | --- |
| `DEFAULT_TOL_PPM` | 6.0 (`= sampling.BATCH_TOL_PPM`) | the BINNING tolerance (the selector's bins, the admission table, the trace index) and the default + floor of the merge window: what a pure `align()` call clusters at, and what `run` clusters at when nothing could be measured |
| `traces.MassScale.merge_ppm` | `max(tol, min(2·tol, 2.5·√2·σ))` — 6 ppm on an Orbitrap, 12 on a TOF | the window `run` clusters at, from the batch's measured per-ion scatter σ (`traces.measure_mass_scale`, once per batch, before the first merge); `traces.MERGE_GAP_SIGMA` = 2.5·√2 = 3.54, `traces.WINDOW_MAX_X` = 2.0 |
| `evidence.VOTE_CLASS_TEXT` | `{2: neutral backed, 1: formula confirmed, 0: unconfirmed}` | the vote class of a per-file reading (`evidence.vote_classes`, carried as `vote_class`) — the ion key before the file count — and the words a vote note prints for it. Private to the vote: never an evidence level, never read through `evidence.claim_class` |
| `TIER_RANK` | `{Assigned:2, Candidate:1}` | the vote's Assigned-file count (a tie-break after the evidence class and the file count; the label stage's first key) and the best-row pick within the winning reading (then `ion_score`), each on `vote_tier`; the merged tier (the best per-file tier) |
| `VOTE_TIER` | `vote_tier` | the vote's private tier: the reading's tier, Candidate where the file's `tier_reason` says its reagent-N split is open (`tiers.split_open`) |
| `lock_known_species` `tol_ppm` / `mz_floor_da` | the merge window / 1.5 mDa | the window a pooled known-species ion is matched to its merged cluster with (`run` passes `MassScale.merge_ppm`; the stamp's mDa floor); a species confirmed in ≥ 1 file and refuted in none takes that cluster |
| `_M0_COLS` | `[mz, neutral_formula, adduct, tier, ion_score, admitted_by, occurrence, ion_only_of, resolvability, sep_hwhm, ts_disposition, ts_cv_norm, vote_class]` | the per-file M0 schema aligned (admission / ion-only / separability provenance, carried for the winning row; the reading's vote class, read by `_vote` and never written to a ledger; absent columns are tolerated) |
| `run` `amine_r_min` | 0.6 | min trace correlation for the positive amine re-read |
| `assign_kw` `reagent_n_relabel` | `False` (set by `run`) | the per-file hydrocarbon-on-N-cluster re-read stands down; `run` applies it once to the merged ledger |
| `run` `k_min` / `k_max` / `min_gain` / `min_prevalence` | 6 / 30 / 0.005 / 2 | passed through to `sampling.select_cover_samples` (see [`SAMPLING.md`](SAMPLING.md)) |
| `run` `residual` / `bright_sn` / `residual_min_cps` / `residual_k_max` / `residual_frac_of_max` | True / 5.0 / None / None / 0.5 | the residual stage and the coverage rule (`sampling.residual_universe` / `select_residual_cover` / `coverage_rule_record`; [`SAMPLING.md`](SAMPLING.md) §3b, §3g) |
| `STAGE_COVER` / `STAGE_RESIDUAL` | `cover` / `residual` | the `stage` a merged row carries when the residual stage is on (`align(stages=)`) |

---

## 5. Metrics, defined

- **`mz_jitter_ppm_raw`** — `(max − min)/mean · 1e6` over a cluster's **raw**
  m/z; the total file-to-file mass spread.
- **`mz_jitter_ppm_caldj`** — the same spread over the **offset-corrected** m/z;
  what remains after per-file calibration is removed (the genuine noise).
- **`formula_agree`** — `True` iff the cluster carries ≤ 1 distinct neutral formula.
- **`n_files_ion`** / **`n_files_winner`** — files carrying the winning ion / the
  winning reading; `n_files` is the whole cluster. `n_files_ion < n_files` marks
  a contest between different ions, `n_files_winner < n_files_ion` a label
  chosen by corroboration over a bigger count.
- **`ion_agree`** — `True` iff the cluster carries one ion (element composition of
  neutral + adduct). `ion_agree` and not `formula_agree` = a same-ion label split
  (the reagent-N isobar), not a spectral disagreement.
- **`alternatives`** — the losing readings, best first, each as
  `formula adduct xN tier score` (the best tier / score any file gave it: the
  tier itself, not `vote_tier`);
  `''` when unanimous. The per-file detail is `tables/jitter.csv`.
- **`tier_reason`** (merged) — what the vote and the batch-level gates did to the
  row: an evidence-over-count ion choice (`evidence outranks the count: kept …
  (neutral backed in 2 of 12 files) over the 9-file … (unconfirmed)`) or a
  corroboration-over-count label choice when one decided the vote; the
  known-species decision; the reagent-N re-read,
  naming the reading it replaced; the amine gate, naming the `[M+NH4]⁺` neutral it
  did not confirm and why. `NA` when nothing needed saying.
- **per-file offset** — median observed-vs-theoretical ppm of a file's assignments
  (`jitter_report`); `offset_spread_ppm` = max − min across files.
- **`mz_jitter_resid`** (by_formula) — ppm spread of one assignment across files
  **after** subtracting each file's offset; the residual peak-position noise.
- **`n_files` / `n_in_all_files` / `n_single_file`** — how widely a merged peak was
  seen; corroboration breadth.

---

## 6. Outputs

| artifact | content |
| --- | --- |
| `merged_ledger.csv` (run root) | one row per m/z cluster: consensus mz, the winning reading, the vote (`n_files`, `n_files_ion`, `n_files_winner`, `alternatives`), `srcs`, `ion_agree`, `formula_agree`, `mz_jitter_ppm_raw/caldj`, the batch-level gates' `tier_reason`, `stage` (`cover` / `residual`; only when the residual stage is on), the pooled evidence level on the evidence scale — `evidence_level`, `evidence`, `would_lift`, `competitors_left`, `tags`, `context`, `context_source`, `claim` (stamped after the vote, never read by it; [`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md) §10.2), plus the trace reconciliation columns (`mz_anchor`, `mz_trace`, `trace_offset_ppm`, `trace_cov_anchor`, `trace_cov`, `trace_moved`, `trace_guarded`, `trace_id`, `trace_role`; [`TIMESERIES.md`](TIMESERIES.md) §9) — **the result** |
| `tables/jitter.csv` | long form, one row per (cluster, file): `cluster`, `src`, `mz`, formula, adduct, tier, `ion_score`, `vote_class` (0 / 1 / 2: the vote class of that file's reading, the key the vote ranked ions by; not an evidence level) |
| `per_file/<sid>_ledger.csv` | each assigned file's full single-sample ledger (audit / re-merge), with the isotopologue gate's decisions recorded (step 4c: a stripped reading's M0 row is the parent's `iso_child`, else `unexplained`) |
| `tables/selected_samples.csv` | the selected subset in pick order (`pick`, `role` ∈ `cover` / `pad` / `episode` / `residual`, `bins_new`, `coverage`; `episode` = the episode an episode pick was taken for, when the stage picked one) |
| `tables/episodes.csv` | the episode stage's episodes ([`SAMPLING.md`](SAMPLING.md) §3c): window, peak sample, bins, the files wanted / selected / picked (and, only under the optional `--k-episode-max` cap, the wanted files it left out); written whenever the stage runs |
| `tables/reagent_water.csv` | the reagent-water ladder (step 4a): one row per passing rung (n = 0 for a passing reagent-only core) — `core`, `iso_tag`, `n`, `ion_formula`, exact `mz` and observed `mz_obs`, the `segments` it passes in with their `presence` / `decoy_presence`, and the merged reading(s) it `displaced`; header only when nothing passes |
| `tables/isotopologue_rows.csv` | the isotopologue gate (step 4c): one row per merged row judged on a parent's isotope line — the row, its `verdict` (`isotopologue` / `mixed` / `exempt`) and `action` (`stripped` / `note`), the line `label` and `expected` share, the main parent and every parent read, the median area / height ratios over `n_both` spectra, `n_tail`, the per-file role votes; header only when nothing was found or the gate did not run ([OUTPUTS.md](OUTPUTS.md)) |
| `tables/iso_checks.csv` | the batch isotope checks ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md) §3.2), plus one `SAT` row per row the isotopologue gate stripped; a `REQ` veto on an element-signature line is what step 6a reads |
| `tables/residual_bins.csv` | the residual stage's targeted units (`bin_mz`, `prevalence`, `n_bright`, `max_cps`, `max_sn`, `sample_at_max`, `klass`, `single_spectrum`, `covered_by`); written when the stage is on |
| `tables/rule_not_held.csv` | the coverage rule's bright units held by no assigned spectrum, each with its reason ([`SAMPLING.md`](SAMPLING.md) §3g) |
| `batch_summary.json` (run root) | reagent/context, the `selection` block (k, achieved coverage, stop reason; `residual` sub-block: the funnel, the floor, k, coverage_of_residual, stop_reason, sample_ids), `n_files_by_stage` (`cover`, `episode` when the episode stage added a file, `residual`) / `merged_by_stage` when the stage is on, the resolved height gate (`height_cutoff_x_edge` + its source, and the `gate` derivation block), the `admission` block, the `traces` block (re-centred / collapsed counts, per-ion scatter, stamp window), per-file offsets + noise edges, merged tier counts and the claim tallies beside them (`claims`), agreement counts, and `merge_gates` (the known-species decision, the positive-mode gates, `reagent_water`: cores, window, segments, rungs by core, the stripped readings; `isotopologue` (step 4c) and `element_signature` (step 6a); `tof_m2` (step 6b); `label_shadow` (step 6c)), `context_flags` (the run-level switches of the batch's context profile) and `warnings` |
| `tables/vote_drops.csv` | the vote-drop recorder (step 6d): one row per per-file M0 row with no merged row at its m/z — `file`, `peak_id`, `mz`, `neutral_formula`, `adduct`, `tier_in`, `reason` |
| `tables/unidentified.csv` | the bright lines no output explains (step 6f, [OUTPUTS.md](OUTPUTS.md)) |
| `tables/episode_evidence.csv` | the episode evidence (step 6g; a batch with episode files): one row per judged reading |
| `tables/solvent_clusters.csv` | the plume-solvent clusters (step 4 bis; a batch with episode files) |
| `jitter_report()` dict | `{offsets, by_formula, by_mz, summary}` — the standalone jitter analysis |

---

## 7. Properties, invariants & gotchas

- **A targeted file is read only on its target units** ([SAMPLING.md](SAMPLING.md) §3h). An
  episode / residual / slice pick runs targeted: its ledger keeps every peak, and the batch
  reads it through `targeted.merge_view`, in which only its MERGE SCOPE keeps readings (the
  rows on its target units, closed over the same neutral's partner rows and the isotope /
  host / ion-only links; the column `merge_scope`). Every other row -- outside the search
  windows, or searched but not on a target unit (a reading made with a restricted search) --
  is `unsearched` there: it enters no cluster, no vote, no pooled pair, no gate and neither
  the unidentified nor the unexplained-blocked table; the pooled evidence level still sees it
  as a peak. The per-file ledger CSV keeps those readings. Wherever a reader asks "in how
  many of the files", the denominator is `n_files_searched` (align's `searched`: full files
  always, a targeted file within `TARGET_TOL_PPM` of a merge-scope row or where it reads the
  ion) -- `batch_summary.n_in_all_files` uses it; `n_files` and the vote count readings and
  are untouched. Read in full on purpose: the per-file rewrites, the pooled tier calibration
  (a mass-axis measurement) and the vote's evidence class (kept on scope rows only). A post-hoc
  re-level from the run dir (`peaky relevel`, `scripts/level_ledger.py`) reads the per-file CSVs
  through `targeted.merge_view` too (`levels.context.level_view`), so it levels what the batch did.
- **Assign reals, then merge.** A synthetic union spectrum can't be scored
  (`match_compounds` is per-sample), so combining real per-file ledgers is the only
  principled path.
- **Offset correction aligns; raw masses report.** `_mz_adj` is used only to avoid
  splitting a peak by calibration drift — the merged `mz` and `mz_jitter_ppm_raw`
  are computed on raw masses, so the two jitter columns are an honest before/after.
- **Consensus = a vote, in two stages.** The per-file evidence class, then the
  count, picks the ION (tier and score only break ties; nothing is exempt — a
  known species is decided after the vote by pooled evidence), corroboration
  picks its LABEL (the reading Assigned, its nitrogen count fixed, in the most
  files: `vote_tier`). The losers stay on
  the row (`alternatives`) and in `jitter.csv` (with each reading's vote class);
  `formula_agree` stays `False` on a split, and `ion_agree` tells a label split
  from a real contest. Frames without a vote class vote by the count exactly as before.
- **The two positive-mode re-reads are merged-level** — the amine gate needs the
  full cross-channel picture, and the hydrocarbon-on-N-cluster re-read needs every
  file's `[M+H]⁺` rows at once; per file, the latter split one ion into two
  readings across the batch. Both say what they did in the merged `tier_reason`,
  and neither moves the tier: the re-read is the same ion.
- **Two merge gates remove rows, and both rewrite the per-file ledgers.** The
  isotopologue gate (step 4c) and the element-signature removal (step 6a) take a
  reading out of the merged ledger. The isotopologue gate's line is a valid
  assignment -- the parent's isotopologue -- so it is recorded where it now
  belongs: the parent's `isotopologue_lines` and, in each file that committed
  the stripped reading on the line, the parent's `iso_child` (else an
  `unexplained` row naming the parent and the line). The element-signature
  removal refutes the reading itself, so each file that committed it releases
  it to `unexplained` with a note. `iso_checks.record_per_file` runs the two in
  that order (a removed reading a file committed on a parent's isotope line is
  that parent's line), and the batch series is re-stamped from the rewritten
  ledgers. Both spare curated readings and known-species decisions, both run on
  an Orbitrap-class batch only (the batch's resolved instrument class), and
  each lists what it did (`tables/isotopologue_rows.csv`, `merge_gates`).
- **Fetch the batch by name for fresh ids.** `run(batch=…)` re-fetches the
  per-sample list live so the selected ids are valid for `get_peaks` (cached ids go
  stale / 404 when a server copy is renamed).
- **`align`/`merge_union`/`jitter_report` are pure** and offline-tested; only
  `run` touches the network.

---

## 8. Code map

| function | role |
| --- | --- |
| `run` | assign the selected subset, record offsets, align, write run artifacts |
| `_m0` | extract a ledger's M0 rows in the `_M0_COLS` schema |
| `_cluster_mz` | single-linkage gap clustering of an ascending m/z array |
| `align` | offset-aware cluster → the vote per cluster → merged rows + long jitter frame |
| `_ion_key` | a reading's ion (neutral + adduct composition, Hill order, charge sign): the key two labels of one ion share |
| `_evidence_class` | a thin wrapper of `evidence._vote_class_of`: the vote class (2 / 1 / 0) of one reading from the private decision's verdict |
| `_vote` | rank one cluster's ions (regular before ion-only, evidence class, file count, Assigned-file count, best score, text) and, within each, its labels (Assigned-file count, file count, best score, text) |
| `_describe` | one losing reading as `formula adduct xN tier score` for `alternatives` |
| `_curated_neutrals` | the reflist-rescue / known-species neutrals of a per-file ledger (the vote's exemption) |
| `_protected_neutrals` | those plus the certified neutrals (the amine gate's exemption) |
| `merge_union` | just the merged frame from `align` |
| `jitter_report` | by-formula raw-vs-residual spread + by-m/z formula disagreements |
| `_theo_ppm` | observed-vs-theoretical ppm for an assigned (neutral, adduct) |
| `reagent_water.reagent_core_rows` | the declared reagent-only cores (the (HNO3)2.NO3- dimer core) that pass the rung presence test, as n = 0 rungs (step 4a) |
| `iso_checks.satellite_rows` | the isotopologue gate (step 4c): judge every merged row on its parents' isotope lines, strip the isotopologues, note the mixed / exempt lines |
| `iso_checks.reconcile_per_file` / `iso_checks.parent_lines` | the isotopologue gate's lines recorded (step 4c): the per-file ledgers' M0 rows on a stripped line become the parent's `iso_child` (else `unexplained`); the parent's merged row lists its lines (`isotopologue_lines`) |
| `iso_checks.veto_rows` | the stripped rows as `SAT` isotope-check vetoes for `tables/iso_checks.csv` and the evidence level |
| `iso_checks.signature_vetoes` / `remove_signature_vetoed` / `gone_pairs` | the REQ vetoes on an element-signature line, their removal from the merged ledger, and the removed readings that left it (step 6a) |
| `iso_checks.release_signature_removed` / `record_per_file` | the removal recorded (step 6a): every per-file M0 row of a reading that left is released to `unexplained`; `record_per_file` runs it after `reconcile_per_file` |
