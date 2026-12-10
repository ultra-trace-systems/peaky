# Peaky — Architecture

This document explains **how Peaky works** for someone reading or extending the
code. Companion docs: [`README.md`](../README.md) (install + dev loop),
[`QUICKSTART.md`](../QUICKSTART.md) (5-minute run), [`SKILL.md`](../SKILL.md)
(Claude-Code operating instructions), [`ASSIGNMENT.md`](ASSIGNMENT.md) (what
assignment produces, for a scientist), [`CLUSTERING.md`](CLUSTERING.md) (how the
time series becomes co-varying families — the first of the per-module
"how the numbers are transformed" deep-dives), [`OUTPUTS.md`](OUTPUTS.md) (every
artifact, where + what), and [`ROADMAP.md`](ROADMAP.md) (development history).

**Per-module "how the numbers are transformed" deep-dives** — one doc per pipeline
module (inputs → stages with exact constants → outputs → gotchas), indexed in
pipeline order by [`PIPELINE.md`](PIPELINE.md):
[`DATA_IO.md`](DATA_IO.md) · [`SCORING.md`](SCORING.md) ·
[`CHEMISTRY.md`](CHEMISTRY.md) · [`ISOTOPES.md`](ISOTOPES.md) ·
[`REAGENTS.md`](REAGENTS.md) · [`SAMPLING.md`](SAMPLING.md) · [`MERGE.md`](MERGE.md) ·
[`HALOGEN_CLUSTERS.md`](HALOGEN_CLUSTERS.md) ·
[`TIMESERIES.md`](TIMESERIES.md) · [`CLUSTERING.md`](CLUSTERING.md) ·
[`VANKREVELEN.md`](VANKREVELEN.md) · [`GKA.md`](GKA.md) ·
[`QC_AND_REPORT.md`](QC_AND_REPORT.md).

---

## 1. Where Peaky sits

```
Mascope   →  data platform   (the app + database; system of record, the scorer)
Peaky     →  analysis layer   (this package: assignment, clustering, reporting)
Claude    →  the interface    (drives Peaky in plain language; never does chemistry)
```

Peaky reads high-resolution CIMS mass-spec peaks from **Mascope** (via
`mascope-sdk`), assigns chemical formulas to them, and turns the result into
tiered spreadsheets, figures, and a PDF report. Two hard rules shape everything
below:

1. **Mascope is the scorer; Peaky never invents mass/isotope scoring.** It
   enumerates candidate formulas, scores them with Mascope's *own* scoring maths,
   and arbitrates among the results. That scoring now runs **in-process by
   default** via `mascope_tools` (`local_scoring.py` — same IsoSpec +
   `score_pattern_v2` maths, released by the Mascope authors), with the network
   `match_compounds` endpoint kept as an opt-in fallback (`PEAKY_LOCAL_SCORING=0`).
   See [`MASCOPE_TOOLS_INTEGRATION.md`](MASCOPE_TOOLS_INTEGRATION.md).
2. **The chemistry gates are structural, not statistical.** Integer DBE, Senior's
   rule, the oxygen cap, evidence-gated heteroatoms/halogens — these are valence
   facts, applied identically every run. **No LLM is in the assignment loop**, which
   is why a run is reproducible and auditable.

---

## 2. The core design: one ledger

All pipeline state lives in **a single mutable pandas DataFrame — the ledger**
(`ledger.py`). One **row per observed peak**. Every stage reads that one ledger
and *fills or annotates* its columns **in place**, returning only a summary dict;
nothing else holds authoritative state. (Stage signatures are not yet uniform —
they take the client/profile/config they need alongside the ledger; unifying them
behind one `RunState` is a planned cleanup, see `docs/REFACTORING.md`.)

A peak's row carries its **role**, and once it is explained, the formula/adduct
and the evidence behind it:

| column group        | meaning                                                              |
| ------------------- | ------------------------------------------------------------------- |
| `role`              | `M0` (monoisotopic owner) · `iso_child` · `reagent` · `artifact` · `unexplained` |
| parent link         | an `iso_child`'s `parent_peak_id` plus the owner it names (`parent_neutral_formula` / `parent_adduct`) |
| formula / adduct    | the committed neutral + ionization adduct (`ion_formula` for reagent ions) |
| scores              | Mascope `match_score` plus arbitration `eff_score` / `eff_margin` / `tied` |
| evidence            | ppm error, confidence label, isotopologue children, alternatives, commentary |
| verdict             | `tier` + `tier_reason`, `candidate_density`, `degeneracy_density` / `degeneracy_note` |

Because state is one table, the invariant "every peak is in exactly one role and
M0 ownership is unique" is checkable at any point (`ledger.py` enforces the commit
API). Passes are ordered but communicate only through the ledger — there is no
hidden cross-pass state to reason about.

---

## 3. End-to-end data flow

### Single sample (`assign.run`)

```
Mascope sample_id
   │  io_mascope.fetch_peaks            pull peaks (+ Mascope's own matches), cache as parquet
   ▼
instrument class + run context         cfg.instrument_class (the batch's, else assign.instrument_class_of);
   │                                     assign.run_context_profile (NOx-skeleton switches, nitrate Orbitrap; strict small-acid band, negative TOF / unknown class)
   ▼
side-lobe guard (Orbitrap only)         sidelobe_guard.flag_orbitrap_sidelobes (rule: chem/sidelobes.py)
   │                                     lock weak same-spectrum lobes of >= 50x brighter lines as 'artifact'
   ▼
reagent + prescan                       profiles.resolve / reagents.label / isotopes.prescan
   │                                     detect adducts, label reagent-ion clusters, build grid constraints
   ▼
admission gate                          admission.stamp_admission: eligible = height ≥ edge-multiple
   │                                     OR S/N ≥ 5 (brightness_sn) OR occurrence ≥ batch threshold
   ▼                                     (admit_labels; none on a single sample); stamps admitted_by
candidate generation                    chemistry.py grid (integer-DBE / Senior / O-cap) per eligible peak
   │
   ▼
SCORING  ── local_scoring ────►         io_mascope.score_candidates: in-process mascope_tools (default)
   │  (Mascope's maths, run locally;     → per-isotopologue table; match_compounds is the opt-in fallback
   ▼
arbitration + multi-pass commit         passes/ director (passes 1–7 + sweeps; §4)
   │                                     complexity-penalised, isotopologue-gated; commit M0 owners
   ▼
element-evidence gate                   plausibility.gate_element_evidence: clear a widened S/Cl/Br/Si
   │                                     reading its own isotope line contradicts, an off-budget P/I
   ▼
cleanup → resolvability → degeneracy → tiers → evidence   cleanup.py · resolvability.py · degeneracy.py · tiers.py · evidence.py
   │                                     recover/relabel, flag blended peaks, measure mass-degeneracy, assign Assigned/Candidate; rate the evidence (2c…5b) and its claim
   ▼
report                                  report.py / pdf — _ledger.csv, _assignments.xlsx, _summary.md, _gka.html
```

### Whole batch (`pipeline.run_batch`)

A batch is many samples over time. `match_compounds` scores against one real
server sample, so assigning one averaged spectrum would miss analytes that appear
only briefly. The batch path assigns a **subset of samples** and merges by m/z.
One selector (`sampling.select_cover_samples`, [`SAMPLING.md`](SAMPLING.md)):
a greedy **presence set-cover** over the batch's m/z bins — universe = bins present
in ≥ 2 samples (no height floor: the picker's edge varies ~1000× between
instruments and modes), each pick is the sample holding the most not-yet-covered
bins, stop when the next pick would add < 0.5 % of the universe (after 6 picks;
30 is a flagged budget). The merge keeps whatever any assigned sample contained
and nothing else, so selection *is* the recall story; the achieved coverage and
the stop reason are recorded in `batch_summary.json['selection']`.

```
batch + reagent
   │  pipeline.run_batch
   ▼
sampling.select_cover_samples            pick the sample subset (presence set-cover, gain stop)
   │
   ▼
traces.PeakIndex → admission.bin_occurrence   ONE m/z-sorted index of the batch's peaks; per-PEAK
   │                                     occurrence table (once, at sampling.BATCH_TOL_PPM) + the
   │                                     trace-weighted Otsu threshold + the batch-derived brightness
   ▼                                     floor (admission.derive_height_cutoff_x_edge, "auto")
assign each rep (assign.run)             per-file ledgers kept (each stamped with occurrence / admitted_by)
   │
   ▼
traces.measure_mass_scale                ONE mass scale per batch: the per-ion scatter at the traces the
   │                                     per-file anchors label → the merge window (2.5·√2 σ) and the
   ▼                                     stamp window (2.5 σ), both between 1× and 2× BATCH_TOL_PPM
assign_batch.run  → merge                offset-aware align at the merge window + jitter table; positive
   │  (merged_ledger.csv)                amine gate at merge
   ▼
timeseries.recentre_ledger /             re-centre each merged anchor on its own trace (mean shift over
collapse_trace_labels /                  the index, ≤ 10 ppm), collapse competing labels per trace
iso_checks.satellite_rows /              (n_files first) at the merge window; (Orbitrap class) a merged
annotate_peaks                           row on another merged ion's isotope line leaves; stamp every
   │  (_batch_ts.parquet)                spectrum from the trace centres at the stamp window
   ▼
iso_checks.measure /                     the batch isotope checks; (Orbitrap class) a REQ veto on an
remove_signature_vetoed /                element-signature line removes the reading, releases it in
release_signature_removed                the per-file ledgers, then re-stamp
   ▼
generate_report (offline, no network):
   ├─ clustering.cluster_batch           correlation clusters of the batch time-series → A4 figure panels
   ├─ analyte_viz.van_krevelen_batch     Van Krevelen (every assigned peak, backbone-colored)
   └─ pdf_report.build                   iterable A4 PDF (cover…methods), + optional compressed companion
   │
   ▼
provenance.record_run                    run_manifest.json + append cross-run index.jsonl
```

The orchestration spine is `pipeline.py`. A `RunContext` (created by
`make_run_context`) carries the run's identity — `out_dir`, `run_id`, the single
`when` timestamp, profile, dataset — into every stage as a plain argument, instead
of threading environment variables or re-deriving `now()` per stage.

---

## 4. The assignment pass sequence

The director lives in `passes/directors.py` (the `passes/` package). Passes run in order; each only adds
commitments the previous ones justify. (Condensed; the authoritative table is in
[`SKILL.md`](../SKILL.md#the-pipeline).)

| stage        | module            | what it commits                                                                 |
| ------------ | ----------------- | ------------------------------------------------------------------------------- |
| **Pre-0**    | `sidelobe_guard`  | the Orbitrap **side-lobe guard** (`sidelobe_guard`, before the reagent labelling and pass 0; Orbitrap class only, never on a trace sample): a weak peak 1-5 parent widths beside a ≥50× brighter line of the SAME spectrum, narrower than a line, at the negative lobe's offset (−2.6…−2.1 FWHM) or mirrored, is marked `artifact` and locked; isotope fine-structure lines (²H/¹⁷O/¹⁵N beside ¹³C, ¹³C¹⁵N↔¹⁸O) and a candidate at an isotopologue offset of any brighter line of the list (a neighbour's ¹³C line) are exempt; per-file stats key `sidelobe_guard` (`{flagged, skipped, by_signature, n_mirror, n_no_signature, n_exempt, signatures, calibration}`); a measured width model with < 10 bright peaks to calibrate runs without the `narrow` signature |
| **Pre**      | `reagents`/`isotopes` | detect reagent adducts; prescan the 13C carbon cap; label reagent-ion clusters (Brₙ, BrO/BrO₂/BrO₃, ⁷⁹/⁸¹Br) so they are never candidates |
| gate         | `admission`       | **admission gate** (nothing committed): stamps each peak's `occurrence` + `admitted_by`; eight sites draw candidates from `height ≥ edge-multiple OR brightness_sn ≥ 5 OR occurrence ≥ batch threshold` (`admit_labels`, the rule the batch selection's "held" reads too) — the pass-1 grid, pass-2 series growth, pass-3 families and pass-3's two cluster resolvers (the five callers of `directors._target_peaks`), plus the pass-6 ladder gap-fill, residual stage B and the siloxane ladder (residual stage A, the reflist rescue, pass-3's series *detection* statistics and the postprocess satellite tests are still brightness-only) |
| **0**        | `passes`          | **known species** (committed + locked, first): atmospheric acids, nitroaromatics, PFCAs, ³⁷Cl-confirmed chlorinated paraffins, silanediols, +mode organophosphates — families the generic grid would miss |
| **0s**       | `solvent_clusters` | **source-solvent clusters** (positive mode, committed + locked, in pass 0's slot, offline — no scorer): the proton-/hydride-bound ladders a solvent-vapour source builds out of itself, `[Sₙ+H]⁺` / `[Sₙ−H]⁺` and their `−H₂O` condensation rung. Deliberately OFF the neutral grid — the ethanol dimer's implied neutral C₄H₁₂O₂ has DBE −1, and that gate is right. Gated on the solvent's own monomer ion (present, ≥0.2 % of signal), an observed rung below at exact spacing, and the pass-0 mass gate; a rung that would displace a legal covalent reading must also be a major ion and is capped at Candidate with the covalent reading stored. Opened per context via `ContextProfile.source_solvents` |
| **1**        | `passes`          | lock the high-confidence **CHO/CHON backbone**: enumerate → score → arbitrate → commit M0 owners + isotopologue children |
| **2**        | `passes` (`series_gka`) | **iterative GKA series** expansion from locked anchors (CH₂/O/H₂O/CO/CO₂/…) |
| **3**        | `passes` (`series_detect`) | **automatic series detection** ("rotating plot") opens contaminant families on decoy-controlled evidence; a family commits at pass 1's bar (`tau_low`) |
| **4**        | `residual`        | **residual explainer**: ~1.998-Da isotope doublets, deep 2-step series, ppm-disciplined |
| **5**        | `passes`          | **known-neutral completion**: cross-channel partners + series gaps (no new formula space) |
| **6**        | `ladders`         | **anchored ladder gap-fill**: walk +O/+CH₂/+CO₂/−H₂O diagonals out from Assigned anchors (Candidate tier) |
| iso-env      | `isotopes`        | claim each committed peak's full predicted M+2/M+4 envelope; displaces weak M0s that are really a parent's satellite. On an Orbitrap-class run a heteroatom M+1/M+2 line is the parent's own only within max(2 ppm, 3σ) of its position and at 0.5-2× its prediction (the same test holds cleanup's satellite reclaim and the scorer's lines a calibrated commit attaches) |
| contract     | `satellites`      | **the commit contract** at every heteroatom route (pass 0, `commit_winners`, pass 4, pass 6, pass 7, the reference-list and labelled rescues, the off-cal re-arbitration; Orbitrap class): a reading whose neutral carries S / Cl / Br / Si shows its own line where it is predicted at ≥ 2× the resolved gate (the blend guard at one FWHM of the run's width model, `cfg.width_model`), or the commit is refused and the row says why ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §3.6c) |
| siloxane     | `siloxane`        | dedicated PDMS/siloxane ladder on spacing + ²⁹Si/³⁰Si envelope (CHON monsters out-score the true Si formula otherwise) |
| cleanup      | `cleanup`         | isotope-confirmed recovery, bromide-cluster labelling, ringing/sidelobe artifact flagging; **plausibility demotes** (carbon-cluster / implausible-ionization / speculative-residual, post-tier) + reagent-halocarbon relabel (Br runs) + **positive-mode reagent-N re-read** (a pure hydrocarbon via an NH₄/urea cluster → `[M+H]⁺` of an N-heterocycle `M+(cluster−H)`, Ur runs) + **`nh4_dehydration`** (labelled-ammonium runs): the in-source declustering cascade `[M+^NH4]⁺ → [M+H]⁺ → [M+H−H₂O]⁺` and `[M+^NH4]⁺ → [M+^NH4−H₂O]⁺` — an alkene/alkyne reading sitting on a hydrate's water-loss ion is re-read as the parent's dehydration alias (relabel-only, so such rows are capped at Candidate), a second water loss is annotated only; + **`easyic_ambiguity`** (EasyIC runs): the carbonyl-vs-alcohol, fragment-vs-intact and **cluster-vs-covalent** dual readings — the last one the complement of the `0s` stage, stamped on the rows that stage could not take |
| reflist      | `reflists`        | **reference peaklists** (context-gated; contaminants always on): what they do at assignment is one switch, `--list-roles` ([LISTS.md](LISTS.md); `reflists.ListRoles`). A new CLI or MCP run runs `off`: the lists name at the levels and never steer assignment, and this stage does not run. Under `on` (also what a library caller with no `cfg.list_roles` and no `$PEAKY_LIST_ROLES` reads) or `rescue=1`, the acting lists (active, their universe source not `assign = never`) **rescue** mass-matched unexplained peaks, re-scored by the server; their near-tie selection prior sits in arbitration (`prior`). Soft, provenance-tagged, never over an isotope-scored Assigned |
| ion-only     | `cleanup`         | **ion-only electron-attachment rows** (`commit_ion_only_electron_attachment`, stage `ion_only`; only where the reagent profile opens `ion_only_channels` — the nitrate profiles declare `[M]-.`): for every committed `[M-H]⁻` acid, the UNEXPLAINED peak +1.0078 Da above it inside the calibrated gate is committed as a **Candidate `[M]-.`** carrying the acid's composition (`ion_only:electron_attachment`, pass 9, `ion_only_of` = the parent's peak) — the radical anion a primary source ion attaches to an O-rich closed-shell compound, a source-state effect, anti-correlated with its acid. Two separability guards keep a ¹³C line or an unresolved ¹³C/+H blend (4.47 mDa apart) out: the gate's half-width must be under half that gap, and the file's own picked peaks must show resolved pairs at that spacing near the parent (every ~4k TOF skips; an Orbitrap above ~m/z 400 skips). Never a grid channel; nothing existing moves (the final sweep attaches only unexplained satellites to an ion-only parent, and at the merge an ion-only reading never outvotes a regular one — it goes to `alternatives`); the final sweep claims the new row's own ¹³C and `evidence` levels it 4c at best (an ion-only channel reads the ion only) |
| rearbitrate  | `passes`          | **off-cal degenerate re-arbitration**: applies the tier engine's calibration-sigma + corroboration gate AT WINNER-SELECTION — an off-cal (>\|2.6\|σ), uncorroborated, high-DBE/C aromatic-monster winner is displaced by an on-cal, plausible, lower-DBE stored alternative (so a degenerate competitor the scorer over-ranked can't keep an M0 slot it would only be tier-demoted out of) |
| element_evidence | `plausibility` | **element-evidence gate** (`gate_element_evidence`, the one stage that CLEARS rather than demotes): after every proposer, a non-curated, non-`known:` / `ion_only:` (a `rearb<-` prefix stripped first), unlocked M0 is cleared (its isotope children released, one `plausibility_audit` row `element_evidence: ...`) when `satellites.element_evidence` says its Br / Cl / Si (any count), S (>= 2 or over the cap) is **contradicted** -- on an Orbitrap-class run (`cfg.instrument_class`) the element's line at its EXACT offset (81Br +1.99795, 37Cl +1.99705, 34S +1.99580, 29Si / 30Si) within max(1 ppm, 4 sigma) is absent or low where the file's own **self-calibration** (a logistic detection curve and the ratio percentiles of its 13C / 18O lines of committed CHON rows; under 30 lines nothing is contradicted) says it would show; TOF-class: Br / Cl by the ion's own M+2 line with the run's width model (none: no verdict, as `tiers.tof_m2_verdicts`), no S / Si verdict; unknown class or the trace sample: no isotope verdict -- and when a widened proposer other than pass 7 put a monoisotopic P / I in a profile that budgets it at 0 (every class). Si pinned by a committed C2H6OSi neighbour is exempt; F is left to the CF2 rule; on an Orbitrap an `artifact` row (a side lobe, cleanup's ringing) is no confirming line (untestable, never absent; the TOF M+2 test reads every peak). "Unobservable" keeps the budget demote's lead. A cleared peak is locked as unexplained (no later stage gives it a formula); a picked line under its prediction is reported `low`, with its share, not `absent`. Pass 7 reads the same predicate on an Orbitrap-class run, and on every class a two-channel reagent-acid pair commits no off-budget P / I ([ASSIGNMENT_DETAIL.md](ASSIGNMENT_DETAIL.md) §3.6b) |
| acid_clusters | `acid_clusters` | **the nitrate acid-cluster side channel's case (b)** (`relabel_partners`): only in a file whose pass-3 gate opened on a TOF-class run (the record `acid_clusters` in the file's stats), a committed same-ion organonitrate reading at an anchor's +HNO3 partner -- (Y + HNO3) `[M+NO3]-` or (Y + 2 HNO3) `[M-H]-`, whichever pass committed it -- is relabelled Y `[M+HNO3+NO3]-`, the reading pass 3 commits for an unexplained partner, so one file prints one reading per ion (ion, scores, ppm, tier inputs unchanged; the organonitrate kept in `alternatives`; a pass-0 known species keeps its reading). After every proposer and the element-evidence gate, before degeneracy / tiers ([REAGENTS.md](REAGENTS.md) §3b) |
| resolvability | `resolvability`  | **separability of every M0 peak** from its nearest picked neighbour (the sample's own peaks, synthetic sub-peaks excluded), from the run's width model (`chem.resolution`; a batch measures one from the raw profile of a middling spectrum and hands it to every file, a single-sample run measures its own, `--resolving-power` declares or declines it): `resolvability` ∈ `isolated` / `resolved` / `blended` / `unresolvable`, `sep_hwhm`, `d_crit_hwhm`. Skipped without a model (the columns stay NA); the trace-first synthetic sample keeps the stamp its trace build made |
| degeneracy   | `degeneracy`      | honest mass-degeneracy density: the distinct ions THIS run could have committed in the calibrated window -- its channels, its context's element budget (a zero cap raised by a family the file opened) and the curated formulas, no element box; a commit outside that space gives a lower bound, NaN (`not measured`) under three; an uncorroborated mass-degenerate commit is capped at Candidate |
| tiers        | `tiers`           | final **Assigned / Candidate** verdict (margin, density, calibrated mass-error gate, degeneracy-aware). Writes the calibrated `ppm_error_cal` (raw `ppm_error − cal_mu`). **Positive-mode reagent-N isobar**: a CHO-on-`[M+NH₄]⁺`/urea reading is exactly isobaric with a protonated CHON neutral, and only an N-free (`[M+H]⁺`/`[M+Na]⁺`/`[M+K]⁺`) channel, the NH₄+urea pair or a series anchor fixes the nitrogen count (isotopes can't — same ion); the flag fires from **both sides** of the pair. It is a doubt about the split, not the ion: the tier follows the ion's own evidence and the row says `reagent-N split open` (the merge vote's label stage reads it; until 0.10 the flag capped the row at Candidate). **Separability cap**: a `blended` / `unresolvable` M0 with no isotope / second-channel / series corroboration is Candidate (the centroid is not the ion's own). **Satellite verdict** (`satellites.twin_verdict`, shared with pass 0's known lead): every committed Br / Cl / S neutral has its ⁸¹Br / ³⁷Cl / ³⁴S line judged on the ledger — predicted at ≥ 4× the noise edge and absent (or under 0.6× its prediction) refutes the count whatever corroborates the row; predicted under the multiple leaves it untested, and untested with nothing else is Candidate; the reagent adduct's own halogen masks the window; Si keeps its own rule |
| evidence     | `evidence`        | **evidence level** on every committed M0 ([`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md)): the evidence scale (CIMS-adapted Schymanski) for Orbitrap-class width models and for a TOF-class batch with a fitted TOF axis (its merged levels only; test set `tof-provisional`) — any other TOF-class or class-less run reads `NA` (not assessed). Step 0 sorts out reagent ions and rejected readings (5b); step 1 establishes the ion (no competitor left in the calibrated window after the isotope-line tests and CH2/CF2 series exclusion, else 5a); step 2 asks whether the neutral / adduct split is pinned (only decomposition over the run's adducts with the side channels locked, the 15N label, the amine gate and the NH4 admissibility rule); **4a** = pinned + a positive fact, **4b** = pinned, no fact, **4c** = the ion only (split open, or an ion-only channel); **3c** = pinned (4b or 4a; on a TOF under `tof_3c_base = 4a`, the default, 4a only) and the installed name universe holds exactly one compound for the neutral formula, named by a lifting source (`levels/naming.py`, after the decision; with no universe installed nothing reaches 3c by name, except under the level option `rule = legacy`); **2c** = 4a and the formula permits one structure by enumeration; MS2 facts, where a source has them, add 3b and MS2 precedence (`levels/ms2.py`); two routes, ladders, class lists and other-source partners are tags. The per-file stage stamps the scale's columns only (`levels.scale.COLUMNS`: `evidence_level` / `evidence` / `would_lift` / `competitors_left` / `tags` / `context` / `context_source`, the reason and gradient fields, `test_set`, `claim`; `evidence.apply_levels`); the universe columns (`levels.naming.UNIVERSE_COLUMNS`: `rule_3c_why`, `universe_candidates`, `rung_base`, ...) reach the merged ledger (`stamp_merged`) and `tables/evidence_levels.csv` (the pooled pair frame) only. The **claim** the level supports sits in `claim` (`identified` 2c, 3c / `neutral` 3b, 4a, 4b / `ion` 4c / `tentative` 5a, 5b, no level; the buckets `reagent` and `not assessed`; [`EVIDENCE_LEVELS.md`](EVIDENCE_LEVELS.md) §1.1): a verdict beside the tier that nothing upstream reads — no tier, vote or assignment moves on it (the merge vote ranks by its own private class, §13 there). Runs after every tier/demote stage, the reflist rescue, the ion-only stage and the final envelope sweep, before `timeseries`; the file is levelled alone (every file-count minimum 1). An ion-only pair is 4c at best and is never a route or a partner for anything. A batch levels its pooled per-file ledgers again and stamps the merged ledger by `(neutral_formula, adduct)` (every merged row carries a claim; one with no pooled pair reads `tentative`) and tallies the claims in `batch_summary.json['claims']` |

Also interleaved: **composite detection** (`cleanup`/`degeneracy`) flags an M0
whose intensity exceeds its M+1-implied owner — **halide-CIMS only, a no-op in
positive urea mode**. CLI toggles: `--no-pass2/3/4`; `--no-pass5` disables **both**
Pass 5 and the Pass-6 ladder gap-fill.

---

## 5. Chemistry gates (structural invariants)

Enforced in `chemistry.py` and regression-tested; they are the reason a "mass
fit" alone never wins:

- **Integer DBE on the neutral + Senior's rule.** Half-integer DBE is an ion-only
  artifact (deprotonation), so organic nitrates pass as neutrals.
- **Halogens count as hydrogens** in DBE; the Van Krevelen ratio uses
  `(H+F+Cl+Br+I)/(C+Si)` (Si is a carbon-equivalent backbone atom).
- **Structural oxygen cap** `O ≤ 2·(C+N+S+P)+4` — valence, not a Van Krevelen
  prior. Kills `C3H5ClO17`-type mass-fits while real HOMs pass.
- **Reagent-halogen policy.** A reagent halogen's *ion* isotope can't prove it
  sits in the *neutral* (covalent `X(Br)[M-H]⁻` ≡ `Y·HBr·Br⁻`). The complexity
  prior on the reagent element is never waived by isotope confirmation.
- **Isotopologue-gated heteroatoms.** A neutral S/Cl/Br needs its Mascope-confirmed
  ³⁴S/³⁷Cl/⁸¹Br, or its complexity skepticism stands. A widened search's
  heteroatom whose own line the file's peak list contradicts is cleared
  (`element_evidence`, §4), and an off-budget P / I stands only on a pass-7
  certificate that is more than a two-channel reagent-acid pair.

---

## 6. Reagent profiles

`profiles.py` defines one `ReagentProfile` per reagent system — bromide `Br⁻`,
urea/uronium `Ur⁺`, nitrate `NO3` / ¹⁵N-nitrate `NO3_15N`, iodide `IODIDE`,
charge-transfer `EASYIC`, ¹⁵N-ammonium `NH4_15N` — bundling polarity, adducts,
normaliser ion, the chemistry context, the declared side channels (extra adducts
scored when the server resolves them: `[M+NH4]⁺` on uronium, none elsewhere;
`--side-channels` overrides, [REAGENTS.md](REAGENTS.md) §3b) and (for a labelled
reagent) its isotopic `purity` and covalent-label fields. `resolve('auto', peaks)` detects the
reagent from the sample's server matches, never the batch name, and stops with
an error when none names a reagent; passing `--reagent` forces it. New
reagents are added from a JSON/TOML file via `register()` / `load_config()`
(`--reagent-config`) **without forking the package**. The reagent is the
single switch that makes the same pipeline negative- or positive-mode.

---

## 7. Reproducibility & provenance

**The scientific content of a run is a pure function of its inputs.** Every
figure's pixels, the ledger, and every cluster/Van-Krevelen table is byte-identical
whenever you re-run the same data — *regardless of when you run it*. The **only**
thing the run timestamp changes is the PDF cover's "generated" line, the **Report
ID**, the run-folder name, and the `run_manifest.json` provenance. So a re-run
reproduces the analysis exactly; only *which run it was* is stamped on top.

How that's enforced:

- **Fixed content epoch.** `pipeline.stamp_source_date_epoch()` pins
  `SOURCE_DATE_EPOCH` to a constant (`CONTENT_EPOCH`, 1980-01-01Z), **not** the run
  time. matplotlib reads it for PNG/PDF metadata and the xlsx writer reads it via
  `cluster._resolve_when`, so the embedded timestamps are constant and the bytes
  depend only on the data. No run-time value ever leaks into a figure or a data
  table (the assignment xlsx carries no "generated" cell, by design).
- **Run time as text only.** `RunContext.when` (UTC) names the run folder
  (`run_id = slug + YYYY-MM-DDTHHMMSSZ`) and is rendered as *visible text* on the
  PDF cover (the "generated" line + Report ID) — never through `SOURCE_DATE_EPOCH`.
  A report PDF therefore differs run-to-run only because that visible text differs.
- **`run_manifest.json`** (`provenance.py`) pins each run to its exact code
  (package + per-module version + content hash + git commit), input-data hash
  (`ts_sha1`), resolved config, and output hash (`merged_ledger_sha1`).
- **`index.jsonl`** at the `--out-dir` base (not inside the run folder) is the
  cross-run registry — one compact row per run, loadable with
  `pandas.read_json(lines=True)` to find or diff runs.

With the default in-process scorer, scoring itself is now deterministic too, so a
re-run over the same inputs has **no** server-side source of variation (the opt-in
`match_compounds` fallback re-introduces one). `test_determinism.py` locks the
contract: two runs at different times over the same inputs → identical
figure/xlsx/csv bytes, with the PDF differing only by its visible cover timestamp.

---

## 8. Outputs

A batch run writes one **versioned folder** per run (`<slug>_<timestamp>Z/`) so a
re-run never overwrites a previous one. The layout is the single source of truth
in `paths.py` (`RunPaths`), shared by the writers and the report reader so their
filename contract can't drift:

```
<run>/
  merged_ledger.csv     the result (provenance anchor)        — ROOT
  run_manifest.json     reproducibility manifest              — ROOT
  batch_summary.json    counts / per-file offsets             — ROOT
  per_file/             per-sample ledgers
  figures/              all .png (cluster panels, GKA, Van Krevelen)
  tables/               all .csv / .xlsx (cluster tables, jitter, channel QC)
  report/               the PDF report (+ compressed companion)
  data/                 a fetched time-series, kept with the run (only when no
                        on-disk source exists — a parquet passed by path is
                        referenced, never copied)
```

(`index.jsonl` — the cross-run registry — lives at the `--out-dir` base, *not*
inside the run folder.) The canonical artifacts are `merged_ledger.csv` (the
result) and `run_manifest.json` (the provenance anchor); both stay at the run root
because several modules + the registry read them. **[OUTPUTS.md](OUTPUTS.md) is the
full per-artifact reference** (batch + single-sample, one line each).

---

## 9. Module map

Grouped by responsibility (full table in [`SKILL.md`](../SKILL.md#module-map-peaky)):

**I/O & scoring** — `io_mascope.py` (the only Mascope *read* I/O: peaks, cheminfo,
parallel `match_compounds` + per-isotopologue parser, offset estimation; its answers
can be recorded and replayed offline by `replay.py`, see [`REPLAY.md`](REPLAY.md)),
`curate.py` (the *write* counterpart — `CurationClient`:
create/rename/copy/move/delete of workspaces, datasets, batches, samples over the
reverse-engineered Mascope write API; dry-run-safe, delete-gated, session-cookie auth;
see [`DATA_CURATION.md`](DATA_CURATION.md)).

**Chemistry & candidates** — `chemistry.py` (masses, formula algebra, grid,
complexity penalty), `isotopes.py` (prescan → the grid's carbon cap, envelope
predictor), `reagents.py` / `profiles.py` (reagent library + per-reagent config).

**Assignment** — `ledger.py` (state + invariants + commit API), `admission.py`
(the admission gate: per-peak batch occurrence table, trace-weighted Otsu
persistence threshold, the batch-derived brightness floor, `admissible` = height
OR persistence, per-peak `admitted_by`), `passes/`
(the pass package: arbitration + pass director + calibration; `directors.py` / `core.py` / `postprocess.py` / `config.py`), `series_gka.py` / `series_detect.py`
/ `ladders.py` (series math, detection, ladder gap-fill), `residual.py` (pass 4),
`siloxane.py` (PDMS ladder), `cleanup.py` (residual cleanup + plausibility
demotes), `degeneracy.py` (mass-degeneracy), `tiers.py` (Assigned/Candidate
verdict), `plausibility.py` (QC), `reflists.py` (curated reference-peaklist
catalog in `data/peaklists/` → names at the levels; the `--list-roles` switch, `off`
on a new CLI run: under `on` the near-tie selection prior + mass-match
rescue-verify, [LISTS.md](LISTS.md)),
`assign.py` (single-sample orchestrator; `PassConfig` lives in `passes/config.py`),
`local_scoring.py` (in-process mascope_tools scoring backend).

**Batch** — `sampling.py` (sample selection: greedy presence set-cover with a
marginal-gain stop), `traces.py` (the one trace primitive over the m/z-sorted
batch: per-peak occurrence, mean-shift re-centring, coverage, per-ion scatter),
`assign_batch.py` (assign reps + offset-aware merge + trace reconciliation),
`timeseries.py` (time-resolved disposition, trace re-centring / collapse / stamp),
`clustering.py` + `cluster.py` (correlation-cluster figures), `composition.py`
(signal-weighted composition accounting).

**Reporting & orchestration** — `analyte_viz.py` (Van Krevelen + time-series),
`gka_figure.py` (static GKA page), `gka_widget.py` (interactive HTML widget),
`report.py` (Excel/markdown), `pdf_report.py` (iterable A4 PDF),
`pipeline.py` (the spine + `RunContext`), `provenance.py` (manifest + registry),
`cli.py` (the `peaky` console entry point).

---

## 10. Testing

The offline suite (`tests/`, 850+ assertions, no network) is the contract. Pure
functions (`flatten_match_tree`, the chemistry gates, the merge, the cluster
math) are unit-tested against captured fixtures; determinism is locked by
`test_determinism.py`; the no-network install guarantee by `test_smoke.py`. CI
runs the suite on Python 3.12–3.13 with **no credentials**. Every change ships
with a test, and the suite must stay green — that is what keeps the pipeline
trustworthy as it grows.
