# Halogen clusters: the whole-cluster read (HC0), its routes, and the rules that read it

`peaky/batch/halclusters.py` (writer, 1.2.2) and `peaky/assignment/levels/hc0.py` (consumer, 2.0.2).
Orbitrap-class batches only: on a TOF, and on a trace-first sample, nothing in this document runs or is written,
except two things. Every batch runs the run-start checks of `halclusters.check_switches`: the env switch values
(section 8) and `PEAKY_HC0_REFERENCE` (section 7); they run before the batch's class is known. And a run whose class
is not Orbitrap (TOF, unknown) releases a pooled loader's area store and logs why (P, section 6).
No server call; stable sorts; independent of `--jobs`.

This page describes:
- the HC0 observable;
- the routes that may open an element for one row;
- the three readings of the weak-route null;
- the rules that read HC0 on the assignment side (the whole-cluster route, R3, R4, the F3 note, VK) and on the
  level side (routes, VK, R2);
- the pool isotopologue gate (P) and the stamp rule;
- the switches and what each one does when it is OFF.

**Every rule here ships OFF except P.** A rule's default is flipped only after its own truth check passes, and each
flip names the check's report (§8).

---
## 1. Where it runs in a batch

| # | stage | what it writes |
|---|---|---|
| L0 / L1 | pooled loader: a float32 peak-area store taken after the axis restore (whenever the series has areas), with the fingerprint of the slim series deferred, handed to the batch as `gate_area=`; the batch keeps it only when its `cfg.instrument_class` is Orbitrap | nothing on disk |
| S1 | **HC0 read** over the coverage rule's bright units (`SAMPLING.md` §3g): line verdicts, inline decoy nulls, SP2, V4, the whole-cluster targets, the associated-line test, the dispatch list | `batch_summary.json["halclusters"]` |
| S2 | the per-file runs get the dispatch list as a worker initarg (`halclusters.set_table`) | whole-cluster rows (§4.1) |
| S3 | the merge and the pool isotopologue gate P (§6) | `tables/isotopologue_rows.csv` |
| S3b | HC1 row evidence on the final merged rows, the own-set row recount, the interface `hc0-level/3` and its records, keyed by `run_token` | `tables/hc0_*` (§7) |
| S5 | the levels read the run's own in-run table (`levels.hc0.load_in_run`) | the evidence columns |
| S4 | the HC2 envelope record | `tables/envelope_record.csv` |
| S6 | the run-key stamp, after the run is recorded | the sidecar's `run_key` |

If S1, S3b or S4 fails, the error is logged and recorded under `halclusters.error` / `interface.error`, and the batch
itself still completes.

**The `g6` gate.** An in-run sidecar writes `g6 = "passed"` only when the writer's `(version, live switch state)` is an
entry of `halclusters.G6_PASSED` AND its
route basis (the `basis` of `target_null` and `route_null`: the sets the SP2, V4, A-class and target nulls
stand on) holds a carried reference set (`carried` or `carried+own`; `halclusters.G6_REFERENCE_BASES`). A run without
`PEAKY_HC0_REFERENCE` takes those nulls from its own trials only (basis `own`); with a matching entry it writes
`g6 = "refused: no reference set"`, which opens nothing, so a G6 entry never lets one run's own trials open a row.
Without a matching entry the sidecar reads `"not run"`. `G6_PASSED` is empty in this release, so every in-run sidecar
reads `"not run"`. Under the default level option `hc0_g6 = require`, an in-run table then opens nothing. Openings come
from a relevel with stamped tables (`peaky relevel --hc0-table`). An in-run table in the run's own `tables/` that
cannot be keyed to its run (no run identity) or was never stamped loads refused with that reason and opens nothing; a
table keyed to another run is an error, and so is an unstamped in-run sidecar handed by `--hc0-table` from another directory.
`peaky relevel` writes the table it read to `batch_summary.json["relevel"]["hc0"]` (and `run_manifest.json`): `path`,
`builder` (the sidecar's own), `from` (`--hc0-table` | `run dir`), `sha256` and `refused`: the load refusal of the
table the levels loaded (its reason, `null` when it loaded; the `g6` gate is the level option's, not a load refusal),
read from the levels' own load, never a second one. `peaky relevel --names-only` loads no HC0 table (it computes no
levels): it copies the table, writes the same record with `refused = "not read (names-only)"` and never fails on a
table it could not load. A full relevel whose levels stop before the HC0 step (no committed pair, no run window, an
instrument the levels do not assess) writes `refused = "not read (the levels stopped before the HC0 step)"`. The
in-run levels write no such record.

---
## 2. The HC0 observable

**Lines.** A unit is kept as a line when it has >= 5 spectra whose own tallest peak within max(0.3 mDa, 2.5 ppm) has
S/N >= 20 (`n20`). Reagent ions and their clusters are excluded. `line_mz` is on the ledger axis.

**Model.** Each nominal M+k cluster (k = 2, 4, 6) of a hypothesis is predicted from the exact fine structure of the
pre-registered model, blended with a Gaussian of the run's FWHM(m). The read is the tallest local maximum within
+-1 FWHM.
- The fine structure is a line-for-line port of the prototype model the pre-registration names (its reference writer
  and its code-equivalence count): `halclusters.MODEL_ISO` holds that model's isotope masses and abundances
  (36S included; its Br masses are kept as that file holds them), each element's multinomial is pruned at 1e-10 per
  path (`MODEL_PRUNE_ELEMENT`), the convolution keeps components >= 1e-11 (`MODEL_PRUNE_COMPONENT`) up to 7.5 Da
  (`MODEL_MAXK`), offsets are rounded to 7 and 6 decimals, and the elements are convolved in the prototype's order
  (`MODEL_ORDER`). Hypothesis backbones and ion masses read the same masses, and the ion mass is summed as the model
  sums it (an explicit loop in `MODEL_ORDER`, not Python's compensated `sum()`), so every blend equals the model's
  bit for bit (writer 1.2.0; 1.1.0 differed by an ulp in mz / fw on about a quarter of the blends, no verdict moved).
- The convolution order decides real verdicts, not only sub-1e-11 sums: the prune and the rounding act after each
  element, and convolving S and Si before Cl and Br flips a decoy verdict on a real line. `predict_ion` puts REAL
  ions in `MODEL_ORDER` too, whatever the key order of the ion it is handed; its callers are `ion_test` and
  `row_evidence`'s clause (iv) own-ion test (`target_pass` and `associated_lines` predict nothing). The
  pre-registration's own-ion measurement predicted real ions in the ion string's own order, each pool on
  its own width: its 40 rows hold 23 unique ions; 25 rows (16 unique ions) have another element order. On those
  widths 43 of 120 blends are not bit-equal to this order's: apexR differs by up to 1.85e-7 relative and compR by
  up to 3.36e-6. No own_score of that run lies between 0.95 and 1.05, and no testability gate that reads apexR (S/N
  x apexR against `S_TEST` at M+2 / M+4 / M+6; apexR_4 against `M4_REQUIRED_APEXR`) lies within 1.9e-7 relative of
  its threshold on those rows (the nearest is more than 1e-3 away). That no verdict there depends on the order rests
  on these two checks only: `measure()`'s windows sit at the predicted apex, which also moves with the order (by up
  to 4.03e-11 relative), and that is not checked against the extraction data. Another order can move blends far
  more: on the hypothesis grid, Br before Cl moves apexR by up to 5.6e-4 and sumR by about 7.0e-2 relative (an
  observed example, not a bound), and S / Si first changes 13,102 of 20,699 blends. The grid figures (at charge
  -1), and the following one, come from one fixed width model: on it the own-ion rows give 42 of 120 blends not
  bit-equal, apexR within 1.81e-7.
- Why (writer 1.1.0): up to 1.0.0 the blend read `iso_checks.fine_structure`, which drops every component below 1e-5
  of M0. That cut empties whole M+6 clusters (sums up to 3x the cut), so the blend had no M+6 cluster and the tests
  never read the M+6 term. In the writer trace this made 13 of 14 differing lines pass a hypothesis at a decoy that
  the pre-registered writer refutes (its M+6 complement or M+6 read). With the port, the 14 lines reproduce the
  pre-registered writer's decoy calls through the real read path, and its blend equals the model's bit for bit
  (`tests/test_hc0_model.py`; its fixtures are invented: a model grid on an invented width model, and 14 invented
  lines on the trace's layout whose predictions and verdicts are recorded from the prototype writer itself). `iso_checks.fine_structure` is unchanged for its other callers.
- The run's own charge sign is used (the prototype read +1 for some negative-mode tags; the trace found no verdict
  depending on it: it moves FWHM by 2 electron masses; re-running the code-equivalence comparison with the prototype's charge on
  the three affected sets gives the identical comparison).

**Band.** c(p) = -4.787 p^-1.5 and w(p) = 0.12 + 1.5/p, where p is the median parent S/N x apexR.

**The three tests:**
- the apex deviation is <= max(0.10 mDa, 0.10 FWHM);
- the complement rule: a line in the 34S..81Br region outside the read window, at S/N >= 10 and above
  max(0.10, compR e^(c+w)), refutes the hypothesis;
- the score is <= 1.

**Hypotheses.** There are 162 per line: 18 halogen parts x 9 backbones.
- Halogen parts: none, Cl1-4, Br1-3, Br1-3Cl1-4 (at most 5 halogens), Br4Cl1.
- Backbones: none, S1-3, Si2, Si4, Si8, Si12, S2Si4, on C_n H_1.6n N1 O_0.4n, with Si only where C >= 2 Si.

**Three states per hypothesis:**

| state | rule |
|---|---|
| failed | the score is > 1, or the region rule: a required partner is untestable while its region holds a line at S/N >= 10 that the hypothesis predicts below detection |
| passed (tested) | every required partner (M+2; M+4 where apexR4 >= 0.25) is testable and the score is <= 1 |
| untestable | otherwise; counted as passing |

**Element calls.**
- `req_X`: X is required when >= 1 tested pass exists and every passing hypothesis carries X.
- `n_X`: the count of X is pinned when every passing hypothesis carries the same count.
- `hal_separable`: exactly one non-empty halogen set is among the passing hypotheses.
- `best`: the lowest-score tested pass.

**Inline decoys.** These are offsets of -32..-12 mDa and +14..+34 mDa, each kept >= 2 FWHM from the others and from 0.
A line has 4 to 22 of them; the count is `n_null`, the line's **offset class**. The decoys are evaluated with the same
functions as the line, and `null_req_X` counts the decoys that require X.

**Row evidence (HC1).** For one merged Assigned / Candidate row on a line that requires an element, all of these
clauses must hold:
- (i) one HC0 line in the window, with n20 >= 5;
- (ii) the ion's count of X equals the line's pinned `n_X`;
- (iii) the line is not a child line and not a lighter sibling;
- (iv) the row's own ion passes its HC0 test with M+2 testable;
- (v) the partner positions are not occupied by another merged row;
- (vi) no merge-gate verdict refuses the row.

`usable` lists the elements for which every clause holds.

---
## 3. Routes: how one row's element opens (level option `hc0_routes`)

With `hc0_routes = on` and a `/3` table, the routes are tried in order for each element X the row needs. The **first
route whose condition holds is the route, and that route's bar decides**: a failed SP2 or V4 bar does not fall
through to the weak route.

| route | condition | bar |
|---|---|---|
| **SP2** | X is Cl or Br; the line is SP2 (pre-registered: >= 1 tested pass, separable with one set H, nCl(H) + nBr(H) >= 2, M+2 and M+4 testable, M+6 testable where S/N x apexR6 >= 10) and requires X | `route_null.SP2_X.ub95 <= 1e-3` |
| **V4** | X is Cl only; the line is in a real V4 pair: two lines one neutral-pair spacing apart within 1 ppm (the profile's `neutral_pair`; no pair on a profile without one), both carrying a Cl call with the same H, and the partner requires Cl, is separable and pins the same `n_Cl` | `route_null.V4.ub95 <= 1e-3` (shared offsets) |
| **weak** | otherwise, for Cl, S or Si | the selected reading's bound <= 0.01 (§3.1) |
| Br otherwise | never opens, in every reading | - |

**Kept on every route:**
- `null_req_X == 0`;
- n20 >= 5;
- the M0 clause (no `child_of`, no lighter sibling);
- the row evidence (i)-(vi);
- `testable6` for >= 4 halogens above m/z 450.

A row that needs two elements opens only if both pass. A line with `associated_with` opens nothing (§4.3).

**The route nulls.** They count every decoy offset of every line, the pre-registered target-null convention.
`hc0_null_detail.csv` also records two other countings, which are not the bar:
- SP2's secondary row-style null and its per-line count;
- V4's per-pair count and its all-offset-pairs count (N-indep).

With `hc0_routes = off`, a `/3` table is read by the `/2` logic: the element-wide `row_level_ub95`, which on `/3` holds
the R-tw value (§3.1), with Br opening only on a whole-cluster target. A `/2` table always reads the `/2` logic.

### 3.1 The weak-route null: three readings (level option `hc0_rownull`)

Every reading is stratified by the line's offset class `n_null`. All three are written in every sidecar (`row_null`);
the consumer picks one with `hc0_rownull`.

| reading | lines counted | bound per class c | needs the assignment? |
|---|---|---|---|
| **`a_class`** (default) | **all** kept HC0 lines of the reference sets | trials_c = sum of `n_null`, hits_c = sum of `null_req_X`; ub95_c = the exact one-sided 95 % binomial bound, `beta.ppf(0.95, k+1, n-k)`; NaN at 0 trials (closed) | no: line-level decoy calls depend on the pattern alone |
| `r_class` | **carrying** lines only: lines holding an Assigned / Candidate merged row whose ion carries X within 1 ppm | the same counts over carrying lines; 1.0 at 0 trials | yes |
| `r_tw` | carrying lines, trial-weighted | one value per element: the bound on the trial-weighted mean rate, `1 - 0.05**(1/N)` at 0 hits; **undefined at k > 0** (closed, recorded "R-tw undefined at k > 0 (as defined)") | yes |

How each reading decides:
- A weak line of class c opens X when the selected reading's bound is <= 0.01: the class bound for `a_class` and
  `r_class`, the single value for `r_tw`.
- A class entry that is missing or has 0 trials closes the line, and so does a line with no `n_null`.
- Br is never opened on the weak route. It is recorded in `row_null` and never read for an opening.

R-tw bounds the trial-weighted mean over carrying lines, not the rate of a high-rate class. On the reference data, the
all-line class-6 Cl rate is about 3.2x the all-line mean.

**Where the counts come from:**
- `a_class` is carried from the reference line tables (`PEAKY_HC0_REFERENCE`), as SP2 and V4 are.
- A run whose sample ids are disjoint from every reference set adds its own trials. This extends the SP2 / V4 rule to
  A-class.
- The R-readings recount the run's own set when its sample-id set equals a reference set's. A subset run carries that
  set, and a disjoint run adds itself (`row_null_basis.set` = `own` / `carried`).

**The switch guard (R-readings only).** When the run's live switch state differs from a carried set's recorded state,
the R-reading weak route is refused for every element. `row_null_basis.set` then reads `refused: switch mismatch
(<names>)`, and the consumer tag reads `row null refused: switch mismatch (...)`. SP2, V4 and A-class do not read the
ledger, so the guard does not apply to them.

**What the reading decides.** On the reference data no S-carrying, Si-carrying or trichlorinated organophosphate row
changes level under any reading. Each such row is either plausible unopened (`open_row` never runs for it), or opens
under the `/2` logic and under the routes alike, at the same level.
The test `ladder_s_si_changes` (`levels/hc0.py`) asserts that turning the routes on changes no S- or Si-carrying row's
level, competitors or opened status. The reading decides only three weak Cl lines: a monochlorinated `[M+H]+` line, a
dichlorinated `[M+^NO3]-` cluster of C2H2Cl2O2, and a dichlorinated urea cluster in a urea zero-air run that has no
`[M+H]+` partner line.

| weak Cl line (offset class) | `a_class` | `r_class` | `r_tw` |
|---|---|---|---|
| monochlorinated `[M+H]+` (22) | opens | closed | opens |
| dichlorinated nitrate cluster (12) | opens | closed | opens |
| dichlorinated urea cluster, zero-air run (8) | opens | closed | opens |

**Disclosure.** `ROW_NULL_READING_DEFAULT = "a_class"` (levels/hc0.py; the writer records its own copy in
`row_null_reading`) is the chosen default. The `a_class` reading was named after the `r_class` and `r_tw`
values had been seen. `r_class` and `r_tw` stay selectable, and every reading is recorded.

---
## 4. Assignment-side rules

### 4.1 The whole-cluster route (b)

**Targets.** A line is a whole-cluster target when all of these hold:
- `best` carries Br >= 1 and Cl >= 1, scores <= 1 and is separable;
- M+2 and M+4 are testable, and M+6 where p6 >= 10;
- n20 >= 5;
- the line is neither a child line nor a reagent line.

**Dispatch.** S1 hands the target list to every worker. Pass 3 inserts the family `contaminant:halogen_cluster`
(contexts registry; `HALCLUSTER_CONTEXTS` = uronium, easyic) first among the gated families when all of these hold:
- the run holds a dispatched target;
- the context is one of `HALCLUSTER_CONTEXTS`;
- the run is Orbitrap-class.

Each target's box is the context budget with Br and Cl lifted to the target's exact counts.

**The HC0 set test.** Every exact-mass reading of the ion is re-tested on the target's own reads. A reading is
eligible when its ion carries the target's (Br, Cl) and the test does not fail it. The winner is committed as an
ordinary row: no Candidate cap and no hold.

**Alternatives.** The row's `alternatives` JSON lists every reading with its `hc0_status`:

| `hc0_status` | meaning |
|---|---|
| `winner` | the committed reading |
| `left` | same set, passes HC0 |
| `excluded: HC0 set` | another set, or the test fails it |
| `removed by the heteroatom-type rule, not by data` | any formula that `degeneracy._space_reason` refuses for more than 3 heteroatom types (the **F3 note**) |
| `same ion (decomposition)` | the winner's ion under another split |

Refused readings are listed and never tied. `tier_reason` appends `; <ion> (<delta> mDa) removed by the
heteroatom-type rule, not by data` for each refused reading.

**Substitutions.** Three reads take the batch's HC0 target pass at the row's line:
- the off-budget demote's own-line lift (b4);
- the twin read (b5: `supported` / `refuted`, "whole-cluster HC0 read ...");
- the gated read.

The mixed Br/Cl blanket is skipped for this family only.

### 4.2 R3: the mono-isotopic P / I rule yields to a whole-cluster pass (`PEAKY_HC0_TIER`)

`r3_whole_cluster` is True only when all of these hold:
- the switch is on;
- the row's method is `contaminant:halogen_cluster`;
- the worker HC0 state exists;
- its target pass holds at the row's line for the ion's (Br, Cl);
- the row's `alternatives` parse to a non-empty list with no `left` entry.

Absent state, or missing, unparsable or empty alternatives, give False (fail-closed).

**Only the mono-P / I branch reads it.** Every other gate keeps its own condition, including z-tail, blended, density,
persist-only, Si, the isobar caps, background, twin-untestable, reagent-N and mass-degenerate, and `corroborated` is
never set.

The reason text reads: "mono-isotopic P rule answered by the whole-cluster HC0 read <set> (score s, n20 n; no
alternative left after the HC0 set test)".

### 4.3 R4: the associated-line test (`PEAKY_HC0_ASSOC`)

**Applicability.** A target T has a candidate parent P when P is a kept line within 1 ppm of T + HBr, T + HCl or
T + Br2, and the two lines are co-present in >= 5 spectra.

| R4 | a target with a candidate parent |
|---|---|
| **on** | associated when r(log h) >= 0.9 and the height ratio h_T / h_P has q25 >= 0.75 x median and q75 <= 1.25 x median: not dispatched; `associated_with = "<P mz>-<loss>"`; envelope verdict `associated_line`. Otherwise dispatched |
| **off** | **held**, threshold-free: no row and no level; recorded "held: a possible fragment or co-emitted product of the parent (R4 off)"; envelope verdict `held_associated` |

The thresholds were set after seeing one line of the reference data; they are not pre-registered.

The replay state (`io/replay._state_inputs`) records the HC0 worker state when >= 1 target existed before this test.
With no target, digests are unchanged.

### 4.4 VK: the Van Krevelen exemption (`PEAKY_HC0_VK`; level option `hc0_vk`)

`contexts.filter_by_profile` / `filter_by_context` take `hc0_sets`. For a formula whose (Br, Cl) is in `hc0_sets` and is
not (0, 0), the **upper** (H+X)/C bound is not applied. Everything else applies:
- the lower bound;
- O/C, N/C and DBE/C;
- the element budget, `min_C_for` and the heteroatom-type rule.

`hc0_sets` is non-empty in two places only:

| side | where | set | switch |
|---|---|---|---|
| assignment | the whole-cluster branch's context filter | the dispatched target's (n_Br, n_Cl) | `PEAKY_HC0_VK` |
| level | `levels.space.Space.opened(..., vk_sets=)` | `Opened.vk_sets`, the committed neutral's (n_Br, n_Cl), when the opened set carries Br or Cl | `hc0_vk` |

An `EnumerationSpace` fixes `hc0_sets` at construction. `Space.opened` builds a fresh copy with empty filter memos,
and `vk_sets` is part of its memo key. No code sets `hc0_sets` on a shared space.

---
## 5. Level-side rules

- **Routes** (`hc0_routes`): §3. `element_opened` reads `<set> via <route>[/<reading>]`, for example `Br2Cl2 via SP2`
  or `Cl1 via weak/a_class`. Under the `/2` logic it reads the set text alone, and a row that did not open reads `""`.
- **VK** (`hc0_vk`): §4.4.
- **R2, step 1 reads the HC0 set** (`hc0_step1`). This applies to an opened row whose line pins a separable halogen
  set (`Opened.ion_hal`). Every competitor left in step 1 whose ion carries another (Br, Cl) is excluded.
  - Competitors without a composition (isoline) stay, and so do same-set competitors.
  - The ion text gains `HC0 set (<set>, route <route>) excludes N`, and `competitors_left` lists what remains. No column
    is added.
  - An unopened row is byte-identical.

---
## 6. P: the pool isotopologue gate, and the stamp rule

A pooled run's series used to carry no peak areas, so the merged-ledger isotopologue gate (`MERGE.md` §3 step 4c) was
skipped on every finished pool. P fixes this.

**The store.** With `PEAKY_POOL_GATE_AREA` on (the default) and `area` in the series, the pooled loader keeps a float32
area store. The series' own columns are unchanged. The loader reads no roster column: a pooled series carries no
`instrument_type` (the pool loader and its caches serve none; up to `pipeline` 0.7.3 the store was gated on that
column and so was never built on a real pool). Whether the batch keeps it follows `cfg.instrument_class`, the class
the batch's class-gated stages read (logged as `[assign_batch] instrument class`): the class of the width model the
run measures, except that a TOF roster wins over a width model that reads Orbitrap, and the roster is the fallback
when no width model could be measured. So a roster column still decides in those two cases (a TOF roster over an
Orbitrap-reading width model releases the store; an Orbitrap roster keeps it when the width is unmeasured), as it does
for every class-gated stage.
- Orbitrap class: the run keeps the store and takes its fingerprint then (`GateArea.seal`; the loader deferred it with
  `defer_fingerprint` on the slim frame the store was cut for, so the guard is unchanged). The fingerprint is taken
  only here, at seal, on an Orbitrap class;
- any other class (TOF, unknown), or no series to align the store with (`ts_peaks=None`, which only a direct
  `assign_batch.run` caller can hand; the pooled pipeline always hands the series with the store): the run releases
  the store at that step, before any merge, and logs why. No fingerprint, no gate frame, no gate: the run writes what
  it writes without a store, byte for byte.

**Alignment.** The gate uses the store only when its length and its fingerprint (blake2b over the series index and
sample codes) match the series. Otherwise it records `skipped: "pool area store not aligned"`. A gate that read the
store records `area_source: "pool area store"` under `merge_gates.isotopologue`.

**Two refinements of the gate**, used with or without the store:
- a4: a candidate on an M+4 blend's main component is judged;
- a5: the 15N-label exemption covers the label element's (N) lines only.

**The stamp rule: P changes no selection.** When the store was used and the gate stripped rows:
- every selection-feeding merge (the cover, the residual and every evidence top-up round) stamps the **pre-strip**
  ledger;
- the top-up planner reads that pre-strip merge (`merged_pre_gate`);
- after the last selection stage, one post-strip stamp follows, with each stripped line carried as an observed
  `iso_child` row of its parent;
- the levels, the records and every later reader use the post-strip stamp.

The stamped rows and stamp content that `residual_universe` and every top-up round read are therefore identical with
the gate on and off ([SAMPLING.md](SAMPLING.md) §8).

---
## 7. Files

**Interface** (read by the level; the field list is the docstring of `levels/hc0.py`):

| file | content |
|---|---|
| `tables/hc0_verdicts.json` | the sidecar: `/2` keys (`interface`, `hc0_version`, `run_key`, `builder`, `g6`, `row_level_ub95`, `target_null`, ...), plus on `/3` `route_null`, `row_null` (A-class map, R-class map and R-tw per element), `row_null_reading`, `row_null_basis`, `reference`, `switches`, `run_token` |
| `tables/hc0_verdicts.csv` | one row per HC0 line: `line_mz`, `n20`, `req_X`, `n_X`, `child_of`, `lighter_sibling`, `testable6`, `p6`, `gate_verdict`, `null_req_X`, `is_target_b`, `hal_separable`; on `/3` also `n_null`, `sp2`, `v4_partner`, `associated_with` |
| `tables/hc0_row_evidence.csv` | one row per merged row on a line that requires an element: clauses, `usable`; on `/3` also `routes` (`Br:SP2;Cl:SP2`, `Cl:V4`, `Cl:row`; a record, since the consumer decides the route itself) |

**Records** (the level never reads them):

| file | content |
|---|---|
| `tables/hc0_detail.csv` | per line: the reads, the hypotheses, the decoy counts |
| `tables/hc0_row_detail.csv` | per merged row: clauses (i)-(vi) and `refused_by` |
| `tables/hc0_pairs.csv` | the V4 pairs and their nulls |
| `tables/hc0_null_detail.csv` | the A-class and R-class maps, R-tw, the SP2 secondary and per-line nulls, the V4 per-pair null, and the switch states of the run and of every carried set |
| `tables/envelope_record.csv` | HC2: every halogen-like line with its verdict (`opens_Cl/Br`, `consistent_with_committed`, `refutes_committed`, `child_line`, `sibling_line`, `no_set_passes`, `untestable`, `not_separable`, `partner_occupied`, `associated_line`, `held_associated`) |

`batch_summary.json["halclusters"]` holds `version`, `ran`, `switches` (the live state), `lines`, `required`,
`sp2_lines`, `v4_pairs`, `targets_before_R4`, `dispatched`, `associated`, `held`, and `interface` (`written`, `g6`,
`row_null_basis`).

**Offline entry points:**
- `python -m peaky.batch.halclusters retro RUN --run-key K --out DIR [--declared S]` writes the HC0 tables of a
  finished run, never inside the run dir.
  - It builds and stamps the table in **the run's switch state**: `batch_summary.json["halclusters"]["switches"]`
    (read, never assumed; a recorded `{}` or `null` is garbled and refused, writer 1.2.1). A run that recorded none
    (no `switches` key: written before the env switches) needs `--declared
    gate_area=..,vk=..,tier=..,assoc=..`; a declared state never overrides a recorded one. The live state (the
    environment's switches) must equal it, else the retro is refused before anything is read or written, naming each
    differing switch. One rule (`halclusters.switch_state`) holds the recorded, the declared (`--declared` or the
    API's `declared=`) and the live (`live=`) state: exactly the four switch keys, each `'0'` or `'1'` (an int 0 / 1
    is normalised to its string; a bool is refused); a missing key, an extra key, another value or a state that is
    not a mapping (text, an int, a list or a tuple, even of (name, value) pairs, writer 1.2.2; a `--declared` token
    without `=`) is an `HC0Error`, never a bare `KeyError`, `TypeError` or `ValueError` (`HC0Error` subclasses
    `ValueError`). A `halclusters` block that is neither absent, null nor an object (text, a list, a number, a bool)
    is garbled and refused (writer 1.2.2), never read as "no state recorded". Everything retro writes is stamped
    from the run's state. So every retro sidecar's `switches` is the state its run ran in (the relevel ladder's
    "re-stamped with ... the run's switch state"). Refusing rather than silently building in the recorded state keeps
    one rule for every builder: a table is written only in the live state, and the live state is checked.
  - It refuses a run that used time slices: any of `selection.rule.n_virtual_samples`,
    `selection.brightness.n_virtual_samples`, `selection.slices.n_slices`, `selection.slices.n_files_sliced` (the
    records a batch writes) and the top-level `selection.n_virtual_samples` (no writer today, read for older
    summaries) > 0; and a recorded axis correction above 2.0 ppm. The batch writes `selection` and each of `rule` /
    `brightness` / `slices` as null or an object, each count as a non-negative int or null. A count is read in three
    forms: an int >= 0, a string of ASCII digits after strip (`'3'`, `' 03 '`) and an integral float >= 0 (`2.0`). A
    record that is not an object, or any other count (a bool, `''`, 0.5, -1, inf, nan, `'-1'`, `'1.5'`, a non-ASCII
    digit such as a fullwidth or superscript digit), is garbled and refuses (writer 1.2.1), never read as 0.
- `reference --set NAME TABLE_DIR RUN_DIR ...` builds REF, the line nulls.
- Every reference carries the writer's model generation (`model_generation`, `halclusters.MODEL_GENERATION`:
  `hc0-model/2` from writer 1.1.0 on, the pre-registered model) beside `builder_version`. `Reference.load` (at run
  start through `check_reference`, at S3b, by `retro --reference` and by a REF2 build; S1 does not load it) refuses
  a reference without the stamp (every build before it, 1.0.0 included) or with another generation, naming both:
  its nulls were read on another fine-structure model. From writer 1.2.2 it also refuses, with `HC0Error`, a file
  that is not valid JSON, whose top level is not an object, or whose `sets` is not a list of objects.
  `check_switches` loads `PEAKY_HC0_REFERENCE` (when set) at the start of EVERY batch, TOF and trace-first included
  (`halclusters.check_reference`, writer 1.2.1; it runs before the batch's class is known), so a stale exported
  `PEAKY_HC0_REFERENCE` stops any run before any work, instead of a finished batch logging at S3b that the HC0
  interface was not written. From writer 1.2.2 every refusal named here is an `HC0Error`: a file that cannot be read
  (missing, a directory), is not JSON (bytes that are not UTF-8 included), has a top level that is not an object, a
  `sets` that is not a list of objects, or another or no model generation; and any `OSError`, `ValueError`,
  `KeyError` or `TypeError` that `Reference.load` raises while reading a set (for example a set without a name) is
  turned into one too. Content that `Reference.load` reads without one of those errors is NOT validated further: a
  malformed set may be read as given (sample ids given as text are read as their characters; a falsy `lines` or
  `pairs` is read as an empty table) and pass the run-start check, or fail later with another error (at S3b the
  batch then logs that the HC0 interface was not written). References are written by the reference builder, which
  writes no such set. A file nested too deep for the JSON reader raises `RecursionError`, not `HC0Error`.
- `reference --lines REF --rows-from NAME RUN ... --declared gate_area=1,vk=1,tier=1,assoc=1` builds REF2, the
  R-reading carries. It refuses a set whose recorded switch state differs from `--declared`. It reads each run's
  recorded switches (`rows_of_run`: `batch_summary.json["halclusters"]["switches"]`) without retro's validation
  (`run_switch_state`, `switch_state`): a `halclusters` block or `switches` value of another shape is not refused
  as garbled with `HC0Error`. An empty one (`""`, `[]`, `0`, `{}`) reads as "the run recorded no HC0 switch state";
  a non-empty block that is not an object raises `AttributeError`. A recorded state is not held to `switch_state`'s
  rule: `add_carries` reads it with `dict()` and compares it with `--declared` key by key as text, so a malformed
  value may be read as a state (a list of (name, value) pairs), refused with `HC0Error` as differing from
  `--declared`, or raise another error (`ValueError`, `TypeError`).

---
## 8. Switches

| switch | rule | carrier | default in this release |
|---|---|---|---|
| `hc0_routes` | routes SP2 / V4 / weak (R1) | level option | `off` |
| `hc0_rownull` | the weak route's reading | level option; `ROW_NULL_READING_DEFAULT` | `a_class` |
| `hc0_vk` | VK, level side | level option | `off` |
| `hc0_step1` | R2 | level option | `off` |
| `PEAKY_HC0_VK` | VK, assignment side | env; recorded in `batch_summary.halclusters.switches` and the replay state | `0` |
| `PEAKY_HC0_TIER` | R3 | env | `0` |
| `PEAKY_HC0_ASSOC` | R4 | env | `0` |
| `PEAKY_POOL_GATE_AREA` | P | env | `1` |

How the switches are read:
- Env values are explicit `"0"` / `"1"`. Unset or empty means the module default. Any other value (for example
  `PEAKY_POOL_GATE_AREA=yes`) is refused once, at run start, before any work: `halclusters.check_switches` runs first
  in `assign_batch.run`, `pipeline.run_batch` and `pipeline.run_pooled_batches` and raises one `ValueError` naming
  every bad variable and the allowed values; it then refuses a `PEAKY_HC0_REFERENCE` of another model generation,
  or that cannot be read (section 7). An unexpected value is never read as on or off. S1's skip and error
  records never raise on such a value: they record it as `invalid '<value>'` (`halclusters.switches_record`).
- The level options are recorded in `batch_summary.level_options` and in relevel records. The four new keys
  (`hc0_routes`, `hc0_vk`, `hc0_step1`, `hc0_rownull`) are written by every run and every relevel, so a relevel of
  a run made before them writes `level_options` with ten keys where the run had fewer. `reporting.reviews.SEEN_KEYS`
  includes `level_options`, so every stored review of that run reads stale after such a relevel, although no level
  moved, until it is recorded again (the same effect as the `rule` key).
- The existing options `row_open` (`on`) and `hc0_g6` (`require`) still apply on top: `row_open = off` opens nothing.

Default flips:
- A default flip of an env switch bumps `halclusters.__version__`.
- `G6_PASSED` gains the new `(version, switch state)` only after the table checks pass on tables written in that state.

**What each rule does when OFF:**

| rule OFF | consequence |
|---|---|
| R4 (`PEAKY_HC0_ASSOC=0`) | a target with a kept co-present parent at +HBr / +HCl / +Br2 is held: no row, no level |
| R3 (`PEAKY_HC0_TIER=0`) | a whole-cluster row carrying P or I stays Candidate under the mono-isotopic rule |
| VK (`PEAKY_HC0_VK=0`, `hc0_vk=off`) | a whole-cluster target above the (H+X)/C upper bound is not committed, and does not pin in an opened space |
| R2 (`hc0_step1=off`) | competitors of another halogen set stay in step 1, so such a row reads 5a |
| R1 (`hc0_routes=off`) | the `/2` logic: the element-wide R-tw `row_level_ub95`, with Br on a whole-cluster target only. The associated-line refusal still applies: on a table that carries `associated_with` (a `/3` table), a line with it opens nothing, routes on or off (a `/2` table has no such column, so `/2` results are unchanged) |
| P (`PEAKY_POOL_GATE_AREA=0`) | a finished pool's isotopologue gate is skipped ("no peak areas"), as before P |
