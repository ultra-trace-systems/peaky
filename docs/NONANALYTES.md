# Non-analyte ions, the stamped-series budget and the post-merge batch rules

`peaky/batch/r3.py` runs two steps in `assign_batch.run`; a failure in either never fails a batch.

## 1. After the residual stage (`r3.after_merge`, at `# ---- write the run`)

* **Off-track stamp guard (Orbitrap class).** Switched on here, so the stamp residual selection read is
  untouched; the batch is re-stamped once. A merged analyte row with an ion formula stamps only the candidates of
  a track (tracks split at half a FWHM) whose weighted mean lies within max(half a FWHM, 3 sigma) of its theoretical
  ion m/z; a line is kept or left whole. With `--rolling-centre` the guard is off (logged, recorded).
* **Isotope-line withdrawal.** A reading that is the 13C / 2x13C / natural 15N / 18O line of
  a taller trace is withdrawn (drop log, `r3_withdrawals.csv`) when every clause holds:
  1. *Atom counts.* The ratio fits the atom counts the parent can have: the parent's formula, or, for an
     unformulated parent, the carbon / nitrogen / oxygen range over every C/H/N/O/S ion (N <= 4, S <= 2; on a 15N
     profile up to two labelled N, each with at least three O: a labelled N arrives as nitrate) within the position
     window of the parent's mass (`isotrace.composition_bounds`). A parent no such ion fits has no bound and is not used.
  2. *Read range.* Predicted ratios are multiplied by the batch's own read / natural range (`isotrace.read_range`):
     for every stamped M0 whose formula predicts a 13C line, the median of h(m + 13C) / h(m) over the spectra
     holding both, divided by the natural ratio; values outside 0.3-3 are blends and left out; the range is the
     central 99 % (0.5-99.5 % quantiles) over those ions, its upper end at most natural (a clean line does not
     read above natural; a higher quantile is made of blends), and the centre their median. Field batches read
     0.39-1.0 of natural, weak lines lowest. Fewer than 20 such ions: the fallback 1/1.5 .. 1.5 with centre 0.92.
     (A range read at the line's own height was tried and reverted: in a 12-batch
     replay it switched the rule off in one urea batch (2 decoy hits, bound 6.8 %) and lost 8 true withdrawals in the urea
     batches. X3 below uses that height-dependent range, `isotrace.range_at`.)
  3. *The parent's own pattern.* A 13C line at ratio k implies n = k / (R13 x centre) carbons, so the parent's 2x13C
     line must be at n(n-1)/2 x R13^2 (0.5-2x) wherever that stands above 3x the edge in at least 30 spectra; a
     2x13C reading needs the parent's 13C line, at the matching carbon count.
  4. *Ratio test.* `ratiotest.proportional` passes (never untestable), AND the slope lies in the two-sided range of
     the batch's own committed 13C pairs (`Tolerance.beta_lo .. beta_hi`, their 2.5 % and 97.5 % quantiles, 3 se on
     top): a bright parent compresses, so its line grows faster than it (slope 1.1-1.8) but never much slower.
  5. *Own 13C line.* A row that shows its own 13C line at its own carbon count (0.5-2x) is exempt.
  6. *Protection.* A row Assigned in 3 or more files is withdrawn only when the parent is a stamped Assigned M0.
  Position: the parent is the tallest peak at m_R - spacing within 3 sqrt2 sigma (the batch's measured mass
  scatter) in each spectrum, taller than the row (median), and the row and its parent share at least 30 spectra.
  Decoys: the same test at 92 relation-clean offsets (5-60 mDa). The peaks of a withdrawn reading do not fall back
  to "unassigned": the final labelling (rule `withdrawn isotope line`; no second gate, the withdrawal's own gate
  holds) gives them the origin `isotopologue`, the basis "<spacing> line of another trace (withdrawn reading)" and
  `origin_parent` = the parent trace's m/z with its ion formula, or "no formula". Which peaks: (a) every peak the
  withdrawn reading held as its M0 on the stamp the withdrawal was decided on (`after_merge` lists them in
  `r3_withdrawn_peaks.csv`, by sample and m/z), wherever they sit; (b) every peak within the withdrawal's own
  position window of the withdrawn m/z (3 sqrt2 sigma; half a line width without a measured sigma). Unknown peaks,
  and peaks the re-stamp stamped `artifact` (a per-file ringing flag is no reading; the withdrawal is the
  better-founded explanation). The re-stamp's iso_child peaks of the parent are readings and are not touched.
  Peaks the withdrawn formula alone predicted (its own iso_child lines, e.g. a 34S line of a sulfur formula that
  was really a 13C line) are not relabelled: `r3_withdrawals.csv` records per withdrawn row `peaks_m0`,
  `peaks_iso_child` and `iso_child_unstamped_after` (those left with no stamp after the re-stamp).
* **Plume-solvent clusters (the association model).** The line at parent + solvent is tested over the
  whole batch against h = k h_parent h_solvent. Supported when every clause holds:
  1. present in >= 80 % of the spectra where the prediction is >= 3x the noise edge, and there are at least 5 such
     spectra (5 of 5 seen bounds the sensitivity at >= 55 %, 95 %; the bound is written with the record);
  2. present in <= 2 % of the spectra where the prediction is below edge / 3 WHILE THE PARENT IS AT OR ABOVE ITS
     MEDIAN, at least 50 such spectra (the solvent's absence, not the parent's, must explain the line's absence);
  3. k x the solvent ion's 95th percentile <= 0.5 (a cluster is a fraction of its parent);
  4. k within 10x of the batch's geometric-median k over the lines passing 1-3, and AT LEAST TWO such lines (a
     lone line has no band and is not supported).
  Parents: Assigned merged rows on `[M+H]+` and `[M+NH4]+`, each at its median stamped height; k needs at least 4
  detections of the line in spectra holding parent and solvent.
  The within-episode clauses of `episode_evidence.read_solvent_clusters` (gain of r over the solvent alone, parent
  CV) cannot be met by a flat parent; these can. Two nulls: shifted positions (82 offsets), and DECOY SOLVENTS: the
  same test with up to 12 other bright Assigned species (plume-like ones first) as the "solvent" at parent + their
  own mass. The shifted positions alone under-sample coincidences 20-30 fold, because parent + solvent is a real
  formula difference. The record states the false share from the decoy solvents (passes per tested line x lines
  tested with the real solvent / supported lines, with its 95 % bound). A Candidate row for an unknown trace is
  created only where that bound is <= 5 % AND the shifted-position gate holds too (with no decoy solvent to try:
  no row); it carries `evidence_record_id`.
  Otherwise the rule writes evidence only. An EXISTING row keeps reading and tier; it receives the record in the
  column `solvent_evidence` only when it carries THIS cluster reading and the test gave an answer (supported or
  refuted): never a row under another reading, never an untestable line. `r3_solvent_clusters.csv` lists every
  line tested and what a tier-following rule would do (`tier_if_followed`) without doing it.
* **15N pool (15N-nitrate profiles).** An unknown 15N analogue of a committed N-species that follows the
  batch's H15NO3 / H14NO3 ratio becomes a Candidate row, read primarily as the H15NO3-ligand cluster of the N-free
  neutral (`[M+H^NO3+^NO3]-`) with the covalent 15N reading as the open alternative; never on a reagent library
  position; no evidence level.
Existing merged rows keep their tier; new rows are Candidate.

## 2. On the final stamp (`r3.finish`)

Labels UNKNOWN peaks (and `artifact` stamps on reagent library lines) in new columns `origin` (reagent /
isotopologue / artifact), `origin_basis` (added reagent / source ion / suspected reagent / reagent isotope line /
side band / harmonic n=...), `origin_rule`, `origin_parent`. `role`, `ion_formula` and `tier` are never written; an
M0, iso_child or reagent stamp is never touched. Reagent ions are a separate class outside the evidence-level
ladder. Rules: the profile's batch library (`reagents.batch_library`) and its isotope lines and 14N impurity twins
(annotate-only where the twin is a reading; a library ion with an element peaky has no isotope table for -- the
`LUMO_neg` electrode metal oxides, whose isotopologues are library rows of their own -- predicts no lines. On
`LUMO_neg` the basis is: fluoranthene-. added reagent, air-plasma anions and metal oxides source ion, the
fluoranthene-derived and discharge anions suspected reagent); then, on the Orbitrap class, in this order:

* **Line-shape satellites.** The unknown traces close to a bright parent sit on one lattice of FREQUENCY
  offsets: a side lobe of the Fourier-transform line, and a side band of a fixed modulation frequency, lie at a
  fixed frequency offset, and with m ~ f^-2 that is dm ~ m^(3/2). So dm / m^1.5 is the same number at every parent
  of a batch (not the offset in fitted line widths: the width model's exponent is 1.48-1.52). The parents are
  AGC-held (flat within a few percent), so "tracks its parent" and "only above a saturation height" cannot be
  tested; position can. An unknown trace at x line widths from a parent (1.5 <= |x| <= 150, at most 1 % of it) is
  labelled when BOTH hold: (mirror) a non-reading trace sits at -x within 0.15 line widths about the same parent;
  (lattice) its |dm / m^1.5| is occupied about another bright parent (a non-reading trace, either sign, within
  0.15 of the first parent's line widths, the same relative height within 3x), or its pair belongs to a periodic
  comb of the parent: at least 4 mirror pairs chained at one or two periods (the parent's median spacing of
  consecutive pairs, 0.8-1.3 line widths). A stamped reading never witnesses. A matching offset at another parent
  WITHOUT a mirror is not labelled.
  Definitions. A *parent* is any trace (any role) with median height >= 100x the batch's median noise edge, present
  in at least half the spectra. A *candidate* is a trace with at least half its peaks unknown; a *witness* is any
  trace that is not a stamped reading (unknown or `artifact`-stamped) and that no earlier rule labelled. Traces
  join at half a line width and need 30 spectra. One parent per trace: the brightest parent it is confirmed at.
  The comb clause also takes pairs one or two periods beyond a tooth.
  Gate, per parent, and NOT a decoy rate: the unrelated lines in the parent's own window are at most
  (unconfirmed candidates) / (1 - coverage), where coverage is the share of the window in which a line dropped at a
  random offset would be labelled by the forest that is there (mirror and lattice; the relative-height clause is
  ignored, so coverage is an upper value); the expected false labels are at most coverage x unconfirmed /
  (1 - coverage), and a parent is kept when that is at most 5 % of its labels. The record carries `unconfirmed`,
  `coverage`, `expected_false_max`, `false_share_max` and the exponent scan (cross-parent matches at exponents
  1.40-1.60; it peaks at 1.5 where the parents are far enough apart in mass).
  Known limits (not fixed): the bound is an expectation and falls to 0 in a window with no unconfirmed
  candidate; there is no co-variation clause. A follow-up version (sparse window not testable, a 95 % Poisson
  bound on the unconfirmed count, a co-variation clause against decoy parents) was replayed and reverted: the
  gate then rejected every parent in two nitrate batches and 49 labels of reference instrumental lines were lost.
  Labels lost to the lattice requirement (about 11 of the 37 labels it removed are mirror
  pairs on no lattice in their own batch but within 1 % of a frequency offset kept in ANOTHER batch). They are not
  recoverable under this gate inside one batch: a single run has no other batch's lattice. An instrument-wide
  lattice (a stored table of the frequency offsets kept in other batches, with its own coverage term in the same
  gate) would make them testable; it is not built (it needs cross-run state).
* **Side bands**, on what the line-shape rule left: a mirror pair (mirror window max(3 sqrt2 sigma, 1.25 line
  widths)) whose two halves are WITHIN 5x IN HEIGHT (the two halves of one modulation are equal to first order) and
  co-vary (ratio test passes, or co-present in >= 90 % of the spectra holding either with log heights correlated
  at >= 0.5). Decoys: the mirror moved by 3-22.5 line widths.
* **One-sided side bands.** One unknown line within 12 line widths of a parent, at most half of it, read only
  when (a) there is a STATED REASON for the missing partner: the mirror position is outside the scan range, or a
  brighter line sits on it, or a partner at 1/5 of the line would be under 3x the batch's median noise edge; (b) the
  line is not on an isotopic fine-structure offset of the parent (17O-13C, 2H-17O, 2x13C-18O, 2H-13C, 18O-13C15N,
  13C-15N, 17O-15N, 2H-15N): such a line is another isotope line of the same species and co-varies by nature;
  (c) the ratio test against the parent passes (the parent must vary) and (d) log heights correlate at >= 0.9.
  Decoys: the same test in the window moved by 1..100 window widths, skipping windows that hold a mass relation of
  the parent. No field case in the 12 reference batches: the rule reads nothing there.
* **Harmonics**, as before.
* **Isotope lines of a trace (X3)**, last, on what every other rule left unknown (it changes none of their
  witnesses). Two classes, each gated on its own decoys: (1) *formulated parent*: a stamped M0 ion's single
  substitutions 13C, 15N (natural N only), 2H, 17O, 33S, 29Si, 18O, 34S, 30Si, 37Cl, 81Br -- only elements in the ion
  formula; 33S / 29Si and 37Cl / 30Si cannot be resolved and keep the larger expectation -- at n atoms x the
  natural ratio; this takes the fine-structure lines the stamp does not predict (33S, 2H, 17O), lines under its
  0.1 % floor and lines that failed its per-spectrum window; (2) *unassigned parent*: the 13C line of an unknown
  trace, the carbon range from its mass and mass defect (`isotrace.composition_bounds`, as the withdrawal). A candidate is an
  unknown trace (30 spectra) whose median m/z lies within 3 sqrt2 sigma of the parent's median m/z + the spacing,
  shorter than the parent; the median of h_line / h_parent over >= 30 shared spectra lies in the bound times the
  batch's read / natural range at the line's height (as the withdrawal's clause 2); for class (2) the parent's own 2x13C line
  must agree where it is detectable (as the withdrawal's clause 3); and in time the ratio test passes with the slope in the
  batch's two-sided 13C range -- or, where the parent does not vary enough to test (untestable), the line is present
  in >= 80 % of the spectra where it is predicted >= 3x the edge (at least 30 such spectra). A ratio test that FAILS
  is never overridden. One label per line (a formulated parent first, then the tallest parent). Decoys: the same
  test at the spacing + the relation-clean offsets of 5-60 mDa (per class: offsets clean of every spacing the class
  uses); a class is off in the batch unless the 95 % false-share bound is <= 5 %. Labels: origin `isotopologue`,
  basis "<spacing> line of <ion formula>" or "<spacing> line of an unassigned trace", rule `trace isotope line`,
  `origin_parent` = "<parent m/z> (<ion formula> | no formula)". No formula is claimed for either trace. Each label
  has an evidence record (contract 1 columns) in `r3_trace_isotope_lines.csv`: `evidence_type isotope_line`,
  `subject_kind trace`, `reading none`, `result passed`, `sense confirm`, `judged_on link`, the gate id
  (`trace_isotope_line.formulated_parent` / `.unassigned_parent`), and the numbers (ratio, bound, implied carbon
  count of the parent, path, slope, presence).

The side-band and one-sided rules are gated PER PARENT with decoys. The decoy offsets run +d1, -d1, +d2,
-d2, ...; they are split by PAIRS: offsets 0, 1 select, 2, 3 confirm, 4, 5 select, and so on, so each half holds
both signs and the whole range of distances. The selecting half keeps the parents whose own true hits beat their
own decoy hits; the confirming half tests the kept family (a parent is never vouched for by the decoys that
selected it). The whole-batch gate is still written to the record (`batch_wide`), not used.

## Gates

Every decoy-gated rule is re-run at decoy positions that reproduce no real mass relation
(`nonanalyte.clean_offsets`). D decoy hits over n offsets bound the chance hits per rule copy at
chi2_0.95(2(D+1)) / 2n; a rule is accepted in a batch (or for a parent, then for the family) when that bound is at
most 5 % of its true hits (`nonanalyte.gate_record`, `gate_per_parent`); the record carries `false_share_ub95`.
Two rules do not use this gate alone and say so in their records: the line-shape rule (bound from unconfirmed
candidates, above) and the solvent association (decoy solvents, above). The withdrawn readings' peaks take no
second gate: the withdrawal's own gate holds.

## Neighbour fields of the unknown traces (X4; record fields only, no rule, no label)

`trace_neighbours.csv`, written with the batch-rule tables on the labelled stamp: one row per CONSIDERED unknown trace
(no role, no origin; S/N >= 5 in at least one spectrum; half-line-width join), keyed by its m/z span. Two facts a
reviewer needs before reading the trace's isotope tests or its mass error:
* *position crowded by X*: a centroid-shift study's crowding definition (a guard that was not adopted as a
  rule): a foreign line of at least 0.5x the trace's median height within 2.5 line widths. Columns
  `crowded`, `crowd_mz`, `crowd_ratio`, `crowd_widths`, `crowd_ident` (ion formula, isotope label, origin basis or
  role of the neighbour). Recorded on both instrument classes.
* *mass disturbed by neighbour*: the strongest line within 6 line widths (at least 0.3x the trace; the shift
  study's neighbour), its ratio, distance and side, and the centroid shift a shift study MEASURED for that geometry on
  Orbitrap (one urea-reagent Orbitrap campaign batch, isotope lines of reference ions, local baseline: median shift toward the neighbour with its 95 % bootstrap
  CI, e.g. +0.155 ppm [0.111, 0.251] at 3-10x and 1.5-2.5 widths; the study notes its selection of reference ions makes these a
  lower bound). `mass_disturbed` = yes where that CI excludes zero, no where it includes zero (and for a trace with
  no neighbour), `not measured` where the bin holds fewer than 5 lines, `not run` off the Orbitrap class (no shift is
  measurable on a TOF). `shift_mz_ppm` is the expected shift signed in m/z.
The header (`r3_record.json`, `neighbours`) states the definitions and counts. These fields feed the evidence and
unassigned records; nothing reads them as a rule.

## Tables (`tables/`)

| table | content |
|---|---|
| `budget_ts.csv` | peaks and summed height per stamped-peak class (origin-aware) |
| `unassigned_traces.csv` | persistent unknown traces (half-FWHM join): presence, heights, hourly cv, behaviour, best co-varying ion |
| `ratio_calibration.csv` | the batch's 13C/12C pairs through the ratio test, with heights |
| `r3_record.json` | noise curve, tolerances, counts |
| `nonanalyte_ions.csv` | every library / isotope / twin / withdrawn-isotope / line-shape / side-band / one-sided / harmonic / trace-isotope line tested, with status and impurity share |
| `nonanalyte_record.json` | per-rule gate records (per parent for the side-band-like rules), the impurity f and its source ion |
| `stamp_offtrack.csv` | rows whose anchor or winning track sits away from theory, or with no eligible track |
| `r3_withdrawals.csv` | isotope-line withdrawal candidates and actions, with the ratio bound, where it comes from, the line height and the read range used there, the implied carbon count and the parent-pattern state; for a withdrawn row its M0 / iso_child peak counts |
| `r3_withdrawn_peaks.csv` | the withdrawn readings' own M0 peaks (sample, m/z) on the stamp the withdrawal was decided on |
| `r3_trace_isotope_lines.csv` | X3 evidence records of the lines labelled as a trace's isotope line |
| `trace_neighbours.csv` | X4 neighbour fields of every considered unknown trace |
| `r3_solvent_clusters.csv` | every parent + solvent line tested: k, sensitivity, false-presence rate, what the stamp calls the line, the evidence record, `tier_if_followed` |
| `pool15n.csv` | 15N-pool candidates |
| `r3_after_merge.json` | merged-ledger rules' gate records and the guard state |
