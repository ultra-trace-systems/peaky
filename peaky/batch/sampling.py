"""Which real samples get assigned for a batch: greedy PRESENCE SET-COVER.

`assign.run` scores ONE sample at a time (match_compounds is per-sample; a
synthetic union spectrum cannot be scored), so a whole-batch ledger is the merge
of a small subset of per-sample assignments. The merge has no prevalence filter:
a compound is in the ledger iff some ASSIGNED sample contained it. Selection is
therefore the whole recall story -- an analyte present in samples that were never
assigned is simply missing.

THE RULE (2026-09-12, replacing the time-grid+max-TIC and brightest-arg-max
selectors):

  * Universe = the batch's m/z bins (`timeseries.build_matrix`) that are PRESENT
    in at least `min_prevalence` (2) samples. No height floor anywhere: the
    peak picker's own detection edge varies ~1000x between instruments and
    modes (TOF 0.8 cps vs a reagent-in-range Orbitrap mode 800 cps), so any
    absolute cps floor is a no-op on one mode and blinds another. The prevalence
    gate is the noise filter and has no units.
  * Greedy: each pick is the sample that holds the most NOT-YET-COVERED universe
    bins. Presence cover is submodular, so plain greedy is near-optimal and can
    trade redundancy (two near-identical rich samples are not both taken). A
    time grid / max-TIC add nothing: the clock is uncorrelated with the air and
    the first greedy pick is already the sample carrying the most distinct bins
    (the objective is that COUNT, never brightness -- 'richest' below means
    total ion current and ranks the pads only).
  * Stop on MARGINAL GAIN: once `k_min` (6) samples are taken, stop when the
    next sample would add fewer than `min_gain` (0.5 %) of the universe. `k_max`
    (30) is a wall-clock budget only; a run that hits it is flagged
    (`stop_reason == 'k_max'`) because it means the batch was still gaining.
    A coverage-target stop is broken both ways (trivially met with a floor,
    never met without one), so none exists.

Measured on a pooled 5036-sample field-campaign table (the numbers are
docs/SAMPLING.md section 7; keep the two in step): this lands at k=15 and holds
94 % of the rare (<5 % prevalence) ledger ions of a dedicated sub-batch run, vs
54 % for the old 6-sample time grid and 91 % for the 12-sample arg-max cap
(which never reached its coverage target on any real batch). A single greedy
over a pooled multi-batch table also does NOT starve quiet groups (per-group
coverage 87-93 %), so pooling uses the same selector; per-group achieved
coverage is recorded when `group_col` is given.

THE RESIDUAL STAGE (2026-09-13, `residual_universe` + `select_residual_cover`).
HISTORY: the paragraph below is the stage as first built (bins, a 5x-edge floor,
a 10-file budget). Since the coverage rule the universe is THE COVERAGE RULE's
(below): bright units (S/N >= 5) not HELD (bright AND admissible in one row of
a selected spectrum), prevalence >= 1, no budget; a sample counts for a target
through ONE row that is bright, >= 50 % of the target's maximum S/N and
admissible by its file's own rule. The stamp and the sidelobe tiers stand as
described here.
The cover stops on marginal gain, so a tail of universe bins is never in any
assigned file -- on a 6154-sample field campaign 18 % of 4702 bins, almost all
of it the noise-edge tail (median campaign maximum ~2x the picker edge), but 36
of those bins reach 1-3.4 kcps somewhere, and nothing in that tail can ever
enter the ledger because no assigned file contains it. After the cover's merge
and stamp, a second, TARGETED selection runs over the bins that are (a) absent
from every assigned file, (b) unexplained by the whole-batch stamp (so an
isotope satellite of an assigned ion is not re-targeted) and (c) bright
SOMEWHERE: at least `RESIDUAL_MIN_X_EDGE` (5) x that sample's own noise edge (an
absolute cps floor can override). Each such bin must be assigned where it is
bright, so a sample counts for a bin only where the bin stands at
>= `RESIDUAL_FRAC_OF_MAX` (50 %) of its own campaign maximum (and above that
sample's admission gate); the greedy cover over that relation stops at
`RESIDUAL_K_MAX` (10) picks or when the next sample adds no bin. A candidate that
is the FT ringing sidelobe of a saturating neighbour is not worth a file: the
per-file cleanup would only label it an artifact. Its tier is read the way
`timeseries.flag_sidelobe_channels` reads a channel -- a parent within
SIDELOBE_DMZ (12 mDa) at >= 100x, and the candidate/parent height ratio LOCKED
across >= 20 shared samples (cv < 0.08) -- and a confirmed sidelobe is dropped;
one that only meets cleanup's static rule in the sample where it peaks, with too
few shared samples to test the ratio, is kept as a SUSPECT and covered last (a
clean bin outranks any number of suspects), since a real ion that merely sits
near a bright peak does get assigned. Measured on the
campaign above: the 36 bright bins needed 21 samples at 50 % of their maximum,
and assigning them gave 6 Assigned + 10 Candidate + 8 isotope satellites of
already-assigned parents + 1 sidelobe + 11 unexplained -- the bright end of the
residual, at a cost bounded by `RESIDUAL_K_MAX` files.

THE EPISODE STAGE (`episode_universe` + `select_episode_samples`; its "x edge"
bars read S/N since the coverage rule: 3x edge -> EPISODE_BRIGHT_SN 3, 5x edge -> BRIGHT_SN 5,
THE COVERAGE RULE below). A short
bright episode -- a plume over a few spectra -- holds bins the cover counts once:
one file covers them, and the marginal-gain rule never asks for a second. Its
evidence (the 13C line, the adduct partner, a second file agreeing) then rests on
whichever single plume spectrum the cover happened to take. Right after the
cover, on the same bins (`timeseries.bin_ids` at the batch tolerance):

  * EPISODIC bin: present in `EPISODE_MIN_N` (3) <= n <= max(`EPISODE_MAX_N`
    (19), `EPISODE_MAX_FRAC` (1 %) of the samples) samples, with a LIFT >=
    `EPISODE_MIN_LIFT` (5) -- its maximum over the bin's baseline, the median
    over EVERY sample of the bin's height there or, where it is absent, that
    sample's noise edge. An episodic bin is in at most max(19, 1 %) samples, so
    in a batch of more than 38 samples this median is the batch's edge level and
    the lift is the maximum over the typical edge (the bin's own heights where
    present never set it there; they do only in a small batch). This one rule
    stands for the two of the episode spec ("the median where present, or the
    batch baseline where absent elsewhere"): read literally, that gives 235
    episodic bins in 66 episodes on 36 field batches against this rule's 736 in
    140 (a plume recurring at a similar height counts here, not there) -- and
    a peak at S/N >= `EPISODE_BRIGHT_SN` (3; the bar was 3x that sample's
    noise edge before the coverage rule).
  * EPISODE: time overlap. Each episodic bin's RUN is the stretch of
    time-ordered samples around its peak sample in which it is present, one
    missing sample allowed; runs that overlap or touch (one gap allowed) are one
    episode. Recorded: start, end, peak sample (the sample holding the most of
    the episode's units at S/N >= 3, then the largest summed S/N), n_bins,
    max_sn.
  * THE COVERAGE RULE (selection): every episodic unit whose peak reaches S/N
    `BRIGHT_SN` (5; the bar was 5x the edge before the coverage rule) QUALIFIES and has its own
    peak spectrum selected; an episode holding one also gets its peak sample and
    up to `EPISODE_NEIGHBOURS` (2) neighbours -- samples inside the episode in
    which >= `EPISODE_NEIGHBOUR_FRAC` (50 %) of its units still stand at S/N >=
    3, nearest the peak first. There is NO budget: the stage guarantees the
    coverage of every qualifying unit, not a cost (wall time is spent as the
    batch needs; what it leaves, the residual stage takes). The cover's files are
    free. `k_episode_max` (`K_EPISODE_MAX`, default None) is an optional safety
    cap: the order is then every episode's peak sample, every qualifying unit's own
    peak sample, then the neighbours, episodes by descending max_sn, and a cap
    that leaves a wanted file out is flagged as `k_max` is (`stop_reason ==
    'k_max'`, `episode_budget_warning`) -- the rule then does not hold. The picks
    are outside the cover's `k_max` / `min_gain` and are assigned with the cover's
    files (selected_samples.csv role 'episode'); the residual stage that follows
    reads them as assigned.
  * ROW FLAG: in every file an episode wanted that is selected (its own pick or a
    cover file), the per-file ledger rows on an episodic bin carry `episode =
    True` (`episode_row_flags`); the merge carries it to the merged row and the episode evidence
    (batch/episode_evidence.py) and the unidentified-lines table read it.

THE POOLED EPISODE STAGE (`pool_episode_universe` + `select_episode_samples(group_of=)`).
`peaky pool` assigns one presence cover over several batches of one chemistry (one group
per batch). Its cover takes a plume's bins once, like a batch's, and the residual stage's
targeted picks search only their target units (assignment/targeted.py, THE MERGE SCOPE),
so a short bright plume of one group was read in one or two files of the pool where the
group's own batch, whose episode stage picked the plume's peak file and neighbours, read
it in five. The pooled stage runs right after the pool's cover, before the first
assignment: each group's rows get the batch's episode universe (`scope` 'group': the
group's own samples, time order and presence bound, so each group stands for its batch;
the units, their width model and the brightness verdict are the pool's, so a group's
count can differ from its own batch's near a bound), and the whole pool one more over the units no group holds ('pool': an
episode no single group holds in `EPISODE_MIN_N` spectra, or one that crosses groups;
'both' runs the two). The default is 'group': the pool pass counts presence over the
whole pool, so a line in two spectra of each of two groups is 'episodic' there though no
batch would call it so (on the two-group test pool the pass added six such pair lines'
files beside the plume's two); it is there for a plume that crosses groups. The picks follow the batch's rounds over every
group's episodes together (every peak sample, every qualifying unit's own peak sample,
then the neighbours, episodes by descending max_sn); `K_EPISODE_GROUP_MAX` caps the files
added per group and `K_EPISODE_MAX` the pool's total, both None by default (each group as
its batch). The picks are assigned and flagged as a batch's episode picks are (role
'episode', the `episode` row flag, their targets = the units they newly hold plus their
episodes' units); the record adds each episode's `group` and `scope` and the per-group
counts (`by_group`; a pool-pass episode has no group, so no `by_group` row counts it, while
its picks count in the group of the picked sample). The row flag in a pool reads unit
membership (a pool's series has no peak ids): a resolved neighbour inside an episodic
unit's span in an episode file is flagged too. With the stage off the pool is the pool without it, byte for byte.
The pooled stage is OFF by default (`EPISODE_POOL_DEFAULT`; `peaky pool --episodes` opts in): on a campaign
pool with the evidence top-up on it added files but none of the level gains. `peaky batch` keeps its stage
on (`EPISODE_DEFAULT`).

THE COVERAGE RULE (2026-11-15, revised the same week). Every unit -- observable with a trusted width model,
else 6 ppm bin -- that reaches S/N >= `BRIGHT_SN` (5; `brightness`, the line
scorer's S/N) in ANY spectrum is HELD or named with the reason it is not. HELD
= bright AND ADMISSIBLE in ONE row of a selected spectrum: admissible by the
file's own admission rule, `admission.admit_labels` (height >= the file's gate
OR S/N >= the bright bar OR persistence), the SAME function the file's run
admits by (`admissible_rows`, `file_gate_cps`; assign.run stamps the row's
S/N as `brightness_sn` with `ledger_brightness`, this module's policy) -- so
a held unit is one its file searches. (The rule first counted "bright in an
assigned spectrum" as held, the rule scorer's v3 'held'; on the TOF campaign
the batch-derived gate, 20x the edge, refused many such rows, so "held" and
"searched" disagreed. The rule then made admission additive in
brightness: a row at S/N >= 5 is eligible whatever its height.) `bright_rule`
builds the universe: prevalence >= 1 (one bright spectrum is enough, so a
single-spectrum unit enters and is tagged `single_spectrum`), each unit classed
by the FILES it is bright in, in time order (RULE_CLASSES: single; episode =
2..max(19, 1 %) of them with a run of >= 2, one gap allowed; persistent = the
rest; the scorer's classes); a time slice is its file (`file_ids`), so a unit
bright in a file's average and in its own slice is single. The stages read it
so:

  * the cover is unchanged (presence over the prevalence >= 2 universe, K_MAX
    beside its gain stop, the file averages only); K_MAX no longer bounds
    coverage: whatever the cover leaves, the residual stage closes;
  * the episode stage keeps its structure and reads brightness (the file
    averages only): an episodic unit is DETECTED at its peak at S/N >=
    `EPISODE_BRIGHT_SN` (3, the bar that was 3x edge; also the neighbours'
    bar) and QUALIFIES at >= BRIGHT_SN (the bar that was 5x edge). Why 3: the
    3-sigma detection limit -- an episode's units need to be seen in a
    neighbour, not to be bright there -- and it keeps the former 3 : 5 ratio
    of the two bars. "x edge" was S/N ~16 at 5x on the Orbitrap campaign and
    S/N ~2 on the TOF (BRIGHTNESS, below), so the stage now asks the same
    thing of both;
  * the residual stage targets every universe unit NOT HELD after the cover
    and the episode stage (present below S/N 5, or bright only in rows its
    file would not admit, does not hold it), unexplained by the whole-batch
    stamp and not a confirmed sidelobe; each is covered in a spectrum through
    ONE row that is bright, >= RESIDUAL_FRAC_OF_MAX of the unit's maximum S/N
    and admissible there (S/N and height are never a sample's best of each,
    read apart). `RESIDUAL_K_MAX` is None: an optional cap that binds is
    flagged as k_max is, and the rule then does not hold;
  * a unit not held at the end gets ONE reason (`REASONS`): cap_bound,
    sidelobe, explained_by_stamp, below_min_cps, no_bright_spectrum_assignable
    (bright only in rows its file's admission refuses: the height gate, the
    brightness path and persistence all say no -- with the brightness path on
    at the rule's own bar, only a run that switched the path off, or a cap
    below it, can give this), residual_stage_off, no_time_series,
    slice_needs_local_scoring (bright only in time slices, which cannot be
    assigned without the local scorer: PEAKY_LOCAL_SCORING=0 -- such slices are
    never picked). `coverage_rule_record` writes batch_summary.selection.rule:
    the universe by class, held after each stage (cumulative, by class), the
    spectra each stage added and how many of them are single-spectrum-only
    picks (`single_spectrum_only`, THE definition: every unit a pick newly
    holds is single-spectrum; the residual stage's selection attrs count with
    it too), the not-held units with their reasons (tables/rule_not_held.csv),
    `slices_incomplete` and an estimate of the extra spectra holding them
    would take (a greedy cover of their bright spectra, gate and frac_of_max
    ignored: an upper bound) at the run's measured wall per spectrum per job.
  * THE WHOLE UNIVERSE (`rule_units_table`, tables/rule_units.csv): one row per
    universe unit, held or not -- the join key between the selection's units
    and the traces of the unassigned record: who holds it
    (`held_by`, every selected spectrum in stage and pick order; a TARGETED
    pick only through a row on its target spans, the first step of its merge
    scope -- `pick_targets` hands each pick every unit it newly holds, so this
    names holders and never changes `held`), the first holder's stage,
    `targeted` (only targeted picks hold it), the not-held reason (copied from
    the record) and `stray_of`: a single within STRAY_HWHM (1.5) model HWHM of
    a persistent unit absent from its spectrum (the audit scorer's stray
    single; a trusted width model only).
  * ROW FLAG: every per-file ledger row on a single-spectrum unit carries
    `single_spectrum = True` (`single_spectrum_peaks`,
    `single_spectrum_row_flags`); the merge carries it to the merged row (any
    reading flagged) and the unidentified-lines table reads it.

Long files (batch/slices.py) join the RULE's table as virtual samples
BESIDE their file average (assign_batch.run). They are read only when the
residual stage will run, after the cover and the episode stage have picked,
and only for the long files where a slice could hold a unit the picks do not
(assign_batch._slice_candidates: a peak on no held unit whose file S/N x
sqrt(file length / shortest slice) reaches BRIGHT_SN -- the most a slice's
scaled S/N can be; every long file whose column is not the server's S/N),
with an estimate (files, peaks whose time series may need computing, server
time) logged and recorded before any read and no cap; a read that fails
leaves the rule on the averages and `rule_holds` False. A slice's brightness
follows its file's verdict (BRIGHTNESS), a slice the residual stage selects is
assigned from its own peak table at that brightness, and the merge keeps ONE
reading per file (assign_batch.align: the reading from the spectrum where the
ion is brightest; a slice never adds a file or a vote).

MEASURED WITH THE FIRST RULE, BEFORE ITS REVISION (held = bright in an assigned spectrum; the
run's admission gate bound the residual cover). On saved tables (no batch run; no
stamp -- the stamp needs a merged ledger, so 'explained' is not measured and
the residual stage targets an upper bound; the reference runs' own stamp as a
proxy in brackets):

                         Orbitrap campaign (1,991)    TOF campaign (1,611)
  universe (S/N >= 5)    3,527: 3,047 / 293 / 187     3,477: 2,090 / 216 / 1,171
    persistent/episode/single
  held after cover       2,966 (84.1 %), 13 files     1,645 (47.3 %), 30 (k_max)
  ... after episodes     3,073 (87.1 %), +16 files    2,129 (61.2 %), +124 files
  ... after residual     3,527 (100 %), +189 files    2,567 (73.8 %), +178 files
                         [3,401, 96.4 %, +108]        [2,449, 70.4 %, +126]
  single-spectrum-only   64 of the 189                73 of the 178 (12 of the episode files)
  not held               0 [126 explained_by_stamp]   910 no_bright_spectrum_assignable
                                                      [939 + 89 explained_by_stamp]

On the TOF the run's admission gate is 20x the noise edge (batch-derived), and
1,105 of the 1,348 targets are bright (S/N >= 5) only in spectra where they sit
below it: without the gate 762 residual files (555 single-spectrum-only) hold
every unit. The gate, not the selection, stopped the rule there -- hence the
revision's brightness path. With it, on a 60-spectrum slice of the TOF campaign
table (the run's 20x gate, persistence threshold 0.34): the path admits a median
67 more peaks per spectrum (q10-q90 39-91; 3,092 of the 4,053 at m/z 400-600,
707 at 600-800), every bright row is admissible, and no_bright_spectrum_assignable
falls 547 -> 0 (the rule holds, nostamp). The cost moves to the residual stage's
extra spectra, which the targeted assignment is for.

BRIGHTNESS (`brightness`, `BRIGHT_SN`; 2026-11-14, revised
the same day). The rule the stages are moving to: every peak that
reaches S/N >= 5 (`BRIGHT_SN`) in any spectrum is assigned. "x noise edge"
(height over the `EDGE_Q` quantile of the sample's heights) is not S/N and
differs ~30x between instruments, so a row's brightness is THE S/N THE LINE
SCORER WOULD JUDGE IT AT -- one definition for selection and scoring, imported
from io.local_scoring, never copied:

  * per spectrum (sample), `local_scoring.assess_snr` decides what the
    table's `signal_to_noise` column is (the scorer's own call, read through
    its batch view `assess_snr_batch`): a S/N when its MEDIAN WITHIN 25 Th
    m/z BANDS Spearman against height reaches `SNR_BAND_MIN_SPEARMAN` 0.65
    (its own constant), because a S/N is height over
    a LOCAL noise and on a TOF that noise falls ~55x across the m/z range; a
    file with fewer than 3 qualifying bands (or < 30 peaks) is not judged by
    its file-wide rho (the confounded statistic) but takes the batch's banded
    verdict (the median band rho of the batch's band-decided files), or,
    with fewer than 3 such files, keeps its server column unjudged;
  * 'server': the row's server S/N. A row of such a file WITHOUT a value has
    no S/N for the scorer either (it scores that line at NaN: S/N only widens a
    tolerance there) and is NOT bright. Poisson is not substituted: the scorer
    never computes it in a 'server' file, and on the one file table measured
    with gaps (79 % of 4,644 rows without S/N, all above m/z 1,011, at a
    median 1.6x the edge, packed ~1 FWHM apart: floor picks) the counting
    S/N would make none of them bright anyway (largest 0.07);
  * 'poisson_fallback': `local_scoring.poisson_snr(height, edge)` with the
    edge assess_snr returned -- exactly what the scorer scores the file at;
  * 'none' (the sample carries no S/N at all; the scorer runs without one):
    the legacy edge multiple, labelled (unit 'x_edge' for those rows), so a
    batch without any S/N still has a brightness; comparing it with BRIGHT_SN
    is the old 5x edge rule.

What this gives on the saved tables (measured before -> after the banded
test): an Orbitrap campaign batch is 'server' in all 1,991
files either way (file-wide Spearman 0.999, banded 1.000) with the same S/N
values, 88.5 % of 4.67 M rows at S/N >= 5. A TOF campaign batch went from
251 server / 1,360 fallback files (file-wide Spearman 0.39-0.52) to 1,611
server (banded 0.75-0.82, q10-q90): bright rows 5.8 % -> 34.4 % of 2.77 M,
bright observables 1,227 -> 2,404 of 14,347. Before, the fallback was no S/N
on that batch -- its heights are not counts (median 0.015, edge 0.0004), so
h / sqrt(h + edge^2) read a median picked peak at S/N 0.12; the record still
flags such a batch (`poisson_units_suspect`: the median picked peak of the
fallback files reads below S/N `POISSON_MIN_MEDIAN_SN` 1 -- a picked peak is a
detection) and keeps, for fallback files, their banded rho
(`poisson.spearman_within_mz_bands`). A 30-min TOF bench file stays 'server'
(file-wide 0.71, banded 0.99 over its 6 bands with a height spread).

The record (plain containers, batch_summary.selection.brightness) gives the
samples and rows per source, the bright rows per source, the server-file rows
without S/N, the deciding / file-wide / banded Spearman quantiles and how each
file was decided (`decided_by`). No pooled height/edge calibration is a
selection input any more.

OBSERVABLES (`unit_ids`, `timeseries.observable_ids`; 2026-11-14,
revised the same day). The universe's unit was the `BATCH_TOL_PPM` (6 ppm)
gap-rule bin. On a TOF (R ~ 7 700, HWHM ~ 65 ppm at m/z 200) one ion's
centroid wanders well past 6 ppm between spectra, so the gap rule splits it
into several bins and every stage counted one ion several times: the cover
chased its sub-bins and the residual stage targeted a sub-bin as "absent from
every assigned file" while the ion sat in one at the next sub-bin. An
OBSERVABLE is the same gap rule with the gap at max(`tol_ppm`, 0.4 x HWHM(m))
from the batch's measured peak-width model (`chem.resolution.Resolution`;
batch_summary['resolution'] is FWHM in Th = coef * m**exponent (+ offset), not
a resolving power): below 0.4 HWHM two picked peaks are one observable whatever
the fit (Cubison & Jimenez 2015) --

  * AND NO OBSERVABLE IS WIDER THAN ONE RESOLUTION ELEMENT
    (`timeseries.OBSERVABLE_MAX_FWHM`): the 0.4 HWHM gap is pairwise, and
    neighbours chain. On the TOF campaign batch the gap rule alone made 261
    observables wider than 0.5 Th (the widest 21.6 Th, m/z 1,038.7-1,060.3,
    479 bins, 11,353 rows) and 813 (18.7 %) wider than 2 FWHM -- crowded
    stretches where every spectrum's picks sit within 0.4 HWHM of the next.
    A group wider than FWHM(m) at its centre is split at its largest internal
    step that is also a `tol_ppm` bin boundary, recursively, until every piece
    spans <= FWHM(m); a piece that is one 6 ppm bin is not split by this rule.
    On that batch: 14,347 observables (11,888 in >= 2 spectra) instead of
    4,352 / 2,721; none wider than 0.5 Th but one; every piece wider than one
    FWHM (1,430) was a single 6 ppm bin (the 6 ppm rule chains too, in the
    same crowded stretches: up to 9.4 FWHM); 25,514 bins / 17,686 in >= 2;
  * CLUMPS ARE SPLIT INTO IONS (2026-11-14;
    ions over nesting). Of those wide single bins, 381 merged ions the picker
    resolves in every spectrum (a median 2.84 picks per spectrum, 6.5 FWHM
    wide, m/z 217-557) and held 62 % of the batch's rows: a pick of any ion
    inside covered the whole bin, so no ion inside could become a residual
    target. With the width model trusted, an observable may hold two RESOLVED
    picks of one spectrum in at most `timeseries.CLUMP_MAX_SHARE` (2 %) of
    its spectra; above that it is cut into ions
    (`timeseries.split_same_sample_clumps`): at the step separating the most
    such same-spectrum pairs, among those the one whose sides co-occur best
    in their spectra, then the lowest pooled density -- and only where the
    cut divides two ions (sides co-occurring >= 0.5 of independent presence,
    or a density valley), never through one ion whose centroid drifts (its
    sides would exclude each other). Recursively, bin boundaries or not:
    observables no longer nest 6 ppm bins;
  * TWO RESOLVED PICKS ARE >= 2 MODEL HWHM APART (`timeseries.CLUMP_MIN_SEP_HWHM`;
    2026-11-14; any instrument). The
    picker does not deconvolve: two equal Gaussians closer than ~1.7 HWHM
    give one maximum, so a closer same-spectrum pair is one ion read twice
    and never justifies a cut. A pick pairs with the nearest pick of its
    spectrum at >= 2 HWHM above it (a close pick between two ions does not
    hide them). The first version took 0.4 HWHM (the fit floor) as
    "resolved", and on the Orbitrap campaign batch 39 of the 60 cut pairs
    sat < 1.7 HWHM apart (median 1.44, from 0.57), at near-equal heights
    (median ratio 0.80), 1.7-6.7 ppm apart, clustered at m/z 250-280 and
    400-410 and present in every one of its 1,991 spectra -- most likely an
    axis / segment artefact reading one ion twice, and not ringing sidelobes
    either (those sit >= 100x lower);
  * on the TOF campaign batch (before -> after the 2 HWHM bar; no split:
    14,347 observables, 11,888 in >= 2 spectra): 15,670 -> 15,694
    observables (13,211 -> 13,235 in >= 2 spectra); of the 381 multi-ion
    clumps 372 are cut (all 381 at the 0.4 floor). The 9 left (m/z 154-403) are in every
    spectrum with 1.5-2.0 picks per spectrum 1.1-1.7 HWHM apart (median
    per clump; >= 2 HWHM in 0.1-1.7 % of spectra): the same picture as the
    Orbitrap doublets, one ion read twice by this rule. Rows that share
    their observable with another pick of their spectrum: 63.0 % (no split)
    -> 4.2 % (0.4 floor) -> 6.7 % (2 HWHM bar), the rise being those
    sub-2-HWHM pairs. 475
    observables (0.51 M rows) hold a >= 2 HWHM second pick in more than
    2 % of their spectra (564 / 1.93 M rows with no split): a minority
    neighbour inside the m/z range a persistent ion drifts over, which no
    m/z cut separates (a time-aware, trace split would). The widest unit is
    7.2 FWHM (9.4 with no split). The cover still hits `K_MAX` 30, at
    48.3 % of the 13,235 (42.6 % of 11,888 with no split; bins: 29.5 % of
    17,686); its 30 files share 24 with the no-split cover's (24 at the 0.4
    floor too), the residual stage (10 files, at its cap) targets 84 units
    (81 without the split);
  * on an Orbitrap 0.4 HWHM is ~1-2 ppm, the tolerance binds and the gap rule
    gives the bins; the clump split then cuts only 6 ppm bins holding two
    co-occurring picks >= 2 HWHM apart in > 2 % of their spectra. The
    Orbitrap campaign batch: 4,112 observables with no split -> 4,172 at the
    0.4 HWHM floor (54 bins cut) -> 4,132 with the 2 HWHM bar (15 bins cut;
    cut pairs 2.0-3.7 HWHM apart, q10-q90, median 2.27 = 6.9 ppm; height
    ratio median 0.47). Against no split, its cover keeps k 13 at the gain
    floor with 10 of 13 files in common (8 at the 0.4 floor), the episode
    stage keeps its 6 episodes on 8 files (all among the 9 without the
    split), the residual stage targets 8 units (7 without) with 6 files (5
    in common).

THE WIDTH-MODEL GUARD (`width_model_check`). A wrong model decides selection
silently (measured before the width cap: a TOF read at R(200) = 323
collapsed the TOF batch to 673 observables and the cover stopped at 6
spectra with 94.8 % "coverage"), so before the universe is grouped
`assign_batch.run` checks the model on the batch's own peaks (60 strided
spectra), three ways:

  * its R at m/z 200 inside the class's plausible range (`WIDTH_R200_RANGE`);
  * the closest picks: the 1st percentile of the within-spectrum
    nearest-neighbour spacing, each in the model's HWHM at that peak's m/z,
    >= 0.3 (tracefirst.SPACING_MIN_RATIO; no fit separates two peaks closer
    than 0.4 HWHM);
  * THE RESOLUTION HOLE (2026-11-14; found in a check: the two checks above passed
    models up to 4x too wide on the TOF campaign, 2.5x on a TOF bench file,
    6x on the Orbitrap). A picker does not report two maxima much closer
    than the true HWHM, so with the right model few picks have their nearest
    neighbour < 1 model HWHM away compared with 1-2 HWHM away, and a model f
    times too wide moves the plateau of real neighbour spacings (true 1-2f
    HWHM) under "1 model HWHM". The ratio inside / reference, read over the
    peaks where the model sets the observable gap (0.4 model HWHM > tol_ppm;
    elsewhere the observables are the bins whatever the width), must be <=
    `WIDTH_HOLE_MAX` (1/8). That is the model's CONSEQUENCE on this batch:
    the hole is where the observable gap merges what the picker resolved.
    Measured on the saved tables, models widened by f:

      f                     1      1.5    1.75   2      3      4
      TOF campaign          0.029  0.073  0.140  0.249  1.53   3.97
      TOF bench file        0.068  0.111  0.245  0.496  4.82   26.6
      Orbitrap campaign     not read (no peak where the model sets the gap)
                            up to 3x; 0.31 at 4x, 1.10 at 6x

    so the true models pass with margin (4.3x and 1.8x under the bar), a 2x
    model fails on both TOFs (2.0x and 4.0x over), and the detectable limit is
    ~1.75x on both; on the Orbitrap a wider model changes no unit until ~4x
    (observables identical to the bins up to 3x) and is refused from 4x. The
    ratio is read only with >= `WIDTH_HOLE_MIN_PEAKS` (50) peaks in the 1-2
    HWHM reference and >= `WIDTH_HOLE_MIN_SHARE` (5 %) of the peaks within 2
    HWHM: under a too-NARROW model both counts sit inside the true hole and
    say nothing (the bench file at 0.5x: 16 + 74 of 4,644 peaks), and a model
    so wide that the reference empties is refused by the spacing check.

    WHAT PASSES UNDER THE LIMIT (measured): a model up to ~1.75x
    too wide is trusted, and it changes the selection. On the TOF campaign
    batch at 1.5x (hole 0.073, trusted): measured at the first version
    (clump cut at the 0.4 HWHM floor) 15,670 -> 13,127 observables (-16 %),
    the cover's coverage 48.3 % -> 54.3 % (+6 pp, 23 of its 30 files in
    common), bright units 3,500 -> 3,413 (S/N >= 5); with the 2 HWHM clump bar
    15,694 -> 12,998 observables (-17 %), coverage 48.3 % -> 53.9 % (+5.6 pp,
    18 of 30 files in common), bright units 3,477 -> 3,186 (-8 %: a 1.5x
    model also reads the 2 HWHM bar 1.5x wide, so fewer clumps are cut).
    The units merge and the coverage looks better while fewer bright ions
    are counted apart -- the guard does not see it, so a run whose model is
    up to ~1.75x off is that much coarser than the batch.

A model that fails is not used by the selection (bins, flagged
`width_model_untrusted` with the reason in batch_summary.selection; the
per-file runs keep the model); `selection.width_model` records the measured
quantities and bars (`nn_q_hwhm` / `nn_min_hwhm`, `hole_ratio` / `hole_max`,
`n_hole_ref`, `n_active`, `same_spectrum_merge_share`). A too-narrow model is
not refused (its gap falls to the tolerance and the observables become the
bins, which cannot merge two ions). The guard does not refit a model.

UNIT MEMBERSHIP. Downstream, "a row on this unit" is membership, never a
distance to the unit's centroid: an observable is up to one FWHM wide (wider
where one 6 ppm bin is one drifting ion). Since the clump split two units can
sit closer than the bin tolerance, so a membership test widens a span by the
tolerance only up to halfway to the batch's neighbouring unit
(`unit_territory`; the residual rows carry `mz_lo_lim` / `mz_hi_lim`, the
episodic spans the same limits). The
residual universe carries each unit's m/z span over the batch (`mz_lo`,
`mz_hi`), which the trace-first residual scope reads (`in_unit_spans`); the
episode universe records the spans per sample (`episodic_spans`), which the
row flag reads for a ledger row without a peak id.

The model is measured ONCE per batch in `assign_batch.run`, before the cover
(`_width_model_for_batch`: ~10 isolated peaks' raw-profile windows of one
middling spectrum, or the caller's `resolving_power`), and the cover, the
episode stage and the residual stage take it as `resolution` (after the
guard). No model (no server to read a profile from, `--resolving-power
none`, a failed measurement) means the 6 ppm bins exactly: `observable_ids`
with `resolution=None` IS `bin_ids`, and every stage then picks and
tabulates exactly as the bin version (its meta records unit 'bin'). The
pooled run's cover is picked before any model exists and stays on bins
(batch_summary.selection.units says so per stage: {cover, episodes,
residual}). The batch time series (`build_matrix`, the ts parquet) is
unchanged.

WHO READS THE UNITS, NOW THAT THEY DO NOT NEST BINS (the audit of the clump
split):
  * the merge (`assign_batch.align`) clusters the per-file ledgers' M0 rows by
    single linkage at the merge window and never read the units; it chained
    resolved ions through readings drifting across files (on the TOF
    campaign run 98 of 4,579 merged clusters held two readings of one file, a
    median 2.0 HWHM apart), so it would re-join an ion the split separated.
    With the selection's model it now cuts a cluster holding two resolved
    readings of one file (>= 2 model HWHM apart) by the same rule
    (`resolution=`; one such file is enough; offline on that run's ledgers
    78 such clusters remain, their readings 0.4-2 HWHM apart, against 10 at
    the 0.4 HWHM floor). Single linkage can still
    re-join a split residual target with a neighbour that NO file reads
    together with it (no same-file pair to cut on), through readings
    drifting across files -- possible where split units sit within the merge
    window of each other, i.e. on an Orbitrap (2 HWHM ~ 6 ppm); not counted
    on a real run, no code acts on it (note: `assign_batch.align`);
  * the admission occurrence (`admission.bin_occurrence`) and the trace index
    (`traces.PeakIndex`) are per-pick windows of +-tol around a pick or a
    centre (nearest pick per spectrum), not bins, and take no unit, so the
    split changes nothing they read. Whether two ions the split separates
    share one of their windows is an instrument matter: on a TOF the
    same-spectrum pairs that justified each cut are >= 2 HWHM apart (the
    bar is read PER PAIR, not per group: of the campaign batch's 1,347 cut
    adjacent pieces, 21 hold their two sides a median < 1.7 HWHM apart in the
    spectra holding both, e.g. at m/z 324.066 -- a minority of those spectra
    carries the resolved pair), typically 114-213 ppm (q10-q90), far
    outside any window; on an Orbitrap they need not be -- on the campaign
    batch the cut pairs sit 5.0-11.2 ppm apart (q10-q90; 21 % under 6 ppm,
    95 % under 12 ppm), so a +-6 ppm admission window or a 12 ppm trace
    window can read both ions' picks together, exactly as before the split
    (the windows never read units);
  * the residual stage keys `covered_by` on the observable (unchanged); its
    `bin` column (the 6 ppm bin of the brightest row) may now repeat across
    rows -- two split units of one bin -- and is a label, not a key;
  * the trace-first residual scope and the episode row flag read spans with
    their territory limits (above). Recorded: `unit` ('bin' | 'observable') in the
cover's, the episode stage's and the residual universe's meta; a residual
universe on observables carries an `observable` column (what is targeted,
what `covered_by` is keyed on) beside `bin`, which stays a `tol_ppm` bin
number of `build_matrix` (that of the observable's brightest row).

Pure pandas/numpy; no network. The selected `sample_item_id`s feed `assign.run`
one at a time (in pick order), then the ledgers are merged (assign_batch.py).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

__version__ = "0.13.1"  # 0.13.1: EPISODE_POOL_DEFAULT (False): `peaky pool` runs without the pooled episode stage unless --episodes; the batch's EPISODE_DEFAULT stays True; 0.13.0: the POOLED episode stage: pool_episode_universe (per group + over the pool) and select_episode_samples(group_of=, k_group_max=)
                        # 0.12.5: rule_units_table compares sample ids as int codes and keeps (unit, sample) presence as sorted int64 keys (same table, a fraction of the memory)
                        # 0.12.4 brightness: the per-sample tables carry no attrs (a batch series' run record is not copied per sample)
                        # 0.12.3 rule_units_table (RULE_UNITS_COLS, STRAY_HWHM): the whole bright universe with holders -> tables/rule_units.csv
                       # 0.12.2: pick_targets carries each unit's limits (mz_lo_lim / mz_hi_lim, unit_territory)
                       # 0.12.1: pick_targets -- the units each extra pick newly holds (what a targeted run searches)
                       # 0.12.0: held = bright AND admissible in one row (bright_rule(admissible=), admissible_rows,
                       #   file_gate_cps: admission.admit_labels, the file's own rule); the residual cover reads one row;
                       #   the rule counts FILES (file_ids; a slice is its parent); ledger_brightness / _sn_by_source
                       #   (one S/N conversion for the selection and the per-file admission); single_spectrum_only /
                       #   count_single_only_picks (one definition); single_spectrum_peaks / _row_flags; exclude= /
                       #   blocked (slices without the local scorer, REASON_SLICE_LOCAL); REASON_NOT_SELECTED removed
                       # 0.11.0: THE COVERAGE RULE: bright_rule (universe = every unit at S/N >= BRIGHT_SN in some
                       #   spectrum, prevalence >= 1, classes, `single_spectrum`); the episode stage reads brightness
                       #   (BRIGHT_SN / EPISODE_BRIGHT_SN 3; EPISODE_MIN_X_EDGE / EPISODE_BRIGHT_X_EDGE removed); the
                       #   residual stage targets the units not HELD (bright in an assigned spectrum), covered where
                       #   bright (RESIDUAL_MIN_X_EDGE removed, RESIDUAL_K_MAX None); coverage_rule_record (REASONS);
                       #   brightness: a slice (virtual sample) takes its file's verdict; select_cover_samples(units=)
                       # 0.10.1: a clump cut needs same-spectrum pairs >= timeseries.CLUMP_MIN_SEP_HWHM (2.0)
                       #   apart; brightness reads the banded bar SNR_BAND_MIN_SPEARMAN and the batch verdict
                       #   for files that cannot judge themselves (record: batch_verdict, band_min_spearman)
                       # 0.10.0: multi-ion clumps split (timeseries.split_same_sample_clumps): units no longer nest bins;
                       #   unit_territory: membership widening stops halfway to the neighbouring unit (residual
                       #   mz_lo_lim / mz_hi_lim, episodic_spans limits)
                       # 0.9.0: width_model_check: + the resolution-hole check (WIDTH_HOLE_MAX; catches a 2x-wide TOF model)
                       # 0.8.0: brightness reads the scorer's m/z-banded S/N test (local_scoring.assess_snr_batch;
                       #   the private within-band diagnostic and BRIGHT_BAND_* removed)
                       # 0.7.0: brightness = the line scorer's S/N per sample (local_scoring.assess_snr /
                       #   poisson_snr; the pooled calibration removed); observables no wider than one FWHM;
                       #   width_model_check (an implausible model -> bins); unit spans for the residual scope
                       #   and the episode row flag (episodic_spans)
                       # 0.6.0: the cover / episode / residual stages take `resolution`: OBSERVABLES (unit_ids) instead of bins
                       # 0.5.0: + brightness (the server's S/N, a per-batch calibrated stand-in, the edge fallback), BRIGHT_SN
                       # 0.4.1: tic rounded to 1e-3 (byte-stable across pandas versions); + the episode stage (episode_universe / select_episode_samples / episode_row_flags)
                       # 0.3.0: + the targeted residual stage (residual_universe / select_residual_cover)

K_MIN = 6              # take at least this many samples before the gain stop applies
K_MAX = 30             # wall-clock budget (a run that hits it is flagged)
MIN_GAIN = 0.005       # stop when the next pick adds < this fraction of the universe
MIN_PREVALENCE = 2     # a bin enters the universe if present in >= this many samples

# The ONE m/z binning tolerance for every batch-level operation: sample selection
# (the presence cover's bins), the admission table (`admission.bin_occurrence`)
# and the merge (`assign_batch.DEFAULT_TOL_PPM` is this constant). All three bin
# identically or the run is incoherent: a bin the selector covered must be the
# bin the merge sees, and a peak's `occurrence` must be read off its own bin.
# With a peak-width model the selection counts OBSERVABLES (module note), which
# are unions of these bins (the observable gap is never below this tolerance),
# so a bin the merge sees still lies inside exactly one selection unit.
BATCH_TOL_PPM = 6.0

# The residual stage (module note). RESIDUAL_DEFAULT is the `residual` switch of
# assign_batch.run / pipeline.run_batch (`--residual` / `--no-residual`): ON, so a
# batch run targets the bright end of what the cover left behind; off reproduces
# the cover-only run exactly (no stage column, no residual block, no extra file).
RESIDUAL_DEFAULT = True
# TARGETED ASSIGNMENT (assignment/targeted.py): the extra picks -- the episode stage's files, the
# residual stage's files, a selected time slice -- are assigned searching only the units each newly holds
# (pick_targets: their spans + isotope envelope + channel partners), every peak of the file still visible;
# the cover's files stay full assignments. False assigns every pick in full (the run before targeting)
TARGETED_DEFAULT = True
RESIDUAL_FRAC_OF_MAX = 0.5   # a sample counts for a target only at >= this share of the target's maximum S/N
RESIDUAL_K_MAX = None        # optional safety cap on the residual stage's files (None = none): a cap
                             # that leaves a target out is flagged as k_max is, and the rule then does not hold
EDGE_Q = 0.01                # the noise edge: the 1st percentile of a sample's picked heights
                             # (the same statistic as passes.noise_edge / traces.PeakIndex.sample_edge)

# Brightness (module note, BRIGHTNESS). BRIGHT_SN is the rule: every peak at
# S/N >= 5 in any spectrum is assigned; the S/N is the line scorer's (local_scoring).
BRIGHT_SN = 5.0              # a peak is BRIGHT at >= this S/N (the scorer's S/N of that row)
POISSON_MIN_MEDIAN_SN = 1.0  # a poisson-fallback file whose median picked peak reads below this
                             # counting S/N has heights that are not counts (flagged, module note)
BRIGHT_SOURCE_SERVER = "server"              # every sample's column passes the scorer's test
BRIGHT_SOURCE_POISSON = "poisson_fallback"   # every sample is scored at the counting S/N
BRIGHT_SOURCE_MIXED = "mixed"                # some samples one way, some another
BRIGHT_SOURCE_EDGE = "edge"                  # no S/N anywhere: the legacy edge multiple
BRIGHT_SOURCE_EMPTY = "empty"                # no rows

# The episode stage (module note). EPISODE_DEFAULT is the `episodes` switch of
# assign_batch.run / pipeline.run_batch (`peaky batch --episodes` / `--no-episodes`); off
# reproduces the run without the stage exactly. EPISODE_POOL_DEFAULT is the POOLED stage's
# (pipeline.run_pooled_batches, `peaky pool`): OFF -- measured on a campaign pool with the
# evidence top-up on, the stage added files but none of the level gains; `--episodes` opts in.
EPISODE_DEFAULT = True
EPISODE_POOL_DEFAULT = False
K_EPISODE_MAX = None         # optional safety cap on the files the stage adds (None = unlimited)
EPISODE_MIN_N = 3            # an episodic bin is present in at least this many samples ...
EPISODE_MAX_N = 19           # ... and at most max(this, EPISODE_MAX_FRAC x the samples)
EPISODE_MAX_FRAC = 0.01
EPISODE_MIN_LIFT = 5.0       # its maximum over its baseline (module note)
# (THE COVERAGE RULE: an episodic unit peaking at >= BRIGHT_SN has its peak spectrum, and its episode's, selected)
EPISODE_BRIGHT_SN = 3.0      # an episodic unit's peak, and a neighbour's units, are DETECTED at >= this S/N (the
                             # 3-sigma detection limit; module note, THE COVERAGE RULE): the bar that was 3x edge
EPISODE_NEIGHBOURS = 2       # neighbours per episode beside its peak sample
EPISODE_NEIGHBOUR_FRAC = 0.5  # a neighbour holds >= this share of the episode's units at >= EPISODE_BRIGHT_SN
EPISODE_GAP = 1              # missing samples a run (and two touching runs) may have between them
# The POOLED episode stage (module note, THE POOLED EPISODE STAGE): `peaky pool`'s episodes, found in each
# group's own spectra (a group = one batch: the batch's universe) and over the whole pool (an episode no
# single group holds in >= EPISODE_MIN_N spectra). K_EPISODE_GROUP_MAX caps the files the stage adds per
# group, K_EPISODE_MAX (above) the pool's total; both None by default (each group as `peaky batch`)
POOL_EPISODE_SCOPES = ("group", "pool", "both")
POOL_EPISODE_SCOPE = "group"   # the batch's semantics per group (module note: why not 'both' by default)
K_EPISODE_GROUP_MAX = None
SCOPE_GROUP, SCOPE_POOL = "group", "pool"

UNIT_BIN = "bin"                 # the selection's m/z unit: a `tol_ppm` gap-rule bin ...
UNIT_OBSERVABLE = "observable"   # ... or an observable (module note, OBSERVABLES)
# The width-model guard (module note, OBSERVABLES): a model that fails either check is not used to
# group the universe (bins instead; batch_summary.selection.width_model_untrusted says why).
WIDTH_R200_RANGE = {"tof": (1_000.0, 60_000.0),          # HTOF ~3-5 k ... multi-reflection ~40 k
                    "orbitrap": (5_000.0, 2_000_000.0)}  # lowest Orbitrap setting 7 500 @ m/z 200
WIDTH_NN_Q = 0.01            # the quantile of within-spectrum nearest-neighbour spacing read; it must be
                             # >= tracefirst.SPACING_MIN_RATIO (0.3) model HWHM (the trace-first sanity band)
WIDTH_NN_SPECTRA = 60        # spectra (evenly strided) the spacing is read on
# THE RESOLUTION HOLE (module note, THE WIDTH-MODEL GUARD): over the peaks whose observable gap the
# model sets (0.4 model HWHM > tol_ppm), the peaks whose nearest same-spectrum neighbour sits closer
# than 1 model HWHM, per peak whose neighbour sits 1-2 model HWHM away, may be at most this many
WIDTH_HOLE_MAX = 0.125       # true models read 0.03 (TOF campaign) and 0.07 (TOF bench file); 2x: 0.25 / 0.50
WIDTH_HOLE_MIN_PEAKS = 50    # peaks 1-2 model HWHM from their neighbour needed to read the ratio at all ...
WIDTH_HOLE_MIN_SHARE = 0.05  # ... and, within 2 HWHM, this share of the peaks read: under a too-NARROW model both
                             # counts lie inside the true hole (a TOF bench file at 0.5x: 16 + 74 of 4,644
                             # peaks, 1.9 %) and two near-empty counts say nothing; true models put 13 % (TOF
                             # campaign) and 30 % (bench file) of their peaks within 2 HWHM
ROLE_COVER = "cover"   # a greedy pick (adds bins_new uncovered bins)
ROLE_PAD = "pad"       # richest-TIC pad up to k_min after the greedy exhausted the bins
ROLE_RESIDUAL = "residual"   # a residual-stage pick (adds bins_new residual bins, at >= frac_of_max)
ROLE_EPISODE = "episode"     # an episode-stage pick (bins_new = the episode's units it holds at >= EPISODE_BRIGHT_SN)
UNGROUPED = "(ungrouped)"   # `group_col` label for a sample whose group value is missing
STOP_GAIN = "gain-floor"
STOP_KMAX = "k_max"
STOP_EXHAUSTED = "exhausted"
STOP_EMPTY = "empty"         # residual stage: no bin to target
# residual-bin tiers (residual_universe): a clean target, a static-rule sidelobe
# SUSPECT (kept, covered last), a ratio-locked CONFIRMED sidelobe (dropped)
TIER_CLEAN = "clean"
TIER_SUSPECT = "suspect"
TIER_SIDELOBE = "sidelobe"
# THE COVERAGE RULE (module note): the class of a bright unit, by the spectra it is bright in (in time order;
# the rule scorer's classes): one spectrum; 2..max(EPISODE_MAX_N, EPISODE_MAX_FRAC x spectra) with a run of
# >= 2 (EPISODE_GAP missing allowed); else persistent
RULE_PERSISTENT = "persistent"
RULE_EPISODE = "episode"
RULE_SINGLE = "single"
RULE_CLASSES = (RULE_PERSISTENT, RULE_EPISODE, RULE_SINGLE)
# why a bright unit is not held when the stages are done (selection.rule.not_held)
REASON_CAP = "cap_bound"                       # a target the residual stage's optional cap left out
REASON_SIDELOBE = "sidelobe"                   # a confirmed ringing sidelobe of a saturating neighbour (dropped)
REASON_STAMP = "explained_by_stamp"            # its line is named by the whole-batch stamp (an isotope / reagent line)
REASON_MIN_CPS = "below_min_cps"               # under an absolute --residual-min-cps floor
REASON_NOT_ASSIGNABLE = "no_bright_spectrum_assignable"  # bright only in rows its file's admission refuses
                                               # (height gate, brightness path and persistence all say no)
REASON_RESIDUAL_OFF = "residual_stage_off"     # --no-residual
REASON_NO_SERIES = "no_time_series"            # no batch time series to read the residual stage from
REASON_SLICE_LOCAL = "slice_needs_local_scoring"  # bright (and admissible) only in time slices, which need
                                               # the local scorer (assign.run(peaks=)); PEAKY_LOCAL_SCORING=0
REASONS = (REASON_CAP, REASON_SIDELOBE, REASON_STAMP, REASON_MIN_CPS, REASON_NOT_ASSIGNABLE,
           REASON_RESIDUAL_OFF, REASON_NO_SERIES, REASON_SLICE_LOCAL)


def sample_table(peaks: pd.DataFrame, *, sample_col: str = "sample_item_id",
                 time_col: str = "datetime_utc", name_col: str = "sample_item_name",
                 height_col: str = "height", tic_col: str = "tic") -> pd.DataFrame:
    """One row per sample: id, time, name, `tic`, `n_peaks`. Accepts EITHER

      * a per-peak batch table (has `height`) -> tic = sum of peak heights, OR
      * a per-sample table such as `samples.list` (already has a `tic` column,
        one row per sample) -> tic taken directly, no peak load needed.

    Sorted by time when a clock is present. Only `sample_col` is required."""
    if peaks is None or sample_col not in getattr(peaks, "columns", []):
        raise ValueError(f"peaks needs a {sample_col!r} column")
    cols = peaks.columns
    if tic_col in cols and height_col not in cols:
        # already per-sample (e.g. samples.list)
        keep = [c for c in (sample_col, time_col, name_col, tic_col) if c in cols]
        tab = peaks[keep].drop_duplicates(subset=sample_col).reset_index(drop=True)
        tab = tab.rename(columns={tic_col: "tic", time_col: "datetime_utc",
                                  name_col: "sample_item_name"})
    else:
        parts: dict[str, tuple] = {"n_peaks": (sample_col, "size")}
        if height_col in cols:
            parts["tic"] = (height_col, "sum")
        if time_col in cols:
            parts["datetime_utc"] = (time_col, "first")
        if name_col in cols:
            parts["sample_item_name"] = (name_col, "first")
        tab = peaks.groupby(sample_col).agg(**parts).reset_index()
        if "tic" in tab.columns:
            # a float sum's last bits depend on the library's summation order (pandas 3.0 vs
            # 3.1 differ); the table is compared byte for byte, so the sum is fixed at 1e-3.
            tab["tic"] = tab["tic"].astype(float).round(3)
    sort_key = "datetime_utc" if "datetime_utc" in tab.columns else sample_col
    return tab.sort_values(sort_key).reset_index(drop=True)


# ---------------------------------------------------------------------------
# brightness: the S/N the line scorer judges a row at (local_scoring)
# ---------------------------------------------------------------------------
def edge_multiple(peaks: pd.DataFrame, *, height_col: str = "height",
                  sample_col: str = "sample_item_id") -> np.ndarray:
    """Each row's height as a multiple of its sample's noise edge (the `EDGE_Q`
    quantile of that sample's heights, as the residual and episode stages read
    it). NaN where the height, the sample id or a positive edge is missing; a
    table without `sample_col` is one sample."""
    h = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
    s = (peaks[sample_col].to_numpy() if sample_col in peaks.columns
         else np.zeros(len(peaks), dtype=np.int64))
    edge = pd.Series(h).groupby(s).quantile(EDGE_Q)
    e_row = pd.Series(s).map(edge).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(e_row > 0, h / e_row, np.nan)


def brightness(peaks: pd.DataFrame, *, sn_col: str = "signal_to_noise",
               height_col: str = "height", sample_col: str = "sample_item_id",
               peak_id_col: str = "peak_id",
               parent_col: str = "parent_sample_item_id") -> tuple[pd.Series, dict]:
    """Each row's brightness: the S/N the line scorer would judge it at
    (module note, BRIGHTNESS; compare with `BRIGHT_SN`). Per sample,
    `local_scoring.assess_snr` (through `assess_snr_batch`; its m/z-banded
    test) decides the column: 'server' -> the row's server
    S/N (NaN where the row has none: not bright); 'poisson_fallback' ->
    `local_scoring.poisson_snr(height, edge)`; 'none' -> the legacy edge
    multiple (`edge_multiple`; those rows are not S/N, the record says so).
    A table without `sample_col` is one sample.

    VIRTUAL SAMPLES (time slices of a long file, batch/slices.py; a row whose
    `parent_col` names another sample) are not judged on their own: the
    PARENT file's verdict decides, as the scorer judges the file --
    'server' -> the slice's own `sn_col` (the file S/N scaled to the slice by
    io_mascope.fetch_slice_peaks; NaN where it has none), 'poisson_fallback'
    -> `poisson_snr(slice height, the slice's noise edge)`, what the scorer
    computes on a table whose column is not a S/N, 'none' -> the slice's edge
    multiple. A slice whose parent is not in the table is judged on its own.
    The record counts them apart (`n_virtual_samples`, `virtual_by_source`)
    and they never enter the batch verdict.

    Returns (Series aligned to `peaks.index`, record). The record is plain
    containers (JSON-ready, batch_summary.selection.brightness): `source`
    (BRIGHT_SOURCE_*), `unit` ('S/N' | 'x_edge' | 'mixed'), `bright_sn`,
    `snr_min_spearman` / `band_min_spearman` (the scorer's file-wide and
    banded bars; only the banded one decides), `n_rows`, `n_samples`,
    `samples_by_source`, `rows_by_source`, `n_bright`, `bright_by_source`,
    `n_server_rows_without_sn` (rows of 'server' samples without a value, not
    bright), `spearman_q10_50_90` (the rho that decided each file),
    `spearman_file_q10_50_90` / `spearman_band_q10_50_90` (both readings),
    `decided_by` ({'band' | 'batch' | 'too_few_bands' | 'too_few_peaks' |
    'none' -> files}), `batch_verdict` (assess_snr_batch's),
    `poisson` (None, or for the fallback samples: median and q99 counting S/N,
    share of rows below S/N 1, `units_suspect`, `spearman_within_mz_bands`
    q10/50/90 of their banded rho) and `note`."""
    from peaky.io import local_scoring as LS

    n = 0 if peaks is None else len(peaks)
    rec: dict = {"source": BRIGHT_SOURCE_EMPTY, "unit": "S/N", "bright_sn": float(BRIGHT_SN),
                 "snr_min_spearman": float(LS.SNR_MIN_SPEARMAN),
                 "band_min_spearman": float(LS.SNR_BAND_MIN_SPEARMAN), "batch_verdict": None,
                 "n_rows": int(n), "n_samples": 0, "samples_by_source": {}, "rows_by_source": {},
                 "n_bright": 0, "bright_by_source": {}, "n_server_rows_without_sn": 0,
                 "spearman_q10_50_90": None, "spearman_file_q10_50_90": None,
                 "spearman_band_q10_50_90": None, "decided_by": {}, "poisson": None, "note": None,
                 "n_virtual_samples": 0, "virtual_by_source": {}}
    if not n:
        idx = peaks.index if peaks is not None else pd.RangeIndex(0)
        return pd.Series(np.zeros(0), index=idx[:0], dtype=float, name="brightness"), rec
    h = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
    srv = (pd.to_numeric(peaks[sn_col], errors="coerce").to_numpy(dtype=float)
           if sn_col in peaks.columns else np.full(n, np.nan))
    sid = (peaks[sample_col].to_numpy() if sample_col in peaks.columns
           else np.zeros(n, dtype=np.int64))
    out = np.full(n, np.nan)
    src_row = np.empty(n, dtype=object)
    pois_files: list = []
    # only the columns the scorer's test reads: a batch table carries ~25
    keep_cols = [c for c in (height_col, sn_col, peak_id_col, "mz") if c in peaks.columns]
    view = peaks[keep_cols].set_axis(pd.RangeIndex(n))
    # no attrs on the per-sample tables below: pandas deep-copies a frame's attrs into
    # each, and a batch series can carry a run record of megabytes there (read by nothing)
    view.attrs = {}
    groups = view.groupby(sid, sort=True).indices
    # virtual samples (time slices): judged by their parent file's verdict (docstring)
    parent_of = {s: f for s, f in file_ids(peaks, sample_col=sample_col, parent_col=parent_col).items()
                 if f != s}
    # the scorer's own verdict per sample: local_scoring.assess_snr through its batch view
    # (the one shared function; module note, BRIGHTNESS)
    verdicts = LS.assess_snr_batch({s: view.iloc[np.asarray(ix)] for s, ix in groups.items()
                                    if s not in parent_of},
                                   height_col=height_col, snr_col=sn_col, peak_id_col=peak_id_col)
    per, summ = verdicts["per_sample"], verdicts["summary"]
    virt_by: dict = {}
    for s, idx in groups.items():
        r = np.asarray(idx)
        a = per[parent_of[s]] if s in parent_of else per[s]
        src = a["source"]
        src_row[r] = src
        if s in parent_of:
            virt_by[str(src)] = virt_by.get(str(src), 0) + 1
        # a slice scored as a table whose column is not a S/N: at its OWN noise edge (None here)
        out[r] = _sn_by_source(src, h[r], srv[r], None if s in parent_of else a["edge"])
        if src == LS.SNR_SOURCE_POISSON and s not in parent_of:
            pois_files.append((s, r))
    srcs = pd.Series(src_row)
    samples_by = dict(summ["samples_by_source"])
    rows_by = {str(k): int(v) for k, v in srcs.value_counts().sort_index().items()}
    bright = np.nan_to_num(out, nan=-np.inf) >= float(BRIGHT_SN)
    bright_by = {str(k): int(bright[(srcs == k).to_numpy()].sum()) for k in rows_by}
    kinds = set(samples_by)
    if kinds == {LS.SNR_SOURCE_SERVER}:
        source = BRIGHT_SOURCE_SERVER
    elif kinds == {LS.SNR_SOURCE_POISSON}:
        source = BRIGHT_SOURCE_POISSON
    elif kinds == {LS.SNR_SOURCE_NONE}:
        source = BRIGHT_SOURCE_EDGE
    else:
        source = BRIGHT_SOURCE_MIXED
    unit = ("x_edge" if source == BRIGHT_SOURCE_EDGE
            else "mixed" if LS.SNR_SOURCE_NONE in kinds else "S/N")
    in_server = (srcs == LS.SNR_SOURCE_SERVER).to_numpy()
    rec.update(source=source, unit=unit, n_samples=int(summ["n_samples"]), samples_by_source=samples_by,
               rows_by_source=rows_by, n_bright=int(bright.sum()), bright_by_source=bright_by,
               n_server_rows_without_sn=int((in_server & ~np.isfinite(srv)).sum()),
               spearman_q10_50_90=summ["spearman_q10_50_90"],
               spearman_file_q10_50_90=summ["spearman_file_q10_50_90"],
               spearman_band_q10_50_90=summ["spearman_band_q10_50_90"],
               decided_by=dict(summ["decided_by"]), batch_verdict=dict(summ["batch_verdict"]),
               n_virtual_samples=int(len(parent_of)), virtual_by_source=dict(sorted(virt_by.items())))
    notes = []
    if pois_files:
        pr = np.concatenate([r for _, r in pois_files])
        pv = out[pr]
        med = float(np.nanmedian(pv)) if np.isfinite(pv).any() else float("nan")
        bands = [per[s_]["spearman_band"] for s_, _ in pois_files]
        bands = [b_ for b_ in bands if b_ is not None]
        suspect = bool(np.isfinite(med) and med < POISSON_MIN_MEDIAN_SN)
        rec["poisson"] = {
            "n_samples": int(len(pois_files)),
            "median_sn": round(med, 4) if np.isfinite(med) else None,
            "q99_sn": round(float(np.nanquantile(pv, 0.99)), 4) if np.isfinite(pv).any() else None,
            "share_below_sn1": round(float(np.nanmean(pv < 1.0)), 4) if np.isfinite(pv).any() else None,
            "units_suspect": suspect,
            "spearman_within_mz_bands": ([round(float(v), 4) for v in np.quantile(bands, [0.1, 0.5, 0.9])]
                                         if bands else None)}
        if suspect:
            notes.append(f"{len(pois_files)} sample(s) are scored at the counting S/N h/sqrt(h + edge^2), "
                         f"but their median picked peak reads S/N {med:.3g} < {POISSON_MIN_MEDIAN_SN:g}: "
                         "the heights are not counts, so that S/N is not one (poisson_units_suspect)")
    if rec["n_server_rows_without_sn"]:
        notes.append(f"{rec['n_server_rows_without_sn']} row(s) of server-S/N samples carry no S/N: "
                     "the scorer has none for them either; not bright")
    if LS.SNR_SOURCE_NONE in kinds:
        notes.append(f"{samples_by[LS.SNR_SOURCE_NONE]} sample(s) carry no S/N: their brightness is the "
                     f"legacy multiple of the sample's noise edge (EDGE_Q {EDGE_Q:g}), not S/N")
    rec["poisson_units_suspect"] = bool(rec["poisson"] and rec["poisson"]["units_suspect"])
    rec["note"] = "; ".join(notes) or None
    return pd.Series(out, index=peaks.index, name="brightness"), rec


_row_brightness = brightness     # for the stages whose `brightness=` argument shadows the function


def _sn_by_source(source, h, srv, edge):
    """The S/N of one sample's rows under its verdict `source` (local_scoring.assess_snr): 'server'
    -> the rows' server S/N `srv`; 'poisson_fallback' -> `local_scoring.poisson_snr(h, edge)` (`edge`
    None: the rows' own noise edge, `passes.noise_edge`); else ('none') the legacy edge multiple, h
    over the `EDGE_Q` quantile of the finite heights. THE ONE CONVERSION: `brightness` (the
    selection) and `ledger_brightness` (the per-file admission) both call it."""
    from peaky.io import local_scoring as LS
    h = np.asarray(h, dtype=float)
    if source == LS.SNR_SOURCE_SERVER:
        return np.asarray(srv, dtype=float).copy()
    if source == LS.SNR_SOURCE_POISSON:
        if edge is None:
            from peaky.assignment.passes.config import noise_edge
            hf = h[np.isfinite(h)]
            edge = noise_edge(hf) if len(hf) else None
        return LS.poisson_snr(h, edge)
    hf = h[np.isfinite(h)]
    e = float(np.quantile(hf, EDGE_Q)) if len(hf) else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(e > 0, h / e, np.nan) if np.isfinite(e) else np.full(h.shape, np.nan)


def ledger_brightness(table: pd.DataFrame, *, batch_verdict: dict | None = None,
                      sn_col: str = "signal_to_noise", height_col: str = "height",
                      peak_id_col: str = "peak_id") -> tuple[np.ndarray, dict]:
    """One FILE's per-row brightness for its own run (assign.run -> the admission's brightness
    path, admission.BRIGHTNESS_COL), by the policy `brightness` reads the batch with: the file's
    verdict is `local_scoring.assess_snr(table, batch_verdict=...)` -- the batch's banded verdict
    registered for the file (io_mascope.batch_snr_verdict) decides only a file that cannot judge
    its own column, exactly as in `brightness` -- and `_sn_by_source` converts. A table that
    already carries a finite `admission.BRIGHTNESS_COL` (a time slice: the brightness the selection
    read) is taken as it is. Returns (array aligned to `table`, the verdict dict; {'source':
    'given'} for a carried column)."""
    from peaky.assignment.admission import BRIGHTNESS_COL
    from peaky.io import local_scoring as LS
    n = 0 if table is None else len(table)
    if not n:
        return np.zeros(0), {"source": LS.SNR_SOURCE_NONE}
    if BRIGHTNESS_COL in table.columns:
        b = pd.to_numeric(table[BRIGHTNESS_COL], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(b).any():
            return b, {"source": "given"}
    a = LS.assess_snr(table, height_col=height_col, snr_col=sn_col, peak_id_col=peak_id_col,
                      batch_verdict=batch_verdict)
    h = pd.to_numeric(table[height_col], errors="coerce").to_numpy(dtype=float)
    srv = (pd.to_numeric(table[sn_col], errors="coerce").to_numpy(dtype=float)
           if sn_col in table.columns else np.full(n, np.nan))
    return _sn_by_source(a["source"], h, srv, a["edge"]), a


# ---------------------------------------------------------------------------
# THE COVERAGE RULE: the bright universe, its classes, and what holds it
# ---------------------------------------------------------------------------
RULE_UNIVERSE_COLS = ["unit", "unit_mz", "mz_lo", "mz_hi", "n_present", "n_bright", "max_sn", "max_cps",
                      "sample_at_max", "klass", "single_spectrum"]


class BrightRule:
    """THE COVERAGE RULE's universe on one table (module note): every unit (observable or bin) with
    at least one row at brightness >= `min_sn` in some spectrum (prevalence >= 1).

      universe  one row per bright unit, ascending m/z (RULE_UNIVERSE_COLS): `unit` (its number in
                `units`), `unit_mz` (height-weighted mean over all its rows), `mz_lo` / `mz_hi` (its
                span over the batch), `n_present` (FILES holding it), `n_bright` (FILES holding it
                at >= min_sn; a time slice counts as its file), `max_sn` / `max_cps` (its brightest
                row), `sample_at_max` (the spectrum -- file or slice -- of its brightest S/N; ties ->
                the smallest id), `klass` (RULE_CLASSES, over files) and `single_spectrum` (klass ==
                single: bright in one FILE, its average and/or its slices);
      pairs     the bright (unit, sample) pairs with the pair's S/N (the max over its rows);
      held_pairs  the pairs whose bright row is also ADMISSIBLE in that spectrum (`admissible`, the
                per-row mask of admission.admit_labels; None: every bright row);
      units     the unit of every row of the table (-1: dropped by the matrix rule);
      sn        every row's brightness (aligned to the table);
      admit     every row's admissibility (aligned; None when not given);
      file_of   {sample id -> its file id}: a slice's parent (present in the table), else itself;
      meta      plain containers: min_sn, unit, n_universe, by_class, n_spectra (files),
                n_virtual_samples, episode_max_n, admissible_given.

    `held(samples)` -> boolean per universe row: bright AND admissible (in one row) in one of
    `samples` -- THE meaning of held in this module (the rule scorer's 'held', score_rule, with
    the file's admission as the same function decides it)."""

    def __init__(self, universe, pairs, units, sn, meta, sid, held_pairs=None, admit=None, file_of=None):
        self.universe, self.pairs, self.units, self.sn, self.meta = universe, pairs, units, sn, meta
        self.held_pairs = pairs if held_pairs is None else held_pairs
        self.admit = admit
        self.file_of = dict(file_of or {})
        self._sid = sid
        self._pair_s = self.held_pairs["sample"].astype(str)          # once: held() is called per pick
        self._pair_u = self.held_pairs["unit"].to_numpy()

    def held(self, samples) -> np.ndarray:
        if not len(self.universe):
            return np.zeros(0, dtype=bool)
        have = {str(s) for s in (samples or [])}
        hit = np.unique(self._pair_u[self._pair_s.isin(have).to_numpy()])
        return np.array(self.universe["unit"].isin(hit).to_numpy(), dtype=bool)

    def present(self, samples) -> np.ndarray:
        """Per universe row: present (any height) in one of `samples` -- held or not."""
        if not len(self.universe):
            return np.zeros(0, dtype=bool)
        have = {str(s) for s in (samples or [])}
        u = self.units
        rows = np.asarray([str(x) in have for x in self._sid]) & (u >= 0)
        return self.universe["unit"].isin(np.unique(u[rows])).to_numpy()

    def by_class(self, mask=None) -> dict:
        k = self.universe["klass"] if mask is None else self.universe.loc[np.asarray(mask, dtype=bool), "klass"]
        vc = k.value_counts()
        return {c: int(vc.get(c, 0)) for c in RULE_CLASSES}


def single_spectrum_only(newly: np.ndarray, single: np.ndarray) -> bool:
    """THE definition of a single-spectrum-only pick (module note, THE COVERAGE RULE): a pick whose
    newly held units (`newly`, a mask over the universe) are ALL single-spectrum (`single`, the
    universe's `single_spectrum`) and at least one. The rule record and the residual stage's
    selection attrs both count with it, over the units each pick newly HOLDS."""
    newly = np.asarray(newly, dtype=bool)
    return bool(newly.any() and np.asarray(single, dtype=bool)[newly].all())


def count_single_only_picks(rule: "BrightRule", picks, before=None) -> int:
    """How many of `picks` (sample ids, in pick order) are single-spectrum-only picks
    (`single_spectrum_only`), counting from the units held by `before` (sample ids)."""
    if not len(rule.universe):
        return 0
    held = rule.held(list(before or []))
    single = rule.universe["single_spectrum"].to_numpy(dtype=bool)
    n = 0
    for s in picks or []:
        now = rule.held([s]) & ~held
        n += single_spectrum_only(now, single)
        held |= now
    return int(n)


PICK_TARGET_COLS = ["unit", "unit_mz", "mz_lo", "mz_hi", "klass", "mz_lo_lim", "mz_hi_lim"]


def pick_targets(rule: "BrightRule | None", picks, *, before=(), also: dict | None = None) -> dict:
    """{sample id -> the universe rows (PICK_TARGET_COLS) of the units that pick NEWLY holds}, in
    pick order, counting from the units `before` (sample ids) hold: THE COVERAGE RULE's record of
    what each extra pick is for. A targeted run of the pick (assignment/targeted.py) searches these
    units' spans, so the units the rule counts held through the pick are exactly the units it
    searches (an extra pick's other bright units were held before it). `also` ({sample id -> unit
    numbers}) adds the units a stage took the pick FOR although an earlier pick already holds them:
    the residual stage's `covered_by` (a target is assigned where it stands >= RESIDUAL_FRAC_OF_MAX
    of its maximum, which an earlier pick holding it dimmer need not be). {} without a rule."""
    if rule is None:
        return {}
    out: dict = {}
    if not len(rule.universe):
        return {str(s): pd.DataFrame(columns=PICK_TARGET_COLS) for s in (picks or [])}
    held = rule.held(list(before or []))
    units = rule.universe["unit"].to_numpy()
    # each unit's limits (unit_territory: halfway to the batch's neighbouring unit) -- how far a
    # targeted run's merge scope may widen the span (targeted.merge_scope)
    uni = rule.universe.copy()
    lo_all = uni["mz_lo"].to_numpy(dtype=float)
    hi_all = uni["mz_hi"].to_numpy(dtype=float)
    uni["mz_lo_lim"], uni["mz_hi_lim"] = unit_territory(lo_all, hi_all, lo_all, hi_all)
    for s in picks or []:
        now = rule.held([s]) & ~held
        want = now | np.isin(units, np.asarray(list((also or {}).get(str(s), ())), dtype=units.dtype))
        out[str(s)] = uni.loc[want, PICK_TARGET_COLS].reset_index(drop=True)
        held |= now
    return out


def file_ids(peaks: pd.DataFrame, *, sample_col: str = "sample_item_id",
             parent_col: str = "parent_sample_item_id") -> dict:
    """{sample id -> its FILE id}: a virtual sample (a time slice whose `parent_col` names another
    sample PRESENT in the table) maps to that parent; every other sample to itself. The coverage
    rule counts files: a slice only adds brightness evidence to its file."""
    if peaks is None or sample_col not in peaks.columns:
        return {}
    ids = pd.unique(peaks[sample_col])
    out = {s: s for s in ids}
    if parent_col not in peaks.columns:
        return out
    present = set(ids)
    sub = peaks[[sample_col, parent_col]].drop_duplicates(sample_col)
    for s, p_ in zip(sub[sample_col], sub[parent_col]):
        if pd.notna(p_) and str(p_) != str(s) and p_ in present:
            out[s] = p_
    return out


def rule_class(positions: np.ndarray, *, n_max: int, gap: int = EPISODE_GAP) -> str:
    """The class of a unit bright in the spectra at time `positions` (sorted, distinct): single (one),
    episode (<= `n_max` of them with a run of >= 2, `gap` missing allowed), else persistent -- the
    rule scorer's definition (its longest run splits where two positions differ by > gap + 1)."""
    p = np.asarray(positions)
    if len(p) <= 1:
        return RULE_SINGLE
    longest = max((b - a + 1) for a, b in ((int(i), int(j)) for i, j in _run_bounds(p, gap)))
    return RULE_EPISODE if (longest >= 2 and len(p) <= n_max) else RULE_PERSISTENT


def _run_bounds(p: np.ndarray, gap: int):
    """(start index, end index) of each run of sorted positions `p` (a step > gap + 1 splits)."""
    cut = np.flatnonzero(np.diff(p) > gap + 1)
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(p) - 1]
    return list(zip(starts, ends))


def bright_rule(peaks: pd.DataFrame, *, brightness=None, min_sn: float = BRIGHT_SN,
                tol_ppm: float = BATCH_TOL_PPM, resolution=None, units=None, admissible=None,
                sample_col: str = "sample_item_id", mz_col: str = "mz", height_col: str = "height",
                time_col: str = "datetime_utc", parent_col: str = "parent_sample_item_id") -> BrightRule:
    """THE COVERAGE RULE's universe of `peaks` (`BrightRule`; module note). `brightness` is the
    per-row S/N (`brightness()`, aligned to `peaks`; computed when None); `units` the per-row unit
    ids (`unit_ids` at `tol_ppm` / `resolution`; computed when None); `admissible` the per-row
    admissibility (`admissible_rows`: the file's admission, admission.admit_labels; None: every
    row) -- a unit is HELD by a spectrum only through a row there that is bright AND admissible. A
    unit is in the universe when any of its rows reaches `min_sn` (NaN is not bright) -- one
    spectrum is enough. Counts and classes read FILES (`file_ids`: a time slice is its parent
    file): its class reads the files it is bright in, in time order (`sample_table`'s, files only):
    `rule_class` with n_max = max(EPISODE_MAX_N, EPISODE_MAX_FRAC x files)."""
    meta: dict = {"min_sn": float(min_sn), "unit": _unit_name(resolution), "n_universe": 0,
                  "by_class": {c: 0 for c in RULE_CLASSES}, "n_spectra": 0, "n_virtual_samples": 0,
                  "episode_max_n": int(EPISODE_MAX_N), "admissible_given": admissible is not None}
    empty_u = pd.DataFrame(columns=RULE_UNIVERSE_COLS)
    empty_p = pd.DataFrame({"unit": pd.Series(dtype=np.int64), "sample": pd.Series(dtype=object),
                            "sn": pd.Series(dtype=float)})
    if peaks is None or not len(peaks) or not is_per_peak(peaks, mz_col=mz_col, height_col=height_col):
        return BrightRule(empty_u, empty_p, np.zeros(0, dtype=np.int64), np.zeros(0), meta,
                          np.zeros(0, dtype=object))
    if brightness is None:
        brightness, _ = _row_brightness(peaks, height_col=height_col, sample_col=sample_col)
    sn = np.asarray(pd.to_numeric(pd.Series(np.asarray(brightness)), errors="coerce"), dtype=float)
    if len(sn) != len(peaks):
        raise ValueError(f"brightness has {len(sn)} rows, peaks {len(peaks)}")
    u = (np.asarray(units, dtype=np.int64) if units is not None else
         unit_ids(peaks, tol_ppm=tol_ppm, resolution=resolution, mz_col=mz_col, height_col=height_col,
                  sample_col=sample_col))
    if len(u) != len(peaks):
        raise ValueError(f"units has {len(u)} rows, peaks {len(peaks)}")
    adm = None if admissible is None else np.asarray(admissible, dtype=bool)
    if adm is not None and len(adm) != len(peaks):
        raise ValueError(f"admissible has {len(adm)} rows, peaks {len(peaks)}")
    sid = peaks[sample_col].to_numpy().astype(object)
    fof = file_ids(peaks, sample_col=sample_col, parent_col=parent_col)
    tab = sample_table(peaks, sample_col=sample_col, height_col=height_col, time_col=time_col)
    files = [x for x in tab[sample_col].to_numpy() if fof.get(x, x) == x]
    order = {s: i for i, s in enumerate(files)}
    for s, f in fof.items():
        if f != s:
            order[s] = order[f]                         # a slice sits at its file's position
    n_s = len(files)
    n_max = max(int(EPISODE_MAX_N), int(np.floor(float(EPISODE_MAX_FRAC) * n_s)))
    meta.update(n_spectra=int(n_s), n_virtual_samples=int(sum(1 for s, f in fof.items() if f != s)),
                episode_max_n=int(n_max))
    h = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
    mz = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)
    ok = (u >= 0) & (h > 0)
    br = ok & (np.nan_to_num(sn, nan=-np.inf) >= float(min_sn))
    if not br.any():
        return BrightRule(empty_u, empty_p, u, sn, meta, sid, admit=adm, file_of=fof)
    pairs = (pd.DataFrame({"unit": u[br], "sample": sid[br], "sn": sn[br]})
               .groupby(["unit", "sample"], sort=True)["sn"].max().reset_index())
    held_pairs = None
    if adm is not None:
        hb = br & adm
        held_pairs = (pd.DataFrame({"unit": u[hb], "sample": sid[hb], "sn": sn[hb]})
                        .groupby(["unit", "sample"], sort=True)["sn"].max().reset_index())
    pairs["pos"] = pairs["sample"].map(order).astype(np.int64)
    bu = np.unique(pairs["unit"].to_numpy())
    # per unit, over all its rows: weighted m/z, span, presence (in files)
    sub = ok & np.isin(u, bu)
    fid = (sid[sub] if not meta["n_virtual_samples"]
           else pd.Series(sid[sub]).map(fof).to_numpy(dtype=object))
    d = pd.DataFrame({"unit": u[sub], "mz": mz[sub], "h": h[sub], "f": fid})
    d["w"] = d["mz"] * d["h"]
    g = d.groupby("unit", sort=True)
    agg = pd.DataFrame({"unit_mz": g["w"].sum() / g["h"].sum(), "mz_lo": g["mz"].min(), "mz_hi": g["mz"].max(),
                        "n_present": g["f"].nunique(), "max_cps": g["h"].max()})
    top = (pairs.sort_values(["unit", "sn", "sample"], ascending=[True, False, True], kind="mergesort")
                .drop_duplicates("unit").set_index("unit"))
    # the files each unit is bright in (a file and its slices are one position)
    pos = (pairs[["unit", "pos"]].drop_duplicates().groupby("unit", sort=True)["pos"]
           .apply(lambda x: np.sort(x.to_numpy())))
    agg["n_bright"] = pos.apply(len)
    agg["max_sn"] = top["sn"]
    agg["sample_at_max"] = top["sample"]
    agg["klass"] = [rule_class(p, n_max=n_max) for p in pos.reindex(agg.index)]
    agg["single_spectrum"] = agg["klass"] == RULE_SINGLE
    uni = (agg.reset_index().rename(columns={"index": "unit"})
              .sort_values("unit_mz", kind="mergesort").reset_index(drop=True))
    uni["n_present"] = uni["n_present"].astype(int)
    uni["n_bright"] = uni["n_bright"].astype(int)
    uni = uni[RULE_UNIVERSE_COLS]
    vc = uni["klass"].value_counts()
    meta.update(n_universe=int(len(uni)), by_class={c: int(vc.get(c, 0)) for c in RULE_CLASSES})
    return BrightRule(uni, pairs.drop(columns=["pos"]), u, sn, meta, sid, held_pairs=held_pairs, admit=adm,
                      file_of=fof)


def file_gate_cps(peaks: pd.DataFrame, *, x_edge: float | None, gate_cps: float | None = None,
                  sample_col: str = "sample_item_id", height_col: str = "height",
                  peak_id_col: str = "peak_id") -> pd.Series:
    """Each sample's admission height gate in cps, as its own run resolves it (assign.run:
    PassConfig.height_cutoff): the absolute `gate_cps` when given, else `x_edge` x the sample's
    noise edge, `passes.noise_edge` of its picked heights (one per `peak_id`, as the ledger
    dedups). Indexed by sample id; NaN for a sample without heights (an unknown gate binds nothing)."""
    from peaky.assignment.passes.config import noise_edge
    if peaks is None or not len(peaks):
        return pd.Series(dtype=float)
    cols = [c for c in (sample_col, height_col, peak_id_col) if c in peaks.columns]
    d = peaks[cols]
    if peak_id_col in d.columns:
        d = d.sort_values(height_col, ascending=False, kind="mergesort").drop_duplicates([sample_col, peak_id_col])
    ids = pd.unique(peaks[sample_col])
    if gate_cps is not None:
        return pd.Series(float(gate_cps), index=ids, dtype=float)
    x = float(x_edge if x_edge is not None else 1.0)
    e = d.groupby(sample_col, sort=False)[height_col].apply(
        lambda v: noise_edge(pd.to_numeric(v, errors="coerce").to_numpy(dtype=float)))
    return (pd.to_numeric(e, errors="coerce").astype(float) * x).reindex(ids)


def admissible_rows(peaks: pd.DataFrame, *, brightness, gate, bright_sn: float | None = BRIGHT_SN,
                    occurrence_table: pd.DataFrame | None = None, occurrence_threshold: float | None = None,
                    sample_col: str = "sample_item_id", height_col: str = "height",
                    mz_col: str = "mz") -> np.ndarray:
    """Per row of `peaks`: the admission label its own file's run would give it --
    admission.admit_labels, THE rule (height >= the file's `gate` (a per-sample mapping, e.g.
    `file_gate_cps`, or a number) OR brightness >= `bright_sn` OR occurrence >= the batch's
    persistence threshold, looked up by `admission.lookup_occurrence` exactly as the file's run
    does, and only for the rows the first two paths leave out). Labels: admission.ADMIT_*."""
    from peaky.assignment import admission as ADM
    n = 0 if peaks is None else len(peaks)
    if not n:
        return np.zeros(0, dtype=object)
    h = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
    if isinstance(gate, (pd.Series, dict)):
        g = pd.Series(gate, dtype=float)
        g_row = pd.Series(peaks[sample_col].to_numpy()).map(g).to_numpy(dtype=float)
    else:
        g_row = np.full(n, np.nan if gate is None else float(gate))
    mz = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)
    occ = None
    if occurrence_table is not None and occurrence_threshold is not None:
        def occ(mask):                              # noqa: E306 -- only the rows still out
            return ADM.lookup_occurrence(mz[mask], occurrence_table)
    return ADM.admit_labels(h, gate_cps=g_row, brightness=np.asarray(brightness, dtype=float),
                            bright_sn=bright_sn, occurrence=occ, occurrence_threshold=occurrence_threshold)


def is_per_peak(peaks, *, mz_col: str = "mz", height_col: str = "height") -> bool:
    """True when `peaks` is a per-PEAK table (m/z + height per row) -- what the
    cover needs. A per-sample table (`samples.list`) has neither."""
    cols = set(getattr(peaks, "columns", []))
    return mz_col in cols and height_col in cols


def _prevalence_gate(prev: np.ndarray, min_prevalence: int) -> np.ndarray:
    """The universe: bins present in >= `min_prevalence` samples. When NO bin
    reaches it -- a 1-sample batch, but also any batch whose samples share no
    m/z at this tolerance -- an empty universe would cover trivially and pick
    nothing, so the gate falls back to every bin present at all. One rule for
    the cover and the residual stage, so they agree on what a universe bin is."""
    prev = np.asarray(prev)
    gate = prev >= min_prevalence
    if not gate.any():
        gate = prev >= 1
    return gate


def _empty(tab: pd.DataFrame, meta: dict) -> pd.DataFrame:
    out = tab.iloc[:0].assign(pick=pd.Series(dtype=int), role=pd.Series(dtype=str),
                              bins_new=pd.Series(dtype=int),
                              coverage=pd.Series(dtype=float))
    out.attrs["selection"] = meta
    return out


def unit_ids(peaks: pd.DataFrame, *, tol_ppm: float = BATCH_TOL_PPM, resolution=None,
             mz_col: str = "mz", height_col: str = "height",
             sample_col: str = "sample_item_id") -> np.ndarray:
    """The selection's m/z unit of every row (module note, OBSERVABLES): the
    observable (`timeseries.observable_ids`) when a peak-width model is given,
    else the `tol_ppm` bin (`timeseries.bin_ids`, which observable_ids then is
    exactly). -1 for a row the matrix would drop."""
    from peaky.batch import timeseries as TS
    return TS.observable_ids(peaks, resolution=resolution, tol_ppm=tol_ppm, mz_col=mz_col,
                             height_col=height_col, sample_col=sample_col)


def width_model_check(peaks: pd.DataFrame, resolution, *, instrument_class: str | None = None,
                      tol_ppm: float = BATCH_TOL_PPM,
                      sample_col: str = "sample_item_id", mz_col: str = "mz") -> dict:
    """Is the batch's peak-width model plausible enough to group the selection's
    universe by (module note, THE WIDTH-MODEL GUARD)? Three checks, all cheap,
    on up to WIDTH_NN_SPECTRA evenly strided spectra of `peaks`:

      * range: its R at m/z 200 lies in WIDTH_R200_RANGE of the instrument
        class (`instrument_class`, else the model's own class by
        evidence.instrument);
      * the closest picks: the WIDTH_NN_Q (1st percentile) of each picked
        peak's distance to its nearest neighbour in the same spectrum, in units
        of the model's HWHM AT THAT PEAK'S m/z, is >= tracefirst.SPACING_MIN_RATIO
        (0.3; no fit separates two peaks closer than 0.4 HWHM);
      * the resolution hole: a picker does not report two maxima much closer
        than the true HWHM, so over the peaks whose observable gap the model
        sets (0.4 model HWHM > `tol_ppm`: elsewhere the observables are the
        bins whatever the model says), the peaks with their nearest neighbour
        < 1 model HWHM away, per peak with it 1-2 model HWHM away, must be <=
        WIDTH_HOLE_MAX. Read only when >= WIDTH_HOLE_MIN_PEAKS peaks sit in the
        1-2 HWHM reference and >= WIDTH_HOLE_MIN_SHARE of the peaks read have
        their neighbour within 2 model HWHM (else `hole_note` says why it was
        not read; a model so wide that the reference empties is the spacing
        check's to refuse).

    A too-NARROW model is not refused (its gap falls to the tolerance and the
    observables become the bins, which cannot merge two ions).

    Returns {trusted, reason (None when trusted), class, r_at_200, r200_range,
    nn_q_hwhm, nn_min_hwhm, n_spectra, n_peaks_read, n_active, hole_ratio,
    hole_max, n_hole_ref, hole_note, same_spectrum_merge_share (the share of
    the active peaks whose neighbour lies inside the model's observable gap:
    pairs the model would put into one observable within one spectrum)}. No
    model: trusted False, reason 'no width model' (the stages then use bins)."""
    from peaky.assignment import evidence as EV
    from peaky.batch import timeseries as TS
    from peaky.batch.tracefirst import SPACING_MIN_RATIO
    from peaky.chem.resolution import FIT_FLOOR_HWHM

    rec: dict = {"trusted": False, "reason": None, "class": None, "r_at_200": None,
                 "r200_range": None, "nn_q_hwhm": None, "nn_min_hwhm": float(SPACING_MIN_RATIO),
                 "n_spectra": 0, "n_peaks_read": 0, "n_active": 0, "hole_ratio": None,
                 "hole_max": float(WIDTH_HOLE_MAX), "n_hole_ref": 0, "hole_note": None,
                 "same_spectrum_merge_share": None, "tol_ppm": float(tol_ppm)}
    if resolution is None:
        rec["reason"] = "no width model"
        return rec
    res = TS._coerce_resolution(resolution)
    klass = instrument_class or EV.instrument(res)[0]
    fw200 = float(TS.observable_fwhm(np.array([200.0]), res)[0])
    r200 = 200.0 / fw200 if np.isfinite(fw200) and fw200 > 0 else float("nan")
    rng = WIDTH_R200_RANGE.get(str(klass))
    rec.update({"class": klass, "r_at_200": round(r200, 1) if np.isfinite(r200) else None,
                "r200_range": list(rng) if rng else None})
    why = []
    if not np.isfinite(r200):
        why.append("the model gives no positive width at m/z 200")
    elif rng and not (rng[0] <= r200 <= rng[1]):
        why.append(f"R(200) = {r200:.0f} is outside the plausible {klass} range "
                   f"{rng[0]:.0f}-{rng[1]:.0f}")
    if peaks is not None and len(peaks) and {sample_col, mz_col} <= set(peaks.columns):
        mz_all = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)
        codes, uniq = pd.factorize(peaks[sample_col])
        pick = np.arange(len(uniq))[:: max(1, len(uniq) // WIDTH_NN_SPECTRA)][:WIDTH_NN_SPECTRA]
        parts, acts = [], []
        for c in pick:
            m = np.unique(mz_all[(codes == c) & np.isfinite(mz_all)])
            if len(m) < 3:
                continue
            d = np.diff(m)
            nn = np.minimum(np.r_[np.inf, d], np.r_[d, np.inf])
            parts.append(nn / (0.5 * TS.observable_fwhm(m, res)))
            # where the model sets the observable gap (0.4 HWHM above the tolerance)
            acts.append(FIT_FLOOR_HWHM * 0.5 * TS.observable_fwhm(m, res) > m * float(tol_ppm) * 1e-6)
        if parts:
            a = np.concatenate(parts)
            act = np.concatenate(acts)
            fin = np.isfinite(a)
            a, act = a[fin], act[fin]
            if len(a):
                q = float(np.quantile(a, WIDTH_NN_Q))
                rec.update(nn_q_hwhm=round(q, 4), n_spectra=int(len(parts)), n_peaks_read=int(len(a)),
                           n_active=int(act.sum()))
                if q < SPACING_MIN_RATIO:
                    why.append(f"{WIDTH_NN_Q:.0%} of the spectra's picked neighbours sit within "
                               f"{q:.3g} model HWHM of each other (< {SPACING_MIN_RATIO:g}): the model is "
                               "too wide for the peaks it would group")
                xa = a[act]
                inside = int((xa < 1.0).sum())
                ref = int(((xa >= 1.0) & (xa < 2.0)).sum())
                rec["n_hole_ref"] = ref
                if len(xa):
                    rec["same_spectrum_merge_share"] = round(float(np.mean(xa < FIT_FLOOR_HWHM)), 5)
                if not len(xa):
                    rec["hole_note"] = ("the model's 0.4 HWHM gap is under the tolerance at every peak read: "
                                        "the observables are the bins, the hole is not read")
                elif ref < WIDTH_HOLE_MIN_PEAKS or inside + ref < WIDTH_HOLE_MIN_SHARE * len(xa):
                    rec["hole_note"] = (f"{ref} peak(s) with their neighbour 1-2 model HWHM away, {inside + ref} of "
                                        f"{len(xa)} within 2 HWHM (need >= {WIDTH_HOLE_MIN_PEAKS} and >= "
                                        f"{WIDTH_HOLE_MIN_SHARE:.0%}): nothing to read (a model narrower than the "
                                        "peaks, or sparse spectra), the hole is not read")
                else:
                    hole = inside / ref
                    rec["hole_ratio"] = round(float(hole), 4)
                    if hole > WIDTH_HOLE_MAX:
                        why.append(f"the resolution hole is filled: {inside} picked peak(s) have their nearest "
                                   f"neighbour < 1 model HWHM away against {ref} at 1-2 HWHM (ratio "
                                   f"{hole:.3g} > {WIDTH_HOLE_MAX:g}): the model is wider than the peaks the "
                                   "picker resolves")
    rec["trusted"] = not why
    rec["reason"] = "; ".join(why) or None
    return rec


def _unit_name(resolution) -> str:
    return UNIT_BIN if resolution is None else UNIT_OBSERVABLE


def select_cover_samples(peaks: pd.DataFrame, *, k_min: int = K_MIN, k_max: int = K_MAX,
                         min_gain: float = MIN_GAIN, min_prevalence: int = MIN_PREVALENCE,
                         group_col: str | None = None, tol_ppm: float = BATCH_TOL_PPM,
                         resolution=None, sample_col: str = "sample_item_id", units=None,
                         **table_kw) -> pd.DataFrame:
    """Greedy presence set-cover over the batch's m/z bins (THE RULE; module note).

    `peaks` must be the per-PEAK batch table (`sample_item_id`, `mz`, `height`;
    optionally `datetime_utc`, `sample_item_name`). Returns the selected
    `sample_table()` rows in PICK order with

      pick       1-based greedy order
      role       'cover' (a greedy pick) | 'pad' (richest-TIC pad up to k_min)
      bins_new   universe bins this pick covered for the first time (marginal gain)
      coverage   cumulative fraction of the universe covered after this pick
      <group_col>  the sample's group as a string, when `group_col` is given
                   (a missing group value becomes `UNGROUPED`)

    and `.attrs['selection']` = {method, k, n_samples, n_bins, n_bins_total,
    n_bins_gated, min_prevalence, tol_ppm, achieved_coverage, stop_reason,
    next_gain, k_min, k_max, min_gain[, coverage_by_group, picks_by_group]}.
    `tol_ppm` is the m/z binning tolerance (default `BATCH_TOL_PPM`, the merge's
    tolerance too -- pass the same value to both). `resolution` (the batch's
    peak-width model, chem.resolution.Resolution or its record) makes the
    universe OBSERVABLES instead of bins (module note); `unit` in the meta says
    which ('bin' | 'observable'), and `n_bins` etc. then count observables.
    `units` (optional) are the per-row unit ids `unit_ids` gives for the same
    table and `resolution` (a caller that already has them; not recomputed;
    without a `resolution` the bins of `build_matrix` are used as always).

    Stop reasons: 'gain-floor' (next pick < min_gain of the universe, k >= k_min),
    'k_max' (budget hit while still gaining -- WARN, see `k_max_warning`),
    'exhausted' (every universe bin covered, or every sample taken).
    Fewer than k_min samples -> all are taken. Deterministic for a given table.
    """
    from peaky.batch import timeseries as TS

    if not is_per_peak(peaks):
        raise ValueError("presence-cover selection needs the per-peak batch table "
                         "(a `mz` and a `height` column per peak); a per-sample "
                         "table cannot be binned")
    k_max = max(int(k_max), 1)
    k_min = max(min(int(k_min), k_max), 1)
    min_prevalence = max(int(min_prevalence), 1)
    tab = sample_table(peaks, sample_col=sample_col, **table_kw)
    n = len(tab)
    meta: dict = {"method": "presence-cover", "k": 0, "n_samples": int(n),
                  "n_bins": 0, "n_bins_total": 0, "n_bins_gated": 0,
                  "min_prevalence": min_prevalence, "tol_ppm": float(tol_ppm),
                  "unit": _unit_name(resolution),
                  "achieved_coverage": 0.0, "stop_reason": STOP_EXHAUSTED,
                  "next_gain": 0.0, "k_min": k_min, "k_max": k_max,
                  "min_gain": float(min_gain)}
    if n == 0:
        return _empty(tab, meta)

    if resolution is None:
        mat, _bin_mz = TS.build_matrix(peaks, sample_col=sample_col,
                                       tol_ppm=float(tol_ppm))   # samples x bins
    else:
        # samples x observables: build_matrix's pivot on the observable rule
        uid = (np.asarray(units, dtype=np.int64) if units is not None else
               unit_ids(peaks, tol_ppm=float(tol_ppm), resolution=resolution, sample_col=sample_col))
        kept = uid >= 0
        mat = (pd.DataFrame({sample_col: peaks[sample_col].to_numpy()[kept],
                             "_h": pd.to_numeric(peaks["height"], errors="coerce").to_numpy(dtype=float)[kept],
                             "_u": uid[kept]})
               .pivot_table(index=sample_col, columns="_u", values="_h", aggfunc="sum")
               if kept.any() else pd.DataFrame())
    if mat.shape[1] == 0:
        return _empty(tab, meta)
    A_all = (mat > 0).to_numpy()                       # presence; NaN -> False
    samples = np.asarray(mat.index)
    prev = A_all.sum(axis=0)
    gate = _prevalence_gate(prev, min_prevalence)
    A = A_all[:, gate]
    n_bins = int(A.shape[1])
    if n_bins == 0:
        # EVERY bin gated out, which the >=1 fallback above leaves possible only
        # when no peak anywhere has a positive height. An empty universe has no
        # coverage to report: `covered.mean()` is NaN (plus numpy warnings), and
        # that NaN would reach `coverage`, `achieved_coverage` and a bare `NaN`
        # token in batch_summary.json. Nothing to cover -> nothing to select,
        # the same answer as the empty matrix above.
        meta.update(n_bins_total=int(A_all.shape[1]), n_bins_gated=int((~gate).sum()))
        return _empty(tab, meta)
    gain_floor = float(min_gain) * n_bins

    # gain_floor is a fraction of the GATED universe (n_bins), not of all bins:
    # the singletons the prevalence gate dropped are not coverable, so counting
    # them would scale the floor by an irrelevant, instrument-dependent number.
    covered = np.zeros(n_bins, dtype=bool)
    picked: list[int] = []
    gains: list[int] = []
    covs: list[float] = []
    stop, next_gain = STOP_EXHAUSTED, 0
    while len(picked) < len(samples):
        g = (A & ~covered[None, :]).sum(axis=1)
        if picked:
            g[picked] = -1
        # TIE-BREAK: argmax returns the FIRST maximum, and build_matrix pivots on
        # the sample id, so equal-gain samples resolve to the lexicographically
        # smallest sample_item_id. Deterministic and input-order independent.
        j = int(g.argmax())
        gj = int(g[j])
        # stop-check precedence: exhausted, then gain-floor, then k_max (a pick
        # that adds nothing is never taken, even below k_min; the budget is the
        # last word only while the batch is still gaining above the floor).
        if gj <= 0:
            stop, next_gain = STOP_EXHAUSTED, 0
            break
        if len(picked) >= k_min and gj < gain_floor:
            stop, next_gain = STOP_GAIN, gj
            break
        if len(picked) >= k_max:
            stop, next_gain = STOP_KMAX, gj
            break
        picked.append(j)
        covered |= A[j]
        gains.append(gj)
        covs.append(float(covered.mean()))
    roles = [ROLE_COVER] * len(picked)

    # pad to k_min with the richest remaining samples (tiny batch, or the bins
    # ran out early): cheap cross-file corroboration, never fewer than k_min.
    if len(picked) < min(k_min, len(samples)):
        tic = (tab.set_index(sample_col)["tic"].reindex(samples).fillna(0.0).to_numpy()
               if "tic" in tab.columns else np.zeros(len(samples)))
        # TIE-BREAK: a stable sort on descending tic, so equal-TIC samples keep
        # the matrix's (sorted-id) row order -- same determinism as the cover.
        for j in np.argsort(-tic, kind="stable"):
            j = int(j)
            if j in picked:
                continue
            picked.append(j); gains.append(0); roles.append(ROLE_PAD)
            covs.append(float(covered.mean()))
            if len(picked) >= min(k_min, len(samples)):
                break

    sel = tab.set_index(sample_col).loc[samples[picked]].reset_index()
    sel["pick"] = np.arange(1, len(picked) + 1)
    sel["role"] = roles
    sel["bins_new"] = np.asarray(gains, dtype=int)
    sel["coverage"] = np.round(np.asarray(covs, dtype=float), 4)
    meta.update(k=int(len(picked)), n_bins=n_bins, n_bins_total=int(A_all.shape[1]),
                n_bins_gated=int((~gate).sum()),
                achieved_coverage=round(float(covered.mean()), 4), stop_reason=stop,
                next_gain=round(next_gain / n_bins, 4) if n_bins else 0.0)

    if group_col is not None:
        if group_col not in peaks.columns:
            raise KeyError(f"group_col {group_col!r} not in peaks columns "
                           f"(got {list(peaks.columns)[:8]})")
        # Normalise the labels to str ONCE, before the set and the sort: a missing
        # group value is a real state (the pool warns about ungrouped peak rows
        # and leaves them in the table it hands us), and on pandas >= 3
        # `astype(str)` no longer turns NaN into "nan", so the labels would stay
        # a str/float mix and `sorted(set(...))` would raise. Ungrouped samples
        # still carry bins and are still selectable; they just group under
        # UNGROUPED, which no per-group report matches.
        gser = peaks.groupby(sample_col)[group_col].first().reindex(samples)
        grp = gser.astype(str).where(gser.notna(), UNGROUPED).to_numpy()
        sel[group_col] = grp[picked]
        cov_by, picks_by = {}, {}
        pick_mask = np.zeros(len(samples), dtype=bool)
        pick_mask[picked] = True
        for gname in sorted(set(grp)):
            rows = grp == gname
            gbins = A[rows].any(axis=0)
            nb = int(gbins.sum())
            cov_by[gname] = round(float((covered & gbins).sum() / nb), 4) if nb else 0.0
            picks_by[gname] = int((rows & pick_mask).sum())
        meta["coverage_by_group"] = cov_by
        meta["picks_by_group"] = picks_by
    sel.attrs["selection"] = meta
    return sel


def select_cover_sample_ids(peaks: pd.DataFrame, *, sample_col: str = "sample_item_id",
                            **kw) -> list:
    """Convenience: just the selected `sample_item_id`s (pick order)."""
    return select_cover_samples(peaks, sample_col=sample_col, **kw)[sample_col].tolist()


def k_max_warning(meta: dict | None) -> str | None:
    """The warning text for a selection that hit its `k_max` budget while the
    batch was still gaining (the next sample would have added `next_gain` of the
    universe); None otherwise."""
    if not meta or meta.get("stop_reason") != STOP_KMAX:
        return None
    return (f"selection hit k_max={meta.get('k_max')} while still gaining "
            f"({meta.get('next_gain', 0) * 100:.2f}% of {meta.get('n_bins')} bins per "
            f"extra sample; achieved coverage {meta.get('achieved_coverage', 0):.1%}) "
            f"-- raise --k-max to cover more of this batch")


def describe(meta: dict | None) -> str:
    """One log line for a selection meta dict."""
    m = meta or {}
    what = "observables" if m.get("unit") == UNIT_OBSERVABLE else "m/z bins"
    s = (f"presence-cover: {m.get('k', 0)} samples of {m.get('n_samples', '?')} cover "
         f"{m.get('achieved_coverage', 0):.1%} of {m.get('n_bins', 0)} {what} "
         f"(present in >={m.get('min_prevalence', MIN_PREVALENCE)} samples; "
         f"{m.get('n_bins_gated', 0)} singleton bins gated out); "
         f"stop={m.get('stop_reason')}")
    if m.get("stop_reason") == STOP_GAIN:
        s += f" (next pick would add {m.get('next_gain', 0):.2%})"
    return s


def unit_territory(lo, hi, lo_all, hi_all) -> tuple[np.ndarray, np.ndarray]:
    """For units with batch spans [`lo`, `hi`], the limits a membership test may
    widen them to: the midpoints to the neighbouring units among ALL the batch's
    units ([`lo_all`, `hi_all`], disjoint), -inf / +inf at the ends. Since the
    clump split (module note) two units can sit closer than the bin tolerance,
    and a widening by the tolerance would claim the neighbour's rows."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    la = np.asarray(lo_all, dtype=float)
    ha = np.asarray(hi_all, dtype=float)
    ok = np.isfinite(la) & np.isfinite(ha)
    o = np.argsort(la[ok], kind="mergesort")
    la, ha = la[ok][o], ha[ok][o]
    if not len(la):
        return np.full(lo.shape, -np.inf), np.full(hi.shape, np.inf)
    # the unit before (the largest hi_all < lo) and after (the smallest lo_all > hi); disjoint
    # spans sorted by lo are sorted by hi too
    j_prev = np.searchsorted(ha, lo, side="left") - 1
    j_next = np.searchsorted(la, hi, side="right")
    prev_hi = np.where(j_prev >= 0, ha[np.clip(j_prev, 0, None)], -np.inf)
    next_lo = np.where(j_next < len(la), la[np.clip(j_next, None, len(la) - 1)], np.inf)
    with np.errstate(invalid="ignore"):
        lo_lim = np.where(np.isfinite(prev_hi), 0.5 * (prev_hi + lo), -np.inf)
        hi_lim = np.where(np.isfinite(next_lo), 0.5 * (hi + next_lo), np.inf)
    return lo_lim, hi_lim


def in_unit_spans(mz, lo, hi, *, tol_ppm: float, floor_da: float = 0.0,
                  lo_lim=None, hi_lim=None) -> np.ndarray:
    """True where `mz` lies on one of the units whose m/z spans over the batch
    are [`lo`, `hi`] (disjoint, as the gap rule and the clump split make them),
    widened by max(`tol_ppm` of the span's end, `floor_da`) for a per-file
    centroid read a hair off the batch's -- but never past `lo_lim` / `hi_lim`
    (`unit_territory`: halfway to the next unit of the batch, which since the
    clump split can sit closer than the tolerance). Membership, not distance to
    a centroid: on a TOF an observable is up to one FWHM wide, and its centroid
    can sit tens of ppm from the row a file read (module note, OBSERVABLES)."""
    m = np.asarray(mz, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    llim = np.full(lo.shape, -np.inf) if lo_lim is None else np.asarray(lo_lim, dtype=float)
    hlim = np.full(hi.shape, np.inf) if hi_lim is None else np.asarray(hi_lim, dtype=float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    lo, hi, llim, hlim = lo[ok], hi[ok], llim[ok], hlim[ok]
    if not len(lo) or not len(m):
        return np.zeros(m.shape, dtype=bool)
    o = np.argsort(lo, kind="mergesort")
    lo, hi, llim, hlim = lo[o], hi[o], llim[o], hlim[o]
    lo_x = np.maximum(lo - np.maximum(lo * float(tol_ppm) * 1e-6, float(floor_da)), np.minimum(llim, lo))
    hi_x = np.minimum(hi + np.maximum(hi * float(tol_ppm) * 1e-6, float(floor_da)), np.maximum(hlim, hi))
    hi_run = np.maximum.accumulate(hi_x)            # widened spans may touch: any of them
    j = np.searchsorted(lo_x, np.where(np.isfinite(m), m, -np.inf), side="right") - 1
    return np.isfinite(m) & (j >= 0) & (m <= hi_run[np.clip(j, 0, None)])


# ---------------------------------------------------------------------------
# the residual stage: what the cover left behind, and where to assign it
# ---------------------------------------------------------------------------
def residual_universe(peaks: pd.DataFrame, *, assigned, stamped=None, brightness=None,
                      min_sn: float = BRIGHT_SN, min_cps: float | None = None,
                      tol_ppm: float = BATCH_TOL_PPM, resolution=None, rule: "BrightRule | None" = None,
                      sample_col: str = "sample_item_id", mz_col: str = "mz",
                      height_col: str = "height") -> pd.DataFrame:
    """The units the residual stage targets (module note, THE RESIDUAL STAGE, THE COVERAGE RULE).

    Units are the cover's (`unit_ids` at `tol_ppm` / `resolution`: observables with a width model,
    else the 6 ppm bins of `build_matrix`), read off the long table. The universe is THE RULE's
    (`bright_rule`): every unit with a row at brightness >= `min_sn` in some spectrum (one spectrum
    is enough). A universe unit is a TARGET when it is

      (a) not HELD: bright (>= `min_sn`) in none of the files in `assigned` (the cover's and the
          episode stage's sample ids) -- present there below `min_sn` does not hold it;
      (b) unexplained by the whole-batch stamp: `stamped`, when given, is a boolean per ROW of
          `peaks` (True = the peak carries an ion stamp, `annotate_peaks`' `ion_formula`), and a
          unit holding any stamped peak is explained -- an isotope satellite or reagent line the
          stamp already names is not re-targeted; and
      (c) at or above `min_cps` at its maximum when that absolute floor is given (None: none).

    `brightness` is the per-row S/N (`brightness()`; computed when None); `rule` a `bright_rule`
    of the same table (reused: its units, S/N and universe), which then decides `min_sn`.

    A unit that passes all three is then TIERED against any saturating neighbour (a unit within
    `timeseries.SIDELOBE_DMZ` that reaches `SIDELOBE_MIN_PARENT` somewhere -- its MAXIMUM, not the
    batch median the channel flagger uses: a plume ion saturates only in the samples where its
    sidelobe appears), the way `flag_sidelobe_channels` tiers a channel:

      * `TIER_SIDELOBE` -- over the samples holding both, the neighbour's median clears
        SIDELOBE_MIN_PARENT and >= SIDELOBE_FACTOR x the unit's, there are >= SIDELOBE_MIN_PAIRS
        of them, and the height ratio is locked (cv < SIDELOBE_CV): a confirmed ringing sidelobe.
        DROPPED (a file would only label it an artifact); returned in `.attrs['sidelobes']`,
        counted as `n_sidelobe`.
      * `TIER_SUSPECT` -- too few shared samples to test the ratio, but cleanup's static rule
        holds in the sample where the unit peaks in height. KEPT: a real ion near a bright peak
        does get assigned; `select_residual_cover` covers suspects last. Counted as `n_suspect`.
      * `TIER_CLEAN` -- no such neighbour, or the ratio was measured and varies.

    Returns one row per target, ascending m/z: `bin` (the unit's number; with a width model the
    6 ppm bin of its brightest row, a label), `bin_mz` (height-weighted mean), `prevalence`
    (samples present), `n_bright` (samples bright), `max_cps`, `max_sn` (its brightest S/N),
    `sample_at_max` (where that is; ties -> the smallest id), `klass` / `single_spectrum` (THE
    RULE's class), `tier`, `sidelobe_of`, `n_pairs`, `ratio_cv`, `mz_lo` / `mz_hi` (its span over
    the batch: `in_unit_spans`), `mz_lo_lim` / `mz_hi_lim` (`unit_territory`) and, on observables,
    `observable` (what `select_residual_cover` targets, `covered_by`'s key).
    `.attrs['residual']` records the funnel -- n_universe (bright units), n_held, n_uncovered
    (= not held), n_present_only (not held, but present below `min_sn` in an assigned file),
    n_explained, n_below_floor (under `min_cps`), n_sidelobe, n_suspect, n_residual (the rows),
    by_class (of the rows), min_sn, min_cps, unit, tol_ppm, edge_median_cps;
    `.attrs['not_targeted']` {unit -> REASON_STAMP | REASON_MIN_CPS | REASON_SIDELOBE} for the
    units not held that are not targets; `.attrs['sidelobes']` the dropped rows (records) and
    `.attrs['edge_cps']` the per-sample noise edge ({sample id -> cps}) for the caller's
    admission gate. Plain containers on purpose: pandas compares `.attrs`."""
    from peaky.batch import timeseries as TS

    cols = ["bin", "bin_mz", "prevalence", "n_bright", "max_cps", "max_sn", "sample_at_max", "klass",
            "single_spectrum", "tier", "sidelobe_of", "n_pairs", "ratio_cv", "mz_lo", "mz_hi",
            "mz_lo_lim", "mz_hi_lim"]
    if resolution is not None:
        cols = cols + ["observable"]
    meta: dict = {"n_universe": 0, "n_held": 0, "n_uncovered": 0, "n_present_only": 0, "n_explained": 0,
                  "n_below_floor": 0, "n_sidelobe": 0, "n_suspect": 0, "n_residual": 0,
                  "by_class": {c: 0 for c in RULE_CLASSES},
                  "min_sn": float(min_sn) if rule is None else float(rule.meta["min_sn"]), "min_cps": min_cps,
                  "tol_ppm": float(tol_ppm), "unit": _unit_name(resolution), "edge_median_cps": None}

    def _out(rows: pd.DataFrame, edge: pd.Series, sidelobes: pd.DataFrame | None = None,
             not_targeted: dict | None = None) -> pd.DataFrame:
        rows.attrs["residual"] = meta
        rows.attrs["assigned"] = [str(x) for x in (assigned or [])]
        rows.attrs["edge_cps"] = {k: float(v) for k, v in edge.items()}
        rows.attrs["sidelobes"] = (sidelobes.to_dict("records") if sidelobes is not None else [])
        rows.attrs["not_targeted"] = dict(not_targeted or {})
        return rows

    if peaks is None or not len(peaks) or not is_per_peak(peaks, mz_col=mz_col, height_col=height_col):
        return _out(pd.DataFrame(columns=cols), pd.Series(dtype=float))
    if rule is None:
        rule = bright_rule(peaks, brightness=brightness, min_sn=min_sn, tol_ppm=tol_ppm, resolution=resolution,
                           sample_col=sample_col, mz_col=mz_col, height_col=height_col)
    b_all = rule.units
    if len(b_all) != len(peaks):
        raise ValueError(f"the rule was built on another table ({len(b_all)} rows, peaks {len(peaks)})")
    keep = b_all >= 0
    h_all = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
    s_all = peaks[sample_col].to_numpy()
    edge = pd.Series(h_all[keep]).groupby(s_all[keep]).quantile(EDGE_Q)      # by sample id
    meta["edge_median_cps"] = round(float(edge.median()), 3) if len(edge) else None
    if not keep.any() or not len(rule.universe):
        return _out(pd.DataFrame(columns=cols), edge)
    b = b_all[keep]
    s_ = s_all[keep]
    h = h_all[keep]
    mz = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)[keep]
    n_bins = int(b.max()) + 1
    pres = h > 0                                       # presence, as build_matrix's `> 0`
    pairs = pd.DataFrame({"b": b[pres], "s": s_[pres]}).drop_duplicates()
    prev = np.bincount(pairs["b"].to_numpy(), minlength=n_bins)
    uni = rule.universe
    uu = uni["unit"].to_numpy(dtype=np.int64)
    in_uni = np.zeros(n_bins, dtype=bool)
    in_uni[uu] = True
    held = np.zeros(n_bins, dtype=bool)
    held[uu[rule.held(assigned)]] = True
    in_pick = np.isin(s_, np.asarray(list(assigned or []), dtype=object))
    present = np.bincount(b[pres & in_pick], minlength=n_bins) > 0
    if stamped is not None:
        st = np.asarray(stamped, dtype=bool)
        if len(st) != len(b_all):
            raise ValueError(f"stamped has {len(st)} rows, peaks {len(b_all)}")
        explained = np.bincount(b[st[keep]], minlength=n_bins) > 0
    else:
        explained = np.zeros(n_bins, dtype=bool)
    hmax = pd.Series(h).groupby(b).max().reindex(range(n_bins)).to_numpy(dtype=float)
    ok = np.ones(n_bins, dtype=bool)
    if min_cps is not None:
        ok &= np.nan_to_num(hmax, nan=-np.inf) >= float(min_cps)
    uncovered = in_uni & ~held
    residual = uncovered & ~explained & ok
    not_targeted = {int(x): REASON_STAMP for x in np.flatnonzero(uncovered & explained)}
    not_targeted.update({int(x): REASON_MIN_CPS for x in np.flatnonzero(uncovered & ~explained & ~ok)})
    meta.update(n_universe=int(in_uni.sum()), n_held=int((in_uni & held).sum()),
                n_uncovered=int(uncovered.sum()), n_present_only=int((uncovered & present).sum()),
                n_explained=int((uncovered & explained).sum()),
                n_below_floor=int((uncovered & ~explained & ~ok).sum()),
                n_residual=int(residual.sum()))
    if not residual.any():
        return _out(pd.DataFrame(columns=cols), edge, not_targeted=not_targeted)
    rid = np.flatnonzero(residual)
    wsum = np.bincount(b, weights=mz * h, minlength=n_bins)
    hsum = np.bincount(b, weights=h, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_mz = np.where(hsum > 0, wsum / hsum, np.nan)
    # where each target peaks in HEIGHT (the sidelobe tiers read heights): ties -> the smallest id
    sub = np.isin(b, rid)
    top = (pd.DataFrame({"bin": b[sub], "h": h[sub], "s": s_[sub], "row": np.flatnonzero(sub)})
             .sort_values(["bin", "h", "s"], ascending=[True, False, True], kind="mergesort")
             .drop_duplicates("bin").set_index("bin"))
    tier, sl_of, n_pairs, r_cv = _sidelobe_tiers(
        rid, bin_mz, hmax, b, s_, h, top["s"],
        dmz=TS.SIDELOBE_DMZ, factor=TS.SIDELOBE_FACTOR, min_parent=TS.SIDELOBE_MIN_PARENT,
        cv_max=TS.SIDELOBE_CV, min_pairs=TS.SIDELOBE_MIN_PAIRS)
    span_lo = pd.Series(mz).groupby(b).min()
    span_hi = pd.Series(mz).groupby(b).max()
    mz_lo = span_lo.reindex(rid).to_numpy(dtype=float)
    mz_hi = span_hi.reindex(rid).to_numpy(dtype=float)
    lim_lo, lim_hi = unit_territory(mz_lo, mz_hi, span_lo.to_numpy(dtype=float), span_hi.to_numpy(dtype=float))
    ui = uni.set_index("unit")
    rows = pd.DataFrame({"bin": rid, "bin_mz": bin_mz[rid], "prevalence": prev[rid],
                         "n_bright": ui["n_bright"].reindex(rid).to_numpy(dtype=np.int64),
                         "max_cps": hmax[rid], "max_sn": np.round(ui["max_sn"].reindex(rid).to_numpy(dtype=float), 3),
                         "sample_at_max": ui["sample_at_max"].reindex(rid).to_numpy(),
                         "klass": ui["klass"].reindex(rid).to_numpy(),
                         "single_spectrum": ui["single_spectrum"].reindex(rid).to_numpy(dtype=bool),
                         "tier": tier, "sidelobe_of": sl_of, "n_pairs": n_pairs,
                         "ratio_cv": r_cv, "mz_lo": mz_lo, "mz_hi": mz_hi,
                         "mz_lo_lim": lim_lo, "mz_hi_lim": lim_hi})
    if resolution is not None:
        b6 = TS.bin_ids(peaks, tol_ppm=tol_ppm, mz_col=mz_col, height_col=height_col,
                        sample_col=sample_col)[keep]
        rows["observable"] = rid
        rows["bin"] = b6[top["row"].reindex(rid).to_numpy(dtype=np.int64)]
    rows = rows.sort_values("bin_mz", kind="mergesort").reset_index(drop=True)
    drop = (rows["tier"] == TIER_SIDELOBE).to_numpy()
    sidelobes = rows[drop].reset_index(drop=True)
    _key = "observable" if resolution is not None else "bin"
    not_targeted.update({int(x): REASON_SIDELOBE for x in sidelobes[_key]})
    rows = rows[~drop].reset_index(drop=True)
    vc = rows["klass"].value_counts()
    meta.update(n_sidelobe=int(drop.sum()),
                n_suspect=int((rows["tier"] == TIER_SUSPECT).sum()),
                n_residual=int(len(rows)), by_class={c: int(vc.get(c, 0)) for c in RULE_CLASSES})
    return _out(rows, edge, sidelobes, not_targeted)


def _sidelobe_tiers(rid, bin_mz, hmax, b, s_, h, at_max, *, dmz: float, factor: float,
                    min_parent: float, cv_max: float, min_pairs: int):
    """Tier each candidate bin in `rid` against the bins within `dmz` that reach
    `min_parent` somewhere (`hmax`, per bin) (module note / `residual_universe`).
    Returns four arrays aligned with `rid`: tier (TIER_*), the deciding
    neighbour's m/z (NaN if none), the number of samples holding both, and the
    candidate/neighbour height-ratio cv (NaN when not measurable). Per neighbour
    the outcome is: ratio measured over >= `min_pairs` shared samples in which
    the neighbour's median clears `min_parent` and >= `factor` x the candidate's
    -> 'sidelobe' if locked (cv < `cv_max`) else 'independent'; otherwise
    cleanup's static rule in the sample where the candidate peaks (the neighbour
    there >= `min_parent` and >= `factor` x the candidate) -> 'suspect'; else
    nothing. The bin's tier is SIDELOBE if any neighbour confirms one, else
    SUSPECT if any neighbour is a static suspect, else CLEAN (a measured
    independent neighbour is still recorded, for the reader)."""
    n = len(rid)
    tier = np.array([TIER_CLEAN] * n, dtype=object)
    parent = np.full(n, np.nan)
    npairs = np.zeros(n, dtype=int)
    rcv = np.full(n, np.nan)
    if n == 0:
        return tier, parent, npairs, rcv
    bright = np.flatnonzero(np.nan_to_num(hmax, nan=0.0) >= min_parent)
    if not len(bright):
        return tier, parent, npairs, rcv
    pmz = bin_mz[bright]                                 # ascending (bins are)
    cands: dict[int, list[int]] = {}
    for k, c in enumerate(rid):
        lo, hi = np.searchsorted(pmz, [bin_mz[c] - dmz, bin_mz[c] + dmz])
        # every saturating bin within dmz except the candidate's own: bins are
        # distinct by the gap rule, and a ringing sidelobe at m/z 100 sits only
        # ~1-1.5 mDa from its parent (the channel flagger's 1.5 mDa exclusion
        # skips a merged ION's own track, which has no analogue here)
        ps = [int(bright[j]) for j in range(lo, hi) if int(bright[j]) != int(c)]
        if ps:
            cands[k] = ps
    if not cands:
        return tier, parent, npairs, rcv
    need = sorted({int(rid[k]) for k in cands} | {p for ps in cands.values() for p in ps})
    sub = np.isin(b, need)
    H = (pd.DataFrame({"s": s_[sub], "b": b[sub], "h": h[sub]})
           .pivot_table(index="s", columns="b", values="h", aggfunc="sum"))
    for k, ps in cands.items():
        c = int(rid[k])
        if c not in H.columns:
            continue
        hc = H[c].fillna(0.0)
        s_max = at_max.get(c)
        verdicts = []                       # (rank, parent_mz, n_pairs, cv); rank 2 sidelobe, 1 suspect, 0 independent
        for p in ps:
            if p not in H.columns:
                continue
            hp = H[p].fillna(0.0)
            both = (hc > 0) & (hp > 0)
            npair = int(both.sum())
            if (npair >= min_pairs and float(hp[both].median()) >= min_parent
                    and float(hp[both].median()) >= factor * float(hc[both].median())):
                ratio = (hc[both] / hp[both]).replace([np.inf, -np.inf], np.nan).dropna()
                if len(ratio) >= min_pairs and ratio.mean() > 0:
                    cv = float(ratio.std() / ratio.mean())
                    verdicts.append((2 if cv < cv_max else 0, float(bin_mz[p]), npair, cv))
                    continue
            if s_max is not None and s_max in H.index:
                hp_s, hc_s = float(hp.get(s_max, 0.0)), float(hc.get(s_max, 0.0))
                if hp_s >= min_parent and hc_s > 0 and hp_s >= factor * hc_s:
                    verdicts.append((1, float(bin_mz[p]), npair, np.nan))
        if not verdicts:
            continue
        rank, pm, npair, cv = max(verdicts, key=lambda v: (v[0], -abs(v[1] - bin_mz[c])))
        tier[k] = {2: TIER_SIDELOBE, 1: TIER_SUSPECT, 0: TIER_CLEAN}[rank]
        parent[k], npairs[k], rcv[k] = pm, npair, cv
    return tier, parent, npairs, rcv


def select_residual_cover(peaks: pd.DataFrame, bins: pd.DataFrame, *, brightness=None,
                          rule: "BrightRule | None" = None, min_sn: float | None = None,
                          frac_of_max: float = RESIDUAL_FRAC_OF_MAX,
                          k_max: int | None = RESIDUAL_K_MAX, min_height=None, exclude: dict | None = None,
                          tol_ppm: float = BATCH_TOL_PPM, resolution=None,
                          sample_col: str = "sample_item_id",
                          height_col: str = "height", **table_kw) -> pd.DataFrame:
    """Greedy cover of the residual targets by the samples in which they are BRIGHT (THE RULE).

    `bins` is `residual_universe`'s table (its `bin`, or `observable`, column). A sample counts for
    a target only through ONE ROW of the target there that is, all at once: bright (its S/N --
    `brightness` per row, or the `rule`'s -- >= `min_sn`: None -> the `rule`'s, else the universe's
    `attrs['residual']['min_sn']`, else BRIGHT_SN); at >= `frac_of_max` x the target's maximum S/N
    over the batch (the target is assigned where it stands tall, with its isotopes visible);
    ADMISSIBLE in that file (`rule.admit`, admission.admit_labels: height gate OR brightness OR
    persistence -- the same rule the file's own run admits by, so a covered target is one the file
    searches); and, when `min_height` (a mapping sample id -> cps) is given, at or above that
    sample's value (a missing/NaN entry binds nothing). S/N and height are read off the same row,
    never a sample's best of each. `exclude` ({sample id -> reason}) names samples that cannot be
    assigned (a time slice without the local scorer): never picked; a target only they count for is
    BLOCKED (`.attrs['blocked']` {target -> reason}). Each pick is the sample counting for the
    most not-yet-covered targets, CLEAN targets first: a `tier` column marks the sidelobe SUSPECTS
    (`residual_universe`) and the gain is lexicographic -- one clean target outranks any number of
    suspects. Stop when the next sample would add no target ('exhausted'); `k_max` (default None:
    no cap) is an optional safety cap -- reached while targets remain coverable, the stage stops on
    'k_max' and the rule does not hold (`residual_cap_warning`). No targets -> nothing ('empty').
    Tie-break as the cover's: the lexicographically smallest id.

    Returns the same table shape as `select_cover_samples` -- the `sample_table` rows in pick order
    with `pick`, `role` (`ROLE_RESIDUAL`), `bins_new` (targets this pick covered first) and
    `coverage` (cumulative fraction of the targets) -- with `.attrs['selection']` = {method, k,
    n_samples, n_bins, min_sn, frac_of_max, k_max, achieved_coverage, stop_reason, next_gain,
    n_unassignable, n_blocked, n_left_by_cap, n_single_spectrum_only_picks}, `.attrs['covered_by']` =
    {target -> the sample id of the pick that first covered it}, `.attrs['unassignable']` (targets
    no sample counts for: bright only where its file's admission refuses it), `.attrs['blocked']`
    and `.attrs['left_by_cap']` (targets a binding cap left out). Single-spectrum-only picks are
    counted by THE definition (`single_spectrum_only` over the units each pick newly holds, from the
    universe's `attrs['assigned']`; `count_single_only_picks`) when `rule` is given, else over the
    targets each pick newly covers.

    A universe built on observables (an `observable` column) is targeted by observable and needs
    the same `resolution`; `covered_by` is then keyed on the observable number."""
    cap = None if k_max is None else max(int(k_max), 1)
    key = "observable" if bins is not None and "observable" in bins.columns else "bin"
    if bins is not None and len(bins) and (key == "observable") != (resolution is not None):
        raise ValueError("select_residual_cover: the residual universe and this call disagree on the "
                         "unit (pass the residual_universe's `resolution` to both)")
    tab = sample_table(peaks, sample_col=sample_col, **table_kw) if peaks is not None and len(peaks) \
        else pd.DataFrame(columns=[sample_col])
    msn = (float(min_sn) if min_sn is not None else float(rule.meta["min_sn"]) if rule is not None
           else float(((bins.attrs.get("residual") or {}) if bins is not None else {}).get("min_sn", BRIGHT_SN)))
    meta: dict = {"method": "residual-cover", "k": 0, "n_samples": int(len(tab)),
                  "n_bins": int(len(bins)) if bins is not None else 0, "min_sn": msn,
                  "frac_of_max": float(frac_of_max), "k_max": cap,
                  "achieved_coverage": 0.0, "stop_reason": STOP_EMPTY, "next_gain": 0.0,
                  "n_unassignable": 0, "n_blocked": 0, "n_left_by_cap": 0, "n_single_spectrum_only_picks": 0}

    def _none(out_meta, unassignable=(), blocked=None):
        out = _empty(tab, out_meta)
        out.attrs["covered_by"] = {}
        out.attrs["unassignable"] = [int(x) for x in unassignable]
        out.attrs["blocked"] = dict(blocked or {})
        out.attrs["left_by_cap"] = []
        return out

    if bins is None or not len(bins) or not len(tab):
        return _none(meta)
    target = np.asarray(bins[key], dtype=np.int64)
    admit = None
    if rule is not None:
        b_all, sn, admit = rule.units, rule.sn, rule.admit
    else:
        b_all = unit_ids(peaks, tol_ppm=tol_ppm, resolution=resolution, height_col=height_col,
                         sample_col=sample_col)
        if brightness is None:
            brightness, _ = _row_brightness(peaks, height_col=height_col, sample_col=sample_col)
        sn = np.asarray(pd.to_numeric(pd.Series(np.asarray(brightness)), errors="coerce"), dtype=float)
    if len(b_all) != len(peaks) or len(sn) != len(peaks):
        raise ValueError("select_residual_cover: units / brightness are not aligned to `peaks`")
    h_all = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
    rows = np.flatnonzero(np.isin(b_all, target) & (h_all > 0))
    rs = peaks[sample_col].to_numpy()[rows]
    rh = h_all[rows]
    rsn = np.nan_to_num(np.asarray(sn, dtype=float)[rows], nan=-np.inf)
    tpos = pd.Series(np.arange(len(target)), index=target)
    rt = tpos.reindex(b_all[rows]).to_numpy(dtype=np.int64)
    # each target's maximum S/N over the batch (any row): the frac_of_max reference
    smax = np.full(len(target), -np.inf)
    np.maximum.at(smax, rt, rsn)
    # ONE row must carry everything (bright, tall, admissible, above min_height)
    ok = (rsn >= msn) & (rsn >= float(frac_of_max) * smax[rt])
    if admit is not None:
        ok &= np.asarray(admit, dtype=bool)[rows]
    if min_height is not None:
        mh = pd.Series(min_height, dtype=float).reindex(pd.unique(rs)) if len(rs) else pd.Series(dtype=float)
        mh_row = pd.Series(rs).map(mh).to_numpy(dtype=float)
        ok &= ~np.isfinite(mh_row) | (rh >= np.where(np.isfinite(mh_row), mh_row, 0.0))
    samples = np.asarray(sorted(set(rs.tolist()), key=str), dtype=object)    # sorted ids (the tie-break order)
    spos = pd.Series(np.arange(len(samples)), index=samples)
    good = np.zeros((len(samples), len(target)), dtype=bool)
    if ok.any():
        good[spos.reindex(rs[ok]).to_numpy(dtype=np.int64), rt[ok]] = True
    n_t = len(target)
    unassignable = target[~good.any(axis=0)] if len(samples) else target
    blocked: dict = {}
    if exclude:
        _ex_ids = {str(k) for k in exclude}
        ex = np.asarray([str(x) in _ex_ids for x in samples], dtype=bool)
        if ex.any():
            only_ex = good[ex].any(axis=0) & ~good[~ex].any(axis=0)
            reason_of = {str(k): v for k, v in exclude.items()}
            for t in np.flatnonzero(only_ex):
                j = int(np.flatnonzero(good[:, t] & ex)[0])
                blocked[int(target[t])] = reason_of[str(samples[j])]
            good[ex] = False
    susp = ((bins["tier"].astype(str) == TIER_SUSPECT).to_numpy()
            if "tier" in bins.columns else np.zeros(n_t, dtype=bool))
    single = (bins["single_spectrum"].astype(bool).to_numpy()
              if "single_spectrum" in bins.columns else np.zeros(n_t, dtype=bool))
    weight = np.where(susp, 1, n_t + 1)
    covered = np.zeros(n_t, dtype=bool)
    covered_by: dict = {}
    picked: list[int] = []
    gains: list[int] = []
    covs: list[float] = []
    n_single_only = 0
    stop, next_gain = STOP_EXHAUSTED, 0
    while len(picked) < len(samples):
        fresh = good & ~covered[None, :]
        g = (fresh * weight[None, :]).sum(axis=1)
        if picked:
            g[picked] = -1
        j = int(g.argmax())              # first maximum = smallest sample id
        gj = int(fresh[j].sum())         # targets this pick would add (any tier)
        if g[j] <= 0:
            stop, next_gain = STOP_EXHAUSTED, 0
            break
        if cap is not None and len(picked) >= cap:
            stop, next_gain = STOP_KMAX, gj
            break
        new = good[j] & ~covered
        for t in np.flatnonzero(new):
            covered_by[int(target[t])] = samples[j]
        if rule is None:
            n_single_only += single_spectrum_only(new, single)
        picked.append(j)
        covered |= good[j]
        gains.append(gj)
        covs.append(float(covered.mean()))
    if rule is not None:
        n_single_only = count_single_only_picks(rule, [samples[j] for j in picked],
                                                before=(bins.attrs.get("assigned") or []))
    left = target[~covered & good.any(axis=0)] if stop == STOP_KMAX else target[:0]
    meta.update(n_unassignable=int(len(unassignable)), n_blocked=int(len(blocked)), n_left_by_cap=int(len(left)),
                n_single_spectrum_only_picks=int(n_single_only))
    if not picked:
        meta.update(stop_reason=stop if n_t else STOP_EMPTY, next_gain=0.0)
        out = _none(meta, unassignable, blocked)
        out.attrs["left_by_cap"] = [int(x) for x in left]
        return out
    sel = tab.set_index(sample_col).loc[samples[picked]].reset_index()
    sel["pick"] = np.arange(1, len(picked) + 1)
    sel["role"] = ROLE_RESIDUAL
    sel["bins_new"] = np.asarray(gains, dtype=int)
    sel["coverage"] = np.round(np.asarray(covs, dtype=float), 4)
    meta.update(k=int(len(picked)), achieved_coverage=round(float(covered.mean()), 4),
                stop_reason=stop, next_gain=round(next_gain / n_t, 4) if n_t else 0.0)
    sel.attrs["selection"] = meta
    sel.attrs["covered_by"] = covered_by
    sel.attrs["unassignable"] = [int(x) for x in unassignable]
    sel.attrs["blocked"] = blocked
    sel.attrs["left_by_cap"] = [int(x) for x in left]
    return sel


def residual_cap_warning(meta: dict | None) -> str | None:
    """The warning for a residual stage whose optional cap (`residual_k_max`) left a coverable target
    out; None otherwise (the stage has no cap by default)."""
    if not meta or meta.get("stop_reason") != STOP_KMAX:
        return None
    return (f"residual stage hit its cap residual_k_max={meta.get('k_max')}: {meta.get('n_left_by_cap', 0)} "
            f"bright target(s) left in no assigned spectrum where they are bright; the coverage rule (every "
            f"unit at S/N >= {meta.get('min_sn', BRIGHT_SN):g} somewhere is held) does not hold -- drop "
            f"--residual-k-max to restore it")


def describe_residual(meta: dict | None, universe: dict | None = None) -> str:
    """One log line for a residual selection: the funnel (`residual_universe`'s meta) and the cover
    (`select_residual_cover`'s)."""
    u, m = universe or {}, meta or {}
    s = (f"residual: {u.get('n_uncovered', 0)} of {u.get('n_universe', 0)} bright units (S/N >= "
         f"{u.get('min_sn', BRIGHT_SN):g} somewhere) are bright in no assigned file "
         f"({u.get('n_present_only', 0)} present there below it); {u.get('n_explained', 0)} explained by "
         f"the stamp, "
         + (f"{u.get('n_below_floor', 0)} below {u['min_cps']:g} cps, " if u.get("min_cps") is not None else "")
         + f"{u.get('n_sidelobe', 0)} dropped as confirmed sidelobes of a saturating neighbour, "
         f"{u.get('n_residual', 0)} targeted"
         + (f" ({u['n_suspect']} static-rule sidelobe suspect(s), covered last)" if u.get("n_suspect") else ""))
    if m.get("n_bins", 0):
        s += (f"; {m.get('k', 0)} sample(s) at >= {m.get('frac_of_max', 0):.0%} of each target's "
              f"maximum S/N cover {m.get('achieved_coverage', 0):.0%} of them"
              + (f", {m['n_unassignable']} bright only in rows their file's admission refuses"
                 if m.get("n_unassignable") else "")
              + (f", {m['n_blocked']} bright only in time slices that cannot be assigned"
                 if m.get("n_blocked") else "")
              + f"; stop={m.get('stop_reason')}")
        if m.get("stop_reason") == STOP_KMAX:
            s += f" (cap {m.get('k_max')}; next pick would add {m.get('next_gain', 0):.1%})"
    return s


# ---------------------------------------------------------------------------
# the episode stage: short bright episodes get their peak file and a neighbour
# ---------------------------------------------------------------------------
EPISODE_BIN_COLS = ["bin", "bin_mz", "n_present", "max_cps", "max_sn", "lift", "baseline_cps",
                    "peak_sample", "run_start", "run_end", "episode", "qualifies"]
EPISODE_TABLE_COLS = ["episode", "start", "end", "start_time", "end_time", "n_spectra", "peak_sample",
                      "n_qualifying", "bin_peaks",
                      "n_bins", "max_sn", "bins_mz", "wanted", "files", "picked", "over_budget"]


def _runs(positions: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Contiguous runs of sorted sample positions, `gap` missing samples allowed."""
    if not len(positions):
        return []
    cut = np.flatnonzero(np.diff(positions) > gap + 1)
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(positions) - 1]
    return [(int(positions[a]), int(positions[e])) for a, e in zip(starts, ends)]


def episode_universe(peaks: pd.DataFrame, *, tol_ppm: float = BATCH_TOL_PPM,
                     min_n: int = EPISODE_MIN_N, max_n: int = EPISODE_MAX_N,
                     max_frac: float = EPISODE_MAX_FRAC, min_lift: float = EPISODE_MIN_LIFT,
                     bright_sn: float = EPISODE_BRIGHT_SN,
                     min_sn: float = BRIGHT_SN, gap: int = EPISODE_GAP,
                     n_neighbours: int = EPISODE_NEIGHBOURS,
                     neighbour_frac: float = EPISODE_NEIGHBOUR_FRAC,
                     resolution=None, brightness=None, units=None,
                     sample_col: str = "sample_item_id", mz_col: str = "mz",
                     height_col: str = "height", peak_col: str = "peak_id",
                     **table_kw) -> pd.DataFrame:
    """The episodic bins and the episodes they form (module note, THE EPISODE STAGE).

    Units are the cover's (`unit_ids` at `tol_ppm` / `resolution`, read off the
    long table, or the caller's per-row `units`); a sample's noise edge is the
    residual stage's (`EDGE_Q` of its heights; the lift's baseline where a unit
    is absent); a unit's S/N in a sample is the max of its rows' brightness
    there (`brightness`, per row; `brightness()` when None); time order is
    `sample_table`'s (by `datetime_utc`, else by id).
    A unit is EPISODIC when it is present (height > 0) in `min_n` <= n <=
    max(`max_n`, floor(`max_frac` x samples)) samples, its maximum height is
    >= `min_lift` x its baseline (the median over every sample of its height
    there, or that sample's edge where it is absent) and it is DETECTED at that
    maximum: S/N >= `bright_sn` there (ties: the earliest). It QUALIFIES (THE
    COVERAGE RULE) when its S/N there is >= `min_sn` (BRIGHT_SN).

    Returns one row per episodic unit (EPISODE_BIN_COLS, ascending m/z): its
    presence count, maximum (cps), its S/N there (`max_sn`), lift and baseline, the sample at
    its maximum, its run (first / last time position of the stretch of samples
    around that maximum where it is present, `gap` missing samples allowed) and
    the episode it belongs to. `.attrs`:

      episodes        list of {episode, start, end (sample ids), start_time,
                      end_time, n_spectra, peak_sample, n_bins, max_sn,
                      bins (unit numbers), bins_mz, wanted} in time order. Runs
                      that overlap or touch (`gap` allowed) are one episode;
                      the peak sample holds the most of its units at
                      S/N >= `bright_sn` (then the largest summed S/N, then the
                      earliest); `wanted` = the peak sample, then up to
                      `n_neighbours` samples inside the episode holding
                      >= `neighbour_frac` of its units at S/N >= `bright_sn`,
                      nearest the peak first (then more units, then brighter);
                      `n_bright` = {sample id -> its units at S/N >= `bright_sn`}
                      over the episode's samples.
      episode_meta    the funnel: n_samples, n_max, n_bins_in_range (presence
                      within [min_n, n_max]), n_episodic, n_episodes and the
                      thresholds.
      episodic_peaks  {sample id -> [peak ids on an episodic bin]} (when the
                      table has `peak_col`), for the row flag.
      episodic_spans  {sample id -> [[m/z lo, m/z hi, lo limit, hi limit] of each
                      episodic unit present]} (the unit's span over the batch,
                      ascending, and how far the row flag may widen it: halfway
                      to the batch's neighbouring unit, `unit_territory`).
    Plain containers on purpose (pandas compares `.attrs`).

    With `resolution` (the batch's peak-width model) the unit is the
    OBSERVABLE (module note, OBSERVABLES): `bin` is then the observable's
    number and `episode_meta['unit']` says 'observable'."""

    meta: dict = {"n_samples": 0, "n_max": int(max_n), "n_bins_in_range": 0, "n_episodic": 0,
                  "n_episodes": 0, "min_n": int(min_n), "max_n": int(max_n),
                  "max_frac": float(max_frac), "min_lift": float(min_lift),
                  "bright_sn": float(bright_sn), "min_sn": float(min_sn),
                  "n_qualifying": 0, "gap": int(gap),
                  "n_neighbours": int(n_neighbours), "neighbour_frac": float(neighbour_frac),
                  "tol_ppm": float(tol_ppm), "unit": _unit_name(resolution)}

    def _out(rows: pd.DataFrame, episodes=(), ep_peaks=None, ep_spans=None) -> pd.DataFrame:
        rows.attrs["episodes"] = list(episodes)
        rows.attrs["episode_meta"] = meta
        rows.attrs["episodic_peaks"] = dict(ep_peaks or {})
        rows.attrs["episodic_spans"] = dict(ep_spans or {})
        return rows

    if peaks is None or not len(peaks) or not is_per_peak(peaks, mz_col=mz_col, height_col=height_col):
        return _out(pd.DataFrame(columns=EPISODE_BIN_COLS))
    tab = sample_table(peaks, sample_col=sample_col, height_col=height_col, **table_kw)
    order = tab[sample_col].to_numpy()
    n_s = len(order)
    pos_of = {s: i for i, s in enumerate(order)}
    n_max = max(int(max_n), int(np.floor(float(max_frac) * n_s)))
    meta.update(n_samples=int(n_s), n_max=int(n_max))
    b_all = (np.asarray(units, dtype=np.int64) if units is not None else
             unit_ids(peaks, tol_ppm=tol_ppm, resolution=resolution, mz_col=mz_col,
                      height_col=height_col, sample_col=sample_col))
    if brightness is None:
        brightness, _ = _row_brightness(peaks, height_col=height_col, sample_col=sample_col)
    sn_all = np.asarray(pd.to_numeric(pd.Series(np.asarray(brightness)), errors="coerce"), dtype=float)
    if len(b_all) != len(peaks) or len(sn_all) != len(peaks):
        raise ValueError("episode_universe: units / brightness are not aligned to `peaks`")
    keep = b_all >= 0
    if not keep.any():
        return _out(pd.DataFrame(columns=EPISODE_BIN_COLS))
    b = b_all[keep]
    s_ = peaks[sample_col].to_numpy()[keep]
    h = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)[keep]
    mz = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)[keep]
    sn = np.nan_to_num(sn_all[keep], nan=-np.inf)                     # NaN S/N: not detected
    edge = pd.Series(h).groupby(s_).quantile(EDGE_Q)                   # by sample id
    e_pos = edge.reindex(order).to_numpy(dtype=float)
    e_pos = np.where(np.isfinite(e_pos), e_pos, np.nanmedian(e_pos) if np.isfinite(e_pos).any() else 0.0)
    pres = h > 0
    long = (pd.DataFrame({"b": b[pres], "s": s_[pres], "h": h[pres], "x": sn[pres]})
              .groupby(["b", "s"], sort=True).agg(h=("h", "sum"), x=("x", "max"))
              .reset_index())  # heights summed as build_matrix sums; the unit's S/N there is its best row's
    n_present = long.groupby("b").size()
    in_range = n_present.index[(n_present >= int(min_n)) & (n_present <= n_max)].to_numpy()
    meta["n_bins_in_range"] = int(len(in_range))
    if not len(in_range):
        return _out(pd.DataFrame(columns=EPISODE_BIN_COLS))
    sub = long[long["b"].isin(in_range)].copy()
    sub["pos"] = sub["s"].map(pos_of).astype(int)
    rec = []
    for bin_, g in sub.groupby("b", sort=True):
        p = g["pos"].to_numpy()
        hh = g["h"].to_numpy()
        v = e_pos.copy()
        v[p] = hh
        base = float(np.median(v))
        k = int(np.lexsort((p, -hh))[0])               # the maximum; ties -> the earliest sample
        hmax, xmax = float(hh[k]), float(g["x"].to_numpy()[k])
        lift = hmax / base if base > 0 else np.inf
        if not (lift >= float(min_lift) and xmax >= float(bright_sn)):
            continue
        ps = np.sort(p)
        run = next(r for r in _runs(ps, int(gap)) if r[0] <= p[k] <= r[1])
        rec.append(dict(bin=int(bin_), n_present=int(len(p)), max_cps=hmax, max_sn=round(xmax, 3),
                        lift=round(float(lift), 3), baseline_cps=round(base, 3),
                        peak_sample=order[p[k]], peak_pos=int(p[k]), run_start=run[0], run_end=run[1]))
    meta["n_episodic"] = len(rec)
    if not rec:
        return _out(pd.DataFrame(columns=EPISODE_BIN_COLS))
    rows = pd.DataFrame(rec)
    wsum = np.bincount(b, weights=mz * h, minlength=int(b.max()) + 1)
    hsum = np.bincount(b, weights=h, minlength=int(b.max()) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rows["bin_mz"] = (wsum / hsum)[rows["bin"].to_numpy()]
    # episodes: overlapping / touching runs, swept in time order
    rows = rows.sort_values(["run_start", "run_end", "bin"], kind="mergesort").reset_index(drop=True)
    ep = np.zeros(len(rows), dtype=int)
    cur, cur_end = 1, int(rows.at[0, "run_end"])
    for i in range(1, len(rows)):
        if int(rows.at[i, "run_start"]) <= cur_end + int(gap) + 1:
            cur_end = max(cur_end, int(rows.at[i, "run_end"]))
        else:
            cur += 1
            cur_end = int(rows.at[i, "run_end"])
        ep[i] = cur
    ep[0] = 1
    rows["episode"] = ep
    xs = sub.set_index(["b", "pos"])["x"]
    episodes = []
    for e, g in rows.groupby("episode", sort=True):
        lo, hi = int(g["run_start"].min()), int(g["run_end"].max())
        nb = len(g)
        win = np.arange(lo, hi + 1)
        X = np.zeros((nb, len(win)))
        for r, bin_ in enumerate(g["bin"].to_numpy()):
            xb = xs.loc[int(bin_)]
            sel = xb.index.to_numpy()
            ok = (sel >= lo) & (sel <= hi)
            X[r, sel[ok] - lo] = xb.to_numpy()[ok]
        bright = X >= float(bright_sn)
        cnt = bright.sum(axis=0)
        sumx = np.where(bright, X, 0.0).sum(axis=0)
        pk = int(np.lexsort((win, -sumx, -cnt))[0])     # most bins bright, then brightest, then earliest
        cand = [j for j in range(len(win)) if j != pk and cnt[j] > 0
                and cnt[j] >= float(neighbour_frac) * nb]
        cand.sort(key=lambda j: (abs(j - pk), -cnt[j], -sumx[j], j))
        neigh = [str(order[win[j]]) for j in cand[:max(int(n_neighbours), 0)]]
        peak_s = str(order[win[pk]])
        # the coverage rule: the units of this episode peaking at S/N >= min_sn each
        # want their own peak spectrum (brightest first), beside the episode's
        q = g[g["max_sn"].astype(float) >= float(min_sn)].sort_values(
            ["max_sn", "peak_pos"], ascending=[False, True], kind="mergesort")
        bin_peaks = []
        for x in q["peak_sample"].astype(str):
            if x != peak_s and x not in bin_peaks:
                bin_peaks.append(x)
        if len(q):
            wanted = [peak_s] + bin_peaks + [x for x in neigh if x not in bin_peaks]
        else:
            wanted, bin_peaks, neigh = [], [], []
        t0 = tab["datetime_utc"].iloc[lo] if "datetime_utc" in tab.columns else None
        t1 = tab["datetime_utc"].iloc[hi] if "datetime_utc" in tab.columns else None
        episodes.append({"episode": int(e), "start": order[lo], "end": order[hi],
                         "start_time": None if t0 is None or pd.isna(t0) else str(t0),
                         "end_time": None if t1 is None or pd.isna(t1) else str(t1),
                         "n_spectra": int(hi - lo + 1), "peak_sample": order[win[pk]],
                         "n_bins": int(nb), "max_sn": round(float(g["max_sn"].max()), 3),
                         "bins": [int(x) for x in g["bin"]],
                         "bins_mz": [round(float(x), 5) for x in sorted(g["bin_mz"])],
                         "n_qualifying": int(len(q)),
                         "bin_peaks": bin_peaks,
                         "neighbours": list(neigh),
                         "wanted": [str(x) for x in wanted],
                         "n_bright": {str(order[win[j]]): int(cnt[j]) for j in range(len(win)) if cnt[j]}})
    meta["n_episodes"] = len(episodes)
    rows["qualifies"] = rows["max_sn"].astype(float) >= float(min_sn)
    meta["n_qualifying"] = int(rows["qualifies"].sum())
    epi_bins = set(rows["bin"].tolist())
    inb = np.isin(b, list(epi_bins)) & pres
    # each episodic unit's m/z span over the batch, per sample holding it: the row flag's
    # membership test for a row without a peak id (module note, OBSERVABLES)
    span_lo = pd.Series(mz).groupby(b).min()
    span_hi = pd.Series(mz).groupby(b).max()
    # and how far the flag may widen each (halfway to the batch's neighbouring unit)
    e_ids = np.asarray(sorted(epi_bins), dtype=np.int64)
    t_lo, t_hi = unit_territory(span_lo.reindex(e_ids).to_numpy(dtype=float),
                                span_hi.reindex(e_ids).to_numpy(dtype=float),
                                span_lo.to_numpy(dtype=float), span_hi.to_numpy(dtype=float))
    terr = {int(x): (float(a), float(z)) for x, a, z in zip(e_ids, t_lo, t_hi)}
    ep_spans: dict = {}
    for s, bb in pd.DataFrame({"s": s_[inb], "b": b[inb]}).drop_duplicates().groupby("s")["b"]:
        ep_spans[str(s)] = sorted([round(float(span_lo[int(x)]), 6), round(float(span_hi[int(x)]), 6),
                                   terr[int(x)][0], terr[int(x)][1]] for x in bb)
    ep_peaks: dict = {}
    if peak_col in peaks.columns:
        pid = peaks[peak_col].to_numpy()[keep]
        for s, ids in pd.DataFrame({"s": s_[inb], "p": pid[inb]}).groupby("s")["p"]:
            ep_peaks[str(s)] = sorted(str(x) for x in ids if pd.notna(x) and str(x) != "")
    rows = rows.drop(columns=["peak_pos"]).sort_values("bin_mz", kind="mergesort").reset_index(drop=True)
    return _out(rows[EPISODE_BIN_COLS], episodes, ep_peaks, ep_spans)


def select_episode_samples(peaks: pd.DataFrame, universe: pd.DataFrame, *, assigned,
                           k_max: int | None = K_EPISODE_MAX, sample_col: str = "sample_item_id",
                           group_of: dict | None = None, k_group_max: int | None = K_EPISODE_GROUP_MAX,
                           **table_kw) -> pd.DataFrame:
    """The episode stage's picks (module note, THE COVERAGE RULE). `universe` is
    `episode_universe`'s frame; `assigned` the cover's sample ids (a wanted file
    already selected is free). Every episode holding a QUALIFYING bin (peak >=
    the universe's `min_sn`) wants its peak sample, the peak sample of
    each qualifying bin, and its neighbours; an episode with none wants nothing.
    All are taken (no budget) unless `k_max` (an optional safety cap on the NEW
    files) binds; then the order is every episode's peak sample, then every
    qualifying bin's own peak sample, then the neighbours, episodes by descending
    max_sn; a wanted file the cap leaves out is `over_budget` and the stage
    stops on 'k_max' (`episode_budget_warning`). No episode -> 'empty'; all
    served -> 'exhausted'.

    Returns the `sample_table` rows of the new files in pick order with `pick`
    (1-based within the stage), `role` (ROLE_EPISODE), `bins_new` (the
    episode's bins the file holds at >= the bright x edge), `coverage` (the
    fraction of the qualifying episodes with at least one selected file after
    this pick) and `episode` (the episode it was taken for);
    `.attrs['selection']` = {method 'episode', min_sn, n_qualifying_bins, k,
    k_max, n_episodes, n_episodes_qualifying, n_wanted, n_free, n_over_budget,
    stop_reason, sample_ids, episodes: the universe's records with `files`
    (wanted files in the selection, free or picked), `picked` (taken by this
    stage for it) and `over_budget`} and `.attrs['flag_files']` = every file an
    episode wanted that is selected (the files whose episodic rows are flagged)."""
    cap = None if k_max is None else max(int(k_max), 0)
    tab = (sample_table(peaks, sample_col=sample_col, **table_kw) if peaks is not None and len(peaks)
           else pd.DataFrame(columns=[sample_col]))
    eps = [dict(e) for e in (universe.attrs.get("episodes") or [])] if universe is not None else []
    emeta = dict(universe.attrs.get("episode_meta") or {}) if universe is not None else {}
    meta: dict = {"method": "episode", "min_sn": emeta.get("min_sn", BRIGHT_SN),
                  "n_qualifying_bins": int(emeta.get("n_qualifying", 0)), "k": 0, "k_max": cap,
                  "n_episodes": len(eps),
                  "n_episodes_qualifying": sum(1 for e in eps if e.get("wanted")),
                  "n_episodic_bins": int(emeta.get("n_episodic", 0)), "n_wanted": 0, "n_free": 0,
                  "n_over_budget": 0, "stop_reason": STOP_EMPTY, "sample_ids": [], "universe": emeta,
                  "unit": emeta.get("unit", UNIT_BIN)}
    for e in eps:
        e.update(files=[], picked=[], over_budget=[])
    pooled = group_of is not None
    gcap = None if k_group_max is None else max(int(k_group_max), 0)
    if pooled:
        group_of = {str(k_): str(v) for k_, v in group_of.items()}
        by_group = {g: {"n_episodes": 0, "n_wanted": 0, "n_free": 0, "k": 0, "n_over_budget": 0}
                    for g in sorted(set(group_of.values()))}
        for e in eps:
            if e.get("group") in by_group:
                by_group[e["group"]]["n_episodes"] += 1
        meta.update(k_group_max=gcap, by_group=by_group)

    def _grp(s_):
        return group_of.get(str(s_), UNGROUPED)

    if not any(e.get("wanted") for e in eps):
        meta["episodes"] = eps
        out = _empty(tab, meta)
        out.attrs["flag_files"] = []
        return out
    order = sorted(range(len(eps)), key=lambda i: (-float(eps[i]["max_sn"]), i))
    rounds = [[(i, eps[i]["wanted"][0]) for i in order if eps[i].get("wanted")],
              [(i, s) for i in order for s in eps[i].get("bin_peaks", [])],
              [(i, s) for i in order for s in eps[i].get("neighbours", [])
               if s not in eps[i].get("bin_peaks", [])]]
    have = {str(x) for x in (assigned or [])}
    picked: list = []
    pick_ep: list = []
    for rnd in rounds:
        for i, s in rnd:
            e = eps[i]
            meta["n_wanted"] += 1
            gr = by_group.setdefault(_grp(s), {"n_episodes": 0, "n_wanted": 0, "n_free": 0, "k": 0,
                                               "n_over_budget": 0}) if pooled else None
            if pooled:
                gr["n_wanted"] += 1
            if s in have:
                meta["n_free"] += 1
                e["files"].append(s)
                if pooled:
                    gr["n_free"] += 1
            elif (cap is None or len(picked) < cap) and (not pooled or gcap is None or gr["k"] < gcap):
                have.add(s)
                picked.append(s)
                pick_ep.append(e["episode"])
                e["files"].append(s)
                e["picked"].append(s)
                if pooled:
                    gr["k"] += 1
            else:
                e["over_budget"].append(s)
                meta["n_over_budget"] += 1
                if pooled:
                    gr["n_over_budget"] += 1
    stop = STOP_KMAX if meta["n_over_budget"] else STOP_EXHAUSTED
    flag_files = sorted({s for e in eps for s in e["files"]})
    meta.update(k=len(picked), stop_reason=stop, sample_ids=list(picked), episodes=eps)
    if not picked:
        out = _empty(tab, meta)
        out.attrs["flag_files"] = flag_files
        return out
    sel = tab.set_index(sample_col).loc[picked].reset_index()
    sel["pick"] = np.arange(1, len(picked) + 1)
    sel["role"] = ROLE_EPISODE
    free = {str(x) for x in (assigned or [])}
    served = {e["episode"]: any(s in free for s in e["files"]) for e in eps if e.get("wanted")}
    by_ep = {e["episode"]: e for e in eps}
    nbright, cov = [], []
    for s, eid in zip(picked, pick_ep):
        nbright.append(int(by_ep[eid]["n_bright"].get(s, 0)))
        served[eid] = True
        cov.append(round(sum(served.values()) / len(served), 4))
    sel["bins_new"] = np.asarray(nbright, dtype=int)
    sel["coverage"] = cov
    sel["episode"] = np.asarray(pick_ep, dtype=int)
    sel.attrs["selection"] = meta
    sel.attrs["flag_files"] = flag_files
    return sel


def _merge_lists(a, b) -> list:
    """Two per-sample lists of the universe's attrs as one sorted list without repeats."""
    out = sorted({json.dumps(x) for x in list(a or ()) + list(b or ())})
    return [json.loads(x) for x in out]


def pool_episode_universe(peaks: pd.DataFrame, *, groups: dict, scope: str = POOL_EPISODE_SCOPE,
                          tol_ppm: float = BATCH_TOL_PPM, min_sn: float = BRIGHT_SN, resolution=None,
                          brightness=None, units=None, sample_col: str = "sample_item_id",
                          **kw) -> pd.DataFrame:
    """The episode universe of a POOL (module note, THE POOLED EPISODE STAGE).

    `groups` = {sample id -> its group} (the pool's group column, one value per sample;
    a sample it does not name is UNGROUPED). With `scope` 'group' or 'both' each group's
    own rows get `episode_universe` as a batch of that group would in its samples, time
    order and presence bound max(EPISODE_MAX_N, 1 % of ITS samples) -- not exactly: the
    units (and the width model they are counted in) and the brightness verdict are the
    pool's, so a group's count can differ from its own batch's by a unit or an episode
    near a bound; with 'pool' or 'both' the whole pool gets one more, over the units no
    group's universe already holds (an episode a group splits below EPISODE_MIN_N spectra
    each, or one that crosses groups: the pool's time order and presence bound
    max(EPISODE_MAX_N, 1 % of the pool's samples)). The units are the pool's
    (`units`, else `unit_ids` over the whole pool) and so is the brightness (`brightness`,
    else `brightness()` over the whole pool), so one unit number means one unit in every
    group and in the pool pass.

    Returns `episode_universe`'s frame over all of them (EPISODE_BIN_COLS + `group`,
    `scope`; a unit episodic in two groups has a row per group), with the episodes
    renumbered 1.. in order (groups sorted, then the pool pass), each naming its `group`
    (None for a pool-pass episode) and `scope`; `episode_meta` sums the funnel counts over
    the passes and keeps each pass's own under `by_group` / `pool`; `episodic_peaks` and
    `episodic_spans` are the union per sample, and `episodic_peaks_by_id` says whether the
    table had peak ids (`episode_row_flags` reads membership when not). Extra `kw` reach
    `episode_universe`."""
    if scope not in POOL_EPISODE_SCOPES:
        raise ValueError(f"pool episode scope {scope!r}: one of {POOL_EPISODE_SCOPES}")
    cols = EPISODE_BIN_COLS + ["group", "scope"]
    base_meta: dict = {"n_samples": 0, "n_max": int(kw.get("max_n", EPISODE_MAX_N)), "n_bins_in_range": 0,
                       "n_episodic": 0, "n_episodes": 0, "n_qualifying": 0, "scope": scope, "by_group": {},
                       "pool": None, "n_episodes_by_scope": {}}
    empty = peaks is None or not len(peaks) or not is_per_peak(peaks)
    if empty:
        u0 = episode_universe(None, tol_ppm=tol_ppm, min_sn=min_sn, resolution=resolution, **kw)
        out = pd.DataFrame(columns=cols)
        out.attrs.update(episodes=[], episode_meta={**u0.attrs["episode_meta"], **base_meta},
                         episodic_peaks={}, episodic_spans={})
        return out
    if units is None:
        units = unit_ids(peaks, tol_ppm=tol_ppm, resolution=resolution, sample_col=sample_col)
    units = np.asarray(units, dtype=np.int64)
    if brightness is None:
        brightness, _ = _row_brightness(peaks, sample_col=sample_col)
    sn = np.asarray(pd.to_numeric(pd.Series(np.asarray(brightness)), errors="coerce"), dtype=float)
    if len(units) != len(peaks) or len(sn) != len(peaks):
        raise ValueError("pool_episode_universe: units / brightness are not aligned to `peaks`")
    # each row's group through its sample (integer codes: no per-row text)
    codes, uniq = pd.factorize(peaks[sample_col], sort=False)
    g_of_u = np.asarray([str(groups.get(str(x), UNGROUPED)) for x in uniq], dtype=object)
    names = sorted(set(g_of_u.tolist()))
    row_g = np.searchsorted(np.asarray(names, dtype=object), g_of_u)[codes]

    parts: list = []            # (group or None, scope, universe frame)
    if scope in ("group", "both"):
        for gi, g in enumerate(names):
            m = row_g == gi
            u = episode_universe(peaks.loc[m], tol_ppm=tol_ppm, min_sn=min_sn, resolution=resolution,
                                 brightness=sn[m], units=units[m], sample_col=sample_col, **kw)
            parts.append((g, SCOPE_GROUP, u))
    if scope in ("pool", "both"):
        # the units a group's universe already holds are left out of the pool pass (unit -1: no unit)
        held = np.asarray(sorted({int(b_) for _g, _sc, uu in parts for b_ in uu["bin"]}), dtype=np.int64)
        pu = np.where(np.isin(units, held), -1, units) if len(held) else units
        u = episode_universe(peaks, tol_ppm=tol_ppm, min_sn=min_sn, resolution=resolution,
                             brightness=sn, units=pu, sample_col=sample_col, **kw)
        parts.append((None, SCOPE_POOL, u))

    frames, episodes = [], []
    meta = dict(parts[0][2].attrs.get("episode_meta") or {}) if parts else {}
    meta.update(base_meta)
    meta["n_max"] = 0
    ep_peaks: dict = {}
    ep_spans: dict = {}
    nxt = 0
    for g, sc, u in parts:
        um = dict(u.attrs.get("episode_meta") or {})
        renum = {}
        for e in u.attrs.get("episodes") or []:
            nxt += 1
            renum[int(e["episode"])] = nxt
            episodes.append({**e, "episode": nxt, "group": g, "scope": sc})
        um["n_episodes"] = len(renum)
        meta["n_episodes_by_scope"][sc] = meta["n_episodes_by_scope"].get(sc, 0) + len(renum)
        if sc == SCOPE_GROUP:
            meta["by_group"][g] = um
            meta["n_samples"] += int(um.get("n_samples", 0))
        else:
            meta["pool"] = um
        for k_ in ("n_bins_in_range", "n_episodic", "n_episodes", "n_qualifying"):
            meta[k_] += int(um.get(k_, 0))
        meta["n_max"] = max(meta["n_max"], int(um.get("n_max", 0)))
        if len(u):
            f = u.copy()
            f.attrs = {}
            f["episode"] = f["episode"].astype(int).map(renum)
            f["group"] = g
            f["scope"] = sc
            frames.append(f[cols])
        for s_, v in (u.attrs.get("episodic_peaks") or {}).items():
            ep_peaks[s_] = sorted(set(ep_peaks.get(s_, [])) | set(v))
        for s_, v in (u.attrs.get("episodic_spans") or {}).items():
            ep_spans[s_] = _merge_lists(ep_spans.get(s_), v)
    if scope == "pool":
        meta["n_samples"] = int((meta.get("pool") or {}).get("n_samples", 0))
    out = (pd.concat(frames, ignore_index=True).sort_values(["bin_mz", "scope"], kind="mergesort")
           .reset_index(drop=True) if frames else pd.DataFrame(columns=cols))
    out.attrs.update(episodes=episodes, episode_meta=meta, episodic_peaks=ep_peaks, episodic_spans=ep_spans,
                     # a pool's trimmed series carries no peak ids: the row flag then reads membership
                     episodic_peaks_by_id=bool(kw.get("peak_col", "peak_id") in peaks.columns))
    return out


def episode_row_flags(ledger: pd.DataFrame, sample_id, universe: pd.DataFrame | None,
                      flag_files, *, tol_ppm: float = BATCH_TOL_PPM) -> pd.Series:
    """The `episode` column of one per-file ledger (module note, ROW FLAG): True on
    a row of a file an episode wanted (`flag_files`) whose peak is on an episodic
    unit -- by its `peak_id` among the batch table's peaks of that sample on such
    a unit (the per-file peaks and the batch series carry the server's peak ids),
    or, for a row without a peak id (a synthetic row), by MEMBERSHIP: its m/z on
    the batch span of an episodic unit present in that sample
    (`episodic_spans`, widened by `tol_ppm` for a per-file centroid;
    `in_unit_spans`). A universe built from a table without peak ids (a pool's trimmed
    series: `pool_episode_universe` sets `episodic_peaks_by_id` False) flags every row by
    membership. The universe recorded the spans in its own unit (bin or
    observable), so no width model is needed here. False everywhere else.
    Aligned to `ledger`'s index."""
    out = pd.Series(False, index=ledger.index, dtype=bool)
    sid = str(sample_id)
    if universe is None or sid not in {str(x) for x in (flag_files or ())} or not len(ledger):
        return out
    pids = set((universe.attrs.get("episodic_peaks") or {}).get(sid, ()))
    spans = np.asarray((universe.attrs.get("episodic_spans") or {}).get(sid, ()), dtype=float)
    if "peak_id" in ledger.columns and universe.attrs.get("episodic_peaks_by_id", True):
        pid = ledger["peak_id"].astype(object)
        by_id = pid.map(lambda x: pd.notna(x) and str(x) in pids)
        out |= by_id.astype(bool)
        no_id = pid.map(lambda x: not (pd.notna(x) and str(x) != ""))
    else:
        no_id = pd.Series(True, index=ledger.index)
    if len(spans) and "mz" in ledger.columns and no_id.any():
        m = pd.to_numeric(ledger["mz"], errors="coerce").to_numpy(dtype=float)
        lims = (spans[:, 2], spans[:, 3]) if spans.shape[1] >= 4 else (None, None)
        near = in_unit_spans(m, spans[:, 0], spans[:, 1], tol_ppm=tol_ppm, lo_lim=lims[0], hi_lim=lims[1])
        out |= pd.Series(near, index=ledger.index) & no_id.astype(bool)
    return out


def single_spectrum_peaks(peaks: pd.DataFrame, rule: "BrightRule | None", *,
                          sample_col: str = "sample_item_id", peak_id_col: str = "peak_id") -> dict:
    """{sample id -> the peak ids of its rows on a single-spectrum unit of `rule`} (THE COVERAGE RULE:
    a unit bright in one FILE). `peaks` is the rule's own table (aligned to `rule.units`). The per-file
    ledgers' `single_spectrum` row flag reads it (`single_spectrum_row_flags`), as the episode flag
    reads `episodic_peaks`. {} without a rule, a single-spectrum unit or peak ids."""
    if rule is None or peaks is None or not len(rule.universe) or peak_id_col not in peaks.columns:
        return {}
    su = rule.universe.loc[rule.universe["single_spectrum"].astype(bool), "unit"].to_numpy()
    if not len(su):
        return {}
    m = np.isin(rule.units, su)
    if not m.any():
        return {}
    d = pd.DataFrame({"s": peaks[sample_col].to_numpy()[m].astype(str),
                      "p": peaks[peak_id_col].to_numpy()[m].astype(str)})
    return {s: set(g["p"]) for s, g in d.groupby("s", sort=True)}


def single_spectrum_row_flags(ledger: pd.DataFrame, sample_id, single_peaks: dict | None) -> pd.Series:
    """The `single_spectrum` column of one per-file ledger: True on a row whose peak id is one of
    this sample's rows on a single-spectrum unit (`single_spectrum_peaks`), False elsewhere (and on
    a row without a peak id). Aligned to `ledger`'s index. The merge carries it to the merged row
    (any reading flagged), the unidentified-lines table reads it."""
    out = pd.Series(False, index=ledger.index, dtype=bool)
    pids = (single_peaks or {}).get(str(sample_id))
    if not pids or "peak_id" not in ledger.columns or not len(ledger):
        return out
    return ledger["peak_id"].map(lambda x: pd.notna(x) and str(x) in pids).astype(bool)


def episodes_table(selection_meta: dict | None) -> pd.DataFrame:
    """tables/episodes.csv: one row per episode of the stage's record
    (EPISODE_TABLE_COLS; list columns joined by ';')."""
    eps = (selection_meta or {}).get("episodes") or []
    # a pooled stage's episodes name their group and scope (pool_episode_universe); a batch's do not
    cols = EPISODE_TABLE_COLS + (["group", "scope"] if any("scope" in e for e in eps) else [])
    rows = []
    for e in eps:
        r = {c: e.get(c) for c in cols}
        for c in ("bins_mz", "wanted", "files", "picked", "over_budget"):
            r[c] = ";".join(str(x) for x in (e.get(c) or []))
        rows.append(r)
    return pd.DataFrame(rows, columns=cols)


def episode_budget_warning(meta: dict | None) -> str | None:
    """The warning for an episode stage whose optional cap (`k_episode_max`) left a
    wanted file out; None otherwise (the stage has no budget by default)."""
    if not meta or meta.get("stop_reason") != STOP_KMAX:
        return None
    left = sorted({e["episode"] for e in meta.get("episodes") or [] if e.get("over_budget")})
    unserved = [e["episode"] for e in meta.get("episodes") or [] if e.get("wanted") and not e.get("files")]
    if meta.get("k_group_max") is not None:
        # a pooled stage (select_episode_samples(group_of=)): the per-group cap, the total cap or both
        capped = sorted(g for g, r in (meta.get("by_group") or {}).items() if r.get("n_over_budget"))
        return (f"episode stage hit its cap (k_episode_max={meta.get('k_max')}, "
                f"k_episode_group_max={meta.get('k_group_max')}): {meta.get('n_over_budget')} wanted file(s) "
                f"of {len(left)} episode(s) left out in {len(capped)} group(s) ({len(unserved)} episode(s) "
                f"with no file at all); the coverage rule (every episodic unit at S/N >= {meta.get('min_sn')} "
                f"has its peak spectrum) does not hold -- raise or drop the caps to restore it")
    return (f"episode stage hit its cap k_episode_max={meta.get('k_max')}: {meta.get('n_over_budget')} "
            f"wanted file(s) of {len(left)} episode(s) left out ({len(unserved)} episode(s) with no file "
            f"at all); the coverage rule (every episodic unit at S/N >= {meta.get('min_sn')} has its "
            f"peak spectrum) does not hold -- drop --k-episode-max to restore it")


def describe_episodes(meta: dict | None) -> str:
    """One log line for the episode stage."""
    m = meta or {}
    u = m.get("universe") or {}
    s = (f"episodes: {u.get('n_episodic', 0)} episodic unit(s) (present in "
         f"{u.get('min_n', EPISODE_MIN_N)}-{u.get('n_max', EPISODE_MAX_N)} samples, lift >= "
         f"{u.get('min_lift', EPISODE_MIN_LIFT):g}, peak at S/N >= {u.get('bright_sn', EPISODE_BRIGHT_SN):g}) in {m.get('n_episodes', 0)} episode(s); {m.get('n_qualifying_bins', 0)} "
         f"peak at S/N >= {m.get('min_sn', BRIGHT_SN):g} (the coverage rule)")
    if m.get("n_episodes"):
        s += (f"; {m.get('n_wanted', 0)} wanted file(s), {m.get('n_free', 0)} already selected, "
              f"{m.get('k', 0)} added ("
              + ("no cap" if m.get("k_max") is None else f"cap {m.get('k_max')}")
              + ("" if m.get("k_group_max") is None else f", {m.get('k_group_max')} per group")
              + f"), stop={m.get('stop_reason')}")
    if m.get("by_group"):
        s += "; per group: " + ", ".join(f"{g} {r.get('k', 0)}" for g, r in m["by_group"].items())
    return s


# ---------------------------------------------------------------------------
# THE COVERAGE RULE's record: held after each stage, and why the rest is not
# ---------------------------------------------------------------------------
RULE_NOT_HELD_COLS = ["unit", "unit_mz", "klass", "single_spectrum", "n_bright", "max_sn", "sample_at_max", "reason"]
RULE_JSON_MAX_ROWS = 200     # the per-unit not-held list in batch_summary is cut here (all rows: tables/rule_not_held.csv)


def _plain(v):
    """A JSON-ready scalar (numpy types out; floats to 5 decimals)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 5) if np.isfinite(v) else None
    return None if v is None else str(v)


def _greedy_spectra(pairs: pd.DataFrame) -> int:
    """How many spectra a greedy cover needs so that every unit of `pairs` (unit, sample) is bright in
    one of them (ties: the smallest sample id) -- the extra-spectra estimate."""
    if pairs is None or not len(pairs):
        return 0
    by_s = {s: set(g["unit"].tolist()) for s, g in pairs.groupby("sample", sort=True)}
    left = set(pairs["unit"].tolist())
    n = 0
    while left:
        s_best = max(sorted(by_s), key=lambda s: len(by_s[s] & left))
        gain = by_s[s_best] & left
        if not gain:
            break
        left -= gain
        n += 1
    return n


def coverage_rule_record(rule: BrightRule, stages: dict, *, residual_bins: pd.DataFrame | None = None,
                         residual_sel: pd.DataFrame | None = None, residual_reason: str | None = None,
                         caps: dict | None = None, s_per_spectrum_job: float | None = None,
                         n_jobs: int = 1, slices_incomplete: str | None = None) -> tuple[dict, pd.DataFrame]:
    """batch_summary['selection']['rule'] (module note, THE COVERAGE RULE) and the per-unit not-held
    table (RULE_NOT_HELD_COLS; tables/rule_not_held.csv).

    `stages` maps each stage, in order, to the sample ids IT added ({'cover': [...], 'episodes':
    [...], 'residual': [...]}; a pooled or caller-given selection passes its own as 'cover').
    Held after a stage = bright AND admissible (one row; `BrightRule.held`) in a spectrum selected
    by then. A unit not held at the end gets ONE named reason: from the residual stage when it ran
    (`residual_bins.attrs['not_targeted']`: explained by the stamp / below min_cps / a confirmed
    sidelobe; `residual_sel.attrs`: no bright row its file's admission takes / bright only in slices
    that cannot be assigned (`blocked`) / left by the cap), else `residual_reason`
    (REASON_RESIDUAL_OFF, REASON_NO_SERIES). `caps` ({stage: {'k_max', 'stop_reason'}}) is recorded,
    and `rule_holds` is False when any unit is not held or when `slices_incomplete` names why a
    long file's slices were not read (`slices_incomplete`, recorded: the rule then cannot see what
    those slices hold). The extra-spectra estimate is a greedy cover of the not-held units' bright
    spectra (every reason, gate and frac_of_max ignored: an upper bound on what holding them asks,
    `by_reason` too), costed at `s_per_spectrum_job` (the run's measured wall per spectrum per job)
    over `n_jobs` in `estimate['wall']` -- wall-clock derived like batch_summary's `elapsed_s`, so
    the only part of the record two identical runs do not share (None without a measured cost).
    Single-spectrum-only picks: `single_spectrum_only`, THE definition (the residual stage's
    selection attrs count with it too)."""
    uni = rule.universe
    out: dict = {"bright_sn": rule.meta["min_sn"], "unit": rule.meta["unit"], "n_spectra": rule.meta["n_spectra"],
                 "n_universe": int(len(uni)), "by_class": rule.by_class(), "held": {}, "spectra_added": {},
                 "single_spectrum_only_picks": {}, "caps": dict(caps or {}), "cap_bound": [],
                 "not_held": {"n": 0, "by_reason": {}, "by_class": {c: 0 for c in RULE_CLASSES}},
                 "rule_holds": True, "slices_incomplete": slices_incomplete, "estimate": None,
                 "n_virtual_samples": int(rule.meta.get("n_virtual_samples", 0)),
                 "admissible_given": bool(rule.meta.get("admissible_given", False))}
    have: list = []
    held = np.zeros(len(uni), dtype=bool)
    single = uni["single_spectrum"].to_numpy(dtype=bool) if len(uni) else np.zeros(0, dtype=bool)
    for name, ids in stages.items():
        ids = [str(x) for x in (ids or [])]
        n_single = 0
        for s in ids:
            have.append(s)
            now = rule.held([s]) & ~held
            n_single += single_spectrum_only(now, single)
            held |= now
        out["spectra_added"][name] = len(ids)
        out["single_spectrum_only_picks"][name] = n_single
        out["held"][name] = {"n": int(held.sum()), "share": round(float(held.mean()), 4) if len(held) else 1.0,
                             "by_class": rule.by_class(held)}
    out["cap_bound"] = sorted(k for k, v in (caps or {}).items() if (v or {}).get("stop_reason") == STOP_KMAX)
    miss = ~held
    reasons = np.array([None] * len(uni), dtype=object)
    if miss.any():
        nt = {int(k): v for k, v in ((residual_bins.attrs.get("not_targeted") or {}) if residual_bins is not None
                                     else {}).items()}
        un = set((residual_sel.attrs.get("unassignable") or []) if residual_sel is not None else [])
        bl = {int(k): v for k, v in ((residual_sel.attrs.get("blocked") or {}) if residual_sel is not None
                                     else {}).items()}
        lc = set((residual_sel.attrs.get("left_by_cap") or []) if residual_sel is not None else [])
        for i in np.flatnonzero(miss):
            u = int(uni["unit"].iat[i])
            if residual_reason is not None:
                reasons[i] = residual_reason
            elif u in nt:
                reasons[i] = nt[u]
            elif u in un:
                reasons[i] = REASON_NOT_ASSIGNABLE
            elif u in bl:
                reasons[i] = bl[u]
            elif u in lc:
                reasons[i] = REASON_CAP
            else:
                reasons[i] = "unexplained"            # never expected: the residual stage holds every target it covers
    tab = uni.loc[miss, ["unit", "unit_mz", "klass", "single_spectrum", "n_bright", "max_sn",
                         "sample_at_max"]].copy()
    tab["reason"] = reasons[miss]
    tab = tab.reset_index(drop=True)[RULE_NOT_HELD_COLS]
    if len(tab):
        vc = tab["reason"].value_counts()
        out["not_held"] = {"n": int(len(tab)), "by_reason": {str(k): int(v) for k, v in vc.sort_index().items()},
                           "by_class": rule.by_class(miss),
                           "units": [{k: _plain(v) for k, v in r.items()}
                                     for r in tab.head(RULE_JSON_MAX_ROWS).to_dict("records")],
                           "units_truncated": bool(len(tab) > RULE_JSON_MAX_ROWS)}
        out["rule_holds"] = False
    if slices_incomplete:
        out["rule_holds"] = False
    # the extra spectra holding the rest would take (an upper bound; module note)
    pm = rule.pairs[rule.pairs["unit"].isin(set(tab["unit"].tolist()))] if len(tab) else rule.pairs.iloc[:0]
    by_reason = {str(r): _greedy_spectra(pm[pm["unit"].isin(set(tab.loc[tab["reason"] == r, "unit"]))])
                 for r in sorted(set(tab["reason"]))} if len(tab) else {}
    n_extra = _greedy_spectra(pm)
    est = {"extra_spectra": int(n_extra), "by_reason": by_reason, "n_jobs": int(max(int(n_jobs or 1), 1)),
           "wall": None}
    if s_per_spectrum_job is not None:
        # wall-clock derived, like elapsed_s: the one part of the record two identical runs do not share
        nj = est["n_jobs"]
        est["wall"] = {"s_per_spectrum_job": round(float(s_per_spectrum_job), 1),
                       "wall_s": round(float(n_extra) * float(s_per_spectrum_job) / nj, 1),
                       "stages_wall_s": {k: round(float(v) * float(s_per_spectrum_job) / nj, 1)
                                         for k, v in out["spectra_added"].items()}}
    out["estimate"] = est
    return out, tab


# THE COVERAGE RULE's whole universe (tables/rule_units.csv): the join key between the selection's units and
# the traces of the unassigned record. RULE_UNIVERSE_COLS (klass and single_spectrum moved up beside
# the span) plus who holds each unit, at which stage, whether only targeted picks do, why not, and a stray
# single's persistent neighbour
RULE_UNITS_COLS = ["unit", "unit_mz", "mz_lo", "mz_hi", "klass", "single_spectrum", "n_present", "n_bright",
                   "max_sn", "max_cps", "sample_at_max", "held", "held_by", "held_stage", "targeted",
                   "not_held_reason", "stray_of"]
# held_stage: the stage that added the first holder (coverage_rule_record's stage keys -> one word); a time
# slice reads 'slice' whatever stage took it; on a trace-first run the first stage reads 'trace-first'
RULE_STAGE_LABELS = {"cover": "cover", "episodes": "episode", "residual": "residual"}
HELD_STAGE_SLICE = "slice"
HELD_STAGE_TRACE_FIRST = "trace-first"
# a STRAY SINGLE (the audit scorer's definition, score_rule.py `stray_singles`): a single-class unit whose
# bright reading (its tallest bright row) sits within this many model HWHM of a persistent unit's median m/z,
# that unit having no row in the reading's spectrum -- most likely the neighbour read off its position (TOF
# centroid jitter), not an ion of its own. The scorer counts any neighbouring unit; the table names the nearest
# PERSISTENT one only. HWHM = 0.5 x the width model's FWHM
# (coef x m^exponent + offset); no trusted width model, no stray_of (the 6 ppm bins' stand-in is the
# scorer's, not this table's)
STRAY_HWHM = 1.5


_NO_CODE = -2          # a sample id no row carries: matches no code (a missing id reads -1)
_CODE_CHUNK = 1 << 16  # rows per factorize in `_sample_codes`


def _sample_codes(values, code_of: dict, *, numpy_str: bool) -> np.ndarray:
    """int64 codes of the sample ids `values`, one per distinct id STRING, the strings numbered in
    `code_of` ({str -> code}, extended in place, shared between the calls of one table). The strings
    are the ones the plain conversion makes: numpy's `astype(str)` over an object array
    (`numpy_str`), else pandas' `Series.astype(str)`, whose missing values stay missing (code -1,
    equal to no id). All-str ids (the usual case) are factorized as they are and only the distinct
    values converted; any other mix is converted per row first, so the codes follow the strings the
    conversion makes (one exception: an id ending in a NUL char, which numpy's conversion strips; no
    sample id carries one). Factorized in chunks of _CODE_CHUNK rows: a factorize sizes its
    hash table by its input, ~40 B per row at once."""
    if numpy_str:
        arr = np.asarray(values, dtype=object)
        if pd.api.types.infer_dtype(arr, skipna=False) == "string":
            def conv(u):
                return np.asarray(u, dtype=object).astype(str)
        else:
            arr = arr.astype(str)

            def conv(u):
                return u
    else:
        arr = values if isinstance(values, pd.Series) else pd.Series(values)
        if pd.api.types.infer_dtype(arr, skipna=False) != "string":
            arr = arr.astype(str)

        def conv(u):
            return u
    out = np.empty(len(arr), dtype=np.int64)
    for a in range(0, len(arr), _CODE_CHUNK):
        part = arr[a:a + _CODE_CHUNK] if isinstance(arr, np.ndarray) else arr.iloc[a:a + _CODE_CHUNK]
        codes, uniq = pd.factorize(part)
        # one more slot at the end: factorize's missing-value code -1 indexes it and stays -1
        lut = np.full(len(uniq) + 1, -1, dtype=np.int64)
        for j, v in enumerate(np.asarray(conv(uniq), dtype=object).tolist()):
            if isinstance(v, str):
                lut[j] = code_of.setdefault(v, len(code_of))
        out[a:a + len(part)] = lut[np.asarray(codes, dtype=np.intp)]
    return out


def _has_key(keys: np.ndarray, k: int) -> bool:
    """Whether `k` is in the sorted unique int64 array `keys` (binary search)."""
    j = int(np.searchsorted(keys, k))
    return j < len(keys) and int(keys[j]) == k


def rule_units_table(rule: BrightRule, stages: dict, not_held: pd.DataFrame, *, peaks: pd.DataFrame | None = None,
                     target_spans: dict | None = None, resolution=None, trace_first: bool = False,
                     stray_hwhm: float = STRAY_HWHM, mz_col: str = "mz", height_col: str = "height") -> pd.DataFrame:
    """THE COVERAGE RULE's whole bright universe, one row per unit of `rule.universe` in ascending m/z
    (RULE_UNITS_COLS; tables/rule_units.csv; module note).

    `stages` is `coverage_rule_record`'s ({stage: the sample ids it added}, in order); `not_held` its
    per-unit table (RULE_NOT_HELD_COLS), whose reasons are copied (a unit set that disagrees with the
    rule's held raises). `held` = THE rule's held (bright AND admissible in one row of a selected
    spectrum: `BrightRule.held`). `held_by` = every selected spectrum holding the unit, in stage then
    pick order, ';'-joined (a slice keeps its `<sid>@<t0>-<t1>` id); `held_stage` = the stage of the
    first (RULE_STAGE_LABELS; HELD_STAGE_SLICE for a slice, HELD_STAGE_TRACE_FIRST for a trace-first
    run's first stage). A TARGETED pick (`target_spans`: {sample id -> its target spans, as
    assign.run(target_windows=) gets them}) speaks for the batch only on its merge scope, so it holds a
    unit here only through a bright admissible row on a target span (`in_unit_spans`, +-
    targeted.TARGET_TOL_PPM, never past the unit limits: `targeted.merge_scope`'s first step);
    `pick_targets` gives every pick each unit it newly holds, so this changes who is NAMED, never
    `held`. A held unit with no holder in scope (never expected) lists its unfiltered holders, is not
    `targeted` and is counted in attrs['n_held_outside_scope']. `targeted` = held and every holder
    named is a targeted pick. `stray_of` (STRAY_HWHM): a single's nearest persistent unit within
    `stray_hwhm` model HWHM of its tallest bright row, with no row in that row's spectrum; needs
    `peaks` (the rule's table, aligned to `rule.units`) and `resolution` (the TRUSTED width model,
    else None: empty). Without `peaks` the targeted scope reads the unit's `unit_mz`."""
    from peaky.assignment.targeted import TARGET_TOL_PPM, _target_array
    from peaky.batch import timeseries as TS
    uni = rule.universe
    out = uni.reset_index(drop=True).copy()
    n = len(out)
    out["held"] = np.zeros(n, dtype=bool)
    out["held_by"] = ""
    out["held_stage"] = ""
    out["targeted"] = np.zeros(n, dtype=bool)
    out["not_held_reason"] = ""
    out["stray_of"] = pd.array([pd.NA] * n, dtype="Int64")
    out = out[RULE_UNITS_COLS]
    out.attrs["n_held_outside_scope"] = 0
    if not n:
        return out
    units = out["unit"].to_numpy(dtype=np.int64)
    pos = {int(u): i for i, u in enumerate(units)}
    spans = {str(k): _target_array(v) for k, v in (target_spans or {}).items()}
    spans = {k: v for k, v in spans.items() if len(v)}
    # the rows that can hold: bright AND admissible (bright_rule's own masks), with their m/z. Sample
    # ids are compared as int codes (`_sample_codes`): one code per distinct id string, never one
    # string per row
    code_of: dict = {}
    sid = _sample_codes(rule._sid, code_of, numpy_str=True)
    u_row = np.asarray(rule.units, dtype=np.int64)
    br = (u_row >= 0) & (np.nan_to_num(np.asarray(rule.sn, dtype=float), nan=-np.inf) >= float(rule.meta["min_sn"]))
    if rule.admit is not None:
        br &= np.asarray(rule.admit, dtype=bool)
    mz_row = h_row = None
    if peaks is not None and len(peaks) == len(u_row):
        mz_row = pd.to_numeric(peaks[mz_col], errors="coerce").to_numpy(dtype=float)
        h_row = pd.to_numeric(peaks[height_col], errors="coerce").to_numpy(dtype=float)
        br &= h_row > 0
    hp = rule.held_pairs
    hp_s = _sample_codes(hp["sample"], code_of, numpy_str=False)
    hp_u = hp["unit"].to_numpy(dtype=np.int64)
    holders: list = [[] for _ in range(n)]       # (sample id, stage label, targeted) in order, scope-filtered
    raw: list = [[] for _ in range(n)]           # the same, unfiltered
    seen: set = set()
    for k, (name, ids) in enumerate(stages.items()):
        label = RULE_STAGE_LABELS.get(str(name), str(name))
        if trace_first and k == 0:
            label = HELD_STAGE_TRACE_FIRST
        for s in (str(x) for x in (ids or [])):
            if s in seen:
                continue
            seen.add(s)
            lab = HELD_STAGE_SLICE if str(rule.file_of.get(s, s)) != s else label
            c = code_of.get(s, _NO_CODE)
            hu = np.unique(hp_u[hp_s == c])
            hu = hu[np.isin(hu, units)]
            if not len(hu):
                continue
            t = spans.get(s)
            in_scope = set(hu.tolist())
            if t is not None:
                if mz_row is not None:
                    rows = np.flatnonzero(br & (sid == c))      # the pick's rows, ascending; then its units'
                    rows = rows[np.isin(u_row[rows], hu)]
                    ok = in_unit_spans(mz_row[rows], t[:, 0], t[:, 1], tol_ppm=TARGET_TOL_PPM,
                                       lo_lim=t[:, 2], hi_lim=t[:, 3])
                    in_scope = set(np.unique(u_row[rows][ok]).tolist())
                else:
                    umz = out["unit_mz"].to_numpy(dtype=float)[[pos[int(x)] for x in hu]]
                    ok = in_unit_spans(umz, t[:, 0], t[:, 1], tol_ppm=TARGET_TOL_PPM, lo_lim=t[:, 2], hi_lim=t[:, 3])
                    in_scope = set(hu[ok].tolist())
            for x in hu.tolist():
                rec = (s, lab, t is not None)
                raw[pos[int(x)]].append(rec)
                if x in in_scope:
                    holders[pos[int(x)]].append(rec)
    held = rule.held(list(seen))
    nh = not_held if not_held is not None else pd.DataFrame(columns=RULE_NOT_HELD_COLS)
    nh_units = nh["unit"].to_numpy(dtype=np.int64) if len(nh) else np.zeros(0, dtype=np.int64)
    if sorted(nh_units.tolist()) != sorted(units[~held].tolist()):
        raise ValueError(f"not_held lists {len(nh_units)} units, the rule leaves {int((~held).sum())} not held")
    reason = dict(zip(nh_units.tolist(), nh["reason"].astype(str).tolist())) if len(nh) else {}
    n_out = 0
    by, stg, tg = [""] * n, [""] * n, np.zeros(n, dtype=bool)
    for i in np.flatnonzero(held):
        hs = holders[i]
        if not hs:
            hs, n_out = raw[i], n_out + 1
            tg[i] = False
        else:
            tg[i] = all(r[2] for r in hs)
        by[i] = ";".join(r[0] for r in hs)
        stg[i] = hs[0][1] if hs else ""
    out["held"] = held
    out["held_by"] = by
    out["held_stage"] = stg
    out["targeted"] = tg
    out["not_held_reason"] = [reason.get(int(u), "") if not h else "" for u, h in zip(units, held)]
    out.attrs["n_held_outside_scope"] = int(n_out)
    # stray singles (STRAY_HWHM): the audit scorer's rule, its neighbour a persistent unit
    klass = out["klass"].to_numpy()
    if resolution is not None and mz_row is not None and (klass == RULE_SINGLE).any() \
            and (klass == RULE_PERSISTENT).any():
        ok_row = (u_row >= 0) & (h_row > 0)
        pers = units[klass == RULE_PERSISTENT]
        on_pers = ok_row & np.isin(u_row, pers)      # the persistent units' rows only, in row order
        pm = (pd.DataFrame({"u": u_row[on_pers], "mz": mz_row[on_pers]})
                .groupby("u")["mz"].median().sort_values())
        del on_pers
        p_mz, p_u = pm.to_numpy(dtype=float), pm.index.to_numpy(dtype=np.int64)
        # (unit, sample) presence as sorted unique int64 keys unit * n_codes + code (units here are >= 0)
        n_codes = max(len(code_of), 1)
        present = u_row[ok_row]                       # a copy (boolean index), keyed in place
        present *= n_codes
        present += sid[ok_row]
        present.sort()
        present = present[np.r_[True, present[1:] != present[:-1]]] if len(present) else present
        bright = (u_row >= 0) & (h_row > 0) & (np.nan_to_num(np.asarray(rule.sn, dtype=float), nan=-np.inf)
                                               >= float(rule.meta["min_sn"]))
        stray = out["stray_of"].copy()
        for i in np.flatnonzero(klass == RULE_SINGLE):
            rows = np.flatnonzero(bright & (u_row == units[i]))
            if not len(rows):
                continue
            r = rows[np.argmax(h_row[rows])]
            m0, s0 = float(mz_row[r]), sid[r]
            fw = float(np.asarray(TS.observable_fwhm(np.array([m0]), resolution), dtype=float)[0])
            if not np.isfinite(fw):
                continue
            w = float(stray_hwhm) * 0.5 * fw
            lo, hi = np.searchsorted(p_mz, m0 - w, side="left"), np.searchsorted(p_mz, m0 + w, side="right")
            cand = [(abs(p_mz[j] - m0), int(p_u[j])) for j in range(lo, hi)
                    if int(p_u[j]) != int(units[i]) and not _has_key(present, int(p_u[j]) * n_codes + int(s0))]
            if cand:
                stray.iat[i] = min(cand)[1]
        out["stray_of"] = stray
    return out


def describe_rule(rec: dict | None) -> str:
    """One log line for THE COVERAGE RULE's record."""
    r = rec or {}
    if not r:
        return "coverage rule: not recorded"
    h = r.get("held") or {}
    last = list(h.values())[-1] if h else {"n": 0, "share": 1.0}
    stg = ", ".join(f"{k} {v['n']}" for k, v in h.items())
    s = (f"coverage rule: {r.get('n_universe', 0)} units bright (S/N >= {r.get('bright_sn', BRIGHT_SN):g}) somewhere "
         f"({', '.join(f'{k} {v}' for k, v in (r.get('by_class') or {}).items())}); held after {stg} "
         f"= {last['share']:.1%}")
    nh = r.get("not_held") or {}
    if nh.get("n"):
        s += f"; NOT held {nh['n']} ({', '.join(f'{k} {v}' for k, v in (nh.get('by_reason') or {}).items())})"
        est = r.get("estimate") or {}
        if est.get("extra_spectra"):
            s += (f"; holding them would take <= {est['extra_spectra']} more spectra"
                  + (f" (~{est['wall']['wall_s'] / 60:.0f} min)" if est.get("wall") else ""))
    elif r.get("slices_incomplete"):
        s += f"; the rule does NOT hold: long files' slices not read ({r['slices_incomplete']})"
    else:
        s += "; the rule holds"
    if nh.get("n") and r.get("slices_incomplete"):
        s += f"; long files' slices not read ({r['slices_incomplete']})"
    return s
