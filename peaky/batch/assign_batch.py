"""Batch assignment over a PRESENCE-COVER sample subset, with per-file records.

This realises the sample-selection RULE (see sampling.py): rather than assign a
single averaged file (which misses analytes present only part of the run), we
assign each selected file SEPARATELY and combine. match_compounds is per-sample
— a synthetic union spectrum can't be scored — so combining real per-file
ledgers is the only principled path. The subset is a greedy presence set-cover
over the batch's m/z bins (no height floor, prevalence >= 2, marginal-gain stop);
the achieved coverage and the stop reason are recorded in batch_summary.json.

We keep every per-file ledger on disk (out_dir/per_file/<sid>_ledger.csv) so the
file-to-file JITTER can be investigated: does the same m/z get the same formula /
tier in every file, and is its mass spread real or just per-file calibration?

The combine step is OFFSET-AWARE: each file carries a median mass offset
(io_mascope.estimate_offset); clustering aligns peaks on offset-corrected m/z so a
genuine same-peak is not split by a per-file calibration shift, while the reported
jitter separates the raw spread from the calibration-removed (residual) spread.

Within a cluster the files VOTE, in two stages: the ION of the best EVIDENCE
CLASS wins -- each ion takes the best per-file vote class of its readings
(neutral backed > formula confirmed > unconfirmed; `evidence.vote_classes`,
private to the vote and never a user-facing level) -- and among ions of one class the ion carried by the
most files (tier and ion_score break ties); among that ion's labels -- the same
ion read as C13H14O4 [M+NH4]+ or as C13H17NO4 [M+H]+ -- the one the most files
could fix wins: it ranks by the vote's private tier (VOTE_TIER), which reads a
file's Assigned reading as Candidate where the file left its reagent-N split open
(the tier itself answers "is the ion right?", and a reagent-N pair is one ion).
The merged tier is the best per-file tier of the winning ion. The losing
readings stay on the merged row (`alternatives`, `n_files_ion`, `n_files_winner`,
`ion_agree`) as well as in jitter.csv (with each file's own vote class).
The two positive-mode re-reads that can change a reading -- the hydrocarbon-on-
N-cluster re-read and the ammonium/amine gate -- are decided ONCE on the merged
ledger, from the union of every file's evidence, and say so in `tier_reason`.

THE RESIDUAL STAGE (sampling.py, THE RESIDUAL STAGE, THE COVERAGE RULE). The
cover's merge is followed by a second, TARGETED selection over the units bright
(S/N >= 5) somewhere that no selected file HOLDS (bright AND admissible in one
row: admission.admit_labels, the rule each file's run admits by, at the batch's
bright bar `cfg.admit_bright_sn`) and that the whole-batch stamp does not
explain; the samples in which those units stand bright are assigned through the same
per-file path, and `align()` then runs ONCE over every per-file ledger (cover +
residual) so the merged ledger, the trace reconciliation and the time-series
stamp include them. Merged rows carry `stage` (the stage that first held the
ion), `tables/selected_samples.csv` the extra picks (role 'residual'),
`tables/residual_bins.csv` the targeted bins, and
`batch_summary.json['selection']['residual']` the record. `residual=False`
reproduces the cover-only run exactly.

THE EPISODE STAGE (sampling.py, THE EPISODE STAGE). Between the cover and the
first assignment, every short bright episode of the batch gets its peak file and
up to two neighbours, and every episodic unit peaking at S/N >= 5 its own peak
spectrum -- no budget (`k_episode_max` is an optional safety cap); those files are
assigned with the cover's (`stage` cover; `tables/selected_samples.csv` role
'episode'), `tables/episodes.csv` and `batch_summary.json['selection']['episodes']`
record the episodes, and the per-file ledgers of a batch with an episode file
carry an `episode` column (True on an episode file's rows on an episodic bin)
for the merge-side readers. `episodes=False` reproduces the run without it.

LONG FILES (batch/slices.py): their time slices join the coverage rule's table
after the cover and the episode stage, when the residual stage runs, for the long
files where a slice could hold a unit the picks do not (`_slice_candidates`); a
selected slice is assigned from its own table, and the merge counts a file and its
slices as ONE file (`align`: one reading per file, the brightest; `slice_readings`).

`align()` / `merge_union()` are PURE (offline-tested). `run()` does the network
assignment loop.
"""
from __future__ import annotations

import copy
import functools
import json
import os
import re
import sys
import threading
import time

import numpy as np
import pandas as pd

from peaky import paths as PT
from peaky.assignment import acid_clusters as _AC
from peaky.chem import profiles as P
from peaky.batch import halclusters as _HC
from peaky.batch import iso_checks as _IC
from peaky.batch import label_twins as _LT
from peaky.batch import neutral_pairs as _NP
from peaky.batch import sideband as _SB
from peaky.batch import episode_evidence as _EE
from peaky.batch import unidentified as _UN
from peaky.batch import unassigned_record as _UR
from peaky.assignment import isoguard as _IG
from peaky.batch import tofaxis as _TA
from peaky.batch import sampling as SS
from peaky.batch import slices as _SLC
from peaky.batch import topup as _TU
from peaky.assignment.levels import context as _CX
from peaky.assignment import targeted as _TGT
from peaky.assignment.levels import lockreach as _LR
from peaky.io import netwait as _NW

__version__ = "0.20.15"  # 0.20.15: the isotope-led search hook (batch/isoled.py; $PEAKY_ISOTOPE_LED, off by default: nothing runs, no output changes; on: record columns + its own tables only, never the merged ledger or batch_summary) and its run-start switch check; 0.20.14: --cross-set-strict (off by default; only narrows the default cross set): a TOF partner run counts a neutral the default rule holds for the vote only with a line of the neutral's own heavy element or a curated-list identity of its merged row (a reflist:/registry: entry of the merged context column, the pair not refuted), on a merged row held Assigned; --cross-set-strict-scope row (default: the line on that same row) or neutral (any pair of a neutral held Assigned on some adduct), recorded with the switch; the members, the neutrals it dropped from the default set (with the reason) and the sources it could not class are recorded in batch_summary when on (with the members of sources it does not judge by name, distinct-neutral counts and the list roles used); refused without a corroborate source, and at the start for a TOF partner whose merged ledger is missing, empty or malformed or whose list-roles record is damaged; 0.20.13: run and every batch worker stop at their start when $PEAKY_LEVEL_OPTIONS was refused (levels.universe.check_env_options); 0.20.12: P's store release names its reason (no series to align with, for a direct caller on an Orbitrap class; else the class); the store rule is cfg.instrument_class (width model, a TOF roster wins, the roster the fallback); 0.20.11: P keeps the pool area store for a batch MEASURED Orbitrap-class (cfg.instrument_class) and releases it at the class step otherwise -- no roster column decides it (a pooled series carries none); 0.20.10: run refuses a bad halogen-cluster switch value at its start (halclusters.check_switches); 0.20.9: the worker HC0 state is cleared when run exits by ANY route (_clears_hc0_state); 0.20.8: S5, the levels read the run's in-run HC0 table (levels.hc0.load_in_run); 0.20.7: the HC0 read (S1, the (b) dispatch list to every worker), S3b / S4 (the hc0-level/3 interface, the envelope record) and batch_summary halclusters; P, the pool isotopologue gate on the pool's area store (gate_area=) with the stamp rule (pre-strip stamps for every selection stage, one post-strip stamp after the last); 0.20.6 0.20.6 (version note, no behaviour change): the name universe and the list roles -- batch_summary
                        # list_roles (_list_roles_record) / universe (_universe_summary) / level_options, the curated
                        # exempt set and the known-species lock by the run's list roles (_batch_curated, _lock_known); 0.20.5: the top-up records n_unnamed (pairs no read file names, never fed); 0.20.4: --corroborate partner runs are read through targeted.merge_view (levels.context.level_view), as the batch levels its own files; 0.20.3: the guard before a plan never names a stalled line; followup_stop names the memory guard; 0.20.2: the top-up's no-progress stop (a follow-up that does not shrink the short set stops the round's follow-ups; the lines it fed stall) + loop backstop (topup.MAX_FOLLOWUPS / MAX_ROUNDS), recorded per round, per line and in stop_reason; 0.20.1: the top-up stage holds one stamp at a time, follows failed reads up inside the round, never fails the run (stop_reason error), checks the guard before the plan, records every splice and every pair ever short, top-up rows carry n_peaks / tic / datetime_utc; 0.20.0: THE EVIDENCE TOP-UP stage (evidence_topup=, batch/topup.py; off for direct callers; `topup_samples` / `topup_reruns` handed back); 0.19.0: the POOLED episode stage on the sample_ids= path (episode_groups=, k_episode_group_max, episode_scope; `episode_samples` handed back; _file_episode_stage files the record on both paths; episode_targeted=False runs the episode picks in full)
                        # 0.18.9: the per-file ledger dicts are dropped after their last reader in the tail (before the levels and the non-analyte rules); 0.18.8: the coverage rule's record is taken right after the residual selection, before the residual files run; the rule, its per-row arrays and the cover's stamp are dropped there
                        # 0.18.7 merged: forced lend 0.18.5 (the forced same-reagent lend of a calibration file, --tier-calibration-force) + memory 0.18.5/0.18.6 (0.18.6 run holds one stamp at a time and drops the selection state and the levels' series once read; the per-file runs and the -j workers trim the heap after each file; 0.18.5 run reads the series without its attrs and puts them back where they reach bytes; _apply_axis corrects a shallow copy)
                        # 0.18.4: the re-run file starts from the per-sample module state before its first attempt
                        #   (io_mascope.sample_state_restorer as the retry's reset)
                        # 0.18.3: a transient network error during one file's assign.run waits for the server
                        #   ($PEAKY_NET_WAIT_S, io.netwait) and re-runs THAT file once from fresh inputs (serial loop,
                        #   pool worker, time slices, trace sample); a run without one is unchanged
                        # 0.18.2: merged: 0.18.1 + replay 0.14.5
                        # replay 0.14.5: a pool worker dies with its parent (replay.pool_worker_init in _worker_init)
                        # 0.18.1: a targeted file speaks for the batch only on its target units (targeted.merge_view:
                        #   merge, levels, unidentified / blocked tables, gates; searched = targeted.scope_intervals)
                        # merge: + TOF 0.13.8: tables/axis_bound.csv +
                        #   batch_summary['axis_bound'], the F2 note (levels.axis), E(d) on the axis
                        # merge: + TOF 0.13.8: the levels read an Orbitrap
                        #   batch's applied lock model and edge carry (_levels_mass_axis)
                        # merge: + the TOF stack (TOF branch 0.12.2-0.13.7 and its main merge 0.14.5,
                        #   listed after the history below); TOF tof=/halogen= on align beside resolution=/searched=
                        # 0.18.0: TARGETED extra picks -- episode, residual and slice picks search the units they
                        #   newly hold (sampling.pick_targets -> assign.run(target_windows=)); align(searched=) ->
                        #   n_files_searched / n_files_targeted; n_in_all_files over the files that searched;
                        #   selection.targeted (per pick: targets, windows, searched rows; wall per file)
                        # 0.17.0: the coverage rule (bright AND admissible, files) is built before any file is assigned, with
                        #   the per-file bright bar (cfg.admit_bright_sn); slices read after the cover and the episodes,
                        #   only with the residual stage and only where they could matter (_slice_candidates, estimate;
                        #   a failed read -> rule.slices_incomplete); align keeps one reading per FILE (slice_readings);
                        #   slices skipped without the local scorer; single_spectrum row flag; _residual_cap,
                        #   _s_per_spectrum_job
                        # 0.16.0: THE COVERAGE RULE: brightness and units once, before the cover; the episode stage
                        #   reads S/N (bright_sn); the residual stage targets the rule's units not held (no cap by
                        #   default; trace-first keeps TRACE_FIRST_RESIDUAL_K_MAX); selection.rule +
                        #   tables/rule_not_held.csv; long files' slices join the rule's table (selection.slices) and
                        #   a selected slice is assigned from its own table (parent id + window on its ledger rows)
                        # 0.15.3: the batch S/N verdict is cleared when run exits by ANY route (_clears_batch_snr_verdict:
                        #   returned or raised), the ids it registered only; a stale one is cleared at the start
                        # 0.15.2: the merge's clump cut needs readings >= CLUMP_MIN_SEP_HWHM (2.0) apart; the
                        #   batch's banded S/N verdict is registered for the per-file scorer (io_mascope.set_batch_snr_verdict)
                        # 0.15.1: selection.brightness on every path (trace-first, pooled, caller-given sample ids), not the cover's only
                        # 0.15.0: align(resolution=): a merged cluster with two resolved readings of one file is cut into ions
                        #   (the selection's clump rule); the residual scope reads the units' territory limits
                        # 0.14.7: the width guard reads the batch's own peaks at the run's tol_ppm (its resolution hole)
                        # 0.14.6: the selection's width model passes sampling.width_model_check first (else bins,
                        #   selection.width_model_untrusted); selection.brightness / .width_model / .units;
                        #   the trace-first residual scope and the episode row flag by unit membership
                        # 0.14.5: the cover, episode and residual stages count OBSERVABLES when the batch's width model
                        #   was measured (resolution=rp; sampling module note); residual_bins.csv gains `observable`
                        # 0.14.4: the episode evidence is handed the isotope guard's gate verdicts (_guard_gate)
                        # 0.14.3: the merged isotope guard in the run's mode (note by default); batch_summary records
                        #   isotope_guard_mode beside episode_evidence_mode
                        # 0.14.2: the episode evidence's default is promote-only; measured drops (a)
                        # 0.14.1: the episode evidence demotes only on a contradicting measurement; one curated set
                        #   (episode_evidence.curated_exempt); batch_summary records episode_evidence_mode
                        # 0.14.0: + the episode evidence in the merge (batch/episode_evidence.py: the `episode` flag on
                        #   the merged row, the single-episode judgment, the plume-solvent clusters; tables/
                        #   episode_evidence.csv, solvent_clusters.csv) and the satellite-artefact hold (sideband.py)
                        # 0.13.0: + the episode stage between the cover and the first assignment (sampling.py,
                        #   tables/episodes.csv, selection["episodes"], the per-file `episode` column; its
                        #   the coverage rule: every episodic bin >= 5x edge gets its peak spectrum, no budget)
                        # 0.12.2: + the vote-drop recorder (tables/vote_drops.csv), the merged isotope-contradiction
                        #   guard (isoguard.guard_merged, merge_gates["isotope_guard"]) and the bright unidentified
                        #   lines (tables/unidentified.csv, batch_summary["unidentified"]; batch/unidentified.py)
                        # TOF stack 0.13.7: the TOF coverage work merged (the vote rules, the self-calibrated axis, the error model)
                        # 0.13.6 (TOF merge) the vote's TOF gate in one helper (_vote_class_rules); the reagent pool never lifts
                        # an aromatic-heteroatom reading the vote holds at class 0
                        # 0.13.5: a TOF batch's vote: a heavy-line class replicated, the reagent halogen's line
                        #   pooled (_tof_line_classes)
                        # 0.13.6 (TOF axis) a TOF batch's error model (assignment.tof_error: batch_summary['gate']['tof_error']);
                        # 0.13.5 a TOF batch's axis self-calibrated on its own peaks when guarded (batch.tofselfcal:
                        #   mass_axis['tof_selfcal'], tables/tof_selfcal.csv); an applied m/z-dependent TOF axis owns
                        #   the trend (PassConfig.axis_trend_owner)
                        # 0.13.4: source ions + reagent isotope lines stamped (batch.source_ions); a carry-over batch
                        #   measures the carried nitrate's water ladder
                        # 0.13.3: a TOF axis whose sigma is above tofaxis.MAX_APPLY_SIGMA_PPM is held
                        # 0.13.2: + the clusters a TOF batch's probe located of a carried-over reagent are pass-0 readings of
                        #   every file (PassConfig.carried_*)
                        # 0.13.1: a TOF batch's vote reads only TOF-resolved facts (evidence.vote_classes); a bromide TOF batch
                        #   that carries nitrate over records it (tof_axis['carryover']: the levels' [M+NO3]- competitors)
                        # 0.13.0: a TOF batch's m/z is corrected by its fitted axis (batch.tofaxis; the levels read the residual)
                        # 0.12.4: a TOF-class --corroborate run dir is the levels' same-air partner (levels.sameair)
                        # 0.12.3: the evidence levels read the fitted TOF axis (the level summary's mass_axis)
                        # 0.12.2: a TOF batch records the evidence windows' axis (batch.tofaxis): mass_axis['tof_axis'],
                        #   tables/tof_axis.csv; no m/z moved
                        # 0.12.1: + the isotopologue hold / satellite note of a reading Assigned in <= 2 files (sideband.py,
                        #   tables/sideband_holds.csv, merge_gates["sideband"])
                        # 0.12.0: the vote ranks by `vote_tier` (a file's reagent-N reading with its split open
                        # is Candidate to the label stage), the merged tier is the winning ion's best per-file tier;
                        # the monotone known-species cap (own 13C counts; an exact-mass-only pool of a
                        # corroboration-demanding species is capped)
                        # 0.11.1: + tables/unexplained_blocked.csv (why the unexplained lines are unexplained, blocked.py)
                        # 0.11.0: the merged-ledger isotopologue gate and the element-signature
                        # removal (one curated exempt set, reconciled: 'parent removed';
                        # the per-file ledgers record both decisions -- the gate's lines,
                        # a removed reading released --, the parent's merged row lists
                        # its lines: `isotopologue_lines`),
                        # the batch's resolved class in every isotope check, the n = 0
                        # reagent core, context_flags and batch_summary['warnings']
                        # (0.10.0: the vote reads the per-file EVIDENCE: a cluster's ions are
                        # ranked by the best vote class of their readings before the
                        # file count (evidence.vote_classes, computed in the parent and
                        # carried as `vote_class`; jitter.csv carries the class); the
                        # merged ledger is levelled on the evidence scale of the release
                        # (evidence.level_batch on the pooled per-file ledgers)
                        # (0.9.0: the merge window is sized from the batch's own mass scatter
                        # -- traces.MassScale: one sigma per batch, merge + stamp windows from
                        # it; batch_summary['mass_scale'] -- the flat DEFAULT_TOL_PPM stays
                        # the BINNING tolerance and the floor of both windows;
                        # 0.8.1: traces.stamp block + tables/predicted_satellites.csv: the stamp's
                        # predicted satellites counted apart from observed, track coherence;
                        # 0.8.0: the targeted residual stage: a second selection + assignment
                        # after the cover's merge, one align() over both, stage provenance;
                        # 0.7.0: the merge is a VOTE -- n_files_ion / n_files_winner /
                        # alternatives / ion_agree, the batch-level gates' tier_reason)

# the BINNING tolerance: the selector's bins, the admission table, the trace index
# (one constant for every batch-level binning; see sampling.BATCH_TOL_PPM). It is
# also the default -- and the floor -- of the merge window: a batch run with a time
# series sizes its merge window from the batch's own measured mass scatter
# (traces.MassScale, measured once before the first merge; `merge_ppm`), never
# narrower than this and never wider than 2x it. Pure `align()` callers pass the
# window they mean; without a measured scale it is this constant.
DEFAULT_TOL_PPM = SS.BATCH_TOL_PPM
TIER_ASSIGNED = "Assigned"
TIER_CANDIDATE = "Candidate"
STAGE_COVER = "cover"          # a file of the presence cover (incl. its k_min pads)
STAGE_RESIDUAL = "residual"    # a file the residual stage targeted
# TARGETED ASSIGNMENT (assignment/targeted.py): sampling.TARGETED_DEFAULT (run's `targeted`)
TARGETED_DEFAULT = SS.TARGETED_DEFAULT
TIER_RANK = {"Assigned": 2, "Candidate": 1}
_M0_COLS = ["mz", "neutral_formula", "adduct", "tier", "ion_score",
            "admitted_by", "occurrence",   # admission provenance, when present
            "ion_only_of",                 # the ion-only link (the winner file's parent peak), when present
            "resolvability", "sep_hwhm",   # the winner file's peak separability (assignment/resolvability.py), when present
            "ts_disposition", "ts_cv_norm",  # the winner file's time-series label (batch/timeseries.py): flatness is a
                                             # label, never a tier, so the merged row must carry it, when present
            "vote_class",   # the reading's vote class (0 / 1 / 2, evidence.vote_classes; computed in the parent,
                            # never written to a ledger): `_vote` ranks ions by it before the count, when present
            "tier_calibration",   # where the winner file's tier calibration came from (per_file / pooled /
                                  # none: tiers.TIER_CALIBRATION, assignment/calpool.py), when present
            "episode",   # the episode stage's row flag (sampling.episode_row_flags): the merged row of a bin
                         # any of whose files' rows is flagged is flagged (batch/episode_evidence.py reads it),
                         # when present -- a batch with no episode file has no such column
            "single_spectrum"]   # THE COVERAGE RULE's single-spectrum flag (sampling.single_spectrum_row_flags):
                                 # as `episode`, any reading flagged flags the merged row, when present
# What the merge reads beside _M0_COLS and never writes as such: a reading's FILE (a time slice's parent,
# `parent_sample_item_id`) and how bright it is there (admission.BRIGHTNESS_COL, else `height`), so a
# file and its slices are ONE file in the vote (`align`)
_MERGE_AUX_COLS = ("parent_sample_item_id", "brightness_sn", "height")

# THE VOTE'S EVIDENCE CLASS of one per-file reading (the key after the ion-only
# rule and before the file count in `_vote`): 2 = neutral backed (the formula
# confirmed and the neutral backed by two axes or a corroborating source -- the
# `--corroborate` source holds the neutral on its own evidence), 1 = formula
# confirmed, 0 = unconfirmed (exact mass alone, or the reading argues with
# itself). It is computed per file in the parent (`_apply`: evidence.vote_classes
# over the file's ledger, the --corroborate cross set and the batch's width
# model) by the decision the vote has always read, kept PRIVATE to it: the
# evidence scale of the release is a reader's grade of the committed formula and
# never moves a reading. A reading of the first class outranks one of the second
# whatever the file count, and one of the second outranks an unconfirmed one;
# the count decides among equals. Measured on a 28-file TOF batch merged at its
# own 12 ppm window: with one ion's readings finally in one row, the count alone
# handed the peak of the Orbitrap-confirmed acid C9H16O6 [M+NO3]- (neutral
# backed, 2 files) to C14H21N [M+Br]- (unconfirmed, 9 files), and the roster's
# pinic acid C9H14O4 (corroborated, 1 file) lost a 1-vs-1 tie on ion_score to a
# silicon formula.
VOTE_CLASS = "vote_class"
_OWN_VOTE_CLASS = "__own_vote_class"   # a ledger's vote class carried through a merge (trace-first), never written
# THE TIER THE VOTE RANKS BY (`_m0`, from the file's own tier and tier_reason; never
# written to a ledger or the merged row): the reading's tier, but Candidate where
# the file left the reading's reagent-N split open (tiers.split_open: the nitrogen
# count not fixed). The tier answers "is the ion right?" and a reagent-N pair is one
# ion, so such a reading is Assigned on its ion's evidence -- while the vote's label
# stage asks which LABEL of the ion a file could fix, and the best-row pick keeps
# the row it took before. The merged `tier` is the best per-file TIER of the winning
# ion (any of its labels). Frames without the column vote on the tier exactly as before.
VOTE_TIER = "vote_tier"


def _evidence_class(level, axes) -> int:
    """The vote class of one reading from the private decision's (level, axes)
    -- evidence._vote_class_of: 2 for an established neutral or the
    --corroborate source's agreement, 1 for a confirmed formula / ion, else 0."""
    from peaky.assignment import evidence as _EV
    return _EV._vote_class_of(level, axes)


def _class_text(cls) -> str:
    """'neutral backed' / 'formula confirmed' / 'unconfirmed': what a vote note
    names (evidence.VOTE_CLASS_TEXT; never a level)."""
    from peaky.assignment import evidence as _EV
    try:
        return _EV.VOTE_CLASS_TEXT.get(int(cls), "unconfirmed")
    except (TypeError, ValueError):
        return "unconfirmed"


# ---------------------------------------------------------------------------
# pure: cross-file alignment + union  (no network)
# ---------------------------------------------------------------------------
def _cluster_mz(mz_sorted: np.ndarray, tol_ppm: float) -> np.ndarray:
    """Single-linkage gap clustering of an ASCENDING m/z array -> cluster ids."""
    cid = np.zeros(len(mz_sorted), dtype=np.int64)
    if len(mz_sorted) > 1:
        gaps = np.diff(mz_sorted) / mz_sorted[:-1] * 1e6
        cid[1:] = np.cumsum(gaps > tol_ppm)
    return cid


def _split_resolved_readings(allm: pd.DataFrame, cluster: np.ndarray, resolution) -> np.ndarray:
    """`align`'s cluster ids after the selection's clump rule: a cluster with two
    resolved readings of one file (>= CLUMP_MIN_SEP_HWHM apart) is split into ions
    (timeseries.split_same_sample_clumps with max_share 0, min_pairs 1: one such file
    is enough). `allm` is sorted by `_mz_adj`."""
    from peaky.batch import timeseries as _TSC
    ms = allm["_mz_adj"].to_numpy(dtype=float)
    brk = np.diff(cluster) > 0
    codes = pd.factorize(allm["src"].astype(str), sort=True)[0]
    hw = 0.5 * _TSC.observable_fwhm(ms, resolution)
    _TSC.split_same_sample_clumps(ms, codes, hw, brk, max_share=0.0, min_pairs=1)
    return np.r_[0, np.cumsum(brk)].astype(np.int64)


def _sum_counts(dicts) -> dict:
    """Element-wise sum of count dicts (None / empty skipped); {} when none."""
    out: dict = {}
    for d in dicts:
        for k, v in (d or {}).items():
            out[k] = out.get(k, 0) + int(v)
    return out


def _s(v) -> str:
    """A reading's label component as text: '' for any NA (None / NaN / pd.NA)."""
    try:
        if v is None or pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


def _ion_key(nf: str, ad: str) -> str:
    """The ION a reading names: the element counts of neutral + adduct (the tier
    engine's own `_ion_counts`) as a Hill-ordered formula with the charge sign,
    so the two labels of one ion -- C13H14O4 [M+NH4]+ and C13H17NO4 [M+H]+, both
    'C13H18NO4+' -- share a key. A reading whose adduct cannot be parsed is its
    own ion (the key is its text)."""
    if not nf or not ad:
        return f"{nf} {ad}"
    from peaky.assignment import tiers as _TI
    try:
        cnt = _TI._ion_counts(nf, ad)
    except Exception:          # noqa: BLE001 -- an odd adduct string is its own ion
        cnt = None
    if not cnt:
        return f"{nf} {ad}"
    order = sorted(cnt.items(), key=lambda kv: (kv[0] != "C", kv[0] != "H", kv[0]))
    sign = "+" if "]+" in ad else "-" if "]-" in ad else ""
    return "".join(f"{e}{n if n != 1 else ''}" for e, n in order) + sign


#: THE REPLICATION FLOOR OF A TOF HEAVY-LINE CLASS (`_tof_line_min_files`): on a TOF
#: batch an ion's class 1 (an in-band 37Cl / 81Br line, evidence._tof_vote_class_of)
#: counts only where at least this many files carry it at that class. A weak isotope
#: line found in one file of many is chance at R ~ 10^4: on a field nitrate TOF a Cl2
#: [M-H]- reading lined in 1 of 27 files out-ranked a 14-file [M+NO3]- reading of the
#: same peak, and on a field bromide TOF a 4-file Si reading lined in one file
#: out-ranked a 7-file [M+Br]- reading.
TOF_LINE_MIN_FILES = 2


def _tof_line_min_files(n_files: int) -> int:
    """The files a TOF heavy-line class must be replicated in, in a cluster of
    `n_files` files: TOF_LINE_MIN_FILES, but never more than the files that
    could have disagreed with one -- n_files - 1, at least 1 -- so a 1- or
    2-file cluster keeps its evidence ordering (a lined reading in one file of
    two against an unlined one in the other is still decided by the line, not
    by ion_score).

    A deliberate departure from the literal min(2, n_files) of the design: the
    two differ only for a 2-file cluster (floor 1 here, 2 there), and the
    literal floor would demand the line in both files -- so a reading lined in
    one file of two would drop to class 0 and the pair would fall to ion_score,
    which is exactly the reordering the floor was meant to leave alone."""
    return max(1, min(TOF_LINE_MIN_FILES, int(n_files) - 1))


def _tof_line_classes(gg: pd.DataFrame, halogen: str | None) -> pd.Series:
    """The best vote class of each ion (`_ion`, index) of one TOF cluster, read
    from its readings' per-file classes (`_cls`), with two rules on class 1 --
    class 2 (a curated identity, the --corroborate source's agreement) is kept
    as it is:

    1. Replicated. An ion's own heavy-line class counts only where at least
       `_tof_line_min_files` (2; 1 in a 1- or 2-file cluster) distinct files
       carry the ion at class 1.
    2. The reagent halogen's line is the PEAK's. A class-1 reading whose ion
       takes the reagent halogen `halogen` from the reagent (evidence.
       carries_reagent: the ion holds more of it than the neutral) and names no
       other heavy diagnostic element was lined by the reagent's own isotope
       (81Br of a bromide reagent) -- a line every reagent-adduct reading of
       that peak predicts alike. So that line does not separate two readings
       that both carry the reagent halogen: the files where any such reading
       saw it are pooled, and when that pool is replicated every reagent-
       carrying ion of the cluster is credited class 1; when it is not, none
       is. An ion whose halogen sits in the neutral only (a Cl2 [M-H]-, a
       brominated neutral's [M-H]-) is credited only by its own replicated
       line (rule 1). A reagent-carrying ion that also names another heavy
       element (a chlorinated neutral's [M+Br]-) cannot say which line it saw:
       its class-1 files count as its own line, never toward the pool.

    Pooling alone is not enough: with replication but no pooling, a 9-file
    [M+Br]- reading lined in one file lost to a 6-file [M+Br]- reading lined in
    five -- both lines the reagent's, so the count must decide.

    The pool never lifts an aromatic-heteroatom dimer-mass reading
    (plausibility.aromatic_heteroatom), which `_vote` holds at class 0 whatever
    its line: an ion credited by the pool must carry the reagent halogen in a
    reading that is not one of those, so the exception stays closed against a
    non-reagent reading of the same peak."""
    from peaky.assignment import evidence as _EV
    from peaky.assignment import plausibility as _PL
    need = _tof_line_min_files(gg["src"].nunique())
    heavy = _EV.TOF_VOTE_ELEMENTS
    carries, other = [], []
    for nf, ad in zip(gg["_nf"], gg["_ad"]):
        ion = _EV.ion_composition(nf, ad, "") if nf and ad else {}
        c = bool(halogen) and _EV.carries_reagent(nf, ad, "", halogen)
        carries.append(c)
        other.append(any(ion.get(el, 0) > 0 for el in heavy if not (c and el == halogen)))
    rd = gg.assign(_carry=carries, _other=other,
                   _arom=gg["_nf"].astype(str).map(_PL.aromatic_heteroatom).astype(bool))
    one = rd["_cls"] == 1
    reagent_line = one & rd["_carry"] & ~rd["_other"]
    pooled = int(rd.loc[reagent_line, "src"].nunique()) >= need
    out = {}
    for ion, gi in rd.groupby("_ion", sort=True):
        if int(gi["_cls"].max()) >= 2:
            out[ion] = 2
            continue
        own = int(gi.loc[(gi["_cls"] == 1) & ~(gi["_carry"] & ~gi["_other"]), "src"].nunique()) >= need
        out[ion] = 1 if own or (pooled and bool((gi["_carry"] & ~gi["_arom"]).any())) else 0
    return pd.Series(out, dtype="int64")


def _vote_class_rules(resolution, instrument_class, adducts) -> tuple[bool, str | None]:
    """(tof, halogen) for align(): whether the vote's TOF class rules apply
    (`_tof_line_classes`) and the reagent halogen whose line they pool. The
    batch's resolved class decides (iso_checks.batch_class, the one class
    source of every batch check), so an Orbitrap-class or unknown-class batch
    gets (False, None) and votes exactly as before; the halogen is read from
    the declared channels (evidence.channel_halogen) on a TOF only."""
    from peaky.assignment import evidence as _EV
    tof = _IC.batch_class(resolution, instrument_class) == "tof"
    return tof, (_EV.channel_halogen(adducts) if tof else None)


def _vote(g: pd.DataFrame, *, tof: bool = False, halogen: str | None = None):
    """Rank one cluster's readings in two stages. Returns (ions, labels):
    `ions` one row per ion (_ion, n_files, n_assigned, best_ion, regular,
    best_cls), best first; `labels` one row per
    (neutral_formula, adduct) reading of EVERY ion (_ion, _nf, _ad, n_files,
    n_assigned, best_ion, ...), the winning ion's readings ranked best first
    and listed first, the other ions' readings after them in ion order.

    1. WHICH ION sits at this m/z is what files can genuinely disagree on, and
       the EVIDENCE decides it before the count: each ion takes the best
       vote class of its per-file readings (the `vote_class` column,
       evidence.vote_classes -- neutral backed, above formula confirmed, above
       unconfirmed; every reading is class 0 when the frames carry no class,
       and the vote is then the pure count it was), and the ion of the best class wins; among
       ions of one class the ion carried by the most FILES wins, the number of
       files carrying it at Assigned tier and the best ion_score only break
       ties, and the ion's own text is the last key -- so a full tie resolves
       the same way whatever order the files arrived in (serial and parallel
       runs stay byte-identical). This is NOT the order
       collapse_trace_labels applies by default to competing labels on one
       trace: that ranks the merged row's n_files (every file of its cluster)
       first, then tier and score; its label_order='vote' ranks by this vote's
       ion keys instead, in this order (timeseries.VOTE_ORDER_COLUMNS, which
       align writes on the merged row).

       Why the evidence first: once the merge window put one TOF ion's readings
       in one row (they used to sit in rows of their own, 8-12 ppm apart, each
       looking unanimous), a 4-file mass-only reading (5b) outvoted a 1-file
       reading with an acid-branch corroboration (neutral backed) at the same peak, and the
       board lost the Orbitrap-confirmed HOMs and the roster's pinic acid to
       bromide adducts of N-compounds read in more files. A per-file class is
       a measurement of THAT file's evidence for the reading; the count of
       files is a measurement of persistence. The first says which reading is
       right, the second how often it was seen -- and a reading no file could
       establish does not become right by being fitted in more of them.
       One exception to the class: an aromatic-heteroatom neutral at the dimer
       mass (plausibility.aromatic_heteroatom: C >= 20, DBE/C >= 0.5, N/S/P)
       counts as class 0, because its "confirmation" is an isotope fit on a
       sub-ppm alias of an oxygenated dimer cluster (C28H30O7S [M-H]- on
       C20H30O11 [M+^NO3]-). On a TOF batch (`tof`) an ion's heavy-line class 1
       must be replicated across files, and the reagent halogen's line
       (`halogen`) credits every reagent-carrying ion of the cluster alike or
       none (`_tof_line_classes`); an Orbitrap or unknown-class batch reads
       the per-reading class as before.

       Nothing is exempt from the count. A known-species identity (the pass-0
       list) used to be -- an ion carrying one ranked first once its label had
       reached Assigned somewhere, so a list identity locked in one file on its
       own evidence was not outvoted by grid guesses -- and that exemption is
       retired: the batch pools every file's known-species evidence and decides
       each such ion ONCE, by evidence, on the merged ledger AFTER the vote
       (`lock_known_species`). A species confirmed somewhere and refuted nowhere
       takes its cluster whatever the count, a species some file could test and
       found wanting is left to the count, and the row says which.

    2. WHICH LABEL of that ion -- the same ion read as C13H14O4 [M+NH4]+ or as
       C13H17NO4 [M+H]+ (the reagent-N isobar) -- is decided by corroboration,
       not by count. The tier no longer says it (it reads the ion, and the pair
       is one ion), so the stage ranks by the vote's tier (`_r`, VOTE_TIER):
       Assigned only where the file's reading is Assigned AND its reagent-N
       split was not left open (an N-free sibling, the joint NH4+urea pair or a
       series anchor fixed the nitrogen count, or the file saw no same-ion
       alias), Candidate where the file had nothing to decide with -- counting
       those files would be counting silence. The label Assigned in the most
       files wins; file count and score break ties. On the 15-file uronium run
       16 of the 43 same-ion splits had a majority label nobody had corroborated
       against a minority label some file had."""
    assigned = g["_r"] >= TIER_RANK[TIER_ASSIGNED]
    # the vote class of every per-file reading (0 everywhere when the frames
    # carry none: a pure `align()` caller without the parent's class)
    if VOTE_CLASS in g.columns:
        cls = pd.to_numeric(g[VOTE_CLASS], errors="coerce").fillna(0).astype(int)
    else:
        cls = pd.Series(0, index=g.index)
    # an aromatic-heteroatom neutral at the dimer mass carries no class: its isotope
    # "confirmation" is no evidence over the oxygenated reading it aliases
    # (plausibility.aromatic_heteroatom), so the count decides between them
    if "_nf" in g.columns:
        from peaky.assignment import plausibility as _PL
        cls = cls.where(~g["_nf"].astype(str).map(_PL.aromatic_heteroatom).astype(bool), 0)
    # an ION-ONLY reading (the `ion_only` stage: the acid's own composition as
    # a radical anion, committed beside its [M-H]- parent with an `ion_only_of`
    # link) is a bucket kept apart from the tiers, and it must not MOVE a
    # regular reading at the merge either: however many files carry it, it
    # ranks below every regular ion in the cluster and goes to `alternatives`.
    # The case: the radical anion of a C_n acid sits 0.44 mDa from the
    # labelled-nitrate cluster of the C_{n-1} organonitrate (the CO3 / ^NO3
    # degeneracy), so a file that left the peak unexplained and read it ion-only
    # must not outvote the files that read the organonitrate.
    io = (g["ion_only_of"].notna() if "ion_only_of" in g.columns
          else pd.Series(False, index=g.index))
    # the TIER (not the vote's tier, `_r`): what the losers' description prints
    tiered = (g["_rt"] if "_rt" in g.columns else g["_r"]) >= TIER_RANK[TIER_ASSIGNED]
    gg = g.assign(_asrc=g["src"].where(assigned),       # the file, when Assigned there
                  _tsrc=g["src"].where(tiered),
                  _reg=(~io).astype(int),                # 1 = a regular reading in this file
                  _cls=cls)
    lab = (gg.groupby(["_ion", "_nf", "_ad"], sort=True)  # text order = last key
             .agg(n_files=("src", "nunique"),
                  n_assigned=("_asrc", "nunique"),        # FILES at Assigned, not rows
                  n_tier_assigned=("_tsrc", "nunique"),
                  best_ion=("ion_score", "max"), regular=("_reg", "max"),
                  best_cls=("_cls", "max"))
             .reset_index())
    ions = (gg.groupby("_ion", sort=True)
              .agg(n_files=("src", "nunique"), n_assigned=("_asrc", "nunique"),
                   best_ion=("ion_score", "max"), regular=("_reg", "max"),
                   best_cls=("_cls", "max"))
              .reset_index())
    if tof:
        ions["best_cls"] = ions["_ion"].map(_tof_line_classes(gg, halogen)).fillna(0).astype(int)
    ions = ions.sort_values(["regular", "best_cls", "n_files", "n_assigned", "best_ion"],
                            ascending=False, kind="mergesort")   # stable: keeps text order
    rank = {k: i for i, k in enumerate(ions["_ion"])}
    lab = (lab.assign(_k=lab["_ion"].map(rank))
              .sort_values(["_k", "n_assigned", "n_files", "best_ion"],
                           ascending=[True, False, False, False], kind="mergesort")
              .drop(columns="_k"))
    return ions, lab


def _describe(r) -> str:
    """One losing reading for the merged row: 'C15H25N [M+H]+ x1 Candidate 0.97'
    (the best tier and score any file gave it)."""
    tier = TIER_ASSIGNED if int(r.get("n_tier_assigned", r["n_assigned"])) > 0 else "Candidate"
    score = "" if pd.isna(r["best_ion"]) else f" {float(r['best_ion']):.2f}"
    return f"{r['_nf']} {r['_ad']} x{int(r['n_files'])} {tier}{score}"


def _file_of(src, df=None) -> str:
    """The FILE a per-file ledger belongs to: its `parent_sample_item_id` (a time slice of a long
    file, batch/slices.py) when the ledger names one, else the parent of a virtual id, else `src`."""
    if df is not None and "parent_sample_item_id" in df.columns:
        par = df["parent_sample_item_id"].dropna()
        if len(par) and str(par.iloc[0]) not in ("", "nan", "None"):
            return str(par.iloc[0])
    from peaky.batch import slices as SL
    return str(SL.parse_virtual_id(str(src))[0]) if SL.is_virtual_id(str(src)) else str(src)


def _one_reading_per_file(g: pd.DataFrame):
    """One merge cluster's rows `g` (with `src` and `_file`) cut to ONE reading per FILE: for a file
    read in several spectra (its average and its slices), the rows of the spectrum where the ion is
    brightest (the max `brightness_sn` of the spectrum's rows in the cluster, else `height`; ties ->
    the file average, then the smallest id). Returns (rows kept, note 'file: kept over dropped; ...'
    or None)."""
    if not (g.groupby("_file")["src"].nunique() > 1).any():
        return g, None
    val = (pd.to_numeric(g["brightness_sn"], errors="coerce") if "brightness_sn" in g.columns
           else pd.Series(np.nan, index=g.index))
    if "height" in g.columns:
        val = val.where(val.notna(), pd.to_numeric(g["height"], errors="coerce"))
    best = (pd.DataFrame({"_file": g["_file"], "src": g["src"], "v": val.fillna(-np.inf)})
              .groupby(["_file", "src"], sort=True)["v"].max().reset_index())
    best["is_file"] = (best["src"] == best["_file"]).astype(int)
    best = best.sort_values(["_file", "v", "is_file", "src"], ascending=[True, False, False, True],
                            kind="mergesort")
    keep = best.drop_duplicates("_file")
    notes = []
    for f, grp in best.groupby("_file", sort=True):
        if len(grp) > 1:
            k = grp.iloc[0]["src"]
            notes.append(f"{f}: {k} over {', '.join(str(x) for x in grp['src'].iloc[1:])}")
    return g[g["src"].isin(set(keep["src"]))], ("; ".join(notes) or None)


def align(per_file: dict, *, tol_ppm: float = DEFAULT_TOL_PPM,
          offsets: dict | None = None, stages: dict | None = None, resolution=None,
          searched: dict | None = None,
          tof: bool = False, halogen: str | None = None):
    """Align the M0 rows of several files by m/z and let the files VOTE on each
    cluster's reading (see `_vote`: the evidence class, then the count, decides
    WHICH ION; corroboration decides WHICH LABEL of it).

    per_file : {src -> DataFrame with _M0_COLS; `vote_class` is each reading's
    vote class (evidence.vote_classes) -- without it every reading is class 0
    and the vote is the pure count}. offsets : {src -> median ppm}
    (subtracted before clustering so a per-file calibration shift does not split
    a peak). A known-species identity gets no exemption here: the batch decides
    it after the vote, by pooled evidence (`lock_known_species`). stages : {src ->
    STAGE_COVER | STAGE_RESIDUAL}, the stage that assigned each file
    (assign_batch.run's record); when given, every merged row carries `stage`
    -- STAGE_COVER if any file of the cluster is a cover file, else
    STAGE_RESIDUAL: the stage that first put the ion in the ledger. None (the
    default) leaves the column out, so a cover-only run's ledger is unchanged.
    resolution : the batch's width model as the selection uses it (None = not
    measured or untrusted). Given, a cluster holding two RESOLVED readings of
    ONE file (>= timeseries.CLUMP_MIN_SEP_HWHM, 2.0 model HWHM, apart: closer,
    the picker gives one maximum for two ions, so the pair is one ion read
    twice and never asks for a cut) is split into ions by the selection's own
    rule (timeseries.split_same_sample_clumps; one such file is enough), so the
    merge never re-joins the ions the selection split -- single linkage at the
    merge window chains them through readings drifting across files (on a TOF
    campaign run 98 of 4,579 merged clusters held two readings of one file,
    a median 2.0 HWHM apart; offline on its 40 ledgers the 2 HWHM bar leaves
    78 of them, the 0.4 HWHM floor left 10). None leaves the clusters exactly
    as before.

    searched : {src -> the search windows ([lo, hi] m/z) of a TARGETED file
    (assignment/targeted.py), None for a full one}. Given with at least one
    targeted file, every merged row carries `n_files_searched` -- the files that
    searched its m/z (a full file always; a targeted file where a window holds
    it, within `tol_ppm`, or where it reads the ion) -- and `n_files_targeted`
    (the targeted files among its readers): a targeted file's silence about an
    ion it never searched is no evidence against it, so a reader that asks "in
    how many of the files" divides by `n_files_searched`, never by the files of
    the batch. `n_files` and the vote are untouched (they count readings). None,
    or no targeted file: the columns are left out (a run without targeted files
    is unchanged).

    Single linkage has a second way to undo the split, which this does not
    catch (a known limit, noted only): a residual target the selection split off
    a neighbour can be re-joined with that neighbour by readings drifting
    across files although NO file reads the two together -- there is then no
    same-file pair to cut on. It needs two split units whose readings sit
    within the merge window of each other: on an Orbitrap, where 2 model HWHM
    is ~6 ppm and the window 6-12 ppm, two ions the selection split can be one
    merged row again; on a TOF two split ions are >= 2 HWHM (~130 ppm at m/z
    200) apart and only a long chain of drifting readings bridges them. Not
    counted on a real run; no code acts on it.

    tof : the batch is TOF-class (iso_checks.batch_class); halogen : the
    reagent halogen of its declared channels (evidence.channel_halogen) -- the
    vote's TOF class rules (`_tof_line_classes`). False (the default) votes on
    the per-reading class exactly as before.

    Returns (merged, jitter):

      merged  one row per m/z cluster: consensus mz; the WINNING reading's
              neutral_formula / adduct / tier / ion_score / admitted_by /
              occurrence (its best per-file row: tier, then ion_score, then
              src); the vote -- n_files (files in the cluster), n_files_ion
              (files carrying the winning ion), n_files_winner (files carrying
              the winning reading), alternatives (the losing readings, best
              first, '' when unanimous), ion_agree (one ion in the cluster),
              formula_agree (one neutral), tier_reason (NA unless the vote had
              something to explain: an ion chosen by its vote class over a
              lower-class ion carried by at least as many files, a label chosen
              by corroboration over a bigger count, or a regular reading kept
              over an ion-only one carried by more files); srcs[, stage],
              mz_jitter_ppm_raw, mz_jitter_ppm_caldj.
      jitter  long form, one row per (cluster, file): cluster, src, mz,
              neutral_formula, adduct, tier, ion_score, vote_class -- every
              reading, winner or not.

    The previous rule ranked the number of ASSIGNED files first, which let one
    file's Assigned reading outvote many files' Candidate reading of a
    different ion: on the 15-file uronium run 12 of the 73 split clusters
    were decided that way -- and the merged row then carried nothing to show
    the other files had read it differently."""
    offsets = offsets or {}
    frames = []
    for src, df in per_file.items():
        if df is None or not len(df):
            continue
        d = df[[c for c in (*_M0_COLS, VOTE_TIER, *_MERGE_AUX_COLS) if c in df.columns]].dropna(subset=["mz"]).copy()
        d["src"] = src
        d["_file"] = _file_of(src, df)
        off = float(offsets.get(src, 0.0) or 0.0)
        d["_mz_adj"] = d["mz"] * (1.0 - off / 1e6)   # offset-corrected for alignment
        frames.append(d)
    if not frames:
        return (pd.DataFrame(columns=["mz", "neutral_formula", "adduct", "tier",
                                      "ion_score", "admitted_by", "occurrence", "ion_only_of",
                                      "resolvability", "sep_hwhm", "ts_disposition", "ts_cv_norm",
                                      "n_files", "n_files_ion", "n_files_winner", "win_regular", "win_vote_class",
                                      "win_n_assigned", "win_best_ion", "win_ion",
                                      "alternatives", "tier_reason", "srcs",
                                      *(["stage"] if stages is not None else []),
                                      "ion_agree", "formula_agree",
                                      "mz_jitter_ppm_raw", "mz_jitter_ppm_caldj"]),
                pd.DataFrame(columns=["cluster", "src", *_M0_COLS]))
    allm = pd.concat(frames, ignore_index=True).sort_values("_mz_adj").reset_index(drop=True)
    allm["cluster"] = _cluster_mz(allm["_mz_adj"].to_numpy(), tol_ppm)
    if resolution is not None and len(allm) > 1:
        allm["cluster"] = _split_resolved_readings(allm, allm["cluster"].to_numpy(), resolution)

    has_slices = bool((allm["_file"] != allm["src"]).any())
    merged_rows, jitter_rows = [], []
    for cid, g in allm.groupby("cluster"):
        srcs_all = sorted(set(g["src"]))
        g_all = g
        slice_note = None
        if has_slices:
            # a file and its time slices are ONE file: one reading per file, the one from the
            # spectrum where the ion is brightest; the others never add a file or a vote
            g, slice_note = _one_reading_per_file(g)
        # `_r` = the vote's tier (VOTE_TIER where a file carries it: the label
        # stage, the ion count's tie-break and the best-row pick read it), `_rt`
        # = the tier itself (the merged tier and the losers' description)
        _rt = g["tier"].map(lambda t: TIER_RANK.get(str(t), 0))
        _vt = (g[VOTE_TIER].where(g[VOTE_TIER].notna(), g["tier"]) if VOTE_TIER in g.columns
               else g["tier"])
        g = g.assign(_r=_vt.map(lambda t: TIER_RANK.get(str(t), 0)), _rt=_rt,
                     _nf=g["neutral_formula"].map(_s), _ad=g["adduct"].map(_s))
        g["_ion"] = [_ion_key(a, b) for a, b in zip(g["_nf"], g["_ad"])]
        ions, lab = _vote(g, tof=tof, halogen=halogen)
        win_ion, win = ions.iloc[0], lab.iloc[0]
        n_total = int(g["src"].nunique())
        gw = g[(g["_nf"] == win["_nf"]) & (g["_ad"] == win["_ad"])]
        # the winning reading's best per-file row donates tier / score / provenance;
        # src last so an exact tie is settled by name, not by arrival order
        best = gw.sort_values(["_r", "ion_score", "src"], ascending=[False, False, True],
                              kind="mergesort").iloc[0]
        # what the vote had to explain, on the row (a 1-of-10 winner needs a reason)
        notes = []
        others = ions.iloc[1:]
        if len(others) and "best_cls" in others.columns:
            # an ion of a lower evidence class carried by at least as many files
            # as the winner: the evidence decided the ion, not the count
            lower = others[(others.get("regular", 1) == 1) & (others["best_cls"] < int(win_ion["best_cls"]))
                           & (others["n_files"] >= int(win_ion["n_files"]))]
            if len(lower):
                big = lower.sort_values(["n_files", "best_cls"], ascending=False, kind="mergesort").iloc[0]
                big_lab = lab[lab["_ion"] == big["_ion"]].iloc[0]
                notes.append(f"evidence outranks the count: kept {win['_nf']} {win['_ad']} "
                             f"({_class_text(win_ion['best_cls'])} in "
                             f"{int(win_ion['n_files'])} of {n_total} files) over the "
                             f"{int(big['n_files'])}-file {big_lab['_nf']} {big_lab['_ad']} "
                             f"({_class_text(big['best_cls'])})")
        if int(win_ion.get("regular", 1)) and len(others):
            # an ion-only reading carried by MORE files than the regular winner
            # stayed an alternative on purpose (see _vote): say so on the row
            io_more = others[(others.get("regular", 1) == 0) & (others["n_files"] > int(win_ion["n_files"]))]
            if len(io_more):
                top = io_more.iloc[0]
                top_lab = lab[lab["_ion"] == top["_ion"]].iloc[0]
                notes.append(f"regular reading kept over the {int(top['n_files'])}-file "
                             f"{top_lab['_nf']} {top_lab['_ad']} ion-only reading (vote "
                             f"{int(win_ion['n_files'])} of {n_total} files)")
        same = lab[lab["_ion"] == win_ion["_ion"]]
        if len(same) > 1 and int(same["n_files"].max()) > int(win["n_files"]):
            big = same.iloc[1:].sort_values("n_files", ascending=False, kind="mergesort").iloc[0]
            # where a file of this ion left its reagent-N split open, the label stage
            # counted the files Assigned with the split not left open (VOTE_TIER)
            gi = g[g["_ion"] == win_ion["_ion"]]
            how = ("Assigned, nitrogen count not left open, in"
                   if bool((gi["_r"] != gi["_rt"]).any()) else "Assigned in")
            notes.append(f"same ion {win_ion['_ion']} read two ways: kept {win['_nf']} "
                         f"{win['_ad']} ({how} {int(win['n_assigned'])} of its "
                         f"{int(win['n_files'])} files) over the {int(big['n_files'])}-file "
                         f"{big['_nf']} {big['_ad']} ({how} {int(big['n_assigned'])})")
        # the best per-file TIER of the winning ION, whichever label a file read
        # it with (the tier answers "is the ion right?"): the best row's own
        # unless the vote's tier set a file's reagent-N reading back, or a file
        # Assigned the ion under the label the vote did not keep -- then that
        # file's row is the one the tier (and its calibration footing) comes from
        gi_win = g[g["_ion"] == win_ion["_ion"]]
        tier = (TIER_ASSIGNED if int(gi_win["_rt"].max()) >= TIER_RANK[TIER_ASSIGNED] else best["tier"])
        tier_row = best if str(best["tier"]) == str(tier) else (
            gi_win[gi_win["_rt"] == gi_win["_rt"].max()]
            .sort_values(["ion_score", "src"], ascending=[False, True], kind="mergesort").iloc[0])
        mz_raw = g["mz"].to_numpy(); mz_adj = g["_mz_adj"].to_numpy()
        def _spread(a):
            return float((a.max() - a.min()) / a.mean() * 1e6) if len(a) > 1 else 0.0
        forms = set(g["neutral_formula"].dropna())
        srcs = sorted(set(g["src"]))
        rec = dict(
            mz=float(g["mz"].mean()), neutral_formula=best["neutral_formula"],
            adduct=best.get("adduct"),
            tier=tier,
            ion_score=best.get("ion_score"),
            admitted_by=best.get("admitted_by"), occurrence=best.get("occurrence"),
            ion_only_of=best.get("ion_only_of", pd.NA),
            resolvability=best.get("resolvability", pd.NA), sep_hwhm=best.get("sep_hwhm", np.nan),
            ts_disposition=best.get("ts_disposition", pd.NA), ts_cv_norm=best.get("ts_cv_norm", np.nan),
            n_files=n_total, n_files_ion=int(win_ion["n_files"]),
            n_files_winner=int(win["n_files"]),
            # the winning ion's own vote keys (_vote's ion order), for the 'vote' trace-label order
            win_regular=int(win_ion["regular"]), win_vote_class=int(win_ion["best_cls"]),
            win_n_assigned=int(win_ion["n_assigned"]),
            win_best_ion=(float(win_ion["best_ion"]) if pd.notna(win_ion["best_ion"]) else np.nan),
            win_ion=str(win_ion["_ion"]),
            alternatives="; ".join(_describe(r) for _, r in lab.iloc[1:].iterrows()),
            tier_reason=" | ".join(notes) if notes else pd.NA,
            srcs=",".join(srcs))
        if stages is not None:
            # the stage that FIRST held the ion: a cover file anywhere in the
            # cluster makes it a cover row; only an ion seen in residual files
            # alone was found by the residual stage (every reading, a slice's too)
            rec["stage"] = (STAGE_COVER if any(stages.get(x, STAGE_COVER) == STAGE_COVER
                                               for x in srcs_all) else STAGE_RESIDUAL)
        if has_slices:
            # which spectrum's reading stood for a file read in its average and its slices
            rec["slice_readings"] = slice_note or ""
        if "tier_calibration" in g.columns:
            # the tier's footing: where the calibration of the file whose row
            # donated it came from (its own core, the batch's pooled core, none)
            rec["tier_calibration"] = tier_row.get("tier_calibration", pd.NA)
        if "episode" in g.columns:
            # the episode stage's flag, per bin: any file's row of it flagged
            rec["episode"] = bool(g["episode"].map(_EE.truthy).any())
        if "single_spectrum" in allm.columns:
            # THE COVERAGE RULE's single-spectrum flag: any reading's row flagged (a dropped slice
            # reading's too: the unit's class is the batch's, not the reading's)
            gall = allm.loc[allm["cluster"] == cid, "single_spectrum"] if has_slices else g["single_spectrum"]
            rec["single_spectrum"] = bool(gall.map(_EE.truthy).any())
        from peaky.chem.chemistry import ACID_CLUSTER_CHANNELS as _ACID_CH
        _clu = g["_ad"].isin(_ACID_CH)
        if bool(_clu.any()):
            # the acid-cluster side channel (acid_clusters.py): the files that read
            # this ion as an anchor's cluster (the column exists only where some
            # file did; the vote above decided the printed reading, the other
            # reading of the same ion is in `alternatives`)
            rec["n_files_cluster"] = int(g.loc[_clu & (g["_ion"] == win_ion["_ion"]), "src"].nunique())
        rec.update(ion_agree=(len(ions) <= 1),
                   formula_agree=(len(forms) <= 1),
                   mz_jitter_ppm_raw=round(_spread(mz_raw), 3),
                   mz_jitter_ppm_caldj=round(_spread(mz_adj), 3))
        merged_rows.append(rec)
        for _, r in g_all.sort_values("src").iterrows():      # every reading (a dropped slice's too)
            jitter_rows.append(dict(cluster=int(cid), src=r["src"], mz=float(r["mz"]),
                                    neutral_formula=r.get("neutral_formula"),
                                    adduct=r.get("adduct"), tier=r.get("tier"),
                                    ion_score=r.get("ion_score"),
                                    vote_class=(int(r[VOTE_CLASS]) if VOTE_CLASS in r.index
                                                and pd.notna(r[VOTE_CLASS]) else pd.NA)))
    merged = pd.DataFrame(merged_rows).sort_values("mz").reset_index(drop=True)
    jitter = pd.DataFrame(jitter_rows)
    if searched and any(w is not None for w in searched.values()):
        _searched_columns(merged, per_file, searched, tol_ppm)
    return merged, jitter


def _searched_columns(merged: pd.DataFrame, per_file: dict, searched: dict, tol_ppm: float) -> None:
    """`n_files_searched` / `n_files_targeted` on the merged rows (align's `searched`), in place:
    per merged row, the FILES (a slice is its parent's file) that searched its m/z -- a full file
    always, a targeted one where one of its search windows (widened by `tol_ppm`) holds it or where
    it reads the ion (a row its run kept through an isotope link may sit just outside a window) --
    and how many of its reading files were targeted."""
    from peaky.assignment import targeted as _TG
    mz = pd.to_numeric(merged["mz"], errors="coerce").to_numpy(dtype=float)
    readers = [set(str(merged.at[i, "srcs"]).split(",")) if pd.notna(merged.at[i, "srcs"]) else set()
               for i in merged.index]
    by_file: dict = {}
    targeted_srcs = {str(k) for k, w in searched.items() if w is not None}
    for src in sorted({str(k) for k in per_file} | {str(k) for k in searched}, key=str):
        f = _file_of(src, per_file.get(src))
        w = searched.get(src)
        if w is None:
            hit = np.ones(len(mz), dtype=bool)
        else:
            wa = np.asarray(w, dtype=float).reshape(-1, 2)
            wa = _TG.merge_intervals(np.c_[wa[:, 0] * (1 - tol_ppm * 1e-6), wa[:, 1] * (1 + tol_ppm * 1e-6)])
            hit = _TG.in_windows(mz, wa)
        hit = hit | np.asarray([src in r for r in readers], dtype=bool)
        by_file[f] = by_file.get(f, np.zeros(len(mz), dtype=bool)) | hit
    merged["n_files_searched"] = (np.sum(list(by_file.values()), axis=0).astype(int) if by_file
                                  else np.zeros(len(mz), dtype=int))
    merged["n_files_targeted"] = [len(r & targeted_srcs) for r in readers]


#: texts that are no reading (a formula or adduct column holding a missing value as text)
_NO_READING = frozenset({"", "none", "nan", "<na>", "na"})


def _real_reading(v) -> bool:
    """A neutral formula / adduct that is a reading: present, not NaN, not empty, not a missing-value text."""
    try:
        if v is None or pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    return str(v).strip().lower() not in _NO_READING


def _identity_rows(merged: pd.DataFrame) -> dict:
    """{(neutral_formula, adduct): [merged row labels, the PRINCIPAL row first]} over the rows whose
    formula and adduct are both real readings. The principal row is chosen by evidence, not by count:
    a row the known-species lock decided first (mass_only.KNOWN_DECIDED in its tier_reason), then the
    better tier, then more files, then the higher ion_score, then the lower m/z (missing numbers rank
    last); `srcs` and the row's text settle a full tie, so the order does not depend on the row order."""
    if merged is None or not len(merged) or not {"neutral_formula", "adduct"} <= set(merged.columns):
        return {}
    from peaky.assignment.mass_only import KNOWN_DECIDED
    idx = merged.index
    ok = np.array([_real_reading(n) and _real_reading(a)
                   for n, a in zip(merged["neutral_formula"], merged["adduct"])], dtype=bool)
    if not ok.any():
        return {}

    def num(col, fill):
        if col not in merged.columns:
            return pd.Series(fill, index=idx, dtype=float)
        return pd.to_numeric(merged[col], errors="coerce").astype(float).fillna(fill)

    locked = (merged["tier_reason"].map(lambda t: isinstance(t, str) and KNOWN_DECIDED in t)
              if "tier_reason" in merged.columns else pd.Series(False, index=idx)).astype(int)
    trank = (merged["tier"].map(lambda t: TIER_RANK.get(str(t), 0)) if "tier" in merged.columns
             else pd.Series(0, index=idx))
    key = pd.DataFrame({
        "nf": merged["neutral_formula"].astype(object).map(str), "ad": merged["adduct"].astype(object).map(str),
        "lk": -locked, "tr": -trank.astype(int), "nfl": -num("n_files", -np.inf),
        "sc": -num("ion_score", -np.inf), "mz": num("mz", np.inf),
        "src": (merged["srcs"].astype(object).map(str) if "srcs" in merged.columns else ""),
        "txt": [repr(tuple(r)) for r in merged.astype(object).itertuples(index=False)]}, index=idx)[ok]
    key = key.sort_values(["nf", "ad", "lk", "tr", "nfl", "sc", "mz", "src", "txt"], kind="mergesort")
    return {k: list(g.index) for k, g in key.groupby(["nf", "ad"], sort=True)}


#: the duplicate-identity mark (`mark_dup_identities`): the principal row's m/z, the gap to it, the kind
DUP_OF, DUP_GAP, DUP_KIND = "dup_identity_of", "dup_identity_gap_ppm", "dup_identity_kind"
DUP_SAME_LINE, DUP_RESOLVED, DUP_UNKNOWN_WIDTH = "same line", "resolved", "unknown width"


def mark_dup_identities(merged: pd.DataFrame, *, resolution=None, log=print) -> tuple:
    """Mark the final merged rows that carry the same identity (neutral formula AND adduct, both real
    readings) as another row: the merge cuts one ion's readings into two rows when the m/z gap between
    two groups of files is wider than its window, and a batch-level re-read can land on an identity
    another row holds. Nothing is joined or changed: each identity's PRINCIPAL row (`_identity_rows`)
    has the new columns empty, every other row of it gets DUP_OF (the principal row's m/z), DUP_GAP
    (its gap to it, ppm) and DUP_KIND -- 'same line' when the gap is at most the width model's HWHM
    at the principal's m/z, 'resolved' when larger, 'unknown width' without a width model. The columns
    exist only when some identity is duplicated. Returns (merged, summary): summary = {n_identities,
    n_rows (rows of duplicated identities), same_line, resolved, unknown_width (marked rows by kind),
    rows: [{neutral_formula, adduct, mz (principal first), gap_ppm, kind}]}."""
    summ = {"n_identities": 0, "n_rows": 0, "same_line": 0, "resolved": 0, "unknown_width": 0, "rows": []}
    groups = {k: v for k, v in _identity_rows(merged).items() if len(v) > 1}
    if not groups:
        return merged, summ
    from peaky.batch import timeseries as _TSW
    out = merged.copy()
    out[DUP_OF] = np.nan
    out[DUP_GAP] = np.nan
    out[DUP_KIND] = pd.Series(pd.NA, index=out.index, dtype=object)
    tally = {DUP_SAME_LINE: "same_line", DUP_RESOLVED: "resolved", DUP_UNKNOWN_WIDTH: "unknown_width"}
    for (nf, ad), rows in sorted(groups.items()):
        mz0 = float(out.at[rows[0], "mz"])
        hw = np.nan
        if resolution is not None:
            try:
                hw = 0.5 * float(_TSW.observable_fwhm(np.array([mz0]), resolution)[0])
            except Exception:  # noqa: BLE001 -- a width model that cannot be read is no width
                hw = np.nan
        mzs, gaps, kinds = [round(mz0, 6)], [], []
        for i in rows[1:]:
            mz1 = float(out.at[i, "mz"])
            gap = (mz1 - mz0) / mz0 * 1e6
            kind = (DUP_UNKNOWN_WIDTH if not np.isfinite(hw) else
                    DUP_SAME_LINE if abs(mz1 - mz0) <= hw else DUP_RESOLVED)
            out.at[i, DUP_OF] = mz0
            out.at[i, DUP_GAP] = round(gap, 3)
            out.at[i, DUP_KIND] = kind
            summ[tally[kind]] += 1
            mzs.append(round(mz1, 6)); gaps.append(round(gap, 3)); kinds.append(kind)
        summ["rows"].append({"neutral_formula": nf, "adduct": ad, "mz": mzs, "gap_ppm": gaps, "kind": kinds})
        summ["n_identities"] += 1
        summ["n_rows"] += len(rows)
    if log:
        log(f"[merge] {summ['n_identities']} identity(ies) on more than one merged row ({summ['n_rows']} rows: "
            f"{summ['same_line']} same line, {summ['resolved']} resolved, {summ['unknown_width']} unknown width) "
            f"-> marked {DUP_OF} / {DUP_KIND}; nothing joined")
    return out, summ


def _tier_map(merged: pd.DataFrame) -> dict:
    """{(neutral_formula, adduct): tier of the identity's PRINCIPAL merged row} (`_identity_rows`)."""
    if merged is None or not len(merged) or "tier" not in merged.columns:
        return {}
    return {k: merged.at[rows[0], "tier"] for k, rows in _identity_rows(merged).items()}


#: the evidence table's column of the final merged tier of each reading (`final_levels_table`)
MERGED_TIER = "merged_tier"


def final_levels_table(lv_out: pd.DataFrame, tiers_at_levels: dict, merged: pd.DataFrame) -> tuple:
    """tables/evidence_levels.csv as the run writes it, beside the final merged ledger: the level table
    `lv_out` (EV.for_output, as the levels made it, its `tier` -- the pooled per-file tier -- untouched)
    plus MERGED_TIER (next to `tier`), the final tier of the reading's merged row (the principal row where an identity
    has several; empty where no merged row holds the reading). Returns (table, {n_pairs_tier_changed:
    the pairs whose merged tier changed after the levels were computed (`tiers_at_levels`)}).
    The column is in every table (None stays None): empty where the table carries no reading columns;
    a column already there (a re-level of a run made with it) is recomputed where it stands; without a
    `tier` column it goes before the trailing mass-axis columns (levels.axis.LEVEL_COLUMNS, documented as
    the table's last), else last."""
    rec = {"n_pairs_tier_changed": 0}
    if lv_out is None:
        return lv_out, rec
    out = lv_out.copy()
    if MERGED_TIER in out.columns:
        at = out.columns.get_loc(MERGED_TIER)
        out = out.drop(columns=[MERGED_TIER])
    elif "tier" in out.columns:
        at = out.columns.get_loc("tier") + 1        # beside the pooled tier
    else:
        from peaky.assignment.levels import axis as _AXL
        trail = [out.columns.get_loc(c) for c in _AXL.LEVEL_COLUMNS if c in out.columns]
        at = min(trail) if trail else len(out.columns)
    if not {"neutral_formula", "adduct"} <= set(out.columns):
        out.insert(at, MERGED_TIER, pd.Series(pd.NA, index=out.index, dtype=object))
        return out, rec
    final = _tier_map(merged)
    keys = list(zip(out["neutral_formula"].astype(object).map(str), out["adduct"].astype(object).map(str)))
    out.insert(at, MERGED_TIER, pd.Series([final.get(k, pd.NA) for k in keys], index=out.index, dtype=object))
    rec["n_pairs_tier_changed"] = int(sum(1 for k in set(keys) if k in final and k in tiers_at_levels
                                          and str(final[k]) != str(tiers_at_levels[k])))
    return out, rec


def refresh_stamped_tiers(ts: pd.DataFrame, merged: pd.DataFrame, *, stats: dict | None = None) -> int:
    """The stamped series' `tier` (in place) on every merged-analyte stamp (`stamp_source` 'M0'; a
    series without that column is left alone) whose tier is not the tier of the merged ROW it was
    stamped from: a tier changed after the last stamp. A stamp is tied to its row by its reading and,
    where an identity has several rows, by its `ion_mz` (the row's stamp m/z: mz_trace, else mz); a
    stamp no single row claims keeps its tier -- one row's tier is never put on another row's stamps.
    Only the tier label changes. Returns the number of stamped peaks re-tiered; `stats` (a dict) gets
    `n_identities_same_stamp_position`: the identities where two or more rows stamp from one position,
    whose stamps are therefore never refreshed (a late tier change on them stays in the series)."""
    if stats is not None:
        stats["n_identities_same_stamp_position"] = 0
    if (ts is None or not len(ts) or merged is None or not len(merged)
            or not {"neutral_formula", "adduct", "tier", "stamp_source"} <= set(ts.columns)
            or "tier" not in merged.columns):
        return 0
    from peaky.batch import timeseries as _TSR
    rows = _identity_rows(merged)
    if not rows:
        return 0
    smz = pd.to_numeric(merged.get("mz", pd.Series(np.nan, index=merged.index)), errors="coerce").astype(float)
    if "mz_trace" in merged.columns:
        mzt = pd.to_numeric(merged["mz_trace"], errors="coerce").astype(float)
        smz = mzt.where(mzt.notna(), smz)
    cand = {k: [(float(smz.at[i]), merged.at[i, "tier"]) for i in v] for k, v in rows.items()}
    m0 = (ts["stamp_source"].astype(object).eq(_TSR.STAMP_M0) & ts["neutral_formula"].notna()
          & ts["adduct"].notna()).to_numpy()
    if not m0.any():
        return 0
    pos = np.flatnonzero(m0)
    nf = ts["neutral_formula"].to_numpy(dtype=object)[pos]
    ad = ts["adduct"].to_numpy(dtype=object)[pos]
    im = (pd.to_numeric(ts["ion_mz"], errors="coerce").to_numpy(dtype=float)[pos] if "ion_mz" in ts.columns
          else np.full(len(pos), np.nan))
    tier = ts["tier"].to_numpy(dtype=object).copy()
    memo: dict = {}
    same_position: set = set()
    n_changed = 0
    for p, n, a, m in zip(pos, nf, ad, im):
        k = (str(n), str(a))
        c = cand.get(k)
        if not c:
            continue
        mk = (k, m)
        if mk not in memo:
            if len(c) == 1:
                memo[mk] = (True, c[0][1])
            else:
                hit = [t for x, t in c if np.isfinite(m) and np.isfinite(x) and abs(x - m) <= 1e-9 * max(abs(x), 1.0)]
                memo[mk] = (len(hit) == 1, hit[0] if len(hit) == 1 else None)
                if len(hit) > 1:
                    same_position.add(k)
        ok, t = memo[mk]
        if ok and str(tier[p]) != str(t):
            tier[p] = t
            n_changed += 1
    if n_changed:
        ts["tier"] = tier
    if stats is not None:
        stats["n_identities_same_stamp_position"] = len(same_position)
    return n_changed


def merge_union(per_file: dict, **kw):
    """Just the merged union frame from align()."""
    return align(per_file, **kw)[0]


def _theo_ppm(mz, neutral, adduct):
    """Observed-vs-theoretical ppm for an assigned (neutral, adduct) at mz."""
    from peaky.chem import chemistry as C
    try:
        theo = C.ion_mz(str(neutral), str(adduct))
        return (float(mz) - theo) / theo * 1e6
    except Exception:
        return None


def jitter_report(per_file: dict, *, tol_ppm: float = DEFAULT_TOL_PPM):
    """File-to-file JITTER analysis over the per-file M0 frames (the user's goal:
    'investigate the jitter'). For each assignment we compute the observed-vs-
    theoretical ppm, giving each FILE a calibration offset (median ppm); peaks are
    then compared two ways:

      by_formula : keyed on (neutral_formula, adduct) — the same assignment seen
                   in >=2 files. `mz_jitter_raw` = ppm spread of the raw masses;
                   `mz_jitter_resid` = spread AFTER removing each file's offset
                   (the genuine peak-position noise vs mere calibration drift).
      by_mz      : keyed on offset-corrected m/z clusters — exposes FORMULA
                   DISAGREEMENTS (same peak, different formula across files).

    Returns dict: {offsets, by_formula (DataFrame), by_mz (DataFrame), summary}.
    """
    # per-file offset = median observed-vs-theoretical ppm of its assignments
    offsets, rows = {}, []
    for src, df in per_file.items():
        if df is None or not len(df):
            offsets[src] = None
            continue
        d = df.dropna(subset=["mz", "neutral_formula", "adduct"]).copy()
        d["ppm"] = [_theo_ppm(m, n, a) for m, n, a in
                    zip(d["mz"], d["neutral_formula"], d["adduct"])]
        d = d.dropna(subset=["ppm"])
        offsets[src] = float(d["ppm"].median()) if len(d) else None
        d["src"] = src
        rows.append(d)
    if not rows:
        return {"offsets": offsets, "by_formula": pd.DataFrame(),
                "by_mz": pd.DataFrame(), "summary": {}}
    allm = pd.concat(rows, ignore_index=True)

    # --- by_formula: same (neutral, adduct) across files ---
    frows = []
    for (nf, ad), g in allm.groupby(["neutral_formula", "adduct"]):
        if g["src"].nunique() < 2:
            continue
        ppm = g["ppm"].to_numpy()
        resid = np.array([p - (offsets[s] or 0.0) for p, s in zip(g["ppm"], g["src"])])
        frows.append(dict(
            neutral_formula=nf, adduct=ad, n_files=int(g["src"].nunique()),
            mz=float(g["mz"].mean()),
            mz_jitter_raw=round(float(ppm.max() - ppm.min()), 3),
            mz_jitter_resid=round(float(resid.max() - resid.min()), 3),
            tiers=",".join(sorted(set(map(str, g["tier"])))),
            tier_stable=(g["tier"].nunique() == 1),
            ion_score_min=round(float(g["ion_score"].min()), 3) if "ion_score" in g else None,
            ion_score_max=round(float(g["ion_score"].max()), 3) if "ion_score" in g else None))
    by_formula = (pd.DataFrame(frows).sort_values("mz_jitter_resid", ascending=False)
                  .reset_index(drop=True)) if frows else pd.DataFrame()

    # --- by_mz: offset-corrected m/z clusters -> formula disagreements ---
    allm["_mz_adj"] = [m * (1 - (offsets[s] or 0.0) / 1e6)
                       for m, s in zip(allm["mz"], allm["src"])]
    a = allm.sort_values("_mz_adj").reset_index(drop=True)
    a["cluster"] = _cluster_mz(a["_mz_adj"].to_numpy(), tol_ppm)
    mrows = []
    for cid, g in a.groupby("cluster"):
        forms = sorted(set(g["neutral_formula"].dropna()))
        if g["src"].nunique() < 2:
            continue
        mrows.append(dict(mz=float(g["mz"].mean()), n_files=int(g["src"].nunique()),
                          n_formulas=len(forms), formulas="; ".join(forms),
                          disagree=(len(forms) > 1)))
    by_mz = pd.DataFrame(mrows)

    shared = len(by_formula)
    disagree = int(by_mz["disagree"].sum()) if len(by_mz) else 0
    jr = by_formula["mz_jitter_raw"] if shared else pd.Series(dtype=float)
    jres = by_formula["mz_jitter_resid"] if shared else pd.Series(dtype=float)
    summary = {
        "offsets_ppm": {k: (round(v, 3) if v is not None else None) for k, v in offsets.items()},
        "offset_spread_ppm": round(float(max(v for v in offsets.values() if v is not None)
                                         - min(v for v in offsets.values() if v is not None)), 3)
        if any(v is not None for v in offsets.values()) else None,
        "shared_assignments": shared,
        "tier_unstable": int((~by_formula["tier_stable"]).sum()) if shared else 0,
        "formula_disagreements": disagree,
        "mz_jitter_raw_median": round(float(jr.median()), 3) if shared else None,
        "mz_jitter_raw_p95": round(float(jr.quantile(0.95)), 3) if shared else None,
        "mz_jitter_resid_median": round(float(jres.median()), 3) if shared else None,
        "mz_jitter_resid_p95": round(float(jres.quantile(0.95)), 3) if shared else None,
    }
    return {"offsets": offsets, "by_formula": by_formula, "by_mz": by_mz,
            "summary": summary}


#: the per-file stats keys `ledger.stats` computes: recounted on a ledger the batch rewrote
_ROLE_STATS = ("n_peaks", "by_role", "signal_by_role", "count_frac_by_role", "n_synthetic", "by_confidence",
               "by_tier")


def _recount_roles(st: dict, ledger: pd.DataFrame, gate: dict | None = None, *,
                   signature: dict | None = None) -> dict:
    """A file's stats (its batch_summary['per_file'] entry) after the batch rewrote
    its ledger: the role / signal / confidence / tier counts, `n_M0` and the
    resolvability class counts recounted from the rewritten ledger (`ledger.stats`,
    the M0 rows' `resolvability`), what the isotopologue rewrite did under
    `isotopologue_gate` and what the element-signature release did under
    `element_signature_gate`. Everything else stays the file's own run's record."""
    from peaky.assignment import ledger as L
    new = L.stats(ledger)
    for k in _ROLE_STATS:
        if k in new:
            st[k] = new[k]
    st["n_M0"] = int((ledger["role"] == L.ROLE_M0).sum()) if "role" in ledger.columns else st.get("n_M0")
    if "resolvability" in ledger.columns and "role" in ledger.columns and st.get("resolvability") is not None:
        # the class counts of the M0 rows (resolvability.stamp_resolvability), recounted
        cls = ledger.loc[ledger["role"] == L.ROLE_M0, "resolvability"].dropna()
        st["resolvability"] = {str(k): int(v) for k, v in cls.value_counts().to_dict().items()}
    if gate:
        st["isotopologue_gate"] = dict(gate)
    if signature:
        st["element_signature_gate"] = dict(signature)
    return st


def _m0(ledger: pd.DataFrame) -> pd.DataFrame:
    """Extract the M0 (assigned-compound) rows in the _M0_COLS schema, plus the
    vote's private `VOTE_TIER` where the ledger carries tier and tier_reason."""
    role = ledger["role"] if "role" in ledger.columns else None
    m = ledger[role == "M0"] if role is not None else ledger
    cols = [c for c in (*_M0_COLS, *_MERGE_AUX_COLS) if c in m.columns]
    out = m[cols].copy()
    if {"tier", "tier_reason"} <= set(m.columns):
        from peaky.assignment import tiers as _TI
        out[VOTE_TIER] = [TIER_CANDIDATE if _TI.split_open(why) and _s(t) == TIER_ASSIGNED else t
                          for t, why in zip(m["tier"], m["tier_reason"])]
    return out


# provenance prefixes whose neutral identity is established independently of the
# [M+NH4]+ channel (curated reference lists, pass-0 known species, cross-channel
# certified neutrals) -- the amine gate keeps their ammonium adducts regardless of
# the NH4-vs-parent tracking test. The merged ledger drops `method`, so the set is
# gathered here from the full per-file ledgers.
_PROTECTED_METHODS = ("reflist-rescue", "known:", "certified:")


def _neutrals_by_method(ledger: pd.DataFrame, prefixes: tuple) -> set:
    if not {"method", "neutral_formula"} <= set(ledger.columns):
        return set()
    meth = ledger["method"].astype(str)
    keep = meth.str.startswith(prefixes)
    return set(ledger.loc[keep, "neutral_formula"].dropna().astype(str)) - {"nan", ""}


def _protected_neutrals(ledger: pd.DataFrame) -> set:
    """Neutrals the amine gate must not re-read (see _PROTECTED_METHODS)."""
    return _neutrals_by_method(ledger, _PROTECTED_METHODS)


# ---------------------------------------------------------------------------
# known species, decided once per batch by pooled evidence
# ---------------------------------------------------------------------------
# what pass 0 writes into a `known:` commit's commentary: "... = <label>, ppm
# <x>, ion score <y>; ...; corroborated by <route>"
_KNOWN_LABEL_RE = re.compile(r"=\s*(.+?),\s*ppm\s")
_KNOWN_ROUTE_RE = re.compile(r"corroborated (?:by|across) (.+?)(?:;|$)")
#: the route of a family whose own rule is exact mass alone (the perfluoroacids,
#: the nitroaromatics, the C0 atmospheric acids, reactive iodine ...): such a
#: commit carries no evidence the batch can pool beyond the count of files it
#: fitted in, so it never overrides the vote (see lock_known_species)
MASS_ONLY_ROUTE = "exact mass, on-cal (the family's own rule)"
#: the recorded satellite labels that corroborate an element of the NEUTRAL
#: (tiers._DIAG_ISO, per element): a `[M+Br]-` reading's 81Br line is the
#: reagent's twin, evidence of the adduct, not of the neutral -- it counts only
#: when the neutral itself carries bromine
_DIAG_TAGS = {"Br": ("81Br",), "Cl": ("37Cl",), "S": ("34S",), "Si": ("29Si", "30Si")}
#: label parts that name a line of the ENVELOPE as a whole rather than one
#: isotope: pass 0 records them on a multi-halogen species whose commit landed
#: on one member of the pattern (an `M0` two Da below a chlorinated paraffin's
#: committed 37Cl line, an `M+6` three lines up). They are the envelope's own
#: lines and count; a carbon-only tag (13C, 13C2) never does.
_ENVELOPE_PART = re.compile(r"^M(?:0|\+\d+)$")


def _own_satellites(neutral: str, isotopologues, kid_labels=()) -> list[str]:
    """The recorded lines of the neutral's own isotope envelope -- one per
    distinct peak: the row's `isotopologues` entries (each names its peak) and
    the iso_child rows pointing at the row (`kid_labels`: (peak_id, label)
    pairs, or bare labels), a peak recorded in both places -- or under two
    labels, a 37Cl2 and an 81Br+37Cl the instrument does not separate --
    counted once. A line counts when its label carries a diagnostic isotope of
    an element the neutral contains (`_DIAG_TAGS`) or names an envelope line
    outright (`_ENVELOPE_PART`: M0, M+6 -- pass 0 records those on a
    multi-halogen species whose commit sits on one member of the pattern). A
    `[M+Br]-` reading's bare 81Br line is the reagent's twin -- evidence of the
    adduct, not of the neutral -- and is left out unless the neutral itself
    carries bromine; a 13C line never counts."""
    seen: dict = {}
    try:
        entries = (json.loads(isotopologues) if isinstance(isotopologues, str)
                   else (isotopologues or []))
    except (TypeError, ValueError):
        entries = []
    for d in entries:
        if isinstance(d, dict):
            seen.setdefault(str(d.get("peak_id")) if d.get("peak_id") is not None else f"#{len(seen)}",
                            str(d.get("label", "")))
    for k in kid_labels:
        pid, lab = (k if isinstance(k, tuple) else (None, k))
        if lab is None or str(lab) in ("nan", "<NA>", ""):
            continue
        key = str(pid) if pid is not None and str(pid) not in ("nan", "<NA>", "") else f"#{len(seen)}"
        seen.setdefault(key, str(lab))
    from peaky.chem import chemistry as _C
    counts = _C.parse_formula(str(neutral or ""))
    tags = [t for el, ts in _DIAG_TAGS.items() if counts.get(el, 0) > 0 for t in ts]

    def _counts(lab: str) -> bool:
        # a label is one line; its '+'-joined parts name what the line carries.
        # It counts when any part is an envelope line (M0, M+6) or an isotope of
        # a diagnostic element the neutral contains; 13C / 15N / 18O parts and
        # the reagent's own twin on a halogen-free neutral do not.
        if _ENVELOPE_PART.match(lab.strip()):
            return True
        return any(_ENVELOPE_PART.match(part.strip()) or any(t in part for t in tags)
                   for part in lab.split("+"))

    return [lab for lab in seen.values() if _counts(lab)]


#: the label of a row's own 13C line (one line; a '13C+34S' line is the 34S line's)
_C13_LABEL = "13C"


def _own_c13(isotopologues, kid_labels=()) -> int:
    """1 when the row records its own 13C line -- an `isotopologues` entry or an
    iso_child labelled exactly '13C' -- else 0. It counts toward the known
    species' two lines (`lock_known_species`): the carbon count is the
    composition's own, a line no mass fit forges."""
    try:
        entries = (json.loads(isotopologues) if isinstance(isotopologues, str)
                   else (isotopologues or []))
    except (TypeError, ValueError):
        entries = []
    labs = [str(d.get("label", "")) for d in entries if isinstance(d, dict)]
    labs += [str(k[1] if isinstance(k, tuple) else k) for k in kid_labels]
    return int(any(lab.strip() == _C13_LABEL for lab in labs))


def _known_route(commentary: str, neutral: str, isotopologues, *, n_channels: int = 0,
                 kid_labels=()) -> str | None:
    """The evidence a `known:` commit rests on, read off its own row: a second
    ion channel of the neutral in the same ledger (`n_channels`, counted by the
    caller), else the recorded satellites of an element the neutral contains
    (`_own_satellites`: a chlorinated paraffin's 37Cl envelope, an iodine
    bromide's 81Br2 -- pass 0 records the lines it locked on, and the recovery
    path does too), else the commentary's own "corroborated by/across <route>",
    else None: the family's rule was exact mass."""
    if n_channels >= 2:
        return f"{n_channels} ion channels"
    hit = _own_satellites(neutral, isotopologues, kid_labels)
    if hit:
        from peaky.chem import chemistry as _C
        counts = _C.parse_formula(str(neutral or ""))
        tags = [t for el, ts in _DIAG_TAGS.items() if counts.get(el, 0) > 0 for t in ts]
        seen = sorted({t for t in tags if any(t in lab for lab in hit)})
        return f"a confirmed {'/'.join(seen)} envelope ({len(hit)} satellite{'s' if len(hit) != 1 else ''})"
    m = _KNOWN_ROUTE_RE.search(commentary or "")
    if m:
        return m.group(1).strip()
    return None


def known_evidence(ledger: pd.DataFrame, *, src=None) -> list[dict]:
    """One record per known-species reading this file anchored on-cal, for the
    batch to pool (`lock_known_species`): the committed `known:` M0 rows
    (verdict `confirmed`; `why` = the route read off the row (`_known_route`):
    the ion channels or the diagnostic envelope the commentary names, else the
    recorded satellites of an element the neutral contains, else exact mass --
    the family's own rule) and the `known_lead` records pass 0 left on
    the claims it refused (verdict `deferred` = this file could not test it,
    `refuted` = it tested it and it failed; ledger.py). `src` tags the file.
    Record: src, neutral, adduct, mz, family, label, verdict, why, summary (the
    reason without this file's numbers -- what the merged row counts files by),
    n_channels (the neutral's ion channels in that ledger), n_satellites (its
    recorded own-element diagnostic lines), n_c13 (1 when its own 13C line is
    recorded, `_own_c13`), ion_score, tier, admitted_by, occurrence (the last
    three None on a lead)."""
    out: list[dict] = []
    if ledger is None or not len(ledger) \
            or not {"neutral_formula", "adduct", "mz"} <= set(ledger.columns):
        return out

    def _num(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return None if np.isnan(f) else f

    def _col(i, name):
        return _s(ledger.at[i, name]) if name in ledger.columns else ""

    if "method" in ledger.columns:
        meth = ledger["method"].map(_s)
        role = ledger["role"].map(_s) if "role" in ledger.columns \
            else pd.Series("M0", index=ledger.index)
        m0 = ledger[role == "M0"]
        # the neutral's ion channels in THIS ledger (the tier engine's own
        # cross-channel count) and the satellites attached to the row
        chan = m0.groupby(m0["neutral_formula"].map(_s))["adduct"].nunique() if len(m0) else pd.Series(dtype=int)
        kids: dict = {}
        if {"parent_peak_id", "iso_label", "peak_id"} <= set(ledger.columns):
            for pid, own, lab_ in zip(ledger.loc[role == "iso_child", "parent_peak_id"],
                                      ledger.loc[role == "iso_child", "peak_id"],
                                      ledger.loc[role == "iso_child", "iso_label"]):
                kids.setdefault(pid, []).append((own, lab_))
        for i in ledger.index[(role == "M0") & meth.str.startswith("known:")]:
            com = _col(i, "commentary")
            lab = _KNOWN_LABEL_RE.search(com)
            nf = _s(ledger.at[i, "neutral_formula"])
            n_ch = int(chan.get(nf, 0))
            kid_labels = kids.get(ledger.at[i, "peak_id"], ()) if "peak_id" in ledger.columns else ()
            iso_cell = ledger.at[i, "isotopologues"] if "isotopologues" in ledger.columns else None
            route = _known_route(com, nf, iso_cell, n_channels=n_ch, kid_labels=kid_labels)
            why = ("corroborated by " + route) if route else MASS_ONLY_ROUTE
            out.append(dict(
                src=src, neutral=nf,
                adduct=_s(ledger.at[i, "adduct"]), mz=float(ledger.at[i, "mz"]),
                family=meth[i][len("known:"):],
                label=lab.group(1).strip() if lab else "",
                verdict="confirmed", why=why, summary=why,
                n_channels=n_ch, n_satellites=len(_own_satellites(nf, iso_cell, kid_labels)),
                n_c13=_own_c13(iso_cell, kid_labels),
                ion_score=_num(ledger.at[i, "ion_score"]) if "ion_score" in ledger.columns else None,
                tier=_col(i, "tier") or None,
                admitted_by=_col(i, "admitted_by") or None,
                occurrence=_num(ledger.at[i, "occurrence"]) if "occurrence" in ledger.columns else None))
    if "known_lead" in ledger.columns:
        for i in ledger.index[ledger["known_lead"].notna()]:
            try:
                d = json.loads(_s(ledger.at[i, "known_lead"]))
            except (TypeError, ValueError):
                continue
            if not isinstance(d, dict) or not d.get("formula"):
                continue
            out.append(dict(
                src=src, neutral=str(d["formula"]), adduct=_s(d.get("adduct")),
                mz=float(d["mz"]) if d.get("mz") is not None else float(ledger.at[i, "mz"]),
                family=_s(d.get("family")), label=_s(d.get("label")),
                verdict=_s(d.get("verdict")) or "deferred", why=_s(d.get("why")),
                summary=_s(d.get("summary")) or _s(d.get("why")),
                n_channels=int(d.get("channels") or 0), n_satellites=0, n_c13=0,
                ion_score=_num(d.get("ion_score")), tier=None, admitted_by=None,
                occurrence=None))
    return out


def _pool_summary(conf: list, dfr: list, ref: list) -> str:
    """'confirmed in 2 files (...); could not test it in 3 files (...);
    refuted in 1 file (...)' -- each group's distinct reasons (a record's
    `summary`, the reason without that file's numbers, else its `why`), with
    the file count of each reason when there are several."""
    def _n(rows):
        return len({r["src"] for r in rows})

    def _whys(rows):
        order: list = []
        files: dict = {}
        for r in rows:
            w = str(r.get("summary") or r.get("why") or "").strip()
            if not w:
                continue
            if w not in files:
                order.append(w)
                files[w] = set()
            files[w].add(r["src"])
        if len(order) <= 1:
            return " / ".join(order)
        return " / ".join(f"{w} [{len(files[w])} file{'s' if len(files[w]) != 1 else ''}]" for w in order)

    parts = []
    for rows, verb in ((conf, "confirmed in"), (dfr, "could not test it in"), (ref, "refuted in")):
        if rows:
            n = _n(rows)
            parts.append(f"{verb} {n} file{'s' if n != 1 else ''} ({_whys(rows)})")
    return "; ".join(parts)


def _universe_summary() -> dict:
    """batch_summary["universe"] (the resolved universe's record, or null with none installed) and
    ["level_options"]."""
    from peaky.assignment.levels import naming as NM
    from peaky.assignment.levels import universe as UV
    try:
        uv = UV.configured(())        # the record only: no member is read
    except FileNotFoundError:
        uv = None
    return {"universe": dict(uv.record(), how=getattr(uv, "how", "")) if uv is not None else None,
            "level_options": NM.options(UV.options_in_force())}


def _batch_curated(context, reflists_active, cfg) -> frozenset:
    """The batch's curated exempt set (episode_evidence.curated_exempt): the run's --list-roles parts, and the
    universe roles in force (--universe-roles) deciding which active lists act -- the same roles assign.run reads
    per file."""
    from peaky.assignment import reflists as RL
    from peaky.batch import episode_evidence as _EE
    return _EE.curated_exempt(context, reflists_active, roles=RL_list_roles(cfg), universe_roles=RL.roles_in_force())


def _lock_known(merged, known_pool, cfg, *, tol_ppm, log=print) -> dict:
    """The batch's known-species lock (lock_known_species), run only while the registry commits (--list-roles
    none: pass 0 did not run, nothing to lock)."""
    if not RL_list_roles(cfg).registry_commit:
        return {"skipped": "list_roles registry_commit off"}
    return lock_known_species(merged, known_pool, tol_ppm=tol_ppm, log=log)


def _list_roles_record(reflists_active, cfg) -> dict:
    """batch_summary["list_roles"]: the switch's record, which active lists acted under the universe roles in
    force, and those roles (so an offline re-judge, curated_exempt_from_summary, reads the run's own)."""
    from peaky.assignment import reflists as RL
    lr, uroles = RL_list_roles(cfg), RL.roles_in_force()
    return dict(lr.record(), acting=RL.acting(reflists_active, uroles, lr.honour_never)[1],
                universe_roles=uroles.as_record())


def RL_list_roles(cfg):
    """cfg.list_roles (reflists.list_roles_of: ROLES_ON for a cfg without it)."""
    from peaky.assignment import reflists as RL
    return RL.list_roles_of(cfg)


def lock_known_species(merged: pd.DataFrame, pool: list, *, tol_ppm: float = DEFAULT_TOL_PPM,
                       mz_floor_da: float = 1.5e-3, log=print) -> dict:
    """Decide every known-species ion ONCE for the batch, by the evidence the
    files pooled (`known_evidence`), on the merged ledger after the vote.

    The pass-0 lock is per file: it commits a species where THAT file shows the
    corroboration its family demands (>= 2 ion channels, or a diagnostic
    29Si/30Si / 34S / 37Cl / 81Br twin; exact mass alone for the monoisotopic
    families) and refuses it elsewhere. On a batch the twin clears the picker's
    floor in one file of ten, so the D7 cyclosiloxane urea adduct was known in
    one file and grid-fit as an O14 formula -- Candidate, flagged implausible
    by the engine itself -- in the nine others. The vote used to carry a
    "curated exemption" for that (a list identity Assigned somewhere ranked
    first); this replaces the exemption with the evidence:

      * a species CONFIRMED in at least one file and REFUTED in none takes its
        merged cluster whatever the file count -- the files that could not test
        it (`deferred`: a single channel, no twin the file could have shown) do
        not vote against it, because silence is not evidence;
      * a species some file could test and found wanting (`refuted`: the twin
        predicted above the floor and absent; an own-twin ratio or the Si M+1
        check failed) is left to the vote, and the row records the conflict --
        sulfolane, 34S-confirmed in one file, against fluorenone [M+H]+ in nine
        bright files that show no 34S, stays fluorenone, by evidence now; and
        where the vote's own winner IS the conflicted species and it was refuted
        in more files than it was confirmed in, the merged tier is capped at
        Candidate (the one file's Assigned cannot stand for the batch);
      * a lead never confirmed anywhere is noted on the row, not locked;
      * a species whose family's rule is exact mass alone (MASS_ONLY_ROUTE: no
        diagnostic twin, no second channel demanded) carries nothing to pool
        beyond the count of files it fitted in, so it never overrides the vote:
        a PFCA `[M-H]-` on-cal in two files of a ~4k TOF cannot displace an
        11-file, 81Br-corroborated CHOS `[M+Br]-` reading 6 ppm away; the row
        notes it, the vote stands;
      * TWO independent lines of evidence beyond the exact mass, in some
        confirming file, are a second ion channel or two of the neutral's own
        lines -- its diagnostic satellites and its own 13C line (`n_channels
        >= 2 or n_satellites + n_c13 >= 2`). A species that LOCKS over the
        vote's reading takes the confirmed files' best tier only with two
        lines, whatever its family; with fewer it is locked at Candidate (an
        exact-mass-only species never locks, above). Where the vote already
        reads the species, the cap applies to a species whose pass-0 rule
        demands corroboration (directors.known_demands_corroboration: the
        organophosphates, the organo(thio)phosphates, the indoor organosulfur,
        the cyclosiloxanes, the chlorinated paraffins, the silanediols -- their
        Si M+1 gate --, H2SO4 and MSA): one line in every confirming file is
        capped at Candidate (the D7 cyclosiloxane: two files, one channel, the
        29Si line alone, the 30Si line never testable at that intensity --
        J12), and so is exact mass alone in every one. The cap is MONOTONE: a
        pool with more confirming lines never ranks below one with fewer (a
        pure exact-mass H2SO4 pool had escaped it while one with a 34S line in
        a file was capped). A species whose family's rule is exact mass (the
        PFCAs, the nitroaromatics, the C0 acids, reactive iodine) is never
        capped where the vote reads it, at any line count.

    The merged row a pooled reading belongs to is found by MEMBERSHIP -- the
    row whose own reading or whose `alternatives` lists it (the vote names
    every losing reading as "NF AD xN ...") -- and only for a reading no file
    committed by the m/z window: a minority reading's own m/z sits outside the
    merge window of a cluster whose mean the majority ion pulls 6-8 ppm away,
    which is exactly where a lock matters.

    A locked row takes the known reading (neutral, adduct, the confirmed files'
    best tier / score / admission provenance), moves the vote's winner to the
    head of `alternatives`, and says in `tier_reason` what the evidence was and
    what it overrode. A row already reading the species gains the note only.
    Mutates `merged` in place; returns counts (pooled, locked, confirmed_kept,
    conflict, lead_only, no_cluster) for `batch_summary["merge_gates"]`."""
    from peaky.assignment.cleanup import _note
    from peaky.assignment.mass_only import KNOWN_DECIDED
    from peaky.assignment.passes.directors import known_demands_corroboration
    counts = {k: 0 for k in ("pooled", "locked", "confirmed_kept", "conflict",
                             "lead_only", "mass_only_outvoted", "no_cluster")}
    if not pool or merged is None or not len(merged) or "mz" not in merged.columns:
        return counts
    if "tier_reason" not in merged.columns:
        merged["tier_reason"] = pd.NA
    if "alternatives" not in merged.columns:
        merged["alternatives"] = ""
    mz = pd.to_numeric(merged["mz"], errors="coerce").to_numpy(dtype=float)
    pos = {i: k for k, i in enumerate(merged.index)}
    members: dict = {}                     # (neutral, adduct) -> merged rows holding it
    for i in merged.index:
        keys = {(_s(merged.at[i, "neutral_formula"]), _s(merged.at[i, "adduct"]))}
        for entry in _s(merged.at[i, "alternatives"]).split("; "):
            parts = entry.split(" ")
            if len(parts) >= 3 and parts[2].startswith("x"):
                keys.add((parts[0], parts[1]))
        for k in keys:
            members.setdefault(k, []).append(i)
    groups: dict = {}
    for rec in pool:
        groups.setdefault((str(rec["neutral"]), str(rec["adduct"])), []).append(rec)
    for (nf, ad), recs in sorted(groups.items()):
        counts["pooled"] += 1
        conf = [r for r in recs if r["verdict"] == "confirmed"]
        dfr = [r for r in recs if r["verdict"] == "deferred"]
        ref = [r for r in recs if r["verdict"] == "refuted"]
        mz0 = float(np.median([float(r["mz"]) for r in recs]))
        d = np.abs(mz - mz0)
        held = [j for j in members.get((nf, ad), ()) if np.isfinite(d[pos[j]])]
        if held:
            i = min(held, key=lambda j: d[pos[j]])
        else:
            cand = np.flatnonzero(np.isfinite(d) & (d <= max(mz0 * tol_ppm * 1e-6, mz_floor_da)))
            if not len(cand):
                counts["no_cluster"] += 1
                continue
            i = merged.index[cand[np.argmin(d[cand])]]
        label = next((str(r["label"]) for r in conf + dfr + ref if r.get("label")), "") or nf
        same = _s(merged.at[i, "neutral_formula"]) == nf and _s(merged.at[i, "adduct"]) == ad
        n_c = len({r["src"] for r in conf})
        mass_only = bool(conf) and all((r.get("summary") or r.get("why")) == MASS_ONLY_ROUTE for r in conf)
        # the cap's domain is the species' own rule (monotone: the lines it counts
        # are a second channel, the neutral's diagnostic satellites and its 13C)
        demands = known_demands_corroboration(
            next((str(r.get("family")) for r in recs if r.get("family")), ""), nf)
        lines = max((2 if int(r.get("n_channels") or 0) >= 2
                     else int(r.get("n_satellites") or 0) + int(r.get("n_c13") or 0) for r in conf), default=0)
        two_lines = lines >= 2
        # the cap's note names what it counted: a diagnostic satellite, the
        # row's own 13C line where no confirming file recorded a satellite, or
        # no line at all (exact mass, or a corroboration the rows did not record)
        if lines >= 1:
            one_line = ("one satellite line" if any(int(r.get("n_satellites") or 0) for r in conf)
                        else "its own 13C line alone")
            weak_note = (f"; capped Candidate (one ion channel and {one_line} in every "
                         "confirming file: two independent lines are needed for Assigned)")
        else:
            weak_note = ("; capped Candidate ("
                         + ("exact mass alone in every confirming file" if mass_only else
                            "no second ion channel or own isotope line recorded in any confirming file")
                         + (": the species' rule demands corroboration, and two independent lines are "
                            "needed for Assigned)" if demands else
                            ": two independent lines are needed to override the vote)"))
        # every confirming file holds the reading at Candidate (its own tier rules:
        # the lock score floor, the counting-detector floor) -- say so on the row
        cand_note = ("; Candidate: no confirming file holds it at Assigned (see the "
                     "per-file tier reasons)"
                     if conf and all(str(r.get("tier")) != TIER_ASSIGNED for r in conf) else "")
        old_nf, old_ad = _s(merged.at[i, "neutral_formula"]), _s(merged.at[i, "adduct"])
        old_n = (int(merged.at[i, "n_files_winner"])
                 if "n_files_winner" in merged.columns and pd.notna(merged.at[i, "n_files_winner"])
                 else 0)
        # the note's opening words are what the TOF mass-only flag reads as
        # "the batch decided this known species" (an exempt row)
        head = (f"{KNOWN_DECIDED}: {label} ({nf} {ad}) -- "
                f"{_pool_summary(conf, dfr, ref)}")
        if conf and not ref:
            if same:
                capped = (demands and not two_lines and "tier" in merged.columns
                          and _s(merged.at[i, "tier"]) == TIER_ASSIGNED)
                if capped:
                    merged.at[i, "tier"] = TIER_CANDIDATE
                _note(merged, i, head + (weak_note if capped else "")
                      + (cand_note if not capped and "tier" in merged.columns
                         and _s(merged.at[i, "tier"]) == TIER_CANDIDATE else ""))
                counts["confirmed_kept"] += 1
                continue
            if mass_only:
                _note(merged, i, f"mass-only known species {label} ({nf} {ad}) anchored on-cal in "
                                 f"{n_c} file{'s' if n_c != 1 else ''}; the vote's {old_n}-file {old_nf} "
                                 f"{old_ad} reading stands (exact mass alone cannot overrule a reading "
                                 "carried by more files)")
                counts["mass_only_outvoted"] += 1
                continue
            best = max(conf, key=lambda r: (TIER_RANK.get(str(r.get("tier")), 0),
                                            r.get("ion_score") or 0.0))
            old_sc = merged.at[i, "ion_score"] if "ion_score" in merged.columns else np.nan
            old = (f"{old_nf} {old_ad} x{old_n} {_s(merged.at[i, 'tier'])}"
                   + ("" if pd.isna(old_sc) else f" {float(old_sc):.2f}"))
            keep = [x for x in _s(merged.at[i, "alternatives"]).split("; ")
                    if x and not x.startswith(f"{nf} {ad} x")]
            srcs = set(_s(merged.at[i, "srcs"]).split(",")) if "srcs" in merged.columns else set()
            n_in = max(1, len({r["src"] for r in conf} & srcs) if srcs else n_c)
            n_total = (int(merged.at[i, "n_files"])
                       if "n_files" in merged.columns and pd.notna(merged.at[i, "n_files"])
                       else max(n_in, old_n))
            merged.at[i, "neutral_formula"] = nf
            merged.at[i, "adduct"] = ad
            # overriding the vote takes two lines whatever the species' family: a
            # species outside the cap's domain (exact mass is its rule) that
            # displaces the majority reading on one line is the KNOWN-LOCK-DECOY
            merged.at[i, "tier"] = (best.get("tier") or TIER_ASSIGNED) if two_lines else TIER_CANDIDATE
            if "ion_score" in merged.columns:
                scores = [r["ion_score"] for r in conf if r.get("ion_score") is not None]
                merged.at[i, "ion_score"] = max(scores) if scores else np.nan
            for col in ("admitted_by", "occurrence"):
                if col in merged.columns:
                    merged.at[i, col] = best.get(col) if best.get(col) is not None else pd.NA
            if "ion_only_of" in merged.columns:
                merged.at[i, "ion_only_of"] = pd.NA
            for col in ("n_files_winner", "n_files_ion"):
                if col in merged.columns:
                    merged.at[i, col] = n_in
            merged.at[i, "alternatives"] = "; ".join([old] + keep)
            _note(merged, i, f"{head}; kept over the {old_n}-file {old_nf} {old_ad} reading "
                             f"(vote {n_in} of {n_total} files)"
                             + ((cand_note if _s(merged.at[i, "tier"]) == TIER_CANDIDATE else "")
                                if two_lines else weak_note))
            counts["locked"] += 1
        elif conf and ref:
            n_r = len({r["src"] for r in ref})
            capped = (same and n_r > n_c and "tier" in merged.columns
                      and _s(merged.at[i, "tier"]) == TIER_ASSIGNED)
            if capped:
                merged.at[i, "tier"] = TIER_CANDIDATE
            _note(merged, i, f"known species {label} ({nf} {ad}) confirmed in {n_c} "
                             f"file{'s' if n_c != 1 else ''} but refuted in {n_r} "
                             f"({_pool_summary([], [], ref).split(' (', 1)[1][:-1]}); left to the vote"
                             + ("; capped Candidate (refuted in more files than confirmed)" if capped else ""))
            counts["conflict"] += 1
        elif dfr and not same:
            n_d = len({r["src"] for r in dfr})
            _note(merged, i, f"known-species lead: {label} ({nf} {ad}) anchored on-cal in {n_d} "
                             f"file{'s' if n_d != 1 else ''} but never corroborated "
                             f"({_pool_summary([], dfr, []).split(' (', 1)[1][:-1]}); not locked")
            counts["lead_only"] += 1
    log(f"[known] pooled {counts['pooled']} known-species ion(s): {counts['locked']} locked over the "
        f"vote, {counts['confirmed_kept']} confirmed where the vote already stood, "
        f"{counts['conflict']} in conflict (left to the vote), {counts['lead_only']} lead(s) only, "
        f"{counts['mass_only_outvoted']} mass-only species outvoted, "
        f"{counts['no_cluster']} without a merged row")
    return counts


# ---------------------------------------------------------------------------
# sample-level parallelism (process pool)
# ---------------------------------------------------------------------------
# Each A.run is self-contained: it builds its OWN Mascope client via connect()
# (which reads MASCOPE_URL/TOKEN/WORKSPACE from the env that 'spawn' inherits),
# owns a per-sample disk cache, and re-derives every mutated cfg field. So samples
# parallelise cleanly across processes. The heavy passes (degeneracy audit, pass2/4
# scoring) are pure-Python and GIL-bound, so a PROCESS pool -- not threads -- is
# what actually uses the extra cores. Determinism is preserved by reducing results
# in sample_ids order (align() has order-sensitive tie-breaks), NOT completion order.
_W: dict = {}   # per-worker-process read-only context, populated by _worker_init


def batch_noise_edge(client, sample_ids, *, edges=None, log=None) -> float | None:
    """The batch's typical detection edge: the median of its files' own
    (`passes.noise_edge`, the 1st percentile of each file's picked heights),
    from their cached peak tables (`edges` given: those numbers, for tests and
    offline callers). None when no file has one. The tier pass's
    counting-detector floor is sized from it (tiers.tof_assign_floor, C46).
    A transient network error on one file's read waits for the server and reads
    that file once more (io.netwait) before it counts as a file with no edge."""
    from peaky.assignment import passes as PA
    from peaky.io import io_mascope as IO

    vals = []
    if edges is None:
        edges = []
        for sid in sample_ids:
            try:
                pk = _NW.run_file_with_one_retry(lambda sid=sid: IO.fetch_peaks(client, sid, use_cache=True),
                                                 f"{sid} (peak table for the detection edge)", log=log or print)
                if "peak_id" in pk.columns:
                    pk = pk.drop_duplicates("peak_id")   # the raw table has one row per match
                edges.append(PA.noise_edge(pk["height"]))
            except Exception:            # noqa: BLE001 -- a file with no peaks has no edge
                edges.append(None)
    for e in edges:
        try:
            e = float(e) if e is not None else None
        except (TypeError, ValueError):
            e = None
        if e is not None and np.isfinite(e) and e > 0:
            vals.append(e)
    return float(np.median(vals)) if vals else None


#: The sample ids whose batch S/N verdict THIS THREAD's `run` registered (io_mascope.set_batch_snr_verdict),
#: so `_clears_batch_snr_verdict` can clear exactly them when the run exits -- returned or raised. Per
#: thread: the MCP server runs jobs on threads of one process (io_mascope module note on `_BATCH_SNR`).
_RUN_SNR = threading.local()


def _register_batch_snr(sample_ids, verdict) -> None:
    """Register the batch's banded S/N verdict for `sample_ids` (io_mascope.set_batch_snr_verdict) and
    remember them for this thread's run, which clears them on exit (`_clears_batch_snr_verdict`)."""
    from peaky.io import io_mascope as IO
    ids = [str(s) for s in sample_ids]
    IO.set_batch_snr_verdict(ids, verdict)
    held = getattr(_RUN_SNR, "ids", None)
    if held is not None:
        held.extend(ids)


def _clears_batch_snr_verdict(fn):
    """`run`'s try/finally around the batch S/N verdict: whatever `fn` registered
    through `_register_batch_snr` is cleared when it exits by any route -- a return, an exception, a
    KeyboardInterrupt -- so a failed run never leaves its verdict to judge a later run's files. Only the
    ids it registered (never another run's); a nested run keeps its own list and the outer one's is
    restored after it. `functools.wraps` keeps run's signature and source for the callers that read them."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from peaky.io import io_mascope as IO
        outer = getattr(_RUN_SNR, "ids", None)
        mine: list = []
        _RUN_SNR.ids = mine
        try:
            return fn(*args, **kwargs)
        finally:
            _RUN_SNR.ids = outer
            if mine:
                IO.clear_batch_snr_verdict(sorted(set(mine)))
    return wrapper


def _clears_hc0_state(fn):
    """`run`'s try/finally around the worker HC0 state (halclusters.set_table at S1): cleared when `fn` exits by
    any route -- a return, an exception, a KeyboardInterrupt -- so a failed batch never leaves its (b) targets to
    a later run in the same process (an MCP job, a notebook, a retry), where the whole-cluster route would read
    them. `functools.wraps` keeps run's signature and source for the callers that read them."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            _HC.clear_table()
    return wrapper


def _worker_init(context, reflists_active, base_kw, ts_path, reagents=None, axis=None, batch_snr=None, halc=None):
    global _W
    from peaky.assignment.levels import universe as _UV
    _UV.check_env_options()     # a refused $PEAKY_LEVEL_OPTIONS (read at this worker's import) stops it before any work
    from peaky.io import io_mascope as IO
    from peaky.io import replay as _replay
    # a worker dies with the parent (a SIGKILLed or OOM-killed parent would otherwise leave it
    # blocked forever on a queue no one reads)
    _replay.pool_worker_init()
    # A spawned worker imports the reagent registry afresh -- built-ins only. The
    # parent's added profiles (--reagent-config, register()) ride in as
    # `reagents` (profiles.registry_extras) and are registered here, before any
    # per-file stage resolves the run's reagent by name (the evidence space
    # does), or a config-only profile is an unknown reagent in every worker.
    P.register_extras(reagents)
    # Likewise the batch's m/z-axis correction (`axis` = (sample ids, wave
    # record), see measure_axis): it lives in the parent's io registry, and a
    # worker that did not get it would assign every file on the raw axis.
    if axis:
        IO.set_axis_correction(*axis)
    else:
        IO.clear_axis_correction()
    # ... and the batch's banded S/N verdict for the files that cannot judge their own
    # (`batch_snr` = (sample ids, verdict); local_scoring module note, TOO FEW BANDS)
    IO.clear_batch_snr_verdict()
    if batch_snr:
        IO.set_batch_snr_verdict(*batch_snr)
    # ... and the batch's HC0 dispatch list (halclusters.Dispatch: the (b) targets and their reads;
    # None without a target), the worker state the whole-cluster route reads
    _HC.set_table(halc)
    _W = {"context": context, "reflists_active": reflists_active,
          "base_kw": base_kw, "ts_path": ts_path, "ts": None}


def _assign_one(sid: str, keep_pool_inputs: bool = True, target_windows=None) -> dict:
    """Top-level (spawn-picklable) worker: assign ONE sample and return the
    picklable pieces the parent reduces. The parent writes the per-file CSV and
    computes the offset -- in sample order -- so all disk I/O and the align() input
    order stay single-writer and deterministic. `keep_pool_inputs`: the run keeps
    what a batch-pooled tier calibration re-applies (assign.run; off once the
    batch's pool is known to have no calibration). `target_windows`: the pick's
    target spans (a targeted run, assignment/targeted.py); None = a full run, and
    assign.run is then called exactly as before."""
    import copy
    from peaky.assignment import assign as A
    if _W["ts_path"] is not None:
        if _W["ts"] is None:
            _W["ts"] = pd.read_parquet(_W["ts_path"])   # load once per process
            _release_heap()     # the reader's freed buffers back to the system (the frame is unchanged)
    notes: list = []         # the retry's own lines (io.netwait), kept ahead of the attempt that returned
    lines: list = []

    def _attempt():
        # every per-file input afresh: a failed attempt may have mutated its cfg copy
        nonlocal lines
        kw = dict(_W["base_kw"])
        if kw.get("cfg") is not None:
            kw["cfg"] = copy.deepcopy(kw["cfg"])   # isolate per-sample cfg mutation
        if _W["ts_path"] is not None:
            kw["ts_peaks"] = _W["ts"]
        if target_windows is not None:
            kw["target_windows"] = target_windows
        lines = []           # a failed attempt's lines are dropped with it
        return A.run(sid, context=_W["context"], reflists_active=_W["reflists_active"],
                     log=lines.append, keep_pool_inputs=keep_pool_inputs, **kw)

    def _note(msg):
        notes.append(msg)
        print(msg, file=sys.stderr, flush=True)   # the parent sees worker lines only when the file returns

    t0 = time.time()
    from peaky.io import io_mascope as _IOM
    res = _NW.run_file_with_one_retry(_attempt, sid, log=_note, reset=_IOM.sample_state_restorer(sid))
    lines = notes + lines
    out = {"sid": sid, "ledger": res["ledger"], "wall_s": round(time.time() - t0, 1),
            "search_windows": res.get("search_windows"),
            "plausibility_audit": res.get("plausibility_audit") or [],
            "stats": dict(res.get("stats", {})), "log": lines,
            # what the worker scored at: a mass trend its calibration set lives
            # in the worker's process only (C42), so the parent cannot re-read it
            "pattern_scoring": res.get("pattern_scoring"),
            # an uncalibrated file's inputs to the batch-pooled tier calibration
            # (calpool.apply_pool); None on a calibrated file
            "pool_inputs": res.get("pool_inputs")}
    del res
    _release_heap()             # the file's freed working set back to the system before the next file
    return out


def _release_heap() -> None:
    """Hand freed memory back to the system: the pyarrow pool's unused buffers and glibc's free
    heap pages (malloc_trim). Changes no object; a no-op where either is unavailable. A long-lived
    worker otherwise keeps each read's and each file's peak resident for the rest of the pool."""
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001 -- best effort
        pass
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 -- not glibc
        pass


def _targeted_record(enabled: bool, applied: bool, target_units: dict, per_stats: list, pick_wall: dict,
                     stage_ids: dict, n_jobs) -> dict:
    """batch_summary['selection']['targeted'] (run's `targeted`): whether the extra picks ran targeted,
    one entry per targeted pick (stage, targets, the episode units it also searched, search windows,
    peaks in them, rows searched / unsearched, pass-7 certificates scored of found) and, in `wall`, the
    measured wall time per file: per targeted pick, the cover's files' median and the picks' median,
    and the ratio -- wall-clock derived, like elapsed_s, the one part two identical runs do not share."""
    stats_of = {str(st.get("sample_id")): st for st in per_stats}
    picks = []
    for sid, (stage, n_t, n_e) in target_units.items():
        tr = (stats_of.get(str(sid)) or {}).get("targeted") or {}
        picks.append({"sample_id": str(sid), "stage": stage, "n_targets": int(n_t), "n_episode_units": int(n_e),
                      "n_windows": tr.get("n_windows"), "n_in_target": tr.get("n_in_target"),
                      "n_peaks": tr.get("n_peaks"), "n_searched": tr.get("n_searched"),
                      "n_unsearched": tr.get("n_unsearched"), "certificates": tr.get("certificates")})
    cover = [str(x) for x in stage_ids.get("cover", [])]
    w_cover = [float(pick_wall[s]) for s in cover if pick_wall.get(s) is not None]
    w_pick = [float(pick_wall[p["sample_id"]]) for p in picks if pick_wall.get(p["sample_id"]) is not None]
    wall = {"per_pick_s": {p["sample_id"]: pick_wall.get(p["sample_id"]) for p in picks},
            "cover_median_s": round(float(np.median(w_cover)), 1) if w_cover else None,
            "pick_median_s": round(float(np.median(w_pick)), 1) if w_pick else None,
            "n_jobs": int(max(int(n_jobs or 1), 1))}
    if w_cover and w_pick and float(np.median(w_cover)) > 0:
        wall["pick_over_cover"] = round(float(np.median(w_pick)) / float(np.median(w_cover)), 3)
    return {"enabled": bool(enabled), "applied": bool(applied), "n_picks": len(picks), "picks": picks,
            "wall": wall}


def _merged_isotope_guard(merged, levels, ledgers: dict, cfg, *, log=print) -> dict:
    """The merge-side isotope guard (isoguard.py), in the run's mode (PassConfig.isotope_guard; 'note' by
    default): the per-file guard's notes said on the merged rows (merged_notes), then guard_merged on the
    POOLED facts -- the batch's own gate on its pooled counts, independent of the per-file gates, and the per-row
    conditions read in the source files' ledgers. Returns merge_gates["isotope_guard"]."""
    noted = _IG.merged_notes(merged, ledgers, log=log)
    g = _IG.guard_merged(merged, levels, ledgers=ledgers, mode=_IG.mode_of(cfg), log=log)
    g["rows"] = g["rows"][:_IG.ROWS_KEPT]
    g["held_rows"] = g["held_rows"][:_IG.ROWS_KEPT]
    g["per_file_noted"] = int(noted)
    return g


def _guard_gate(per_stats: list, merged_record: dict | None) -> dict:
    """The isotope guard's reliability verdicts for the episode evidence's `measured` mode
    (episode_evidence.judge `guard_gate`): {"files": {sample id: True when the file's own gate is open},
    "merged": True when the batch's pooled gate is open}. A file with no guard record is not trusted."""
    files = {}
    for st_ in per_stats or []:
        g = st_.get("isotope_guard")
        files[str(st_.get("sample_id"))] = isinstance(g, dict) and g.get("facts_unreliable") is False
    m = merged_record or {}
    return {"files": files, "merged": m.get("facts_unreliable") is False}


def _tof_m1_summary(per_stats: list) -> dict | None:
    """batch_summary['tof_m1']: the files' TOF M+1 models (assignment/tof_m1.py; each file's own is its
    per_file `tof_m1`) in brief -- files per source ('fitted' on the file's own committed M0s, else the
    'prior'), the population sizes, and the fitted files' ceilings (observed / full-formula M+1) at their
    brightest and dimmest knots. None when no file ran one (not a TOF-class batch)."""
    ms = [x.get("tof_m1") for x in per_stats if isinstance(x.get("tof_m1"), dict)]
    if not ms:
        return None
    fitted = [m for m in ms if m.get("source") == "fitted"]
    return {"files": {k: sum(1 for m in ms if m.get("source") == k) for k in ("fitted", "prior")},
            "n_points": [int(m.get("n") or 0) for m in ms],
            "ceiling_bright": [m["hi"][-1] for m in fitted],
            "ceiling_dim": [m["hi"][0] for m in fitted]}


def _tier_cal_source(per_stats: list) -> str | None:
    """The batch's tier calibration in one word (batch_summary
    `tier_calibration.source`): the weakest of its files' `tier_calibration` --
    'none' when any file stayed uncalibrated, else 'lent' / 'campaign' when any
    file was lent a calibration file's window (assignment/calfile.py), else
    'pooled' when any file was lent the batch's pooled core
    (assignment/calpool.py), else 'per_file'; None when no file records one (a
    run made before the key existed)."""
    seen = {x.get("tier_calibration") for x in per_stats} - {None}
    for word in ("none", "lent", "campaign", "pooled", "per_file"):
        if word in seen:
            return word
    return None


def _levels_calibration(per_stats: list, record, file_state: dict, cfg) -> dict:
    """batch_summary `levels_calibration` (calfile.levels_record) plus the files
    the calibration file was lent to and the batch facts it was matched on."""
    from peaky.assignment import calfile as _CF
    out = _CF.levels_record(per_stats, record or None, used_as=file_state.get("as"),
                            reason=file_state.get("reason"),
                            lent_flag=bool(getattr(cfg, "tier_calibration_lent", False)),
                            forced=bool(file_state.get("forced")), flatness=file_state.get("flatness"))
    if out["file"] is not None:
        out["file"]["decided"] = bool(file_state.get("decided"))
        out["file"]["batch_facts"] = file_state.get("facts")
        out["file"]["lent_files"] = dict(file_state.get("files") or {})
        out["file"]["transfer"] = file_state.get("transfer")
    return out


def _physical_cores() -> int:
    """Physical (not logical) core count -- the pool is CPU/GIL-bound, so
    hyperthreads give no speedup. os.cpu_count() returns logical cores."""
    import subprocess
    import sys
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.physicalcpu"],
                                 capture_output=True, text=True, timeout=2).stdout.strip()
            if out.isdigit():
                return max(1, int(out))
        except Exception:
            pass
    n = os.cpu_count() or 2
    return max(1, n // 2)


def _resolve_jobs(n_jobs, n_samples: int) -> int:
    """min(requested-or-physical-cores, n_samples), >=1. n_jobs=None consults
    $PEAKY_JOBS then falls back to physical cores; <=0 also means auto."""
    if n_jobs is None:
        env = os.environ.get("PEAKY_JOBS", "").strip()
        n_jobs = int(env) if env.lstrip("-").isdigit() else 0
    n_jobs = int(n_jobs)
    if n_jobs <= 0:
        n_jobs = _physical_cores()
    return max(1, min(n_jobs, max(1, n_samples)))


# ---------------------------------------------------------------------------
# network: assign each selected file, keep per-file records, combine
# ---------------------------------------------------------------------------
def _residual_scope_keep(mz, scope, tol_ppm: float) -> np.ndarray:
    """Trace-first residual scope: True for the M0 rows of a residual file that lie ON
    a residual unit -- inside its m/z span over the batch (`scope` = (lo, hi[, lo_lim,
    hi_lim]) arrays, residual_universe's mz_lo / mz_hi / mz_lo_lim / mz_hi_lim), widened
    by max(tol_ppm, traces.MZ_FLOOR_DA) but never past halfway to the batch's next unit --
    not within tol_ppm of the unit's centroid: an observable is up to one FWHM wide,
    and on a TOF batch 48.5 % of the residual observables had their brightest row in
    the target file > 6 ppm from the centroid."""
    from peaky.batch import traces as TR
    lo, hi = scope[0], scope[1]
    lims = (scope[2], scope[3]) if len(scope) >= 4 else (None, None)
    pmz = pd.to_numeric(pd.Series(mz), errors="coerce").to_numpy(dtype=float)
    return SS.in_unit_spans(pmz, lo, hi, tol_ppm=tol_ppm, floor_da=TR.MZ_FLOOR_DA,
                            lo_lim=lims[0], hi_lim=lims[1])


def _selection_width_model(rp, table, klass, log, tol_ppm: float = SS.BATCH_TOL_PPM):
    """(model or None, record): the batch's width model as the SELECTION may use it
    (sampling.width_model_check, read on the batch's own peaks `table`): unchanged
    when plausible, None -- the tol_ppm bins -- with a log line when not. No model:
    (None, the record saying so)."""
    rec = SS.width_model_check(table if SS.is_per_peak(table) else None, rp,
                               instrument_class=klass, tol_ppm=tol_ppm)
    if rp is None:
        return None, rec
    if not rec["trusted"]:
        log(f"[assign_batch] WARNING: width model untrusted for the selection ({rec['reason']}): "
            "the cover, episode and residual stages count tol_ppm bins instead of observables")
        return None, rec
    return rp, rec


def _width_model_for_batch(resolving_power, client, table, log):
    """The batch's peak-width model (chem.resolution.Resolution) or None. None /
    'auto' measures it from the raw profile of a MIDDLING spectrum of `table`
    (the richest is the most crowded, so the worst place to look for an isolated
    peak, and the sparsest may have none); 'none' declines; a number is a
    constant R; a model is taken as is. A measurement that cannot be made
    returns None with a log line."""
    from peaky.batch import tracefirst as TFT
    rp = resolving_power
    if isinstance(rp, str) and rp.strip().lower() == "none":
        log("[resolution] resolvability stamp declined (--resolving-power none)")
        return None
    if rp is not None and not (isinstance(rp, str) and rp.strip().lower() == "auto"):
        rp = TFT.Resolution.coerce(float(rp) if isinstance(rp, str) else rp)
        log(f"[resolution] resolving power as given: {rp.describe()}")
        return rp
    if client is None or table is None or not len(table) or "sample_item_id" not in table.columns:
        log("[resolution] no per-peak table / server to measure the peak width from; "
            "resolvability is not stamped (pass --resolving-power <R> to declare one)")
        return None
    counts = table.groupby("sample_item_id").size().sort_values()
    probe = str(counts.index[len(counts) // 2])
    return TFT.measure_resolution(client, probe, log=log)


#: `--mass-axis`: 'auto' models the batch's m/z axis from its own peaks (batch.axislock:
#: calibration-free locks, a spline and the axis's steps) on an Orbitrap, falling back to
#: the reagent's reference ions (batch.massqc) when the locks cannot build a model;
#: 'locks' / 'reference' force one of the two; 'off' skips the step
MASS_AXIS_MODES = ("auto", "locks", "reference", "off")
#: `run(axis_fingerprints=)`: 'auto' reads every item's served Orbitrap axis fingerprint
#: (batch.axisframe) in front of the lock model on an Orbitrap batch; 'refresh' reads it
#: from the server again, past the cached copy (a re-fingerprinted file: a new reader or
#: a backfill), and caches the final, readable documents it gets; 'off' never asks for
#: one and reproduces a run without the frame.
AXIS_FINGERPRINT_MODES = ("auto", "refresh", "off")
#: the largest correction the LOCK model applies. Its corrections are evidence-backed
#: by hundreds of locks, so it may exceed massqc.MAX_CORRECTION_PPM (sized for a wave
#: fitted on ~25 reference ions); the bound left is the PDF report's: its coverage
#: tables match the ledger to the run's recorded, uncorrected series within 8 ppm
LOCK_MAX_CORRECTION_PPM = 7.0
#: the lock model is predictive when it predicts held-out locks to within this (ppm), or
#: half their raw error: a raw median alone read a calibrated body with a stepped top as
#: 'unpredictive' (raw 0.02 ppm) and left 2-3.5 ppm steps uncorrected
LOCK_CV_OK_PPM = 0.3
#: the lock model is applied once its largest correction (or the locks' raw median) reaches
#: this (ppm): about 0.7x the Orbitrap score width (0.58 ppm), where a pattern-perfect M0
#: already drops below Good. The reference ions' 1 ppm bar (massqc.ORBI_OFFSET_FLAT_PPM)
#: left +0.5..+0.8 ppm plateaus uncorrected, and on a labelled-nitrate batch the whole
#: correction hung on one lock reading 1.08 ppm against it
LOCK_APPLY_PPM = 0.4
#: a correction under massqc.ORBI_OFFSET_FLAT_PPM is applied only when the model predicts
#: held-out locks to within this share of it: the predictive bar above would let a model
#: with a 0.3 ppm held-out error correct a 0.4 ppm axis, i.e. add about as much as it removes
LOCK_SMALL_CV_SHARE = 0.5
#: a model applied through that sub-ppm branch is refitted, after its verdict, without the
#: locks that sit more than this (ppm) off a Theil-Sen line through their axislock.LOCAL_K
#: nearest locks, dropped one at a time, the worst first (axislock.AxisModel.refit; spline
#: segments only, every domain as built). A few co-located locks 0.6-0.9 ppm off their
#: neighbours (a lock on a line blended with a brighter ion's 13C line, its labelled alias)
#: bumped a labelled-nitrate batch's spline by +0.1..+0.15 ppm over m/z 261-269 -- +0.23 ppm
#: of correction at a true cluster line that then fell out of Good in every file. 0.4 starves
#: the GCV fit there (its smoothing collapsed 297 -> 47); 0.75 leaves the bump
LOCK_REFIT_PPM = 0.5
#: a model applied through that sub-ppm branch carries the axis at its first and its last
#: lock (the model there, put back on its end locks: axislock.EDGE_LOCK_DA) into the scoring
#: centre of the lines up to this far (Da) beyond them
#: (axislock.AxisModel.edge_carry_record; masscal.edge_carry_at). Peaks outside the
#: scope keep their measured m/z while a file's centres are fitted on the corrected
#: ones, so without it a line just past the last lock was judged against a centre read
#: off the other axis (an EasyIC batch: the C9-C12 hydrocarbons above it, 0.7 ppm off,
#: out of Assigned). Measured against an independent axis: within 30 Da of the edge its
#: value is the axis to ~0.1 ppm on the flat EasyIC axes; further out a curved
#: labelled-nitrate axis bends away from it (0.2 -> 0.4 ppm), so past the reach, and in
#: the gaps between segments, nothing is carried. A model at 1 ppm or more -- one the
#: reference bar applied before the sub-ppm branch existed -- carries nothing: those
#: batches run as before
EDGE_CARRY_DA = 30.0


def _roster_class(table) -> str | None:
    """'orbitrap' / 'tof' from a roster's `instrument_type` (Mascope's 'orbi' /
    'tof'), or None -- the fallback when no peak-width model was measured."""
    if table is None or "instrument_type" not in getattr(table, "columns", ()):
        return None
    kinds = {str(k).lower() for k in table["instrument_type"].dropna().unique()}
    if kinds == {"orbi"}:
        return "orbitrap"
    if kinds and kinds <= {"tof", "api"}:
        return "tof"
    return None


#: the column a corrected time series carries: the ppm removed from each peak's
#: m/z (0 where the correction does not reach). A series fed back in (`--ts` on a
#: run's per_file/_batch_ts.parquet) is restored to the server's axis first
#: (`restore_axis`), so its files' peak tables and its series sit on one axis.
AXIS_COL = "mz_axis_ppm"


def _series_without_attrs(ts):
    """(`ts` as the batch's stages read it, the attrs it carried): a shallow copy with
    no attrs -- no column copied, the caller's frame (the pipeline writes and hashes it)
    left as it is -- or `ts` itself when it carries none.

    A loader can hand the series over with a run record in its attrs (per-item segments,
    warnings, provenance: megabytes on a large batch of stitched spectra), and pandas
    deep-copies a frame's attrs into every frame derived from it: a stage that keeps one
    derived frame per spectrum keeps one copy per spectrum, and every per-spectrum groupby
    pays a deep copy per group. No stage reads them; `_series_with_attrs` puts them back
    on the frames whose bytes carry them (the batch-side twin of the levels' own
    `levels.context.series_frame`)."""
    if ts is None or not getattr(ts, "attrs", None):
        return ts, {}
    attrs = dict(ts.attrs)
    out = ts.copy(deep=False)
    out.attrs = {}
    return out, attrs


def _series_with_attrs(ts, attrs: dict):
    """`ts` with the attrs `_series_without_attrs` took off put back in front of any key a
    stage set since (a shallow copy; `ts` itself when there is nothing to put back): what
    the frame carried before the strip, for the frames that reach bytes -- the final and
    the worker-transfer _batch_ts.parquet, the series each per-file assign.run is handed
    (its replay key digests the attrs) and the series the run returns."""
    if ts is None or not attrs:
        return ts
    out = ts.copy(deep=False)
    out.attrs = {**attrs, **ts.attrs}
    return out


def restore_axis(ts, *, log=print):
    """`ts` on the server's m/z axis: an earlier run's correction (AXIS_COL)
    undone, the column dropped. Unchanged when it carries none."""
    if ts is None or AXIS_COL not in getattr(ts, "columns", ()):
        return ts
    d = pd.to_numeric(ts[AXIS_COL], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    out = ts.drop(columns=[AXIS_COL])
    if np.any(d != 0):
        out = out.copy()
        out["mz"] = out["mz"].to_numpy(dtype=float) / (1 - d * 1e-6)
        log(f"[mass-axis] the time series carries an earlier run's axis correction "
            f"({int((d != 0).sum())} peaks): restored to the server's axis first")
    return out


def _axis_class(measured: str | None, roster: str | None) -> str | None:
    """The class the axis step acts on: 'tof' when EITHER the width model or the
    roster says TOF -- a TOF declared or measured at R >= the Orbitrap bar
    (--resolving-power 60000) read as an Orbitrap and was corrected -- else the
    width model's class, else the roster's."""
    if "tof" in (measured, roster):
        return "tof"
    return measured or roster


#: `to_server_axis` on a frame: the spread (ppm) between the sources' inverses of one
#: merged row above which the row is counted as disagreeing in its log line.
FRAME_INVERSE_SPREAD_PPM = 0.05


def to_server_axis(mz, axis_info, srcs=None, *, log=None, stats: dict | None = None):
    """Corrected m/z back on the server's axis (massqc.invert_correction: segment by
    segment for a lock model). `axis_info` is a run's batch_summary['mass_axis'];
    unchanged when it applied nothing. A batch's merged ledger is matched to the
    server's batch peaks by m/z (`peaky publish --batch`), so it must travel on the
    server's axis.

    A run that applied a band-step frame (`axis_info['wave']['model'] == 'frame'`,
    batch.axisframe) corrected each sample item on its own map, so a merged row has
    no single inverse: `srcs` (one entry per row, the merged ledger's comma-joined
    sample item ids) is REQUIRED then (TypeError without it), each row is put back
    by every source item's map and the median taken; the spread between the
    sources' inverses is logged (`log`, else loguru) and, with `stats` (a dict),
    recorded in it (`n_rows`, `n_multi_source`, `spread_ppm_max`,
    `n_spread_over`, `n_without_item`, `n_no_preimage` (rows a source's map leaves
    in a gap at a zone boundary: unchanged under it, up to half the band step off
    the server's axis), `n_several_preimages` (rows with two preimages under a
    source's map: the lower m/z taken) and `spread_ppm`: every row's spread as an
    array, for a caller that warns at its own threshold -- publish.load_batch_run
    at half the match tolerance). Under one calibration group every item's
    map is the same, so the inverses agree and the row comes back exactly; a row
    whose sources the frame does not hold is returned unchanged and counted."""
    from peaky.batch import massqc as MQ
    mz = np.asarray(mz, dtype=float)
    if not axis_info or not axis_info.get("applied") or not axis_info.get("wave"):
        return mz
    fit = MQ.fit_from_record(axis_info["wave"])
    if not hasattr(fit, "for_item"):
        return MQ.invert_correction(fit, mz)
    if srcs is None:
        raise TypeError("to_server_axis: the run applied a band-step frame, which corrects each sample item on "
                        "its own map; pass the rows' `srcs` (comma-joined sample item ids) to put them back")
    return _frame_to_server_axis(fit, mz, srcs, log, stats)


def _frame_to_server_axis(frame, mz, srcs, log, stats):
    """The frame's inverse per merged row: the median over its source items' inverses
    (`FrameItem.invert`), the spread between them counted (see `to_server_axis`)."""
    srcs = list(srcs)
    if len(srcs) != len(mz):
        raise ValueError(f"to_server_axis: {len(srcs)} srcs for {len(mz)} m/z")
    rows = []
    for s in srcs:
        if s is None or (isinstance(s, float) and np.isnan(s)):
            rows.append(())
        else:
            rows.append(tuple(x.strip() for x in str(s).split(",") if x.strip()))
    known = sorted({sid for row in rows for sid in row if sid in frame.items})
    inv, found, several = {}, {}, {}
    for sid in known:
        inv[sid], found[sid], several[sid] = frame.for_item(sid).preimage(mz)
    out = mz.copy()
    spread = np.zeros(len(mz))
    n_multi = n_without = n_no_preimage = n_several = 0
    for i, row in enumerate(rows):
        vals = [inv[sid][i] for sid in row if sid in inv]
        if not vals:
            n_without += 1
            continue
        if any(not found[sid][i] for sid in row if sid in inv):
            n_no_preimage += 1           # some source's map leaves this value in a gap: unchanged under it
        if any(several[sid][i] for sid in row if sid in inv):
            n_several += 1               # some source's map has two preimages here: the lowest m/z taken
        v = np.array(vals, dtype=float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        out[i] = float(np.median(v))
        if len(v) > 1:
            n_multi += 1
            spread[i] = float((v.max() - v.min()) / out[i] * 1e6) if out[i] > 0 else 0.0
    rec = {"n_rows": int(len(mz)), "n_multi_source": int(n_multi),
           "spread_ppm_max": round(float(spread.max()), 4) if len(spread) else 0.0,
           "n_spread_over": int((spread > FRAME_INVERSE_SPREAD_PPM).sum()), "n_without_item": int(n_without),
           "n_no_preimage": int(n_no_preimage), "n_several_preimages": int(n_several)}
    if stats is not None:
        stats.update(rec)
        stats["spread_ppm"] = spread
    msg = (f"[mass-axis] frame inverse: {rec['n_rows']} rows put back on the server's axis by their source "
           f"items' maps ({rec['n_multi_source']} from several items, the inverses spread by up to "
           f"{rec['spread_ppm_max']:.3f} ppm, {rec['n_spread_over']} rows by more than "
           f"{FRAME_INVERSE_SPREAD_PPM:g}; {rec['n_without_item']} rows without an item in the frame, unchanged; "
           f"at a zone boundary {rec['n_no_preimage']} rows had no preimage under a source's map (left where they "
           f"were under it) and {rec['n_several_preimages']} had two (the lower m/z taken))")
    if log is not None:
        log(msg)
    else:
        from loguru import logger
        flag = rec["n_spread_over"] or rec["n_without_item"] or rec["n_no_preimage"] or rec["n_several_preimages"]
        (logger.warning if flag else logger.info)(msg)
    return out


def _corrected(mz, inside, shift):
    """massqc.apply_correction(fit, mz) from the correction already predicted at the
    in-scope m/z (`shift`, ppm, where `inside`): the same expression on the same
    numbers, so the same bits, without predicting the model a second time."""
    out = mz.copy()
    if inside.any():
        out[inside] = mz[inside] * (1 - shift[inside] * 1e-6)
    return out


def _apply_axis(ts, fit, info, where, log):
    """`ts` with `mz` corrected by `fit` where it reaches (AXIS_COL holds the ppm
    removed), and `info` updated with what moved. A band-step frame (`for_item`,
    batch.axisframe.FrameSet) is applied per sample item by that item's own map;
    an item the frame does not hold (it is all-or-nothing, so none) is left as is."""
    from peaky.batch import massqc as MQ
    mz = ts["mz"].to_numpy(dtype=float)
    if hasattr(fit, "for_item"):
        new = mz.copy()
        shift = np.zeros(len(mz))
        inside = np.zeros(len(mz), dtype=bool)
        sids = ts["sample_item_id"].astype(str).to_numpy()
        for sid in pd.unique(sids):
            sel = np.flatnonzero(sids == sid)
            try:
                it = fit.for_item(sid)
            except KeyError:
                continue
            ins = np.asarray(MQ.in_scope(it, mz[sel]), dtype=bool)
            inside[sel] = ins
            if ins.any():
                shift[sel[ins]] = it.predict(mz[sel[ins]], extrapolate=True)
            new[sel] = _corrected(mz[sel], ins, shift[sel])
    else:
        inside = np.asarray(MQ.in_scope(fit, mz), dtype=bool)
        shift = np.zeros(len(mz))
        if inside.any():
            shift[inside] = fit.predict(mz[inside], extrapolate=True)
        new = _corrected(mz, inside, shift)
    # a shallow copy: the two columns set below are new arrays, every other column is
    # shared with the caller's frame (left as it is); its attrs as given
    ts = ts.copy(deep=False)
    ts["mz"] = new
    ts[AXIS_COL] = shift
    moved = shift[inside] if inside.any() else np.array([0.0])
    info.update(applied=True, n_peaks=int(len(mz)), n_corrected=int(inside.sum()),
                frac_outside=round(float(1 - inside.mean()), 4) if len(mz) else None,
                shift_ppm={"min": round(float(np.min(moved)), 3),
                           "median": round(float(np.median(moved)), 3),
                           "max": round(float(np.max(moved)), 3)})
    log(f"[mass-axis] APPLIED {info.get('verdict')}: m/z corrected by "
        f"{info['shift_ppm']['min']:+.2f}..{info['shift_ppm']['max']:+.2f} ppm "
        f"({info['n_corrected']} of {info['n_peaks']} peaks) {where}")
    return ts


def axis_reagent_elements(adducts) -> tuple:
    """What the reagent adds to the lock model's formula space (axislock.FormulaSpace):
    its halogen ([M+Br]- ...), and the heavy label of a labelled anion reagent ('^N' for a
    channel holding a '^N' anion adduct: [M+^NO3]-) -- a labelled batch's ions carry it, and
    a space without it reads them as their unlabelled aliases. A labelled cation reagent
    ([M+^NH4]+) is left out: its positive-mode family is not validated against a measured
    axis, and the space's positive DBE rule does not admit all of it."""
    from peaky.assignment import evidence as EV
    halogen = EV.channel_halogen(adducts)
    els = [halogen] if halogen else []
    if any("^N" in str(a) and str(a).strip().endswith("-") for a in adducts or ()):
        els.append("^N")
    return tuple(els)


def _lock_model(ts, polarity, reagent_elements, info, log):
    """axislock.fit on the batch and its verdict: (model to apply or None, done) --
    `done` False when the locks could not build a model at all (the caller may
    fall back to the reference ions)."""
    from peaky.batch import axislock as AL
    from peaky.batch import massqc as MQ
    try:
        model, li = AL.fit(ts, polarity=polarity, reagent_elements=reagent_elements, log=log)
    except Exception as exc:      # noqa: BLE001 -- a diagnostic never stops the batch
        info["locks"] = {"why": f"the lock model failed ({type(exc).__name__}: {exc})"}
        log(f"[mass-axis] lock model failed: {type(exc).__name__}: {exc}")
        return None, False
    table = pd.DataFrame(li.pop("locks", []))
    info["_locks_table"] = table
    info["locks"] = li
    if model is None:
        log(f"[mass-axis] no lock model: {li.get('why')}")
        return None, False
    cv, raw, peak = li.get("cv_ppm"), li.get("raw_ppm"), li.get("max_abs_ppm")
    segs = ", ".join(f"m/z {s['lo']:.0f}-{s['hi']:.0f} ({s['kind']}, {s['n']} locks"
                     f"{', from seeds' if s.get('seeded') else ''})" for s in model.segments)
    if li.get("single_spectrum"):
        log("[mass-axis] one spectrum: no recurrence to test, every peak counts (the isotope "
            "strike and the curve's consistency are the guards)")
    log(f"[mass-axis] LOCKS: {li.get('n_pass1')} unique within +-{AL.LOCK_PPM:g} ppm, "
        f"{li.get('n_links')} by mass difference, {li.get('n_narrow')} on the fitted curve, "
        f"{li.get('n_off_curve')} dropped off it; segments {segs}")
    for c in li.get("contested", []):
        log(f"[mass-axis] m/z {c['lo']:.0f}-{c['hi']:.0f}: a segment from seeds, contested "
            f"({c['seeds_on']} seeds on its line, {c['seeds_off']} off it, {c['jump_ppm']:+.2f} ppm "
            "from the axis below): not built")
    for st in li.get("steps", []):
        log(f"[mass-axis] STEP {st['ppm']:+.2f} ppm between m/z {st['between'][0]:.2f} and "
            f"{st['between'][1]:.2f} (the instrument's axis; no smooth curve follows it)")
    for st in li.get("joins", []):
        why = ("a step under the STEP's bar inside one walk segment" if st.get("split") else
               "no step, the walk resumed past a sparse stretch")
        log(f"[mass-axis] segments join between m/z {st['between'][0]:.2f} and {st['between'][1]:.2f} "
            f"({st['ppm']:+.2f} ppm: {why}): bridged at the midpoint")
    for a, b in li.get("unseen_gaps", []):
        log(f"[mass-axis] no lock between m/z {a:.2f} and {b:.2f} (wider than {AL.JOIN_MAX_DA:g} Da): "
            "the axis in between is unseen")
    if li.get("uncorrected_gaps"):
        log("[mass-axis] left uncorrected between segments (a step, or an unseen stretch): "
            + ", ".join(f"m/z {a:.2f}-{b:.2f}" for a, b in li["uncorrected_gaps"]))
    log(f"[mass-axis] lock model: |error| median {raw} ppm raw -> {cv} ppm on held-out locks "
        f"(5-fold), largest correction {peak} ppm")
    info.update(model="locks", wave=model.as_dict(), scope_mz=list(model.mz_range),
                max_abs_ppm=peak)
    if cv is None or raw is None:
        info["verdict"] = "locks_unvalidated"
        return None, True
    if peak is not None and peak < LOCK_APPLY_PPM and raw < LOCK_APPLY_PPM:
        info["verdict"] = "axis_ok"
        log(f"[mass-axis] axis_ok: no lock reads {LOCK_APPLY_PPM:g} ppm off; nothing to correct")
        return None, True
    if cv > max(LOCK_CV_OK_PPM, 0.5 * raw):
        info["verdict"] = "locks_unpredictive"
        log("[mass-axis] the lock model does not predict held-out locks: not applied")
        return None, True
    small = peak is not None and peak < MQ.ORBI_OFFSET_FLAT_PPM and raw < MQ.ORBI_OFFSET_FLAT_PPM
    if small and cv > LOCK_SMALL_CV_SHARE * peak:
        # a sub-ppm correction its own held-out locks do not resolve: the axis is flat
        # within what the model can tell
        info["verdict"] = "axis_ok"
        log(f"[mass-axis] axis_ok: the largest correction ({peak:g} ppm) is under "
            f"{MQ.ORBI_OFFSET_FLAT_PPM:g} ppm and the model predicts held-out locks only to "
            f"{cv:g} ppm (more than {LOCK_SMALL_CV_SHARE:g}x it); nothing to correct")
        return None, True
    info["verdict"] = "axis_steps" if li.get("steps") else "axis_trend"
    if small:
        # the sub-ppm branch: the verdict above is the as-built model's; the model applied is
        # its splines refitted without the locks that disagree with their neighbours
        # (LOCK_REFIT_PPM; a model that drops nothing is the as-built model)
        built_peak = round(model.max_abs_ppm(), 3)
        model, gone = model.refit(table, off_ppm=LOCK_REFIT_PPM, k=AL.LOCAL_K)
        kept = table.drop(index=gone) if gone else table
        dropped = [{"mz": float(table.at[i, "mz"]), "ion": str(table.at[i, "ion"]) if "ion" in table.columns else "",
                    "ppm": float(table.at[i, "ppm"])} for i in gone]
        if dropped:
            off = {round(d["mz"], 5): d for d in dropped}
            for seg in model.segments:
                if seg.get("refit_dropped"):
                    for d in off.values():
                        if seg["lo"] - AL.REFIT_SEL_DA <= d["mz"] <= seg["hi"] + AL.REFIT_SEL_DA:
                            d["off_ppm"] = round(abs(d["ppm"] - float(model._eval(seg, d["mz"]))), 3)
        refit = {"off_ppm": LOCK_REFIT_PPM, "k": int(AL.LOCAL_K), "n_dropped": len(dropped), "dropped": dropped,
                 "max_abs_ppm_built": built_peak, "max_abs_ppm": round(model.max_abs_ppm(), 3)}
        model.stats["refit"] = refit
        info["refit"] = refit
        log(f"[mass-axis] refit (sub-ppm): {len(dropped)} lock(s) more than {LOCK_REFIT_PPM:g} ppm off their "
            f"{AL.LOCAL_K} nearest dropped, worst first"
            + (": " + ", ".join(f"m/z {d['mz']:.4f} {d['ion']} {d['ppm']:+.2f}" for d in dropped[:12])
               + (" ..." if len(dropped) > 12 else "")
               + f"; the spline refitted (largest correction {built_peak:g} -> {refit['max_abs_ppm']:g} ppm)"
               if dropped else "; the model stands as built"))
        # its correction at the first and the last lock is carried into the scoring centre
        # of the lines up to EDGE_CARRY_DA beyond them (no m/z moves); recorded on the model,
        # so every worker and a re-read run judge alike (the value at each end: the model
        # there, put back on its kept end locks; axislock.EDGE_LOCK_DA)
        rec = model.edge_carry_record(EDGE_CARRY_DA, locks=kept)
        model.stats["edge_carry"] = rec
        info.update(wave=model.as_dict(), edge_carry=dict(rec))
        log(f"[mass-axis] edge carry: a line outside the model's scope within {EDGE_CARRY_DA:g} Da "
            f"of its first / last lock is scored at the axis there, read off its end locks (m/z "
            + "; m/z ".join(f"{e['mz']:.1f}: {e['ppm']:+.2f} ppm (the model {e['model_ppm']:+.2f}, "
                            f"{e['n_locks']} locks)" for e in (rec["below"], rec["above"]))
            + "); no m/z is moved, gaps carry nothing")
    return model, True


def _cap_lock_model(model, info, hold, log):
    """The cap on a lock model's correction (LOCK_MAX_CORRECTION_PPM): a model that
    passes it anywhere is held as a broken calibration -- unless only a walk
    segment's line passes it (its far end): that stretch is cut (AxisModel.clipped)
    and left uncorrected, the rest applied, `info` recording the uncut model
    (`clipped_from`) and the new scope. Returns (model, hold); a hold already given
    stands and skips the check."""
    if hold is None and info["max_abs_ppm"] > LOCK_MAX_CORRECTION_PPM:
        cut = model.clipped(LOCK_MAX_CORRECTION_PPM)
        if cut is None:
            hold = (f"the correction reaches {info['max_abs_ppm']:.1f} ppm, above "
                    f"{LOCK_MAX_CORRECTION_PPM:g}: a broken calibration to fix at the instrument")
        else:
            # a walk segment's line past the cap (its far end): that stretch is left
            # uncorrected, the rest applied
            log(f"[mass-axis] the correction passes {LOCK_MAX_CORRECTION_PPM:g} ppm in a walk "
                f"segment (up to {info['max_abs_ppm']:.1f}): that stretch left uncorrected")
            info["clipped_from"] = info["wave"]
            model = cut
            info.update(wave=model.as_dict(), scope_mz=list(model.mz_range),
                        max_abs_ppm=round(model.max_abs_ppm(), 3))
            li = info.get("locks") or {}
            li["uncorrected_gaps"] = sorted((li.get("uncorrected_gaps") or []) + model.stats["clipped"])
            li["max_abs_ppm"] = info["max_abs_ppm"]
    return model, hold


def _fit_summary(info: dict, model) -> dict:
    """What one lock fit found, for the record of the two fits a framed batch makes
    (the raw one, today's model and the fallback; the one in the W frame): verdict,
    held-out and raw errors, the largest correction and the scope after the cap, the
    lock counts, the steps and the stretches left uncorrected."""
    li = info.get("locks") or {}
    wave = info.get("wave") if isinstance(info.get("wave"), dict) else {}
    return {"verdict": info.get("verdict"), "has_model": model is not None,
            "cv_ppm": li.get("cv_ppm"), "raw_ppm": li.get("raw_ppm"), "max_abs_ppm": info.get("max_abs_ppm"),
            "scope_mz": list(model.mz_range) if model is not None else info.get("scope_mz"),
            "n_locks": wave.get("n_locks"), "n_pass1": li.get("n_pass1"), "n_links": li.get("n_links"),
            "n_narrow": li.get("n_narrow"), "n_off_curve": li.get("n_off_curve"),
            "n_segments": len(model.segments) if model is not None else None,
            "steps": li.get("steps"), "uncorrected_gaps": li.get("uncorrected_gaps"),
            "clipped": "clipped_from" in info, "single_spectrum": li.get("single_spectrum"), "why": li.get("why")}


def _frame_table(frame) -> pd.DataFrame:
    """tables/mass_axis_frame.csv: item x band -- the band's index, its m/z bounds, the
    step the frame took out of it and whether the band was measured."""
    from peaky.batch import axisframe as AF
    rows = []
    for sid, it in frame.items.items():
        ks = np.arange(it.k0, it.k1 + 1)
        lo, hi = AF.band_edges_mz(ks, it.B, it.C, it.period, it.phase)
        rows += [{"sample_item_id": sid, "k": int(k), "mz_lo": round(float(a), 4), "mz_hi": round(float(b), 4),
                  "d_ppm": round(float(d), 4), "measured": bool(m)}
                 for k, a, b, d, m in zip(ks, lo, hi, it.d, it.measured)]
    return pd.DataFrame(rows, columns=["sample_item_id", "k", "mz_lo", "mz_hi", "d_ppm", "measured"])


def _frame_wanted(axis_fingerprints, axis_klass, mass_axis, hold, sample_ids) -> tuple:
    """Whether a run looks for the items' axis fingerprints at all: (True, None) on an
    Orbitrap batch in the lock-model path (`mass_axis` auto / locks) with no hold from
    the caller and some items, `axis_fingerprints` 'auto' or 'refresh'; else (False, why)
    -- nothing is fetched, nothing recorded, and the run is byte for byte the one
    without the feature."""
    if axis_fingerprints == "off":
        return False, "axis fingerprints off (--axis-fingerprints off): the calibration's band steps are not read"
    if axis_klass != "orbitrap":
        return False, "not an Orbitrap batch"
    if mass_axis not in ("auto", "locks"):
        return False, f"--mass-axis {mass_axis}: not the lock-model path"
    if hold is not None:
        return False, f"the axis is held ({hold})"
    if not sample_ids:
        return False, "no sample items"
    return True, None


def _batch_frame(client, sample_ids, polarity, directory, log, *, use_cache: bool = True):
    """The batch's band-step frame from every item's served Orbitrap axis fingerprint
    (io_mascope.fetch_axis_fingerprint; `directory` reads `<directory>/<id>.json`
    instead of the server; `use_cache` False (--axis-fingerprints refresh) reads past
    the cached copy), all or nothing (batch.axisframe.FrameSet.from_documents: every
    item needs a usable document of the batch's polarity and the documents must form
    ONE calibration group). The items are asked in turn until one has no document: the
    frame is then ruled out, so the rest are not asked (each request to a server that
    is down or rate-limiting waits out the SDK's retries) and are recorded as not asked.
    Returns (FrameSet or None, record): the record carries every item's document
    verdict (and why none was served, `fetch`), the groups found, how the documents
    were read (`source`: 'sdk', 'route' for an SDK without the method, 'directory',
    'none'; `refreshed` True when the cache was passed over) and, with no frame,
    `held` -- 'documents unreadable (<exception type>)' when reading them raised
    (`_unread_record`): a document is a reason, never a stop."""
    from peaky.batch import axisframe as AF
    from peaky.io import io_mascope as IO
    source = IO.axis_fingerprint_source(client, directory)
    if source == "route":
        log("[mass-axis] the installed mascope-sdk has no samples.get_axis_fingerprint (mascope-sdk >= "
            "2026.10.28 has it): reading the axis-fingerprint route directly")
    if not use_cache and directory is None:
        log("[mass-axis] axis fingerprints refreshed from the server (--axis-fingerprints refresh): "
            "the cached documents are read again, and every final, readable one served "
            "replaces its copy")
    docs, missing = {}, {}
    first, n_not_asked = None, 0      # the first item with no document rules the frame out
    for sid in sample_ids:
        if first is not None:
            docs[sid] = None
            missing[sid] = f"not asked: item {first} had no document"
            n_not_asked += 1
            continue
        said: list = []
        docs[sid] = IO.fetch_axis_fingerprint(client, sid, directory=directory, log=said.append, use_cache=use_cache)
        said = [line.replace("[axis-fingerprint] ", "") for line in said]
        for line in said:
            log(f"[mass-axis] fingerprint: {line}")
        if docs[sid] is None:
            missing[sid] = said[-1] if said else "no document"
            first = sid
    if n_not_asked:
        log(f"[mass-axis] fingerprint: {n_not_asked} later item(s) not asked: item {first} had no document "
            "and the frame needs every item's")
    try:
        frame, record = AF.FrameSet.from_documents(docs, polarity=polarity)
    except Exception as exc:          # noqa: BLE001 -- a document the reader cannot take holds the frame, not the batch
        frame, record = None, _unread_record(docs, exc)
    record["source"] = source
    if not use_cache:
        record["refreshed"] = True
    for sid, why in missing.items():
        if sid in record["items"]:
            record["items"][sid]["fetch"] = why
            if why.startswith("not asked"):
                record["items"][sid]["why"] = "not asked"
    n_ok, n = record.get("n_usable", 0), len(sample_ids)
    if frame is None:
        log(f"[mass-axis] axis fingerprints: {n_ok} of {n} items usable; no frame: {record.get('held')}")
    else:
        g = record["groups"][0] if record.get("groups") else {}
        log(f"[mass-axis] axis fingerprints: {n_ok} of {n} items usable, one calibration group "
            f"({g.get('n_measured')} measured bands of {g.get('n_bands')}, largest band step "
            f"{g.get('h_max_ppm')} ppm, edge zone {(g.get('grid') or {}).get('zone_khz')} kHz)")
    return frame, record


def _unread_record(docs: dict, exc: Exception) -> dict:
    """The build record when FrameSet.from_documents raised on the served documents
    (load_document refuses every malformed document it knows of; this is the backstop):
    no frame, every item unusable, a served document's status and sha1 kept (the run
    records that it was read), `held` naming the exception's type only."""
    from peaky.batch import axisframe as AF
    items = {}
    for sid, doc in docs.items():
        status = doc.get("status") if isinstance(doc, dict) else None
        items[str(sid)] = {"usable": False, "status": status if isinstance(status, str) else None,
                           "mode_id": None, "sha1": AF.document_sha1(doc) if isinstance(doc, dict) else None,
                           "notes": [], "why": "no document served" if doc is None else "not read"}
    return {"items": items, "n_usable": 0, "n_items": len(docs), "policy": AF.OUTSIDE_POLICY,
            "n_groups": 0, "groups": [], "held": f"documents unreadable ({type(exc).__name__})"}


#: gate (e): the frame is held when the W fit's held-out error passes this multiple of the raw fit's
FRAME_QUALITY_CV_RATIO = 1.5


def _frame_path(ts, frame, frame_record, model_raw, caller_hold, raw_hold, info, polarity, reagent_elements, log):
    """The band-step frame in front of the lock model (batch.axisframe), tried AFTER the
    raw fit, which stays the fallback: the series in the W frame (every item's band
    steps taken out), the lock model fitted there UNCHANGED (`_lock_model`), today's
    cap on the W model, then the gate -- (a) a W step beside a grid edge, (b) a
    residual lock step across an edge, (c) a verdict the frame may not be applied
    under (axisframe.gate), (d) REACH: the W model's applied scope shorter than the
    raw model's by more than one band width at either end, (e) QUALITY: the W fit's
    held-out error above FRAME_QUALITY_CV_RATIO x the raw fit's (both finite). Every
    rule passing, the composite (frame + W model) is applied per item inside the W
    model's scope and `info` describes it (`model` 'frame', `scope_mz` the W scope);
    under the W verdict axis_ok (nothing smooth to correct) the W model is the W fit's
    own lock model set to zero (axisframe.scope_model): the band steps alone, inside the
    W fit's lock domains, never beyond them. Any failure holds the frame
    (info['frame']['held'] names the rule) and returns None, today's path then
    standing. Both fits are recorded (info['frame']['fits']). A hold from the caller
    (a pool of several batches, server-side scoring) holds the frame too; the raw
    model's own cap hold (`raw_hold`) does not -- the frame may be what makes the
    smooth part correctable."""
    from peaky.batch import axisframe as AF
    fr: dict = {"policy": frame.policy, "n_items": len(frame.items), "n_groups": len(frame.groups)}
    if frame_record:
        fr["source"] = frame_record.get("source")
        fr["documents"] = frame_record.get("items")
        if frame_record.get("refreshed"):
            fr["refreshed"] = True
    fr["groups"] = list(frame.groups)
    info["frame"] = fr

    def held(why):
        fr["held"] = why
        log(f"[mass-axis] frame NOT applied: {why}")
        return None

    if caller_hold is not None:
        return held(caller_hold)
    try:
        tsW = frame.to_frame(ts)
    except Exception as exc:          # noqa: BLE001 -- a diagnostic never stops the batch
        return held(f"the frame could not map the series ({type(exc).__name__}: {exc})")
    per = frame.stats.get("frame", {})
    it0 = next(iter(frame.items.values()))
    d_lo = min((p["d_ppm"]["min"] for p in per.values() if p["d_ppm"]["min"] is not None), default=0.0)
    d_hi = max((p["d_ppm"]["max"] for p in per.values() if p["d_ppm"]["max"] is not None), default=0.0)
    log(f"[mass-axis] frame: one calibration group over {len(frame.items)} spectra, {len(it0.d)} bands "
        f"(k {it0.k0}-{it0.k1}, {int(it0.measured.sum())} measured), edge zone {it0.zone_khz:.3f} kHz; band "
        f"steps of {d_lo:+.2f}..{d_hi:+.2f} ppm taken out of {sum(p['n_moved'] for p in per.values())} peaks "
        f"({sum(p['n_edge_ambiguous'] for p in per.values())} in an edge zone, "
        f"{sum(p['n_unmeasured_band'] for p in per.values())} on unmeasured bands); fitting the lock model "
        "in the W frame")
    infoW: dict = {"applied": False, "verdict": None}
    modelW, doneW = _lock_model(tsW, polarity, reagent_elements, infoW, log)
    locksW = infoW.pop("_locks_table", None)
    holdW = None
    if modelW is not None:
        modelW, holdW = _cap_lock_model(modelW, infoW, None, log)
    fr["fits"] = {"raw": _fit_summary(info, model_raw), "W": _fit_summary(infoW, modelW)}
    if not doneW:
        return held(f"no lock model in the W frame ({(infoW.get('locks') or {}).get('why')})")
    if holdW is not None:
        return held(f"the W model: {holdW}")
    inner = modelW
    if modelW is None and infoW.get("verdict") == "axis_ok":
        # nothing smooth to correct: the band steps alone, but only where the W fit saw locks
        inner = AF.scope_model(infoW.get("wave"), infoW.get("scope_mz"))
        if inner is None:
            return held("the W fit's verdict is axis_ok but it records no lock scope to bound the band steps")
    composite = frame.with_inner(inner)
    g = AF.gate(modelW, infoW, locksW, composite)
    failed = list(g.get("failed") or [])
    why = g.get("why")
    # (d) reach: the frame must not shorten what today's model would have corrected
    lo_w, hi_w = (float(x) for x in composite.mz_range)
    raw_applied = model_raw is not None and raw_hold is None
    d_rec: dict = {"ok": True, "raw_applied": raw_applied, "raw_scope_mz": None, "W_scope_mz": [lo_w, hi_w]}
    if raw_applied:
        lo_r, hi_r = (float(x) for x in model_raw.mz_range)
        w_lo = float(np.asarray(it0.band_width_at(np.array([lo_r])))[0])
        w_hi = float(np.asarray(it0.band_width_at(np.array([hi_r])))[0])
        d_rec.update(raw_scope_mz=[lo_r, hi_r], band_width_mz={"at_lo": round(w_lo, 3), "at_hi": round(w_hi, 3)})
        short = []
        if hi_w < hi_r - w_hi:
            short.append(f"the upper end {hi_w:.1f} against {hi_r:.1f} (band {w_hi:.1f} wide there)")
        if lo_w > lo_r + w_lo:
            short.append(f"the lower end {lo_w:.1f} against {lo_r:.1f} (band {w_lo:.1f} wide there)")
        if short:
            d_rec["ok"] = False
            failed.append("d")
            why = why or ("the W model reaches less than the raw model by more than one band: "
                          + "; ".join(short))
    g["d"] = d_rec
    # (e) quality: the frame must beat nothing
    cv_raw = (info.get("locks") or {}).get("cv_ppm")
    cv_w = (infoW.get("locks") or {}).get("cv_ppm")
    e_rec: dict = {"ok": True, "cv_raw_ppm": cv_raw, "cv_W_ppm": cv_w, "ratio_max": FRAME_QUALITY_CV_RATIO}
    if (cv_raw is not None and cv_w is not None and np.isfinite(cv_raw) and np.isfinite(cv_w)
            and cv_w > FRAME_QUALITY_CV_RATIO * cv_raw):
        e_rec["ok"] = False
        failed.append("e")
        why = why or (f"the W fit's held-out error {cv_w} ppm exceeds {FRAME_QUALITY_CV_RATIO:g} x the raw "
                      f"fit's {cv_raw} ppm")
    g["e"] = e_rec
    g["failed"] = sorted(set(failed))
    g["passed"] = not g["failed"]
    g["why"] = None if g["passed"] else why
    fr["gate"] = g
    if not g["passed"]:
        return held(f"gate ({', '.join(g['failed'])}): {why}")
    # apply the composite per item
    info["verdict"] = infoW["verdict"]
    n_moved = sum(p["n_moved"] for p in per.values())
    if modelW is None:
        where = (f"per sample item: the calibration's band steps alone inside the W fit's lock range m/z "
                 f"{lo_w:.0f}-{hi_w:.0f} (axis_ok: no smooth correction; {n_moved} peaks moved in the W frame); "
                 "outside it left as is")
    else:
        where = (f"per sample item: the calibration's band steps taken out ({n_moved} peaks moved), then the "
                 f"lock model fitted in the W frame inside m/z {lo_w:.0f}-{hi_w:.0f} ({len(modelW.segments)} "
                 "segment(s)); outside its scope left as is")
    out = _apply_axis(ts, composite, info, where, log)
    info.pop("clipped_from", None)      # the raw model's cut is recorded under frame.fits.raw
    info.update(model="frame", wave=composite.as_dict(), locks=infoW.get("locks"), scope_mz=[lo_w, hi_w],
                max_abs_ppm=round(composite.max_abs_ppm(), 3),
                inner={"model": None if modelW is None else "locks", "verdict": infoW.get("verdict"),
                       "max_abs_ppm": infoW.get("max_abs_ppm"), "scope_mz": infoW.get("scope_mz"),
                       "clipped_from": infoW.get("clipped_from"), "locks": _fit_summary(infoW, modelW)})
    if locksW is not None and len(locksW):
        info["_locks_table"] = locksW.assign(frame="W")
    info["_frame_table"] = _frame_table(frame)
    fr["held"] = None
    fr["items"] = {}
    for sid, it in composite.items.items():
        st = per.get(sid, {})
        m = it.meta
        fr["items"][sid] = {
            "sample_file_id": (m.get("item") or {}).get("sample_file_id"), "mode_id": m.get("mode_id"),
            "document_sha1": m.get("document_sha1"),
            "grid": {"period_khz": it.period, "phase_khz": it.phase, "zone_khz": it.zone_khz,
                     "document": m.get("document_grid")},
            "n_bands": int(len(it.d)), "n_measured": int(it.measured.sum()),
            "n_interp": int(len(it.d) - it.measured.sum()),
            "d_min_ppm": (st.get("d_ppm") or {}).get("min"), "d_max_ppm": (st.get("d_ppm") or {}).get("max"),
            "flags": m.get("mode_flags"), "grid_weak": m.get("grid_weak"), "lock": m.get("lock"),
            "n_peaks": st.get("n_peaks"), "n_moved": st.get("n_moved"),
            "n_unmeasured_band": st.get("n_unmeasured_band"), "n_edge_ambiguous": st.get("n_edge_ambiguous")}
    return out


def measure_axis(ts, reagent: str, klass: str | None, *, hold: str | None = None,
                 mode: str = "auto", polarity: str = "-", reagent_elements=(), log=print,
                 frame=None, frame_record: dict | None = None, context=None):
    """The batch's m/z axis and the correction it prescribes. Returns (ts, info, table):

      * `ts` -- the time series with `mz` corrected where the correction reaches
        and the ppm removed in AXIS_COL, when it was applied; else as given;
      * `info` -- the JSON-safe record batch_summary['mass_axis'] keeps (`model`
        'locks', 'frame' or 'reference', the verdict, the model and its scope, how
        many peaks moved and by how much, or why nothing was applied: `held`);
        info['_locks_table'] (popped by the caller) holds every lock and
        info['_frame_table'] (likewise) the frame's band table when one was applied;
      * `table` -- the per-reference-ion probe table, None when not probed.

    On an Orbitrap, 'auto' and 'locks' model the axis from the batch's own peaks
    (batch.axislock: calibration-free locks, a smoothing spline, the steps the
    instrument's axis takes); it is applied when it predicts held-out locks to
    within half the raw error and its largest correction (or the locks' raw
    median) reaches LOCK_APPLY_PPM (0.4 ppm) -- a correction under 1 ppm only when
    held-out locks sit within half of it (LOCK_SMALL_CV_SHARE), and such a model
    carries the axis at its first / last lock (read off its end locks) into the scoring centre of the
    lines up to EDGE_CARRY_DA beyond them (`info['edge_carry']`; no m/z moves). 'auto' falls back
    to the reagent's reference ions (batch.massqc, the instrument's own rules)
    only when the locks could not build a model; 'reference' goes there directly,
    and a TOF always does -- where its m/z is corrected by the TOF axis fitted on every
    usable reference ion (batch.tofaxis; `_apply_tof_axis`), not by massqc's wave.

    `frame` (a batch.axisframe.FrameSet built from every item's served axis
    fingerprint, one calibration group) puts the calibration's band steps in front
    of the lock model: the raw fit is made first and stays the fallback, then the
    lock model is fitted again on the series in the W frame and, when the gate
    passes (`_frame_path`: no step left at a grid edge, no residual step across one,
    a predictive verdict, no shorter reach, no worse held-out error), the composite
    of the frame and the W model is applied per item (`model` 'frame';
    info['frame'] records the group, the items, both fits and the gate); otherwise
    the frame is held (info['frame']['held']) and today's path stands. The frame
    is tried only in the lock-model path of an Orbitrap. `frame_record` is what
    building the frame found (FrameSet.from_documents' record): with no frame it is
    recorded as info['frame'] (its `held` says why none was built; the per-document
    verdicts under `documents`) when at least one item's document was SERVED,
    whatever its status -- the only key a run that read a document adds to a run that
    did not; a run served nothing (a 404 from an older server, no connection and no
    cached copy, no file in `axis_fingerprint_dir`) records nothing and is byte for byte the run
    without the feature (its log says what was looked for).

    Not measured (info['skipped']) without a time series or an instrument class,
    or -- reference path -- without a reference table for the reagent or when the
    probe fails; the measurement never stops a batch. Measured but NOT applied
    (info['held']) when the caller holds it (`hold`: server-side
    scoring; a pool of several batches), or when the correction would exceed the
    model's cap (LOCK_MAX_CORRECTION_PPM / massqc.MAX_CORRECTION_PPM; a lock model
    whose walk segments alone pass it has those stretches cut and the rest applied)."""
    out, info, table = _measure_axis(ts, reagent, klass, hold=hold, mode=mode, polarity=polarity,
                                     reagent_elements=reagent_elements, log=log, frame=frame,
                                     frame_record=frame_record, context=context)
    if "frame" not in info:
        if frame is not None:
            info["frame"] = dict(_frame_build_record(frame_record),
                                 held="the frame applies in the lock-model path of an Orbitrap batch "
                                      "(mode auto / locks) only")
        elif frame_record is not None and _documents_served(frame_record):
            info["frame"] = _frame_build_record(frame_record)
    return out, info, table


def _fit_tof_axis(probe_ts, reagent, table, tol, info, log, context=None) -> None:
    """The evidence windows' TOF axis (batch.tofaxis), fitted on the reference-ion probe the
    batch was just measured with -- every usable reference ion, not only the anchors -- plus,
    on a bromide batch, the nitrate core a dual-reagent instrument carries over. Recorded as
    info['tof_axis'] (and the per-ion table as info['_tof_axis_table'] for tables/tof_axis.csv);
    it moves no m/z.

    Then the batch's own peaks extend it (batch.tofselfcal, with the run's ``context`` profile:
    without one nothing runs): a ladder self-calibration that REPLACES the reference axis only when
    its adoption guard passes; its record is info['tof_selfcal'] either way (and its calibrants
    info['_tof_selfcal_table'] for tables/tof_selfcal.csv). Not adopted, info['tof_axis'] is the
    reference axis's record, byte for byte."""
    from peaky.batch import massqc as MQ
    from peaky.batch import tofaxis as TA
    t = table.assign(source="reagent")
    extra = TA.probe_extra(reagent)
    if extra is not None:
        try:
            x, _ = MQ.run(probe_ts, extra, tol_ppm=tol, tof=True, per_instrument=True)
            t = pd.concat([t, x.assign(source=TA.CARRY_SOURCE)], ignore_index=True)
        except Exception as exc:      # noqa: BLE001 -- a diagnostic never stops the batch
            log(f"[tof-axis] the carry-over probe failed ({type(exc).__name__}); the reagent's own ions only")
    ax, tt = TA.fit_from_table(t)
    info["_tof_axis_table"] = tt
    carry = TA.carryover(tt, reagent)
    if carry:
        log(f"[tof-axis] the batch carries the {carry['reagent']} reagent over: NO3- in "
            f"{carry['occurrence']:.0%} of the spectra, {carry['n_clusters']} of its clusters located -> "
            f"{carry['adduct']} counts among the evidence levels' mass competitors")
    carry_rec = {"carryover": carry} if carry else {}
    if context is not None:
        from peaky.batch import tofselfcal as SC
        try:
            sax, srec, stab = SC.run(probe_ts, ax, tt, context=context, reagent=reagent, log=log)
        except Exception as exc:      # noqa: BLE001 -- a refinement never stops the batch: the reference axis stands
            sax, srec, stab = None, {"version": SC.__version__, "adopted": False,
                                     "why": f"self-calibration failed ({type(exc).__name__}: {exc})"}, None
            log(f"[tof-selfcal] {srec['why']}")
        info["tof_selfcal"] = srec
        if stab is not None and len(stab):
            info["_tof_selfcal_table"] = stab
        if sax is not None:
            info["tof_axis"] = {"fitted": True, **sax.as_dict(), **carry_rec}
            log(f"[tof-axis] SELF-CALIBRATED ({sax.form}): {float(sax.centre(200.0)):+.2f} / "
                f"{float(sax.centre(300.0)):+.2f} / {float(sax.centre(400.0)):+.2f} ppm at m/z 200 / 300 / 400; "
                f"sigma {sax.sigma:.2f} ppm on {sax.n} ions, m/z {sax.first:.0f}-{sax.last:.0f}, continued "
                f"<= {sax.cont_da:g} Da beyond at <= {sax.slope_cap:g} ppm/Da")
            return
    if ax is None:
        info["tof_axis"] = {"fitted": False, "version": TA.__version__,
                            "reason": f"fewer than {TA.MIN_IONS_FEW} usable reference ions", **carry_rec}
        log(f"[tof-axis] not fitted: fewer than {TA.MIN_IONS_FEW} usable reference ions")
        return
    info["tof_axis"] = {"fitted": True, **ax.as_dict(), **carry_rec}
    shape = (f"{ax.a:+.2f} ppm to m/z {ax.m0:.0f}, then {ax.s:+.3f} ppm/Da" if ax.model == "hinge"
             else f"{ax.a:+.2f} ppm flat")
    log(f"[tof-axis] {shape}; sigma {ax.sigma:.2f} ppm on {ax.n} reference ions, m/z {ax.first:.0f}-{ax.last:.0f} "
        f"(beyond it: extrapolated)")


def _apply_tof_axis(ts, info, table, hold, log):
    """A TOF batch's m/z corrected by its fitted axis (batch.tofaxis: a constant or a hinge over every usable
    reference ion -- not massqc's anchor-tier wave, which a TOF holds): the time series here, every scored sample's
    peaks through info['wave'] (io.set_axis_correction); beyond the fitted span the correction holds its end value
    (TofAxis.predict). Held when the caller holds it (`hold`), when its largest
    centre over the span is under tofaxis.MIN_APPLY_PPM (nothing to correct) or above MAX_APPLY_PPM, when its sigma
    is above MAX_APPLY_SIGMA_PPM (reference ions scattered that far agree on no axis: a field nitrate TOF's read
    +-10-26 ppm about any centre), and when no axis was fitted. Once applied the evidence windows read the RESIDUAL axis (info['tof_axis']: centred at 0, the same
    spread, span and growth; the applied one under 'applied'). Returns (ts, info, table)."""
    from peaky.batch import tofaxis as TA
    rec = info.get("tof_axis") or {}
    if not rec.get("fitted"):
        info["held"] = "no TOF axis fitted: the m/z stays as measured"
        log(f"[mass-axis] TOF axis NOT applied: {info['held']}")
        return ts, info, table
    ax = TA.TofAxis.from_dict(rec)
    # a self-calibrated axis moves m/z beyond its span too (its capped continuation): judged over the batch's range
    rng = ((float(np.nanmin(ts["mz"])), float(np.nanmax(ts["mz"]))) if ax.form and ts is not None and len(ts)
           else None)
    peak = ax.peak_ppm(rng)
    info.update(wave=ax.as_dict(), scope_mz=[ax.first, ax.last], max_abs_ppm=round(peak, 3))
    held = hold
    if held is None and peak < TA.MIN_APPLY_PPM:
        held = f"the TOF axis's largest centre over its span is {peak:.2f} ppm, under {TA.MIN_APPLY_PPM:g}: nothing to correct"
    if held is None and peak > TA.MAX_APPLY_PPM:
        held = (f"the TOF axis's centre reaches {peak:.1f} ppm, above {TA.MAX_APPLY_PPM:g}: beyond any offset a "
                "reference ion is used at")
    if held is None and ax.sigma > TA.MAX_APPLY_SIGMA_PPM:
        held = (f"the TOF axis's sigma is {ax.sigma:.1f} ppm, above {TA.MAX_APPLY_SIGMA_PPM:g}: its reference ions "
                "agree on no axis")
    if held is not None:
        info["held"] = held
        log(f"[mass-axis] TOF axis NOT applied: {held}")
        return ts, info, table
    where = ("at every m/z (a constant)" if ax.K == 0 else
             f"by its self-calibrated {ax.form} form inside m/z {ax.first:.0f}-{ax.last:.0f}, continued at most "
             f"{ax.cont_da:g} Da beyond at <= {ax.slope_cap:g} ppm/Da and then held" if ax.form else
             f"by its hinge inside m/z {ax.first:.0f}-{ax.last:.0f}, held at its end values beyond (positions there "
             "read extrapolated)")
    ts = _apply_axis(ts, ax, info, where, log)
    info["tof_axis"] = {"fitted": True, **ax.residual().as_dict(), "applied": ax.as_dict(),
                        **({"carryover": rec["carryover"]} if rec.get("carryover") else {})}
    return ts, info, table


def _tof_error_model(cfg, ts, axis_info, ref_table, rp, log) -> dict | None:
    """The TOF batch's mass-error model (assignment.tof_error), stamped on the cfg every per-file run copies
    (PassConfig.tof_error: the gate, the scorer and the TOF grid read it) -- its record for
    batch_summary['gate']['tof_error'], or None off a TOF-class batch (no key: byte for byte as before). k is measured
    on the batch's time series (the axis-corrected m/z, the peak width from the batch's width model `rp`), s_ion is
    the leave-one-out sigma of the applied axis's calibrants (the self-calibrants', else the reference ions' of
    `ref_table`). Without either, or on a signal-to-noise column that does not track height, the record says why and
    cfg.tof_error stays None."""
    if getattr(cfg, "instrument_class", None) != "tof":
        return None
    from peaky.assignment import tof_error as TE
    cfg.tof_error = None
    k_rec, ok, rho = None, False, float("nan")
    try:
        if ts is not None and len(ts) and rp is not None and "signal_to_noise" in ts.columns:
            ok, rho = TE.snr_tracks_height(ts)
            k_rec = TE.estimate_k(ts, lambda m: rp.fwhm(m) / m * 1e6)
    except Exception as exc:      # noqa: BLE001 -- a diagnostic never stops the batch: no model, as before
        k_rec = {"k": None, "why": f"the k estimate failed ({type(exc).__name__}: {exc})"}
    if k_rec is None:
        k_rec = {"k": None, "why": ("no batch time series with a signal-to-noise column" if rp is not None
                                    else "no peak-width model (the isolation test needs the line width)")}
    # the cap keeps the gate's pattern band inside the TOF grid the scorer proposes from (tof_error.model_cap)
    model, rec = TE.build(k_rec, axis_info, ref_table, snr_ok=ok, snr_rho=rho, z_accept=cfg.cal_z_accept,
                          z_pattern=cfg.cal_z_pattern, grid_ppm=getattr(cfg, "tof_search_ppm", None))
    cfg.tof_error = model
    if model is None:
        log(f"[tof-error] no S/N-aware TOF error model: {rec['why']} -- the gate judges every reading at its "
            "calibrated sigma, as before")
        return rec
    c = rec["centroid"]
    log(f"[tof-error] centroid k = {c['k']:.1f} ppm*sqrt(S/N) (bootstrap {c['k_lo']:.1f}-{c['k_hi']:.1f}) on "
        f"{c['n_readings']} isolated repeat readings ({c['n_links']} links, {c['n_spectra']} spectra); s_ion = "
        f"{model['s_ion']:.2f} ppm ({rec['s_ion_source']}, {rec['n_calibrants']} calibrants); cap "
        f"{model['cap']:g} ppm -> gate sigma max(calibrated, min(cap, sqrt(s_ion^2 + g^2 + k^2/SNR))) at S/N >= "
        f"{model['snr_min']:.1f}: " + ", ".join(f"{v:.2f} @S/N {s}" for s, v in rec["sigma_at_snr"].items()
                                                if v is not None))
    return rec


def _axis_context(context, log, *, reagent_profile=None, adducts=None):
    """The context profile the TOF self-calibration enumerates (batch.tofselfcal), or None (it then does not run):
    the run profile a TOF file judges its formulas on -- the named built-in context with the run-level switches
    `assign.run_context_profile` turns on for this reagent and these channels on a TOF-class axis (the strict C3-C4
    small-acid band on a negative-mode run; never the NOx skeleton readings, which are Orbitrap-only). The
    self-calibration runs only on a TOF batch, so the class is 'tof'; the trace-first flag changes no switch there.
    The band's neutrals join the competitor set (tofselfcal._band_covers): a peak the run may read as a small acid
    is not unique by its mass."""
    from peaky.chem import contexts as _X
    try:
        if not context:
            return None
        if reagent_profile is None and adducts is None:
            return _X.as_profile(context)
        from peaky.assignment import assign as _A
        return _A.run_context_profile(context, reagent_profile=reagent_profile, adducts=adducts,
                                      instrument_class="tof", trace_sample=False)
    except (KeyError, ValueError) as exc:
        log(f"[tof-selfcal] context {context!r} not resolved ({exc}): no self-calibration")
        return None


def _axis_trend_owner(axis_info: dict | None) -> str | None:
    """'tof_axis' when the batch APPLIED an m/z-dependent TOF axis (a hinge, a line, a self-calibrated form):
    that axis owns the m/z-dependent centre, so no file fits masscal's ppm = a + b*1000/mz trend on top of it
    (passes.calibrate) -- the two would correct one trend twice. None otherwise (Orbitrap, a constant, nothing
    applied): byte for byte as before."""
    info = axis_info or {}
    applied = (info.get("tof_axis") or {}).get("applied")
    if not info.get("applied") or not applied:
        return None
    from peaky.batch import tofaxis as TA
    return "tof_axis" if TA.TofAxis.from_dict(applied).K > 0 else None


def _documents_served(frame_record) -> bool:
    """Whether FrameSet.from_documents' record holds at least one SERVED document (a
    status was read off it, usable or not): the condition for recording the record. A
    run that was served nothing adds no key (byte identity with a run without the
    feature)."""
    items = (frame_record or {}).get("items") or (frame_record or {}).get("documents") or {}
    return any(isinstance(rec, dict) and (rec.get("status") is not None or rec.get("sha1"))
               for rec in items.values())


def _frame_build_record(frame_record) -> dict:
    """FrameSet.from_documents' record as batch_summary['mass_axis']['frame'] carries it:
    the per-document verdicts (usable, status, sha1, notes, why, how fetched) under
    `documents`, the key the applied record uses too (`items` there is the per-item
    FRAME record), so every reader finds them in one place."""
    rec = dict(frame_record or {})
    if "items" in rec:
        rec["documents"] = rec.pop("items")
    return rec


def _measure_axis(ts, reagent, klass, *, hold, mode, polarity, reagent_elements, log, frame, frame_record,
                  context=None):
    from peaky.batch import massqc as MQ
    from peaky.chem import reference_ions as RI

    info: dict = {"applied": False, "verdict": None}

    def _skip(why):
        info["skipped"] = why
        log(f"[mass-axis] not measured: {why}")
        return ts, info, None

    if ts is None or not len(ts):
        return _skip("no batch time series")
    if not {"sample_item_id", "mz", "height"} <= set(ts.columns):
        return _skip("the time series lacks sample_item_id / mz / height")
    if klass not in ("orbitrap", "tof"):
        return _skip("instrument class unknown (no peak-width model)")
    tof = klass == "tof"

    if not tof and mode in ("auto", "locks"):
        log(f"[mass-axis] modelling the axis from the batch's own peaks "
            f"({ts['sample_item_id'].nunique()} spectra, {klass}, polarity {polarity})")
        model, done = _lock_model(ts, polarity, tuple(reagent_elements or ()), info, log)
        caller_hold = hold
        if model is not None:
            model, hold = _cap_lock_model(model, info, hold, log)
        if frame is not None:
            # the raw fit first, then the frame: the composite when the gate passes,
            # else the raw fit stands (its hold, its verdict, its reference fallback)
            raw_info = dict(info)
            try:
                framed = _frame_path(ts, frame, frame_record, model, caller_hold, hold, info, polarity,
                                     tuple(reagent_elements or ()), log)
            except Exception as exc:      # noqa: BLE001 -- the frame is a refinement: its failure leaves the raw fit
                info.clear()
                info.update(raw_info)
                info["frame"] = dict(_frame_build_record(frame_record),
                                     held=f"the frame path failed ({type(exc).__name__}: {exc})")
                log(f"[mass-axis] frame NOT applied: {info['frame']['held']}")
                framed = None
            if framed is not None:
                return framed, info, None
        if done or mode == "locks":
            if model is None:
                return ts, info, None
            if hold is not None:
                info["held"] = hold
                log(f"[mass-axis] {info['verdict']} NOT applied: {hold}")
                return ts, info, None
            lo, hi = model.mz_range
            ts = _apply_axis(ts, model, info, f"inside m/z {lo:.0f}-{hi:.0f} "
                             f"({len(model.segments)} segment(s)); outside them -- below the first "
                             "lock, above the last, in the gaps between segments -- left as is", log)
            return ts, info, None
        log("[mass-axis] falling back to the reagent's reference ions")

    try:
        refs = RI.get(reagent)
    except KeyError:
        return _skip(f"no reference-ion table for reagent {reagent!r}")
    tol = MQ.member_ppm(tof)
    probe_ts = ts
    if "datetime_utc" not in ts.columns:
        # the times feed only the drift statistics; the spectra's order stands in
        order = {s: i for i, s in enumerate(pd.unique(ts["sample_item_id"]))}
        probe_ts = ts.assign(datetime_utc=pd.Timestamp("2000-01-01", tz="UTC")
                             + pd.to_timedelta(ts["sample_item_id"].map(order), unit="h"))
    log(f"[mass-axis] probing {len(refs)} {reagent} reference ions in "
        f"{ts['sample_item_id'].nunique()} spectra ({klass}, membership +-{tol:g} ppm)")
    try:
        table, v = MQ.run(probe_ts, refs, tol_ppm=tol, tof=tof, per_instrument=True)
    except Exception as exc:      # noqa: BLE001 -- a diagnostic never stops the batch
        return _skip(f"the reference-ion probe failed ({type(exc).__name__}: {exc})")
    MQ.report(table, v, log=lambda s: log(s.replace("[mass-qc]", "[mass-axis]")))
    info.update(model="reference", instrument=klass, verdict=v.get("verdict"),
                remedy=v.get("remedy"), qc=v)
    if tof:
        _fit_tof_axis(probe_ts, reagent, table, tol, info, log, context=context)
        return _apply_tof_axis(ts, info, table, hold, log)
    fit = MQ.correction(v)
    if fit is None:
        log(f"[mass-axis] axis left as measured (verdict {v.get('verdict')})")
        return ts, info, table
    lo, hi = (float(x) for x in fit.mz_range)
    grid = np.linspace(lo, hi, 200)
    peak = float(np.nanmax(np.abs(fit.predict(grid, extrapolate=True))))
    held = hold
    if held is None and peak > MQ.MAX_CORRECTION_PPM:
        held = (f"the correction reaches {peak:.1f} ppm, above {MQ.MAX_CORRECTION_PPM:g}: "
                "a broken calibration to fix at the instrument, not a residual to model")
    info.update(wave=fit.as_dict(), scope_mz=[lo, hi], max_abs_ppm=round(peak, 3))
    if held is not None:
        info["held"] = held
        log(f"[mass-axis] {v.get('verdict')} NOT applied: {held}")
        return ts, info, table
    where = ("at every m/z (a constant)" if int(fit.K) == 0 else
             f"inside m/z {lo:.0f}-{hi:.0f}; outside it the shape is unmeasured and the "
             "axis is left as is")
    ts = _apply_axis(ts, fit, info, where, log)
    return ts, info, table


def scoring_centres(scorings: dict) -> dict:
    """batch_summary['scoring_centres'] from the per-file scoring snapshots
    (`pattern_scoring`): `by_mu_source` (files per centre source: `fitted` anchors,
    the batch's `axis`, a `self`-centre, a `trend`, `inherited`, `assumed_zero`;
    `unrecorded` for a file with no snapshot) and `self` (`{sample id: centre ppm}`
    of the files scored at their self-centre). A self-centred file whose own
    calibration then accepted a mass trend was scored at the trend: it counts as
    `trend` and is not listed (its per-file `self_centre` keeps the measurement).
    The merge does not read the self-centre: it aligns the files on their
    pre-calibration offset (`per_file.offset_ppm`, io_mascope.estimate_offset)."""
    by: dict = {}
    own: dict = {}
    for sid, snap in (scorings or {}).items():
        src = (snap or {}).get("mu_source") or "unrecorded"
        by[src] = by.get(src, 0) + 1
        if src == "self":
            own[sid] = (snap or {}).get("mu_ppm")
    return {"by_mu_source": dict(sorted(by.items())), "self": own}


def _reparsed(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """`frame` as a reader of its CSV sees it (written and re-read with the
    parser a post-hoc re-level uses), so the in-run evidence level and a re-level
    of the run dir read the same values."""
    if frame is None:
        return None
    import io as _io
    return pd.read_csv(_io.StringIO(frame.to_csv(index=False)), low_memory=False)


def _levels_mass_axis(axis_info: dict | None) -> dict:
    """The mass-axis record the evidence levels read (`levels.context.tof_axis_of`): the batch's fitted TOF axis
    (batch.tofaxis), else nothing -- without it a TOF batch's levels read NA. Without a TOF axis, the lock
    model's record (levels.lockreach.SUMMARY_KEYS: the lock reach and edge carry the scorer used)."""
    rec = (axis_info or {}).get("tof_axis")
    if rec or not (axis_info or {}).get("wave"):
        return {"tof_axis": dict(rec)} if rec and rec.get("fitted") else {}
    return {k: copy.deepcopy(v) for k, v in axis_info.items() if k in _LR.SUMMARY_KEYS}


def _ts_for_levels(ts: pd.DataFrame | None) -> pd.DataFrame | None:
    """The stamped batch time series as the evidence level reads it from the
    run's per_file/_batch_ts.parquet: its level columns, through a parquet
    round trip (the same dtypes a post-hoc re-level reads)."""
    if ts is None:
        return None
    from peaky.assignment.levels import context as _CX
    cols = [c for c in _CX.TS_COLUMNS if c in ts.columns]
    import io as _io
    try:
        buf = _io.BytesIO()
        ts[cols].to_parquet(buf)
        buf.seek(0)
        return pd.read_parquet(buf)
    except Exception:  # noqa: BLE001 -- no parquet engine: the frame itself
        return ts[cols].copy()


def _instrument_of(rp) -> tuple:
    """(class or None, R at m/z 200 or None) of the batch's width model."""
    from peaky.assignment import evidence as EV
    if rp is None:
        return None, None
    klass, _fw = EV.instrument(rp)
    try:
        r = float(rp.r_at(200.0))
    except Exception:  # noqa: BLE001
        r = float("nan")
    return klass, (round(r, 1) if np.isfinite(r) else None)


def _run_dir_of(path: str) -> str | None:
    """The batch run directory a --corroborate source names (the dir itself, or
    the one run an out-dir holds); None for a ledger CSV or anything else."""
    path = os.path.expanduser(str(path).rstrip("/"))
    if not os.path.isdir(path):
        return None
    if os.path.isfile(os.path.join(path, "batch_summary.json")) and os.path.isdir(os.path.join(path, "per_file")):
        return path
    inner = [os.path.join(path, d) for d in sorted(os.listdir(path))]
    runs = [d for d in inner if os.path.isfile(os.path.join(d, "batch_summary.json"))
            and os.path.isdir(os.path.join(d, "per_file"))]
    return runs[0] if len(runs) == 1 else None


def _corroborate_partners(sources, *, log=print) -> tuple[dict, dict, object]:
    """The evidence scale's other-source partners from the --corroborate
    sources (D9): each Orbitrap-class RUN DIR levelled once by the scale with
    no partners of its own, `evidence.partners_from` taken under the run dir's
    name. A TOF-class or class-less run dir, a ledger CSV or a merged-only
    source gives none (its levels would be NA, or it carries no run context),
    nor does an Orbitrap run dir none of whose files is calibrated (no run
    window: its pairs carry no level), or whose reagent profile or context this
    process does not know (`evidence.partner_source_problem`): logged and skipped. A TOF-class run dir is read as
    the same instrument's other reagent channel on the same air (`levels.sameair.SameAir`: the first one; the
    caller asserts the same air): the TOF test set registers its axis on it and reads its cross fact. Returns
    (partners, {source label: n neutrals}, the same-air partner or None)."""
    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import routes as _RT
    from peaky.assignment.levels import sameair as _SA
    parts, counts, same_air = [], {}, None
    for src in sources or []:
        run = _run_dir_of(src)
        label = os.path.basename(os.path.expanduser(str(src).rstrip("/")))
        if run is None:
            log(f"[assign_batch] --corroborate {label}: not a batch run dir -- feeds the merge vote only, "
                "no other-source partners")
            continue
        klass = EV.instrument(EV.source_resolution(run))[0]
        if klass == "tof":
            if same_air is not None:
                log(f"[assign_batch] --corroborate {label}: a second TOF run dir -- only the first ({same_air.name}) "
                    "is read as the same-air partner")
                continue
            try:
                same_air = _SA.SameAir.from_run_dir(run)
            except (OSError, ValueError, KeyError) as e:
                log(f"[assign_batch] --corroborate {label}: TOF run dir unreadable as a same-air partner ({e})")
                continue
            log(f"[assign_batch] --corroborate {label}: TOF -- the same-air partner of a TOF batch "
                f"({same_air.reagent}, {len(same_air.series)} series; levels "
                f"{'read' if same_air.levels is not None else 'absent'}); no other-source partners")
            continue
        if klass != "orbitrap":
            log(f"[assign_batch] --corroborate {label}: instrument class {klass or 'unknown'} -- its evidence "
                "levels are NA, so it gives no other-source partners (the merge vote still reads it)")
            continue
        why = EV.partner_source_problem(run)
        if why:
            log(f"[assign_batch] --corroborate {label}: {why} -- no other-source partners "
                "(the merge vote still reads it)")
            continue
        src = EV.source_from_run_dir(run)
        if EV.no_run_window(src):
            log(f"[assign_batch] --corroborate {label}: {EV.NO_RUN_WINDOW_PARTNERS} (the merge vote still reads it)")
            continue
        lv = EV.level_source(src)
        p = EV.partners_from(lv, os.path.basename(run))
        parts.append(p)
        counts[os.path.basename(run)] = int(len(p))
        log(f"[assign_batch] --corroborate {label}: {len(p)} neutral(s) with an other-source partner")
    return (_RT.merge_partners(*parts) if parts else {}), counts, same_air


def _claims_summary(merged: pd.DataFrame, levels: pd.DataFrame) -> dict:
    """batch_summary['claims']: the claim each level supports (evidence.claim_class:
    identified / neutral / ion / tentative + the reagent and not-assessed
    buckets, every tally over evidence.CLAIM_KEYS) counted per merged row, per
    pooled (neutral, adduct) pair, per stage and per tier. An ion-only merged row (an `ion_only_of` link) counts under
    its own key 'ion-only', not under its tier. Tier and claim are separate
    verdicts: they are tallied side by side and neither is read off the other.
    `n_unlevelled` = merged rows with no level (their claim reads tentative)."""
    from peaky.assignment import evidence as EV

    pooled = EV.summarize_claims(levels["claim"] if len(levels) and "claim" in levels.columns else [])
    if not len(merged) or "claim" not in merged.columns:
        return {"merged": EV.summarize_claims([]), "pooled": pooled,
                "per_stage": {}, "by_tier": {}, "n_unlevelled": 0}
    io = (merged["ion_only_of"].notna() if "ion_only_of" in merged.columns
          else pd.Series(False, index=merged.index))
    tiers = (merged["tier"].fillna("").astype(str) if "tier" in merged.columns
             else pd.Series("", index=merged.index))
    by_tier = {t: EV.summarize_claims(merged.loc[~io & (tiers == t), "claim"])
               for t in sorted(tiers[~io].unique(), key=lambda t: (-TIER_RANK.get(t, 0), t))}
    if io.any():
        by_tier["ion-only"] = EV.summarize_claims(merged.loc[io, "claim"])
    return {
        "merged": EV.summarize_claims(merged["claim"]),
        "pooled": pooled,
        "per_stage": ({str(s_): EV.summarize_claims(merged.loc[merged["stage"] == s_, "claim"])
                       for s_ in sorted(merged["stage"].dropna().astype(str).unique())}
                      if "stage" in merged.columns else {}),
        "by_tier": by_tier,
        "n_unlevelled": (int(merged["evidence_level"].isna().sum())
                         if "evidence_level" in merged.columns else int(len(merged))),
    }


def _auto_reagent_table(reagent, peaks, ts_peaks):
    """The table `reagent` is resolved on. A name never reads one (`peaks` passes
    through). 'auto' reads the server's matches -- an `ionization_mechanism`
    column -- so it takes `peaks` when that carries matches, else `ts_peaks`, else
    whichever of the two has the (empty) column, which then raises naming what it
    saw. The batch= roster is one row per sample with a polarity and no match:
    resolving on it could only guess, so when neither table carries the column
    this raises, asking for the reagent or the per-peak time series."""
    if reagent != "auto":
        return peaks
    tables = [t for t in (peaks, ts_peaks)
              if t is not None and "ionization_mechanism" in getattr(t, "columns", [])]
    for t in tables:
        if t["ionization_mechanism"].notna().any():
            return t
    if tables:
        return tables[0]
    raise ValueError(
        "reagent='auto' reads the reagent from the batch's server matches (an "
        "ionization_mechanism column), and neither peaks= nor ts_peaks= carries "
        "one (the batch= sample roster never does): pass reagent=NAME, or the "
        "batch's per-peak time series as ts_peaks=")


#: The columns of the coverage rule's table a slice joins (`_rule_table`): what the rule's stages read.
RULE_TABLE_COLS = ("sample_item_id", "sample_item_name", "datetime_utc", "peak_id", "mz", "height",
                   "signal_to_noise")
SLICE_COLS = ("parent_sample_item_id", "slice_t0", "slice_t1")


def _slices_for_batch(client, roster, slice_above, slice_min, refresh, per_peak, log, candidates=None):
    """(record, slice table) for THE COVERAGE RULE (batch/slices.py): the files of `roster`
    longer than `slice_above` minutes read as `slice_min`-minute slices by io_mascope.fetch_slice_peaks.
    (None, None) when slicing is off. `candidates` (plan -> (file ids, record); `_slice_candidates`)
    narrows the long files to those where a slice could hold a unit the run's picks do not; its record
    (`selection.slices.candidates`) and the read's ESTIMATE (files, peaks whose time series may need
    computing, server time at slices.TIMESERIES_S_PER_PEAK; logged before any read) are recorded.
    No cap: every candidate file is read. The record says what was planned and read, or why nothing
    was (`skipped`: no file lengths on the roster, no per-peak table, a failed read -- logged as a
    WARNING: the rule then reads the file averages only and does NOT hold, `rule.slices_incomplete`)."""
    from peaky.batch import slices as SL
    from peaky.io import io_mascope as IO
    if not SL.enabled(slice_above, slice_min):
        return None, None
    rec = {**SL.config_record(slice_above, slice_min, refresh_cache=refresh), "n_files": 0, "n_files_long": 0,
           "n_files_sliced": 0, "n_slices": 0, "n_slice_rows": 0, "skipped": None, "incomplete": False,
           "candidates": None,
           "estimate": None,
           "limit": "only peaks of a file's averaged spectrum can be sliced (the server's per-peak time "
                    "series); a compound below the picker in the average is in no slice"}
    if roster is None or "sample_item_id" not in getattr(roster, "columns", []) or \
            not {"t0", "t1"} <= set(roster.columns):
        rec["skipped"] = "the roster carries no file lengths (t0 / t1)"
        log(f"[slices] skipped: {rec['skipped']}")
        return rec, None
    if not per_peak:
        rec["skipped"] = "no per-peak batch table for the rule to read the slices beside"
        log(f"[slices] skipped: {rec['skipped']}")
        return rec, None
    files = roster.drop_duplicates("sample_item_id")
    plan = SL.plan_slices(files, slice_above=slice_above, slice_min=slice_min)
    long_files = sorted({str(x) for x in plan.loc[plan["sliced"].astype(bool), "parent_sample_item_id"]})
    rec.update(n_files=int(len(files)), n_files_long=int(len(long_files)))
    if not long_files:
        log(f"[slices] no file of {len(files)} is longer than {float(slice_above):g} min: nothing sliced")
        return rec, None
    want = long_files
    if candidates is not None:
        want, crec = candidates(plan)
        rec["candidates"] = crec
        want = [w for w in long_files if w in {str(x) for x in want}]
    rec["estimate"] = (crec.get("estimate") if candidates is not None and isinstance(crec, dict) else None)
    if not want:
        log(f"[slices] {len(long_files)} file(s) longer than {float(slice_above):g} min, none where a slice "
            "could hold a unit the picks do not: nothing read")
        return rec, None
    plan = plan[plan["parent_sample_item_id"].astype(str).isin(want) | ~plan["sliced"].astype(bool)]
    sliced = plan[plan["sliced"].astype(bool)]
    rec.update(n_files_sliced=int(sliced["parent_sample_item_id"].nunique()), n_slices=int(len(sliced)))
    est = rec.get("estimate") or {}
    log(f"[slices] {rec['n_files_sliced']} of {len(long_files)} file(s) longer than {float(slice_above):g} min -> "
        f"{rec['n_slices']} slice(s) of {float(slice_min):g} min, read beside the file averages"
        + (f"; estimate: {est.get('n_peaks', '?')} peaks whose time series may need computing, "
           f"{est.get('server_s_lo', 0) / 3600:.1f}-{est.get('server_s_hi', 0) / 3600:.1f} h of server time "
           "(cached series cost nothing; no cap)" if est else ""))
    try:
        tab = IO.fetch_slice_peaks(client, plan, refresh=bool(refresh), log=log)
    except Exception as e:                       # the rule falls back to the file averages, and says so
        rec["skipped"] = f"slice read failed: {type(e).__name__}: {e}"
        rec["incomplete"] = True
        log(f"[slices] WARNING: {rec['skipped']}; the coverage rule reads the file averages only and does "
            "not hold")
        return rec, None
    rec["n_slice_rows"] = int(len(tab))
    rec["fetch"] = {str(k): {kk: vv for kk, vv in (v or {}).items() if kk != "timeseries"}
                    for k, v in (tab.attrs.get("slicing") or {}).items()}
    return rec, (tab if len(tab) else None)


def _slice_candidates(plan, *, table, rule, sn, held, bright_sn, batch_verdict=None,
                      sample_col: str = "sample_item_id", peak_id_col: str = "peak_id"):
    """Which long files of `plan` (slices.plan_slices) could matter to THE COVERAGE RULE, and the read's
    estimate: (file ids, record). A file matters when one of its peaks is on no unit HELD by the run's
    picks (`held`, the rule's mask after the cover and the episode stage; a peak on a unit outside the
    universe counts -- a slice can make it bright) and a slice could bring it to `bright_sn`:

      * a file whose S/N column is the server's (its verdict, local_scoring.assess_snr with the batch's
        `batch_verdict`): a slice's S/N is the file's scaled (slices.slice_sn) by h_slice / h_file x
        sqrt(l / L), and h_slice <= h_file x L / l (the file average is the length-weighted mean of
        its slices; heights are not negative), so S/N_slice <= S/N_file x sqrt(L / l_min) (l_min:
        its shortest slice). Only peaks with S/N_file x sqrt(L / l_min) >= bright_sn count (a peak
        without a file S/N has none in a slice either). Exact as long as the server's window S/N is
        its file S/N (slices.SN_SAME_RTOL: measured bit-equal on 41,040 window reads);
      * any other verdict (the counting S/N of a slice is read at the slice's own edge, which the
        file table does not bound): every peak on a unit not held counts -- all such long files are
        read.

    The record: per file {n_peaks, n_not_held, n_could_brighten, verdict, sqrt_L_over_l}, the files
    left out, and `estimate` {files, n_peaks (the files' peaks: each may need its time series computed
    -- cached ones cost nothing), server_s_lo / server_s_hi / server_s_mid at
    slices.TIMESERIES_S_PER_PEAK}."""
    from peaky.batch import slices as SL
    from peaky.io import local_scoring as LS
    sl = plan[plan["sliced"].astype(bool)]
    held_units = set(rule.universe.loc[np.asarray(held, dtype=bool), "unit"].tolist()) if len(rule.universe) else set()
    sid_all = table[sample_col].astype(str).to_numpy()
    units = np.asarray(rule.units)
    snv = np.asarray(sn, dtype=float)
    per, want = {}, []
    for f, g in sl.groupby(sl["parent_sample_item_id"].astype(str), sort=True):
        lens = [SL._effective_length(r) for r in g.to_dict("records")]
        l_min = min((a for a, _ in lens if a > 0), default=0.0)
        L = max((b for _, b in lens), default=0.0)
        rows = np.flatnonzero(sid_all == f)
        if not len(rows) or l_min <= 0 or L <= 0:
            per[f] = {"n_peaks": int(len(rows)), "n_not_held": 0, "n_could_brighten": 0, "verdict": None,
                      "sqrt_L_over_l": None, "why": "no rows or no length"}
            continue
        v = LS.assess_snr(table.iloc[rows], batch_verdict=batch_verdict)["source"]
        not_held = ~np.isin(units[rows], list(held_units)) if held_units else np.ones(len(rows), dtype=bool)
        k = float(np.sqrt(L / l_min))
        if v == LS.SNR_SOURCE_SERVER:
            could = not_held & (np.nan_to_num(snv[rows], nan=-np.inf) * k >= float(bright_sn))
        else:
            could = not_held
        npk = (int(table.iloc[rows][peak_id_col].nunique()) if peak_id_col in table.columns else int(len(rows)))
        per[f] = {"n_peaks": npk, "n_not_held": int(not_held.sum()), "n_could_brighten": int(could.sum()),
                  "verdict": v, "sqrt_L_over_l": round(k, 3)}
        if could.any():
            want.append(f)
    n_pk = int(sum(per[f]["n_peaks"] for f in want))
    lo, hi = SL.TIMESERIES_S_PER_PEAK
    est = {"files": int(len(want)), "n_peaks": n_pk, "server_s_lo": round(n_pk * lo, 1),
           "server_s_hi": round(n_pk * hi, 1), "server_s_mid": round(n_pk * (lo + hi) / 2, 1),
           "s_per_peak": [float(lo), float(hi)]}
    rec = {"files": want, "left_out": sorted(set(per) - set(want)), "per_file": per, "estimate": est,
           "bright_sn": float(bright_sn)}
    return want, rec


#: trace-first is outside the plan: its trace sample holds no spectrum, so under THE COVERAGE RULE every bright
#: unit would be a residual target; it keeps the stage's former budget (files) when no cap is given
TRACE_FIRST_RESIDUAL_K_MAX = 10


def _residual_cap(residual_k_max, *, trace_first: bool):
    """The residual stage's cap: the caller's `residual_k_max` (None: no cap); a trace-first
    run without one keeps TRACE_FIRST_RESIDUAL_K_MAX (outside the plan: its trace sample holds no
    spectrum, so under the coverage rule every bright unit would be a target)."""
    if residual_k_max is None and trace_first:
        return TRACE_FIRST_RESIDUAL_K_MAX
    return residual_k_max


def _s_per_spectrum_job(wall_s: float, n_jobs, n_samples: int) -> float:
    """The measured wall per spectrum PER JOB of a per-file stage: `wall_s` x the jobs that ran
    (min(n_jobs, n_samples), at least 1) / `n_samples` -- what THE COVERAGE RULE's estimate costs a
    spectrum at (the estimate divides by the run's jobs again)."""
    n = max(int(n_samples), 1)
    return float(wall_s) * max(min(int(n_jobs or 1), n), 1) / n


def _is_slice(sample_id, slice_tab) -> bool:
    """Is `sample_id` one of the slices read for this run (a virtual sample)?"""
    from peaky.batch import slices as SL
    return SL.is_virtual_id(sample_id) and slice_tab is not None and \
        bool((slice_tab["sample_item_id"].astype(str) == str(sample_id)).any())


def _slice_assignment(client, vid, slice_tab, rule_sn, offset, log) -> dict:
    """What `assign.run` needs to assign the slice `vid` from its own peak table: {peaks, scoring,
    parent, t0, t1}. The table is the slice's rows of `slice_tab` with `signal_to_noise` = the
    brightness the selection read (`rule_sn` rows `offset` on; the server's slice value kept as
    `signal_to_noise_slice`), so the scorer judges the slice as the selection did (a column that is
    the counting S/N of a fallback file tracks height and is read as it is). `scoring` is the parent
    file's pattern_scoring snapshot (its measured width and offset; None, with a log line, when it
    cannot be read: the class width then)."""
    from peaky.batch import slices as SL
    from peaky.io import io_mascope as IO
    m = (slice_tab["sample_item_id"].astype(str) == str(vid)).to_numpy()
    tab = slice_tab.loc[m].copy()
    tab["signal_to_noise_slice"] = pd.to_numeric(tab.get("signal_to_noise"), errors="coerce")
    tab["signal_to_noise"] = np.asarray(rule_sn, dtype=float)[offset + np.flatnonzero(m)]
    # ... and the admission's brightness path reads the same number (sampling.ledger_brightness takes a
    # carried column as it is): the slice is admitted as the selection judged it
    from peaky.assignment.admission import BRIGHTNESS_COL
    tab[BRIGHTNESS_COL] = tab["signal_to_noise"].to_numpy(dtype=float)
    tab.attrs = {}
    parent, t0, t1 = SL.parse_virtual_id(vid)
    try:
        scoring = IO.scoring_snapshot(client, parent)
        IO._check_offline_scoring(scoring)             # numbers a stand-in can be judged at, or the class width
    except Exception as e:           # the parent's record could not be read: the class width
        scoring = None
        log(f"[slices] {vid}: the parent's scoring could not be read ({type(e).__name__}); "
            "scored at the instrument class's width")
    return {"peaks": tab.reset_index(drop=True), "scoring": scoring, "parent": parent, "t0": t0, "t1": t1}


def _rule_table(src: pd.DataFrame, slice_tab):
    """THE COVERAGE RULE's table: `src` itself when nothing is sliced; else `src`'s rule columns
    (RULE_TABLE_COLS) followed by the slice rows as virtual samples (SLICE_COLS name their file and
    window; NaN on the file rows). The first len(src) rows are `src`'s, in order."""
    if slice_tab is None or not len(slice_tab):
        return src
    cols = [c for c in RULE_TABLE_COLS if c in src.columns]
    a = src[cols].reset_index(drop=True)
    for c in SLICE_COLS:
        a[c] = np.nan if c != "parent_sample_item_id" else None
    b = slice_tab.reindex(columns=cols + list(SLICE_COLS)).reset_index(drop=True)
    if "datetime_utc" in cols:
        b["datetime_utc"] = pd.to_datetime(b["datetime_utc"], utc=True)
        a["datetime_utc"] = pd.to_datetime(a["datetime_utc"], utc=True)
    out = pd.concat([a, b], ignore_index=True)
    out.attrs = {}
    return out


def _file_episode_stage(esel, selection: dict, stage_ids: dict, tab_dir: str) -> tuple[list, int]:
    """File the episode stage's record (the batch's and the pool's alike): tables/episodes.csv,
    selection['episodes'] (the episodes without their unit lists and per-sample counts) and
    stage_ids['episodes']. Returns (the files whose episodic rows are flagged, the files added)."""
    emeta = dict(esel.attrs.get("selection", {}))
    flag_files = list(esel.attrs.get("flag_files") or [])
    SS.episodes_table(emeta).to_csv(os.path.join(tab_dir, "episodes.csv"), index=False)
    emeta["episodes"] = [{k: v for k, v in e.items() if k not in ("bins", "n_bright")}
                         for e in emeta.get("episodes") or []]
    selection["episodes"] = emeta
    stage_ids["episodes"] = [str(s_) for s_ in esel["sample_item_id"]]
    return flag_files, int(len(esel))


def _hc0_read(series, units, sn, rp, prof, klass, min_sn, *, per_peak: bool, trace_first: bool,
              log=print) -> tuple:
    """S1 (batch/halclusters.py): the HC0 table of an Orbitrap batch read from its per-peak series over the
    coverage rule's bright units (the reagent library's lines left out), installed as the worker state
    (halclusters.set_table: the (b) dispatch list). Returns (the table without the reads no later stage needs,
    batch_summary['halclusters']); (None, None) on a TOF or a trace-first batch, where nothing runs or is
    written. An HC0 read that fails never fails the batch: the record names the error, no table."""
    if trace_first or klass != "orbitrap":
        return None, None
    why = ("no per-peak series" if not per_peak or series is None or units is None
           else "no width model" if rp is None
           else "the series carries no signal_to_noise" if "signal_to_noise" not in series.columns else None)
    if why is not None:
        log(f"[halclusters] S1 skipped: {why}")
        return None, {**_HC.summary(None), "skipped": why}
    try:
        lines = _HC.unit_lines(units, _HC.float_column(series, "mz"), _HC.float_column(series, "height"), sn, min_sn)
        table = _HC.build_table(series, lines["unit_mz"].to_numpy(dtype=float), resolution=rp.as_dict(),
                                charge=-1 if getattr(prof, "polarity", "+") == "-" else 1,
                                reagent_mz=_HC.reagent_line_mz(prof), spacing=_HC.v4_spacing(prof))
        if len(table.lines):
            um = dict(zip(lines["unit_mz"].round(9), lines["unit"]))
            table.lines["unit"] = [um.get(round(float(m_), 9), "") for m_ in table.lines["mz"]]
        _HC.set_table(table)
        rec = _HC.summary(table)
        log(f"[halclusters] S1: {rec['lines']} line(s) of {len(lines)} bright unit(s); required "
            + ", ".join(f"{k} {v}" for k, v in rec["required"].items())
            + f"; {rec['sp2_lines']} SP2 line(s), {rec['v4_pairs']} V4 pair(s); targets before R4 "
              f"{rec['targets_before_R4']}, dispatched {rec['dispatched']}")
        return table.slim(), rec
    except Exception as e:  # noqa: BLE001 -- the HC0 read never fails a batch
        _HC.clear_table()
        log(f"[halclusters] WARNING the HC0 read did not run: {type(e).__name__}: {e}")
        return None, {**_HC.summary(None), "error": f"{type(e).__name__}: {e}"}


@_clears_hc0_state
@_clears_batch_snr_verdict
def run(peaks=None, *, batch: str | None = None, dataset: str | None = None,
        reagent: str = "auto", context: str | None = None,
        k_min: int = SS.K_MIN, k_max: int = SS.K_MAX, min_gain: float = SS.MIN_GAIN,
        min_prevalence: int = SS.MIN_PREVALENCE,
        out_dir: str, tol_ppm: float = DEFAULT_TOL_PPM,
        sample_ids: list | None = None, selection_meta: dict | None = None,
        residual: bool = SS.RESIDUAL_DEFAULT,
        bright_sn: float = SS.BRIGHT_SN,
        residual_min_cps: float | None = None,
        residual_k_max: int | None = SS.RESIDUAL_K_MAX,
        residual_frac_of_max: float = SS.RESIDUAL_FRAC_OF_MAX,
        episodes: bool = SS.EPISODE_DEFAULT,
        k_episode_max: int | None = SS.K_EPISODE_MAX, episode_evidence: str = _EE.MODE,
        episode_groups: dict | None = None, k_episode_group_max: int | None = SS.K_EPISODE_GROUP_MAX,
        episode_scope: str = SS.POOL_EPISODE_SCOPE, episode_targeted: bool = True,
        slice_above: float = _SLC.SLICE_ABOVE_MIN, slice_min: float = _SLC.SLICE_MIN,
        refresh_slice_cache: bool = False, targeted: bool = TARGETED_DEFAULT,
        ts_peaks=None, amine_r_min: float = 0.6,
        n_jobs: int | None = None, rolling_centre: bool = False,
        trace_first: bool = False, resolving_power=None, trace_episodes: bool = False,
        corroborate=None, mass_axis: str = "auto", mass_axis_hold: str | None = None,
        cross_set_strict: bool = False, cross_set_strict_scope: str | None = None,
        axis_fingerprints: str = "auto", axis_fingerprint_dir: str | None = None,
        isotopologue_rows: bool = True, lists=None,
        evidence_topup: bool = False, evidence_topup_tof: bool = False, topup_memory_reader="auto",
        gate_area=None, trace_label_order: str = "files", log=print, **assign_kw) -> dict:
    """Assign the presence-cover subset of a batch and combine, keeping per-file
    ledgers. Provide EITHER `peaks` (a batch peak/sample table) OR `batch` (a
    batch id or name -- exact id > exact name > unique substring, an ambiguous
    string raises; the per-sample list is fetched fresh from the live server,
    which also guarantees the selected sample ids are valid for get_peaks — cached
    ids go stale / 404 when the server copy is renamed). Selection needs the per-PEAK
    table: pass it as `ts_peaks` (the full-batch time series) or as a per-peak
    `peaks`. `k_min`/`k_max`/`min_gain`/`min_prevalence` tune the cover (see
    sampling.py). `sample_ids` skips selection (the pooled path); pass its
    `selection_meta` so batch_summary still records how they were chosen.
    `reagent='auto'` reads the server matches of `peaks`, else of `ts_peaks`;
    the batch= roster carries none, so batch= alone needs a reagent name
    (`_auto_reagent_table`). `context` defaults to the reagent profile's
    context. The side channels every file may open are the profile's declared
    ones (`ReagentProfile.side_channels`; the uronium profile's [M+NH4]+) unless
    `cfg.side_channels` is already set (a `--side-channels` choice, () = closed);
    batch_summary records the requested set and what the files opened.
    `trace_label_order` ('files' | 'vote'; timeseries.collapse_trace_labels): which label keeps a
    trace where several merged rows land on one; batch_summary['traces']['trace_label_order'] is
    the order that ran, batch_summary['trace_label_order'] the order asked for. Extra kwargs pass
    through to assign.run. Writes (see paths.RunPaths): merged_ledger.csv +
    batch_summary.json at the run root, per_file/<sid>_ledger.csv, and
    tables/{selected_samples,jitter}.csv.

    THE COVERAGE RULE (sampling.py module note): every unit (observable, else
    6 ppm bin) that reaches S/N `bright_sn` (sampling.BRIGHT_SN, 5; the line scorer's S/N,
    sampling.brightness) in any spectrum is HELD -- bright in an assigned spectrum -- or named
    with the reason it is not. batch_summary['selection']['rule'] records the universe by class
    (persistent / episode / single spectrum), what each stage holds, the not-held units with
    their reasons (tables/rule_not_held.csv) and an estimate of the extra spectra and wall time
    holding them would take.

    `residual` (default `sampling.RESIDUAL_DEFAULT`) runs the residual stage
    after the cover's merge (module note): the bright units held by no assigned
    file (cover + episodes), unexplained by the stamp, not confirmed sidelobes
    (and at or above `residual_min_cps` at their maximum when that absolute
    floor is given) are each covered in a spectrum where they are bright -- at
    S/N >= `bright_sn`, >= `residual_frac_of_max` of their maximum S/N, and
    above that file's admission gate. `residual_k_max` (default None) is an
    optional safety cap, flagged when it binds. Those files go through the
    same per-file path, and the merge + stamp are redone once over everything.
    Needs `ts_peaks`; the pooled path (`sample_ids=`) gets the extra picks
    back as `residual_samples` to append to its own selection table.

    `slice_above` / `slice_min` (minutes; batch/slices.py; defaults
    60 / 30, 0 = off; needs the roster's file lengths `t0` / `t1`): a file of the roster
    longer than `slice_above` is read as `slice_min` time slices
    (io_mascope.fetch_slice_peaks; `refresh_slice_cache` discards its caches)
    and the slices join the RULE's table as virtual samples BESIDE the file
    average (never replacing it; the cover and the episode stage read the
    averages only). A slice's brightness follows its file's S/N verdict
    (sampling.brightness). A slice the residual stage selects is assigned
    from its own peak table (assign.run(peaks=), scored at its file's
    snapshot) and its per-file ledger rows carry `parent_sample_item_id`,
    `slice_t0`, `slice_t1`; batch_summary['selection']['slices'] records the
    plan and the fetch.

    `targeted` (default TARGETED_DEFAULT, True; assignment/targeted.py): the extra
    picks -- the episode stage's files, the residual stage's files and selected time slices --
    are TARGETED runs (assign.run(target_windows=)): each searches only the units it newly
    holds (sampling.pick_targets, in pick order; an episode file also its episode's units), with
    their isotope envelopes and channel partners, every peak of the file still visible to the
    scoring, isotope and competitor tests; the cover's files stay full runs. Their per-file
    ledgers carry `targeted` (and 'unsearched' rows outside the search), the merged rows
    `n_files_searched` / `n_files_targeted` (align's `searched`: a targeted file's silence about
    an ion it never searched is no evidence against it), and
    batch_summary['selection']['targeted'] records per pick its targets, windows, searched rows
    and (in `wall`) its wall time. targeted=False assigns every pick in full. Cover path and
    pooled path; trace-first assigns its residual picks in full.
    `evidence_topup` (default False here; `peaky pool` on, `peaky batch` off: batch/topup.py
    POOL_DEFAULT / BATCH_DEFAULT) runs THE EVIDENCE TOP-UP stage after the residual stage: every
    merged line whose frozen level test (levels.context.NMIN_FILES testable files, on the committed
    reading and on its engine-alternative competitors) is short of files is searched, targeted, in
    the pool files where that line is brightest, in the order of its own stamped S/N, until the test
    has its files or no file holds it; rounds until no short line has a file left. A targeted file
    already run is re-run on its new targets only and spliced (its old scope rows stand). Off on a
    trace-first run, without the residual stage, without a stamped series or a width model, and on a
    TOF unless `evidence_topup_tof` (and the batch has a fitted axis): the record says why. Its top-up
    runs are targeted even under targeted=False. `topup_memory_reader` ("auto" = the cgroup's) feeds
    the crash guard (topup.MemoryGuard); None = no guard. Records: tables/evidence_topup.csv (with the
    post-level audit), batch_summary['selection']['evidence_topup'], n_files_by_stage['topup'],
    selected_samples role 'topup' with `topup_lines`, `topup_samples` / `topup_reruns` returned.

    `episodes` (default `sampling.EPISODE_DEFAULT`) runs the episode stage
    right after the cover (sampling.py, THE EPISODE STAGE, THE COVERAGE RULE):
    every episodic unit peaking at S/N >= `bright_sn` gets its peak spectrum,
    and its episode its peak file and up to two neighbours -- no budget (a
    coverage guarantee, not a cost bound);
    `episode_evidence` (episode_evidence.MODES; default 'promote-only') is what an episodic
    reading in <= 3 files the vote made Assigned becomes when its episode's own evidence
    fails (docs/MERGE.md step 6g): under 'measured' it is Candidate only when a measurement
    contradicts it; batch_summary['episode_evidence_mode'] records the mode.
    `k_episode_max` is an optional safety cap, flagged when it binds -- assigned with the cover's files
    (tables/selected_samples.csv role 'episode'); the record is
    batch_summary['selection']['episodes'] and tables/episodes.csv, and the rows
    of an episode's files on an episodic bin carry `episode = True` in the
    per-file ledgers (the column is written only when the batch has such a file).
    Cover path only: the `sample_ids=` and trace-first paths skip it -- except the
    POOLED episode stage: with `sample_ids=` (the pool's cover), `episodes` and
    `episode_groups` = {sample id -> its group} the stage runs on the pool
    (sampling.pool_episode_universe, `episode_scope` 'group' / 'pool' / 'both';
    select_episode_samples with `k_episode_max` the pool's total cap and
    `k_episode_group_max` the per-group cap); its picks are assigned, targeted and
    flagged as a batch's episode picks and handed back as `episode_samples` (role
    'episode') for the caller's selection table. `episode_groups=None` (the default)
    leaves the `sample_ids=` path as it was. `episode_targeted=False` assigns the
    episode picks in full (no target spans) on either path; True (the default) is
    the batch's targeted run.

    `corroborate`: run dirs / ledger CSVs (or a ready set of neutral formulas)
    whose neutrals corroborate this run -- the other reagent channel, or the
    other instrument on the same air. It feeds the merge vote's evidence class
    (each source by the neutrals it holds by its own evidence,
    `evidence.vote_cross_neutrals`) and, from an Orbitrap-class run dir, the
    evidence scale's other-source partner tag (`evidence.partners_from` of the
    source levelled once with no partners), which never unlocks an evidence
    level but, as a route, can anchor the series exclusion that lifts a pair out
    of 5a.
    `cross_set_strict` (--cross-set-strict, off by default) only NARROWS the
    default cross set: a TOF-class `corroborate` run dir counts a neutral only
    when the default rule holds it AND it has a fact of its own on a merged
    row the run holds Assigned (never one at the merged level 5b): an in-band
    line of an element the neutral carries that is the neutral's -- the
    neutral holds more than half of the ion's atoms of it, or the line
    substitutes more of its atoms than the reagent adduct supplies (the
    reagent's own halogen line on an adduct never is one) -- or a
    curated-list identity of the merged row (a reflist: / registry: entry of
    its context column, the pair not refuted at 5b; a
    per-file private level never counts, and the curated identity never adds a
    neutral the default rule lacks); the run's own vote is unchanged.
    `cross_set_strict_scope` (--cross-set-strict-scope; None = "row"; valid only
    with the switch): "row" -- the merged row that carries the line must itself
    be Assigned; "neutral" -- the line may sit on any pair of a neutral held
    Assigned on some adduct. When on, batch_summary['evidence_levels']['cross_set_strict']
    records the scope, the members (neutral, partner adduct, partner tier, fact;
    `n_members` records per source, `n_member_neutrals` distinct neutrals),
    the neutrals the default set holds and the final strict set leaves out
    (`dropped`, `n_dropped` / `n_dropped_neutrals`: source, neutral, partner
    adduct(s), reason; a neutral another source keeps is never listed), the
    sources it could not class (`unclassed_sources`: no width model, an
    Orbitrap class, no per-file ledger with a role column; with the rule that
    read each and the neutrals it gave), those neutrals by name
    (`members_not_judged`, `n_not_judged_neutrals`) and the list roles each
    judged source was read with (`list_roles_used`: the partner's recorded
    roles or the roles in force). Refused without any `corroborate` source,
    and -- at the start, before any work -- when a TOF-class `corroborate`
    run dir has a merged ledger that is missing, empty or lacks a column the
    rule reads, or a damaged list-roles record
    (`evidence.cross_strict_source_problem`).
    The evidence level of the merged ledger is computed on the POOLED per-file
    ledgers (cover + residual files as one source, every file-count minimum 3;
    `evidence.level_batch`) and stamped on the merged ledger by
    (neutral_formula, adduct); the per-file ledgers keep their own per-file
    (adapted) level. batch_summary['evidence_levels'] records the counts,
    tables/evidence_levels.csv the level and the facts behind every pair. The
    claim each level supports (identified / neutral / ion / tentative, plus the
    reagent and not-assessed buckets) is stamped on every merged row and
    tallied in batch_summary['claims'] (merged, pooled, per stage, per tier with
    the ion-only rows apart); it changes no ion, tier or level.

    `mass_axis` ('auto', the default; 'locks', 'reference' or 'off'): before this
    run picks its cover or assigns anything, the batch's m/z axis is modelled
    (`measure_axis`) and, on an Orbitrap whose model finds an axis error, the
    time series and every file's peak table are corrected where the model
    reaches (io_mascope.set_axis_correction; the spawned workers get it too).
    'auto' models it from the batch's own peaks (batch.axislock: calibration-free
    locks, a smoothing spline and the steps the instrument's axis takes) and
    falls back to the reagent's formula-certain reference ions (batch.massqc)
    only when the locks cannot build a model. Pass 1's per-file
    self-calibration only models a constant plus a 1/(m/z) term, so an axis
    that rises and falls -- or steps -- across the range left correct formulas
    off-centre by several of its widths. A TOF is measured, never corrected;
    `mass_axis_hold` (a reason) measures without correcting -- the pooled path
    passes one for a pool of several batches -- and so does server-side scoring
    (PEAKY_LOCAL_SCORING=0), which scores the server's own peaks. A series that
    carries an earlier run's correction is restored first (`restore_axis`).
    batch_summary['mass_axis'] records the model and what moved (`offsets_ppm`
    and the per-file scoring are then read on the corrected axis; a file with no
    anchors the correction reached is scored at zero there, `mu_source` "axis",
    and one it did not reach measures its own centre, "self":
    batch_summary['scoring_centres'] counts the files per source);
    tables/mass_axis_locks.csv the locks, tables/mass_axis.csv the reference
    ions when probed. Trace-first keeps its own wave
    (batch.tracefirst) and 'off' reproduces a run without the step.

    `axis_fingerprints` ('auto', the default, 'refresh' or 'off'): on an Orbitrap batch in
    the lock-model path (no hold), 'auto' reads every item's served axis
    fingerprint (Mascope's per-file measurement of the calibration's band-wise m/z
    steps; io_mascope.fetch_axis_fingerprint, cached beside the peaks) and, when
    every item has a usable document of one calibration, puts the band steps in
    front of the lock model (batch.axisframe; `measure_axis(frame=)`): the raw lock
    fit is made first and kept as the fallback, the lock model is fitted again on
    the step-free series and the composite is applied only when its gate passes.
    batch_summary['mass_axis']['frame'] records the documents, the calibration
    group, both fits and the gate, or why no frame was built or applied (`held`);
    tables/mass_axis_frame.csv the band table and tables/mass_axis_locks.csv's
    `frame` column marks the W fit's locks. With documents served but no frame
    (unusable, several calibrations, the gate) the run is today's plus that `held`
    record; served nothing (an older server, a file that is not an Orbitrap's, no
    connection and no cached copy), on a TOF or under a hold the run is today's byte
    for byte. `axis_fingerprint_dir` reads
    `<dir>/<sample id>.json` instead of the server (offline runs, locally computed
    documents). 'refresh' reads past the cached documents (a file fingerprinted anew
    by a newer reader or a backfill) and caches the final, readable documents it
    gets; 'off' never asks and adds nothing.

    `isotopologue_rows` (default on; CLI --no-isotopologue-gate turns it off): on an
    Orbitrap-class batch with a width model whose time series carries peak areas, a
    merged row (not a curated reading: passes.curated_formulas) whose
    line is another merged ion's (or a reagent ion's) 13C / 18O / 15N / 34S / 37Cl /
    81Br / Si isotopologue at its expected area ratio over the batch leaves the
    merged ledger before the stamp, which then gives the line to the parent
    (iso_checks.satellite_rows; tables/isotopologue_rows.csv,
    merge_gates['isotopologue']). Its pooled pair reads an isotope-check veto in the
    evidence levels (check 'SAT' in tables/iso_checks.csv). The per-file ledgers record
    the line (iso_checks.reconcile_per_file), as they release a reading the
    element-signature removal took out (iso_checks.release_signature_removed); a
    single-sample `peaky assign` has neither."""
    from peaky.assignment import assign as A
    from peaky.assignment import evidence as EV
    from peaky.batch import timeseries as _TSN
    if trace_label_order not in _TSN.TRACE_LABEL_ORDERS:
        raise ValueError(f"trace_label_order {trace_label_order!r}: one of {_TSN.TRACE_LABEL_ORDERS}")
    from peaky.io import io_mascope as IO

    _HC.check_switches()                       # a bad halogen-cluster switch value stops here, before any work
    from peaky.batch import isoled as _IL
    _IL.check_switch()                         # a bad isotope-led switch value stops here, before any work
    from peaky.assignment.levels import universe as _UV
    _UV.check_env_options()                    # a refused $PEAKY_LEVEL_OPTIONS stops here, before any work
    if cross_set_strict and (corroborate is None or not len(corroborate)):
        # the switch reads --corroborate sources only: without one it would decide nothing, so it is refused
        raise ValueError("cross_set_strict needs --corroborate sources: with none the switch decides nothing "
                         "(peaky pool takes no --corroborate)")
    if cross_set_strict_scope is not None and not cross_set_strict:
        raise ValueError("cross_set_strict_scope is valid only with cross_set_strict (--cross-set-strict)")
    if cross_set_strict_scope is not None and cross_set_strict_scope not in EV.CROSS_STRICT_SCOPES:
        raise ValueError(f"cross_set_strict_scope must be one of {EV.CROSS_STRICT_SCOPES}, "
                         f"got {cross_set_strict_scope!r}")
    strict_scope = cross_set_strict_scope or EV.CROSS_STRICT_SCOPE_DEFAULT
    if cross_set_strict and not isinstance(corroborate, (set, frozenset)):
        # a TOF partner whose merged ledger or list-roles record cannot be read is refused here, before any work
        for _src in corroborate:
            _problem = EV.cross_strict_source_problem(_src)
            if _problem:
                raise ValueError(_problem)
    if mass_axis not in MASS_AXIS_MODES:      # before any server call or folder
        raise ValueError(f"mass_axis must be one of {MASS_AXIS_MODES}, got {mass_axis!r}")
    if axis_fingerprints not in AXIS_FINGERPRINT_MODES:
        raise ValueError(f"axis_fingerprints must be one of {AXIS_FINGERPRINT_MODES}, got {axis_fingerprints!r}")
    t_start = time.time()          # wall clock for summary['elapsed_s'] (see below)
    # ONE row per physical peak before anything reads the time series: Mascope
    # returns one row per target MATCH, which would double-count every peak two
    # targets claim (selection, the amine gate, sidelobe flagging and the
    # _batch_ts.parquet this writes). No-op on an already-collapsed frame.
    ts_peaks = _TSN.collapse_peak_matches(ts_peaks, log=log)
    # every stage reads the series WITHOUT its attrs (a loader's run record; see
    # `_series_without_attrs`): a shallow copy, the caller's frame untouched. They go
    # back only where they reach bytes (`_series_with_attrs`, below). A per-peak
    # `peaks` (the pooled path hands the series in as both) is read the same way.
    ts_peaks, ts_attrs = _series_without_attrs(ts_peaks)
    peaks = _series_without_attrs(peaks)[0]
    out_dir = os.path.expanduser(out_dir)
    TAB = PT.run_paths(out_dir).ensure().tables    # .csv tables -> tables/
    pfdir = os.path.join(out_dir, "per_file")
    os.makedirs(pfdir, exist_ok=True)

    client = IO.connect()
    if peaks is None:
        if not batch:
            raise ValueError("need peaks= or batch=")
        # settle the batch once (exact id > exact name > unique substring): the
        # roster is fetched by id, and the DISPLAY name is what the reference
        # lists read and batch_summary records, so a run addressed by id still
        # reads as its batch
        rb = IO.resolve_batch(client, batch, dataset=dataset)
        peaks = IO.fetch_batch_samples(client, rb.id, dataset=dataset)
        batch = rb.name
        log(f"[assign_batch] fetched {len(peaks)} samples for batch {batch!r} "
            f"(id {rb.id})")

    prof = P.resolve(reagent, _auto_reagent_table(reagent, peaks, ts_peaks))
    context = context or prof.context
    # The height-gated passes gate on a MULTIPLE of each sample's own noise edge.
    # Resolve that multiple ONCE for the batch -- the profile's own value when it
    # carries one, else the package default; a cfg the caller already set wins --
    # so every per-file run gates identically and the summary can record it.
    from peaky.assignment import passes as PA

    cfg = assign_kw.get("cfg") or PA.PassConfig()
    x_edge, x_edge_source = P.apply_height_cutoff_x_edge(cfg, prof, log=log)
    # the ion-only channels the profile opens ("[M]-." on the nitrate profiles),
    # copied by the same explicitness rule: a cfg that already carries a tuple wins
    P.apply_ion_only_channels(cfg, prof, log=log)
    # the side channels the profile declares (uronium: [M+NH4]+), same rule: a cfg
    # that already carries a tuple (--side-channels, () included) wins. The cfg
    # rides base_kw into every spawned worker, so each file opens exactly these.
    P.apply_side_channels(cfg, prof, log=log)
    side_source = P.side_channels_source(cfg.side_channels, prof)
    assign_kw["cfg"] = cfg
    selection = dict(selection_meta or {})
    sel = None                 # our own cover table (None on the sample_ids= path)
    _sel_table = None          # ... as written with the residual picks (the evidence top-up appends to it)
    episode_univ = None        # the episode stage's universe (sampling.episode_universe), when it ran
    episode_flag_files: list = []   # the files whose episodic rows carry `episode = True`
    n_episode_files = None     # files the episode stage added (None: the stage did not run)
    pool_episode_sel = None    # the pooled episode stage's picks (episode_groups=), handed back as `episode_samples`
    trace_sample = None
    # The peak-width model, resolved ONCE for the batch (chem.resolution) and
    # handed to every per-file run: it sizes trace-first's dedup cell and, on
    # every path, the `resolvability` stamp each per-file ledger carries (a
    # blended, uncorroborated peak is capped at Candidate; the vote's class reads it)
    # and, per file and pooled, the evidence level's instrument class.
    # MEASURED from the raw profile by default -- a TOF can be tuned anywhere
    # and a declared number is a guess -- and the caller's only when they gave
    # one. A measurement that cannot be made stops trace-first (nothing sizes
    # its cell) and is a log line on the cover path (the stage skips, the
    # columns stay NA).
    rp = _width_model_for_batch(resolving_power, client,
                                ts_peaks if ts_peaks is not None else peaks, log)
    # the class the class-gated per-file stages read (PassConfig.instrument_class):
    # resolved ONCE here, a TOF roster winning over a width model that reads
    # Orbitrap-class, and carried to every file by the cfg (workers included)
    cfg.instrument_class = _axis_class(_instrument_of(rp)[0], _roster_class(peaks))
    log(f"[assign_batch] instrument class: {cfg.instrument_class or 'unknown (class-gated stages off)'}")
    if gate_area is not None:
        # P: the pool's area store follows cfg.instrument_class (above): the width model's measured class, a TOF
        # roster winning over it, the roster the fallback when no width model is measured. An Orbitrap class keeps
        # the store and its deferred fingerprint is taken now (seal). Any other class -- or no series to align it
        # with (ts_peaks None: only a direct caller; the pooled pipeline always hands the series with the store) --
        # releases it here, before any merge: no fingerprint, no gate frame, no gate; the run is the run without a
        # store.
        if cfg.instrument_class == "orbitrap" and ts_peaks is not None:
            gate_area.seal()
        else:
            gate_area.release()
            why = ("no time series to align it with (ts_peaks=None)" if cfg.instrument_class == "orbitrap" else
                   f"batch class {cfg.instrument_class or 'unknown'} (the pool gate reads an Orbitrap-class batch only)")
            log(f"[isotopologue] pool area store released: {why}")
            gate_area = None
    # The batch's m/z axis (see the docstring's `mass_axis`), measured and, on an
    # axis error, corrected HERE -- before the cover is picked and before any
    # file's peak table is read, so every stage sees one axis.
    ts_peaks = restore_axis(ts_peaks, log=log)
    axis_ids = ([str(s) for s in ts_peaks["sample_item_id"].unique()]
                if ts_peaks is not None and "sample_item_id" in ts_peaks.columns else [])
    IO.clear_axis_correction(axis_ids)     # this run's samples only (a thread may run another)
    # no stale batch S/N verdict judges this run's files (one is registered below when the batch has
    # one); the ids of whichever table the brightness reads -- the time series, else a per-peak `peaks`
    _snr_tab = ts_peaks if ts_peaks is not None else peaks
    IO.clear_batch_snr_verdict(sorted({str(s) for s in _snr_tab["sample_item_id"].unique()})
                               if _snr_tab is not None and "sample_item_id" in getattr(_snr_tab, "columns", [])
                               else [])
    axis_args = None          # (sample ids, wave record) for the spawned workers
    batch_snr_args = None     # (sample ids, the batch's banded S/N verdict) for the spawned workers
    tof_axis_table = None     # batch.tofaxis' probe table (a TOF): the same-air registration refits on it
    if mass_axis == "off":
        axis_info = {"applied": False, "verdict": None, "skipped": "--mass-axis off"}
    elif trace_first:
        axis_info = {"applied": False, "verdict": None,
                     "skipped": "trace-first applies its own wave (batch.tracefirst)"}
    else:
        hold = mass_axis_hold
        if hold is None and not IO._local_scoring_enabled():
            hold = ("server-side scoring (PEAKY_LOCAL_SCORING=0) scores the server's own "
                    "peaks, on the server's axis")
        axis_klass = _axis_class(_instrument_of(rp)[0], _roster_class(peaks))
        # The calibration's band steps (batch.axisframe), read from every item's served
        # axis fingerprint and put in front of the lock model: an Orbitrap, the lock-model
        # path, no hold, `axis_fingerprints` 'auto' or 'refresh'. All or nothing: every item
        # needs a usable document of one calibration, else no frame (the record says why).
        frame, frame_record = None, None
        wanted, why_not = _frame_wanted(axis_fingerprints, axis_klass, mass_axis, hold, axis_ids)
        if wanted:
            frame, frame_record = _batch_frame(client, axis_ids, prof.polarity, axis_fingerprint_dir, log,
                                               use_cache=axis_fingerprints != "refresh")
        elif axis_fingerprints == "off":
            log(f"[mass-axis] {why_not}")
        ts_peaks, axis_info, axis_table = measure_axis(
            ts_peaks, prof.name, axis_klass,
            hold=hold, mode=mass_axis, polarity=prof.polarity,
            reagent_elements=axis_reagent_elements(prof.adducts), log=log,
            frame=frame, frame_record=frame_record,
            context=_axis_context(context, log, reagent_profile=assign_kw.get("reagent_profile") or prof.name,
                                  adducts=assign_kw.get("adducts") or list(prof.adducts)))
        _TA.attach_extrap(axis_info)          # a fitted TOF axis records its measured extrapolation term E(d)
        if axis_table is not None:
            axis_table.to_csv(os.path.join(TAB, "mass_axis.csv"), index=False)
        tof_axis_table = axis_info.pop("_tof_axis_table", None)
        if tof_axis_table is not None and len(tof_axis_table):
            tof_axis_table.to_csv(os.path.join(TAB, "tof_axis.csv"), index=False)
        selfcal_table = axis_info.pop("_tof_selfcal_table", None)
        if selfcal_table is not None and len(selfcal_table):
            selfcal_table.to_csv(os.path.join(TAB, "tof_selfcal.csv"), index=False)
        cfg.axis_trend_owner = _axis_trend_owner(axis_info)
        if cfg.axis_trend_owner:
            log(f"[mass-axis] the applied {cfg.axis_trend_owner} carries the m/z-dependent centre: no file fits a "
                "mass trend of its own on top of it (passes.calibrate)")
        carry = (axis_info.get("tof_axis") or {}).get("carryover")
        if carry and carry.get("readings"):
            # the other reagent's clusters the probe located in THIS batch's spectra: every file's pass 0 commits
            # them on their channel, which no organic pass opens (PassConfig.carried_*)
            cfg.carried_channels = (str(carry["adduct"]),)
            cfg.carried_readings = tuple(tuple(str(x) for x in r) for r in carry["readings"])
            log(f"[tof-axis] pass 0 reads {carry['adduct']} for the "
                f"{len(cfg.carried_readings)} located {carry['reagent']} cluster(s): "
                + ", ".join(r[0] for r in cfg.carried_readings))
        locks_table = axis_info.pop("_locks_table", None)
        if locks_table is not None and len(locks_table):
            locks_table.to_csv(os.path.join(TAB, "mass_axis_locks.csv"), index=False)
        frame_table = axis_info.pop("_frame_table", None)
        if frame_table is not None and len(frame_table):
            frame_table.to_csv(os.path.join(TAB, "mass_axis_frame.csv"), index=False)
        if axis_info["applied"]:
            axis_args = (axis_ids, axis_info["wave"])
            IO.set_axis_correction(*axis_args)
    axis_info = {"mode": mass_axis, **axis_info}
    tof_error_rec = _tof_error_model(cfg, ts_peaks, axis_info, tof_axis_table, rp, log)
    if trace_first:
        # TRACE-FIRST: no files are selected -- the batch's persistent ions are
        # built as traces, centred, gated and handed to the engine as ONE
        # synthetic sample (batch.tracefirst), which then goes through the same
        # merge / reconciliation / stamp / residual stages as a cover file.
        if ts_peaks is None:
            raise ValueError("trace-first needs the batch time series (ts_peaks=)")
        from peaky.batch import tracefirst as TFT
        log("[phase] traces")
        if rp is None:
            raise ValueError(
                "could not measure the peak width from this batch's raw profile; pass "
                "--resolving-power <R> (the instrument's resolving power) instead")
        trace_sample = TFT.build_trace_sample(
            ts_peaks, sample_id=f"traces-{TFT.slug(batch or 'batch')}", reagent=prof.name,
            resolving_power=rp, episodes=trace_episodes, log=log)
        sample_ids = [trace_sample.sample_id]
        selection = {"method": "trace-first", "k": 1, **trace_sample.summary()}
        log(f"[assign_batch] trace-first: {selection['n_traces']} traces ({selection['n_seeds']} "
            f"seeds + {selection['n_satellites']} satellite positions) from {selection['n_spectra']} "
            f"spectra -> one synthetic sample")
        log("[phase] assign")
    # The width model the SELECTION groups its universe by (cover, episode and residual
    # stages; sampling module note, OBSERVABLES): the measured one when it passes the
    # plausibility guard, else None -- the tol_ppm bins, flagged. The per-file runs keep `rp`.
    rp_sel, width_rec = _selection_width_model(
        rp, ts_peaks if ts_peaks is not None else peaks, cfg.instrument_class, log, tol_ppm=tol_ppm)
    # THE COVERAGE RULE's table (sampling module note): the batch's per-peak table -- every row's
    # brightness (the line scorer's S/N) and its unit, once. Long files' slices join it later, once
    # the cover and the episode stage have picked and only when the residual stage will run
    # (`_slices_for_batch`, after the gate is resolved below): the cover and the episodes read the
    # file averages only.
    _bsrc = ts_peaks if ts_peaks is not None else peaks
    _per_peak = _bsrc is not None and SS.is_per_peak(_bsrc) and "sample_item_id" in _bsrc.columns
    selection_slices = None
    slice_tab = None
    virtual_tables: dict = {}      # a selected slice -> its assign.run kwargs (_slice_assignment)
    # the sample ids each selection stage added, in order (THE COVERAGE RULE's record)
    stage_ids: dict = {"cover": [str(s_) for s_ in sample_ids]} if sample_ids is not None else {}
    s_per_spectrum_job = None      # the cover's measured wall per spectrum per job (the rule's estimate)
    rule_src, rule_sn, _brec, units_src, rule_units = None, None, None, None, None
    if _per_peak:
        rule_src = _bsrc
        _rsn, _brec = SS.brightness(_bsrc)
        rule_sn = _rsn.to_numpy(dtype=float)
        units_src = rule_units = SS.unit_ids(_bsrc, tol_ppm=tol_ppm, resolution=rp_sel)
        del _rsn
    # S1, the HC0 read (batch/halclusters.py): the whole-cluster halogen / S / Si read of every bright
    # unit of an Orbitrap batch, its nulls, the routes and the (b) dispatch list -- the worker state
    # the per-file runs read (halclusters.set_table) and batch_summary['halclusters']. Never on a TOF
    # or a trace-first batch; no server call; one read whatever --jobs
    _HC.clear_table()
    hc_table, hc_summary = _hc0_read(_bsrc, units_src, rule_sn, rp, prof, cfg.instrument_class, bright_sn,
                                     per_peak=_per_peak, trace_first=trace_sample is not None, log=log)
    if sample_ids is None:
        # greedy presence set-cover over the batch's m/z bins. Needs the per-PEAK
        # table: the pipeline passes it as ts_peaks; `peaks` may already be one.
        # The cover runs before any sample is assigned and is not quick on a big
        # batch, so it owns the phase for its duration (the caller already said
        # `assign`); the marker is handed back below, once the picks are in.
        log("[phase] select")
        src = ts_peaks if ts_peaks is not None else peaks
        if not SS.is_per_peak(src):
            raise ValueError("sample selection needs the per-peak batch table "
                             "(mz + height per peak): pass ts_peaks= (the batch "
                             "time series) or a per-peak peaks=")
        # the universe's unit: OBSERVABLES when the batch's peak-width model was
        # measured above and passes the plausibility guard (sampling module note,
        # OBSERVABLES), else the tol_ppm bins
        sel = SS.select_cover_samples(src, k_min=k_min, k_max=k_max,
                                      min_gain=min_gain, min_prevalence=min_prevalence,
                                      tol_ppm=tol_ppm,      # = the merge's tolerance
                                      resolution=rp_sel,
                                      units=units_src if src is _bsrc else None)
        selection = dict(sel.attrs.get("selection", {}))
        sample_ids = sel["sample_item_id"].tolist()
        stage_ids = {"cover": [str(s_) for s_ in sample_ids]}
        log(f"[assign_batch] {SS.describe(selection)}")
        _warn = SS.k_max_warning(selection)
        if _warn:
            log(f"[assign_batch] WARNING: {_warn}")
        if episodes:
            # THE EPISODE STAGE (sampling.py): THE COVERAGE RULE -- every episodic
            # unit peaking at S/N >= bright_sn gets its peak spectrum (and its
            # episode's, + neighbours); no budget, outside the cover's stop rule;
            # k_episode_max is an optional safety cap. The file averages only.
            _same = src is _bsrc and rule_sn is not None
            episode_univ = SS.episode_universe(src, tol_ppm=tol_ppm, min_sn=bright_sn, resolution=rp_sel,
                                               brightness=rule_sn[:len(src)] if _same else None,
                                               units=units_src if _same else None)
            esel = SS.select_episode_samples(src, episode_univ, assigned=sample_ids,
                                             k_max=k_episode_max)
            episode_flag_files, n_episode_files = _file_episode_stage(esel, selection, stage_ids, TAB)
            if len(esel):
                esel = esel.copy()
                esel.attrs = {}
                esel["pick"] = np.arange(len(sel) + 1, len(sel) + 1 + len(esel))
                esel["episode"] = esel["episode"].astype("Int64")
                _sel_attrs = dict(sel.attrs)
                sel = sel.copy()
                sel.attrs = {}
                sel = pd.concat([sel, esel], ignore_index=True)
                sel.attrs = _sel_attrs
                sample_ids = sample_ids + esel["sample_item_id"].tolist()
            log(f"[assign_batch] {SS.describe_episodes(selection['episodes'])}")
            _warn = SS.episode_budget_warning(selection["episodes"])
            if _warn:
                log(f"[assign_batch] WARNING: {_warn}")
        sel.to_csv(os.path.join(TAB, "selected_samples.csv"), index=False)
        log("[phase] assign")     # cover picked; everything past here is the run
    elif episodes and episode_groups is not None and trace_sample is None and _per_peak:
        # THE POOLED EPISODE STAGE (sampling module note): the pool's cover came in as sample_ids;
        # each group's episodes (its own universe, as its batch's) and the pool's own, picked by the
        # batch's rounds with a per-group and a total cap. The picks are this run's episode files,
        # assigned, targeted and flagged as a batch's are; the caller lists them (`episode_samples`)
        log("[phase] select")
        episode_univ = SS.pool_episode_universe(_bsrc, groups=episode_groups, scope=episode_scope,
                                                tol_ppm=tol_ppm, min_sn=bright_sn, resolution=rp_sel,
                                                brightness=rule_sn, units=units_src)
        esel = SS.select_episode_samples(_bsrc, episode_univ, assigned=sample_ids, k_max=k_episode_max,
                                         group_of=episode_groups, k_group_max=k_episode_group_max)
        episode_flag_files, n_episode_files = _file_episode_stage(esel, selection, stage_ids, TAB)
        if len(esel):
            esel = esel.copy()
            esel.attrs = {}
            esel["pick"] = np.arange(len(sample_ids) + 1, len(sample_ids) + 1 + len(esel))
            esel["episode"] = esel["episode"].astype("Int64")
            sample_ids = list(sample_ids) + esel["sample_item_id"].tolist()
            pool_episode_sel = esel
        log(f"[assign_batch] pooled {SS.describe_episodes(selection['episodes'])}")
        _warn = SS.episode_budget_warning(selection["episodes"])
        if _warn:
            log(f"[assign_batch] WARNING: {_warn}")
        log("[phase] assign")
    # the S/N the line scorer would judge each row at (sampling module note, BRIGHTNESS):
    # recorded on EVERY path -- the cover, trace-first, a pooled run's or a caller's own
    # sample ids -- whenever the batch's per-peak table is here (computed above, once)
    if _brec is not None:
        selection["brightness"] = _brec
        # the scorer judges a file that cannot judge its own S/N column by the same batch
        # verdict the brightness read (local_scoring module note, TOO FEW BANDS)
        if (_brec.get("batch_verdict") or {}).get("source") is not None:
            batch_snr_args = ([str(s_) for s_ in pd.unique(_bsrc["sample_item_id"])], _brec["batch_verdict"])
            _register_batch_snr(*batch_snr_args)     # cleared when run exits, by any route
        log(f"[assign_batch] brightness: {_brec['source']} S/N "
            f"({_brec['samples_by_source']} samples), {_brec['n_bright']:,} of "
            f"{_brec['n_rows']:,} rows at >= {SS.BRIGHT_SN:g}"
            + (f"; {_brec['note']}" if _brec.get("note") else ""))
    # the guard's record, and the unit each selection stage counted in (honest per stage: a
    # pooled run's cover is picked on bins before any model exists, its residual stage here)
    selection["width_model"] = width_rec
    if rp is not None and not width_rec["trusted"]:
        selection["width_model_untrusted"] = width_rec["reason"]
    selection["units"] = {"cover": (selection.get("unit") or "given")
                          if selection.get("method") != "trace-first" else "trace",
                          **({"episodes": (selection.get("episodes") or {}).get("unit")}
                             if "episodes" in selection else {})}
    log(f"[assign_batch] {prof.label} context={context!r}: "
        f"{len(sample_ids)} selected files -> {pfdir}")

    # Force the reagent's analyte channels (we know the reagent at batch level) so
    # a per-sample match gap can't flip polarity / mis-assign a file. Caller can
    # still override via assign_kw['adducts'].
    assign_kw.setdefault("adducts", list(prof.adducts))
    # The hydrocarbon-on-N-cluster re-read (cleanup.relabel_reagent_n_adducts) is
    # decided ONCE on the merged ledger below, not per file. Its skip key -- does
    # this hydrocarbon show its own [M+H]+ -- is a presence test that flips with
    # each file's S/N: on the 15-file uronium run C15H22 [M+NH4]+ kept its reading in
    # the 14 files that also held C15H22 [M+H]+ and was re-read to C15H25N [M+H]+
    # in the one file that did not -- a "disagreement" the spectra never had,
    # and a phantom minority reading for the vote. The merged ledger holds the
    # union of every file's [M+H]+ rows, so the same rule applied there gives the
    # batch one answer. An explicit reagent_n_relabel=True in assign_kw restores
    # the per-file re-read (and the merged-level pass then stands down).
    assign_kw.setdefault("reagent_n_relabel", False)
    # --corroborate: the neutrals of the named sources, or a ready set -- the
    # merge vote's cross set (the vote class is computed per file in `_apply`);
    # the Orbitrap-class run dirs among the sources also give the evidence
    # scale's other-source partners (below, at the pooled level). The paths are
    # recorded so the run says what corroborated it.
    cross_members: list = []
    cross_unclassed: list = []
    cross_dropped: list = []
    cross_not_judged: list = []
    cross_roles: list = []
    if isinstance(corroborate, (set, frozenset)):
        cross_sources, cross = [], {str(x) for x in corroborate}
        if cross_set_strict:
            # a ready neutral set (a direct caller) carries no source to class
            cross_unclassed.append({"source": "<neutral set>", "reason": EV.CROSS_STRICT_UNCLASSED["no_width_model"],
                                    "reason_code": "no_width_model", "read_by": "default rule",
                                    "n_neutrals": len(cross)})
            cross_not_judged.extend({"source": "<neutral set>", "neutral": n, "read_by": "default rule",
                                     "reason_code": "no_width_model"} for n in sorted(cross))
    else:
        cross_sources = [str(x) for x in (corroborate or [])]
        if cross_set_strict:
            # --cross-set-strict (only narrows the default set): a TOF partner run counts a neutral the default
            # rule holds only with a line of its own heavy element or
            # a curated-list identity of its merged row, on a merged row held Assigned (evidence.vote_cross_neutrals)
            cross = EV.vote_cross_neutrals(cross_sources, strict=True, members=cross_members,
                                           unclassed=cross_unclassed, scope=strict_scope, dropped=cross_dropped,
                                           not_judged=cross_not_judged, roles_used=cross_roles)
        else:
            cross = EV.vote_cross_neutrals(cross_sources)
    # the batch's width model -> every per-file `resolvability` stage (never re-measured per file)
    # and the per-file evidence stage's instrument class
    assign_kw["resolving_power"] = rp
    # the reagent profile whose adducts span the evidence level's enumeration space
    assign_kw.setdefault("reagent_profile", prof.name)
    if cross_sources:
        log(f"[assign_batch] --corroborate: {len(cross)} neutral(s) from {len(cross_sources)} source(s)")
    # labelled-reagent covalent-product rescue (e.g. 15N-organonitrates); no-op
    # for every unlabelled reagent profile.
    if getattr(prof, "label_isotope", None):
        assign_kw.setdefault("label_isotope", prof.label_isotope)
        assign_kw.setdefault("label_max", prof.label_max)
    # the bottle's isotopic purity -> the '^X' impurity line in both the local
    # scorer's envelope and peaky's own (isotopes.set_label_purity). None => default.
    if getattr(prof, "purity", None) is not None:
        assign_kw.setdefault("label_purity", prof.purity)
    # thread the batch TS to the per-sample run so pass-7 (certified-neutral)
    # can use member-channel co-variation as OPTIONAL corroboration. Guarded:
    # the pass is fully functional with ts_peaks=None (single-sample runs, or
    # batches whose mass range excludes the reagent ions).
    if ts_peaks is not None:
        # with its attrs: the per-file run's replay key digests them (assign.run drops
        # them on its first line), and the -j transfer parquet is written from this frame
        assign_kw.setdefault("ts_peaks", _series_with_attrs(ts_peaks, ts_attrs))
    # Admission gate, persistence path: the batch's per-bin occurrence table
    # (fraction of spectra in which each m/z bin holds a peak), computed ONCE
    # from the batch time series and handed to every per-sample run. A peak
    # whose bin recurs in >= the resolved threshold (a number given as
    # occurrence_min, or the batch's Otsu split for "auto") of the spectra is
    # eligible for formula search even below the height gate (see
    # assignment/admission.py). Binned at this run's `tol_ppm` -- the same
    # tolerance the merge below uses (default sampling.BATCH_TOL_PPM).
    from peaky.assignment import admission as ADM
    from peaky.batch import traces as TR
    # READ the cfg built + height-resolved above; never rebuild one here, which
    # would gate the batch on a config that skipped that resolution.
    _cfg = assign_kw["cfg"]
    occurrence_min = getattr(_cfg, "occurrence_min", ADM.DEFAULT_OCCURRENCE_MIN)
    _on = isinstance(occurrence_min, str) or (occurrence_min is not None and float(occurrence_min) > 0)
    occ_info = {"occurrence_min": occurrence_min, "occurrence_threshold": None,
                "n_peaks": 0, "n_persistent_peaks": 0, "n_persistent_traces": 0,
                "n_spectra": 0, "tol_ppm": tol_ppm}
    # ONE m/z-sorted index of the batch's peaks (batch.traces.PeakIndex) serves the
    # admission table here AND the trace reconciliation of the merged ledger below,
    # so a peak's occurrence, its trace and its stamp are one object at one rule.
    _idx = TR.PeakIndex(ts_peaks, tol_ppm=tol_ppm) if ts_peaks is not None and len(ts_peaks) else None
    # absolute hours per index sample code, for the rolling centre and the
    # drift-following stamp (`rolling_centre`); None without timestamps
    _hours = _TSN.sample_hours(_idx, ts_peaks) if rolling_centre and _idx is not None else None
    _occ, _thr = assign_kw.get("occurrence"), None
    if _on and _idx is not None and _occ is None:
        _occ = ADM.bin_occurrence(ts_peaks, tol_ppm=tol_ppm, index=_idx)
        assign_kw["occurrence"] = _occ
    if _on and _occ is not None:
        _thr = ADM.resolve_threshold(_cfg, _occ)
        _n_pers = int((pd.to_numeric(_occ["occurrence"], errors="coerce") >= _thr).sum()) \
            if _thr is not None else 0
        occ_info.update(n_peaks=int(len(_occ)), occurrence_threshold=_thr,
                        n_spectra=int(_occ.attrs.get("n_samples", 0)),
                        tol_ppm=float(_occ.attrs.get("tol_ppm", tol_ppm)),
                        n_persistent_peaks=_n_pers,
                        n_persistent_traces=ADM.persistent_trace_count(_occ, _thr))
        if _thr is None:
            log(f"[assign_batch] admission: persistence path off -- {ADM.why_off(_cfg, _occ)}")
        else:
            log(f"[assign_batch] admission: {occ_info['n_persistent_peaks']} of {occ_info['n_peaks']} "
                f"batch peaks (~{occ_info['n_persistent_traces']} ions) persist in >= {_thr:.2f} of "
                f"{occ_info['n_spectra']} spectra (threshold {occurrence_min!r}"
                + (f" = Otsu split {_occ.attrs.get('auto_threshold'):.2f}" if isinstance(occurrence_min, str) else "")
                + ") -> eligible below the height gate")
    # The brightness floor. An UNSET multiple resolved to the 'auto' policy above:
    # derive it from this batch's own peaks (admission.derive_height_cutoff_x_edge
    # -- the smallest grid multiple whose admitted peaks are at most
    # MAX_TRANSIENT_SHARE transient), stamp the NUMBER on the cfg every per-file
    # run copies, and say where it came from. No table to derive from (path off,
    # too few spectra, no time series) -> the package default, and the source
    # says why.
    gate_info: dict = {}
    if PA.is_auto_x_edge(_cfg.height_cutoff_x_edge):
        _der = ADM.derive_height_cutoff_x_edge(_occ, _thr)
        if _der is not None:
            _cfg.height_cutoff_x_edge = x_edge = float(_der["x_edge"])
            _pf = _der.get("picker_tail_fraction")
            _pf_txt = "n/a" if _pf is None else f"{_pf * 1e4:.1f} in 10 000"
            _tail = (f"{_pf_txt} peaks sit below {_der['picker_tail_x']:.2f}x their sample's edge, "
                     f"threshold {_der['picker_fraction_min'] * 1e4:.0f}")
            if _der.get("picker_into_noise"):
                x_edge_source = (f"derived from the batch's own peaks: the picker picks into the noise "
                                 f"({_tail}) and {_der['share_at_x']:.0%} of the peaks above {x_edge:g}x "
                                 f"the noise edge are transient (at most {_der['max_transient_share']:.0%} "
                                 f"allowed; {_der['share_at_1']:.0%} at 1x)"
                                 + ("; the grid's top value still exceeded it" if _der.get("bound") else "")
                                 + f" -- requested by {x_edge_source}")
            else:
                x_edge_source = (f"derived from the batch's own peaks: the picker stops at the noise edge "
                                 f"({_tail}), so the floor stays {x_edge:g}x "
                                 f"({_der['share_at_1']:.0%} of the peaks above it are transient)"
                                 f" -- requested by {x_edge_source}")
            gate_info = dict(_der, source=x_edge_source)
        else:
            _cfg.height_cutoff_x_edge = x_edge = float(PA.DEFAULT_HEIGHT_CUTOFF_X_EDGE)
            _why = ADM.why_off(_cfg, _occ) if _on else "occurrence_min switches the persistence path off"
            x_edge_source = (f"the package default {x_edge:g}x -- 'auto' had nothing to derive "
                             f"from ({_why})")
        log(f"[gate] height cutoff = {x_edge:g}x the sample's noise edge (from {x_edge_source})")
    # ---- THE COVERAGE RULE's universe, admission and slices (sampling module note) -------------
    # The per-file runs admit by the batch's bright bar (admission.admit_labels: height OR
    # brightness OR persistence); the rule reads the SAME function per row, so a unit is held only
    # where its file's run would search it. Built here, after the gate is resolved and before any
    # file is assigned (the per-file ledgers carry its `single_spectrum` tag).
    if getattr(_cfg, "admit_bright_sn", None) is not None:
        _cfg.admit_bright_sn = float(bright_sn)     # the batch's bright bar (PassConfig(admit_bright_sn=None): off)
    rule, rule_admit = None, None
    slices_incomplete = None
    if _per_peak:
        _gate_x = float(_cfg.height_cutoff_x_edge_resolved)
        _gate_abs = _cfg.height_cutoff_cps

        def _admit_rows(tab, sn):
            gate = SS.file_gate_cps(tab, x_edge=_gate_x, gate_cps=_gate_abs)
            return SS.admissible_rows(tab, brightness=sn, gate=gate, bright_sn=_cfg.admit_bright_sn,
                                      occurrence_table=_occ, occurrence_threshold=_thr) != ADM.ADMIT_NONE

        rule_admit = _admit_rows(rule_src, rule_sn)
        rule = SS.bright_rule(rule_src, brightness=rule_sn, min_sn=bright_sn, tol_ppm=tol_ppm, resolution=rp_sel,
                              units=rule_units, admissible=rule_admit)
        # long files' slices (batch/slices.py): only when the residual stage will run, after
        # the cover and the episode stage, and only the files where a slice could hold a unit their
        # picks do not (`_slice_candidates`)
        if residual and ts_peaks is not None and _SLC.enabled(slice_above, slice_min):
            _picked = [str(s_) for s_ in (sample_ids or [])]
            selection_slices, slice_tab = _slices_for_batch(
                client, peaks, slice_above, slice_min, refresh_slice_cache, _per_peak, log,
                candidates=functools.partial(_slice_candidates, table=rule_src, rule=rule, sn=rule_sn,
                                             held=rule.held(_picked), bright_sn=float(bright_sn),
                                             batch_verdict=(_brec or {}).get("batch_verdict")))
            if selection_slices is not None and selection_slices.get("incomplete"):
                slices_incomplete = selection_slices["skipped"]
            if slice_tab is not None:
                rule_src = _rule_table(_bsrc, slice_tab)
                _rsn, _brec = SS.brightness(rule_src)
                rule_sn = _rsn.to_numpy(dtype=float)
                del _rsn
                rule_units = SS.unit_ids(rule_src, tol_ppm=tol_ppm, resolution=rp_sel)
                rule_admit = _admit_rows(rule_src, rule_sn)
                rule = SS.bright_rule(rule_src, brightness=rule_sn, min_sn=bright_sn, tol_ppm=tol_ppm,
                                      resolution=rp_sel, units=rule_units, admissible=rule_admit)
                selection["brightness"] = _brec
        log(f"[assign_batch] coverage rule: {rule.meta['n_universe']} units bright (S/N >= {float(bright_sn):g}) "
            f"in {rule.meta['n_spectra']} files"
            + (f" (+{rule.meta['n_virtual_samples']} time slices)" if rule.meta["n_virtual_samples"] else "")
            + f"; {int(rule_admit.sum()):,} of {len(rule_admit):,} rows admissible")
    if selection_slices is not None:
        selection["slices"] = selection_slices
    # the units the rule classes single-spectrum: their rows are tagged in every per-file ledger
    single_peaks = SS.single_spectrum_peaks(rule_src, rule) if rule is not None else {}
    # TARGETED ASSIGNMENT (assignment/targeted.py): each extra pick's target spans -- the units
    # it newly holds under THE COVERAGE RULE (sampling.pick_targets, in pick order) -- handed to its
    # per-file run; an episode file also searches its episode's units (the episode evidence reads a
    # second episode file's reading of the same ion). Cover files: none (full runs).
    targeting = bool(targeted) and rule is not None and trace_sample is None
    target_spans: dict = {}        # sid -> (n, 2) [lo, hi] m/z of its targets
    target_units: dict = {}        # sid -> (stage, n target units)
    # `episode_targeted=False` (pool only, --episode-full-search): the episode picks run in full, as cover files
    if targeting and episode_targeted and stage_ids.get("episodes"):
        _ep_t = SS.pick_targets(rule, stage_ids["episodes"], before=stage_ids.get("cover", []))
        _ep_spans = (episode_univ.attrs.get("episodic_spans") or {}) if episode_univ is not None else {}
        for _sid in stage_ids["episodes"]:
            _t = _ep_t.get(str(_sid))
            _a = _TGT._target_array(_t)                             # [lo, hi, lo limit, hi limit]
            _e = _TGT._target_array(list(_ep_spans.get(str(_sid), ()) or ()))
            if len(_a) + len(_e):          # a pick with nothing to search stays a full run
                target_spans[str(_sid)] = np.r_[_a, _e]
                target_units[str(_sid)] = ("episodes", int(len(_a)), int(len(_e)))

    # context-unlock the reference peaklists (contaminants always; chemistry-
    # specific lists when the batch OR DATASET name -- the chemistry often lives
    # only in the latter -- matches) -> selection prior + rescue.
    from peaky.assignment import reflists as RL
    # `lists` names lists to activate by id (--lists / $PEAKY_LISTS), beside the
    # keyword-unlocked ones; an unknown id stops the batch here, before any work
    reflists_active, _tags, rl_record = RL.activate(batch or "", dataset or "", getattr(prof, "label", ""),
                                                    record=True, include=lists)
    # how they were activated (which keyword in which name): the evidence
    # scale's context source, per file and pooled (batch_summary["reflists_context"])
    assign_kw.setdefault("reflists_context", rl_record)
    if reflists_active:
        log(f"[assign_batch] reference lists active: {RL.active_versions(reflists_active)} "
            f"(context {sorted(_tags) or 'contaminants-only'})")
    per_file, offsets, per_stats = {}, {}, []
    merge_ledgers: dict = {}   # sid -> what the batch reads of it (targeted.merge_view; a full file: itself)
    full_ledgers: dict = {}    # sid -> its full ledger as written: the merged-ledger
                               # isotopologue gate's decision is recorded there after
                               # the merge (iso_checks.reconcile_per_file)
    scorings: dict = {}        # per-sample pattern_scoring, for the run manifest
    level_frames: dict = {}    # sid -> its ledger's M0/iso rows + predicate columns
                               # (evidence.trim): the batch checks' input
    alias_ties: dict = {}      # sid -> its tied [M+NO3]- rows and whether the tie is alias-only (rule K)
    identified_aux: list = []  # per-file identified-ion rows (reagent/iso/artifact
                               # + analyte ion_formula) for the parquet stamp
    plaus_audit: list = []     # per-file O-monster / carbon-cluster demotes, pooled
    protected_neutrals: set = set()   # curated/cross-channel identities the amine
    #   gate must not re-read (reflist / known-species / certified provenance) --
    #   e.g. NBBS, whose weak isobar-contaminated NH4 trace fails the tracking test
    #   yet is a genuine Keller-list contaminant adduct.
    known_pool: list = []      # every file's known-species evidence (known_evidence):
    #   the committed known: rows and the leads pass 0 left on the claims it
    #   refused -- pooled and decided once on the merged ledger (lock_known_species)
    stages: dict = {}          # sid -> STAGE_COVER | STAGE_RESIDUAL (align() reads it)
    n_jobs = _resolve_jobs(n_jobs, len(sample_ids))
    ts_path_written: list = []  # the raw-TS parquet the worker pool loads: written once

    searched_windows: dict = {}    # sid -> its search windows (a targeted file) or None (a full file)
    pick_wall: dict = {}           # sid -> the wall time of its per-file run (s)
    residual_scope: list = []      # [(m/z lo, m/z hi) of the residual units] once the residual stage runs
    scope_counts: dict = {}        # sid -> (kept, total) M0 rows under the trace-first scope
    # the batch-pooled tier calibration (assignment/calpool.py): decided ONCE, the
    # first time a per-file stage returns a file its own core could not calibrate,
    # from every per-file ledger assigned so far; then lent to every such file
    pool_ledgers: dict = {}        # sid -> the per-file stages' ledgers, as their runs returned them
    pool_cals: dict = {}           # sid -> (mu, sigma) of each file that calibrated alone
    pool_state: dict = {"pool": None, "files": {}}   # the Pool; sid -> what apply_pool did
    # the calibration file (--tier-calibration, assignment/calfile.py): read only for
    # a file neither its own core nor the batch's pool calibrates; decided once
    # (`_file_pool`): the Pool it lends as campaign / lent, or why it lends nothing
    file_state: dict = {"decided": False, "pool": None, "as": None, "reason": None, "files": {}}
    _cal_record = getattr(cfg, "tier_calibration", None)

    def _file_pool(need_ledgers: dict):
        """The calibration file's Pool (source campaign / lent) or None, decided
        once against the batch's reagent, polarity, instrument class, scan range
        and days (calfile.choose; lending across reagents only with
        `tier_calibration_lent`; a lent window only when the mass-accuracy transfer
        check passes on `need_ledgers`, the uncalibrated files' own core scatter,
        calfile.receiving_scatter, or the json carries the forced same-reagent
        lend, `--tier-calibration-force`: its refusal is then recorded as
        overridden and the flatness warning logged); the reason it lends nothing
        is logged once."""
        if file_state["decided"]:
            return file_state["pool"]
        file_state["decided"] = True
        if not _cal_record:
            return None
        from peaky.assignment import calfile as _CF
        from peaky.assignment import tiers as _TP
        facts = _CF.series_facts(ts_peaks if ts_peaks is not None else peaks)
        recv = _CF.receiving_scatter(need_ledgers, reagent=prof.name,
                                     polarity="positive" if prof.polarity == "+" else "negative",
                                     carry=axis_info.get("edge_carry"))
        det: dict = {}
        src_, why_ = _CF.choose(_cal_record, reagent=prof.name, polarity=prof.polarity,
                                instrument_class=cfg.instrument_class, scan_range=facts["scan_range"],
                                days=facts["days"], lent_ok=bool(getattr(cfg, "tier_calibration_lent", False)),
                                recv=recv, detail=det,
                                **({"force": True, "receiver_pairs": _CF.assigned_pairs(need_ledgers)}
                                   if _cal_record.get("_force") else {}))
        file_state.update(**{"as": src_, "reason": why_, "facts": facts, "transfer": det or None})
        if src_ is None:
            log(f"[calpool] WARNING: the calibration file is not lent: {why_}")
            return None
        if det.get("overridden"):
            # the forced same-reagent lend: the refusal stays in the record, the flatness is a warning only
            file_state["forced"] = True
            file_state["flatness"] = _CF.flatness(need_ledgers, sigma=float(_cal_record["width"]["sigma"]),
                                                  carry=axis_info.get("edge_carry"))
            log(f"[calpool] WARNING: FORCED ({_CF.FORCE_FLAG}): the transfer check refused and is overridden: "
                f"{det.get('verdict')}")
            for line_ in _CF.flatness_text(file_state["flatness"]):
                log(f"[calpool] {line_}")
        file_state["pool"] = _CF.as_pool(_cal_record, src_, abs_floor_mda=_TP._abs_floor(cfg))
        w_ = _cal_record["width"]
        log(f"[calpool] the calibration file {str(_cal_record.get('_sha256'))[:12]} is read as {src_}: "
            f"{float(w_['mu']):+.3f} ± {float(w_['sigma']):.3f} ppm (basis {w_.get('basis')}; reagent "
            f"{_cal_record.get('reagent')}, scan range {_cal_record.get('scan_range')}; the batch "
            f"{prof.name}, {facts['scan_range']})")
        return file_state["pool"]

    def _keep_pool_inputs() -> bool:
        """Whether a per-file run keeps what the pooled calibration re-applies
        (assign.run keep_pool_inputs: an uncalibrated file's tier-time ledger
        copy): until the batch's pool is decided, and after only when it, or the
        calibration file, has a calibration to lend."""
        if pool_state["pool"] is None or pool_state["pool"].cal is not None:
            return True
        return bool(_cal_record) and (not file_state["decided"] or file_state["pool"] is not None)

    def _vote_class(led, stats):
        """The reading's vote class over one file's ledger AS ITS RUN RETURNED IT
        (evidence.vote_classes; see VOTE_CLASS), indexed by the ledger's rows."""
        return EV.vote_classes(EV.trim(led), cross=cross, resolution=rp,
                               halogen=(stats or {}).get("reagent_halogen", EV.DETECT_HALOGEN))

    def _apply(sid, led, plaus, stats, stage, scoring=None):
        """Parent-side reduce (called in sample_ids order): write the per-file CSV
        and fold this sample into the accumulators. Order-fixed so align() -- which
        has order-sensitive tie-breaks -- yields byte-identical output either path.

        Under TRACE-FIRST a residual file may only ADD what the trace stamp left
        unexplained: its M0 rows are kept within `tol_ppm` of a residual bin and
        dropped elsewhere. Otherwise ten per-file ledgers of a noisy TOF would
        merge back in on top of the traces -- the per-file lottery trace-first
        exists to avoid -- and out-vote a trace's reading (measured: a Candidate
        on the trace ledger re-read as Assigned by three residual files)."""
        # the trace-first sample hands in its class computed BEFORE the trace
        # columns were merged on (see the call): carried as a private column,
        # never written
        own_class = led.pop(_OWN_VOTE_CLASS) if _OWN_VOTE_CLASS in led.columns else None
        if sid in virtual_tables:
            # a time slice of a long file (THE COVERAGE RULE): its rows name the file and the window
            led["parent_sample_item_id"] = virtual_tables[sid]["parent"]
            led["slice_t0"] = int(virtual_tables[sid]["t0"])
            led["slice_t1"] = int(virtual_tables[sid]["t1"])
        if episode_flag_files:
            # the episode stage's row flag (sampling.episode_row_flags): on every
            # per-file ledger of a batch with an episode file, True on the rows of
            # an episode's files whose peak is on an episodic bin
            led["episode"] = SS.episode_row_flags(led, sid, episode_univ, episode_flag_files,
                                                  tol_ppm=tol_ppm)
        if single_peaks:
            # THE COVERAGE RULE's class on the row (sampling.single_spectrum_row_flags): True on the rows
            # of a unit bright in one file only (the merge carries it, the unidentified table reads it)
            led["single_spectrum"] = SS.single_spectrum_row_flags(led, sid, single_peaks)
        led.to_csv(os.path.join(pfdir, f"{sid}_ledger.csv"), index=False)
        full_ledgers[sid] = led
        # a TARGETED file speaks for the batch only on its target units (targeted.merge_view, THE MERGE
        # SCOPE); a full file's view is its ledger itself
        mv = merge_ledgers[sid] = _TGT.merge_view(led)
        level_frames[sid] = EV.trim(mv)
        alias_ties[sid] = _LT.alias_only_ties(mv)
        plaus_audit.extend(plaus)
        protected_neutrals.update(_protected_neutrals(mv))
        known_pool.extend(known_evidence(mv, src=sid))
        m0 = _m0(mv)
        # the reading's vote class (private to the vote: the decision it has
        # always read, over this file's facts, the --corroborate cross set, the
        # batch's width model and the reagent halogen the file's own run read --
        # the declared channels' (C43), carried back in its stats) -- joined by
        # row before any subset below
        # (over the FULL ledger on purpose: a scope row's class is read on the file's own facts as its run
        # returned them, closest to its full run's; only scope rows keep a class, m0 being the view's)
        vc = own_class if own_class is not None else _vote_class(led, stats)
        m0[VOTE_CLASS] = pd.to_numeric(vc.reindex(m0.index), errors="coerce").fillna(0).astype(int)
        if stage == STAGE_RESIDUAL and trace_sample is not None and residual_scope:
            # a row is in scope when it is ON a residual unit (its m/z inside the unit's
            # span over the batch, +- the bin tolerance), not within tol_ppm of the
            # unit's centroid: an observable is up to one FWHM wide
            keep = _residual_scope_keep(m0["mz"], residual_scope[0], tol_ppm)
            scope_counts[sid] = (int(keep.sum()), int(len(m0)))
            log(f"[assign_batch]   {sid}: trace-first scope keeps {int(keep.sum())} of "
                f"{len(m0)} M0 rows (those on a residual bin)")
            m0 = m0[keep]
        per_file[sid] = m0
        stages[sid] = stage
        from peaky.batch import timeseries as _TSI
        identified_aux.append(_TSI.identified_rows(mv))
        try:
            offsets[sid] = IO.estimate_offset(IO.fetch_peaks(client, sid, use_cache=True))
        except Exception:
            offsets[sid] = None
        # What this sample's candidates were scored at: the record the run
        # returned. Since C42 a run may re-score at the mass trend its own
        # calibration accepted, and that lives in the process that ran it -- a
        # spawned worker's -- so the parent re-reading the sample would record the
        # constant offset for a file scored at the trend (and a decoy arm would
        # inherit the wrong one). The parent's own read is the fallback only.
        if scoring is not None:
            scorings[sid] = dict(scoring)
        else:
            try:
                scorings[sid] = IO.scoring_snapshot(client, sid)
            except Exception:      # provenance must not fail a completed sample
                scorings[sid] = None
        st = dict(stats)
        st.update(sample_id=sid, offset_ppm=offsets[sid],
                  n_M0=int((led["role"] == "M0").sum()) if "role" in led.columns else None)
        if residual:
            st["stage"] = stage        # stage provenance rides with the switch
        per_stats.append(st)
        log(f"[assign_batch]   {sid}: offset={offsets[sid]}")

    def _pool_tiers(runs: list, record: bool = True) -> None:
        """The batch-pooled tier calibration over one per-file stage's results
        (`runs`: dicts of sid, ledger, plaus, stats, pool_inputs, in sample_ids
        order), before they are folded: every file whose own core did not
        calibrate the tier engine (stats `degeneracy_cal` null) is given the
        batch's pooled calibration (calpool.apply_pool) when the pool has one --
        its degeneracy, tiers, degeneracy-keyed flags and its own evidence level
        re-applied, its stats saying so (`tier_calibration` 'pooled', the lent
        `degeneracy_cal`, which the pooled levels then read as its window). The
        width lent is the run sigma of the files that calibrated alone, when any
        did (`Pool.run_window`). A calibrated file is untouched; with no
        uncalibrated file the pool is never built. Every run's `pool_inputs`
        (the tier-time ledger copy) is released here, before the fold."""
        try:
            _pool_tiers_apply(runs, record)
        finally:
            for r in runs:
                r["pool_inputs"] = None

    def _pool_tiers_apply(runs: list, record: bool = True) -> None:
        from peaky.assignment import calpool as _CP
        from peaky.assignment import ledger as _L
        from peaky.assignment import tiers as _TP
        from peaky.chem import reagents as _RGP
        for r in runs:
            if not record and r["sid"] in pool_ledgers:
                continue    # an evidence top-up re-run: the file's full ledger and own calibration stay recorded
            pool_ledgers[r["sid"]] = r["ledger"]   # full, not merge_view: the pooled core is the mass axis, not a reading
            _own = (r["stats"] or {}).get("degeneracy_cal")
            if _own is not None:
                pool_cals[r["sid"]] = (float(_own["mu"]), float(_own["sigma"]))
        need = [r for r in runs if "degeneracy_cal" in (r["stats"] or {}) and r["stats"]["degeneracy_cal"] is None]
        if not need:
            return
        if pool_state["pool"] is None:
            _key = _RGP.reagent_for_adducts(list(prof.adducts or []))
            _masses = [m for (_l, m, _f) in _RGP.build_library(_key)] if _key else []
            pool_state["pool"] = _CP.pool_calibration(
                pool_ledgers, polarity="positive" if prof.polarity == "+" else "negative",
                reagent_masses=_masses, abs_floor_mda=_TP._abs_floor(cfg), klass=cfg.instrument_class,
                # the batch axis model's edge carry: a core row past its edge on the carried scale
                carry=axis_info.get("edge_carry"))
            if pool_cals:
                # the files that calibrated alone measure one file's width directly
                pool_state["pool"].run_window = (float(np.median([c[0] for c in pool_cals.values()])),
                                                 float(np.median([c[1] for c in pool_cals.values()])),
                                                 len(pool_cals))
            log(f"[calpool] {'' if pool_state['pool'].cal is not None else 'WARNING: '}{len(need)} file(s) "
                f"uncalibrated on their own core: {pool_state['pool'].describe()}")
        elif pool_state["pool"].cal is None:
            log(f"[calpool] WARNING: {len(need)} more file(s) uncalibrated on their own core; the batch's "
                f"pool is not used: {pool_state['pool'].reason}")
        pool = pool_state["pool"]
        if pool.cal is None:
            # neither the files' own cores nor the batch's pool: the calibration
            # file, when one was given and the batch reads it (calfile.choose)
            pool = _file_pool({r["sid"]: r["ledger"] for r in need})
            if pool is None:
                return
        for r in need:
            res_p = (_CP.apply_pool(r["ledger"], pool, r["pool_inputs"], audit=r["plaus"],
                                    log=lambda m, _s=r["sid"]: log(m.replace("[calpool]  ", f"[calpool]   {_s}:", 1)))
                     if r.get("pool_inputs") is not None else {})
            if not res_p:
                log(f"[calpool]   {r['sid']}: no pooled re-tier (its run kept no tier-time ledger)")
                continue
            st_ = r["stats"]
            # the window the file was lent: the lent width about its own centre
            st_["degeneracy_cal"] = {"mu": res_p["cal"]["mu"], "sigma": res_p["cal"]["sigma"]}
            st_["tier_calibration"] = pool.source
            st_["tier_pool"] = {"centre": res_p["cal"]["centre"], "width": res_p["cal"]["width"],
                                "retiered": res_p["tiers"]["retiered"], "demoted": res_p["tiers"]["demoted"],
                                "kept": res_p["tiers"]["kept"], "below": res_p["below"],
                                "o_monster": res_p["o_monster"],
                                "degenerate": res_p["degeneracy"]["degenerate"]}
            st_["by_tier"] = _L.stats(r["ledger"]).get("by_tier", st_.get("by_tier"))
            if st_.get("nox_skeleton_gate") is not None:
                # the skeleton cap as the pooled tier stage left it (taken where the
                # run takes it: before later stages rewrote rows)
                st_["nox_skeleton_gate"] = res_p["nox_skeleton_gate"]
            (pool_state if pool is pool_state["pool"] else file_state)["files"][r["sid"]] = st_["tier_pool"]
            if res_p.get("isotope_guard") is not None:
                # the per-file isotope guard ran on the pooled / lent re-level (calpool.apply_pool step 5)
                st_["isotope_guard"] = res_p["isotope_guard"]

    def _assign_files(ids: list, stage: str, n_jobs: int, *, fold: bool = True):
        """Assign `ids` -- the TAIL of `sample_ids`, which already holds them, so
        the (i/N) progress lines count on through the run whichever stage is on --
        serially or across a process pool, and fold each into the accumulators
        in id order (`_apply`). The cover stage and the residual stage share it.
        The evidence top-up's re-runs (`fold=False`, ids already assigned) get the stage's
        results back unfolded (after the pooled calibration); their (i/N) lines repeat the last
        counts (the samples bar stays full)."""
        offset = len(sample_ids) - len(ids)
        # C46: the batch's typical detection edge (the median of its files' own),
        # the footing of the tier pass's counting-detector floor. Set once, from
        # the first stage's files (the cover; on a trace-first run the residual
        # picks, the only per-file stage it runs); every per-file cfg copy below
        # carries it. The trace sample itself (averaged traces, no scoring
        # snapshot, no class) never sees the floor: its heights sit on another
        # footing (PassConfig.audit_floor_cps).
        if getattr(cfg, "noise_edge_batch_cps", None) is None:
            cfg.noise_edge_batch_cps = batch_noise_edge(client, ids, log=log)
            log(f"[assign_batch] batch detection edge (median of {len(ids)} files' own): "
                f"{cfg.noise_edge_batch_cps if cfg.noise_edge_batch_cps is None else round(cfg.noise_edge_batch_cps, 4)} cps")
        runs: list = []      # the stage's results, folded (_apply) after the pooled calibration
        all_ids, ids = list(ids), [s_ for s_ in ids if s_ not in virtual_tables]
        n_jobs = min(n_jobs, max(len(ids), 1))
        if not ids:
            pass
        elif n_jobs <= 1:
            for i, sid in enumerate(ids, offset + 1):
                log(f"[assign_batch] ({i}/{len(sample_ids)}) assigning {sid} ...")
                # Per-file cfg COPY -- the same isolation the worker pool gets in
                # _assign_one. A.run mutates the cfg it is handed (noise edge,
                # mechanism ids, and the fitted cal_mu/cal_sigma), and `calibrate`
                # LEAVES A PREVIOUS FIT IN PLACE when this file's backbone is
                # smaller than cal_min_n -- so one shared object would gate file
                # N+1's mass z-scores on file N's calibration.
                def _attempt(sid=sid):
                    # built afresh on every attempt: a failed attempt may have mutated its cfg copy
                    kw = dict(assign_kw, cfg=copy.deepcopy(cfg))
                    if sid in target_spans:
                        kw["target_windows"] = target_spans[sid]      # a targeted run (targeted.py)
                    return A.run(sid, context=context, log=log, reflists_active=reflists_active,
                                 keep_pool_inputs=_keep_pool_inputs(), **kw)
                _t0 = time.time()
                res = _NW.run_file_with_one_retry(_attempt, sid, log=log,
                                                  reset=IO.sample_state_restorer(sid))
                runs.append({"sid": sid, "ledger": res["ledger"], "plaus": res.get("plausibility_audit") or [],
                             "stats": dict(res.get("stats", {})), "scoring": res.get("pattern_scoring"),
                             "pool_inputs": res.pop("pool_inputs", None), "wall_s": round(time.time() - _t0, 1),
                             "search_windows": res.get("search_windows")})
                del res
                _release_heap()     # the file's freed working set back to the system (no object changes)
                # same line the parallel branch logs per completed future: it is what
                # advances a progress reader's samples bar (peaky/progress.py)
                log(f"[assign_batch] ({i}/{len(sample_ids)}) done {sid}")
        else:
            # Write the batch TS to disk once so workers load it from the parquet
            # rather than re-pickling the full-batch DataFrame into every process.
            base_kw = {k: v for k, v in assign_kw.items() if k != "ts_peaks"}
            ts_path = None
            _ts = assign_kw.get("ts_peaks")
            if _ts is not None:
                ts_path = os.path.join(pfdir, "_batch_ts.parquet")
                if not ts_path_written:
                    _ts.to_parquet(ts_path)
                    ts_path_written.append(ts_path)
            # Bound total match_compounds concurrency at the flaky server: each worker
            # runs PEAKY_MATCH_WORKERS threads, so keep n_jobs * that modest (~12).
            os.environ.setdefault("PEAKY_MATCH_WORKERS", str(max(2, 12 // n_jobs)))
            import multiprocessing as _mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            log(f"[assign_batch] parallel: {n_jobs} worker processes "
                f"(match-workers/proc={os.environ['PEAKY_MATCH_WORKERS']}) "
                f"over {len(sample_ids)} samples")
            results: dict = {}
            with ProcessPoolExecutor(
                    max_workers=n_jobs, mp_context=_mp.get_context("spawn"),
                    initializer=_worker_init,
                    initargs=(context, reflists_active, base_kw, ts_path,
                              P.registry_extras(), axis_args, batch_snr_args, _HC.state())) as ex:
                keep = _keep_pool_inputs()
                futs = {ex.submit(_assign_one, sid, keep, target_spans.get(sid)): sid for sid in ids}
                for done, fut in enumerate(as_completed(futs), offset + 1):
                    out = fut.result()
                    results[out["sid"]] = out
                    log(f"[assign_batch] ({done}/{len(sample_ids)}) done {out['sid']}")
            # Reduce STRICTLY in sample_ids order (not completion order) so align()'s
            # input is fixed and the merged output is byte-identical to a serial run.
            for sid in ids:
                out = results[sid]
                for ln in out["log"]:              # replay worker logs, grouped per sid
                    log(ln)
                runs.append({"sid": sid, "ledger": out["ledger"], "plaus": out["plausibility_audit"],
                             "stats": out["stats"], "scoring": out.get("pattern_scoring"),
                             "pool_inputs": out.pop("pool_inputs", None), "wall_s": out.get("wall_s"),
                             "search_windows": out.get("search_windows")})
        # time slices (THE COVERAGE RULE): assigned here, serially, from their own peak table
        # (assign.run(peaks=): an offline sample, scored at the parent file's snapshot)
        for sid in [s_ for s_ in all_ids if s_ in virtual_tables]:
            vt = virtual_tables[sid]
            i = offset + 1 + all_ids.index(sid)
            log(f"[assign_batch] ({i}/{len(sample_ids)}) assigning {sid} (time slice of {vt['parent']}, "
                f"{len(vt['peaks'])} peaks) ...")
            def _attempt(sid=sid, vt=vt):
                kw = dict(assign_kw, cfg=copy.deepcopy(cfg))
                if sid in target_spans:
                    kw["target_windows"] = target_spans[sid]          # a targeted run (targeted.py)
                return A.run(sid, context=context, log=log, reflists_active=reflists_active,
                             keep_pool_inputs=_keep_pool_inputs(), peaks=vt["peaks"], scoring=vt["scoring"], **kw)
            _t0 = time.time()
            res = _NW.run_file_with_one_retry(_attempt, sid, log=log, reset=IO.sample_state_restorer(sid))
            runs.append({"sid": sid, "ledger": res["ledger"], "plaus": res.get("plausibility_audit") or [],
                         "stats": dict(res.get("stats", {})), "scoring": res.get("pattern_scoring"),
                         "pool_inputs": res.pop("pool_inputs", None), "wall_s": round(time.time() - _t0, 1),
                         "search_windows": res.get("search_windows")})
            log(f"[assign_batch] ({i}/{len(sample_ids)}) done {sid}")
        runs.sort(key=lambda r: all_ids.index(r["sid"]))
        # the batch-pooled tier calibration for the files that could not calibrate
        # alone (calpool), then the fold, in sample_ids order either path
        _pool_tiers(runs, record=fold)
        if not fold:
            return runs
        for r in runs:
            # what each file searched (align's `searched`: None = the whole file) and its wall time --
            # a targeted run's wall leaves its stats (wall-clock, kept apart from the reproducible record)
            searched_windows[r["sid"]] = _TGT.scope_intervals(r["ledger"], fallback=r.get("search_windows"))
            pick_wall[r["sid"]] = r.get("wall_s")
            if isinstance((r["stats"] or {}).get("targeted"), dict):
                r["stats"]["targeted"] = {k: v for k, v in r["stats"]["targeted"].items() if k != "wall_s"}
            _apply(r["sid"], r["ledger"], r["plaus"], r["stats"], stage, r["scoring"])

    if trace_sample is not None:
        from peaky.batch import tracefirst as TFT
        _said = []

        def _trace_attempt():
            kw = dict(assign_kw, cfg=copy.deepcopy(cfg), occurrence=trace_sample.occurrence)
            kw["cfg"].trace_sample = True      # batch-mean heights: no same-spectrum stages
            TFT.engine_settings(kw["cfg"], trace_sample, log=log if not _said else (lambda *a: None))
            if not _said:
                log(f"[assign_batch] (1/1) assigning {trace_sample.sample_id} (offline, "
                    f"{len(trace_sample.peaks)} trace peaks) ...")
                _said.append(True)
            return A.run(trace_sample.sample_id, context=context, log=log,
                         reflists_active=reflists_active, peaks=trace_sample.peaks, **kw)
        res = _NW.run_file_with_one_retry(_trace_attempt, trace_sample.sample_id, log=log,
                                          reset=IO.sample_state_restorer(trace_sample.sample_id))
        # The vote class is read off the ledger the engine returned, BEFORE the
        # trace columns are merged on: the trace table carries its own
        # `resolvability` / `sep_hwhm`, so after the merge the ledger's columns
        # are suffixed (_x / _y) and a class read there sees no resolvability --
        # a blended exact-mass reading would count as "formula confirmed" (the
        # per-file stage before 0.10.0 read the unmerged ledger: unconfirmed).
        own = res["ledger"]
        own = own.assign(**{_OWN_VOTE_CLASS: _vote_class(own, res.get("stats"))})
        led = own.merge(
            trace_sample.traces[[c for c in TFT.TRACE_COLS if c in trace_sample.traces.columns]],
            on="peak_id", how="left")
        trace_sample.traces.to_csv(os.path.join(TAB, "traces.csv"), index=False)
        _apply(trace_sample.sample_id, led, res.get("plausibility_audit") or [],
               dict(res.get("stats", {})), STAGE_COVER, res.get("pattern_scoring"))
        log(f"[assign_batch] (1/1) done {trace_sample.sample_id}")
    else:
        _t_cover = time.time()
        _assign_files(list(sample_ids), STAGE_COVER, n_jobs)
        if sample_ids:
            # the measured wall per spectrum per job: what THE COVERAGE RULE's estimate costs extra spectra at
            s_per_spectrum_job = _s_per_spectrum_job(time.time() - _t_cover, n_jobs, len(sample_ids))
        if n_episode_files and isinstance(selection.get("episodes"), dict):
            # information only (no gate): the share of the cover pool's wall the
            # episode files took, the files being alike on average
            _w = time.time() - _t_cover
            selection["episodes"]["est_extra_wall_s"] = round(_w * n_episode_files / max(len(sample_ids), 1), 1)
            selection["episodes"]["assign_wall_s"] = round(_w, 1)

    from peaky.chem import reagents as _RG
    from peaky.assignment import plausibility as PL
    from peaky.batch import timeseries as _TS
    from peaky.batch import reagent_water as _RW
    from peaky.batch import source_ions as _SI
    _rgk = _RG.reagent_for_adducts(list(prof.adducts or []))

    scale = None   # the batch's traces.MassScale, measured at the first merge
    rwater = None  # the reagent-water ladder (batch.reagent_water), measured at the first merge
    srcions = None  # the source ions + reagent rows' isotope lines (batch.source_ions), with it

    # the formulas a curated list stands behind (the pass-0 registry for the
    # batch's polarity / context and the active reference lists): one exempt set
    # for both merged-ledger removal gates, the isotopologue gate and the
    # element-signature removal (passes.curated_formulas)
    curated = _batch_curated(context, reflists_active, cfg)
    # the vote's TOF class rules (align: a replicated heavy line, the reagent
    # halogen's line pooled) -- the batch's resolved class, as every batch check
    _vote_tof, _vote_halogen = _vote_class_rules(rp, cfg.instrument_class, prof.adducts)

    def _merge() -> dict:
        """align() over EVERY per-file ledger so far, then the merged-level
        guards and re-reads, the trace reconciliation and the whole-batch stamp
        -- returned as one record (merged, jitter, merge_gates, trace_info,
        stamp_tol, ts_annot), nothing written. Runs once per stage: the cover's
        record is what the residual universe is read from, and the last call
        (cover + residual files, ONE align) is what the run writes.

        The batch's mass scale (traces.MassScale) is measured ONCE, at the first
        call, from the time series at the traces the per-file anchors label
        (offset-corrected, walked onto their trace, one centre per trace): its
        `merge_ppm` is the gap that still means one ion here, in the known-species
        lock and in the trace-label collapse, its `stamp_ppm` the stamping
        half-window. Both are the binning tolerance when nothing was measured (no
        time series), so that path is the flat-window run exactly; on an Orbitrap
        (0.2-0.3 ppm scatter) both sit on the tolerance floor and nothing moves
        either; a TOF (3-4 ppm) merges at up to 2x the tolerance."""
        nonlocal scale, rwater, srcions
        # the vote-drop recorder (unidentified.DropLog): the merged rows the gates below
        # remove after the vote -- this call's own record, returned with it (the last call is the run's)
        drop_log = _UN.DropLog()
        if scale is None:
            seeds = [pd.to_numeric(df["mz"], errors="coerce").to_numpy(dtype=float)
                     * (1.0 - float(offsets.get(sid, 0.0) or 0.0) / 1e6)
                     for sid, df in per_file.items() if df is not None and len(df)]
            seeds = np.concatenate(seeds) if seeds else np.empty(0)
            scale = (TR.measure_mass_scale(_idx, seeds, tol_ppm=tol_ppm) if _idx is not None
                     else TR.MassScale(tol_ppm=float(tol_ppm), n_seeds=int(len(seeds))))
            log(f"[scale] {scale.describe()}")
        merged, jitter = align(per_file, tol_ppm=scale.merge_ppm, offsets=offsets,
                               stages=stages if residual else None, resolution=rp_sel,
                               searched=searched_windows if any(w is not None for w in searched_windows.values())
                               else None,
                               tof=_vote_tof, halogen=_vote_halogen)
        # A persistent ion's cluster with a plume solvent (episode_evidence.read_solvent_clusters;
        # only in a batch with episode files): a merged row at a persistent Assigned ion + the
        # solvent's neutral mass, confined to the spectra where the solvent's own ion is bright, is
        # read as that ion's cluster -- before the reagent-cluster strip, which spares it
        sc_table, sc_summary = _EE.empty_clusters(), None
        if "episode" in merged.columns:
            sc_table, sc_summary = _EE.read_solvent_clusters(merged, ts_peaks, adducts=list(prof.adducts or []),
                                                             log=log)
        # Merge guard: drop reagent-cluster ions a per-file pass mislabelled as analyte
        # (urea [R_n+H]+/[R_n+NH4]+ read as CHNO/CH4N2O on the [M+NH4]+/urea channel) --
        # they otherwise dominate the 'assigned' signal. Belt-and-braces with the
        # per-file reagent lock/reclaim (older per-file ledgers predate that fix).
        if _rgk:
            _m_before = merged
            _sc = _EE.cluster_rows(merged)
            if _sc.any():
                _kept, _rgstrip = _RG.strip_reagent_cluster_rows(merged[~_sc].reset_index(drop=True), _rgk,
                                                                 log=log)
                merged = (pd.concat([_kept, merged[_sc]], ignore_index=True)
                          .sort_values("mz", kind="mergesort").reset_index(drop=True))
            else:
                merged, _rgstrip = _RG.strip_reagent_cluster_rows(merged, _rgk, log=log)
            drop_log.note(_m_before, merged, "reagent-cluster strip")
        # The reagent-water ladder (C15, batch/reagent_water.py): the rungs
        # core.(H2O)n of the profile's water cores that this batch's own time series
        # shows -- core and lower rungs present in half an acquisition segment's
        # spectra, the rung 3x above its decoy offsets. A merged analyte row on a
        # passing rung is the water cluster and leaves the merged ledger (listed in
        # tables/reagent_water.csv); the rung joins the stamp as a reagent row below.
        if rwater is None:
            # the rung test follows the width model: decoys at fixed Da offsets on an
            # Orbitrap, scaled to the line width (gaps allowed, M+1 carbon test) on a TOF
            # a batch carrying the nitrate reagent over (cfg.carried_channels) measures the carried reagent's
            # water ladder too, and its dimer core as a reagent row (batch.source_ions.CARRIED_WATER_CORES)
            _carried = "[M+NO3]-" in tuple(getattr(cfg, "carried_channels", ()) or ())
            _wprof = prof
            if _carried:
                import types as _types
                _wprof = _types.SimpleNamespace(
                    polarity=getattr(prof, "polarity", "-"),
                    water_cores=tuple(dict.fromkeys(tuple(getattr(prof, "water_cores", ()) or ())
                                                    + _SI.CARRIED_WATER_CORES)))
            rwater = _RW.measure(ts_peaks, _wprof, tol_ppm=scale.stamp_ppm, log=log, resolution=rp)
            # the source ions the batch shows (O2-., CO3-., HCO3- ...; the carried nitrate's dimer) and the
            # isotope lines of every reagent row: stamp rows below, nothing removed from the merged ledger
            srcions = _SI.measure(ts_peaks, prof, tol_ppm=scale.stamp_ppm, resolution=rp, carried=_carried,
                                  reagent_rows=rwater["rungs"], log=log)
        # after the TOF test a row leaves only when a file carrying its winning reading
        # (jitter) lies in a segment where its rung passed (segment_of; None otherwise)
        _m_before = merged
        merged, rw_stripped = _RW.strip_rung_rows(merged, rwater["rungs"], tol_ppm=scale.stamp_ppm, log=log,
                                                  jitter=jitter, segment_of=rwater.get("segment_of"))
        drop_log.note(_m_before, merged, "reagent-water rung")
        # The merged row's tier_reason (from align: the vote's exemption, else NA)
        # also takes the batch-level gates' notes below (cleanup._note appends to
        # it): a re-read can leave the merged formula different from EVERY per-file
        # reading, and the row itself must say why.
        if "tier_reason" not in merged.columns:
            merged["tier_reason"] = pd.NA
        merge_gates: dict = {}
        if sc_summary is not None:
            merge_gates["solvent_clusters"] = sc_summary
        merge_gates["reagent_water"] = _RW.summary(rwater["rungs"], rw_stripped, n_cores=rwater["n_cores"],
                                                   tol_ppm=rwater["tol_ppm"],
                                                   segment_sizes=rwater["segment_sizes"],
                                                   rung_test=rwater.get("rung_test"))
        merge_gates["source_ions"] = srcions["summary"]
        # Known species, decided ONCE for the batch by the evidence every file
        # pooled (the pass-0 commits and the leads it left on refused claims):
        # what the vote's curated exemption used to do, by evidence instead of
        # by rank, and written on the row either way.
        merge_gates["known"] = _lock_known(merged, known_pool, cfg, tol_ppm=scale.merge_ppm, log=log)
        if prof.polarity == "+":
            from peaky.assignment import cleanup
            # Hydrocarbon on an N-cluster channel -> [M+H]+ of the N-heterocycle,
            # decided once here from the union of every file's [M+H]+ rows (the
            # per-file stage was deferred above; it runs there instead only when the
            # caller forced reagent_n_relabel=True, and then this pass stands down).
            if not assign_kw.get("reagent_n_relabel"):
                merge_gates["reagent_n"] = cleanup.relabel_reagent_n_adducts(merged, log=log)
            # Re-read uncorroborated [M+NH4]+ adducts as [M+H]+ of the +NH3 amine
            # (mass/isotope-identical; simpler in an N-rich source). Done at the
            # MERGED level where cross-channel corroboration is complete.
            merge_gates["amine"] = cleanup.prefer_amine_over_ammonium(
                merged, ts_peaks=ts_peaks, r_min=amine_r_min,
                protected=protected_neutrals, nh4_main=(prof.detect_adduct == "[M+NH4]+"), log=log)
            # urea adducts of hydrocarbons / N-rich neutrals: the same ion as a protonated N-richer
            # compound -- a note on the split, the tier kept
            merge_gates["urea"] = cleanup.note_implausible_urea_adducts(merged, log=log)
        # Sidelobe-contaminated CHANNELS: an assigned ion whose m/z lands on the ringing
        # sidelobe of a saturating neighbour keeps its formula (the neutral is usually
        # corroborated on another channel) but its HEIGHT is the neighbour's, not the
        # analyte's. Only the time series separates that from a real ion that merely sits
        # near a bright peak, so it is decided HERE, not in per-file cleanup.
        # Called unconditionally so the merged-ledger SCHEMA is stable: without a TS it
        # no-ops and the two columns are still present (all False / NaN).
        _TS.flag_sidelobe_channels(merged, ts_peaks, log=log)
        # Trace-level reconciliation (timeseries.recentre_ledger / collapse_trace_labels):
        # re-centre every merged anchor on its own trace, collapse the rows that
        # converge on one trace, and size the stamping window to the batch's own
        # per-ion scatter. Columns are added on the merged ledger (mz_anchor, mz_trace,
        # trace_offset_ppm, trace_cov_anchor, trace_cov, trace_moved, trace_guarded,
        # trace_id, trace_role); the stamp below reads them. No-op without a TS.
        trace_info: dict = {}
        stamp_tol = scale.stamp_ppm     # = tol_ppm when nothing was measured
        tracks = None
        if _idx is not None and len(merged):
            # the trace question (membership, re-centring) stays at the binning
            # tolerance -- the index's own rule, with its mDa floor; the one-ion
            # question (which rows compete for one trace) is the merge window
            trace_info = _TS.recentre_ledger(merged, index=_idx, tol_ppm=tol_ppm,
                                             rolling=rolling_centre, times_by_code=_hours,
                                             log=log)
            tracks = trace_info.pop("tracks", None)
            trace_info.update(_TS.collapse_trace_labels(merged, tol_ppm=scale.merge_ppm, log=log,
                                                         label_order=trace_label_order))
            trace_info.update(stamp_tol_ppm=float(stamp_tol),
                              sigma_ppm=round(float(scale.sigma_ppm), 3) if scale.measured else None)
            log(f"[traces] stamping window +-{stamp_tol:g} ppm from the batch's mass scale "
                f"(scatter {scale.sigma_ppm:.3f} ppm; merge window {scale.merge_ppm:g}, "
                f"binning tolerance {tol_ppm:g})" if scale.measured else
                f"[traces] stamping window +-{stamp_tol:g} ppm = the binning tolerance "
                f"(mass scatter not measured)")
            if rolling_centre:
                # the per-TRACE window: each row's own post-centring residual,
                # the batch window where a row has none
                merged["stamp_tol_ppm"] = _TS.stamp_tolerances(merged, tol_ppm=tol_ppm,
                                                                fallback=stamp_tol, floor=stamp_tol)
                _pt = merged["stamp_tol_ppm"]
                trace_info["stamp_tol_per_trace"] = {
                    "median_ppm": float(_pt.median()), "min_ppm": float(_pt.min()),
                    "max_ppm": float(_pt.max()),
                    "n_wider_than_batch": int((_pt > stamp_tol + 1e-9).sum()),
                    "n_tighter_than_batch": int((_pt < stamp_tol - 1e-9).sum())}
                log(f"[traces] per-trace stamping windows: median "
                    f"{trace_info['stamp_tol_per_trace']['median_ppm']:.2f} ppm "
                    f"({trace_info['stamp_tol_per_trace']['min_ppm']:.2f}-"
                    f"{trace_info['stamp_tol_per_trace']['max_ppm']:.2f}); "
                    f"{len(tracks or {})} rows stamp along a rolling track")
        if trace_label_order != "vote":
            # only the 'vote' trace-label order reads the winner's vote keys: the default ledger stays as it was
            merged = merged.drop(columns=[c for c in _TS.VOTE_ORDER_COLUMNS
                                          if c.startswith("win_") and c in merged.columns])
        # The isotopologue rows (iso_checks.satellite_rows; Orbitrap-class batches
        # with peak areas): a merged row whose line is another merged ion's (or a
        # reagent ion's) isotopologue at the expected area ratio across the batch
        # leaves the merged ledger HERE -- after the trace reconciliation (it reads
        # mz_trace) and before the stamp, so the line is stamped as the parent's
        # satellite and the residual stage does not target it. Stateless: the
        # second merge (cover + residual) re-strips a row a residual file re-adds.
        iso_rows = _IC._sat_empty()
        # P (the pool isotopologue gate): with the pool's area store the gate reads a frame of the
        # series around its reads (stored areas, the lean reader) -- only when the store is aligned
        # with the series. When it strips, every stamp a selection stage reads is of the PRE-strip
        # ledger (`_m_sel`, with the low-file hold applied as the run without the gate applies it), so
        # P changes no selection; one post-strip stamp follows the last selection stage
        _m_sel = None
        if isotopologue_rows:
            _rg = None
            if identified_aux:
                _ia = pd.concat(identified_aux, ignore_index=True)
                _rg = _ia[_ia["role"].astype(str) == "reagent"] if "role" in _ia.columns else None
            _m_before = merged
            _gts, _gsids = ts_peaks, None
            if gate_area is not None:
                _gts, _gsids = _pool_gate_frame(merged, _rg)
            if gate_area is not None and _gts is None:
                merge_gates["isotopologue"] = {"ran": False, "n_stripped": 0, "n_mixed": 0, "n_exempt": 0,
                                               "skipped": _IC.POOL_STORE_NOT_ALIGNED}
                log(f"[isotopologue] skipped: {_IC.POOL_STORE_NOT_ALIGNED}")
            else:
                merged, iso_rows, merge_gates["isotopologue"] = _IC.satellite_rows(
                    merged, _gts, resolution=rp, mass_scale=scale, klass=cfg.instrument_class, prof=prof,
                    reagents=_rg, per_file=level_frames, exempt=curated, lean=gate_area is not None,
                    sids=_gsids, log=log)
                if gate_area is not None:
                    merge_gates["isotopologue"]["area_source"] = "pool area store"
                    if merge_gates["isotopologue"].get("n_stripped"):
                        _m_sel = _m_before.copy()
            _gts = _gsids = None
            drop_log.note(_m_before, merged, "isotopologue strip")
        else:
            merge_gates["isotopologue"] = {"ran": False, "n_stripped": 0, "n_mixed": 0, "n_exempt": 0,
                                           "skipped": "--no-isotopologue-gate"}
        # A reading Assigned in no more than two files, on a brighter Assigned row's
        # isotopologue line in each of them and with no 13C line of its own, is held at
        # Candidate; beside a tracking satellite partner (Orbitrap-class: within +-4 mDa,
        # 10x brighter) it is only noted (batch/sideband.py; tables/sideband_holds.csv)
        _sig = {str(st_.get("sample_id")): (st_.get("degeneracy_cal") or {}).get("sigma")
                for st_ in per_stats if isinstance(st_.get("degeneracy_cal"), dict)}
        sb_rows, merge_gates["sideband"] = _SB.hold_low_file_promotions(
            merged, merge_ledgers, ts_peaks, tol_ppm=scale.merge_ppm, sigma_ppm=_sig,
            orbitrap=(cfg.instrument_class == "orbitrap"), log=log)
        if _m_sel is not None:
            # the selection's view: the pre-strip ledger held as the run without the gate holds it (the
            # hold reads each row on its own; its records are the post-strip call's above)
            _SB.hold_low_file_promotions(_m_sel, merge_ledgers, ts_peaks, tol_ppm=scale.merge_ppm, sigma_ppm=_sig,
                                         orbitrap=(cfg.instrument_class == "orbitrap"), log=lambda *a, **k: None)
        out = {"merged": merged, "jitter": jitter, "merge_gates": merge_gates,
               "trace_info": trace_info, "stamp_tol": stamp_tol, "ts_annot": None,
               "predicted_rows": {}, "predicted_tracks": None,
               "reagent_water": _RW.table(rwater["rungs"], rw_stripped),
               "source_ions": srcions["found"],
               "isotopologue": iso_rows, "sideband": sb_rows, "drop_log": drop_log,
               "solvent_clusters": sc_table}
        # Stamp the batch time-series peaks with their assigned formula/channel.
        # Downstream time-series analysis then has neutral_formula / adduct / tier /
        # ion_mz per peak, not just m/z. No-op when ts_peaks is unavailable.
        if ts_peaks is not None:
            # union stamping frame: merged analytes + every identified NON-analyte
            # ion (reagent ladder / isotope satellites / ringing artifacts) from the
            # per-file ledgers -- so `ion_formula` marks every KNOWN ion, analyte or
            # not, and only true unknowns stay blank (in an iodide spectrum the 10
            # reagent tracks alone are ~77% of total signal).
            _aux = (pd.concat(identified_aux, ignore_index=True)
                    if identified_aux else None)
            # ... plus the batch's passing reagent-water rungs (reagent rows)
            _rw_rows = _RW.stamp_rows(rwater["rungs"])
            # ... and the source ions / reagent isotope lines (batch.source_ions)
            _si_rows = _SI.stamp_rows(srcions["found"])
            if len(_si_rows):
                _rw_rows = _si_rows if not len(_rw_rows) else pd.concat([_rw_rows, _si_rows], ignore_index=True)
            if len(_rw_rows):
                _aux = _rw_rows if _aux is None else pd.concat([_aux, _rw_rows], ignore_index=True)
            # ... plus the PREDICTED diagnostic isotope satellites (13C / 81Br /
            # 37Cl / 15N / 34S / 29Si / 30Si / 18O) of every merged M0 with a known
            # ion formula that no per-file ledger claimed -- the faint 15N / 18O
            # lines sit below the picker's edge in most files, so they were
            # missing from the stamp even with the parent Assigned everywhere, and
            # surfaced as unexplained tracks wherever a plume lifted them. Observed
            # rows beat predicted ones, an M0 always beats a predicted line on its
            # track, and annotate_peaks stamps a predicted line only where the
            # parent's same-sample height licenses it (the per-file passes'
            # 0.3-3.5 window) and only on lines that pass coherently across the
            # batch. The per-file ledgers and their coverage figures are untouched.
            # A track explained this way carries an ion_formula, so the residual
            # stage (which reads the cover's stamp) no longer targets it.
            out.update(_stamp_series(_m_sel if _m_sel is not None else merged, _aux, stamp_tol, tracks))
            # kept so the re-stamp after the batch checks (a merged-row removal, a
            # per-file rewrite; below) can stamp with the same inputs: the rungs
            # apart, so the per-file rows can be re-read from rewritten ledgers
            out["stamp_inputs"] = (_aux, tracks, _rw_rows)
        if _m_sel is not None:
            out["merged_pre_gate"] = _m_sel       # what the top-up planner reads (stamp rule)
        return out

    _gate_al = {"id": None, "ok": False}     # P: the store's alignment with the series, checked once per frame

    def _pool_gate_frame(m, rg) -> tuple:
        """(gate frame, the series' spectra) for the pool's isotopologue gate, or (None, None) when the
        area store is not aligned with the series (length or fingerprint)."""
        if _gate_al["id"] != id(ts_peaks):
            _gate_al.update(id=id(ts_peaks), ok=bool(gate_area.aligned(ts_peaks)))
        if not _gate_al["ok"]:
            return None, None
        return _IC.gate_frame(ts_peaks, gate_area, _IC.gate_read_targets(m, rg), _IC.gate_window_ppm(scale))

    _r3_guard = {"on": False}   # non-analyte rules: the off-track guard, only on the stamps AFTER the residual stage
    # P's post-strip stamps (after the last selection stage): the lines the pool gate stripped, each an
    # observed iso_child of its parent (iso_checks.stripped_aux_rows of the current isotopologue table)
    _post_strip = {"on": False, "table": None}

    def _stamp_series(merged, aux, stamp_tol, tracks) -> dict:
        """The whole-batch stamp of `merged` (+ the identified non-analyte rows
        `aux`): {ts_annot, predicted_rows, predicted_tracks}."""
        _stamp = _TS.stamping_frame(merged, aux, tol_ppm=stamp_tol,
                                    stripped=(_IC.stripped_aux_rows(_post_strip["table"]) if _post_strip["on"]
                                              else None))
        _stats: dict = {}
        # non-analyte rules: the off-track guard on an Orbitrap-class batch (timeseries._consensus_offsets),
        # switched on at '# ---- write the run' so the stamp residual selection reads is untouched
        _ot = ({"resolution": rp, "sigma_ppm": getattr(scale, "sigma_ppm", None)}
               if _r3_guard["on"] and rp is not None and _IC.batch_class(rp, cfg.instrument_class) == "orbitrap"
               else None)
        if _ot is not None and tracks:
            log("[r3] WARNING the off-track stamp guard is OFF for this batch: --rolling-centre stamps along "
                "rolling tracks, which the guard does not judge")
        ts = _TS.annotate_peaks(ts_peaks, _stamp, tol_ppm=stamp_tol, stats=_stats, tracks=tracks, offtrack=_ot)
        return {"ts_annot": ts, "predicted_rows": dict(_stamp.attrs.get("predicted_satellites") or {}),
                "predicted_tracks": _stats.get("predicted_tracks"), "offtrack": _stats.get("offtrack"),
                "offtrack_state": ("off: rolling tracks" if (_ot is not None and tracks) else
                                   "on" if _ot is not None else "off")}

    res_m = _merge()

    # ---- the residual stage (module note) ---------------------------------------
    residual_meta: dict = {}
    rsel = None
    rule_rec, rule_line = None, None    # THE COVERAGE RULE's record and its log line (`_record_rule`)

    def _record_rule() -> tuple:
        """THE COVERAGE RULE's record (sampling module note): batch_summary['selection']['rule'],
        tables/rule_not_held.csv and tables/rule_units.csv, from the selection alone (the stages'
        ids, the residual stage's universe and picks, the targets, the cover's measured wall).
        Returns (the record, its log line); the caller files the record and logs the line where
        the run always did, so a record taken before the residual files run reads the same."""
        _stages = dict(stage_ids)
        if residual and rsel is not None:
            _stages["residual"] = rsel["sample_item_id"].tolist()
        _caps = {k: v for k, v in (("episodes", {"k_max": (selection.get("episodes") or {}).get("k_max"),
                                                 "stop_reason": (selection.get("episodes") or {}).get("stop_reason")}
                                    if "episodes" in selection else None),
                                   ("residual", {"k_max": residual_meta.get("k_max"),
                                                 "stop_reason": residual_meta.get("stop_reason")}
                                    if residual_meta else None)) if v is not None}
        rec, tab = SS.coverage_rule_record(rule, _stages, residual_bins=rule_bins, residual_sel=rsel,
                                           residual_reason=rule_reason, caps=_caps,
                                           s_per_spectrum_job=s_per_spectrum_job, n_jobs=n_jobs,
                                           slices_incomplete=slices_incomplete)
        if selection.get("method") == "trace-first":
            rec["note"] = ("trace-first: the trace sample is no spectrum, so it holds nothing here; the "
                           "residual stage keeps its former cap (outside the plan)")
        tab.to_csv(os.path.join(TAB, "rule_not_held.csv"), index=False)
        # the whole universe with its holders (sampling.rule_units_table; the unassigned record's join key)
        SS.rule_units_table(rule, _stages, tab, peaks=rule_src, target_spans=target_spans, resolution=rp_sel,
                            trace_first=selection.get("method") == "trace-first").to_csv(
            os.path.join(TAB, "rule_units.csv"), index=False)
        return rec, SS.describe_rule(rec)

    n_cover = len(sample_ids)
    # THE COVERAGE RULE's universe was built before the files were assigned (`rule`: the file
    # averages and, when read, the slices; held = bright AND admissible in one row)
    rule_bins, rule_reason = None, None
    if residual:
        log("[phase] residual")
        if ts_peaks is None:
            residual_meta = {"n_bins_residual": 0, "k": 0, "coverage_of_residual": 0.0,
                             "stop_reason": SS.STOP_EMPTY, "sample_ids": [],
                             "skipped": "no batch time series to read the residual from"}
            rule_reason = SS.REASON_NO_SERIES
            log("[residual] skipped: no batch time series to read the residual from")
        else:
            _annot = res_m["ts_annot"]
            stamped = _annot["ion_formula"].notna().to_numpy() if _annot is not None else None
            _annot = None       # the cover's stamp is read here only: not held to the end of the run
            if stamped is not None and len(rule_src) > len(stamped):
                # the slices' rows carry no stamp of their own: a unit is explained by its file rows'
                stamped = np.r_[stamped, np.zeros(len(rule_src) - len(stamped), dtype=bool)]
            # THE FLOOR is the rule's: S/N >= bright_sn somewhere (sampling.brightness). An absolute
            # --residual-min-cps, and an absolute admission gate (cfg.height_cutoff_cps), are floors on
            # a target's maximum as well; the run's gate multiple is applied per file below.
            gate_x = float(_cfg.height_cutoff_x_edge_resolved)
            gate_cps = _cfg.height_cutoff_cps
            min_cps = None if residual_min_cps is None else float(residual_min_cps)
            floor_src = f"S/N >= {float(bright_sn):g} somewhere (the coverage rule)"
            if min_cps is not None:
                floor_src += f"; an absolute floor of {min_cps:g} cps (residual_min_cps)"
            if gate_cps is not None:
                min_cps = max(float(gate_cps), min_cps if min_cps is not None else 0.0)
                floor_src += f"; the absolute admission gate of {float(gate_cps):g} cps"
            k_cap = _residual_cap(residual_k_max, trace_first=trace_sample is not None)
            if k_cap is not None and residual_k_max is None:
                log(f"[residual] trace-first: the residual stage keeps its former cap of {k_cap} files")
            bins = SS.residual_universe(rule_src, assigned=sample_ids, stamped=stamped, rule=rule,
                                        min_cps=min_cps, tol_ppm=tol_ppm, resolution=rp_sel)
            rule_bins = bins
            umeta = dict(bins.attrs.get("residual", {}))
            if {"mz_lo", "mz_hi"} <= set(bins.columns):
                residual_scope[:] = [tuple(pd.to_numeric(bins[c], errors="coerce").to_numpy(dtype=float)
                                           for c in ("mz_lo", "mz_hi", "mz_lo_lim", "mz_hi_lim")
                                           if c in bins.columns)]
            # a sample counts for a target only through a row its OWN run admits (rule.admit:
            # admission.admit_labels -- height gate OR brightness OR persistence) that is bright and
            # tall in the same row. A slice cannot be assigned without the local scorer
            # (assign.run(peaks=)): such slices are never picked, and what only they hold is named
            # (REASON_SLICE_LOCAL)
            _excl = ({s_: SS.REASON_SLICE_LOCAL for s_ in pd.unique(slice_tab["sample_item_id"].astype(str))}
                     if slice_tab is not None and not IO._local_scoring_enabled() else None)
            if _excl:
                log(f"[residual] {len(_excl)} time slice(s) cannot be assigned without the local scorer "
                    "(PEAKY_LOCAL_SCORING=0): never picked; units bright only there are named "
                    f"{SS.REASON_SLICE_LOCAL!r}")
            rsel = SS.select_residual_cover(rule_src, bins, rule=rule, frac_of_max=residual_frac_of_max,
                                            k_max=k_cap, exclude=_excl, tol_ppm=tol_ppm, resolution=rp_sel)
            smeta = dict(rsel.attrs.get("selection", {}))
            log(f"[assign_batch] {SS.describe_residual(smeta, umeta)}")
            _warn = SS.residual_cap_warning(smeta)
            if _warn:
                log(f"[assign_batch] WARNING: {_warn}")
            residual_ids = rsel["sample_item_id"].tolist()
            residual_meta = {
                "unit": umeta.get("unit", SS.UNIT_BIN),
                "n_bins_residual": int(umeta.get("n_residual", 0)),
                "n_universe": int(umeta.get("n_universe", 0)),
                "n_held": int(umeta.get("n_held", 0)),
                "n_uncovered": int(umeta.get("n_uncovered", 0)),
                "n_present_only": int(umeta.get("n_present_only", 0)),
                "n_explained": int(umeta.get("n_explained", 0)),
                "n_below_floor": int(umeta.get("n_below_floor", 0)),
                "n_sidelobe": int(umeta.get("n_sidelobe", 0)),
                "n_suspect": int(umeta.get("n_suspect", 0)),
                "by_class": dict(umeta.get("by_class") or {}),
                "floor": {"min_sn": float(bright_sn), "min_cps": min_cps,
                          "edge_median_cps": umeta.get("edge_median_cps"),
                          "source": floor_src},
                "frac_of_max": float(residual_frac_of_max),
                "k": int(smeta.get("k", 0)), "k_max": k_cap,
                "coverage_of_residual": float(smeta.get("achieved_coverage", 0.0)),
                "stop_reason": smeta.get("stop_reason", SS.STOP_EMPTY),
                "next_gain": float(smeta.get("next_gain", 0.0)),
                "n_unassignable": int(smeta.get("n_unassignable", 0)),
                "n_blocked": int(smeta.get("n_blocked", 0)),
                "skipped_slices": ({k: v for k, v in sorted(_excl.items())} if _excl else {}),
                "n_left_by_cap": int(smeta.get("n_left_by_cap", 0)),
                "n_single_spectrum_only_picks": int(smeta.get("n_single_spectrum_only_picks", 0)),
                "sample_ids": residual_ids,
                "virtual_sample_ids": [s_ for s_ in residual_ids if slice_tab is not None
                                       and _is_slice(s_, slice_tab)],
            }
            # the targeted units, each with the pick that carries it (empty = none
            # did), then the confirmed sidelobes the stage dropped (tier 'sidelobe')
            cb = rsel.attrs.get("covered_by", {})
            rb = bins.copy()
            _key = "observable" if "observable" in rb.columns else "bin"   # covered_by's key
            rb["covered_by"] = [cb.get(int(b_), "") for b_ in rb[_key]] if len(rb) else []
            _sl = bins.attrs.get("sidelobes") or []
            if _sl:
                rb = pd.concat([rb, pd.DataFrame(_sl).assign(covered_by="")],
                               ignore_index=True)
            rb.to_csv(os.path.join(TAB, "residual_bins.csv"), index=False)
            if residual_ids:
                # the cover's stamp was last read by the selection above; the merge below re-stamps
                res_m["ts_annot"] = None
                if sel is not None:
                    # our own cover table gains the picks, numbered on from the cover
                    extra = rsel.copy()
                    extra["pick"] = np.arange(len(sel) + 1, len(sel) + 1 + len(extra))
                    _sel_table = pd.concat([sel, extra], ignore_index=True)
                    _sel_table.to_csv(os.path.join(TAB, "selected_samples.csv"), index=False)
                # each residual pick searches the units it newly holds (targeted.py; sampling.pick_targets)
                if targeting:
                    # ... and the targets the residual cover took it for (covered_by: where a target stands
                    # tall; an earlier pick may hold it dimmer)
                    _also: dict = {}
                    for _u, _s in (rsel.attrs.get("covered_by") or {}).items():
                        _also.setdefault(str(_s), []).append(int(_u))
                    for _sid, _t in SS.pick_targets(rule, residual_ids, before=list(sample_ids),
                                                    also=_also).items():
                        if len(_t):
                            target_spans[_sid] = _TGT._target_array(_t)   # spans + unit limits
                            target_units[_sid] = ("residual", int(len(_t)), 0)
                # a selected slice is assigned from its own peak table (_assign_files)
                for s_ in residual_meta["virtual_sample_ids"]:
                    virtual_tables[s_] = _slice_assignment(client, s_, slice_tab, rule_sn, len(rule_src) - len(slice_tab),
                                                           log)
                # THE COVERAGE RULE's record reads the selection only, final here: taken before the
                # residual files run, so the selection state (the rule, its table, its per-row arrays)
                # is not held through them, the second merge and the batch checks
                if rule is not None:
                    rule_rec, rule_line = _record_rule()
                rule = rule_src = rule_sn = rule_units = units_src = rule_admit = None
                bins = rule_bins = stamped = None
                _release_heap()
                log("[phase] assign")
                log(f"[assign_batch] residual stage: {len(residual_ids)} more file(s) "
                    + (f"({len(virtual_tables)} time slice(s)) " if virtual_tables else "")
                    + f"-> {pfdir}")
                sample_ids = list(sample_ids) + residual_ids
                _assign_files(residual_ids, STAGE_RESIDUAL, min(n_jobs, len(residual_ids)))
                if scope_counts:
                    residual_meta["trace_first_scope"] = {
                        "rows_kept": int(sum(k for k, _ in scope_counts.values())),
                        "rows_total": int(sum(t for _, t in scope_counts.values())),
                        "per_file": {sid: {"kept": k, "total": t} for sid, (k, t) in scope_counts.items()}}
                    log(f"[assign_batch] trace-first scope: residual files contribute "
                        f"{residual_meta['trace_first_scope']['rows_kept']} of "
                        f"{residual_meta['trace_first_scope']['rows_total']} M0 rows (on residual bins)")
                res_m["ts_annot"] = None  # the cover's stamp is not held while the next one is built
                res_m = _merge()          # ONE align over cover + residual files
    else:
        rule_reason = SS.REASON_RESIDUAL_OFF

    # ---- THE COVERAGE RULE's record (sampling module note) -------------------------
    # taken here unless the residual stage took it before its files ran; filed and logged here either way
    if rule is not None and rule_rec is None:
        rule_rec, rule_line = _record_rule()
    if rule_rec is not None:
        selection["rule"] = rule_rec
        log(f"[assign_batch] {rule_line}")
    def _topup_skip_reason():
        """Why the evidence top-up does not run here (None = it runs): the levels' own class
        resolution decides (an Orbitrap, or a TOF with a fitted axis -- and on a TOF only when asked)."""
        if trace_sample is not None:
            return "trace-first"
        if not residual:
            return "residual stage off"
        if res_m.get("ts_annot") is None:
            return "no stamped series"
        klass = EV.instrument(rp)[0]
        if klass is None:
            return "no width model (the levels do not assess the batch)"
        if klass == "tof":
            if not evidence_topup_tof:
                return "tof"
            from peaky.assignment.levels import context as _CXT
            if _CXT.tof_axis_of({"resolution": rp.as_dict(), "mass_axis": _levels_mass_axis(axis_info)}) is None:
                return "tof without a fitted axis (the levels do not assess the batch)"
        return None

    def _topup_rerun_fold(r, new_rows, info_out, k_round) -> set:
        """Fold one re-run file back (batch/topup.py, RE-RUNS): its old ledger with the re-run's
        new-target scope rows spliced in; the accumulators `_apply` filled are updated in place
        (the old rows' contributions stay; the taken rows' are added). Returns the taken peak ids."""
        from peaky.batch import timeseries as _TSI
        sid = r["sid"]
        old = full_ledgers[sid]
        old_mv = merge_ledgers[sid]
        led, info = _TU.splice_rerun(old, r["ledger"])
        taken = set(info.pop("taken_ids"))
        if episode_flag_files:
            led["episode"] = SS.episode_row_flags(led, sid, episode_univ, episode_flag_files, tol_ppm=tol_ppm)
        if single_peaks:
            led["single_spectrum"] = SS.single_spectrum_row_flags(led, sid, single_peaks)
        led.to_csv(os.path.join(pfdir, f"{sid}_ledger.csv"), index=False)
        full_ledgers[sid] = led
        mv = merge_ledgers[sid] = _TGT.merge_view(led)
        level_frames[sid] = EV.trim(mv)
        alias_ties[sid] = _LT.alias_only_ties(mv)
        is_new = mv["peak_id"].astype(str).isin(taken).to_numpy()
        mz_new = set(pd.to_numeric(mv.loc[is_new, "mz"], errors="coerce").tolist())
        plaus_audit.extend(e for e in (r["plaus"] or []) if isinstance(e, dict) and e.get("mz") in mz_new)
        protected_neutrals.update(_protected_neutrals(mv))
        known_pool[:] = [e for e in known_pool if e.get("src") != sid]
        known_pool.extend(known_evidence(mv, src=sid))
        m0 = _m0(mv)
        _old_m0 = per_file.get(sid)
        vc_old = (dict(zip(old_mv.loc[_old_m0.index, "peak_id"].astype(str), _old_m0[VOTE_CLASS]))
                  if _old_m0 is not None and VOTE_CLASS in _old_m0.columns else {})
        vc_new = _vote_class(r["ledger"], r["stats"])
        vc_new = dict(zip(r["ledger"]["peak_id"].astype(str), pd.to_numeric(vc_new, errors="coerce").fillna(0)))
        pid_m0 = mv.loc[m0.index, "peak_id"].astype(str)
        m0[VOTE_CLASS] = [int(vc_new.get(p_, 0)) if p_ in taken else int(vc_old.get(p_, 0)) for p_ in pid_m0]
        per_file[sid] = m0
        identified_aux.append(_TSI.identified_rows(mv[is_new]))
        searched_windows[sid] = _TGT.scope_intervals(led)
        pick_wall[sid] = round(float(pick_wall.get(sid) or 0.0) + float(r.get("wall_s") or 0.0), 1)
        # one record per re-run, appended (a file re-run in two passes keeps both splices)
        for st_ in per_stats:
            if str(st_.get("sample_id")) == sid:
                st_.setdefault("topup_rerun", []).append({"round": int(k_round), "n_targets": int(len(new_rows)), **info})
        info_out.setdefault(sid, []).append({"round": int(k_round), **info})
        return taken

    def _evidence_topup():
        """THE EVIDENCE TOP-UP STAGE (batch/topup.py; module note there). Returns (the summary record,
        the per-pair table rows (the post-level audit fills them), the new picks' selection rows,
        {re-run sid: its pairs}, the new sample ids)."""
        nonlocal res_m, sample_ids
        rec = _tu_state["rec"]
        rec.update({"enabled": True, "mode": "proxy", **_TU.constants(), "version": _TU.__version__})
        why = _topup_skip_reason()
        if why is not None:
            rec.update(skipped=why, stop_reason=f"skipped: {why}")
            log(f"[assign_batch] evidence top-up: skipped ({why})")
            return rec, None, None, {}, []
        _t0 = time.time()
        ax = None
        if EV.instrument(rp)[0] == "tof":
            from peaky.assignment.levels import context as _CXT
            ax = _CXT.tof_axis_of({"resolution": rp.as_dict(), "mass_axis": _levels_mass_axis(axis_info)})
        from peaky.chem import contexts as _XT
        _tu_flags = _XT.profile_flags(A.run_context_profile(
            context, reagent_profile=assign_kw.get("reagent_profile") or prof.name,
            adducts=assign_kw.get("adducts") or list(prof.adducts),
            instrument_class=cfg.instrument_class, trace_sample=False))
        _ctx_warned: list = []

        def _level_context(ledgers, facts):
            """The levels' own run context on the current merge views (levels.context.build_run_context
            + efficiency; the summary keys the levels read, as far as they exist before the levels):
            competitors, element efficiency, position window and spaces as the levels will read them."""
            lsum = {"reagent": prof.name, "label": prof.label, "context": context, "context_flags": _tu_flags,
                    "reflists_active": [list(x) for x in RL.active_versions(reflists_active)],
                    "resolution": rp.as_dict() if rp is not None else None, "per_file": copy.deepcopy(per_stats),
                    "mass_axis": _levels_mass_axis(axis_info), "reagent_halogen": EV.channel_halogen(prof.adducts)}
            try:
                c_ = _CX.build_run_context(lsum, ledgers, _CX.run_windows(lsum, ledgers))
                if c_.tof_axis is None and not np.isfinite(c_.run_window[1]):
                    return _TU.NOT_ASSESSED     # no file calibrated: the levels level nothing here
                c_.eff = {k_: v_[0] for k_, v_ in _CX.efficiency(c_, facts, ledgers, _TU.nmin()).items()}
                return c_
            except Exception as e:  # noqa: BLE001 -- the stage then counts on its own lines, and says so
                if not _ctx_warned:
                    log(f"[assign_batch] WARNING evidence top-up: the level context could not be built "
                        f"({type(e).__name__}: {e}); counting on the readings' own lines and the engine's "
                        "alternatives instead")
                    _ctx_warned.append(True)
                return None

        planner = _TU.Planner(rp=rp, tof_axis=ax, purity=getattr(prof, "purity", None),
                              x_edge=float(cfg.height_cutoff_x_edge_resolved), gate_cps=cfg.height_cutoff_cps,
                              context_of=_level_context)
        reader = _TU.cgroup_memory_basis if topup_memory_reader == "auto" else topup_memory_reader
        guard = _TU.MemoryGuard(reader)
        tried: set = set()
        picks_by_pair: dict = {}
        first_short: dict = {}      # pairkey -> its record at the first plan where it was short
        round_short: dict = {}      # ... and that round
        round_of: dict = {}
        rounds: list = []
        round_wall: list = []
        first = last = None
        guard_left: set = set()
        stalled: dict = {}          # pairkey -> STOP_NO_PROGRESS / STOP_CAP: lines no later round feeds
        stop_reason = "done"
        reruns_of: dict = {}
        lines_of: dict = {}
        rerun_info: dict = {}
        new_ids = _tu_state["new_ids"]

        def _gates_now() -> dict:
            return {str(st_["sample_id"]): float(st_.get("height_gate_cps") or st_.get("noise_edge_cps") or 0.0)
                    for st_ in per_stats}

        def _guard(at: str, n_new: int, n_rerun: int, n_unread: int = 0):
            """One crash-guard check (topup.MemoryGuard); None without a limit. The stamp's bytes are read,
            never bound: a reference held here would keep this round's stamp alive through the re-merge
            that builds the next one."""
            if guard.reader is None:
                return None
            held, lev = _TU.measure_per_file(full_ledgers, merge_ledgers, level_frames, per_file,
                                             list(merge_ledgers), filearr_of=lambda s_: planner.ctx.files[s_])
            ser_b = sum(int(res_m["ts_annot"][c_].memory_usage(deep=True, index=False)) for c_ in _CX.TS_COLUMNS
                        if c_ in res_m["ts_annot"].columns)
            return guard.check(n_new=n_new, n_rerun=n_rerun, n_read=len(merge_ledgers), per_file_held=held,
                               per_file_levels=lev, series_bytes=ser_b, at=at,
                               extra_bytes=min(_TU.FILEARR_CACHE, max(0, n_unread)) * lev)

        def _guard_trip(g, k, what: str, left: set) -> None:
            nonlocal stop_reason
            guard_left.update(left)
            stop_reason = _TU.STOP_GUARD
            log(f"[assign_batch] WARNING: evidence top-up stopped by the memory guard before {what} of round {k}: "
                f"projected {g['projected_bytes'] / 1e9:.2f} GB on {g.get('memory_basis', 'current')} memory "
                f"(levels part {g['levels_part_bytes'] / 1e9:.2f} GB, "
                f"added {g['added_bytes'] / 1e9:.2f} GB) > {g['frac']:.2f} x {g['limit_bytes'] / 1e9:.2f} GB; "
                f"{len(left)} line(s) left short: " + ", ".join(sorted(left)[:10])
                + (" ..." if len(left) > 10 else ""))

        def _run_files(files: dict, k: int) -> tuple:
            """Run one pass's files: the new ones assigned and folded, the re-runs run on their new targets
            only and spliced (_topup_rerun_fold); the planner reads their new views from here on."""
            nonlocal sample_ids
            new = [s_ for s_, f_ in files.items() if f_["kind"] == _TU.KIND_NEW]
            reruns = [s_ for s_, f_ in files.items() if f_["kind"] == _TU.KIND_RERUN]
            for s_, f_ in files.items():
                lines_of.setdefault(s_, []).extend(f_["pairs"])
            if new:
                for s_ in new:
                    target_spans[s_] = files[s_]["rows"]
                    target_units[s_] = (_TU.TOPUP_STAGE, int(len(files[s_]["rows"])), 0)
                sample_ids = list(sample_ids) + new
                new_ids.extend(new)
                log("[phase] assign")
                _tu_state["dirty"] = True
                _assign_files(new, STAGE_RESIDUAL, min(n_jobs, len(new)))
                for st_ in per_stats:
                    if str(st_.get("sample_id")) in new:
                        st_["stage"] = _TU.TOPUP_STAGE
            if reruns:
                old_rows = {s_: target_spans.get(s_) for s_ in reruns}
                for s_ in reruns:
                    target_spans[s_] = files[s_]["rows"]      # the re-run searches its new targets only
                runs = _assign_files(reruns, STAGE_RESIDUAL, min(n_jobs, len(reruns)), fold=False)
                for r_ in runs:
                    s_ = r_["sid"]
                    _tu_state["dirty"] = True
                    _topup_rerun_fold(r_, files[s_]["rows"], rerun_info, k)
                    o_ = old_rows.get(s_)
                    target_spans[s_] = files[s_]["rows"] if o_ is None else np.r_[o_, files[s_]["rows"]]
                    reruns_of.setdefault(s_, []).extend(files[s_]["pairs"])
                del runs
            planner.refresh(new + reruns, _gates_now())
            return new, reruns

        k = 0
        try:
            while True:
                k += 1
                _tr0 = time.time()
                planner.update(series=res_m["ts_annot"], ledgers=merge_ledgers, read_gates=_gates_now())
                # the crash guard BEFORE the plan: the plan builds the levels' run context (its part
                # of the levels term) and holds up to FILEARR_CACHE unread files' peak arrays
                g0 = _guard("plan", 0, 0, planner.n_series_files() - len(merge_ledgers))
                if g0 is not None and g0["tripped"]:
                    _guard_trip(g0, k, "the plan",
                                {pk_ for pk_, r0 in (last or {}).items()
                                 if r0["before"]["short"] and r0["picks"] and pk_ not in stalled})
                    rounds.append({"round": k, "guard": {"plan": {kk: v for kk, v in g0.items() if kk != "tripped"},
                                                         "stop": "plan"}})
                    break
                full_run = {s_ for s_, led_ in full_ledgers.items() if _TGT.MERGE_COL not in led_.columns}
                scopes = {s_: w_ for s_, w_ in searched_windows.items() if w_ is not None}
                # the pre-strip ledger when the pool's isotopologue gate stripped (the stamp rule: P changes no pick)
                plan = planner.plan(res_m.get("merged_pre_gate", res_m["merged"]), full_run=full_run, scopes=scopes,
                                    tried=tried, stalled=stalled)
                if plan.get("not_assessed"):
                    stop_reason = "skipped: no run window"
                    log("[assign_batch] evidence top-up: skipped (no file calibrated: the levels level no pair of "
                        "this source)")
                    break
                if first is None:
                    first = plan["pairs"]
                last = plan["pairs"]
                for pk_, r0 in plan["pairs"].items():
                    if r0["before"]["short"] and pk_ not in first_short:
                        first_short[pk_], round_short[pk_] = r0, k
                for pk_ in first_short:
                    if pk_ not in round_of and k > round_short[pk_]:
                        now = last.get(pk_)
                        if now is None or not now["before"]["short"]:
                            round_of[pk_] = k - 1
                files = plan["files"]
                if not files:
                    if plan.get("n_stalled"):
                        # only stalled lines are left short: the backstop is named when it stalled any of them
                        stop_reason = _TU.STOP_CAP if _TU.STOP_CAP in stalled.values() else _TU.STOP_NO_PROGRESS
                    break
                if k > _TU.MAX_ROUNDS:
                    # the loop backstop: the lines this plan would feed are left as they are
                    stop_reason = _TU.STOP_CAP
                    left_ = {pk_ for pk_, r0 in plan["pairs"].items() if r0["picks"]}
                    stalled.update({pk_: _TU.STOP_CAP for pk_ in left_})
                    log(f"[assign_batch] evidence top-up: stopped by the loop backstop before round {k} "
                        f"(topup.MAX_ROUNDS = {_TU.MAX_ROUNDS}); {len(left_)} line(s) left short")
                    break
                n_new = sum(1 for f_ in files.values() if f_["kind"] == _TU.KIND_NEW)
                g = _guard("files", n_new, len(files) - n_new)
                n_reads = sum(len(r0["picks"]) for r0 in plan["pairs"].values())
                if g is not None and g["tripped"]:
                    _guard_trip(g, k, "the files", {pk_ for pk_, r0 in plan["pairs"].items() if r0["picks"]})
                    rounds.append({"round": k, "guard": {"plan": None if g0 is None else
                                                         {kk: v for kk, v in g0.items() if kk != "tripped"},
                                                         "files": {kk: v for kk, v in g.items() if kk != "tripped"},
                                                         "stop": "files"}})
                    break
                log(f"[assign_batch] evidence top-up round {k}: {plan['n_short_with_candidate']} of {plan['n_short']} "
                    f"short lines have a pool file ({plan['n_short'] - plan['n_short_with_candidate']} have none) -> "
                    f"{n_new} new + {len(files) - n_new} re-run file(s), {n_reads} line reads")
                rnd = {"round": k, "n_short": plan["n_short"], "n_short_with_candidate": plan["n_short_with_candidate"],
                       "n_new": n_new, "n_rerun": len(files) - n_new, "n_line_reads": n_reads,
                       "n_followups": 0, "n_failed_reads": 0, "followup_stop": None, "short_trace": [],
                       "guard": None if g is None else {"plan": None if g0 is None else
                                                        {kk: v for kk, v in g0.items() if kk != "tripped"},
                                                        "files": {kk: v for kk, v in g.items() if kk != "tripped"},
                                                        "followups": [], "stop": None}}
                rounds.append(rnd)
                picked = {}
                for pk_, r0 in plan["pairs"].items():
                    for s_, kind_, sn_ in r0["picks"]:
                        tried.add((pk_, s_))
                        picks_by_pair.setdefault(pk_, []).append((s_, kind_, sn_, k))
                        picked.setdefault(pk_, []).append(s_)
                _run_files(files, k)
                # THE IN-ROUND FOLLOW-UP: a pick that did not read its line (or read it untestable)
                # leaves the pair short; its next candidates run now, on this round's context, before the one
                # re-merge -- not one round (a re-merge, a re-stamp, a context build) per failed read.
                # THE NO-PROGRESS STOP (topup module note): follow-up j+1 runs only when follow-up j's reads
                # shrank the round's short set; the first always runs (the retry of the plan's failed reads)
                short_round = set(picked)
                n_short_planned = None      # the short count when the last follow-up was planned
                while picked:
                    chk = planner.read_check(picked)
                    rnd["n_failed_reads"] += sum(len(v[1]) for v in chk.values())
                    scopes = {s_: w_ for s_, w_ in searched_windows.items() if w_ is not None}
                    fu = planner.follow_up({pk_: v[0] for pk_, v in chk.items()}, full_run=full_run, scopes=scopes,
                                           tried=tried)
                    short_round = _TU.short_after(short_round, chk, fu["short"])
                    rnd["short_trace"].append(len(short_round))
                    if not fu["files"]:
                        break
                    why_ = _TU.follow_up_stop(len(short_round), n_short_planned, rnd["n_followups"])
                    if why_ == _TU.STOP_NO_PROGRESS:
                        rnd["followup_stop"] = _TU.STOP_NO_PROGRESS
                        stalled.update({pk_: _TU.STOP_NO_PROGRESS for pk_ in fu["picks"]})
                        log(f"[assign_batch] evidence top-up round {k}: follow-up {rnd['n_followups']} did not "
                            f"shrink the short set ({n_short_planned} -> {len(short_round)} line(s)); no further "
                            f"follow-up, {len(fu['picks'])} line(s) stall: " + ", ".join(sorted(fu["picks"])[:10])
                            + (" ..." if len(fu["picks"]) > 10 else ""))
                        break
                    if why_ == _TU.STOP_CAP:
                        rnd["followup_stop"] = _TU.STOP_CAP
                        stalled.update({pk_: _TU.STOP_CAP for pk_ in fu["picks"]})
                        log(f"[assign_batch] evidence top-up round {k}: stopped by the loop backstop after "
                            f"{rnd['n_followups']} follow-up(s) (topup.MAX_FOLLOWUPS); {len(fu['picks'])} line(s) "
                            f"left short")
                        break
                    n_new_f = sum(1 for f_ in fu["files"].values() if f_["kind"] == _TU.KIND_NEW)
                    gf = _guard("files", n_new_f, len(fu["files"]) - n_new_f)
                    if gf is not None:
                        # every guard reading of the round, follow-ups included, and where it stopped the
                        # round (so the readings of both gate arms can be compared)
                        if rnd["guard"] is None:
                            rnd["guard"] = {"plan": None, "files": None, "followups": [], "stop": None}
                        rnd["guard"]["followups"].append({kk: v for kk, v in gf.items() if kk != "tripped"})
                    if gf is not None and gf["tripped"]:
                        _guard_trip(gf, k, f"follow-up {rnd['n_followups'] + 1}", set(fu["picks"]))
                        rnd["guard"]["stop"] = f"follow-up {rnd['n_followups'] + 1}"
                        rnd["followup_stop"] = _TU.STOP_GUARD
                        break
                    n_short_planned = len(short_round)
                    rnd["n_followups"] += 1
                    rnd["n_new"] += n_new_f
                    rnd["n_rerun"] += len(fu["files"]) - n_new_f
                    rnd["n_line_reads"] += sum(len(v) for v in fu["picks"].values())
                    picked = {}
                    for pk_, pp in fu["picks"].items():
                        for s_, kind_, sn_ in pp:
                            tried.add((pk_, s_))
                            picks_by_pair.setdefault(pk_, []).append((s_, kind_, sn_, k))
                            picked.setdefault(pk_, []).append(s_)
                    log(f"[assign_batch] evidence top-up round {k} follow-up {rnd['n_followups']}: "
                        f"{len(fu['picks'])} line(s) still short on the files run -> {n_new_f} new + "
                        f"{len(fu['files']) - n_new_f} re-run file(s)")
                    _run_files(fu["files"], k)
                planner.release()
                res_m["ts_annot"] = None
                res_m = _merge()
                _tu_state["dirty"] = False
                round_wall.append(round(time.time() - _tr0, 1))
                if stop_reason == _TU.STOP_GUARD:
                    break
        except Exception as e:  # noqa: BLE001 -- never fails a finished batch (as the non-analyte rules): the merge as it stands
            stop_reason = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            log(f"[assign_batch] WARNING: evidence top-up stopped by an error in round {k} "
                f"({type(e).__name__}: {e}); the run goes on with the files folded so far")
            planner.release()
            if _tu_state["dirty"] or res_m.get("ts_annot") is None:
                res_m["ts_annot"] = None
                res_m = _merge()
                _tu_state["dirty"] = False
        planner.release()
        for pk_, r0 in first_short.items():
            if pk_ not in round_of:
                # still short: the round after its last pick (its candidates ran out there), its own round without any
                round_of[pk_] = max((p_[3] for p_ in picks_by_pair.get(pk_, [])), default=round_short[pk_] - 1) + 1
        rows = _TU.table_rows(first_short, last or {}, picks_by_pair, round_of, guard_left, round_short, stalled)
        stops = pd.Series([r_["stop"] for r_ in rows], dtype=object).value_counts().to_dict() if rows else {}
        n_short0 = sum(1 for r0 in (first or {}).values() if r0["before"]["short"])
        n_with0 = (rounds[0].get("n_short_with_candidate", 0) if rounds else 0)
        rec["mode"] = "level context" if planner.level_context else "proxy"
        if planner.n_pairs_proxy:
            rec["n_pairs_own_lines"] = int(planner.n_pairs_proxy)
        _eff = getattr(planner.ctx, "eff", None)
        rec.update({
            "n_pairs": len(first or {}), "n_short": n_short0, "n_short_with_candidate": n_with0,
            "n_short_ever": len(first_short),
            "n_reached": int(stops.get(_TU.STOP_REACHED, 0)), "n_exhausted": int(stops.get(_TU.STOP_EXHAUSTED, 0)),
            "n_unmerged": int(stops.get(_TU.STOP_UNMERGED, 0)), "n_memory_guard": int(stops.get(_TU.STOP_GUARD, 0)),
            "n_no_progress": int(stops.get(_TU.STOP_NO_PROGRESS, 0)), "n_cap": int(stops.get(_TU.STOP_CAP, 0)),
            "n_unnamed": int(stops.get(_TU.STOP_UNNAMED, 0)),
            "n_files_new": len(new_ids), "n_files_rerun": len(reruns_of),
            "n_line_reads": int(sum(len(v) for v in picks_by_pair.values())),
            "n_failed_reads": int(sum(r_.get("n_failed_reads", 0) for r_ in rounds)),
            # the element efficiency the last plan counted with (the levels' measured one in 'level context')
            "eff_counted": ({str(e_): round(float(v_), 4) for e_, v_ in sorted(_eff.items())}
                            if isinstance(_eff, dict) and type(_eff) is not _TU._Eff else {"*": _TU.EFF}),
            "rounds": rounds, "stop_reason": stop_reason, "guard": guard.last,
            "targeted": "forced" if not targeting else "as the run",
            "sample_ids": list(new_ids), "rerun_sample_ids": sorted(reruns_of),
            "reruns": {s_: v for s_, v in sorted(rerun_info.items())},
            "lines_by_file": {s_: sorted(set(v)) for s_, v in sorted(lines_of.items())},
            # wall-clock (kept apart from the reproducible record): the stage and each round, plan to re-merge
            "wall": {"round_s": list(round_wall)},
            "assign_wall_s": round(time.time() - _t0, 1)})
        log(f"[assign_batch] evidence top-up: {rec['n_reached']} line(s) reached {rec['nmin']} testable files, "
            f"{rec['n_exhausted']} exhausted, {rec['n_unmerged']} left the merge, {rec['n_memory_guard']} held by "
            f"the memory guard, {rec['n_no_progress']} stalled (no progress), {rec['n_cap']} at the loop backstop, {rec['n_unnamed']} unnamed; {len(new_ids)} new + {len(reruns_of)} re-run file(s) over {len(rounds)} round(s), "
            f"{rec['n_failed_reads']} pick(s) that did not read their line; stop={stop_reason}")
        tsel = None
        if new_ids:
            # the new picks' sample rows as the other stages' (n_peaks, tic, datetime_utc: sampling.sample_table on
            # their stamped rows; datetime_utc is what a pick-independence check reads)
            tsel = pd.DataFrame({"sample_item_id": list(new_ids)})
            ser_ = res_m.get("ts_annot")
            if ser_ is not None and len(ser_):
                cols_ = [c_ for c_ in ("sample_item_id", "datetime_utc", "height") if c_ in ser_.columns]
                sub_ = ser_.loc[ser_["sample_item_id"].isin(new_ids).to_numpy(dtype=bool), cols_]
                sub_ = sub_.assign(sample_item_id=sub_["sample_item_id"].astype(str).to_numpy())
                if len(sub_):
                    tab_ = SS.sample_table(sub_).set_index("sample_item_id")
                    for c_ in ("n_peaks", "tic", "datetime_utc"):
                        if c_ in tab_.columns:
                            tsel[c_] = tab_[c_].reindex(tsel["sample_item_id"]).to_numpy()
                sub_ = tab_ = None
            ser_ = None
            tsel["role"] = _TU.TOPUP_ROLE
            tsel["n_topup_lines"] = [len(set(lines_of[s_])) for s_ in new_ids]
            tsel["topup_lines"] = [";".join(sorted(set(lines_of[s_]))) for s_ in new_ids]
        reruns_lines = {s_: ";".join(sorted(set(v))) for s_, v in reruns_of.items()}
        if sel is not None and (new_ids or reruns_lines):
            # our own selection table (the cover path) gains the picks, numbered on, and the re-run rows their lines
            base = (_sel_table if _sel_table is not None else sel).copy()
            base["topup_lines"] = [reruns_lines.get(str(s_), np.nan) for s_ in base["sample_item_id"]]
            if tsel is not None:
                extra = tsel.copy()
                extra["pick"] = np.arange(len(base) + 1, len(base) + 1 + len(extra))
                base = pd.concat([base, extra], ignore_index=True)
            base.to_csv(os.path.join(TAB, "selected_samples.csv"), index=False)
        return rec, rows, tsel, reruns_lines, list(new_ids)

    # ---- THE EVIDENCE TOP-UP STAGE (batch/topup.py) ---------------------------------
    # each merged line gets the files its level test needs: a line whose frozen test is short of
    # files is searched in the pool files where it is brightest, in the order of its own signal,
    # until the test has its files or no file holds it; rounds until no short line has a file left.
    # Off (the default for direct callers): nothing here runs and nothing is written.
    topup_rec, topup_rows, topup_sel, topup_reruns, topup_new = None, None, None, {}, []
    # the stage's state the error path reads (`new_ids`: files already in sample_ids; `dirty`: files folded since
    # the last merge)
    _tu_state = {"rec": {}, "new_ids": [], "dirty": False}
    if evidence_topup:
        try:
            topup_rec, topup_rows, topup_sel, topup_reruns, topup_new = _evidence_topup()
        except Exception as e:  # noqa: BLE001 -- never fails a finished batch (the loop has its own)
            log(f"[assign_batch] WARNING: evidence top-up failed ({type(e).__name__}: {e}); the run goes on "
                "without its records")
            if _tu_state["dirty"] or res_m.get("ts_annot") is None:
                res_m["ts_annot"] = None
                res_m = _merge()
            topup_rec = {**_tu_state["rec"], "enabled": True, "stop_reason": "error",
                         "error": f"{type(e).__name__}: {e}", "sample_ids": list(_tu_state["new_ids"])}
            topup_new = list(_tu_state["new_ids"])
        selection["evidence_topup"] = topup_rec
    # TARGETED ASSIGNMENT's record (assignment/targeted.py): per extra pick its stage, its targets (units it
    # newly holds; an episode file also its episode's units), the search windows and the rows it searched;
    # `wall` = the measured per-file wall time of every file (cover and pick), wall-clock like elapsed_s
    selection["targeted"] = _targeted_record(targeted, targeting, target_units, per_stats, pick_wall,
                                             stage_ids, n_jobs)

    # ---- P's post-strip stamp (the stamp rule) -------------------------------------
    # every stamp the selection stages read was of the pre-strip ledger; from here on (non-analyte rules, the
    # batch checks, the levels, the records, _batch_ts.parquet) the stamp is the post-strip ledger's,
    # each stripped line an observed iso_child of its parent
    if res_m.get("merged_pre_gate") is not None:
        _post_strip.update(on=True, table=res_m.get("isotopologue"))
        res_m.pop("merged_pre_gate")
        if res_m.get("stamp_inputs") is not None:
            _aux_p, _tracks_p, _rw_p = res_m["stamp_inputs"]
            res_m["ts_annot"] = None      # the pre-strip stamp is not held while the post-strip one is built
            res_m.update(_stamp_series(res_m["merged"], _aux_p, res_m["stamp_tol"], _tracks_p))
            _aux_p = _tracks_p = _rw_p = None
            log(f"[isotopologue] post-strip stamp: {len(_IC.stripped_aux_rows(_post_strip['table']))} stripped "
                "line(s) stamped as their parents' iso_child")
    if gate_area is not None:
        # P's area store lives from the pool loader to the last _merge() (spec §3.1): no merge follows, so its
        # areas go now, for this run and for the caller alike (both hold this one GateArea)
        gate_area.release()

    # ---- write the run ------------------------------------------------------------
    # the selection state is read by the selection, the per-file runs and the residual
    # stage only (all done): not held through the batch checks, the levels and the writes
    rule = rule_src = rule_sn = rule_units = units_src = rule_admit = _bsrc = None
    _idx = _hours = _occ = None
    assign_kw.pop("occurrence", None)
    # non-analyte rules (batch/r3.py after_merge): batch-level merged-ledger rules, once, after the
    # residual stage's merge (a by-product reading withdrawn on its PASS; re-stamped)
    try:
        from peaky.batch import r3 as _R3
        _r3_guard["on"] = True
        res_m = _R3.after_merge(res_m, _stamp_series, TAB, profile=prof.name, resolution=rp,
                                sigma_ppm=getattr(scale, "sigma_ppm", None),
                                orbitrap=rp is not None and _IC.batch_class(rp, cfg.instrument_class) == "orbitrap",
                                labelled=_R3.wp5_profile(prof.adducts), log=log)
    except Exception as e:  # noqa: BLE001 -- the non-analyte step never fails a finished batch
        log(f"[assign_batch] WARNING the post-merge merged-ledger step did not run: {type(e).__name__}: {e}")
    merged, jitter, merge_gates = res_m["merged"], res_m["jitter"], res_m["merge_gates"]
    trace_info, stamp_tol, ts_annot = res_m["trace_info"], res_m["stamp_tol"], res_m["ts_annot"]
    res_m["ts_annot"] = None    # one reference to the stamp (the local), so a re-stamp can free it
    summary_plaus = {}
    # one audit row per touched peak (per-file O/C-monster + carbon-cluster demotes);
    # always written for a stable artifact set.
    n_audit = PL.write_audit(plaus_audit, os.path.join(TAB, f"plausibility_audit_{prof.name}.csv"))
    log(f"[assign_batch] plausibility audit: {n_audit} touched peaks "
        f"-> tables/plausibility_audit_{prof.name}.csv")
    # the batch checks over the pooled per-file ledgers (their facts are step-0
    # inputs of the evidence level below: a vetoed pair is rejected).
    # rule U: the profile's neutral pair, measured on the stamped batch time
    # series over the pooled ledgers; the table is written for every run (empty
    # without a pair or a time series)
    _pair = tuple(getattr(prof, "neutral_pair", ()) or ())
    pairs_table = _NP.measure(ts_annot, level_frames, _pair, log=log)
    pairs_table.to_csv(os.path.join(TAB, "neutral_pairs.csv"), index=False)
    # rule K (label_untie / label_veto): on a 15N-labelled
    # nitrate channel the 14N and 15N lines of one cluster arbitrate each other's
    # reading on the same series; written for every run (empty out of scope)
    twins_table = _LT.measure(ts_annot, level_frames, prof, alias_ties=alias_ties,
                              klass=_IC.batch_class(rp, cfg.instrument_class), log=log)
    twins_table.to_csv(os.path.join(TAB, "label_twins.csv"), index=False)
    # ... and its 13C-shadow lines (Orbitrap-class): a 14N line that follows the 13C line
    # of the committed ion 8.1 mDa above it is no reading's own ion -- every Assigned
    # merged reading on it is Candidate (label_twins.shadow_gate; no re-vote, as the TOF
    # gates below); the pooled pair's label veto alone leaves the vote's tier
    merge_gates["label_shadow"] = _LT.shadow_gate(merged, twins_table, mass_scale=scale, log=log)
    # the isotope checks (iso_veto): rule C, REQ and HIGH read each committed
    # formula's isotope claims off the same stamped series (the instrument class
    # the batch resolved once, cfg.instrument_class: a TOF roster wins), rule H its exact halogen line (a lock,
    # judged against the batch's element budget: `context`); written for every
    # run (empty without a time series); a refuted pair is rejected (5b)
    # (the single-spectrum form, PEAKY_ISO_SINGLE, batch/isosingle.py: rule C also reads each file's iso_response fit)
    from peaky.batch import isosingle as _ISG
    iso_table = _IC.measure(ts_annot, level_frames, prof, resolution=rp, mass_scale=scale,
                            x_edge=x_edge, context=context, edge_cps=getattr(cfg, "noise_edge_batch_cps", None),
                            klass=cfg.instrument_class, log=log,
                            **({"responses": _ISG.responses_of(per_stats)} if _ISG.enabled() else {}))
    # a REQ veto on an element-signature line (81Br / 37Cl / 34S / 29Si / 30Si,
    # Orbitrap-class) is the batch's own refutation of the element: the reading
    # leaves the merged ledger (iso_checks.remove_signature_vetoed), not only 5b;
    # a curated formula and a known-species decision stay
    drop_log = res_m["drop_log"]
    _m_before = merged
    merged, merge_gates["element_signature"] = _IC.remove_signature_vetoed(
        merged, iso_table, exempt=curated, klass=_IC.batch_class(rp, cfg.instrument_class), log=log)
    drop_log.note(_m_before, merged, "element-signature removal")
    # the vote-drop list: every per-file M0 row with no merged row left at its m/z, and the
    # gate that removed it (unidentified.vote_drops) -- read before the per-file rewrite
    # below turns the stripped readings' rows into iso_child / unexplained rows
    try:
        vote_drop_table = _UN.vote_drops(merge_ledgers, per_file, merged, drop_log,
                                         tol_ppm=float(getattr(scale, "merge_ppm", tol_ppm)), offsets=offsets,
                                         jitter=jitter)
    except Exception as e:  # noqa: BLE001 -- a diagnostic table never fails a finished batch
        log(f"[assign_batch] WARNING the vote-drop list was not built: {type(e).__name__}: {e}")
        vote_drop_table = _UN.empty_drops()
    # ... a row the isotopologue gate stripped as the satellite of a reading that
    # has just left is no longer that reading's satellite (iso_checks.parent_removed:
    # verdict 'parent removed', no SAT veto) ...
    res_m["isotopologue"], _n_orph = _IC.parent_removed(res_m.get("isotopologue"),
                                                        merge_gates["element_signature"].get("pairs"), log=log)
    if _post_strip["on"]:
        _post_strip["table"] = res_m["isotopologue"]     # a line whose parent left is no iso_child of it
    if isinstance(merge_gates.get("isotopologue"), dict):
        merge_gates["isotopologue"]["n_parent_removed"] = _n_orph
    # rule K's refutation on the merged tier (label_twins.demote_vetoed): a refutation that
    # names another ion (a 13C shadow, an [Y+^NO3]- reading with no 14N twin) caps an Assigned
    # reading Candidate; an [X+NO3]- line "cluster or organonitrate undecided" is the same ion
    # as the organonitrate, so the row keeps the vote's tier with a note (the pair stays 5b)
    merge_gates["label_veto"] = _LT.demote_vetoed(merged, twins_table, exempt=curated, log=log)
    # ... and the per-file ledgers RECORD the decision (iso_checks.reconcile_per_file):
    # a stripped reading's M0 row in a file becomes the parent's iso_child where that
    # file commits the parent (a reagent parent's: a reagent isotopologue), else --
    # and wherever the parent has just left -- it is released to unexplained. The
    # rewritten ledgers replace per_file/<sid>_ledger.csv, the levels' frames and the
    # file's role counts, so the evidence levels below, the report and a per-file
    # publish read what the merged ledger decided. The batch checks above (neutral
    # pairs, label twins, iso checks) were measured on the ledgers as the files wrote
    # them; only the rows of the stripped and the removed readings differ there (their
    # SAT / REQ vetoes stay in iso_checks.csv).
    # ... and then the element-signature removal (iso_checks.release_signature_removed):
    # every M0 row committing a reading that left is released to unexplained, so a
    # per-file ledger, its levels and a per-file publish name no reading the batch
    # refuted. iso_checks.record_per_file runs the two in that order.
    _rewritten, _rw_summ, _sg_summ = _IC.record_per_file(
        full_ledgers, res_m.get("isotopologue"), merge_gates["element_signature"].get("pairs"),
        mass_scale=scale, log=log)
    if isinstance(merge_gates.get("isotopologue"), dict):
        merge_gates["isotopologue"]["per_file"] = _rw_summ
    if merge_gates["element_signature"].get("removed"):
        merge_gates["element_signature"]["per_file"] = _sg_summ
    # ... then cleanup's ringing flags that the batch series shows to be a committed reading's isotope line
    # (iso_checks.release_ringing_lines: the line follows its reading's M0, not the ringing parent) become that
    # reading's iso_child; those ledgers are saved, re-levelled and re-stamped with the rest
    _rl, merge_gates["ringing_lines"] = _IC.release_ringing_lines(full_ledgers, ts_peaks, rp, log=log)
    _rewritten = set(_rewritten) | _rl
    for sid in sorted(_rewritten):
        _led = full_ledgers[sid]
        _led.to_csv(os.path.join(pfdir, f"{sid}_ledger.csv"), index=False)
        merge_ledgers[sid] = _TGT.merge_view(_led)
        level_frames[sid] = EV.trim(merge_ledgers[sid])
        for st_ in per_stats:
            if str(st_.get("sample_id")) == str(sid):
                _recount_roles(st_, _led, _rw_summ["files"].get(sid), signature=_sg_summ["files"].get(sid))
    # the full per-file ledgers are read by the merged-ledger gates' rewrite above only (each rewritten one is
    # saved and re-viewed into merge_ledgers / level_frames), the pooled tier calibration's copy of them by the
    # per-file stages' folds (all done): neither is held through the levels and the non-analyte rules
    full_ledgers = pool_ledgers = _led = None
    _release_heap()
    # why the batch's unexplained lines are unexplained (blocked.py): the per-file
    # ledgers as the merged-ledger gates left them, pooled by m/z at the merge's
    # window (offset-corrected, as align does) -- a diagnostic table, read by nothing
    from peaky.assignment import blocked as _BL
    try:
        _BL.batch_table(merge_ledgers, tol_ppm=getattr(scale, "merge_ppm", DEFAULT_TOL_PPM),
                        offsets=offsets).to_csv(os.path.join(TAB, "unexplained_blocked.csv"), index=False)
    except Exception as e:  # noqa: BLE001 -- a diagnostic table never fails a finished batch
        log(f"[assign_batch] WARNING tables/unexplained_blocked.csv not written: {type(e).__name__}: {e}")
    # the parent rows name the lines the gate gave them (one row per parent ion)
    merged = _IC.parent_lines(merged, res_m.get("isotopologue"))
    # the NOx-skeleton tier cap, said on the merged row: how many of the files that
    # commit the reading capped it (tiers.merged_skeleton_notes; the tier is the vote's)
    from peaky.assignment import tiers as _TI
    merged, nox_skeleton_merged = _TI.merged_skeleton_notes(merged, merge_ledgers)
    # S3b (batch/halclusters.py): HC1 row evidence on the ledger every merged-row removal has left, the
    # own-set row recount and the hc0-level/3 interface (run_key null until S6; run_token set) + records
    hc_written = None
    if hc_table is not None:
        try:
            hc_written = _HC.write_in_run(out_dir, hc_table, merged, sample_ids=sample_ids,
                                          gate=res_m.get("isotopologue"), log=log)
            hc_summary["interface"] = {"written": True, "g6": hc_written["sidecar"].get("g6"),
                                       "row_null_basis": hc_written["sidecar"].get("row_null_basis")}
        except Exception as e:  # noqa: BLE001 -- the HC0 writer never fails a finished batch
            log(f"[halclusters] WARNING the HC0 interface was not written: {type(e).__name__}: {e}")
            hc_summary["interface"] = {"written": False, "error": f"{type(e).__name__}: {e}"}
    # ... plus the merged-ledger isotopologue gate's strips (iso_checks.veto_rows,
    # check 'SAT'): the pooled pair of a line the merged ledger gave to its parent is
    # refuted the same way, so evidence_levels.csv agrees with the merged ledger
    _sat_veto = _IC.veto_rows(res_m.get("isotopologue"))
    if len(_sat_veto):
        iso_table = (pd.concat([iso_table, _sat_veto], ignore_index=True) if len(iso_table)
                     else _sat_veto)
    # ... and the non-analyte withdrawals (r3_withdrawals.csv, check 'WD'): another trace's isotope line
    _wd_veto = _IC.withdrawal_veto_rows(TAB)
    if len(_wd_veto):
        iso_table = pd.concat([iso_table, _wd_veto], ignore_index=True) if len(iso_table) else _wd_veto
    iso_table.to_csv(os.path.join(TAB, "iso_checks.csv"), index=False)
    # ... and the batch series is RE-STAMPED from the merged ledger without them
    # (the first stamp named them: _batch_ts.parquet, the levels' series and the
    # TOF gates below must not), with the same inputs as the merge's stamp -- the
    # per-file identified rows re-read from the rewritten ledgers when either gate
    # rewrote one (a released reading's isotope lines, a stripped reading's own,
    # no longer name its ion)
    _restamp = bool(merge_gates["element_signature"]["removed"] or _rewritten)
    if _restamp and ts_annot is not None and res_m.get("stamp_inputs"):
        _aux_s, _tracks_s, _rw_s = res_m["stamp_inputs"]
        if _rewritten:
            from peaky.batch import timeseries as _TSI
            _parts = [_TSI.identified_rows(_l) for _l in merge_ledgers.values()]
            if _rw_s is not None and len(_rw_s):
                _parts.append(_rw_s)
            _aux_s = pd.concat(_parts, ignore_index=True) if _parts else None
        ts_annot = None         # the old stamp is not held while the new one is built
        res_m.update(_stamp_series(merged, _aux_s, stamp_tol, _tracks_s))
        ts_annot, res_m["ts_annot"] = res_m["ts_annot"], None
        if merge_gates["element_signature"]["removed"]:
            merge_gates["element_signature"]["restamped"] = True
        if _rewritten and isinstance(merge_gates.get("isotopologue"), dict) and _rw_summ["files"]:
            merge_gates["isotopologue"]["restamped"] = True
        log("[iso_checks] the batch series re-stamped from the merged ledger and the per-file ledgers as "
            "the merged-ledger gates left them")
    # the TOF ion-M+2 gates (iso_checks.tof_m2_gates; TOF-class batches only): a
    # merged winner whose own M+2 line REQ refutes over the batch -- a species the
    # known-species lock decided included -- and a merged line that is the 81Br
    # partner of the line one spacing below it are Candidate. No re-vote: the
    # winner and its reading stay, the row says why.
    merge_gates["tof_m2"] = _IC.tof_m2_gates(merged, iso_table, ts_annot, resolution=rp, mass_scale=scale,
                                             klass=cfg.instrument_class, log=log)
    # THE EVIDENCE LEVEL (the scale of peaky 0.10.0): the batch's per-file
    # ledgers pooled as ONE source (cover + residual files; every file-count
    # minimum 3), re-read from the per_file/<sid>_ledger.csv files just written
    # in sorted sample-id order with the parser a post-hoc re-level uses, so the
    # run and `scripts/level_ledger.py` on its run dir see the same inputs; with
    # the stamped time series, the merged ledger (the NH4 rule's ion index), the
    # protected neutrals, the per-file gates and degeneracy calibrations, and the
    # batch checks' vetoes. Stamped on the merged ledger by (neutral, adduct); a
    # merged row no pooled pair holds (a batch-level re-read) takes the level of the
    # pooled pair it replaced, the same ion (4b with its split open, or 5a), and
    # gets no level only where that pair is 5b or absent (evidence.stamp_merged).
    from peaky.assignment.levels import lists as _LS
    rl_context = _LS.reflists_context(reflists_active, rl_record)
    # the run-level switches of the batch's context profile, derived by the very
    # helper assign.run calls on each file, from the same reagent, channels,
    # instrument class and trace-first flag the files were handed; a file whose
    # own run recorded other switches (a trace-first batch's residual files run
    # without the trace flag) is named in the log -- the record is the batch's
    from peaky.chem import contexts as _X
    _run_prof = A.run_context_profile(
        context, reagent_profile=assign_kw.get("reagent_profile") or prof.name,
        adducts=assign_kw.get("adducts") or list(prof.adducts),
        instrument_class=cfg.instrument_class, trace_sample=trace_sample is not None)
    context_flags = _X.profile_flags(_run_prof)
    # whether the context's element budget binds every proposer (a property of the
    # context: ContextProfile.hard_element_budget), recorded beside its switches
    hard_element_budget = bool(getattr(_run_prof, "hard_element_budget", False))
    _off = sorted(str(s_.get("sample_id")) for s_ in per_stats
                  if "context_flags" in s_ and s_["context_flags"] != context_flags)
    # what a reader of batch_summary.json must know about the run's own record
    # (`warnings`; [] when nothing): here, files whose own run recorded other
    # context switches than the batch record the levels and the report read
    run_warnings: list = []
    if _off:
        log(f"[assign_batch] context switches: the batch records {context_flags or 'none'}; "
            f"{len(_off)} file(s) ran with other switches ({', '.join(_off[:5])}"
            f"{', ...' if len(_off) > 5 else ''})")
        run_warnings.append({
            "what": "context_flags_mismatch",
            "message": (f"{len(_off)} file(s) committed under other context switches than the batch "
                        f"record ({context_flags or 'none'}) that the evidence levels and the report "
                        "read; their skeleton-only readings are judged on the batch's switches"),
            "batch": context_flags,
            "files": {sid: next((s_.get("context_flags") for s_ in per_stats
                                 if str(s_.get("sample_id")) == sid), None) for sid in _off}})
    level_summary = {
        "reagent": prof.name, "label": prof.label, "context": context,
        "context_flags": context_flags,
        "reflists_active": [list(x) for x in RL.active_versions(reflists_active)],
        "reflists_context": rl_context,
        "resolution": rp.as_dict() if rp is not None else None,
        "per_file": copy.deepcopy(per_stats), "amine_r_min": float(amine_r_min),
        # the TOF test set reads the batch's fitted axis (docs/EVIDENCE_LEVELS.md section 1.3)
        "mass_axis": _levels_mass_axis(axis_info),
        # the pair facts' reagent halogen: the profile's declared channels (C43)
        "reagent_halogen": EV.channel_halogen(prof.adducts),
    }
    level_ledgers = {sid: _TGT.merge_view(pd.read_csv(os.path.join(pfdir, f"{sid}_ledger.csv"), low_memory=False))
                     for sid in sorted(level_frames)}
    run_inputs = EV.RunInputs(
        summary=level_summary, merged=_reparsed(merged), ts=_ts_for_levels(ts_annot),
        iso_checks=iso_table, label_twins=twins_table, neutral_pairs=pairs_table,
        protected=set(protected_neutrals), activation=rl_record)
    partners, partner_counts, same_air = _corroborate_partners(cross_sources, log=log)
    # S5: the levels read the run's own in-run HC0 table (S3b wrote it, run_key null until S6)
    hc0_in_run = None
    if hc_written is not None:
        from peaky.assignment.levels import hc0 as _HC0L
        try:
            hc0_in_run = _HC0L.load_in_run(TAB, _HC.run_token(out_dir))
        except Exception as e:  # noqa: BLE001 -- a table the levels may not read opens nothing
            log(f"[halclusters] WARNING the levels do not read the in-run HC0 table: {type(e).__name__}: {e}")
    levels = EV.level_batch(level_ledgers, run_inputs=run_inputs, partners=partners or None, same_air=same_air,
                            axis_table=tof_axis_table, hc0=hc0_in_run)
    hc0_in_run = None
    run_inputs = None           # the levels' copy of the series is not held to the end of the run
    same_air_record = (level_summary.get("mass_axis") or {}).get("tof_axis", {}).get("registered")
    merged = EV.stamp_merged(merged, levels)
    _lv_out = EV.for_output(levels)
    # tables/evidence_levels.csv is written twice: here, as the levels made it (no merged_tier), so a
    # run that fails in a later step still leaves the table; and again beside the merged ledger, after
    # the last step that can change a tier, with the final merged tier (final_levels_table) -- the
    # file of a finished run is the second. The merged tiers at the levels, for that count:
    _lv_out.to_csv(os.path.join(TAB, "evidence_levels.csv"), index=False)
    _lv_table, _tiers_at_levels = _lv_out, _tier_map(merged)
    if topup_rows is not None:
        # the evidence top-up's post-level audit: the level each line it served actually got
        _tu_tab = _TU.audit_table(topup_rows, _lv_out)
        _tu_tab.to_csv(os.path.join(TAB, "evidence_topup.csv"), index=False)
        topup_rec["level_after"] = _TU.audit_counts(_tu_tab)
        _tu_tab = None
    _lv_out = None
    # the isotope-contradiction guard on the merged ledger (isoguard.guard_merged): an
    # Assigned row whose POOLED pair the levels' own isotope facts contradict (13C count,
    # an absent own 34S / 37Cl line, a 34S / 37Cl line it cannot explain) gets the note, and in
    # the 'demote' mode is Candidate ('note', the default, keeps the tier). The per-file guard
    # (stage isotope_guard) already noted / held the files' rows before the vote; this reads the
    # facts of every file together
    merge_gates["isotope_guard"] = _merged_isotope_guard(merged, levels, merge_ledgers, cfg, log=log)
    # S4: the HC2 envelope record (records only; tables/envelope_record.csv)
    if hc_written is not None:
        try:
            _HC.write_envelope(TAB, _HC.envelope_record(hc_table, hc_written["ev"], hc_written["row_detail"]))
        except Exception as e:  # noqa: BLE001 -- a records table never fails a finished batch
            log(f"[halclusters] WARNING tables/envelope_record.csv not written: {type(e).__name__}: {e}")
    hc_written = None
    # the episode evidence (episode_evidence.judge; only in a batch with episode files): an episodic
    # reading in <= 3 files is judged on its episode's own spectra -- Assigned from that episode only
    # when its mass, its isotope lines, its alias rivals, no hold and a second fact all say so
    ee_table = None
    if "episode" in merged.columns:
        _win = {str(st_.get("sample_id")): ((st_.get("degeneracy_cal") or {}).get("mu"),
                                            (st_.get("degeneracy_cal") or {}).get("sigma"))
                for st_ in per_stats if isinstance(st_.get("degeneracy_cal"), dict)}
        _edg = {str(st_.get("sample_id")): st_.get("noise_edge_cps") for st_ in per_stats}
        ee_table, merge_gates["episode_evidence"] = _EE.judge(
            merged, merge_ledgers, ts_annot if ts_annot is not None else ts_peaks, windows=_win, edges=_edg,
            adducts=list(prof.adducts or []), labelled=any("^N" in str(a) for a in (prof.adducts or [])),
            levels=levels, tol_ppm=float(getattr(scale, "merge_ppm", tol_ppm)), exempt=frozenset(curated or ()),
            orbitrap=(cfg.instrument_class == "orbitrap"), mode=episode_evidence,
            guard_gate=_guard_gate(per_stats, merge_gates.get("isotope_guard")), log=log)
    klass, r200 = _instrument_of(rp)
    ev_summary = {
        "scale": f"peaky {EV.SCALE_RELEASE}",
        "instrument": {"class": klass, "r200": r200},
        "pooled": EV.summarize(levels["evidence_level"]) if len(levels) else {},
        "merged": EV.summarize(merged["evidence_level"]) if len(merged) else {},
        "per_stage": ({str(s_): EV.summarize(merged.loc[merged["stage"] == s_, "evidence_level"])
                       for s_ in sorted(merged["stage"].dropna().astype(str).unique())}
                      if len(merged) and "stage" in merged.columns else {}),
        "n_pairs": int(len(levels)),
        "n_unstamped": int(merged["evidence_level"].isna().sum()) if len(merged) else 0,
        "side_channels_locked": bool(EV.SIDE_CHANNELS_LOCKED),
        "unlocked": sorted(EV.UNLOCKED),
        # the --corroborate sources: what fed the vote's cross set, and the
        # other-source partners each Orbitrap-class run dir gave
        "n_corroborate": int(len(cross)), "cross_source": cross_sources,
        # --cross-set-strict (recorded only when on): the switch, every member a strict partner gave (records per
        # source, and the distinct neutrals), the neutrals sources it did not judge gave, by name
        **({"cross_set_strict": {"on": True, "scope": strict_scope, "n_members": len(cross_members),
                                  "n_member_neutrals": len({m["neutral"] for m in cross_members}),
                                  "members": cross_members, "n_dropped": len(cross_dropped),
                                  "n_dropped_neutrals": len({d["neutral"] for d in cross_dropped}),
                                  "dropped": cross_dropped, "unclassed_sources": cross_unclassed,
                                  "n_not_judged_neutrals": len({d["neutral"] for d in cross_not_judged}),
                                  "members_not_judged": cross_not_judged, "list_roles_used": cross_roles}}
           if cross_set_strict else {}),
        "partners": partner_counts,
        # a TOF's same-air partner (a TOF-class --corroborate run dir): the axis registration it gave the levels
        "same_air": ({"partner": same_air.name, "reagent": same_air.reagent, "registered": same_air_record}
                     if same_air is not None and klass == "tof" else None),
        "amine_r_min": float(amine_r_min),
        "neutral_pairs": _NP.summary(pairs_table, _pair),
        "label_twins": _LT.summary(twins_table, prof),
        "iso_checks": _IC.summary(iso_table, rp, klass=cfg.instrument_class),
    }
    log(f"[assign_batch] evidence levels (peaky {EV.SCALE_RELEASE}) over {len(level_ledgers)} pooled "
        f"file(s), instrument class {klass or 'unknown'}: {ev_summary['pooled']} "
        f"({ev_summary['n_pairs']} neutral/adduct pairs); {ev_summary['n_unstamped']} merged row(s) "
        f"without a pooled pair -> tables/evidence_levels.csv (written again with merged_tier beside the "
        f"merged ledger)")
    # an Orbitrap-class batch none of whose files calibrated the degeneracy window
    # (a sparse peak table: too few isotope-backed core rows) has no level at all --
    # said once for the run, in the summary, the console and the report, not only
    # row by row in the evidence column
    levels_na_reason = (EV.levels_not_assessed_reason(levels["evidence"], levels["evidence_level"])
                        if len(levels) and {"evidence", "evidence_level"} <= set(levels.columns) else None)
    if levels_na_reason and pool_state["pool"] is not None and pool_state["pool"].cal is None:
        # ... and the batch-pooled core (calpool) could not stand in: say why
        levels_na_reason += (" A core pooled over the batch's files was tried and not used: "
                             f"{pool_state['pool'].reason}.")
    if levels_na_reason and file_state["reason"]:
        # ... nor the calibration file (--tier-calibration): say why
        levels_na_reason += f" A calibration file was given and not used: {file_state['reason']}."
    if levels_na_reason:
        log(f"[assign_batch] WARNING: {levels_na_reason}")
    # the claim each level supports, tallied beside the tier (never read off it)
    claims_summary = _claims_summary(merged, levels)
    log("[assign_batch] claims (merged): "
        + " | ".join(f"{k} {claims_summary['merged'][k]}" for k in EV.CLAIM_KEYS))
    # ion-only rows (the `ion_only` stage): merged rows carrying the link, the
    # per-file rows behind them, and the files that hold any -- so the bucket
    # is on record beside the tiers it is deliberately kept apart from
    _io_merged = int(merged["ion_only_of"].notna().sum()) if len(merged) and "ion_only_of" in merged.columns else 0
    _io_files = {sid: int(EV.is_ion_only(fr).sum()) for sid, fr in level_frames.items()}
    ion_only_summary = {
        "channels": list(getattr(cfg, "ion_only_channels", None) or ()),
        "merged": _io_merged,
        "per_file_rows": int(sum(_io_files.values())),
        "n_files_with": int(sum(1 for v in _io_files.values() if v)),
        "merged_levels": (EV.summarize(merged.loc[merged["ion_only_of"].notna(), "evidence_level"])
                          if _io_merged else {}),
    }
    if ion_only_summary["channels"]:
        log(f"[assign_batch] ion-only rows: {_io_merged} merged ({ion_only_summary['per_file_rows']} "
            f"per-file rows in {ion_only_summary['n_files_with']} of {len(_io_files)} files) on "
            f"{ion_only_summary['channels']}")
    # The TOF mass-only flag (assignment/mass_only.py): on a TOF-class run, every
    # Assigned reading that no attached isotope line speaking for the neutral supports
    # in any of its Assigned files is FLAGGED -- `mass_only` + a short reason on
    # the merged row, never a tier or a level: a decoy-measured fact about what
    # the reading rests on (the formula space saturates with m/z on a TOF), kept
    # visible instead of hiding what makes it at high masses. Read off the same
    # per-file ledgers the levels pooled; the class is the batch width model's,
    # else the files' scoring class. The columns exist on every run (empty off a TOF).
    from peaky.assignment import mass_only as _MO
    tof_flag = _MO.flag_merged(
        merged, level_ledgers,
        klass=_MO.instrument_class(resolution=rp, instrument_types=[(s_ or {}).get("instrument_type")
                                                                    for s_ in scorings.values()]),
        threshold=_MO.flag_mz(_cfg), halogen=level_summary["reagent_halogen"], resolution=rp, log=log)
    level_ledgers = level_frames = None     # the levels' inputs: read up to the flag above, not through the non-analyte rules
    _release_heap()
    # the bright lines no batch output explains (unidentified.build): every per-file row
    # bright in its file that ends unexplained, an isotope child / artifact whose parent
    # the merged ledger does not hold Assigned, or an M0 row the vote dropped -- binned by
    # m/z, with why; written for every run (header only when none)
    try:
        unident = _UN.build(merge_ledgers, per_stats, merged, drops=vote_drop_table, ts=ts_annot,
                            tol_ppm=float(getattr(scale, "merge_ppm", tol_ppm)), offsets=offsets,
                            axis_info=axis_info, resolution=rp)
    except Exception as e:  # noqa: BLE001 -- a diagnostic table never fails a finished batch
        log(f"[assign_batch] WARNING tables/unidentified.csv not built: {type(e).__name__}: {e}")
        unident = _UN.empty_table()
    merge_ledgers = None        # the merge's per-file views: unidentified.build is their last reader
    _release_heap()
    unident_path = _UN.write(unident, TAB)
    vote_drop_table.to_csv(os.path.join(TAB, "vote_drops.csv"), index=False)
    unident_summary = _UN.summary(unident, vote_drop_table)
    log(f"[assign_batch] unidentified bright lines: {unident_summary['rows']} "
        f"({unident_summary['by_why']}); vote drops {unident_summary['vote_drops']} -> "
        f"tables/{os.path.basename(unident_path)}, tables/vote_drops.csv")
    # non-analyte rules (batch/r3.py): the non-analyte lines of the final stamp (new origin columns on
    # unknown peaks only), the stamped-series budget, the unassigned traces and the ratio
    # test's calibration -- no ledger row, role, ion formula or tier changes
    try:
        from peaky.batch import r3 as _R3
        ts_annot = _R3.finish(TAB, ts_annot, rp, prof.name, sigma_ppm=getattr(scale, "sigma_ppm", None), log=log,
                              orbitrap=rp is not None and _IC.batch_class(rp, cfg.instrument_class) == "orbitrap")
        if res_m.get("offtrack") is not None:
            res_m["offtrack"].to_csv(os.path.join(TAB, "stamp_offtrack.csv"), index=False)
    except Exception as e:  # noqa: BLE001 -- a diagnostic table never fails a finished batch
        log(f"[assign_batch] WARNING the post-merge tables were not written: {type(e).__name__}: {e}")
    from peaky.assignment.levels import axis as _AX    # tables/axis_bound.csv; the F2 note on a TOF batch's rows
    merged, axis_bound = _AX.batch_outputs(merged, levels, level_summary, axis_info, ts_annot, TAB, log=log)
    # the final merged rows that share an identity (the merge window cut one ion in two, or a re-read
    # landed on another row's identity): marked, never joined -- after every step that relabels or
    # removes a merged row, before the tables are written
    merged, merge_gates["dup_identity"] = mark_dup_identities(merged, resolution=rp, log=log)
    # the final merged tier beside the pooled tier in the evidence table (merged_tier), and every tier
    # changed after the last stamp on the stamped series -- the tier label only, row by row; no level
    # and no other stamp column changes
    _lv_table, tier_refresh = final_levels_table(_lv_table, _tiers_at_levels, merged)
    _lv_table.to_csv(os.path.join(TAB, "evidence_levels.csv"), index=False)
    _lv_table = _tiers_at_levels = None
    tier_refresh.update(n_stamped_peaks_retiered=0, n_identities_same_stamp_position=0)
    if ts_annot is not None:
        tier_refresh["n_stamped_peaks_retiered"] = refresh_stamped_tiers(ts_annot, merged, stats=tier_refresh)
    merge_gates["tier_refresh"] = tier_refresh
    log(f"[assign_batch] tables/evidence_levels.csv rewritten with the final merged tier (merged_tier): "
        f"{tier_refresh['n_pairs_tier_changed']} pair(s) whose merged tier changed after the levels, "
        f"{tier_refresh.get('n_stamped_peaks_retiered', 0)} stamped peak(s) re-tiered")
    merged.to_csv(os.path.join(out_dir, "merged_ledger.csv"), index=False)
    # the isotope-led search (batch/isoled.py; $PEAKY_ISOTOPE_LED, off by default: then nothing runs): on, it
    # adds record columns and writes tables/isotope_led*.csv / .json only -- never the merged ledger, the level
    # tables or batch_summary
    from peaky.batch import isoled as _IL
    _IL.batch_hook(TAB, out_dir, ts_annot, resolution=rp, polarity=prof.polarity,
                   sigma_ppm=getattr(scale, "sigma_ppm", None),
                   responses=_IL.file_responses({"per_file": per_stats}), log=log)
    jitter.to_csv(os.path.join(TAB, "jitter.csv"), index=False)
    # the reagent-water rungs and the merged readings they displaced (always written:
    # a stable artifact set; header only when the profile declares no water cores)
    res_m["reagent_water"].to_csv(os.path.join(TAB, "reagent_water.csv"), index=False)
    if res_m.get("source_ions") is not None and len(res_m["source_ions"]):
        res_m["source_ions"].to_csv(os.path.join(TAB, "source_ions.csv"), index=False)
    # the isotopologue rows the merged ledger gave to their parent, and the mixed /
    # exempt lines it only noted (always written: header only when none)
    res_m["isotopologue"].to_csv(os.path.join(TAB, "isotopologue_rows.csv"), index=False)
    res_m.get("sideband", _SB.empty_table()).to_csv(os.path.join(TAB, "sideband_holds.csv"), index=False)
    if ee_table is not None:
        # the episode evidence and the plume-solvent clusters (a batch with episode files only)
        ee_table.to_csv(os.path.join(TAB, "episode_evidence.csv"), index=False)
        res_m.get("solvent_clusters", _EE.empty_clusters()).to_csv(os.path.join(TAB, "solvent_clusters.csv"),
                                                                    index=False)
    # the FINAL per_file/_batch_ts.parquet (in parallel mode this overwrites the raw
    # worker-transfer copy)
    if ts_annot is not None:
        _series_with_attrs(ts_annot, ts_attrs).to_parquet(os.path.join(pfdir, "_batch_ts.parquet"))
        _n_ass = int(ts_annot["neutral_formula"].notna().sum())
        _n_ion = int(ts_annot["ion_formula"].notna().sum())
        log(f"[assign_batch] _batch_ts.parquet: {len(ts_annot)} peaks, {_n_ass} "
            f"({_n_ass / max(len(ts_annot), 1):.0%}) matched to an assigned "
            f"formula/channel, {_n_ion} ({_n_ion / max(len(ts_annot), 1):.0%}) "
            f"to a known ion incl. reagent/isotope (window +-{stamp_tol:g} ppm around "
            f"each ion's trace centre)")
        # one-to-one guarantee: each (sample, ion) is stamped on at most ONE peak,
        # so a downstream groupby(formula, adduct) sees one trace per sample. The
        # shoulder/split peaks that lost are kept, unstamped, flagged dup_candidate.
        _n_dup = int(ts_annot["dup_candidate"].sum())
        if _n_dup:
            _ions = ts_annot.loc[ts_annot["dup_candidate"], "mz"].round(3).nunique()
            log(f"[assign_batch] one-to-one: {_n_dup} near-duplicate peak(s) at "
                f"~{_ions} m/z left unstamped (flagged dup_candidate) so no ion is "
                f"stamped twice in one sample")
        # what explained the stamped peaks: analytes, per-file-observed ions and
        # predicted satellites are counted apart, so the predicted share is
        # auditable and the observed figures compare with earlier runs; plus one
        # audit row per predicted line that had a candidate peak (samples judged /
        # passed, whether the track was kept, peaks stamped), always written for a
        # stable artifact set. These figures describe the FINAL stamp (cover +
        # residual files); the residual stage read the cover's.
        _tracks = res_m.get("predicted_tracks")
        if _tracks is None:
            _tracks = pd.DataFrame(columns=_TS.PRED_TRACK_COLS)
        _tracks.to_csv(os.path.join(TAB, "predicted_satellites.csv"), index=False)
        _role = ts_annot["role"].astype(object)
        _src = ts_annot["stamp_source"].astype(object)
        _pred_rows = dict(res_m.get("predicted_rows") or {})
        _judged = _tracks["judged"].astype(bool) if len(_tracks) else pd.Series(dtype=bool)
        _kept = _tracks["kept"].astype(bool) if len(_tracks) else pd.Series(dtype=bool)
        _rej = _tracks[_judged & ~_kept] if len(_tracks) else _tracks
        trace_info["stamp"] = {
            "n_peaks": int(len(ts_annot)),
            "n_M0": int((_role == "M0").sum()),
            "n_reagent": int((_role == "reagent").sum()),
            "n_artifact": int((_role == "artifact").sum()),
            "n_iso_observed": int(((_role == "iso_child") & (_src == "observed")).sum()),
            "n_iso_predicted": int((_src == "predicted").sum()),
            "n_dup_candidate": int(ts_annot["dup_candidate"].sum()),
            # the predicted lines as TRACKS: how many carry a stamp, how many the
            # coherence rule could judge, how many it rejected, and the
            # per-sample passes those rejections discarded
            "n_tracks_predicted_stamped": int((_tracks["n_stamped"] > 0).sum()) if len(_tracks) else 0,
            "n_tracks_judged": int(_judged.sum()),
            "n_tracks_rejected": int(len(_rej)),
            "n_samples_rejected": int(_rej["n_pass"].sum()) if len(_rej) else 0,
            "track_min_n": _TS.PRED_TRACK_MIN_N,
            "track_min_share": _TS.PRED_TRACK_MIN_SHARE,
            "predicted_rows": _pred_rows,
        }
        _st = trace_info["stamp"]
        log(f"[assign_batch] satellites: {_st['n_iso_observed']} peak(s) on tracks the "
            f"per-file ledgers claimed, {_st['n_iso_predicted']} on PREDICTED lines "
            f"({_st['n_tracks_predicted_stamped']} tracks; {_pred_rows.get('n_predicted', 0)} "
            f"predicted rows for {_pred_rows.get('n_parents', 0)} parents; "
            f"{_pred_rows.get('n_superseded_observed', 0)} superseded by an observed "
            f"satellite, {_pred_rows.get('n_superseded_track', 0)} by a known track); "
            f"coherence rule: {_st['n_tracks_rejected']} of {_st['n_tracks_judged']} judged "
            f"track(s) rejected, {_st['n_samples_rejected']} per-sample pass(es) discarded "
            f"-> tables/predicted_satellites.csv")

    if residual:
        # the record of the second stage, beside the cover's (`selection` is our
        # own dict: a caller's selection_meta was copied above)
        selection["residual"] = residual_meta
        selection.setdefault("units", {})["residual"] = residual_meta.get("unit")
    # the side channels the files OPENED (each file's stats carries its own list),
    # unioned in file order, and how many files opened each
    side_opened: list = []
    side_files: dict = {}
    for x in per_stats:
        for a in (x.get("side_channels") or ()):
            if a not in side_opened:
                side_opened.append(a)
            side_files[a] = side_files.get(a, 0) + 1
    if any(x.get("acid_clusters") for x in per_stats):
        _acr = [x["acid_clusters"] for x in per_stats if x.get("acid_clusters")]
        log(f"[assign_batch] acid-cluster side channel {_acr[0]['channel']}: gate open in "
            f"{sum(1 for r in _acr if r.get('open'))} of {len(_acr)} files, acted in "
            f"{sum(1 for r in _acr if r.get('acted'))}; {sum(int(r.get('committed') or 0) for r in _acr)} "
            f"committed, {sum(int(r.get('relabelled') or 0) for r in _acr)} relabelled")
    if side_opened:
        log(f"[assign_batch] side channels opened: "
            + ", ".join(f"{a} ({side_files[a]} of {len(per_stats)} files)" for a in side_opened))
    _centres = scoring_centres(scorings)
    if axis_info.get("edge_carry"):
        log(f"[assign_batch] axis edge carry: "
            f"{sum(int((x.get('axis_edge_carry') or {}).get('m0_carried', 0)) for x in per_stats)} committed "
            f"M0 rows outside the model's scope judged at its edge, in "
            f"{sum(1 for x in per_stats if x.get('axis_edge_carry'))} of {len(per_stats)} files")
    log("[assign_batch] scoring centres: "
        + ", ".join(f"{n} {src}" for src, n in _centres["by_mu_source"].items())
        + (f"; self-centred: " + ", ".join(f"{s} {v:+.2f} ppm" for s, v in _centres["self"].items()
                                           if v is not None) if _centres["self"] else ""))
    summary = {
        "reagent": prof.name, "label": prof.label, "context": context,
        # the context profile's run-level switches ({} = the named context as is)
        "context_flags": context_flags,
        # the context's element budget binds every proposer (passes 4 / 6 / 7 and the
        # element-evidence backstop; ContextProfile.hard_element_budget)
        "hard_element_budget": hard_element_budget,
        # what the run's record cannot say on its own (a list of {'what',
        # 'message', ...}; [] when nothing): a trace-first batch's files that ran
        # with other context switches than `context_flags`
        "warnings": run_warnings,
        # the NOx-skeleton tier cap (null when the batch reads no skeletons): the
        # merged rows whose reading a file capped / noted, and the per-file totals
        "nox_skeleton_gate": ({**nox_skeleton_merged,
                               "files_capped": int(sum((s_.get("nox_skeleton_gate") or {}).get("capped", 0)
                                                       for s_ in per_stats)),
                               "files_noted": int(sum((s_.get("nox_skeleton_gate") or {}).get("noted", 0)
                                                      for s_ in per_stats))}
                              if context_flags.get("nox_skeleton")
                              # a trace-first batch records no switches, but its residual files read the skeleton
                              or any(s_.get("nox_skeleton_gate") is not None for s_ in per_stats) else None),
        # the side channels the run asked for (`side_channels_requested`, from
        # `side_channels_source`) and the run-level union the files actually opened
        # (`side_channels`; per file: per_file[].side_channels, files per channel:
        # `side_channels_files`) -- a decoy arm opens what this records
        "side_channels": side_opened,
        "side_channels_files": side_files,
        "side_channels_requested": list(cfg.side_channels or ()),
        "side_channels_source": side_source,
        # the acid-cluster side channel (assignment/acid_clusters.py): opened per file
        # on the file's own evidence (per_file[].acid_clusters: obs, decoys, siblings,
        # spec, open, acted, what it committed / relabelled); this is the run's pool.
        # null = not requested. An acting file also lists it in side_channels above
        "acid_clusters": _AC.run_summary(per_stats, cfg.side_channels, side_source, merged),
        # the reagent halogen of the profile's declared channels (C43): what the
        # pooled pair facts read, and what a post-hoc re-level of this run reads
        "reagent_halogen": level_summary["reagent_halogen"],
        "batch_name": batch,
        "selection": selection,
        "trace_first": trace_sample.summary() if trace_sample is not None else None,
        "admission": occ_info,
        # the batch-derived brightness floor (empty when the multiple was pinned
        # by a flag / cfg / profile, or could not be derived): the transient share
        # per grid multiple and the one chosen
        "gate": {**gate_info, **({"tof_error": tof_error_rec} if tof_error_rec is not None else {})},
        # the trace reconciliation of the merged ledger (empty without a TS)
        "traces": trace_info,
        # the trace-label order asked for (run's trace_label_order; traces.trace_label_order is the one that ran)
        "trace_label_order": trace_label_order,
        "n_files": len(sample_ids), "sample_ids": sample_ids,
        # the gate actually used, and where the multiple came from (a
        # profile-supplied value reads differently from the package default);
        # the resolved cps gate per file is in per_file[].height_gate_cps.
        "height_cutoff_x_edge": x_edge,
        "height_cutoff_x_edge_source": x_edge_source,
        # C46: the median of the files' own detection edges, the footing of the
        # tier pass's counting-detector floor (per file: tof_assign_floor_cps)
        "noise_edge_batch_cps": getattr(cfg, "noise_edge_batch_cps", None),
        "tol_ppm": tol_ppm, "offsets_ppm": offsets,
        # the batch's m/z axis against the reagent's reference ions, and the
        # correction applied to it before the cover was picked (measure_axis)
        "mass_axis": axis_info,
        "pattern_scoring": scorings,
        # where each file's scoring centre came from (its snapshot's mu_source),
        # counted, and the files that measured their own (selfcentre.py)
        "scoring_centres": _centres,
        # which scorer judged the candidates: 'local' (in-process, the default) or
        # 'server' (match_compounds; PEAKY_LOCAL_SCORING=0) -- the report's Methods name it
        "scorer": "local" if IO._local_scoring_enabled() else "server",
        # the batch's mass scale (traces.MassScale): the measured per-ion scatter
        # and the merge / stamping windows sized from it (tol_ppm above is the
        # BINNING tolerance and the floor of both; unmeasured, both equal it)
        "mass_scale": (scale if scale is not None
                       else TR.MassScale(tol_ppm=float(tol_ppm))).as_dict(),
        "merged_M0": int(len(merged)),
        # the width model the per-file resolvability stamp used (None = not stamped)
        # and the per-file M0 class counts summed over the files
        "resolution": rp.as_dict() if rp is not None else None,
        "resolvability": _sum_counts(x.get("resolvability") for x in per_stats),
        "merged_tiers": merged["tier"].value_counts().to_dict() if len(merged) else {},
        # "in all files" = in every file that SEARCHED the ion: a targeted file never searched the others
        # (align's n_files_searched); a run without targeted files divides by the batch's files as before
        "n_in_all_files": (int((merged["n_files"] == (merged["n_files_searched"] if "n_files_searched" in merged.columns
                                                      else len(sample_ids))).sum()) if len(merged) else 0),
        "n_single_file": int((merged["n_files"] == 1).sum()) if len(merged) else 0,
        "formula_disagreements": int((~merged["formula_agree"]).sum()) if len(merged) else 0,
        # ... of which clusters where the files named DIFFERENT IONS (the rest are
        # two labels of one ion, e.g. the reagent-N isobar)
        "ion_disagreements": int((~merged["ion_agree"]).sum()) if len(merged) else 0,
        # the batch-level re-reads applied to the merged ledger (positive mode):
        # what the reagent-N pass and the ammonium/amine gate each did, so the
        # counts are on record and not only in the log
        "merge_gates": merge_gates,
        # the episode evidence's mode (episode_evidence.MODES; --episode-evidence), recorded whether or
        # not the batch had an episode file (the run manifest reads it: pipeline._switch_record)
        "episode_evidence_mode": episode_evidence,
        # the isotope-contradiction guard's mode (isoguard.MODES; --isotope-guard, PassConfig.isotope_guard: the
        # run manifest's fingerprinted `config` holds it too), beside the other merge-side mode
        "isotope_guard_mode": _IG.mode_of(cfg),
        # the bright unidentified lines (tables/unidentified.csv): `unidentified_bright` the row
        # count (a later drop to 0 shows), `unidentified` by why + the vote-drop counts
        "unidentified_bright": int(unident_summary["rows"]),
        "unidentified": unident_summary,
        "unassigned_record": _UR.status(TAB),     # tables/unassigned_record.json (ran / counts / error)
        "plausibility": summary_plaus,
        "plausibility_audit_rows": n_audit,
        # the evidence levels (docs/EVIDENCE_LEVELS.md): pooled = one count per
        # (neutral, adduct) pair over the pooled files; merged = per merged row;
        # per_stage = merged rows by cover / residual; over the levels and the
        # reagent / NA buckets
        "evidence_levels": ev_summary,
        # the claim each level supports (identified / neutral / ion / tentative +
        # the reagent and not-assessed buckets), merged / pooled / per stage / per tier
        "claims": claims_summary,
        # why the scale assessed nothing on this run (no file calibrated), else null
        "levels_not_assessed_reason": levels_na_reason,
        # the mass axis's bound per m/z (levels.axis; tables/axis_bound.csv)
        "axis_bound": axis_bound,
        # where each file's tier calibration came from (its own core, the batch's
        # pooled core, none): the batch's weakest in one word, the files per
        # source, and the pooled core itself (assignment/calpool.py; null when
        # every file calibrated alone and no pool was built)
        "tier_calibration": {
            "source": _tier_cal_source(per_stats),
            "files": {k: sum(1 for x in per_stats if x.get("tier_calibration") == k)
                      for k in ("per_file", "pooled", "none")
                      + (("campaign", "lent") if _cal_record else ())},
            "pool": (dict(pool_state["pool"].record(), retiered_files=dict(pool_state["files"]))
                     if pool_state["pool"] is not None else None)},
        # where the evidence levels' windows came from (assignment/calfile.py): the
        # batch's weakest file source in one word (per_file / pooled / campaign /
        # lent / none), the files per source, and the calibration file given with
        # --tier-calibration (sha256, source runs, width; how the batch read it and
        # why not; the files it was lent to), null when none was given
        "levels_calibration": _levels_calibration(per_stats, _cal_record, file_state, cfg),
        # the ion-only bucket (the `ion_only` stage): channels opened, merged rows
        # carrying an `ion_only_of` link, per-file rows behind them, files holding
        # any, and their merged levels
        "ion_only": ion_only_summary,
        # the TOF mass-only flag (assignment/mass_only.py): the class it keyed on,
        # whether it ran, the m/z threshold of its two reasons, and the Assigned /
        # flagged counts below and at or above it (tier and level unchanged)
        "tof_flag": tof_flag,
        # the TOF M+1 models the files' 13C clamps and scorers read (tof_m1.py; null off a TOF batch)
        "tof_m1": _tof_m1_summary(per_stats),
        "reflists_active": RL.active_versions(reflists_active),   # [(id, data_version)]
        # how the lists were activated: {tags, matched: {tag: [[field, keyword]]},
        # active: [[id, version, how]]} (the evidence level's context source)
        "reflists_context": rl_context,
        # the pinned record of each list the run read (id, version, sha256, roles,
        # pinned, how activated): what run_manifest.json carries as `lists`
        "lists": RL.lists_record(reflists_active, rl_record),
        # the lists' assignment-time roles (the --list-roles switch) and which active lists acted
        "list_roles": _list_roles_record(reflists_active, cfg),
        # the name universe and the level options the levels read (levels.universe / naming)
        **_universe_summary(),
        # the HC0 read (batch/halclusters.py) with the run's live halogen-cluster switch state; no key on a TOF or a
        # trace-first batch (nothing of it runs there)
        **({"halclusters": hc_summary} if hc_summary is not None else {}),
        "amine_r_min": float(amine_r_min),
        "per_file": per_stats,
        # RUN-TIME metadata, not material data: how long the assignment actually
        # took, alongside the n_jobs that produced it (a duration is meaningless
        # without it). Safe to keep here -- batch_summary.json is a counts/offsets
        # file and is NOT part of the reproducibility fingerprint, which hashes
        # merged_ledger.csv and the input TS (see reporting/provenance.py).
        "elapsed_s": round(time.time() - t_start, 1),
        "n_jobs": n_jobs,
    }
    n_ep = int(n_episode_files or 0)
    if residual or n_ep:
        # files per stage, and the ions each stage brought in (`stage` column). The
        # episode stage's files are assigned with the cover's (their ions read `stage`
        # = cover) but counted apart here, so its yield is readable; the key is there
        # only when the stage added a file (a batch without one keeps its summary)
        n_tu = len(topup_new)
        summary["n_files_by_stage"] = {STAGE_COVER: int(n_cover - n_ep),
                                       **({SS.ROLE_EPISODE: n_ep} if n_ep else {}),
                                       **({STAGE_RESIDUAL: int(len(sample_ids) - n_cover - n_tu)} if residual else {}),
                                       **({_TU.TOPUP_STAGE: n_tu} if n_tu else {})}
    if residual:
        summary["merged_by_stage"] = (merged["stage"].value_counts().to_dict()
                                      if len(merged) and "stage" in merged.columns else {})
    with open(os.path.join(out_dir, "batch_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    log(f"[assign_batch] DONE: {summary['merged_M0']} merged M0 "
        f"({summary['merged_tiers']}); {summary['n_in_all_files']} in all files, "
        f"{summary['n_single_file']} single-file, "
        f"{summary['formula_disagreements']} formula disagreements")
    # the DONE line above is parsed by the progress panel (progress.RE_ASSIGN_DONE)
    # and pinned by tests/test_progress.py, so the ion split goes on its own line
    log(f"[assign_batch] disagreements: {summary['ion_disagreements']} between different "
        f"ions, {summary['formula_disagreements'] - summary['ion_disagreements']} two "
        f"labels of one ion (see ion_agree / alternatives on the merged ledger)")
    if residual:
        # ... and so does the residual stage's yield
        log(f"[assign_batch] residual stage: {summary['n_files_by_stage'][STAGE_RESIDUAL]} "
            f"file(s), {summary['merged_by_stage'].get(STAGE_RESIDUAL, 0)} ion(s) it alone holds")
    log(f"[assign_batch] assigned {len(sample_ids)} samples in "
        f"{summary['elapsed_s']:.1f}s (n_jobs={n_jobs})")
    IO.clear_axis_correction(axis_ids)     # the correction belongs to this run only
    # (the batch S/N verdict and the HC0 worker state this run set are cleared by _clears_batch_snr_verdict and
    # _clears_hc0_state, on any exit)
    return {"profile": prof, "context": context, "sample_ids": sample_ids,
            "per_file": per_file, "offsets": offsets, "merged": merged,
            "jitter": jitter, "summary": summary, "out_dir": out_dir,
            "evidence": levels,
            "residual_samples": rsel, "stages": dict(stages),
            # the pooled episode stage's picks (episode_groups=; None when it did not run or picked none)
            "episode_samples": pool_episode_sel,
            # the evidence top-up's new picks (role 'topup', with their lines) and its re-run files' lines
            # (None / {} when it did not run or picked none)
            "topup_samples": topup_sel, "topup_reruns": dict(topup_reruns),
            # the time series every stage read (axis-corrected, with AXIS_COL, when
            # summary['mass_axis']['applied']); the pipeline's cluster and Van
            # Krevelen figures read it; with the attrs it was handed
            "ts_peaks": _series_with_attrs(ts_peaks, ts_attrs)}
