"""passes.config — split from the former passes.py monolith."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from peaky.assignment import masscal
from peaky.chem import sidelobes as _SL


__all__ = [
    "PassConfig",
    "noise_edge",
    "DEFAULT_HEIGHT_CUTOFF_X_EDGE",
    "AUTO_HEIGHT_CUTOFF_X_EDGE",
    "is_auto_x_edge",
]

NOISE_EDGE_Q = 0.01   # the sample's noise edge = this quantile of its picked heights

# The PACKAGE default height gate, as a multiple of the sample's noise edge, and
# the only home for that number: `PassConfig.height_cutoff_x_edge_resolved`
# below and `profiles.resolve_height_cutoff_x_edge` (the explicit > profile >
# default fallback) both read it, so the two cannot drift apart.
# 1.0 = every picked peak but the bottom 1 % is a candidate. That is right where
# a picker that stops AT the noise edge leaves off (on an Orbitrap, rare real
# ions sit at 1-3x the edge, so raising it would discard them). A picker that
# picks INTO the noise wants more, which is what a reagent profile's own
# `height_cutoff_x_edge` supplies (see profiles.ReagentProfile).
DEFAULT_HEIGHT_CUTOFF_X_EDGE = 1.0

# The POLICY an unset multiple resolves to. "auto" = derive the multiple from the
# batch's own peaks (assignment/admission.derive_height_cutoff_x_edge: for a
# picker that leaves peaks well below its own 1st-percentile edge -- one that
# picks INTO the noise -- the smallest grid multiple whose brightness-admitted
# population is at most MAX_TRANSIENT_SHARE transient; a hard-threshold picker
# keeps DEFAULT_HEIGHT_CUTOFF_X_EDGE whatever its transient share). Without a
# batch table (a single-sample run) "auto" falls back to
# DEFAULT_HEIGHT_CUTOFF_X_EDGE. Measured on five batches: every Orbitrap mode
# stays at 1.0, a TOF lands at 5x (live sweep: recall flat from 5x up, precision
# optimum 8-12x).
AUTO_HEIGHT_CUTOFF_X_EDGE = "auto"


def is_auto_x_edge(value) -> bool:
    """True when `value` is the 'auto' policy token (case-insensitive)."""
    return isinstance(value, str) and value.strip().lower() == AUTO_HEIGHT_CUTOFF_X_EDGE


def noise_edge(heights, q: float = NOISE_EDGE_Q) -> float | None:
    """The sample's peak-picker detection edge: the `q` quantile (1st percentile)
    of its picked peak heights. This is the only height scale that transfers
    between instruments and modes -- measured 0.8 cps on a TOF, 9-11 cps on
    Orbitrap EasyIC modes, 140-180 cps on a urea 122-600 mode and 640-870 cps
    with the reagent ion in range (an ~1000x spread, stable to 2-16 % within one
    mode across weeks). Every height threshold in the passes is a multiple of it.
    None when there are no finite heights."""
    h = np.asarray(heights, dtype=float)
    h = h[np.isfinite(h)]
    if h.size == 0:
        return None
    return float(np.percentile(h, 100.0 * q))


@dataclass
class PassConfig:
    ppm: float = 1.0  # user m/z trust
    # Grid-enumeration tolerance. The measured instrument accuracy is
    # sigma~0.35 ppm (self-calibration), so 5 ppm was ~14 sigma and enumerated
    # a large candidate cloud the calibrated z-gate then rejected -- pure wasted
    # scoring (and bigger match_compounds requests that time out on a flaky
    # server). 3 ppm is still ~8 sigma: safely past local calibration drift,
    # but ~1.7x fewer candidates. Enumeration only (a formula never gridded
    # can never be scored); match_compounds keeps its 5 ppm window so it still
    # attributes real 29Si/81Br satellites, and the z-gate owns ppm rejection.
    search_ppm: float = 3.0  # grid enumeration tolerance
    # On a TOF-class run (instrument_class 'tof') the grid reaches at least this far: a weak TOF line's centroid
    # moves from file to file, and the truth-set lines of four field nitrate / bromide TOF batches sat within 2-3 ppm
    # of their own median in half the files, 6-9 ppm in 80 %, 11-18 ppm in 90 % -- a 3 ppm grid gave no candidate in
    # nearly half of them ("no candidate in box"). The z-gate still owns ppm rejection. None = the grid stays at
    # search_ppm (assign.run applies it once the class is known).
    tof_search_ppm: float | None = 8.0
    # Pass 3 runs in two halves: the profile's own contaminant families early,
    # and the families opened by DETECTED GKA series structure after passes
    # 4/5/7 (`pass3_series`). Series detection itself stays in the early half,
    # on the full residual, and is carried forward -- only the claim order
    # differs. False restores the single early pass-3 of <=0.8.x, which let an
    # evidence-opened family out-claim the better-evidenced later passes for the
    # same unexplained peaks; kept as an escape hatch and to A/B the change.
    pass3_series_late: bool = True
    # Height gate for the height-gated passes (ladders, siloxane, residual,
    # reflist rescue, isotope-satellite checks). Expressed as a MULTIPLE of the
    # sample's own noise edge (`noise_edge`: the 1st percentile of its picked
    # heights, stamped onto `noise_edge_cps` by assign.run) -- an absolute cps
    # value was a no-op on modes whose edge sits above it and blinded the passes
    # on modes whose edge sits far below it (EasyIC: 87 % of picked peaks under
    # the old 100 cps; TOF: 97 %). 1.0 = every picked peak but the bottom 1 % is
    # eligible.
    #
    # None = UNSET. Unset resolves to the AUTO policy on a batch (assign_batch
    # derives the multiple from the batch's own peaks and stamps the number here
    # before any sample runs) and to DEFAULT_HEIGHT_CUTOFF_X_EDGE without one; the
    # literal "auto" asks for that derivation explicitly (it outranks a profile's
    # number). Read the number in force through `height_cutoff_x_edge_resolved`,
    # never off the field.
    # The distinction matters: a reagent profile may carry a higher multiple for
    # its own peak picker, and `profiles.apply_height_cutoff_x_edge` treats a
    # multiple this config ALREADY carries as the caller's explicit choice, which
    # outranks the profile -- so a caller who deliberately asks for 1.0 against a
    # profile that says 5.0 must be distinguishable from one who asked for
    # nothing. A `0.0` default here would have been a value, not an absence.
    # `height_cutoff_cps` is an explicit ABSOLUTE override (offline callers /
    # tests); when set it wins. Read the resolved gate via `height_cutoff`.
    height_cutoff_x_edge: float | str | None = None
    height_cutoff_cps: float | None = None
    noise_edge_cps: float | None = None   # runtime: set per sample by assign.run
    # The batch's TYPICAL detection edge -- the median of its files' own
    # (assign_batch sets it once per batch; None on a single-sample run) -- and
    # the sample's instrument class ('orbi' / 'tof' / None, from its scoring
    # snapshot; assign.run sets it). Both runtime. The tier pass keys its
    # counting-detector floor on them (tiers.tof_assign_floor): a TOF M0
    # under k_detect x the batch's typical edge cannot be tier Assigned -- a
    # file whose own edge sits far under the batch's (a 5x lower total ion
    # count) otherwise lets handful-of-ions centroids through every gate.
    noise_edge_batch_cps: float | None = None
    instrument_type: str | None = None
    # The run's instrument CLASS for the class-gated stages: 'orbitrap', 'tof' or
    # None (unknown: those stages stay off). Runtime. A batch sets it once from its
    # resolved axis class (assign_batch._axis_class: a TOF roster wins over a width
    # model that reads Orbitrap-class); a single-sample run resolves it in assign.run
    # (`assign.instrument_class_of`). Distinct from `instrument_type`, which is the
    # scoring snapshot's raw label ('orbi' / 'tof' / None).
    instrument_class: str | None = None
    # The run's own analyte channels (assign.run: the declared / detected adducts
    # before any side channel joins). Runtime. Read by the TOF nitrate-cluster
    # relabel (passes.core._nitrate_cluster_reading), which reads an [M-H]-
    # winner as its [M+NO3]- cluster only where that cluster is a run channel.
    run_adducts: tuple = ()
    # The run's peak-width model (chem.resolution.Resolution; assign.run stamps
    # the one its `resolvability` stage reads, None without one). Runtime. The
    # commit contract's blend guard (satellites.LineGate) reads it on every
    # route: without it the guard assumes a conservative R(200) = 60k, ~3x the
    # measured FWHM of a 160-180k Orbitrap file, and reads a resolved neighbour
    # 2-6 mDa off a predicted line as a possible blend.
    width_model: object = None
    # True on trace-first's synthetic sample, whose heights are batch means over
    # traces, not one spectrum: stages that compare lines of ONE spectrum stay off.
    trace_sample: bool = False
    # The Orbitrap same-spectrum SIDE-LOBE GUARD (assignment/sidelobe_guard.py,
    # before pass 0): a weak peak `sidelobe_band_fwhm` parent widths beside a line
    # >= `sidelobe_ratio` x brighter of the SAME list, carrying an artifact
    # signature (own width < `sidelobe_narrow` x the file's typical, the
    # negative-lobe offset, or a mirror lobe), is marked 'artifact' and locked.
    # Runs only when instrument_class is 'orbitrap' and never on a trace sample.
    # The defaults are chem.sidelobes' constants (one source of truth).
    sidelobe_guard: bool = True
    # commit_winners attaches an arbitration winner's isotope lines only where the parent peak holds that
    # winner's ion formula, keeps a line attached in one commit_winners call on its first parent and takes the
    # lines in the order of their parent's eff_score (CLI --iso-child-owner). False: any M0 on the parent takes
    # them. Limits: it guards commit_winners' children loop only, and the kept-line set lives for ONE call, not
    # one pass: pass 3 calls commit_winners once per family and once per halogen set, and the ledger moves an
    # already attached line to a new parent without a word, so a line can still move between families within
    # pass 3 and between passes; the other attachers (residual's isotope-pair pass, the director routes,
    # siloxane, acid clusters, cleanup, postprocess) are not covered; a parent's own `isotopologues` list still
    # names every line scored for it. On, the single-file run's stats carry `iso_child_owner_counts`: the
    # children not attached, by first reason (already_taken, parent_not_m0, not_own_ion,
    # no_ion_parent_not_committed; passes.core.ISO_CHILD_OWNER_KEYS), summed over the file's calls.
    iso_child_owner: bool = False
    # Exact eff_score ties in arbitration and in commit_winners' commit order (CLI --stable-ties). Off, the order
    # among exactly equal scores is whatever the installed pandas / numpy quicksort gives (it can reorder exactly
    # tied rows even in small groups), so two environments can label a tied peak differently; on, a stable sort
    # lets the input order decide. Limits: it covers the three eff_score sorts in passes/core.py only; two other
    # score sorts keep the default sort, both on ion_score: cleanup.recover_isotope_gated's candidate order and
    # reflists.rescue_unexplained_by_reflist's base-line pick. On, the single-file run's stats carry
    # `stable_ties_counts`: the rows in an exact eff_score tie per sort (arbitrate and arbitrate_c13_resort
    # counted within one peak, commit_order over a call's winners) and their sum tied_rows
    # (passes.core.STABLE_TIES_KEYS); the counting decides nothing.
    stable_ties: bool = False
    sidelobe_ratio: float = _SL.SIDELOBE_RATIO
    sidelobe_band_fwhm: tuple = _SL.SIDELOBE_BAND_FWHM
    sidelobe_narrow: float = _SL.SIDELOBE_NARROW
    # Detection floor the post-run ISOTOPE AUDIT judges satellites against
    # (postprocess.audit_isotopes): "would this formula's 13C satellite be
    # comfortably visible?" and "is this measured satellite reliable?". None =
    # the resolved height gate (`height_cutoff`), which is right when the sample
    # IS a spectrum (the picker's floor and the gate share a footing). Set it
    # when the sample is a derived table whose heights sit on a different footing
    # -- batch-AVERAGED trace heights (absent = 0) compress every dim ion far
    # below the per-spectrum floor its satellite must clear to be picked at all,
    # so the gate (a multiple of the table's own 1st percentile) predicts
    # "visible" satellites that no spectrum could show, and the audit clears
    # genuine formulas. Give it the per-spectrum detection floor instead.
    audit_floor_cps: float | None = None
    # Mass gate of the pass-0 KNOWN-species commit (directors.run_pass0_known):
    # |ppm - prior_offset| must not exceed it. 2.0 is the Orbitrap ruling; on a
    # TOF whose weakly bound clusters sit systematically 7-11 ppm off theory,
    # raise it to the instrument's own displacement so iodic / sulfuric / MSA
    # clusters can commit (they are locked, so the calibrated gate never revisits
    # them -- keep the list-specific tolerance honest).
    pass0_ppm: float = 2.0
    # How far from parent + 1.00335 the isotope audit looks for the 13C satellite
    # (postprocess.audit_isotopes: the sweeper, the completeness check and its
    # halogen-twin fallback). 5 ppm is the Orbitrap ruling, where 13C and the +H
    # isobar of a neighbouring homolog are resolved. A ~4k-resolution TOF blends
    # the two into one M+1 peak whose apex can sit up to 4.5 mDa (25 ppm at m/z
    # 180) from the 13C position, so a 5 ppm search misses satellites that are
    # plainly there and clears the formula. Set it to the instrument's M+1 blend.
    audit_sat_ppm: float = 5.0
    # Orbitrap-class: the 13C completeness check counts a missing satellite as
    # evidence only when the line's PREDICTED S/N (the parent's own S/N x the
    # natural 13C share x the response) reaches this. The height gate it also
    # needs is ONE number per file (the 1st percentile of all picked heights),
    # but a composite file's windows have floors 2-14x apart: on a 2026 chamber campaign's
    # NH4+ composite the 131-436 window reports nothing below ~510 cps against a
    # 43 cps file edge, so a 13C line "10x the edge" is under that window's
    # floor and its absence says nothing. The S/N is local by construction (the
    # server's per-segment noise): over 3 campaign batches a CHO/CHON 13C line
    # is there 94-99 % of the time from a predicted S/N of 7-10, 0-5 % below 3
    # (the picker's floor). None = height gate only (TOF S/N is not usable).
    audit_min_snr13: float | None = 10.0
    # Persistence path of the admission gate (assignment/admission.py). This is
    # the KNOB: "auto" (default) = Otsu's split of the batch's (bimodal)
    # bin-occurrence distribution, 0.40-0.55 on every instrument measured; a
    # number is used as-is; 0 disables the path. The value the gate actually
    # compares against is the RESOLVED `occurrence_threshold` below (set per
    # run by admission.stamp_admission): a peak whose m/z bin holds a peak in
    # >= that fraction of the batch's spectra is eligible for formula search
    # even below the height gate. Noise does not recur at a fixed m/z; ions do.
    # Needs the batch occurrence table (a batch run passes it; a single-sample
    # run has none -> brightness only).
    occurrence_min: float | str = "auto"
    occurrence_threshold: float | None = None   # runtime: the resolved value, set per run
    # runtime: True once stamp_admission has resolved the knob against the batch.
    # It is what separates "the path resolved OFF" (threshold None, admit by
    # brightness only) from "this cfg was never stamped" (where `admissible`
    # still honours a numeric occurrence_min) -- without it a batch the resolver
    # switched off would be re-admitted by the raw knob at every gated site.
    occurrence_resolved: bool = False
    # THE BRIGHTNESS PATH of the admission gate (assignment/admission.py): a row whose
    # `brightness_sn` (the S/N the line scorer judges it at; assign.run stamps it with
    # sampling.ledger_brightness) reaches this is eligible whatever its height -- the
    # rule, every peak at S/N >= 5 in any spectrum is assigned. The value is
    # sampling.BRIGHT_SN (a test keeps the two equal); a batch sets its own bright bar
    # here; None switches the path off.
    admit_bright_sn: float | None = 5.0
    limit_per_peak: int = 25
    workers: int = 12
    # confidence thresholds (on the RAW min(ion,compound) score)
    tau_high: float = 0.90
    tau_good: float = 0.80
    tau_low: float = 0.70
    tau_suspect: float = 0.50
    complexity_cap: float = 0.20
    # (require_iso_for_high was removed: no code read it -- High always needs an observed isotope line,
    # core.confidence_label's n_iso >= 1; replay.rebuild_run_args skips the key in an old manifest)
    series_ppm: float = 3.0
    series_min_score: float = 0.60
    series_max_iter: int = 3  # iterative GKA: chain confirmed members as anchors
    # Pass 4 (residual explainer) acceptance policy: <=strict ppm on score
    # alone; up to pattern ppm ONLY with pattern evidence (confirmed isotope
    # partner / >=2 series anchors). DBE-only plausibility in pass 4.
    residual_ppm_strict: float = 1.0
    residual_ppm_pattern: float = 4.0
    residual_max_steps: int = 2
    # explicit ionization-mechanism ids for match_compounds. None = server
    # auto-selects the sample's configured channels; set by assign.run to the
    # sample's channels PLUS the side channels the run opened (`side_channels`)
    # so their adducts get scored too.
    mechanism_ids: list | None = None
    # enumeration: the local grid is the primary, reliable candidate source.
    # cheminfo is an optional best-effort enrichment (compound names) and is the
    # flaky/slow dependency, so it is OFF by default in the search path.
    use_cheminfo: bool = False
    # isotopologue gating: a heteroatom in the NEUTRAL must be backed by its
    # diagnostic isotope confirmed by Mascope, else the candidate is penalised.
    # Cl/Br satellites are large (always visible if real) -> strong penalty;
    # 34S is small (4.4%) -> softer penalty.
    het_iso_penalty_halogen: float = 0.30
    het_iso_penalty_S: float = 0.12
    # Si has a genuine, diagnostic 29Si(4.7%)+30Si(3.1%) M+1/M+2 pattern (a real
    # multi-Si siloxane confirms easily; a single-Si 29Si sits near the server
    # isotope floor). A bare-Si mass fit with NO confirmed satellite is almost
    # always a mass coincidence (PDMS/silanol formulas are dense in mass space),
    # so an unconfirmed Si takes a SOFT gate on top of the complexity prior --
    # sized like 34S, not the halogens, so a real-but-faint single-Si is not
    # nuked outright (the tiers-level Si demote is the belt-and-suspenders catch).
    het_iso_penalty_Si: float = 0.12
    # The reagent halogen (e.g. Br in Br-CIMS) is special: its heavy isotope in
    # the ION cannot prove the halogen sits in the NEUTRAL (covalent X(Br)[M-H]-
    # and Y.HBr.Br- / Y[M+Br]- aliases share the ion). Confirmation therefore
    # waives only the gate penalty, never the complexity prior, so the
    # adduct/cluster interpretation wins ties. Set by assign.run.
    reagent_element: str | None = None
    # Self-calibration mass gate (ROADMAP 1): mu/sigma of the ppm error fitted
    # on the pass-1 High/Good CHO-CHON backbone (set by assign.run via
    # calibrate()). A candidate is judged by z = |ppm - mu| / sigma:
    # z <= cal_z_accept on score alone; up to cal_z_pattern only WITH pattern
    # evidence (confirmed isotopologue or series membership); beyond that the
    # best fit within tolerance is just the closest of many -- reject. A match
    # with NO ppm at all carries no mass evidence and is never committed.
    cal_mu: float | None = None
    cal_sigma: float | None = None
    # mass-dependent centre ppm = cal_a + cal_b * 1000/mz (masscal.fit_mass_trend;
    # cal_b is the constant absolute offset in mDa). None = constant model. Used
    # by z_of ONLY when the caller passes the peak's m/z; cal_sigma_trend is the
    # residual sigma of that model (floored like cal_sigma). cal_mz_lo/hi are
    # the backbone's m/z coverage: outside it the centre is held at the nearest
    # edge (masscal.centre), never a 1/mz extrapolation onto masses the fit
    # never saw (a 150-480 backbone would put +2.25 ppm on m/z 61).
    cal_a: float | None = None
    cal_b: float | None = None
    cal_sigma_trend: float | None = None
    cal_mz_lo: float | None = None
    cal_mz_hi: float | None = None
    cal_trend_n: int | None = None   # backbone points the accepted trend kept
    # The batch axis model's EDGE CARRY (masscal.edge_carry_at; a sub-ppm lock model's
    # record, io_mascope.axis_edge_carry): a line outside the model's scope within its
    # reach of the first / last lock sits on the measured axis while the centres are
    # fitted on the corrected one, so every calibrated centre at a line's m/z
    # (cal_center, z_of, the direct cal_mu readers, the tier calibration, the
    # degeneracy window) adds the model's correction there, and calibrate() fits on
    # the carried scale. None = nothing carried (no axis correction, or one applied at
    # 1 ppm or more). Runtime: assign.run stamps it per sample.
    axis_edge_carry: dict | None = None
    # The batch axis that owns the m/z-dependent centre (assign_batch._axis_trend_owner): 'tof_axis' when a TOF batch
    # APPLIED an m/z-dependent axis (a hinge, a line, a self-calibrated form, batch.tofaxis / tofselfcal). calibrate()
    # then fits no ppm = a + b*1000/mz trend of its own: on the corrected m/z it would correct the same trend twice (and
    # a survivor-biased backbone sees ~0 there). None = calibrate's own rule, unchanged. Runtime: the batch stamps it.
    axis_trend_owner: str | None = None
    # The TOF batch's mass-error model (assignment.tof_error.build: its centroid constant k, measured on the batch's
    # isolated repeat readings, the leave-one-out sigma s_ion of the calibrants of its applied axis, the axis span and
    # growth, the cap, the gate's z_accept). On a TOF-class run every gate band is judged per reading at max(the
    # calibrated sigma, min(cap, sqrt(s_ion^2 + growth^2 + k^2/SNR))) above the model's S/N floor
    # (passes.core.cal_sigma_at), and the scorer and the TOF grid follow it. None (no model, or not a TOF): every
    # reader exactly as before. Runtime: the batch stamps it.
    tof_error: dict | None = None
    # Once calibrate() accepts a mass trend, assign.run re-scores the file
    # from pass 0 with every candidate line judged against the trend's centre at
    # its own m/z (io_mascope.set_scoring_trend) instead of the one constant
    # offset. False: the run fits no scoring trend of its own (the behaviour
    # before the mass-trend re-score); a trend a stand-in inherited with its
    # snapshot still applies.
    score_at_trend: bool = True
    # The SELF-CENTRE (assignment/selfcentre.py): an Orbitrap-class file scored locally
    # with no centre of its own -- fewer than io_mascope.MIN_OFFSET_ANCHORS anchors and no
    # batch axis correction, so its snapshot reads `mu_source` "assumed_zero" -- measures
    # its centre before pass 0 on a backbone chosen without the mass term (bright, unique,
    # 13C-confirmed CHO / CHON ions) and is scored at it (`mu_source` "self"). False: such
    # a file is scored at zero (the behaviour before).
    self_centre: bool = True
    # Isotope-line scoring on an Orbitrap-class run (assignment/iso_response.py): "auto" reads every line's
    # ratio by AREA and, once calibrate has run, fits the file's minor-line response on its committed
    # CHO / CHON rows (a 13C line near the scans' floor is under-read by the summed peak list) and re-runs
    # the file from pass 0 against it when it is material; "area" reads by area without a response; "off"
    # reads by height against the natural abundance (the behaviour before). Other classes: always "off".
    iso_response: str = "auto"
    # The isotope-contradiction guard's mode (assignment/isoguard.py, CLI --isotope-guard): "note" (default)
    # records the facts its own isotope lines contradict -- the per-file / merged `isotope_guard` records and
    # the tier_reason note -- and never moves a tier; "demote" also makes those rows Candidate. Both modes run
    # the reliability gate and the per-row blend / untested conditions. Carried to every per-file run (workers
    # included) and the merge; the run manifest records it.
    isotope_guard: str = "note"
    # Merge the predicted isotope lines one picked peak holds before the local scorer matches them (CLI --iso-merge;
    # io.local_scoring module note "Unresolved fine structure"): sub-lines of one nominal mass closer than the
    # bimodality threshold at the run's width model (cfg.width_model; without one an Orbitrap at R 240k at m/z 200)
    # -- 81Br / 37Cl, 13C2 / 18O, 13C / 15N where the analyser cannot separate them -- become one line at the apex
    # of the members' summed profile (apex m/z, apex height as the share), in every read mode (for an area read the
    # stated approximation). False (default): every predicted line is matched on its
    # own (the behaviour before). Carried to every per-file run (workers included); the run manifest records it and
    # the per-file stats record the width it merged at (`iso_merge`).
    iso_merge: bool = False
    # Two optional readings of an ABSENT predicted isotope line (io.local_scoring module note "Two optional readings
    # of an absent predicted line"); each default off (the fit's charge as before), independent of the other:
    # iso_absence_pdet (CLI --iso-absence-pdet on): on an Orbitrap-class run a line the fit charges as absent is
    # weighted pr x p_det(natural share x M0 S/N) instead of pr (a weight can only fall); other classes: not applied.
    # iso_absence_reagent_line (CLI --iso-absence-reagent-line on): on a TOF-class run the reagent's own heavy-halogen
    # line (81Br of [M+Br]- for a Br-free neutral) is left out of the score under a taller unmatched peak within
    # 1 FWHM; other classes: not applied. Carried to every per-file run; the per-file stats record each when on.
    iso_absence_pdet: bool = False
    iso_absence_reagent_line: bool = False
    # the response the run fitted (iso_response.fit's dict) -- runtime, read by the 13C carbon clamps
    iso_response_fit: dict | None = None
    # the run reads its isotope lines by area (iso_response "auto" / "area" in force, or inherited) --
    # runtime: a 13C carbon clamp then clears only where the height AND the area reading contradict
    iso_area: bool = False
    # the run's TOF M+1 model (assignment/tof_m1.py; a TOF-class run only) -- runtime: fitted once from the
    # committed M0s before the pre-pass-4 carbon clamp (or the isotope audit, whichever reads it first) and
    # never re-estimated; the TOF 13C clamps, the sweeper's attach cap and the scorer's minor-line ceiling read it
    tof_m1_model: dict | None = None
    # absolute floor (mDa) on the trend sigma, active only where it exceeds the
    # ppm sigma (below ~m/z 120 at sigma 0.25 ppm) -- see masscal.ABS_FLOOR_MDA
    # for the physics. This field is the single runtime owner of the value; the
    # tier engine reads it via apply_tiers(cfg=) / _calibrate(abs_floor_mda=).
    cal_abs_floor_mda: float = masscal.ABS_FLOOR_MDA
    # rough mass offset (ppm) seeded from the sample's own matches BEFORE the
    # pass-1 self-calibration, so the pre-calibration pass-0 known-species gate is
    # not blind to a large systematic instrument offset (set by assign.run).
    prior_offset: float = 0.0
    cal_z_accept: float = 2.0
    cal_z_pattern: float = 4.0
    cal_sigma_floor: float = 0.25  # don't let a lucky tight fit reject everything
    cal_min_n: int = 20  # min backbone size to trust a fit
    # Channel priors: the reagent / deprotonation channels are PRIMARY; the
    # background air-ion channels (carbonate, superoxide, electron attachment)
    # are MINOR -- real but rare, and offering them to every peak doubles the
    # alias space. A minor-channel candidate pays a ranking penalty (so a
    # near-tie goes to the primary channel) and a minor-channel WINNER may only
    # commit with corroboration: a Good+ score, series-evidence method, or the
    # same neutral independently assigned via a primary channel.
    # The positive ABSTRACTION channels are minor for a different reason than the
    # air-ion ones: not rarity, but an EXACT alias. [M-H]+ of M is the same ion as
    # [M+H]+ of M-H2, down to the isotope envelope, so on the 2026-09-22 certified
    # mixture the two readings of one peak score identically (isoprene C5H8 0.900
    # vs cyclopentadiene C5H6 0.902; hexanal 0.982 both ways) and the winner is
    # whatever sorts first. Measured consequences of leaving them un-penalised on
    # that run: toluene's protonated line 93.0699 flipped from the correct C7H8
    # [M+H]+ to C7H10 [M-H]+, and nitrogen-bearing neutrals in a nitrogen-free
    # cylinder rose from 62 to 105. The penalty sends an exact tie to the
    # protonation reading (the status quo) while still letting a genuinely better
    # abstraction fit win by > minor_channel_penalty -- and pass 0 commits known
    # species directly, without arbitration, so the methylsiloxanes still take
    # [M-CH3]+ on their own 29Si/30Si evidence.
    #
    # Channel COUNT is deliberately NOT used to break this tie. It was tried and
    # measured on the same run: in a fragmenting source the spectrum has a peak at
    # nearly every (nominal mass, defect) a small CHO formula needs, so C5H6
    # matches on all four channels exactly like C5H8 and C6H10O like C6H12O -- the
    # count separates nothing, and a prior keyed on it fires on both sides of every
    # tie. The evidence that does separate them is outside MS1.
    minor_channels: tuple = ("[M+CO3]-", "[M+O2]-", "[M]-.",
                             "[M-H]+", "[M-CH3]+")
    minor_channel_penalty: float = 0.12
    # ION-ONLY channels (the `ion_only` stage, cleanup.commit_ion_only_electron_
    # attachment): the adducts on which a committed [M-H]- parent's +1.0078 Da
    # electron-attachment line is committed as a Candidate whose composition is
    # pinned and whose ionization process and neutral stay open. None = UNSET:
    # `profiles.apply_ion_only_channels` copies the reagent profile's tuple here
    # (NO3 / NO3_15N declare ("[M]-.",); every other bundled profile nothing)
    # and treats a tuple this config ALREADY carries -- () included -- as the
    # caller's explicit choice, which outranks the profile. Empty/None = the
    # stage does not run. A configuration knob, not a runtime field: it is
    # part of the reproducibility fingerprint.
    ion_only_channels: tuple | None = None
    # SIDE CHANNELS: adducts scored on top of the run's analyte channels when the
    # server resolves their mechanism (assign.run; an offline sample registers
    # them). None = UNSET: `profiles.apply_side_channels` copies the reagent
    # profile's declared tuple here (the uronium profile: ("[M+NH4]+",); every
    # other bundled profile nothing) and treats a tuple this config ALREADY
    # carries -- () included -- as the caller's explicit choice (`--side-channels`),
    # which outranks the profile. Nothing is ever opened by polarity alone. A
    # configuration knob, not a runtime field: it rides the cfg into every spawned
    # worker and is part of the reproducibility fingerprint; what each file
    # actually opened is in its stats (`side_channels`).
    side_channels: tuple | None = None
    # CARRIED-OVER CHANNELS: the cluster channel of another reagent the BATCH found in its own spectra
    # (batch.tofaxis.carryover: a bromide TOF's NO3-), scored in pass 0 only, for `carried_readings` -- the
    # (neutral, adduct, identity) clusters the batch's probe located -- and never by the organic passes nor for
    # the known species (assign.run resolves their mechanisms apart from `mechanism_ids`). Empty = none.
    carried_channels: tuple = ()
    carried_readings: tuple = ()
    # ACID-CLUSTER side channels the run requested (chemistry.ACID_CLUSTER_CHANNELS, e.g. the nitrate
    # reagent's [M+HNO3+NO3]-): assign.run moves a requested one whose base channel is a run channel here,
    # outside `mechanism_ids` (a decomposition alias has no mechanism); pass 3 opens it per file on the
    # file's own evidence (assignment/acid_clusters.py). Runtime: derived from `side_channels` per sample.
    acid_cluster_channels: tuple = ()
    carried_mechanism_ids: list | None = None   # assign.run: the carried channels' resolved mechanisms
    # Reference-list selection prior: a candidate neutral on an ACTIVE reference
    # peaklist (a published product of the sample's chemistry, or a known
    # contaminant) is far more likely real than a mass-coincidence monster of
    # similar score. Add a small TIE-BREAK bonus to its eff_score -- enough to win
    # a near-tie (gap < the 0.05 tie window), never enough to override a clearly
    # better isotope-scored fit. Empty set / 0.0 -> no-op. Set by assign.run from
    # the run's context-active reference lists (reflists.active_lists).
    reflist_formulas: frozenset = frozenset()
    reflist_prior: float = 0.04
    # The TOF mass-only flag (assignment/mass_only.py): on a TOF-class run every
    # Assigned reading with no attached isotope line of its own elements in any
    # Assigned file is FLAGGED `mass_only` -- never demoted. This m/z only picks the
    # flag's reason: at or above it a TOF's formula space is saturated (a
    # shifted-mass decoy is Assigned as often as the real spectrum, measured on
    # two TOFs); below it the reading rests on mass alone. A configuration knob
    # (`--tof-flag-mz`), recorded in batch_summary['tof_flag'] and fingerprinted.
    tof_flag_mz: float = 350.0
    # The tier calibration as a FILE (`--tier-calibration PATH`, assignment/calfile.py):
    # the loaded calibration json (calfile.load: its record plus `_sha256`, `_path`),
    # read by the batch only for a file neither its own core nor the batch's pooled
    # core calibrates (assign_batch.run: lent as 'campaign' or 'lent', calfile.choose).
    # None = no file. A configuration knob: it rides the cfg into every spawned worker,
    # and the manifest fingerprints its descriptor (sha256, source, reagent, scan range,
    # width; provenance.build_manifest), not the core ion list.
    tier_calibration: dict | None = None
    # lending across reagents (`--tier-calibration-lent`): a calibration json of
    # another reagent of the same polarity and instrument class over the same days
    # may be lent; never implicit
    tier_calibration_lent: bool = False

    # Fields a RUN stamps onto the cfg PER SAMPLE -- assign.run directly, and
    # `calibrate` for the fitted cal_mu/cal_sigma. They are run-derived (they
    # come out of the DATA, not the user), so the reproducibility fingerprint
    # (provenance.build_manifest) drops exactly these: a manifest that absorbed
    # a fitted mass calibration would vary with the data it is meant to pin the
    # configuration against. Declared here, next to the fields, so a new runtime
    # field is added in one place. A ClassVar, not a dataclass field:
    # asdict()/pickle/deepcopy are unaffected.
    RUNTIME_FIELDS: ClassVar[tuple[str, ...]] = (
        "mechanism_ids", "prior_offset", "reagent_element", "noise_edge_cps",
        "noise_edge_batch_cps", "instrument_type",          # the batch and assign.run stamp them
        "instrument_class", "trace_sample",                 # the batch / assign.run stamp them too
        "run_adducts",                                      # assign.run: the run's analyte channels
        "width_model",                                      # assign.run: the run's peak-width model
        # passes.calibrate fits these onto the cfg during a run: they are the
        # calibration's OUTPUT, not user knobs. The pipeline now hands the same
        # cfg to the provenance manifest, so leaving any of them in would make
        # two identical re-runs fingerprint differently depending on which
        # sample finished last. cal_mu / cal_sigma are dropped here for that
        # reason -- a deliberate manifest schema change (manifests written
        # earlier carry the two as a record of the run's calibration centre,
        # and batch_summary.json still reports the per-file offsets).
        "cal_a", "cal_b", "cal_sigma_trend", "cal_mz_lo", "cal_mz_hi", "cal_trend_n",
        "cal_mu", "cal_sigma",
        "axis_edge_carry",                                  # assign.run: the batch axis model's
        "axis_trend_owner",                                 # the batch: its applied TOF axis owns the trend
        "tof_error",                                        # the batch: its TOF error model (assignment.tof_error)
        "occurrence_threshold", "occurrence_resolved",
        "iso_response_fit", "iso_area", "tof_m1_model",
        "carried_channels", "carried_readings", "carried_mechanism_ids",   # the batch's data (tofaxis.carryover)
        "acid_cluster_channels")                            # assign.run: from `side_channels`

    @property
    def height_cutoff_x_edge_resolved(self) -> float:
        """The gate multiple actually in force: the field when it holds a number,
        else the package default -- also for the "auto" token, which is a request
        the batch path answers by stamping the derived number onto this field
        before any sample runs (a single-sample run has no batch to derive from).
        Everything that MULTIPLIES by the multiple (or reports it) reads this, so
        an unset config gates exactly like one stamped 1.0."""
        x = self.height_cutoff_x_edge
        if x is None or is_auto_x_edge(x):
            return float(DEFAULT_HEIGHT_CUTOFF_X_EDGE)
        return float(x)

    @property
    def height_cutoff(self) -> float:
        """The resolved height gate in cps: the absolute override if given, else
        `height_cutoff_x_edge_resolved` x the sample's noise edge. FAILS CLOSED:
        before assign.run has stamped an edge (and without an override) there is
        no gate to resolve, and returning 0 here would silently un-gate every
        height-gated pass -- so this raises instead."""
        if self.height_cutoff_cps is not None:
            return float(self.height_cutoff_cps)
        if self.noise_edge_cps is not None:
            return self.height_cutoff_x_edge_resolved * float(self.noise_edge_cps)
        raise RuntimeError(
            "height gate unresolved: assign.run stamps noise_edge_cps from the "
            "sample's picked heights; offline callers pass "
            "PassConfig(height_cutoff_cps=...)")
