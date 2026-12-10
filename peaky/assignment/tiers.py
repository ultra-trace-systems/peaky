"""Assignment tiers -- the report-level verdict on every M0 claim (ROADMAP 2).

The pipeline commits ONE winning formula per peak, but presenting every commit
as "the identification" overstates what the evidence supports. This module
splits the committed assignments into two report tiers by MECHANICAL rules on
ledger columns (reproducible, no judgment calls at report time):

  Assigned   -- the formula is unique in the calibrated mass window, or it is
                corroborated by independent evidence (Mascope-confirmed
                isotopologues / attached satellites, the same neutral assigned
                in a second ionization channel, or series-anchor support), and
                nothing about the chemistry contradicts the validated sample
                profile.

  Candidate  -- a plausible formula, honestly ambiguous. Reasons: base
                confidence Low/Suspect; a locked reading (a pass-7 certified
                neutral, or a pass-0 known species on one ion channel) whose
                ion score is under the engine's Suspect band edge; an
                effective-score near-tie; close
                alternatives in the window without isotope/cross-channel
                discrimination; the honest cross-family mass-degeneracy audit
                (degeneracy.py) finding many distinct plausible ions on the
                mass with no corroboration to break the tie (a per-pass
                "unique" claim that is only unique inside its narrow box);
                oxygen count beyond the validated chemistry (the O>=12 "lattice
                monsters" -- mass-fit fantasies sitting on the unexplained
                multi-halogen C/H lattice); or the mixed-BrCl family where the
                isotope pattern pins the halogens but not the backbone.

This module is degeneracy-AWARE: it reads the degeneracy_density /
degeneracy_note columns that degeneracy.apply_degeneracy() stamps, so degeneracy
MUST run before tiers (assign.run orders them that way; report.build_sheets only
re-tiers ledgers that already carry the stamp). On a ledger without those columns
(predates the audit) the degeneracy rule is simply inert.

The third tier of the report -- Below assignability -- is the UNEXPLAINED
residual, characterized peak-by-peak in residual.characterize_residual()
(isotope-partner / has-constraints / isolated).

Candidate DENSITY is the confidence currency: how many distinct formulas
live within CLOSE_MARGIN effective score of the winner (winner included).
Density 1 == unique. The stored alternatives list is capped upstream, so a
density equal to 1 + the cap is a lower bound, rendered as ">=N".

Works on OLD ledgers (CSV round-trips without the eff_score/eff_margin/tied
columns): the effective-score margin is recovered from the mechanical
commentary ("nearest competitor ... trails by X"), falling back to the raw
score gap. New ledgers carry the arbitration data directly.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from peaky.chem import chemistry as C
from peaky.chem import isotopes as ISO
from peaky.assignment import ledger as L
from peaky.assignment import masscal as MC
from peaky.assignment import fluorine as FL
from peaky.assignment import satellites as SAT

__version__ = "0.12.0"  # + the whole-cluster halogen family: b5 (its twin is the HC0 target pass), the gated read on the same pass,
                       #   the mixed Br/Cl blanket skipped for the family only, ties among its `left` alternatives only,
                       #   R3 (r3_whole_cluster, PEAKY_HC0_TIER: the mono-isotopic P / I rule alone yields), the heteroatom-type note
                       # 0.11.0: the reagent-N isobar is an open split, never a tier cap (the tier reads the ion; REAGENT_N_OPEN_MARK);
                       #   an isobar ion that is N-rich in every reading and has nothing but its mass stays Candidate (REAGENT_N_RICH_MARK);
                       #   the isotope-gated family hold (a gated route's heteroatom without its own line is Candidate)
                       # 0.10.0: the NOx-skeleton tier cap (a skeleton-only reading is Candidate); 0.9.1 the twin test's exact-offset window on a calibrated Orbitrap-class run
                       # 0.9.0: source-solvent cluster cap (cluster:solvent -> Candidate)
                       # (history) mass-dependent z via masscal (range clamp; floor
                       # owned by PassConfig) + persistent-weak cap
                       # (occurrence-admitted, uncorroborated -> Candidate)

TIER_ASSIGNED = "Assigned"
TIER_CANDIDATE = "Candidate"

TIE_MARGIN = 0.05        # arbitrate()'s own near-tie window
CLOSE_MARGIN = 0.10      # alternative within this eff-score of winner = "close"
O_MAX_IDENTIFIED = 11    # validated chemistry tops out at O7 (monoterpene
                         # rungs); O8-11 is plausible HOM-type oxidation; O>=12
                         # only ever appeared as lattice-monster mass fits
F_H_COHERENCE = 2        # an F-bearing formula with H>1 needs F >= this x H to
                         # read as a real (per/poly)fluoro class. F is
                         # monoisotopic -- NO isotope twin can ever confirm it --
                         # and partially-fluorinated CHO(N)F readings are the
                         # classic absorber of mass shifts the grid cannot
                         # express (e.g. 15N-organonitrate products in a
                         # [15N]-nitrate run). PFCA/TFA (H=1) and true
                         # polyfluoro (F>=2H) pass untouched.

# Mass-error-distribution test (Gao et al. 2024, Anal. Chem. 96:10210): the
# instrument's true mass error is a tight Gaussian (self-calibrated from the
# corroborated CHO/CHON core). A commit whose ppm error sits in the tail of
# that distribution AND carries no independent corroboration is an
# off-calibration mass fit -- the formula is at the edge of tolerance because
# the TRUE carrier is a different species. Demote it to Candidate. Corroborated
# commits (isotopologue / cross-channel / series-anchor) are never touched, so
# every flagship is structurally safe.
Z_TAIL_DEMOTE = 2.6      # |z| beyond which an UNCORROBORATED commit is demoted
CAL_MIN_N = 20           # need this many core peaks to trust the calibration
CAL_SIGMA_FLOOR = 0.15   # ppm; a lucky-tight core must not reject everything
# The counting-detector floor (C46): on a TOF an M0 under this multiple of the
# batch's typical detection edge (the median of its files' 1st-percentile
# heights; the file's own edge on a single-sample run) cannot be tier Assigned.
# The multiple is the scorer's own detectability threshold (k_detect = 3: a
# line under 3x the noise is read as undetectable), so an M0 under it is itself
# a line nothing could have tested -- neither its mass (a handful-of-ions
# centroid) nor any isotope line it predicts. The floor is the BATCH's because
# a file's own edge follows its total ion count: on the bromide/nitrate TOF
# batch two files with a 5x lower count had edges of 0.10-0.13 against the
# batch's 0.47-0.96; the batch carried 466 of its 1622 Assigned M0 rows under
# 3 counts, 136 of them in those two files (of their 188 Assigned rows), among
# them both silicon false readings of the finish line (0.65 and 1.5 counts,
# 'Good' on an anchor and a sub-count kid).
TOF_ASSIGN_FLOOR_X_EDGE = 3.0
# The score floor on certified readings. A pass-7 certified neutral earns its
# tier from a lock -- the channels' convergent neutral mass -- and was labelled
# 'Good (certified)' with no score floor. On spectra shifted a few ppm off
# their true formulas (the populated-defect decoy) that path Assigned wrong
# readings at low ion scores (6 of the 9 certified P formulas on two uronium
# Orbitrap files), while every certified commit the unshifted uronium controls
# Assigned scored 0.74 or more. A certified commit whose ion score is under the
# engine's own Suspect band edge (PassConfig.tau_suspect, `lock_score_floor`)
# is Candidate. A certificate converges two or more channels by construction,
# so a second channel tells a certified decoy nothing and does not spare one.
# A pass-0 known species is NOT floored: its locks' scores overlap the decoys'
# entirely (real bright known species -- NO2- and HSO4- on an iodide run,
# ethanol on an NO+ run, cyclosiloxanes with their own 29Si/30Si lines -- score
# 0.03-0.48, decoy known locks 0.001-0.49), so a score floor there removes real
# readings as fast as decoys. A source-solvent cluster (`known:solvent_cluster`)
# is never scored (ion_score 0 by construction); its gate is the exact ladder step.
LOCKED_SCORE_METHODS = ("certified:",)
# The absolute (mDa) floor on the mass-dependent sigma is owned by
# PassConfig.cal_abs_floor_mda (default masscal.ABS_FLOOR_MDA); apply_tiers /
# compute_tiers take the cfg and _calibrate carries the value on the _Cal.

# Background air-ion channels: opportunistic adducts the enumerator tries on top
# of the sample's real reagent ions (carbonate / superoxide / electron
# attachment). They are NOT a halide-CIMS sample's primary reagent, so they give
# the search a free +CO3/+O2 degree of freedom that O-rich mass fits exploit. A
# commit on such a channel is only Assigned-grade if (a) the channel is one of
# the sample's primary detected channels (e.g. a genuine CO3-CIMS run) or (b) the
# assignment is independently corroborated.
BACKGROUND_CHANNELS = ("[M+CO3]-", "[M+HBr+CO3]-", "[M+O2]-", "[M]-.")

# Positive-mode reagent adducts that DONATE nitrogen to the ion. An assignment on
# one of these is EXACTLY isobaric with the protonated form of an N-heavier neutral
# (the adduct's donated N read as analyte N) -- e.g. C8H18O5·[M+NH4]+ and
# C8H21NO5·[M+H]+ are one and the same ion. Isotopes cannot separate them (same
# ion => same ¹³C), and seeing the neutral on a SECOND N-donating channel adds no
# discrimination (each donor is individually spoofable). Only an N-FREE sibling
# channel ([M+H]+ / [M+Na]+ / [M+K]+) -- or the jointly-unfakeable NH4+urea pair
# (no single CHON neutral can present as both) -- fixes the nitrogen count, and
# hence the DBE / Van Krevelen class. See _reagent_n_isobar -- which flags the
# pair from EITHER side: the N-free neutral on the donor adduct, and the
# protonated N-richer neutral whose same-ion alias sits on a donor adduct.
# The propylaminium cluster donates C3H9N the same way (X.C3H10N+ = [M+H]+ of
# the amine X+C3H9N).
N_DONOR_ADDUCTS = ("[M+NH4]+", "[M+(CH4N2O)H]+", "[M+C3H7NH3]+")
#: The tier answers "is the ion right?"; a doubt about the neutral / adduct split
#: or the ionization process is the evidence level's (its split step keeps the
#: pair open) and never moves the tier. The two readings of a reagent-N pair are
#: ONE ion, so the isobar no longer caps the tier, and the ion keeps its own
#: corroboration (its isotope lines, a second channel of the neutral). The row
#: says the split is open with this mark when the nitrogen count is not fixed;
#: the merge vote's label stage reads the mark (`split_open`), so the label of a
#: same-ion pair is still decided by the files that could fix the nitrogen count.
#: Until 0.10 the isobar capped such a row at Candidate ("reagent-N isobar
#: unresolved"): on a uronium Orbitrap field campaign it held about a quarter of
#: the merged Candidates while the ion was established in most files.
REAGENT_N_OPEN_MARK = "reagent-N split open"
#: The ion's own bar the isobar rows still meet (an ion-level rule, independent of
#: the split): where EVERY stored reading of the ion carries at least this many
#: analyte nitrogens (`_poorest_n`: the winner's neutral and each same-ion
#: alternative's) and the ion has no isotope line, second channel or series anchor,
#: its composition is a mass-only claim in the nitrogen-rich formula space, and the
#: row is Candidate (REAGENT_N_RICH_MARK) -- the bar the speculative-residual demote
#: sets a residual fit (N >= 3 with no isotope corroboration). Measured on a uronium
#: Orbitrap file whose mass axis was shifted by +9 and by -9 ppm (decoy arms, where
#: every Assigned reading is wrong): of the rows the isobar no longer capped, those
#: with an N-rich ion were 16 of the 26 on the shifted arms and 1 of the 161 on the
#: unshifted file; on a uronium field campaign they were 133 per-file rows, none on a
#: grade-A/B line of its synthetic truth set and 13 on a line of another ion.
REAGENT_N_RICH_MIN = 3
REAGENT_N_RICH_MARK = "nitrogen-rich ion on mass alone"


def reagent_n_note(formula, adduct, flag, *, fixed: bool, how: str = "") -> str:
    """The note a reagent-N isobar row carries (`flag` = _reagent_n_isobar's
    tuple): the split open (`REAGENT_N_OPEN_MARK`, naming the same-ion alias and
    what would fix the nitrogen count) or, `fixed`, how the count was fixed."""
    if fixed:
        return f"reagent-N isobar: nitrogen count fixed by {how}"
    if flag[0] == "donor":
        return (f"{REAGENT_N_OPEN_MARK}: {formula} {adduct} is the same ion as {flag[1]} {flag[2]}, a "
                "protonated N-heavier neutral, and no N-free channel / joint NH4+urea / series anchor "
                "fixes the nitrogen count (isotopes cannot — identical ion); a doubt about the split, "
                "not the ion: the tier reads the ion, the split is the evidence level's to decide")
    return (f"{REAGENT_N_OPEN_MARK}: {formula} {adduct} is the same ion as {flag[1]} {flag[2]} (the "
            "N-poorer neutral on an N-donating reagent adduct), and no second channel / series anchor "
            "fixes the nitrogen count (isotopes cannot — identical ion); a doubt about the split, not "
            "the ion: the tier reads the ion, the split is the evidence level's to decide")


def split_open(tier_reason) -> bool:
    """Whether a row's tier_reason says its reagent-N split is open (the
    nitrogen count not fixed in that file: `REAGENT_N_OPEN_MARK`)."""
    return REAGENT_N_OPEN_MARK in _txt(tier_reason)


# Honest cross-family mass degeneracy (degeneracy.measure_degeneracy, stamped as
# degeneracy_density / degeneracy_note). The per-pass candidate_density only
# counts competitors inside the ONE narrow element box that peak's pass
# enumerated; the degeneracy audit re-counts how many distinct plausible IONS
# fall in the calibrated window across every family the run could have committed
# (its channels, its context's element budget and the families the file opened,
# the curated formulas -- degeneracy.py). A high count means the mass is not identifiable from accurate
# mass alone. So a commit that is degenerate at this honest level AND carries no
# extra-spectral corroboration (committed isotopologue child / stored
# isotopologue / second ionization channel / series anchor) must be capped at
# Candidate -- isotopes or a second channel are exactly the evidence that would
# break the degeneracy, and without them the unique-in-my-narrow-box claim is an
# artifact of the box, not of the spectrum. Corroborated commits are spared (the
# corroboration IS the tie-breaker), so isotopologue-confirmed / cross-channel
# backbones stay Assigned. Demote when the honest density exceeds this (>=3
# plausible ions) or the note carries the MASS-SATURATED flag (density > 8).
DEGEN_DEMOTE_DENSITY = 2

_TRAILS_RE = re.compile(r"trails by ([0-9.]+)")


#: The isotope-gated families' hold (compute_tiers): a row an isotope-gated
#: pass-3 family committed (contexts.family_iso_gate) whose ion does not show
#: its own line of the gate element (satellites.own_line) is Candidate, its
#: `tier_reason` led by this mark -- the line is what the route admits the
#: element on, and an untestable one commits only on organosulfur_34s.
GATED_HOLD = "isotope-gated route, its own line unseen"

#: The whole-cluster halogen family (contexts 'halogen_cluster'; batch.halclusters part (b)): its rows'
#: base method, and the `hc0_status` each entry of their `alternatives` carries (passes.directors.
#: _halcluster_winners writes every exact-mass reading of the ion in the window, the winner's own included)
HALCLUSTER_METHOD = "contaminant:halogen_cluster"
HC0_WINNER = "winner"                                  # the committed reading
HC0_LEFT = "left"                                      # same halogen set, passes the HC0 set test: ties
HC0_EXCLUDED = "excluded: HC0 set"                     # its ion fails the HC0 set test at the line
HC0_HETTYPES = "removed by the heteroatom-type rule, not by data"   # degeneracy: > MAX_HET_TYPES types
HC0_SAME_ION = "same ion (decomposition)"              # the winner's ion under another neutral / adduct split

#: The organonitrate-skeleton reading (contexts.nox_skeletons) widens the context
#: and plausibility windows on the premise that the sample holds organonitrates
#: -- a premise MS1 cannot confirm for one formula. A reading the run admits only
#: through it (plausibility.rests_on_skeleton) is therefore Candidate: it keeps
#: its formula (the recall the reading buys) without the identification grade.
#: On NOx-free deuterium-labelled flow-reactor files the reading had made Assigned
#: N3 formulas of deuterated products (C2 + D + O is N3 within 0.2 mDa) on peaks
#: left unexplained without it. A count of the file's own organonitrates was
#: tried as the licence and rejected: off the batches it was set on it tracked
#: file size and scan window, and opened on zero-air blanks.
#: The tier_reason mark of a row the cap made Candidate, and the note on a
#: skeleton-only row that is Candidate for another reason or exempt.
NOX_SKELETON_CAP_MARK = "skeleton-only reading"
NOX_SKELETON_NOTE = "admitted through the organonitrate-skeleton reading"
#: curated readings the cap never touches (the pass-0 registry, the reference
#: lists; a re-arbitrated row keeps its proposer's -- satellites.base_method).
#: Rows committed after the tier stage (reference-list rescues, ion-only rows,
#: the ammonium dehydration re-read) never pass through the cap.
NOX_SKELETON_EXEMPT_METHODS = ("known:", "reflist-rescue")
#: the proposers that run the context filter (with the run's profile) before they
#: commit: only their rows can have been ADMITTED through a skeleton reading. The
#: pass-1 grid, pass-2 series, residual stage B, the isotope-recovery cleanup, the
#: labelled rescue and the profile's pass-3 families (`contaminant:<family>`).
NOX_FILTERED_METHODS = ("cheminfo+grid", "gka-series", "residual:series", "cleanup:iso-recovery", "labeled:",
                        "contaminant:")
#: a pass-3 family a significant GKA series opened commits with this suffix: it
#: ran without the context filter (passes/directors.py)
NOX_GKA_SUFFIX = ":gka"


def consults_context_filter(method) -> bool:
    """Whether the proposer behind `method` ran the context filter before it
    committed (NOX_FILTERED_METHODS, minus a GKA-opened pass-3 family; a
    re-arbitrated row's alternative came from its proposer's candidate set)."""
    m = SAT.base_method(method)
    return m.startswith(NOX_FILTERED_METHODS) and not m.endswith(NOX_GKA_SUFFIX)


#: the one-hop readings (compute_tiers): a row the skeleton reading changed hands
#: that dependence to rows that stand on it
_HOP_ANCHOR = "stands on a ladder anchor whose reading rests on the organonitrate-skeleton reading"
_HOP_COMPLETION = ("takes its neutral from a sibling reading the context filter admitted only through its "
                   "organonitrate-skeleton reading")
#: the note on a hop row the cap leaves as it was (Candidate for another reason):
#: it was never admitted through a skeleton itself
_HOP_NOTE = "stands on a row " + NOX_SKELETON_NOTE
#: the pass number of the completion pass: only rows committed before it are
#: what it read (passes/directors.py: anchors are High / Good M0 rows)
_COMPLETION_PASS = 5


def skeleton_reliance_rows(m0: pd.DataFrame, profile) -> tuple[dict, dict]:
    """({peak_id: how} of the M0 rows the cap reads -- curated rows excluded --,
    {peak_id: how} of the curated ones, noted only). A row's own reading
    (plausibility.skeleton_reliance), then, to a fixed point, the rows that stand
    on a reliant row: a pass-6 ladder fill whose anchor (`anchor_peak_id`) is
    reliant, or a completion row whose neutral only skeleton-only filtered rows
    supplied (pass 5 proposes the High / Good neutrals committed before it; no hop
    when another such row holds the neutral without the skeleton). Not followed:
    pass-2 and residual stage-B series children and completion's CH2-gap middles
    (no anchor id recorded), a re-arbitrated fill (its anchor id is not kept); the
    anchor is read as the tier stage finds it."""
    from peaky.assignment import plausibility as P
    own, curated = {}, {}
    if profile is None or not getattr(profile, "nox_skeleton", False) or not len(m0):
        return own, curated
    rows = []
    for _, r in m0.iterrows():
        meth = _txt(r.get("method"))
        how = P.skeleton_reliance(_txt(r.get("neutral_formula")), profile, filtered=consults_context_filter(meth),
                                  mass_degenerate=_degeneracy(r)[1], rearbitrated=meth.startswith(SAT.REARB_PREFIX))
        exempt = SAT.base_method(meth).startswith(NOX_SKELETON_EXEMPT_METHODS)
        pno = pd.to_numeric(r.get("pass_no"), errors="coerce")
        before5 = bool(pd.notna(pno) and pno < _COMPLETION_PASS)
        trusted = base_confidence(r.get("confidence")) in ("High", "Good")
        rows.append((r["peak_id"], meth, exempt, _txt(r.get("neutral_formula")), _txt(r.get("anchor_peak_id")),
                     before5 and trusted))
        if how:
            (curated if exempt else own)[r["peak_id"]] = how
    # the neutrals pass 5 could have taken only from skeleton-only filtered rows
    supplied_skel = {n for pid, meth, ex, n, a, read in rows if read and own.get(pid) == P.SKELETON_ONLY_REASON}
    supplied_plain = {n for pid, meth, ex, n, a, read in rows if read and pid not in own}
    filtered_neutrals = supplied_skel - supplied_plain
    changed = True
    while changed:
        changed = False
        for pid, meth, exempt, n, anchor, _read in rows:
            if exempt or pid in own:
                continue
            if anchor and anchor in own and SAT.base_method(meth).startswith("ladder:"):
                own[pid] = _HOP_ANCHOR
                changed = True
            elif SAT.base_method(meth).startswith("completion:") and n in filtered_neutrals:
                own[pid] = _HOP_COMPLETION
                changed = True
    return own, curated


def nox_skeleton_summary(ledger: pd.DataFrame, profile) -> dict | None:
    """What the skeleton cap did to the M0 rows (None when the profile reads no
    skeletons): `capped` (made Candidate) and `noted` (skeleton-only rows left
    as they were: Candidate for another reason, or exempt), by tier_reason. Read
    right after the tier stage (assign.run), before later stages rewrite rows."""
    if profile is None or not getattr(profile, "nox_skeleton", False) or "role" not in ledger.columns:
        return None
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    reasons = m0["tier_reason"].map(_txt) if "tier_reason" in m0.columns else pd.Series("", index=m0.index)
    capped = reasons.str.startswith(NOX_SKELETON_CAP_MARK)
    return {"capped": int(capped.sum()),
            "noted": int((reasons.str.contains(NOX_SKELETON_NOTE, regex=False) & ~capped).sum())}


def merged_skeleton_notes(merged: pd.DataFrame, ledgers: dict) -> tuple[pd.DataFrame, dict]:
    """The skeleton cap on the merged ledger: a merged row whose reading the cap
    made Candidate (or noted) in a per-file ledger gets, in its tier_reason, in
    how many of the files that commit the reading ('; '-joined after any vote
    note). The merged tier is the vote's (the best per-file tier): a Candidate
    row is led by the cap mark and counted `merged_capped`; one a file holds
    Assigned says so and is counted `merged_noted`, as is a row only noted.
    Returns (merged, {merged_capped, merged_noted})."""
    out = {"merged_capped": 0, "merged_noted": 0}
    if merged is None or not len(merged) or not ledgers:
        return merged, out
    # per (neutral, adduct): the files that commit it, cap it, note it (a file
    # holding the reading on two peaks counts once)
    per: dict = {}
    for sid, led in ledgers.items():
        if led is None or not len(led) or not {"role", "neutral_formula", "adduct"} <= set(led.columns):
            continue
        m0 = led[led["role"] == L.ROLE_M0]
        rs = m0["tier_reason"].map(_txt) if "tier_reason" in m0.columns else pd.Series("", index=m0.index)
        for n, a, r in zip(m0["neutral_formula"].map(_txt), m0["adduct"].map(_txt), rs):
            c = per.setdefault((n, a), (set(), set(), set()))
            c[0].add(sid)
            if r.startswith(NOX_SKELETON_CAP_MARK):
                c[1].add(sid)
            elif NOX_SKELETON_NOTE in r:
                c[2].add(sid)
    per = {k: (len(v[0]), len(v[1]), len(v[2] - v[1])) for k, v in per.items()}
    out_m = merged.copy()
    if "tier_reason" not in out_m.columns:
        out_m["tier_reason"] = pd.NA
    out_m["tier_reason"] = out_m["tier_reason"].astype("object")
    for i in out_m.index:
        c = per.get((_txt(out_m.at[i, "neutral_formula"]), _txt(out_m.at[i, "adduct"])))
        if not c or not (c[1] or c[2]):
            continue
        assigned = "tier" in out_m.columns and _txt(out_m.at[i, "tier"]) == TIER_ASSIGNED
        if c[1] and not assigned:
            note = (f"{NOX_SKELETON_CAP_MARK}: Candidate in {c[1]} of the {c[0]} file(s) that commit it, "
                    "the organonitrate-skeleton reading having changed its outcome there")
        elif c[1]:
            note = (f"{NOX_SKELETON_NOTE}: capped in {c[1]} of the {c[0]} file(s) that commit it, Assigned by a "
                    "file that holds it otherwise")
        else:
            note = f"{NOX_SKELETON_NOTE} in {c[2]} of the {c[0]} file(s) that commit it"
        prev = _txt(out_m.at[i, "tier_reason"])
        out_m.at[i, "tier_reason"] = f"{prev}; {note}" if prev else note
        out["merged_capped" if (c[1] and not assigned) else "merged_noted"] += 1
    return out_m, out


def base_confidence(conf) -> str:
    """'Good (fluorinated)' -> 'Good'."""
    m = re.match(r"\s*([A-Za-z]+)", str(conf) if conf is not None else "")
    return m.group(1) if m else ""


def _alts(cell) -> list[dict]:
    try:
        v = json.loads(cell) if isinstance(cell, str) else (cell or [])
        return v if isinstance(v, list) else []
    except Exception:
        return []


#: heavy isotopes that CORROBORATE a known-species commit: a matched satellite
#: here is independent evidence of the heteroatom and refutes a single-channel
#: mass coincidence, which is why pass 0 accepts one in place of a 2nd ion
#: channel. ¹³C is deliberately absent -- every carbon-bearing formula has one,
#: so it discriminates nothing (passes/directors.run_pass0_known says the same).
_DIAG_ISO = ("34S", "37Cl", "81Br", "29Si", "30Si")


def _iso_labels(cell) -> list[str]:
    """Isotope labels recorded on a row, composites split ('13C+81Br' -> both)."""
    out: list[str] = []
    for d in _alts(cell):
        for part in str(d.get("label", "")).split("+"):
            if part and part not in out:
                out.append(part)
    return out


def _known_route(row, n_chan: int, kid_labels=()) -> str:
    """How a pass-0 known-species commit earns its Assigned tier, in the terms of
    its own gate: >=2 ion channels, or a single channel plus a confirmed
    diagnostic isotope envelope standing in for the second (the P/S/Si families).

    Every leg is read off the LEDGER -- channels from the M0 rows sharing this
    neutral, satellites from this row's `isotopologues` AND from the iso_child
    rows pointing back at it -- so the sentence is checkable in the file it
    appears in, which is the whole point: the gate lives in directors.py, and a
    reviewer auditing whether it leaked should not have to go read it. Both
    satellite sources are used because they are two halves of the same
    bookkeeping, and a ledger written before the commit path recorded its own
    evidence still carries the attached children."""
    labels = _iso_labels(row.get("isotopologues")) + [
        part for lab in kid_labels for part in str(lab).split("+")]
    diag = sorted({lab for lab in labels if lab in _DIAG_ISO})
    twin = f"a confirmed {'/'.join(diag)} satellite" if diag else ""
    if n_chan >= 2:
        route = f"{n_chan} ion channels" + (f" + {twin}" if twin else "")
    elif twin:
        route = f"1 ion channel + {twin}"
    elif n_chan >= 1:
        route = "1 ion channel"
    else:
        return ""
    return f"; corroborated by {route}"


def _truthy(v) -> bool | None:
    """Robust bool for a ledger 'tied' cell that may have round-tripped CSV."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("true", "1"):
        return True
    if s in ("false", "0"):
        return False
    return None


def _degeneracy(row) -> tuple[int | None, bool]:
    """(honest degeneracy_density, is_mass_degenerate) from the degeneracy.py
    stamp. Degenerate when the cross-family count exceeds DEGEN_DEMOTE_DENSITY
    (>=3 plausible ions) OR the note carries the unambiguous MASS-SATURATED flag
    (density > 8). Returns (None, False) on ledgers that predate the degeneracy
    audit (no column) so the rule is simply inert there -- never an error."""
    d = row.get("degeneracy_density")
    density = None
    if d is not None and pd.notna(d):
        try:
            density = int(float(d))
        except (TypeError, ValueError):
            density = None
    is_degen = (density is not None and density > DEGEN_DEMOTE_DENSITY) or _saturated(row)
    return density, is_degen


def _saturated(row) -> bool:
    """The degeneracy audit's MASS-SATURATED flag (more than degeneracy.py's
    SATURATION_DENSITY plausible formulas in the window, a lower bound included):
    the mass alone cannot pick one. Stronger than degenerate (> 2 ions)."""
    note = row.get("degeneracy_note")
    return note is not None and not pd.isna(note) and "MASS-SATURATED" in str(note)


def _winner_raw(row) -> float | None:
    vals = [row.get("ion_score"), row.get("compound_score")]
    vals = [float(v) for v in vals if v is not None and pd.notna(v)]
    return min(vals) if vals else None


def _alt_raw(a: dict) -> float | None:
    for k in ("raw_score", "ion_score", "eff_score"):
        if a.get(k) is not None:
            return float(a[k])
    return None


def _txt(v) -> str:
    """``str(v)`` with every missing flavour -> ``""``.

    ``str(v or "")`` looks equivalent but raises on ``pd.NA``: a nullable column
    (``string``/``boolean``/``Int64``) yields ``pd.NA``, whose ``__bool__`` is
    "TypeError: boolean value of NA is ambiguous", so ``or`` cannot test it. A
    ledger reaches here with nullable dtypes whenever rows were appended without
    the column (the labelled-reagent rescue fills ``admitted_by`` only for peaks
    that went through admission), which killed `peaky batch` on the NO3_15N
    profile while the single-sample path -- float NaN, which is falsy -- survived.
    """
    if v is None:
        return ""
    try:
        if bool(pd.isna(v)):
            return ""
    except (TypeError, ValueError):        # array-like / non-scalar: not missing
        pass
    return str(v)


def _ion_counts(neutral, adduct, *, labelled: bool = False) -> dict | None:
    """Element counts of the ION for a (neutral, adduct) reading, or None when
    the adduct string is not parseable. '[M+HBr+Br]-' adds H, 2x Br, etc.
    `labelled`: a labelled reagent atom stays its own key ('^N' of '[M+^NO3]-'),
    as parse_formula reads the signed ion string -- what an ion's MASS needs
    (the isotope lines' mono m/z, a rung's ion formula); by default it folds
    into its element (the tier gates compare compositions, not masses)."""
    neutral, adduct = _txt(neutral), _txt(adduct)
    if not neutral or not adduct:
        return None
    # the adduct grammar (parenthesised cluster groups flattened, so the urea
    # reagent's N is counted -- dropping it once hid the urea-channel reagent-N
    # isobars from both the alias-dedup and the tier gate) is chemistry's
    delta = C.adduct_delta(adduct, labelled=labelled)
    if delta is None:
        return None
    cnt = dict(C.parse_formula(neutral))
    for el, n in delta.items():
        cnt[el] = cnt.get(el, 0) + n
    return {k: v for k, v in cnt.items() if v}


def _drop_decomposition_aliases(row, alts: list[dict]) -> tuple[list[dict], int]:
    """Remove alternatives that are the SAME ION as the winner under a
    different neutral/adduct split (covalent-vs-cluster decomposition).
    No spectral evidence can ever distinguish those readings -- the adduct
    reading is preferred by policy (2026-06-11) -- so they are NOT competing
    candidates and must not count toward ties or density."""
    ion0 = _ion_counts(row.get("neutral_formula"), row.get("adduct"))
    if ion0 is None:
        return alts, 0
    kept = [a for a in alts
            if _ion_counts(a.get("formula"), a.get("adduct")) != ion0]
    return kept, len(alts) - len(kept)


def _reagent_n_isobar(row, alts_all: list[dict]):
    """The positive-mode reagent-N ambiguity, in EITHER direction, or None.

    ("donor", alt_formula, alt_adduct) when the winner sits on an N-DONATING
    reagent adduct and a same-ion alternative reads the donated nitrogen as
    ANALYTE nitrogen (a strictly N-richer neutral); ("amine", alt_formula,
    alt_adduct) when the winner is that protonated N-richer neutral and a
    same-ion alternative reads part of its nitrogen as the reagent's (a strictly
    N-poorer neutral on an N-donating adduct). The two members of such a pair
    are spectrally identical (same ion, same isotopes), so WHICHEVER side won,
    the reported nitrogen count / DBE is a chemistry guess until a
    discriminating channel resolves it -- and the row must not advertise a
    'unique formula in the calibrated window': _drop_decomposition_aliases
    silently removes the alias, which is right for a covalent-vs-cluster split
    of ONE neutral and wrong here, where they are two different neutrals. The
    flag used to fire on the donor side only, so the amine-side reading reached
    Assigned as 'unique in the window' with nothing discriminating it (C5H12N2S
    [M+H]+ Assigned in two files against C5H9NS [M+NH4]+ in ten), and the batch
    vote's label stage -- which trusts an Assigned label as a corroborated one
    -- is only as honest as this flag. None in negative mode (no N-donor adduct
    fires) and on unparseable rows: the rule is then inert. Truthy when set."""
    w_add = _txt(row.get("adduct"))
    if not w_add.endswith("]+"):
        return None
    ion0 = _ion_counts(row.get("neutral_formula"), w_add)
    if ion0 is None:
        return None
    w_n = C.parse_formula(_txt(row.get("neutral_formula"))).get("N", 0)
    donor = w_add in N_DONOR_ADDUCTS
    for a in alts_all:
        a_add = _txt(a.get("adduct"))
        if _ion_counts(a.get("formula"), a_add) != ion0:
            continue
        a_n = C.parse_formula(_txt(a.get("formula"))).get("N", 0)
        if donor and a_n > w_n:
            return ("donor", str(a.get("formula")), a_add)
        if not donor and a_add in N_DONOR_ADDUCTS and a_n < w_n:
            return ("amine", str(a.get("formula")), a_add)
    return None


def _poorest_n(row, alts_all: list[dict]) -> int:
    """The fewest analyte nitrogens any stored reading of the row's ion carries:
    the winner's neutral and every same-ion alternative's (REAGENT_N_RICH_MIN
    asks whether even the N-poorest reading is nitrogen-rich)."""
    n = C.parse_formula(_txt(row.get("neutral_formula"))).get("N", 0)
    ion0 = _ion_counts(row.get("neutral_formula"), row.get("adduct"))
    if ion0 is None:
        return n
    for a in alts_all:
        if _ion_counts(a.get("formula"), a.get("adduct")) == ion0:
            n = min(n, C.parse_formula(_txt(a.get("formula"))).get("N", 0))
    return n


def _margin_density_tie(row, alts: list[dict], n_aliased: int,
                        n_stored: int) -> tuple[float | None, int, bool, bool]:
    """(margin to best real alternative, candidate density, capped?, tied?).

    margin None == no competing candidate in the search window. Aliases are
    already removed from `alts`; when any were removed, the stored tie flag /
    commentary tie may refer to an alias, so the verdict is recomputed."""
    if not alts:
        return None, 1, False, False
    eff = row.get("eff_score")
    if eff is not None and pd.notna(eff) \
            and any(a.get("eff_score") is not None for a in alts):
        # new ledgers: the arbitration's own effective scores, exact
        margins = [float(eff) - float(a["eff_score"]) for a in alts
                   if a.get("eff_score") is not None]
        margin = min(margins)
        n_close = sum(1 for m in margins if m < CLOSE_MARGIN)
        tied = margin < TIE_MARGIN
    else:
        # old ledger: the mechanical commentary holds the true eff margin --
        # but only trust it when no alias was filtered (it may name the alias)
        m = _TRAILS_RE.search(_txt(row.get("commentary")))
        wr = _winner_raw(row)
        if m and n_aliased == 0:
            margin = float(m.group(1))
            tied = "(TIE)" in _txt(row.get("commentary")) or margin < TIE_MARGIN
            n_close = 1 if margin < CLOSE_MARGIN else 0
            if wr is not None and len(alts) > 1:
                n_close = max(n_close, sum(
                    1 for a in alts
                    if _alt_raw(a) is not None and wr - _alt_raw(a) < CLOSE_MARGIN))
        elif wr is not None:
            raws = [r for r in (_alt_raw(a) for a in alts) if r is not None]
            if not raws:
                return None, 1, False, False
            margin = wr - max(raws)
            n_close = sum(1 for r in raws if wr - r < CLOSE_MARGIN)
            tied = margin < TIE_MARGIN
        else:
            return None, 1 + len(alts), False, False
    # stored alternatives are capped upstream (arbitrate keeps the top few);
    # if every stored one is close, the true density is a lower bound
    capped = n_stored >= 3 and n_close >= len(alts) and n_close > 0
    return margin, 1 + n_close, capped, tied


def density_text(density: int, capped: bool) -> str:
    return f">={density}" if capped else str(density)


#: where a file's tier calibration came from (the `tier_calibration` column on
#: its M0 rows and its batch_summary `per_file` entry): its own core
#: (`_calibrate`), the batch's pooled core (assignment/calpool.py), a calibration
#: file (`--tier-calibration`, assignment/calfile.py) pooled over runs of the same
#: reagent, polarity and scan range (`campaign`) or lent from another scan range,
#: or explicitly from another reagent (`lent`), or none
CAL_SOURCE_PER_FILE, CAL_SOURCE_POOLED, CAL_SOURCE_NONE = "per_file", "pooled", "none"
CAL_SOURCE_CAMPAIGN, CAL_SOURCE_LENT = "campaign", "lent"
#: the sources whose window a file borrows (not its own core)
BORROWED_SOURCES = (CAL_SOURCE_POOLED, CAL_SOURCE_CAMPAIGN, CAL_SOURCE_LENT)
#: ... of them, the windows a calibration file lends (the mass-error test floors their sigma, `_cal_z`)
FILE_SOURCES = (CAL_SOURCE_CAMPAIGN, CAL_SOURCE_LENT)
#: the window word a reason uses for a calibration of each source
_WINDOW_WORD = {CAL_SOURCE_PER_FILE: "calibrated window", CAL_SOURCE_POOLED: "batch-pooled calibrated window",
                CAL_SOURCE_CAMPAIGN: "campaign-pooled calibrated window",
                CAL_SOURCE_LENT: "lent calibrated window"}
#: ... and the accuracy word of the z-tail reason
_ACCURACY_WORD = {CAL_SOURCE_POOLED: "batch-pooled", CAL_SOURCE_CAMPAIGN: "campaign-pooled",
                  CAL_SOURCE_LENT: "lent"}
#: the M0 rows' column naming where their file's tier calibration came from
#: (CAL_SOURCE_PER_FILE / CAL_SOURCE_POOLED / CAL_SOURCE_CAMPAIGN / CAL_SOURCE_LENT /
#: CAL_SOURCE_NONE); NA on every other row
TIER_CALIBRATION = "tier_calibration"


class _Cal(tuple):
    """(mu, sigma) of the ppm error -- a plain 2-tuple for every `mu, sigma = cal`
    consumer -- that also carries the mass trend (masscal) as attributes:
    `a`, `b`, `sigma_t`, `mz_lo`, `mz_hi` (ppm = a + b*1000/mz on the backbone's
    m/z coverage; None = constant model), `abs_floor_mda`, the absolute floor
    on the trend sigma (from PassConfig.cal_abs_floor_mda), `source`, where
    the core came from (CAL_SOURCE_PER_FILE: the file's own; CAL_SOURCE_POOLED:
    the batch's pooled core, assignment/calpool.py), and `carry`, the batch axis
    model's edge carry the core was read under (PassConfig.axis_edge_carry;
    None = none): `_cal_z` adds it at a line's m/z."""
    def __new__(cls, mu, sigma, a=None, b=None, sigma_t=None, mz_lo=None, mz_hi=None,
                abs_floor_mda=MC.ABS_FLOOR_MDA, source=CAL_SOURCE_PER_FILE, carry=None):
        obj = super().__new__(cls, (mu, sigma))
        obj.a, obj.b, obj.sigma_t = a, b, sigma_t
        obj.mz_lo, obj.mz_hi = mz_lo, mz_hi
        obj.abs_floor_mda = abs_floor_mda
        obj.source = source
        obj.carry = carry
        return obj


def _cal_source(cal) -> str:
    """CAL_SOURCE_* of a calibration (None = CAL_SOURCE_NONE; a bare tuple is a file's own)."""
    if cal is None:
        return CAL_SOURCE_NONE
    return getattr(cal, "source", CAL_SOURCE_PER_FILE)


def core_point(r, kids_of) -> tuple[float, float] | None:
    """(ppm_error, mz) of one M0 row when it belongs to the calibration core,
    else None: pure-organic (no F/Cl/Br/Si/S, N <= 1), High/Good, isotopologue-
    backed (an iso_child row pointing at it -- `kids_of` = their counts by
    parent_peak_id -- or a stored isotopologue), |ppm| <= 15 (the gross-garbage
    guard). mz is NaN when the row has none. `_calibrate` and the batch-pooled
    core (assignment/calpool.py) read the same test."""
    counts = C.parse_formula(_txt(r.get("neutral_formula")))
    if any(counts.get(e, 0) for e in ("F", "Cl", "Br", "Si", "S")):
        return None
    if counts.get("N", 0) > 1:
        return None
    if base_confidence(r.get("confidence")) not in ("High", "Good"):
        return None
    if not ((kids_of.get(r["peak_id"], 0) > 0) or bool(_alts(r.get("isotopologues")))):
        return None
    p = r.get("ppm_error")
    if p is None or pd.isna(p) or abs(float(p)) > 15:   # gross-garbage guard
        return None
    return float(p), (float(r.get("mz")) if r.get("mz") is not None and not pd.isna(r.get("mz")) else np.nan)


def robust_centre(ppms, min_n: int) -> tuple[float, float, list]:
    """(mu, sigma, kept positions) of a core's ppm errors: median + scaled MAD
    (sigma floored at CAL_SIGMA_FLOOR) over the errors within 2 ppm of their
    median -- all of them when fewer than `min_n` are."""
    s = pd.Series(list(ppms), dtype=float)
    # Outlier guard is RELATIVE to the robust median, not a 0-centered |ppm|<=2
    # window: an absolute window excludes the entire backbone of a source with a
    # large systematic offset (the uronium instrument sits at ~-2.4 ppm), leaving
    # the tier engine uncalibrated. Centering on the median keeps the same core
    # for a well-calibrated source (where the median is ~0) AND for an offset one.
    center = float(s.median())
    core = s[(s - center).abs() <= 2.0]
    if len(core) < min_n:
        core = s
    mu = float(core.median())
    sigma = max(float(1.4826 * (core - mu).abs().median()), CAL_SIGMA_FLOOR)
    return mu, sigma, list(core.index)


def _calibrate(m0: pd.DataFrame, kids_of: pd.Series, *,
               abs_floor_mda: float = MC.ABS_FLOOR_MDA, carry=None) -> _Cal | None:
    """(mu, sigma) of the ppm-error distribution from the corroborated CHO/CHON
    core (a _Cal, which also carries the masscal trend when accepted), or None
    if the core is too small. Robust (median + scaled MAD). The core is
    deliberately pure-organic (no halogen/Si/S, N<=1), High/Good, and
    isotopologue-backed -- the assignments we are most certain are correct, so
    their mass errors define the instrument's real accuracy for this run
    (`core_point`). `abs_floor_mda` is PassConfig.cal_abs_floor_mda (its
    default when the caller has no cfg, e.g. a report-time re-tier). A batch
    whose file falls short calibrates it on a pooled core (calpool.py).
    `carry` (PassConfig.axis_edge_carry) puts a core row outside the batch axis
    model's scope within its reach on the carried scale -- its ppm less the
    model's edge value (masscal.edge_carry_at) -- and rides on the result."""
    ppms = []
    mzs = []
    for _, r in m0.iterrows():
        pt = core_point(r, kids_of)
        if pt is None:
            continue
        ppms.append(pt[0])
        mzs.append(pt[1])
    if len(ppms) < CAL_MIN_N:
        return None
    if carry:
        ppms = list(np.asarray(ppms, dtype=float) - MC.edge_carry_at(carry, np.asarray(mzs, dtype=float)))
    mu, sigma, _keep = robust_centre(ppms, CAL_MIN_N)
    # mass-dependent centre (masscal): fitted on the same core, when accepted
    fit = MC.fit_mass_trend(np.asarray(mzs, dtype=float)[np.asarray(_keep)],
                            np.asarray(ppms, dtype=float)[np.asarray(_keep)],
                            min_n=CAL_MIN_N, sigma_floor=CAL_SIGMA_FLOOR)
    if fit is not None:
        return _Cal(mu, sigma, fit.a, fit.b, fit.sigma, fit.mz_lo, fit.mz_hi,
                    abs_floor_mda=abs_floor_mda, carry=carry)
    return _Cal(mu, sigma, abs_floor_mda=abs_floor_mda, carry=carry)


def _cal_z(cal, ppm, mz=None) -> float:
    """Signed z of a ppm error against the tier calibration; mass-dependent
    centre and sigma (masscal.centre / sigma_at, clamped to the backbone range)
    when the fit exists and an m/z is given, else the constant ones. A line
    outside the batch axis model's scope within its reach (the calibration's
    `carry`) is judged at that centre plus the model's edge value. A constant
    window lent from a calibration file (CAL_SOURCE_CAMPAIGN / CAL_SOURCE_LENT,
    assignment/calfile.py) takes the same absolute floor (masscal.sigma_at,
    `abs_floor_mda`) a fitted trend's sigma takes: a file that ran no mass-error
    test of its own is not judged tighter than 0.03 mDa at low m/z."""
    mu, sigma = cal[0], cal[1]
    b = getattr(cal, "b", None)
    if b is not None and mz is not None and not pd.isna(mz):
        mu = MC.centre(cal.a, b, mz, cal.mz_lo, cal.mz_hi)
        sigma = MC.sigma_at(cal.sigma_t or sigma, mz, cal.abs_floor_mda)
    elif _cal_source(cal) in FILE_SOURCES and mz is not None and not pd.isna(mz):
        sigma = MC.sigma_at(sigma, float(mz), getattr(cal, "abs_floor_mda", MC.ABS_FLOOR_MDA))
    carry = getattr(cal, "carry", None)
    if carry and mz is not None and not pd.isna(mz):
        mu = MC.carried_centre(carry, mu, float(mz))
    return (float(ppm) - mu) / sigma


def _window_text(cal, mz) -> str:
    """The window a z-tail reason quotes: `mu±sigma ppm` as the calibration
    states it; for a calibration-file window (FILE_SOURCES) the sigma the test
    used at the line's m/z, with the absolute floor named when it bound
    (`_cal_z`)."""
    mu, sigma = cal[0], cal[1]
    if _cal_source(cal) in FILE_SOURCES and getattr(cal, "b", None) is None and mz is not None and not pd.isna(mz):
        used = MC.sigma_at(sigma, float(mz), getattr(cal, "abs_floor_mda", MC.ABS_FLOOR_MDA))
        if used > sigma:
            return (f"{mu:+.2f}±{used:.2f} ppm, the {getattr(cal, 'abs_floor_mda', MC.ABS_FLOOR_MDA):g} mDa floor "
                    f"at m/z {float(mz):.1f} over the window's ±{sigma:.2f}")
    return f"{mu:+.2f}±{sigma:.2f} ppm"


def _abs_floor(cfg) -> float:
    """PassConfig.cal_abs_floor_mda, or its default when no cfg is given."""
    return float(getattr(cfg, "cal_abs_floor_mda", MC.ABS_FLOOR_MDA))


def _carry(cfg):
    """PassConfig.axis_edge_carry (the batch axis model's edge carry), or None."""
    return getattr(cfg, "axis_edge_carry", None) if cfg is not None else None


def _with_carry(cal, carry) -> _Cal:
    """`cal` (a _Cal or a bare (mu, sigma)) with the edge carry `carry` on it."""
    return _Cal(cal[0], cal[1], getattr(cal, "a", None), getattr(cal, "b", None),
                getattr(cal, "sigma_t", None), getattr(cal, "mz_lo", None), getattr(cal, "mz_hi", None),
                abs_floor_mda=getattr(cal, "abs_floor_mda", MC.ABS_FLOOR_MDA), source=_cal_source(cal),
                carry=carry)


def lock_score_floor(cfg) -> float:
    """The ion score a certified reading (`LOCKED_SCORE_METHODS`) needs for tier
    Assigned:
    PassConfig.tau_suspect -- the edge of the engine's own Suspect band, under
    which `passes.core.confidence_label` rejects a reading outright -- or its
    default when no cfg is given."""
    v = getattr(cfg, "tau_suspect", None)
    if v is None:
        # lazy: the passes package loads modules that import this one
        from peaky.assignment.passes.config import PassConfig
        v = PassConfig.tau_suspect
    return float(v)


def tof_assign_floor(cfg) -> float | None:
    """The height (cps) under which a TOF M0 is Candidate whatever else
    corroborates it (C46), or None: off a TOF, with no cfg, or with no edge
    (`noise_edge_batch_cps`, else `noise_edge_cps`) to size it from."""
    if cfg is None or str(getattr(cfg, "instrument_type", "") or "").strip().lower() != "tof":
        return None
    edge = _tof_floor_edge(cfg)[0]
    return None if edge is None else TOF_ASSIGN_FLOOR_X_EDGE * edge


def _tof_floor_edge(cfg) -> tuple[float | None, str]:
    """(edge, 'batch' | 'file') the floor is sized from: the batch's typical
    edge where the batch set one, else the file's own."""
    for attr, label in (("noise_edge_batch_cps", "batch"), ("noise_edge_cps", "file")):
        e = getattr(cfg, attr, None)
        try:
            e = float(e) if e is not None else None
        except (TypeError, ValueError):
            e = None
        if e is not None and np.isfinite(e) and e > 0:
            return e, label
    return None, "file"


#: compute_tiers' default `cal`: calibrate on the ledger's own core (`_calibrate`)
OWN_CAL = object()


def _hc0_target_pass(r, formula: str, counts: dict) -> dict | None:
    """The batch's HC0 target pass at a whole-cluster row's line for its ion's (Br, Cl) set
    (halclusters.target_pass), or None (no worker state, no target at the line, no m/z)."""
    from peaky.batch import halclusters as HC
    mz = pd.to_numeric(r.get("mz"), errors="coerce")
    if HC.state() is None or not pd.notna(mz):
        return None
    ion = _ion_counts(formula, r.get("adduct")) or counts
    nbr, ncl = int(ion.get("Br", 0) or 0), int(ion.get("Cl", 0) or 0)
    tp = HC.target_pass(float(mz), nbr, ncl)
    return None if tp is None else dict(tp, ion_set=f"Br{nbr}Cl{ncl}")


def _r3_whole_cluster(tp: dict | None, alts_all: list) -> bool:
    """R3 for a whole-cluster row (the caller checks the family): True only when PEAKY_HC0_TIER is on, the
    worker HC0 state exists, its target pass at the row's line holds for the ion's set, and the row's
    `alternatives` parse to a non-empty list (the dispatch always writes the winner's own entry) with no
    `left` entry. Missing, unparsable or empty alternatives, or absent state: False (fail-closed)."""
    from peaky.batch import halclusters as HC
    if not HC.switch_on("tier") or HC.state() is None or tp is None or tp.get("kind") != "supported":
        return False
    if not alts_all:
        return False
    return not any(isinstance(a, dict) and a.get("hc0_status") == HC0_LEFT for a in alts_all)


def r3_note(tp: dict, het: str = "P") -> str:
    """The tier_reason part of a whole-cluster row the mono-isotopic rule let pass by R3."""
    return (f"mono-isotopic {het} rule answered by the whole-cluster HC0 read {tp['set']} (score "
            f"{tp['score']:.2f}, n20 {tp['n20']}; no alternative left after the HC0 set test)")


def hettype_note(a: dict) -> str:
    """The tier_reason part of a reading the heteroatom-type rule refused (listed, never tied)."""
    d = a.get("delta_mda")
    dtxt = f" ({float(d):+.3f} mDa)" if d is not None else ""
    return f"{a.get('ion') or a.get('formula')}{dtxt} {HC0_HETTYPES}"


def compute_tiers(ledger: pd.DataFrame, *, cfg=None, profile=None, cal=OWN_CAL,
                  _split_rows=None) -> pd.DataFrame:
    """One row per M0 peak: [peak_id, tier, tier_reason, candidate_density,
    density_capped]. Pure; does not mutate the ledger. `cfg` (a PassConfig)
    supplies cal_abs_floor_mda for the mass-error gate and tau_suspect for the
    lock score floor; None = their defaults. `profile` (the run's
    ContextProfile): with its NOx-skeleton reading on, an Assigned row the run
    admits only through that reading is Candidate (NOX_SKELETON_CAP_MARK), and a
    skeleton-only row left as it was says so (NOX_SKELETON_NOTE). `cal`: the
    mass calibration the z-tail gate reads -- by default the ledger's own
    (`_calibrate`); None = uncalibrated; a _Cal from elsewhere (the batch's
    pooled core, calpool.py), whose source the reasons name.


    A reagent-N isobar row (`_reagent_n_isobar`) is tiered on its ION's
    corroboration; the rules are run once more, split-aware, on those rows
    (`_split_rows`: the private second call -- isotopes set aside, only the
    channels that fix the nitrogen count counted, the isobar capping as it did
    until 0.10), and where the two verdicts differ the row's tier_reason says
    the split is open (`reagent_n_note`)."""
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    # the skeleton cap (NOX_SKELETON_CAP_MARK): which rows the NOx-skeleton reading
    # changed, and how ({} when the profile reads no skeletons)
    skel_own, skel_curated = skeleton_reliance_rows(m0, profile)
    # corroboration sources
    kids_of = ledger.loc[ledger["role"] == L.ROLE_ISO, "parent_peak_id"].value_counts()
    # ...and WHICH satellites, not just how many: a known-species commit that
    # bought its tier with a 34S twin has to be able to say so (see _known_route).
    kid_labels_of = (ledger.loc[ledger["role"] == L.ROLE_ISO]
                     .groupby("parent_peak_id")["iso_label"]
                     .agg(lambda s: sorted(set(s.dropna().astype(str)))).to_dict())
    # an acid-cluster row (Y [M+HNO3+NO3]-, acid_clusters.py) is the cluster of an anchor the
    # file committed, on a channel opened because of those anchors: never a second channel of Y
    m0_ch = m0[~m0["adduct"].astype(str).isin(C.ACID_CLUSTER_CHANNELS)]
    chan_count = m0_ch.groupby("neutral_formula")["adduct"].nunique()
    # the set of adducts each neutral is assigned under -- lets the reagent-N gate
    # ask whether a neutral has an N-FREE sibling channel (real discrimination) or
    # only N-donating channels (hollow diversity). See N_DONOR_ADDUCTS.
    adducts_of = m0_ch.groupby("neutral_formula")["adduct"].agg(
        lambda s: set(s.dropna().astype(str)))
    # (mu, sigma) ppm [+ the masscal trend], or None when uncalibrated
    if cal is OWN_CAL:
        cal = _calibrate(m0, kids_of, abs_floor_mda=_abs_floor(cfg), carry=_carry(cfg))
    elif cal is not None and getattr(cal, "carry", None) is None and _carry(cfg):
        # a calibration from elsewhere (the batch's pooled core) judges this file's lines
        # outside the batch axis model's scope at its centre plus the model's edge too
        cal = _with_carry(cal, _carry(cfg))
    # the window the reasons name: the file's own calibration, or the batch's pooled one
    window = _WINDOW_WORD.get(_cal_source(cal), "calibrated window")
    accuracy = _ACCURACY_WORD.get(_cal_source(cal), "calibrated")
    # primary detected channels = adducts carrying the High pass-1 backbone
    # (the unambiguous real reagent ions). A background channel that shows up
    # here (a genuine CO3-CIMS run) is treated as primary, not demoted.
    _bb = m0[m0["method"].astype(str).str.startswith("cheminfo+grid")
             & m0["confidence"].astype(str).str.startswith("High")]
    primary_channels = set(_bb["adduct"].dropna())
    # Detection floor a diagnostic satellite must clear to be picked at all. The
    # Si rule below argues from a MISSING 29Si/30Si twin, and that argument needs
    # the twin to have been within reach; see chem/isotopes.satellite_observable.
    # None (no cfg, or no gate resolved) -> nothing can be ruled out.
    try:
        sat_floor = cfg.height_cutoff if cfg is not None else None
    except RuntimeError:
        sat_floor = None
    # the counting-detector floor (C46): None off a TOF
    tof_floor = tof_assign_floor(cfg)
    floor_edge, floor_src = _tof_floor_edge(cfg) if tof_floor is not None else (None, "file")
    # the score a locked reading (pass-0 known species, pass-7 certified) needs
    score_floor = lock_score_floor(cfg)
    # the twin test's window: the exact-offset one on an Orbitrap-class run
    twin_ppm = SAT.twin_ppm(cfg)
    # fluorine by evidence: each F reading's CF2 ladder in this file (fluorine.py)
    f_ladder = FL.verdicts(ledger, cfg=cfg)
    # the series hold (fluorine.series_alias_holds): on a 15N-nitrate ledger a row
    # whose untested F / S count has an open 15N alias takes no series credit --
    # the C2F3 -> H2^NO4 / C8S -> H^NO7 swap keeps every series step
    alias_holds = FL.series_alias_holds(ledger, cfg=cfg)
    # the isotope-gated families' hold (GATED_HOLD): their own-line window (None
    # off an Orbitrap-class run: nothing is seen) and the file's real lines,
    # read once and only when such a row exists
    own_win = SAT.own_line_window_ppm(cfg)
    own_lines = None

    split_aware = _split_rows is not None
    rows, isobars = [], {}
    for _, r in m0.iterrows():
        if split_aware and r["peak_id"] not in _split_rows:
            continue
        formula = _txt(r.get("neutral_formula"))
        counts = C.parse_formula(formula)
        base = base_confidence(r.get("confidence"))
        alts_all = _alts(r.get("alternatives"))
        alts, n_aliased = _drop_decomposition_aliases(r, alts_all)
        n_stored = len(alts_all)
        # the whole-cluster halogen family (HALCLUSTER_METHOD): the batch's HC0 target pass at the row's
        # line, for its ion's (Br, Cl) set (halclusters.target_pass; None without worker state or off a
        # target), read by the twin (b5), the gated read and R3 alike; its alternatives tie only where
        # they are `left` (same set, passing the HC0 set test): an excluded, refused or same-ion reading
        # is listed, never tied
        halc = SAT.base_method(_txt(r.get("method"))) == HALCLUSTER_METHOD
        hc0_tp = _hc0_target_pass(r, formula, counts) if halc else None
        halc_alts = halc and any(isinstance(a, dict) and "hc0_status" in a for a in alts_all)
        if halc_alts:
            alts = [a for a in alts_all if a.get("hc0_status") == HC0_LEFT]
            n_aliased = sum(1 for a in alts_all if a.get("hc0_status") == HC0_SAME_ION)
            n_stored = len(alts)
        margin, density, capped, tied = _margin_density_tie(
            r, alts, n_aliased, n_stored)
        if n_aliased == 0 and not halc_alts:
            # the arbitration's stored verdict is authoritative when no alias
            # polluted the runner-up slot (a whole-cluster row's listed readings
            # carry their scores and statuses: its tie is read off them)
            stored = _truthy(r.get("tied"))
            if stored is not None:
                tied = stored
            elif "(TIE)" in _txt(r.get("commentary")):
                tied = True
        iso_ev = (kids_of.get(r["peak_id"], 0) > 0) or bool(_alts(r.get("isotopologues")))
        # ...and in the other direction: the cluster row does not borrow its anchor's
        # channels either (Y on [M+NO3]- and [M-H]- is two channels of Y, not of the
        # cluster ion), matching evidence._measure, which reads the row ion-only
        acid_cluster_row = _txt(r.get("adduct")) in C.ACID_CLUSTER_CHANNELS
        n_chan = 0 if acid_cluster_row else int(chan_count.get(formula, 0))
        cross_channel = n_chan >= 2
        has_anchor = pd.notna(r.get("anchor_peak_id")) or pd.notna(r.get("series_unit"))
        alias_hold = alias_holds.get(r["peak_id"])
        if alias_hold:
            has_anchor = False
        # reagent-N isobar (positive mode): the winner and a same-ion alias disagree
        # only on the nitrogen count, which isotopes and N-donating channels cannot
        # settle. That doubt is the SPLIT's, not the ion's (REAGENT_N_OPEN_MARK): the
        # tier reads the ion's own corroboration. Only the split-aware call
        # downgrades the corroboration to what fixes the nitrogen count: an N-free
        # sibling channel, the joint NH4+urea pair, or a series anchor.
        reagent_n = _reagent_n_isobar(r, alts_all)
        nfree_sib = nh4_urea = second_chan = False
        split_cross = cross_channel
        if reagent_n:
            adset = adducts_of.get(formula, set())
            if reagent_n[0] == "donor":
                nfree_sib = any(a not in N_DONOR_ADDUCTS for a in adset)
                nh4_urea = {"[M+NH4]+", "[M+(CH4N2O)H]+"}.issubset(adset)
                split_cross = nfree_sib or nh4_urea  # hollow N-only diversity doesn't count
            else:
                # the amine side: the N-poorer alias can present as THIS ion only,
                # so any second channel of the protonated neutral discriminates
                second_chan = len(adset) >= 2
                split_cross = second_chan
            if split_aware:
                iso_ev = False                    # same ion => isotopes tell nothing
                cross_channel = split_cross
            else:
                isobars[r["peak_id"]] = (formula, r.get("adduct"), reagent_n, split_cross or has_anchor, (
                    "an N-free sibling channel" if nfree_sib
                    else "the joint [M+NH4]+/[M+urea·H]+ pair (unfakeable by one neutral)" if nh4_urea
                    else "a second ionization channel of the protonated neutral" if second_chan
                    else "series-anchor support"))
        # the isobar caps (and words a fixed count) only in the split-aware call
        cap_n = reagent_n if split_aware else None
        # ...and the ion's own bar on such a row: the N-poorest reading's nitrogens
        n_poor = _poorest_n(r, alts_all) if reagent_n else 0
        corroborated = iso_ev or cross_channel or has_anchor
        # R3: the mono-isotopic P / I rule (and only that rule) yields to a whole-cluster target pass with no
        # alternative left; `corroborated` is never touched, so every other gate keeps its own condition
        r3_whole_cluster = halc and _r3_whole_cluster(hc0_tp, alts_all)
        degen_density, mass_degenerate = _degeneracy(r)
        # admission provenance: a peak that was eligible for formula search only
        # because its m/z bin PERSISTS across the batch (below the height gate)
        # is a real ion, but at that intensity the isotopologues are sub-count,
        # so nothing constrains WHICH formula it got. Persistence gates entry;
        # only corroboration may gate the tier (see assignment/admission.py).
        # null-safe: admitted_by is float NaN on a row the admission gate never
        # stamped (NaN is truthy, so the old `or ""` read gave "nan" -- False by
        # accident) and pd.NA on an offline ledger, where `pd.NA or ""` RAISES.
        _adm = r.get("admitted_by")
        persist_only = isinstance(_adm, str) and _adm == "occurrence"

        method = _txt(r.get("method"))
        # the picked peak's separability (assignment/resolvability.py) and the
        # diagnostic-satellite verdict on the neutral's Br / Cl / S (assignment/
        # satellites.py) -- read once here, worded in the reasons below. Si keeps
        # its own rule further down (on a TOF its 29Si M+1 is unresolved from 13C).
        _rv = r.get("resolvability")
        resolv = _rv.strip() if isinstance(_rv, str) else ""
        _sep = float(r.get("sep_hwhm")) if pd.notna(r.get("sep_hwhm")) else float("nan")
        _dc = float(r.get("d_crit_hwhm")) if pd.notna(r.get("d_crit_hwhm")) else float("nan")
        twin = None
        if halc and hc0_tp is not None:
            # b5: the twin of a whole-cluster row is its HC0 target pass (supported / refuted for the ion's
            # set); the per-file 81Br read of a blended cluster is not the row's evidence. Without a pass at
            # the line (no worker state, no target there) the per-file read stands, as for any row
            twin = {"kind": hc0_tp["kind"], "twin": hc0_tp["ion_set"], "why": hc0_tp["why"], "hc0": True}
        elif not method.startswith(("known:", "ion_only:")):
            _el = SAT.twin_element(counts, elements=SAT.TIER_ELEMENTS)
            if _el:
                _ion = _ion_counts(formula, r.get("adduct")) or counts
                twin = SAT.twin_verdict(ledger, r["peak_id"], _ion, sat_floor, element=_el,
                                        masked_by=SAT.reagent_masks(_el, counts, _ion), ppm=twin_ppm)
                if alias_hold and _el == "S":
                    # the series hold read the 34S position (fluorine.s_line_read): a
                    # line far above the 34S line's prediction is another ion's, so
                    # neither the hold nor the tier reads it as the S count's line
                    twin = FL.s_line_read(twin)
        # a heteroatom an isotope-gated pass-3 family proposed (contexts.family_iso_gate:
        # the positive sources' organosulfur_34s / organochlorine) stands on its own
        # line or not at all: read it again here (satellites.own_line)
        gated = None
        _bm = SAT.base_method(method)
        if _bm.startswith("contaminant:"):
            from peaky.chem import contexts as X
            _gel = X.family_iso_gate(_bm.split(":")[1])
            _gion = (_ion_counts(formula, r.get("adduct")) or counts) if _gel else {}
            if _gel and int(_gion.get(_gel, 0) or 0) > 0 and halc and hc0_tp is not None:
                # the whole-cluster family's own line is its HC0 target pass (without one at the line: the
                # per-file own-line read below, as for any gated family)
                gated = {"confirmed": hc0_tp["kind"] == "supported", "why": hc0_tp["why"]}
            elif _gel and int(_gion.get(_gel, 0) or 0) > 0:
                if own_lines is None:
                    own_lines = SAT._peak_lines(ledger, artifacts=False)
                gated = SAT.own_line(own_lines[0], own_lines[1], r.get("mz"), r.get("height"), _gion, _gel,
                                     window_ppm=own_win)
            if gated is not None:
                gated["element"] = gated.get("element", _gel)
                gated["family"] = _bm.split(":")[1]
                gated["n"] = int(_gion[_gel])
        tier, reason = TIER_ASSIGNED, ""
        _h0 = r.get("height")
        _h0 = float(_h0) if pd.notna(_h0) else None
        # the ion's own match score, as the commit recorded it (None when none was)
        _isc = pd.to_numeric(r.get("ion_score"), errors="coerce")
        _isc = float(_isc) if pd.notna(_isc) else None
        if tof_floor is not None and _h0 is not None and _h0 < tof_floor:
            # C46: a handful-of-ions centroid on a counting detector. Whatever
            # hangs under it (a kid, a series step) is itself sub-edge, so it
            # is no corroboration; the rule is unconditional and comes first.
            tier = TIER_CANDIDATE
            reason = (f"sub-edge centroid on a counting detector: {_h0:.3g} counts against the "
                      f"{'batch' if floor_src == 'batch' else 'file'}'s detection edge "
                      f"{floor_edge:.3g} ({TOF_ASSIGN_FLOOR_X_EDGE:g}x = {tof_floor:.3g}); a line this "
                      "faint is itself read as undetectable, so neither its mass nor any isotope "
                      "line it predicts can be tested, and a low-signal file picks hundreds of "
                      "such centroids (Candidate for want of evidence, not against it)")
        elif method.startswith("known:solvent_cluster"):
            # a source-solvent cluster whose composition has NO covalent reading
            # (the implied neutral's DBE is negative). Its own gate is the
            # ladder, not the own-twin check the halide known species earn their
            # tier with, so it says so in its own terms.
            reason = ("source-solvent cluster ion with no possible covalent "
                      "reading (the implied neutral has DBE < 0): committed on "
                      "exact mass plus an exact ladder step off an observed "
                      "monomer channel")
        elif (method.startswith(LOCKED_SCORE_METHODS) and _isc is not None
              and _isc < score_floor):
            # a certificate decides which formula the peak is read as; it does
            # not make the spectrum carry it. Under the engine's own Suspect band
            # edge the scorer lends the member no support (see LOCKED_SCORE_METHODS).
            tier = TIER_CANDIDATE
            reason = (f"certified neutral (pass-7 multi-channel certificate) with ion score "
                      f"{_isc:.2f}, under the engine's Suspect band edge ({score_floor:.2f}): "
                      "the certificate converges the channels' neutral masses, but this "
                      "ion's match score does not support it at the identification bar")
        elif method.startswith("known:"):
            reason = ("known species (pass-0 locked list, mass + own-twin "
                      "self-consistency gated)"
                      + _known_route(r, n_chan,
                                     kid_labels_of.get(r["peak_id"], ())))
        elif method.startswith("cluster:solvent"):
            # A source-solvent cluster ion whose composition ALSO reads as a
            # covalent neutral ([(C2H6O)2-H]+ == protonated C4H10O2). The
            # cluster reading is committed -- a same-ion split goes to the
            # adduct reading, the same policy `_drop_decomposition_aliases`
            # applies -- but nothing in MS1 can prove it, so it is capped here.
            # Not a score/mass failure, which is what the Low-confidence branch
            # below would have called it: the mass is exact and the ladder is
            # intact; it is the ISOMER that is unfalsifiable.
            tier = TIER_CANDIDATE
            reason = ("source-solvent cluster ion with a same-ion covalent "
                      f"reading ({(alts_all[0].get('formula') if alts_all else '?')}"
                      " on a monomer channel): a proton/hydride-bound cluster and "
                      "its covalent isomer are one ion with one isotope pattern, "
                      "so MS1 cannot discriminate them")
        elif base in ("Low", "Suspect"):
            tier = TIER_CANDIDATE
            reason = (f"{base} confidence: score/mass evidence below the "
                      "identification bar")
        elif twin is not None and twin["kind"] == "refuted":
            # the spectrum contradicts the heteroatom count: a diagnostic line the
            # file could show (predicted at >= 4x its noise edge) is absent, or sits
            # under 0.6x its prediction. Physics, not bookkeeping -- a second channel
            # or a series step cannot put back a line that is not there.
            tier = TIER_CANDIDATE
            reason = f"{twin['twin']} count refuted by its isotope envelope: {twin['why']}"
        elif gated is not None and not gated["confirmed"]:
            # the gated family admits the element on its own line alone (the context
            # budgets none, or the grid never proposes it); where that line was
            # untestable the reading committed, and nothing else tests the element: a
            # 13C child pins the carbons, a second channel or a series step the
            # neutral mass -- none of them the sulfur or the chlorine
            tier = TIER_CANDIDATE
            reason = (f"{GATED_HOLD}: {gated['element']}{gated['n']} proposed by the isotope-gated "
                      f"{gated['family']} family without its own line ({gated['why']}); that line is the "
                      "one evidence the route admits the element on, so no isotope / cross-channel / "
                      "series corroboration lifts the reading past Candidate")
        elif persist_only and not corroborated:
            tier = TIER_CANDIDATE
            _occ = r.get("occurrence")
            reason = ("persistent-weak: eligible by persistence only (m/z bin in "
                      + (f"{float(_occ):.0%} of spectra" if pd.notna(_occ) else "the batch")
                      + ", below the height gate) with no isotopologue / cross-channel "
                      "/ series corroboration -- the ion is real, the formula is a "
                      "mass-only claim")
        elif counts.get("O", 0) > O_MAX_IDENTIFIED:
            tier = TIER_CANDIDATE
            reason = (f"O{counts['O']} exceeds validated chemistry for this "
                      "matrix (flagships top out at O7); mass sits in the "
                      "unexplained C/H-lattice region -- likely a lattice "
                      "family member wearing a CHO(N) mass fit")
        elif counts.get("Br", 0) >= 1 and counts.get("Cl", 0) >= 1 and not halc:
            # (skipped for the whole-cluster family: its backbone candidates are its listed
            # alternatives, which the tie test reads)
            tier = TIER_CANDIDATE
            reason = ("mixed Br/Cl halogenation: the isotope envelope pins the "
                      "halogen count but the backbone candidates stay ambiguous")
        elif (counts.get("F", 0) >= 1 and counts.get("H", 0) > 1
              and counts["F"] < F_H_COHERENCE * counts["H"] and not iso_ev
              and not (r["peak_id"] in f_ladder and f_ladder[r["peak_id"]].full)):
            # F is monoisotopic: no isotope evidence can confirm a fluorine
            # count, and a partially-fluorinated reading (H-rich, sub-PFAS F)
            # is the classic mass-fit absorber. A 13C child is the one real
            # discriminator (it pins the carbon count), so it rescues. So does
            # a CF2 ladder (fluorine.py): with enough lines the reading is not
            # refused but stays Candidate; with enough COMMITTED members the
            # normal tier rules below apply (the branch is skipped).
            tier = TIER_CANDIDATE
            _fl = f_ladder.get(r["peak_id"])
            if _fl is not None and _fl.lift:
                reason = (f"partially-fluorinated reading (F{counts['F']}/H{counts['H']}): "
                          + FL.lift_note(_fl))
            else:
                reason = (f"partially-fluorinated reading (F{counts['F']}/H{counts['H']}) "
                          "below PFAS-like F/H coherence; F has no minor isotope, so "
                          "the fluorine count is a mass-only claim with no possible "
                          "isotope confirmation"
                          + (f"; {FL.veto_note(_fl)}" if _fl is not None and _fl.veto else ""))
        elif counts.get("Si", 0) >= 1 and not corroborated:
            # Si carries a genuine, diagnostic 29Si(4.7%)+30Si(3.1%) M+1/M+2 twin,
            # so a real silicon species confirms it (a multi-Si siloxane trivially;
            # its combined 29Si is well above the isotope floor). An unconfirmed Si
            # with no cross-channel / series support is almost always a PDMS/silanol
            # mass coincidence -- mass space is dense with Si formulas. The
            # arbitration het-iso gate already discounts it; this is the
            # belt-and-suspenders catch for any that still won the M0 slot.
            #
            # The TIER is the same either way -- an uncorroborated formula has no
            # evidence for its silicon and must not read as Assigned -- but the
            # REASON has to be true. On a peak whose twin is predicted below the
            # detection floor the "must appear if real" premise is simply false,
            # and stating it records a refutation that never happened. Say what
            # actually holds: nothing could have tested the claim (the same
            # reading the arbitration gate and the reflist rescue take).
            tier = TIER_CANDIDATE
            _h = r.get("height")
            _h = float(_h) if pd.notna(_h) else None
            if _h is None or ISO.satellite_observable("Si", counts["Si"], _h, sat_floor):
                reason = (f"Si{counts['Si']} with no confirmed 29Si/30Si satellite and "
                          "no cross-channel / series corroboration: silicon has a strong "
                          "M+1/M+2 twin that must appear if real, so this is a mass-only "
                          "claim (likely a PDMS/silanol coincidence)")
            else:
                reason = (f"Si{counts['Si']} untestable at this intensity: the 29Si/30Si "
                          "twin is predicted below the detection floor, so its absence "
                          "refutes nothing -- and with no cross-channel / series "
                          "corroboration either, nothing supports the silicon count "
                          "(Candidate for want of evidence, not against it)")
        elif (counts.get("P", 0) >= 1 or counts.get("I", 0) >= 1) and not (corroborated or r3_whole_cluster):
            # P (31P) and I (127I) are truly mono-isotopic: no isotope twin can ever
            # confirm the heteroatom count, so a bare P/I mass fit is unfalsifiable
            # from accurate mass alone. A real organophosphate / iodo-species is
            # corroborated by a second ionization channel (e.g. malathion across
            # [M+H]+/urea/NH4) or a homologous series; pass-0 known: organophosphates
            # are exempt (handled above). Without any of that -- the classic
            # orphan-adduct phantom (a P formula sitting only on the peaky-internal
            # [M+NH4]+, latching a neighbour's 15N satellite) -- the count is a
            # mass-only claim.
            het = "P" if counts.get("P", 0) >= 1 else "I"
            tier = TIER_CANDIDATE
            reason = (f"mono-isotopic {het} with no cross-channel / series "
                      f"corroboration: {het} has no minor isotope, so the {het} "
                      "count is a mass-only claim with no possible isotope "
                      "confirmation and no independent channel to fix it")
        elif (twin is not None and twin["kind"] == "untestable" and sat_floor is not None
              and not corroborated):
            # the line that would prove the heteroatom is predicted under 4x this
            # file's noise edge (or the reagent's own halogen line fills its window):
            # nothing could have tested the count, and nothing else supports it
            tier = TIER_CANDIDATE
            reason = (f"{twin['twin']}{counts.get(twin['twin'], 0)} untestable at this intensity: "
                      f"{twin['why']}; with no isotope / cross-channel / series corroboration "
                      "nothing supports the heteroatom count (Candidate for want of evidence, "
                      "not against it)")
        elif resolv in ("blended", "unresolvable") and not corroborated:
            # the picked centroid is not the ion's own: a neighbour within the
            # bimodality separation (assignment/resolvability.py) displaces it, so
            # the mass the formula was fitted to carries the neighbour's pull
            tier = TIER_CANDIDATE
            if resolv == "unresolvable":
                reason = (f"unresolvable peak: the nearest picked neighbour is {_sep:.2f} HWHM away, "
                          "under the 0.4-HWHM fit floor (one observable, not two), so the fitted "
                          "mass is not this ion's own; no isotope / cross-channel / series "
                          "corroboration")
            else:
                reason = (f"blended peak: the nearest picked neighbour is {_sep:.2f} HWHM away and "
                          f"two peaks of this height ratio separate only beyond {_dc:.2f}, so the "
                          "centroid is displaced and the fitted mass is not this ion's own; no "
                          "isotope / cross-channel / series corroboration")
        elif cap_n and not corroborated:
            # positive-mode reagent-N isobar with nothing to fix the nitrogen
            # count: the ion reads equally as an N-free neutral on an N-donating
            # reagent adduct or as the protonated N-heavier neutral, and there is
            # no discriminating channel and no anchor -- on either side of the pair.
            tier = TIER_CANDIDATE
            if reagent_n[0] == "donor":
                reason = (f"reagent-N isobar unresolved: {formula} {r.get('adduct')} "
                          "is the same ion as a protonated N-heavier neutral, and no "
                          "N-free channel / joint NH4+urea / series anchor fixes the "
                          "nitrogen count (isotopes cannot — identical ion)")
            else:
                reason = (f"reagent-N isobar unresolved: {formula} {r.get('adduct')} "
                          f"is the same ion as {reagent_n[1]} {reagent_n[2]} (the "
                          "N-poorer neutral on an N-donating reagent adduct), and no "
                          "second channel / series anchor fixes the nitrogen count "
                          "(isotopes cannot — identical ion)")
        elif reagent_n and not corroborated and n_poor >= REAGENT_N_RICH_MIN:
            # the ion's own bar where the isobar no longer caps (the split-aware call
            # never gets here: its cap above takes the row first): every reading of
            # this ion is nitrogen-rich and nothing but its mass supports it
            tier = TIER_CANDIDATE
            reason = (f"{REAGENT_N_RICH_MARK}: every stored reading of this ion carries "
                      f">= {n_poor} analyte nitrogens and no isotope / cross-channel / series "
                      "corroboration pins its composition; an N-rich composition on mass "
                      "alone is speculative (Candidate for want of evidence, not against it)")
        elif tied and not (cross_channel or has_anchor):
            # a spectral eff-score tie cannot be broken by isotopes (they are
            # already in the score) -- only extra-spectral corroboration
            # (second channel, series anchor) rescues a tied winner
            alt0 = alts[0].get("formula", "?") if alts else "?"
            tier = TIER_CANDIDATE
            reason = (f"near-tie: best alternative ({alt0}) within "
                      f"{TIE_MARGIN} effective score")
        elif density > 1 and not corroborated:
            tier = TIER_CANDIDATE
            reason = (f"{density - 1} alternative(s) within {CLOSE_MARGIN} "
                      "effective score and no isotope / cross-channel / "
                      "series corroboration to discriminate")
        elif (str(r.get("adduct")) in BACKGROUND_CHANNELS
              and str(r.get("adduct")) not in primary_channels
              and not corroborated):
            tier = TIER_CANDIDATE
            reason = (f"background air-ion channel {r.get('adduct')} is not a "
                      "primary detected reagent channel for this sample and the "
                      "assignment has no isotope / cross-channel / series "
                      "corroboration (an unsupported +CO3/+O2 mass fit)")
        elif (cal is not None and not corroborated
              and pd.notna(r.get("ppm_error"))
              and abs(_cal_z(cal, r["ppm_error"], r.get("mz"))) > Z_TAIL_DEMOTE):
            z = _cal_z(cal, r["ppm_error"], r.get("mz"))
            tier = TIER_CANDIDATE
            reason = (f"mass error {float(r['ppm_error']):+.2f} ppm is {z:+.1f}"
                      f"σ off the {accuracy} instrument accuracy "
                      f"({_window_text(cal, r.get('mz'))}) with no isotope / "
                      "cross-channel / series corroboration "
                      "(mass-error-distribution test)")
        elif mass_degenerate and not corroborated:
            # the honest cross-family degeneracy audit says many distinct
            # plausible ions share this mass; "unique in the calibrated window"
            # was only true inside the narrow per-pass box. With no isotope /
            # cross-channel / series corroboration there is nothing to break the
            # tie, so the mass is NOT identifiable from accurate mass alone.
            tier = TIER_CANDIDATE
            if degen_density is not None:
                reason = (f"mass-degenerate: {degen_density} plausible formulas "
                          f"share this mass within the {window} "
                          "(degeneracy audit) and no isotope / cross-channel / "
                          "series corroboration to break the tie — not "
                          "identifiable from accurate mass alone")
            else:
                reason = ("mass-saturated window (degeneracy audit) with no "
                          "isotope / cross-channel / series corroboration to "
                          "break the tie — not identifiable from accurate mass "
                          "alone")
        elif cap_n:
            # resolved reagent-N isobar: nitrogen count IS pinned -- say how, and
            # do NOT claim 'unique in the window' (the same-ion N-heavier reading
            # exists; it is simply ruled out by the discriminating channel).
            how = ("an N-free sibling channel" if nfree_sib
                   else "the joint [M+NH4]+/[M+urea·H]+ pair (unfakeable by one "
                        "neutral)" if nh4_urea
                   else "a second ionization channel of the protonated neutral" if second_chan
                   else "series-anchor support")
            reason = f"reagent-N isobar: nitrogen count fixed by {how}"
        else:
            parts = []
            if density == 1:
                # "unique in the calibrated window" is a statement of the
                # degeneracy audit; where it never ran (an uncalibrated file:
                # degeneracy.measure_degeneracy skipped, no stamp) the search
                # merely stored no rival -- say that, not uniqueness (C42c).
                parts.append((f"unique formula in the {window}"
                              if degen_density is not None else
                              "no rival formula in the search window (degeneracy not "
                              "measured" + ("" if cal is not None else
                                            ": file uncalibrated") + ")")
                             + (f" ({n_aliased} same-ion decomposition "
                                "reading(s) excluded)" if n_aliased else ""))
            else:
                parts.append(f"best of {density_text(density, capped)} candidates "
                             f"(margin {margin:.2f})" if margin is not None else
                             f"best of {density_text(density, capped)} candidates")
            if iso_ev:
                parts.append("isotopologue-confirmed")
            if cross_channel:
                parts.append("seen in a second ionization channel")
            if has_anchor:
                parts.append("series-anchor support")
            if twin is not None and twin["kind"] == "supported" and twin.get("hc0"):
                parts.append(f"{twin['twin']} on its whole blended cluster (HC0 score {hc0_tp['score']:.2f}, "
                             f"n20 {hc0_tp['n20']}; formula decided among "
                             f"{sum(1 for a in alts_all if a.get('hc0_status') != HC0_WINNER)} listed "
                             "alternatives)")
            elif twin is not None and twin["kind"] == "supported":
                parts.append(f"{twin['twin']} envelope line present in the spectrum")
            elif twin is not None and twin["kind"] == "untestable" and sat_floor is not None:
                parts.append(f"{twin['twin']} count untested "
                             f"({twin.get('untested') or 'its line predicted under the floor'})")
            if gated is not None and not halc:
                parts.append(f"{gated['element']}{gated['n']} on its own line (isotope-gated "
                             f"{gated['family']}: {gated['why']})")
            if resolv in ("blended", "unresolvable"):
                parts.append(f"{resolv} peak ({_sep:.2f} HWHM from its neighbour), carried by "
                             "the corroboration")
            reason = "; ".join(parts)
        if (tier == TIER_ASSIGNED and r3_whole_cluster and not corroborated
                and (counts.get("P", 0) >= 1 or counts.get("I", 0) >= 1)):
            reason = ((reason + "; ") if reason else "") + r3_note(hc0_tp, "P" if counts.get("P", 0) else "I")
        if halc:
            for a in alts_all:
                if isinstance(a, dict) and a.get("hc0_status") == HC0_HETTYPES:
                    reason = ((reason + "; ") if reason else "") + hettype_note(a)
        if alias_hold:
            # the series credit the hold withheld, and why (the evidence scale's
            # `anchor` axis reads the mark: fluorine.SERIES_ALIAS_MARK)
            reason = ((reason + "; ") if reason else "") + alias_hold
        _skel = skel_own.get(r["peak_id"]) or skel_curated.get(r["peak_id"])
        if _skel:
            # the skeleton reading (-ONO2 / -NO2 groups read off) presumes
            # organonitrate chemistry, which MS1 cannot confirm for one formula:
            # Candidate, never Assigned (a curated reading keeps its tier, noted)
            if tier == TIER_ASSIGNED and r["peak_id"] in skel_own:
                tier = TIER_CANDIDATE
                reason = (f"{NOX_SKELETON_CAP_MARK}: {formula} {_skel}; the reading (-ONO2 / -NO2 groups read "
                          "off) presumes organonitrate chemistry that MS1 cannot confirm"
                          + ("; an N3 reading is also C2 + D + O within 0.2 mDa (a deuterated product)"
                             if counts.get("N", 0) >= 3 else "")
                          + (f" (otherwise Assigned: {reason})" if reason else ""))
            else:
                reason = ((reason + "; ") if reason else "") + (
                    _HOP_NOTE if _skel in (_HOP_ANCHOR, _HOP_COMPLETION) else NOX_SKELETON_NOTE)
        rows.append({"peak_id": r["peak_id"], "tier": tier, "tier_reason": reason,
                     "candidate_density": density, "density_capped": capped})
    out = pd.DataFrame(rows, columns=["peak_id", "tier", "tier_reason",
                                      "candidate_density", "density_capped"])
    if isobars:
        # the split-aware verdict of the reagent-N rows says what the doubt is; the
        # tier never takes it. A row another rule holds the same way keeps its
        # reason word for word; a fixed count keeps its wording where both read
        # Assigned; otherwise the ion's reason gains the note.
        # the same calibration as the ion's verdict (a lent pooled window, or
        # none): a split verdict judged in another window would differ for a
        # reason that is not the split
        split = compute_tiers(ledger, cfg=cfg, profile=profile, cal=cal,
                              _split_rows=set(isobars)).set_index("peak_id")
        for k in out.index[out["peak_id"].isin(isobars)]:
            pid = out.at[k, "peak_id"]
            s_tier, s_reason = split.at[pid, "tier"], split.at[pid, "tier_reason"]
            tier, reason = out.at[k, "tier"], out.at[k, "tier_reason"]
            if (s_tier, s_reason) == (tier, reason):
                continue
            if s_tier == tier == TIER_ASSIGNED:
                out.at[k, "tier_reason"] = s_reason
            else:
                formula, adduct, flag, fixed, how = isobars[pid]
                out.at[k, "tier_reason"] = ((reason + "; ") if reason else "") + reagent_n_note(
                    formula, adduct, flag, fixed=fixed, how=how)
    return out


# ---------------------------------------------------------------------------
# the ION's own M+2 line on a TOF (satellites.heavy_line_verdict)
# ---------------------------------------------------------------------------
#: a committed line farther than this from its ion's all-light m/z sits on a
#: heavy isotopologue; its M+2 is not where the test would look
TOF_M2_MONO_DA = 0.5
TOF_M2_COLUMNS = ["peak_id", "ion", "label", "ratio", "pred", "obs", "status", "window_ppm", "floor"]


def _fwhm_at(rp, mz: np.ndarray) -> np.ndarray:
    """The width model's FWHM (Da) at each m/z (chem.resolution.Resolution.fwhm, vectorised)."""
    return float(rp.coef) * np.power(np.asarray(mz, dtype=float), float(rp.exponent)) + float(rp.offset)


def tof_m2_verdicts(ledger: pd.DataFrame, *, cfg=None, resolving_power=None, scoring=None):
    """The ION's own M+2 line of every M0 row whose ion carries Br or Cl, on a
    TOF: one row per tested M0 (TOF_M2_COLUMNS; status = the
    satellites.heavy_line_verdict verdict). None when the test cannot run: off
    a TOF or with no detection edge (`tof_assign_floor` is None), or with no
    width model (`resolving_power`, a chem.resolution.Resolution: the blend
    guards need the peak width). `scoring` is the file's scoring snapshot (its
    fitted `sigma_ppm` and the scorer's `mz_tolerance_ppm` size the window;
    satellites.heavy_line_window_ppm).

    The lines are every real picked peak of the file (synthetic composite
    sub-peaks are no line); the parent's height is its own share of a
    composite (height x assigned_fraction). A row committed on a heavy
    isotopologue (TOF_M2_MONO_DA off its ion's all-light m/z) is not tested."""
    floor = tof_assign_floor(cfg)
    if floor is None or resolving_power is None or ledger is None or not len(ledger):
        return None
    from peaky.chem.resolution import Resolution
    try:
        rp = Resolution.coerce(resolving_power)
    except (TypeError, ValueError):
        return None
    sc = scoring if isinstance(scoring, dict) else {}
    win = SAT.heavy_line_window_ppm(sc.get("sigma_ppm"), sc.get("mz_tolerance_ppm"))
    mz_all = pd.to_numeric(ledger["mz"], errors="coerce")
    h_all = pd.to_numeric(ledger["height"], errors="coerce")
    real = ~(ledger["synthetic"].map(_truthy).fillna(False).astype(bool)
             if "synthetic" in ledger.columns else pd.Series(False, index=ledger.index))
    keep = real & mz_all.notna() & (h_all > 0)
    lines_mz = mz_all[keep].to_numpy(dtype=float)
    lines_h = h_all[keep].to_numpy(dtype=float)
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    recs = []
    for i, r in m0.iterrows():
        ion = _ion_counts(r.get("neutral_formula"), r.get("adduct"))
        if not ion:
            continue
        ratio, shift, label = SAT.heavy_line_prediction(ion)
        if ratio <= 0:
            continue
        mz0, h0 = mz_all.at[i], h_all.at[i]
        if pd.isna(mz0) or pd.isna(h0) or h0 <= 0:
            continue
        try:
            mono = C.ion_mz(str(r.get("neutral_formula")), str(r.get("adduct")))
        except Exception:             # noqa: BLE001 -- an unparseable adduct: no mono check
            mono = float("nan")
        if np.isfinite(mono) and abs(float(mz0) - mono) > TOF_M2_MONO_DA:
            continue
        af = pd.to_numeric(r.get("assigned_fraction"), errors="coerce")
        share = float(af) if pd.notna(af) and 0 < float(af) <= 1 else 1.0
        sign = "-" if str(r.get("adduct")).rstrip(".").endswith("-") else "+"
        recs.append((r["peak_id"], C.format_formula(ion) + sign, label, ratio, shift, float(mz0),
                     float(h0) * share))
    if not recs:
        return pd.DataFrame(columns=TOF_M2_COLUMNS)
    pid, ions, labs, ratio, shift, mz0, h0 = (list(x) for x in zip(*recs))
    ratio, shift, mz0, h0 = (np.asarray(x, dtype=float) for x in (ratio, shift, mz0, h0))
    v = SAT.heavy_line_verdict(lines_mz, lines_h, mz0, h0, ratio, shift, floor, win_ppm=win,
                               fwhm=_fwhm_at(rp, mz0 + shift))
    return pd.DataFrame({"peak_id": pid, "ion": ions, "label": labs, "ratio": ratio, "pred": v["pred"],
                         "obs": v["obs"], "status": v["status"], "window_ppm": win, "floor": floor},
                        columns=TOF_M2_COLUMNS)


def tof_m2_reason(v) -> str:
    """The tier reason of an absent M+2 line (one tof_m2_verdicts row)."""
    frac = float(v["obs"]) / float(v["pred"]) if float(v["pred"]) > 0 else 0.0
    seen = (f"the tallest line within {float(v['window_ppm']):g} ppm is {frac:.2f}x it"
            if float(v["obs"]) > 0 else f"no line within {float(v['window_ppm']):g} ppm")
    return (f"ion M+2 line absent (TOF): {v['ion']} predicts its {v['label']} line at "
            f"{float(v['ratio']):.2f}x the parent ({SAT._cps(v['pred'])} cps, over the "
            f"{float(v['floor']):.3g}-cps floor); {seen}, under the {SAT.HEAVY_LINE_FRAC:g}x a "
            "sighting needs, and nothing within one peak width could hold it -- the ion's own "
            "isotope envelope refutes the reading whatever else corroborates it")


def apply_tof_m2(ledger: pd.DataFrame, *, cfg=None, resolving_power=None, scoring=None, log=print) -> dict:
    """The TOF's ion-M+2 test as the last tier word (in place): an Assigned M0
    whose ion's own Br / Cl M+2 line the file could show and does not
    (tof_m2_verdicts: absent) becomes Candidate, its reason naming the missing
    line and its predicted height and keeping what it was otherwise Assigned
    on. Demote-only, and it sets no flag: the merge vote's class reads the
    ledger's evidence, not the tier, so it is untouched.

    Why after every other tier stage and not inside compute_tiers: the
    speculative-residual demote (cleanup.demote_speculative_residual) reads only
    Assigned rows and sets the lead / below-assignability flags the vote class
    reads -- a row this test had already demoted would lose them -- and the
    reference-list rescue stamps Assigned after the tier pass. Off a TOF, with
    no edge or with no width model, nothing runs. Returns counts for the
    run's stats (None-valued `skipped` when it ran)."""
    out = {"tested": 0, "seen": 0, "absent": 0, "blended": 0, "dim": 0, "demoted": 0, "skipped": None}
    t = tof_m2_verdicts(ledger, cfg=cfg, resolving_power=resolving_power, scoring=scoring)
    if t is None:
        out["skipped"] = ("not a TOF" if tof_assign_floor(cfg) is None else "no width model")
        return out
    for k in ("seen", "absent", "blended", "dim"):
        out[k] = int((t["status"] == k).sum())
    out["tested"] = int(len(t))
    if "tier_reason" in ledger.columns and ledger["tier_reason"].dtype != object:
        ledger["tier_reason"] = ledger["tier_reason"].astype("object")
    by_pid = {p: i for i, p in zip(ledger.index[ledger["role"] == L.ROLE_M0],
                                   ledger.loc[ledger["role"] == L.ROLE_M0, "peak_id"])}
    for v in t[t["status"] == SAT.HL_ABSENT].to_dict("records"):
        i = by_pid.get(v["peak_id"])
        if i is None or str(ledger.at[i, "tier"]) != TIER_ASSIGNED:
            continue
        prev = ledger.at[i, "tier_reason"] if "tier_reason" in ledger.columns else None
        prev = "" if prev is None or (not isinstance(prev, str) and pd.isna(prev)) else str(prev)
        ledger.at[i, "tier"] = TIER_CANDIDATE
        ledger.at[i, "tier_reason"] = tof_m2_reason(v) + (f" (otherwise Assigned: {prev})" if prev else "")
        out["demoted"] += 1
    if out["tested"]:
        log(f"[tiers] TOF ion M+2 line: {out['tested']} Br/Cl ions tested -- {out['seen']} seen, "
            f"{out['absent']} absent, {out['blended']} blended, {out['dim']} under the floor; "
            f"{out['demoted']} Assigned -> Candidate (window {float(t['window_ppm'].iloc[0]):g} ppm)")
    return out


def stamp_calibrated_ppm(ledger: pd.DataFrame, *, carry=None) -> tuple[float, float] | None:
    """Q1: write `ppm_error_cal` = ppm_error − mu (OFFSET ONLY), where mu is the
    robust per-file mass offset the tier engine already fits from the corroborated
    CHO/CHON core (_calibrate; median + scaled MAD). The reported ppm_error is the
    RAW theoretical error and carries a large, statistically-overwhelming per-run
    instrument offset (Ur ≈ +0.10 ppm, Br ≈ −0.13 ppm) that the engine uses
    internally for its z-gate but never propagates to the displayed value. This
    centres the reported/displayed mass accuracy without any new fitting; the raw
    column is kept as the provenance of record. Falls back to the Assigned-M0
    median when the core is too small to calibrate. No tier decision reads this
    column (tiering is already calibration-aware), so counts are unchanged.

    The centre removed here is DELIBERATELY the constant one, also on a run whose
    backbone accepted a mass trend (masscal): panel (b) of the QC figure plots this
    column against m/z precisely to expose the instrument's residual drift, and
    subtracting the fitted 1/mz centre would subtract the very structure that panel
    exists to show -- flattening it whether or not the fit was any good. The
    mass-dependent centre belongs to the GATES, not to the display: it rides on
    `_Cal` / `PassConfig` (`cal_a` / `cal_b` / `cal_mz_lo` / `cal_mz_hi`) and is
    applied per peak by `_cal_z` and `passes.core.z_of`.

    `carry` (PassConfig.axis_edge_carry): a row outside the batch axis model's scope
    within its reach has the model's edge value removed too -- its centre is mu plus
    that value (masscal.edge_carry_at at the row's own m/z), so its displayed error sits
    on the corrected rows' footing; mu itself (the core's, or the Assigned rows' median
    of an uncalibrated file) is read on that carried scale.

    Returns (mu, sigma) and stashes them in ledger.attrs, or None if uncalibrable."""
    if "ppm_error" not in ledger.columns:
        return None
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    kids_of = ledger.loc[ledger["role"] == L.ROLE_ISO,
                         "parent_peak_id"].value_counts()
    cal = _calibrate(m0, kids_of, carry=carry)
    if cal is not None:
        mu, sigma = cal
    else:
        sel = m0.get("tier") == TIER_ASSIGNED
        assigned = pd.to_numeric(m0.loc[sel, "ppm_error"], errors="coerce")
        if carry and "mz" in m0.columns:
            # on the carried scale, as the core above: a row past the model's scope
            # less the model's edge value
            assigned = assigned - MC.edge_carry_at(
                carry, pd.to_numeric(m0.loc[sel, "mz"], errors="coerce").to_numpy(dtype=float))
        assigned = assigned.dropna()
        if not len(assigned):
            return None
        mu, sigma = float(assigned.median()), float("nan")
    ledger["ppm_error_cal"] = pd.to_numeric(ledger["ppm_error"],
                                            errors="coerce") - mu
    if carry and "mz" in ledger.columns:
        ledger["ppm_error_cal"] = ledger["ppm_error_cal"] - MC.edge_carry_at(
            carry, pd.to_numeric(ledger["mz"], errors="coerce").to_numpy(dtype=float))
    ledger.attrs["cal_mu"] = mu
    ledger.attrs["cal_sigma"] = sigma
    return mu, sigma


def _tier_columns(ledger: pd.DataFrame) -> None:
    """Create (or widen to object) the columns the tier stage writes."""
    for col in ("tier", "tier_reason", "candidate_density", TIER_CALIBRATION):
        if col not in ledger.columns:
            ledger[col] = pd.Series(pd.NA, index=ledger.index, dtype="object")
        elif ledger[col].dtype != object:
            # candidate_density holds '>=N' strings; a float column (e.g. an
            # all-NaN CSV round-trip) must widen before the stamp
            ledger[col] = ledger[col].astype("object")


def apply_tiers(ledger: pd.DataFrame, *, cfg=None, profile=None) -> pd.DataFrame:
    """Stamp tier / tier_reason / candidate_density onto the M0 rows of the
    ledger (in place; returns the ledger), and `tier_calibration` (whether the
    file's own core calibrated the tier engine: CAL_SOURCE_PER_FILE, else
    CAL_SOURCE_NONE). Non-M0 rows keep NA. `cfg` (the run's PassConfig)
    supplies cal_abs_floor_mda and tau_suspect; None = their defaults (report
    re-tier). `profile`: the run's ContextProfile, for the NOx-skeleton cap
    (compute_tiers); None = no cap."""
    _tier_columns(ledger)
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    cal = _calibrate(m0, ledger.loc[ledger["role"] == L.ROLE_ISO, "parent_peak_id"].value_counts(),
                     abs_floor_mda=_abs_floor(cfg), carry=_carry(cfg))
    t = compute_tiers(ledger, cfg=cfg, profile=profile, cal=cal)
    if not len(t):
        return ledger
    idx = ledger.index[ledger["peak_id"].isin(t["peak_id"])]
    by_pid = t.set_index("peak_id")
    for i in idx:
        pid = ledger.at[i, "peak_id"]
        ledger.at[i, "tier"] = by_pid.at[pid, "tier"]
        ledger.at[i, "tier_reason"] = by_pid.at[pid, "tier_reason"]
        ledger.at[i, "candidate_density"] = density_text(
            int(by_pid.at[pid, "candidate_density"]),
            bool(by_pid.at[pid, "density_capped"]))
        ledger.at[i, TIER_CALIBRATION] = _cal_source(cal)
    stamp_calibrated_ppm(ledger, carry=_carry(cfg))
    flag_below_assignability(ledger)
    return ledger


def retier_calibrated(ledger: pd.DataFrame, base: pd.DataFrame, new: pd.DataFrame, *,
                      source: str = CAL_SOURCE_POOLED) -> dict:
    """Carry a re-run tier stage's verdicts onto a FINISHED ledger, in place.
    `base` and `new` are compute_tiers frames over the ledger as the file's own
    tier stage saw it: `base` the verdicts that stage gave (uncalibrated), `new`
    those it gives with a calibration from elsewhere (the batch's pooled core,
    calpool.py; `source` its CAL_SOURCE_*). A row whose stored tier and
    tier_reason are still its `base` verdict takes its `new` one (tier, reason,
    candidate_density); a row a later stage only demoted (its tier moved, its
    reason is still the tier stage's: the plausibility demotes write theirs to
    the commentary) takes the new reason and keeps that tier; a row a later
    stage rewrote (a re-read, the ion-only bucket, a rescue committed after the
    tier stage) keeps what it has -- that stage had the last word in the run
    and keeps it. `tier_calibration` reads `source` on the rows the re-run
    judged (the first two kinds); a kept row keeps its own (the uncalibrated
    stage's 'none' its verdict was given in, or NA on a row committed after the
    tier stage, as in a run that is not re-tiered). Returns {rows, retiered,
    demoted, promoted, reworded, kept}."""
    _tier_columns(ledger)
    out = {"rows": 0, "retiered": 0, "demoted": 0, "promoted": 0, "reworded": 0, "kept": 0}
    b = base.set_index("peak_id") if len(base) else pd.DataFrame(columns=["tier", "tier_reason"])
    n = new.set_index("peak_id") if len(new) else pd.DataFrame(columns=["tier", "tier_reason"])
    for i in ledger.index[ledger["role"] == L.ROLE_M0]:
        pid = ledger.at[i, "peak_id"]
        out["rows"] += 1
        stored = (_txt(ledger.at[i, "tier"]), _txt(ledger.at[i, "tier_reason"]))
        if pid not in b.index or pid not in n.index or stored[1] != _txt(b.at[pid, "tier_reason"]):
            out["kept"] += 1
            continue
        ledger.at[i, TIER_CALIBRATION] = source
        verdict = (_txt(n.at[pid, "tier"]), _txt(n.at[pid, "tier_reason"]))
        if stored[0] != _txt(b.at[pid, "tier"]):
            verdict = (stored[0], verdict[1])      # a later stage's tier, the calibrated words
        if verdict == stored:
            continue
        ledger.at[i, "tier"] = verdict[0]
        ledger.at[i, "tier_reason"] = verdict[1]
        ledger.at[i, "candidate_density"] = density_text(int(n.at[pid, "candidate_density"]),
                                                         bool(n.at[pid, "density_capped"]))
        out["retiered"] += 1
        if stored[0] == TIER_ASSIGNED and verdict[0] == TIER_CANDIDATE:
            out["demoted"] += 1
        elif stored[0] == TIER_CANDIDATE and verdict[0] == TIER_ASSIGNED:
            out["promoted"] += 1
        else:
            out["reworded"] += 1
    return out


def flag_below_assignability(ledger: pd.DataFrame) -> int:
    """Mark M0 commits that are high-oxygen 'monsters' AND mass-saturated as
    BELOW reliable assignability: their base mass fits, but ~dozens of distinct
    plausible ions sit within <=1 ppm (degeneracy.py MASS-SATURATED), so the
    formula is one arbitrary pick of a sub-ppm-degenerate set, not an ID. Stamp a
    `below_assignability` flag so the report lists them as a constrained mass, not
    a confident formula. They are already capped at Candidate by the tier rules;
    this is the explicit do-not-trust-the-formula disposition. A MASS-DEGENERATE
    window (3-8 ions) is not enough: the degeneracy cap holds an uncorroborated
    commit there, and an isotope or second channel may still pick the formula.

    Creates both assignability flags (False) where missing -- this and its
    `tentative_lead` sibling (ledger.ASSIGNABILITY_FLAGS), which the post-tier
    stages set; the O >= 11 flag is a hard one and never a lead."""
    L.ensure_flags(ledger)
    n = 0
    for i in ledger.index[ledger["role"] == L.ROLE_M0]:
        nf = str(ledger.at[i, "neutral_formula"])
        o = C.parse_formula(nf).get("O", 0) if nf and nf != "nan" else 0
        if o >= 11 and _saturated(ledger.loc[i]):
            ledger.at[i, "below_assignability"] = True
            ledger.at[i, "tier_reason"] = (_txt(ledger.at[i, "tier_reason"])
                + " | below-assignability (O>=11, mass-saturated)").strip(" |")
            n += 1
    return n
