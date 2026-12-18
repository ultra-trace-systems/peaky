"""Post-assignment residual cleanup (single-file, runs after pass 6).

Three honest reclassifications of the leftover 'unexplained' residual, none of
which invent chemistry the spectrum doesn't support:

  1. flag_ringing_artifacts -- a weak peak sitting within a few mDa of a MUCH
     brighter peak is a peak-shape / ringing / shoulder artifact of that bright
     ion, not a real ion. Role -> 'artifact'.

  2. label_bromide_clusters -- a strongly negative mass-defect peak (defect <
     -0.16 => >=2 reagent Br) that carries a Br isotope partner and has no sane
     covalent reading is a bromide reagent-cluster ion. Role -> 'reagent'.

  3. recover_isotope_gated -- the genuine molecules the score gate dropped, and a
     committed halogen-free reading whose 37Cl / 81Br twin it leaves unexplained:
     enumerate ONLY low-complexity CHO/CHON/CHOS (+<=1 covalent Br/Cl), and
     commit a winner ONLY when the measured halogen isotope pattern CONFIRMS the
     candidate's halogen count (an independent corroboration that justifies the
     relaxed score floor). The halogen-isotope requirement + complexity clamp is
     what keeps the N2S2 / O-monster mass-fit flood out.
"""
from __future__ import annotations

import bisect
import dataclasses
import json
import re

import numpy as np
import pandas as pd

from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from peaky.assignment import degeneracy as D
from peaky.assignment import fluorine as FL
from peaky.assignment import masscal as MC
from peaky.io import io_mascope as IO
from peaky.assignment import ledger as L
from peaky.assignment import solvent_clusters as SC

__version__ = "0.7.2"   # 0.7.2: the speculative-residual demote reads the run's minor channels (passes.core.minor_channels_of);
                        # 0.7.1 + the TOF error model: the halogen-isotope recovery, the residual-tier demotion and the
                        #   ion-only check judge at the gate's own sigma for the reading (passes.reading_sigma);
                        # 0.7.0 the reagent-N re-read and the amine gate keep the tier (the same ion); reread_source;
                        #   the amine gate by oxygen count (a multifunctional X keeps its adduct, a tracking weak X
                        #   is noted) and the urea-adduct note on hydrocarbon / N-rich neutrals (tiers kept);
                        #   the reagent-N re-read is no tentative_lead any more (its doubt is the split's: the note);
                        #   the isotope-gated recovery reads the candidate's own M+2 offset, and reclaim_satellites
                        #   holds a heteroatom line to the sweep's own-line test, on an Orbitrap-class run
                        # 0.6.2: the 15N cluster re-read judges a skeleton-capped row again (profile=); 0.6.1 the ion-only bucket skips a locked unexplained peak (an element-evidence clear)
                        # 0.6.0: easyic cluster-vs-covalent dual note (case 4)
                        # (history) reclaim_satellites covers 15N/34S/29Si/30Si/18O
                        # (not just 13C/81Br/37Cl); v43-review fixes: ringing
                        # brightness floor (H4), CHO-only isotope-confirmed
                        # recovery (H1/H2), covalent cluster commentary (M4)

BR = 1.99795          # 81Br - 79Br
C13 = 1.003355

# ---- 1. ringing / shoulder artifacts -------------------------------------
# FT ringing / detector-shoulder satellites only appear next to a SATURATING
# ion, and their amplitude scales UP with the parent intensity. So a real
# artifact needs (a) the parent to be genuinely bright (>= MIN_PARENT cps -- a
# dim 6k-cps peak cannot ring), (b) a large brightness factor (>= the floor, so
# the satellite is <~1% of the parent), and (c) sub-resolution proximity. These
# three gates are what separate a true sidelobe from a resolved independent ion
# that merely happens to sit nearby (the 273.05 false flag, parent only 6385 cps
# at 43x and 2.3% -- physics runs backwards, v43 review H4).
MIN_RING_PARENT = 50000.0   # cps; below this a peak is too weak to ring
RING_FACTOR = 100.0         # parent must be >= this x brighter (=> satellite <1%)
RING_DMZ = 0.012            # Da; the ringing zone around such a parent (also the evidence levels' masked lines)
RING_LABEL = "FT ringing/sidelobe of"   # the commentary prefix of a ringing artifact (iso_checks.release_ringing_lines)


def flag_ringing_artifacts(ledger: pd.DataFrame, *, factor: float = RING_FACTOR,
                           dmz: float = RING_DMZ, min_parent: float = MIN_RING_PARENT,
                           log=print) -> dict:
    """Mark an unexplained peak as 'artifact' when a SATURATING peak (>= min_parent
    cps) that is >=`factor`x brighter sits within `dmz`. The tight dmz + the
    brightness floor + the high factor together ensure only sub-resolution
    sidelobes of a saturating ion are flagged, never a resolved independent
    neighbour.

    On an Orbitrap the dim-parent case (a lobe beside a line that is 50x the lobe
    but far below `min_parent`) is handled BEFORE pass 0 instead, by
    `sidelobe_guard.flag_orbitrap_sidelobes`: it prevents the commit rather than
    displacing one, so the warning below still holds.

    ⚠ UNEXPLAINED PEAKS ONLY -- AND DELIBERATELY SO. A pass that already committed
    an M0 onto a sidelobe makes it invisible here (this runs post-pass-6), which
    looks like an obvious bug to fix by also displacing committed M0s. DO NOT: it
    was measured and it is catastrophic. The static evidence available at this
    point -- Δm/z, satellite fraction, brightness ratio -- CANNOT distinguish a
    sidelobe from a real ion that merely sits beside a bright peak. Over the
    2026 field campaign the rule "displace an unlocked, uncorroborated M0 within dmz of
    a >=factor x parent" selects 74 commits across 30 runs, and scoring every one
    of them against the time-series oracle (a sidelobe holds a ~constant ratio to
    its parent; ratio-cv < 0.06) gives **0/53 correct, 51 false positives** --
    C12H16O6, C13H29NO9, C4H8N2P2S, the siloxanes, all real.

    The contaminated cases are caught instead by
    `timeseries.flag_sidelobe_channels`, which runs at MERGE level where the batch
    TS exists and can measure that ratio (6/6 caught, 0 false positives of 72). It
    keeps the formula and flags `intensity_suspect` when the neutral is corroborated
    on another channel, and demotes Assigned->Candidate when it is not."""
    pk = ledger.dropna(subset=["mz"]).sort_values("mz")
    mzs = pk["mz"].tolist(); hts = pk["height"].tolist()
    n = 0
    for pid, mz, h in zip(ledger["peak_id"], ledger["mz"], ledger["height"]):
        if ledger.loc[ledger.peak_id == pid, "role"].iloc[0] != L.ROLE_UNEXPLAINED:
            continue
        if pd.isna(mz) or pd.isna(h) or h <= 0:
            continue
        lo = bisect.bisect_left(mzs, mz - dmz)
        hit = None
        for i in range(lo, len(mzs)):
            if mzs[i] > mz + dmz:
                break
            if (abs(mzs[i] - mz) > 1e-4 and hts[i] >= min_parent
                    and hts[i] >= factor * h):
                if hit is None or hts[i] > hit[1]:
                    hit = (mzs[i], hts[i])
        if hit is not None:
            L.mark_artifact(ledger, pid,
                            f"{RING_LABEL} {hit[0]:.4f} "
                            f"({hit[1]:.0f} cps, {hit[1] / h:.0f}x brighter, "
                            f"Δ{(hit[0] - mz) * 1000:+.0f} mDa, satellite "
                            f"{100 * h / hit[1]:.1f}% of parent)")
            n += 1
    log(f"[cleanup] flagged {n} ringing/sidelobe artifacts")
    return {"flagged": n}


# ---- 2. bromide reagent clusters -----------------------------------------
# A covalent di-/tri-bromo organic is formula-DEGENERATE with the bromide-
# cluster ion (same ion formula), so the reagent-adduct reading stays the
# correct CALL -- but the commentary must not assert "no covalent reading" when
# the oracle gives that covalent neutral a high score. So we score the
# mass-feasible covalent bromo-organics before wording the note.
CLUSTER_COVALENT_BOX = "C0-12 H0-22 N0-1 O0-8 S0-1 Cl0-1 Br1-3"
CLUSTER_COVALENT_TAU = 0.70


def label_bromide_clusters(ledger: pd.DataFrame, client=None, sample_id=None, *,
                           score_fn=None, defect_max: float = -0.16,
                           covalent_tau: float = CLUSTER_COVALENT_TAU,
                           log=print) -> dict:
    """Label strongly negative-defect unexplained peaks that carry a Br isotope
    partner (1.998 Da, ratio 0.4-3.0) as reagent bromide-cluster ions.

    When the oracle is available, each peak's commentary first tests whether a
    covalent di-/tri-bromo organic fits (the formula-degenerate reading): a
    high-scoring tie gets the "reagent-adduct reading preferred over degenerate
    di-bromo organic" wording (the pipeline's existing precedent), NOT the false
    "no covalent reading". The role stays reagent either way."""
    pk = ledger.dropna(subset=["mz"]).sort_values("mz")
    mzs = pk["mz"].tolist(); hts = pk["height"].tolist()
    def near(t, tol=0.006):
        i = bisect.bisect_left(mzs, t - tol)
        best = None
        while i < len(mzs) and mzs[i] <= t + tol:
            if best is None or abs(mzs[i] - t) < abs(best[0] - t):
                best = (mzs[i], hts[i])
            i += 1
        return best

    # phase 1: collect the cluster peaks (defect + Br-twin gate), before marking
    targets = []   # (peak_id, mz)
    for pid, mz, h in zip(list(ledger["peak_id"]), list(ledger["mz"]), list(ledger["height"])):
        if ledger.loc[ledger.peak_id == pid, "role"].iloc[0] != L.ROLE_UNEXPLAINED:
            continue
        if pd.isna(mz) or pd.isna(h):
            continue
        defect = float(mz) - round(float(mz))
        if defect >= defect_max:
            continue
        up, dn = near(mz + BR), near(mz - BR)
        twin = (up is not None and 0.4 < up[1] / h < 3.0) or \
               (dn is not None and h > 0 and 0.4 < (h / dn[1] if dn[1] else 9) < 3.0)
        if twin:
            targets.append((pid, float(mz)))

    # phase 2: covalent-fit oracle check (only if a scorer is available)
    best_cov = {}   # peak_id -> (ion_formula, score)
    if targets and (score_fn is not None or client is not None):
        sf = score_fn or IO.score_candidates
        box = C.parse_ranges(CLUSTER_COVALENT_BOX)
        per, allf = {}, set()
        for pid, mz in targets:
            cands = {f for f in C.candidates_for_peaks(
                        [mz], box, ["[M-H]-", "[M+Br]-"], ppm_tolerance=2.0,
                        mass_min=mz - 90, mass_max=mz + 2)
                     if C.parse_formula(f).get("Br", 0) >= 1}
            per[pid] = cands; allf |= cands
        if allf:
            try:
                fr = sf(client, sample_id, sorted(allf), allow_partial=True)
                fr = fr[fr["sample_peak_id"].notna() & (fr["sample_peak_intensity"] > 0)]
                for pid, mz in targets:
                    sub = fr[(fr["sample_peak_mz"] - mz).abs() < 0.006]
                    if not sub.empty:
                        r = sub.loc[sub["ion_score"].idxmax()]
                        if float(r["ion_score"]) >= covalent_tau:
                            best_cov[pid] = (str(r["ion_formula"]), float(r["ion_score"]))
            except Exception as e:   # the oracle must never crash the label step
                log(f"[cleanup] cluster covalent-check skipped: {e}")

    # phase 3: mark, with honest wording
    for pid, mz in targets:
        defect = mz - round(mz)
        if pid in best_cov:
            ion, s = best_cov[pid]
            note = (f"bromide cluster ion (defect {defect:+.3f}); reagent-adduct "
                    f"reading preferred over degenerate di-bromo organic "
                    f"(ion {ion} also fits, score {s:.2f})")
        elif best_cov or (score_fn is not None or client is not None):
            # the oracle ran and found no covalent tie for THIS peak
            note = (f"bromide cluster ion (defect {defect:+.3f}, multi-Br reagent "
                    "region; no covalent reading scores above threshold)")
        else:
            # offline: no oracle was consulted -> make no claim about covalency
            note = (f"bromide cluster ion (defect {defect:+.3f}, multi-Br reagent "
                    "region)")
        # known formula -> assigned: record the ion formula when we have one
        L.mark_reagent(ledger, pid, note,
                       ion_formula=(best_cov[pid][0] if pid in best_cov else None))
    log(f"[cleanup] labelled {len(targets)} bromide reagent-cluster ions "
        f"({len(best_cov)} with a degenerate covalent tie)")
    return {"labelled": len(targets), "covalent_ties": len(best_cov)}


# ---- 3. isotope-confirmed low-complexity recovery ------------------------
# CHO neutrals + (optionally) a covalent halogen the isotope pattern can confirm.
# We deliberately do NOT enumerate N or S in the recovery: the only corroboration
# the recovery has is the halogen isotope envelope, and that confirms the adduct
# Br -- it says nothing about N or S. A borderline-score CHON/CHOS fit is exactly
# the degenerate class the review flagged (C18H14N2O3S: N2 + S, 34S absent, beaten
# by other formulas). So an uncorroborated heteroatom is not recoverable here;
# the confident CHON/CHOS are committed in the main passes, not in cleanup.
RECOVERY_BOX = "C0-20 H0-36 O0-12 Cl0-1 Br0-2"
RECOVERY_ADDUCTS = ("[M-H]-", "[M+Br]-")


def _measure_pattern(near, mz, h):
    """(r2, r4) = measured M+2/M0 and M+4/M0 intensity ratios."""
    p2, p4 = near(mz + BR), near(mz + 2 * BR)
    r2 = (p2[1] / h) if (p2 is not None and h > 0) else 0.0
    r4 = (p4[1] / h) if (p4 is not None and h > 0) else 0.0
    return r2, r4


def _own_pattern(near, mz, h, ion_formula, ppm):
    """(r2, r4, ok) of a candidate ION's own M+2 / M+4 lines on an Orbitrap-class
    run: each read at the ion's expected offset (the strongest predicted line
    near +2 / +4 Da: 37Cl, 81Br, their merged pair) within `ppm`, and `ok` when
    the M+2 line is there at satellites.ISO_RATIO_BAND x its prediction. The M+4
    is only read here: `_pattern_ok` judges it where it did before (the Br2
    band), so a BrCl candidate needs no M+4 it never needed. Read at the 81Br
    offset in a 6-mDa window, a 37Cl candidate took another ion's M0 5.6 mDa
    away as its line."""
    from peaky.assignment import satellites as SAT
    from peaky.chem import isotopes as ISO
    try:
        pat = ISO.isotope_pattern(str(ion_formula), min_rel=0.01)
    except Exception:  # noqa: BLE001 -- an unparseable ion: no own line
        return 0.0, 0.0, False
    out = []
    for lo, hi in ((1.9, 2.1), (3.9, 4.1)):
        lines = [(rel, d) for d, rel, _lab in pat if lo < d < hi]
        if not lines:
            out.append((0.0, 0.0))
            continue
        rel, d = max(lines)
        p = near(mz + d, tol=(mz + d) * ppm * 1e-6)
        out.append(((p[1] / h) if (p is not None and h > 0) else 0.0, rel))
    (r2, rel2), (r4, _rel4) = out
    ok = rel2 > 0 and SAT.iso_ratio_ok(r2 / rel2)
    return r2, r4, ok


def _pattern_ok(nbr_ion, ncl_ion, r2, r4):
    """Does the measured (r2, r4) confirm the candidate's halogen count?
    Recovery REQUIRES a halogen handle, so a (0 Br, 0 Cl) ion is rejected here
    (it has no independent corroboration for the relaxed score floor)."""
    if nbr_ion == 1 and ncl_ion == 0:
        return 0.78 <= r2 <= 1.20            # 1 Br: M+2/M0 ~ 0.97
    if nbr_ion == 2 and ncl_ion == 0:
        return 1.55 <= r2 <= 2.35 and 0.55 <= r4 <= 1.35   # 2 Br: 1.95 / 0.95
    if nbr_ion == 0 and ncl_ion == 1:
        return 0.20 <= r2 <= 0.48            # 1 Cl: M+2/M0 ~ 0.32
    if nbr_ion == 1 and ncl_ion == 1:
        return 1.10 <= r2 <= 1.55            # BrCl: ~1.29
    return False


#: a halogen-free M0 whose M+2 line sits at the 37Cl / 81Br offset within this many ppm of its m/z
HALOGEN_TWIN_PPM = 2.0


#: an incumbent's attached isotopologue lines that are its OWN evidence (a label copy, an N / S / Si line): a reading
#: they confirm is not re-read on a halogen twin
_OWN_EVIDENCE = ("14N", "15N", "34S", "29Si", "30Si")


def _halogen_twins(ledger):
    """Committed, unlocked M0 rows whose ion carries no Cl / Br while an UNEXPLAINED line sits at their exact
    37Cl or 81Br M+2 offset (within HALOGEN_TWIN_PPM; the nearer of the two offsets) at that halogen's ratio
    (_pattern_ok for one Cl or one Br, on heights): the twin a halogen-free formula leaves unexplained.
    Not taken: a Cl twin of a Si-bearing ion (its own 30Si line sits 0.2 mDa from the 37Cl offset); a line at a
    13C / 13C2 / 18O / 34S / 30Si / 37Cl / 81Br offset of ANOTHER committed M0 (it may be that ion's line); an
    incumbent with an attached label-copy / N / S / Si line (_OWN_EVIDENCE: evidence for its own reading).
    {peak_id: (mz, height, r2, halogen)}."""
    from peaky.chem import isotopes as ISO
    pk = ledger.dropna(subset=["mz"]).sort_values("mz")
    mzs, hts = pk["mz"].to_numpy(float), pk["height"].to_numpy(float)
    roles = pk["role"].to_numpy()
    m0_mz = np.sort(mzs[roles == L.ROLE_M0])

    def nearest(arr, t):
        j = int(np.searchsorted(arr, t))
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(arr) and abs(arr[k] - t) / t * 1e6 <= HALOGEN_TWIN_PPM:
                if best is None or abs(arr[k] - t) < abs(arr[best] - t):
                    best = k
        return best

    others = (ISO.D_13C, 2 * ISO.D_13C, ISO.D_18O, ISO.D_34S, ISO.D_30SI, ISO.D_37CL, ISO.D_81BR)

    def of_another(line_mz, own_mz):
        for d in others:
            i = nearest(m0_mz, line_mz - d)
            if i is not None and abs(m0_mz[i] - own_mz) > 1e-6:
                return True
        return False

    kids = ledger[ledger["role"] == L.ROLE_ISO]
    out = {}
    m0 = ledger[(ledger["role"] == L.ROLE_M0) & ~ledger["locked"].astype(bool) & ledger["ion_formula"].notna()]
    for _, r in m0.iterrows():
        ic = C.parse_formula(str(r["ion_formula"]))
        if ic.get("Cl", 0) or ic.get("Br", 0):
            continue
        mz, h = float(r["mz"]), float(r["height"])
        if not (h > 0):
            continue
        labs = kids.loc[kids["parent_peak_id"] == r["peak_id"], "iso_label"].astype(str)
        if any(any(e in lab for e in _OWN_EVIDENCE) for lab in labs):
            continue
        hits = []
        for d, (nbr, ncl), el in ((ISO.D_37CL, (0, 1), "Cl"), (ISO.D_81BR, (1, 0), "Br")):
            if el == "Cl" and ic.get("Si", 0):
                continue
            k = nearest(mzs, mz + d)
            if k is not None:
                hits.append((abs(mzs[k] - mz - d), k, nbr, ncl, el))
        if not hits:
            continue
        _, k, nbr, ncl, el = min(hits)
        if roles[k] != L.ROLE_UNEXPLAINED or not _pattern_ok(nbr, ncl, hts[k] / h, 0.0) or of_another(mzs[k], mz):
            continue
        out[r["peak_id"]] = (mz, h, float(hts[k] / h), el)
    return out


def recover_isotope_gated(client, sample_id, ledger, profile, cfg, *,
                          score_fn=None, score_floor: float = 0.65,
                          z_max: float = 2.5, log=print) -> dict:
    """Recover genuine molecules the score gate dropped, gated on a CONFIRMED
    halogen isotope pattern + a low-complexity clamp -- and re-read a committed
    halogen-free M0 whose 37Cl / 81Br twin sits unexplained (_halogen_twins),
    replacing it only with a halogen formula that passes the same gates. Runs
    before reclaim_satellites: a twin that is another committed ion's isotope line
    is excluded by offset in _halogen_twins instead."""
    from peaky.assignment import satellites as SAT
    from peaky.assignment.passes import core as PC
    score_fn = score_fn or IO.score_candidates
    mu = getattr(cfg, "cal_mu", None)
    sigma = getattr(cfg, "cal_sigma", None) or 0.5
    # on an Orbitrap-class run the M+2 is read at each candidate's OWN offset,
    # within max(2 ppm, 3 sigma) of it, at 0.5-2x its prediction (_own_pattern)
    own_ppm = (SAT.iso_position_ppm(cfg, getattr(cfg, "cal_sigma", None), wide=float("inf"))
               if SAT.orbitrap_class(cfg) else None)
    if own_ppm is not None and not np.isfinite(own_ppm):
        own_ppm = None                                # uncalibrated: the 6-mDa reading as before
    carry = getattr(cfg, "axis_edge_carry", None)      # the batch axis model's edge carry
    pk = ledger.dropna(subset=["mz"]).sort_values("mz")
    mzs = pk["mz"].tolist(); hts = pk["height"].tolist()
    def near(t, tol=0.006):
        i = bisect.bisect_left(mzs, t - tol); best = None
        while i < len(mzs) and mzs[i] <= t + tol:
            if best is None or abs(mzs[i] - t) < abs(best[0] - t):
                best = (mzs[i], hts[i])
            i += 1
        return best

    un = ledger[ledger["role"] == L.ROLE_UNEXPLAINED]
    # a committed halogen-free reading whose M+2 shows the halogen's twin, unexplained, is re-read here
    # too: the twin is the evidence a formula without the halogen cannot account for (a C12 CHON reading of
    # a C10 chlorinated product whose 37Cl line reads 0.33 of the M0 and whose 13C reads ~C11.6)
    twins = _halogen_twins(ledger)
    ranges = C.parse_ranges(RECOVERY_BOX)
    # enumerate per unexplained peak (and contradicted committed one), union for ONE batched score
    per = {}
    allf = set()
    targets = pd.concat([un, ledger[ledger["peak_id"].isin(list(twins))]])
    for _, p in targets.iterrows():
        mz = float(p["mz"])
        cands = {f for f in C.candidates_for_peaks(
                    [mz], ranges, list(RECOVERY_ADDUCTS), ppm_tolerance=2.0,
                    mass_min=mz - 82, mass_max=mz + 2)
                 if X.filter_by_profile(f, profile)[0]
                 and D._het_types(C.parse_formula(f)) <= 2}
        if cands:
            per[p["peak_id"]] = (mz, float(p["height"]), cands)
            allf |= cands
    if not allf:
        log("[cleanup] recovery: no low-complexity candidates")
        return {"recovered": 0}
    fr = score_fn(client, sample_id, sorted(allf), allow_partial=True,
                  mechanism_ids=getattr(cfg, "mechanism_ids", None))
    # a no-match response can be a bare empty frame with NO columns (seen when
    # probing negative halogen adducts against a positive run) -- it
    # must not crash run_cleanup, which would skip every later cleanup step
    if fr is None or not len(fr) or "sample_peak_id" not in fr.columns:
        log("[cleanup] recovery: oracle returned no scoreable matches")
        return {"recovered": 0}
    fr = fr[fr["sample_peak_id"].notna() & (fr["sample_peak_intensity"] > 0)]

    recovered = swapped = 0
    for pid, (mz, h, _c) in per.items():
        role = ledger.loc[ledger.peak_id == pid, "role"].iloc[0]
        if role != L.ROLE_UNEXPLAINED and not (pid in twins and role == L.ROLE_M0):
            continue
        sub = fr[(fr["sample_peak_mz"] - mz).abs() < 0.006].copy()
        if sub.empty:
            continue
        # the mass band at the gate's sigma for this reading: the constant cal_sigma as before, and on a
        # TOF-class run with the batch's error model the sigma at the peak's own S/N (passes.reading_sigma)
        sig_p = PC.reading_sigma(cfg, sigma, mz, ledger, pid)
        if mu is not None:
            # at the line's own m/z: the batch axis model's edge carry moves the centre
            # of a line just outside its scope (masscal.carried_centre)
            c = (MC.carried_centre(carry, mu, pd.to_numeric(sub["sample_peak_mz"], errors="coerce").to_numpy())
                 if carry else mu)
            sub = sub[((sub["ppm_error"] - c) / sig_p).abs() <= z_max]
        sub = sub[sub["ion_score"] >= score_floor]
        if sub.empty:
            continue
        r2, r4 = _measure_pattern(near, mz, h)
        sub = sub.sort_values("ion_score", ascending=False)
        chosen = None
        for _, r in sub.iterrows():
            ic = C.parse_formula(r["ion_formula"])
            r2c, r4c = r2, r4
            if own_ppm is not None:
                r2c, r4c, own_ok = _own_pattern(near, mz, h, r["ion_formula"], own_ppm)
                if not own_ok:
                    continue
            if _pattern_ok(ic.get("Br", 0), ic.get("Cl", 0), r2c, r4c):
                chosen = r
                r2 = r2c
                break
        if chosen is None:
            continue
        # parse neutral/adduct back out of the candidate set for this peak,
        # preferring the reagent-adduct reading (fewest halogens in the neutral)
        neutral, adduct = _decompose(chosen["ion_formula"], _c)
        if neutral is None:
            continue
        # H1/H2: the recovery's only corroboration is the halogen isotope (it
        # confirms the adduct Br, not N or S). A CHON/CHOS neutral here is an
        # uncorroborated heteroatom fit -> refuse it (C18H14N2O3S: N2+S, 34S
        # absent). Only CHO + isotope-confirmed covalent halogen is recoverable.
        nc = C.parse_formula(neutral)
        if nc.get("N", 0) > 0 or nc.get("S", 0) > 0 or nc.get("P", 0) > 0:
            continue
        ppm = float(chosen["ppm_error"])
        z = (ppm - MC.carried_centre(carry, mu, mz)) / sig_p if mu is not None else 0.0
        replaced = ""
        if pid in twins:
            row = ledger.loc[ledger.peak_id == pid].iloc[0]
            if C.parse_formula(str(chosen["ion_formula"])).get(twins[pid][3], 0) == 0:
                continue                              # the twin's own halogen, or no swap
            replaced = (f" Replaces {row['neutral_formula']} {row['adduct']} (score {float(row['ion_score']):.2f}): "
                        f"an unexplained line at the {twins[pid][3]} M+2 offset reads {twins[pid][2]:.2f} of the M0, "
                        f"which {row['ion_formula']} has no {twins[pid][3]} to explain.")
            try:
                L.clear_assignment(ledger, pid, reason="halogen twin" + replaced)
            except L.LedgerError:
                continue
            swapped += 1
        L.commit_assignment(
            ledger, pid, neutral_formula=neutral, adduct=adduct,
            ion_formula=str(chosen["ion_formula"]),
            ion_score=float(chosen["ion_score"]),
            compound_score=float(chosen["ion_score"]),
            ppm_error=ppm, pass_no=7, method="cleanup:iso-recovery",
            confidence="Good (recovered)",
            commentary=(f"Recovery: halogen isotope pattern confirms the ion "
                        f"(M+2/M0={r2:.2f}); score {chosen['ion_score']:.2f}, "
                        f"z={z:+.1f} within calibrated accuracy." + replaced))
        recovered += 1
    log(f"[cleanup] recovered {recovered} isotope-confirmed molecules"
        + (f" ({swapped} replacing a halogen-free reading that left the halogen's twin unexplained)" if swapped else ""))
    return {"recovered": recovered, "halogen_twin_swaps": swapped}


def _decompose(ion_formula, candidate_set):
    """Map a scored ion back to (neutral, adduct), PREFERRING the reading with
    the fewest halogens in the neutral. The reagent halogen's ion isotope cannot
    prove it is covalent (C5H10O3.Br- == C5H11BrO3 [M-H]-, same ion), and the
    pipeline policy is the reagent-adduct reading -- so a tie goes to the
    Br-in-the-adduct interpretation, deterministically."""
    target = str(ion_formula).rstrip("-")
    best = None   # (neutral_halogen_count, neutral, adduct)
    for f in sorted(candidate_set):
        for a in RECOVERY_ADDUCTS:
            if _ion_str(f, a) == target:
                cnt = C.parse_formula(f)
                nh = cnt.get("Br", 0) + cnt.get("Cl", 0)
                if best is None or nh < best[0]:
                    best = (nh, f, a)
    return (best[1], best[2]) if best else (None, None)


def _ion_str(neutral, adduct):
    cnt = dict(C.parse_formula(neutral))
    for sign, tok in __import__("re").findall(r"([+-])\^?([A-Za-z0-9]+)",
                                              adduct.split("]")[0][2:]):
        for el, k in C.parse_formula(tok).items():
            cnt[el] = cnt.get(el, 0) + (k if sign == "+" else -k)
    cnt = {k: v for k, v in cnt.items() if v}
    return C.format_formula(cnt)


def reclaim_satellites(ledger: pd.DataFrame, *, ppm: float = 6.0, cfg=None, log=print) -> dict:
    """Final sweep: attach an UNEXPLAINED peak that is a clean satellite of an
    assigned M0 (parent carries that element AND the intensity ratio is physically
    consistent) as an iso_child. Covers the full diagnostic set 13C / 15N / 81Br /
    37Cl / 34S / 29Si / 30Si / 18O -- so a faint single-heteroatom satellite (a
    CHON's 15N line, a mono-S 34S) that the envelope passes and the server both
    leak is claimed here instead of floating free as a base peak a mass-coincidence
    phantom can grab. Touches only unexplained rows -- it can never demote a real
    M0. Every gate is atom-count-aware (ratio ~ n_atoms * per-atom abundance), so
    it cannot mis-grab an unrelated neighbour at the satellite offset.

    On an Orbitrap-class run (`cfg`) a heteroatom line (every label but 13C) is
    also held to the envelope sweep's own-line test (postprocess._own_line_ok:
    within satellites.iso_position_ppm of its position, at
    satellites.ISO_RATIO_BAND x its prediction, from 0.3x under 4x the gate), so
    the neighbour ion the sweep left unexplained -- 2.6-4.8 ppm off a predicted
    34S / 18O position, or at 2-3x the ratio -- is not re-attached here. The
    summary gains `not_own` where the test acted."""
    from peaky.chem import isotopes as ISO
    from peaky.assignment import satellites as SAT
    m0 = ledger[ledger["role"] == L.ROLE_M0].dropna(subset=["mz"]).sort_values("mz")
    if not len(m0):
        return {"reclaimed": 0}
    strict = SAT.orbitrap_class(cfg)
    if strict:
        from peaky.assignment.passes.postprocess import own_line_of
    mz = m0["mz"].to_numpy(); pid = m0["peak_id"].to_numpy()
    ionf = m0["ion_formula"].astype(str).to_numpy(); ph = m0["height"].to_numpy()
    envelopes: dict = {}        # ion formula -> (its envelope lines, its fine-structure lines)
    # (delta-m, label, element, per-atom abundance). 13C first (most common), then
    # the heavy-halogen M+2 doublets, then the faint mono-heteroatom diagnostics.
    DELT = [
        (ISO.D_13C,  "13C",  "C",  ISO.R_13C_PER_C),
        (ISO.D_81BR, "81Br", "Br", ISO.R_81BR_PER_BR),
        (ISO.D_37CL, "37Cl", "Cl", ISO.R_37CL_PER_CL),
        (ISO.D_15N,  "15N",  "N",  ISO.R_15N_PER_N),
        (ISO.D_34S,  "34S",  "S",  ISO.R_34S_PER_S),
        (ISO.D_29SI, "29Si", "Si", ISO.R_29SI_PER_SI),
        (ISO.D_30SI, "30Si", "Si", ISO.R_30SI_PER_SI),
        (ISO.D_18O,  "18O",  "O",  ISO.R_18O_PER_O),
    ]
    n = n_not_own = 0
    for i in ledger.index[ledger["role"] == L.ROLE_UNEXPLAINED]:
        cmz = ledger.at[i, "mz"]; chh = ledger.at[i, "height"]
        if pd.isna(cmz):
            continue
        cmz = float(cmz); chh = float(chh) if pd.notna(chh) else 0.0
        for d, label, el, per in DELT:
            t = cmz - d; tol = cmz * ppm * 1e-6
            j = bisect.bisect_left(mz, t - tol); best = None
            while j < len(mz) and mz[j] <= t + tol:
                if best is None or abs(mz[j] - t) < abs(mz[best] - t):
                    best = j
                j += 1
            if best is None:
                continue
            cnt = C.parse_formula(ionf[best]); nel = cnt.get(el, 0)
            if nel < 1 or ph[best] <= 0:
                continue
            ratio = chh / ph[best]
            if label == "81Br":                # ~0.97 per Br adduct/atom
                ok = 0.55 <= ratio <= 1.4 * nel
            elif label == "37Cl":              # 37Cl ~0.32 per Cl
                ok = 0.18 <= ratio <= 0.5 * nel
            else:                              # 13C/15N/34S/29Si/30Si/18O: count-aware
                exp = nel * per
                ok = 0.3 * exp <= ratio <= 2.5 * exp and ratio < 1.0
            if not ok:
                continue
            if strict and label != "13C" and not own_line_of(
                    ionf[best], float(mz[best]), float(ph[best]), cmz, chh, d, cfg, wide=ppm,
                    fallback_rel=nel * per, cache=envelopes):
                n_not_own += 1
                continue
            try:
                L.attach_isotopologue(ledger, ledger.at[i, "peak_id"], pid[best],
                                      iso_label=label)
                ledger.at[i, "commentary"] = (
                    f"reclaimed {label} satellite of {ionf[best]} "
                    f"(ratio {ratio:.2f}); envelope-pass leak")
                n += 1
            except L.LedgerError:
                pass
            break
    log(f"[cleanup] reclaimed {n} leaked isotopologue satellites"
        + (f" ({n_not_own} heteroatom line(s) not the parent's own)" if n_not_own else ""))
    out = {"reclaimed": n}
    if n_not_own:
        out["not_own"] = n_not_own
    return out


def reclaim_envelope_tails(ledger: pd.DataFrame, *, ppm: float = 6.0, log=print) -> dict:
    """Attach the DEEP multi-halogen isotope envelope (k>=2 of ³⁷Cl / ⁸¹Br) of a
    poly-halogen M0 to leaked unexplained peaks. reclaim_satellites only does the
    single k=1 step, so a chlorinated paraffin's M+4/M+6/... ³⁷Cl tail -- which for
    many Cl is BRIGHTER than M0 -- leaks into 'unexplained' (the dominant satellite
    leak measured on a nitrate-CIMS batch). Walk k=2..nX from each M0 and accept an
    unexplained peak whose intensity ratio matches the binomial C(nX,k)(p/q)^k.
    Touches only unexplained rows; the ratio gate (and exact +k·Δ mass) prevent
    grabbing an unrelated neighbour. p/q: ³⁷Cl 0.3199, ⁸¹Br 0.9728.

    KNOWN LIMITATION (do not trust this to clear real tails): on real batches this
    has been observed to be a no-op — the deep-tail leak it targets is, in
    practice, already absorbed upstream (reclaim_satellites k=1 + the isotope-locked
    known-species/CP recovery), so by the time this runs there are typically no
    leaked unexplained tails left for the binomial gate to match. The unit test
    exercises only the synthetic poly-³⁷Cl case. Kept (harmless, additive — touches
    only unexplained rows) pending a live-data re-evaluation of the gate; see
    docs/ROADMAP.md."""
    from math import comb
    from peaky.chem import isotopes as ISO
    m0 = ledger[ledger["role"] == L.ROLE_M0].dropna(subset=["mz"]).sort_values("mz")
    if not len(m0):
        return {"tails": 0}
    mz = m0["mz"].to_numpy(); pid = m0["peak_id"].to_numpy()
    ionf = m0["ion_formula"].astype(str).to_numpy(); ph = m0["height"].to_numpy()
    STEPS = [(ISO.D_37CL, "37Cl", "Cl", 0.3199), (ISO.D_81BR, "81Br", "Br", 0.9728)]
    n = 0
    for i in ledger.index[ledger["role"] == L.ROLE_UNEXPLAINED]:
        cmz = ledger.at[i, "mz"]
        if pd.isna(cmz):
            continue
        cmz = float(cmz); chh = float(ledger.at[i, "height"]) if pd.notna(ledger.at[i, "height"]) else 0.0
        done = False
        for D, label, el, pq in STEPS:
            for k in range(2, 11):
                t = cmz - k * D; tol = cmz * ppm * 1e-6
                j = bisect.bisect_left(mz, t - tol); best = None
                while j < len(mz) and mz[j] <= t + tol:
                    if best is None or abs(mz[j] - t) < abs(mz[best] - t):
                        best = j
                    j += 1
                if best is None:
                    continue
                nX = C.parse_formula(ionf[best]).get(el, 0)
                if k > nX or ph[best] <= 0:
                    continue
                exp = comb(nX, k) * (pq ** k)            # binomial intensity vs M0
                ratio = chh / ph[best]
                if 0.35 * exp <= ratio <= 2.8 * exp:
                    try:
                        L.attach_isotopologue(ledger, ledger.at[i, "peak_id"], pid[best],
                                              iso_label=f"{k}x{label}")
                        ledger.at[i, "commentary"] = (
                            f"reclaimed {k}x{label} envelope tail of {ionf[best]} "
                            f"(ratio {ratio:.2f} vs binomial {exp:.2f})")
                        n += 1; done = True
                    except L.LedgerError:
                        pass
                    break
            if done:
                break
    log(f"[cleanup] reclaimed {n} deep halogen-envelope tails (k>=2)")
    return {"tails": n}


F_DEMOTE_MIN = 4   # F count above which an unanchored, non-PFCA fit is an F-monster


def _confirmed_iso_labels(s) -> set:
    """Set of server-confirmed isotope labels from a row's isotopologues JSON
    (composite labels split: '13C+81Br' -> {'13C','81Br'})."""
    out: set = set()
    if isinstance(s, str) and s.strip().startswith("["):
        try:
            for d in json.loads(s):
                for p in str(d.get("label", "")).split("+"):
                    if p:
                        out.add(p)
        except Exception:
            pass
    return out


def _iso_count(s) -> int:
    if isinstance(s, str) and s.strip().startswith("["):
        try:
            return len(json.loads(s))
        except Exception:
            return 0
    return 0


def _is_pfca(cnt: dict) -> bool:
    """Perfluorocarboxylic acid CnHF(2n-1)O2 (TFA, PFPrA, ... PFOA)."""
    nC = cnt.get("C", 0)
    return (nC >= 2 and cnt.get("H", 0) == 1 and cnt.get("O", 0) == 2
            and cnt.get("F", 0) == 2 * nC - 1)


def demote_unconfirmed_fluorine(ledger: pd.DataFrame, *, f_min: int = F_DEMOTE_MIN,
                                cfg=None, log=print) -> dict:
    """Demote M0 assignments resting on UNCONFIRMED fluorine. ¹⁹F is 100%
    monoisotopic, so a high-F formula has NO isotope twin to corroborate it; when it
    is also not a known PFCA and carries no Cl/Br/S anchor (whose ³⁷Cl/⁸¹Br/³⁴S
    pattern WOULD confirm a heavy atom), a high-F fit is almost always a mass
    coincidence ('F-monster', e.g. C11H6F16). Demote Assigned->Candidate and flag
    below_assignability. Real PFCAs and isotope-anchored F species are kept.

    The fluorine evidence a spectrum CAN show is a CF2 ladder (fluorine.py: the
    same remaining composition +/- k CF2 as picked lines of this file, at
    consistent heights). A reading with enough ladder lines is not refused --
    no below_assignability -- unless the 14N twin of its 15N alias or its own
    13C line refutes it; it is Candidate until enough members of its ladder are
    committed, and then keeps the tier the tier engine gave it. `cfg` (the
    file's PassConfig) supplies the ladder's windows and the 13C floor."""
    n = n_ladder = 0
    has_ba = "below_assignability" in ledger.columns
    has_iso = "isotopologues" in ledger.columns
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)   # merged ledger has no role col
    ladder = FL.verdicts(ledger, cfg=cfg)
    for i in target:
        cnt = C.parse_formula(str(ledger.at[i, "neutral_formula"] or ""))
        if cnt.get("F", 0) < f_min:
            continue
        if _is_pfca(cnt):
            continue
        # a Cl/Br/S anchor exempts F only when its diagnostic isotope is CONFIRMED
        # (34S/37Cl/81Br) -- NOT merely present in the formula. A reagent Br adduct's
        # 81Br confirms the ADDUCT, not the neutral, so it does not count. On the
        # merged ledger (no isotopologues column) fall back to formula-presence.
        if has_iso:
            labs = _confirmed_iso_labels(ledger.at[i, "isotopologues"])
            ad = str(ledger.at[i, "adduct"]) if "adduct" in ledger.columns else ""
            if ((cnt.get("S", 0) and "34S" in labs)
                    or (cnt.get("Cl", 0) and "37Cl" in labs)
                    or (cnt.get("Br", 0) and "81Br" in labs and "Br" not in ad)):
                continue
        elif cnt.get("Cl", 0) or cnt.get("Br", 0) or cnt.get("S", 0):
            continue
        fl = ladder.get(ledger.at[i, "peak_id"]) if "peak_id" in ledger.columns else None
        if fl is not None and fl.lift:
            # fluorine read off a CF2 ladder: not refused (no below_assignability);
            # Candidate until enough of its members are committed (the reason
            # then says so), else the tier engine's tier stands
            note = f"F{cnt.get('F', 0)} " + FL.lift_note(fl)
            if not fl.full and str(ledger.at[i, "tier"]) == "Assigned":
                ledger.at[i, "tier"] = "Candidate"
                _note(ledger, i, note)
            if "commentary" in ledger.columns:
                prev = str(ledger.at[i, "commentary"] or "")
                ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
            n_ladder += 1
            continue
        if str(ledger.at[i, "tier"]) == "Assigned":
            ledger.at[i, "tier"] = "Candidate"
        if has_ba:
            ledger.at[i, "below_assignability"] = True
        if "commentary" in ledger.columns:
            note = (f"unconfirmed fluorine (F{cnt.get('F', 0)}; ¹⁹F monoisotopic, no "
                    "CONFIRMED Cl/Br/S isotope anchor, not a PFCA) -- likely mass coincidence"
                    + (f"; {FL.veto_note(fl)}" if fl is not None and fl.veto else ""))
            prev = str(ledger.at[i, "commentary"] or "")
            ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
        n += 1
    log(f"[cleanup] demoted {n} unconfirmed-fluorine M0 (F>={f_min}, F-monsters)"
        + (f"; {n_ladder} kept on their CF2 ladder" if n_ladder else ""))
    out = {"f_demoted": n}
    if n_ladder:
        out["f_ladder"] = n_ladder
    return out


HC_CARBON_MAX = 0.35   # H/C below this (F-free) -> implausibly carbon-rich skeleton


def demote_implausible_carbon(ledger: pd.DataFrame, *, hc_max: float = HC_CARBON_MAX,
                              log=print) -> dict:
    """Demote M0 assignments resting on an implausibly carbon-rich skeleton:
    (H+F)/C below `hc_max`. F counts as an H-equivalent rather than exempting
    the formula: true perfluoro classes have high (H+F)/C (PFCA ~2, C6F6 =1)
    and are spared, while an F-decorated bare-carbon fit (C16HF3O, (H+F)/C
    0.25) no longer slips through on an F-free clause. F>=4 fluorine-monsters
    are additionally handled by demote_unconfirmed_fluorine. A bare carbon
    cluster such as C27H8 / C36H6O is a high-mass mass-coincidence, not a real
    organic-aerosol molecule (real SOA sits at H/C ~1-2). Demote
    Assigned->Candidate and flag below_assignability. C>=2 only. Same
    arithmetic as the plausibility 'carbon-rich' flag."""
    n = 0
    has_ba = "below_assignability" in ledger.columns
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)   # merged ledger has no role col
    for i in target:
        cnt = C.parse_formula(str(ledger.at[i, "neutral_formula"] or ""))
        nc = cnt.get("C", 0)
        if nc < 2:
            continue
        hc = (cnt.get("H", 0) + cnt.get("F", 0)) / nc   # F counts as H-equivalent
        if hc >= hc_max:
            continue
        if str(ledger.at[i, "tier"]) == "Assigned":
            ledger.at[i, "tier"] = "Candidate"
        if has_ba:
            ledger.at[i, "below_assignability"] = True
        if "commentary" in ledger.columns:
            note = f"implausibly carbon-rich ((H+F)/C {hc:.2f}) -- likely mass coincidence"
            prev = str(ledger.at[i, "commentary"] or "")
            ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
        n += 1
    log(f"[cleanup] demoted {n} implausibly-carbon-rich M0 ((H+F)/C<{hc_max})")
    return {"c_demoted": n}


# anion channels need a functional group: [M-H]- an acidic proton, the cluster
# adducts ([M+Br]-/[M+CO3]-/[M+NO3]-/...) an H-bond donor / polar site. Electron
# attachment [M]-. is the ONLY negative channel a heteroatom-free species can use.
_EA_ADDUCTS = {"[M]-.", "[M]-", "[M+O2]-"}

# Functional-group cluster anions whose atoms, "absorbed" into a hydrocarbon
# neutral, yield a CLOSED-SHELL oxygenated/N neutral whose radical anion M-. has
# the same ion mass. A pure hydrocarbon cannot bind CO3-/NO3- (no polar site --
# demote_implausible_ionization), but the SAME CxHyOz- ion composition IS exactly
# the radical anion of that closed-shell neutral: e.g. "C6H6 [M+CO3]-" == "C7H6O3
# [M]-.". The gate is `dbe_ok` on the ion composition read as a neutral: when it
# is closed-shell, M-. is the sane oxygenated identity (the [M-H]- reading of the
# same ion would need the odd-electron neutral C7H7O3).
_RADICAL_CLUSTER_ATOMS = {
    "[M+CO3]-": {"C": 1, "O": 3},
    "[M+NO3]-": {"N": 1, "O": 3},
    "[M+^NO3]-": {"N": 1, "O": 3},
}
# channels that require a real functional group -> independent proof the neutral
# exists (corroboration for the radical-anion relabel).
_PRIMARY_ANION_CHANNELS = ("[M-H]-", "[M+Br]-", "[M+Cl]-")


def relabel_radical_anions(ledger: pd.DataFrame, *, log=print) -> dict:
    """Relabel pure-hydrocarbon FG-cluster anions (e.g. C6H6 [M+CO3]-) as the
    radical anion M-. of the closed-shell oxygenated neutral that shares the ion
    mass (C7H6O3 [M]-.). The ion composition must pass `dbe_ok` read as a
    neutral: it is then a closed-shell CxHyOz whose M-. is exactly this ion (its
    [M-H]- reading would need an odd-electron neutral) -- a sane oxygenated
    molecule, not an impossible hydrocarbon carbonate adduct.

    Corroborated when that neutral is independently assigned via a functional-group
    channel ([M-H]-/[M+Br]-/[M+Cl]-): it stays a visible Candidate (not below-
    assignability). Uncorroborated -> Candidate + tentative_lead: a flagged
    best-guess, still shown (users want the best guess even when it's a guess),
    just lowest-confidence -- unsupported, not contradicted, so a lead (C19(c));
    corroborated clears both flags. Runs BEFORE demote_implausible_ionization so the
    relabeled rows (now hetero-bearing neutral + [M]-. adduct) escape the
    hydrocarbon demote. Negative-mode FG-cluster anions only."""
    if "neutral_formula" not in ledger.columns or "adduct" not in ledger.columns:
        return {"radical_relabeled": 0, "radical_corroborated": 0}
    corrob = {str(ledger.at[j, "neutral_formula"] or "")
              for j in ledger.index
              if str(ledger.at[j, "adduct"]) in _PRIMARY_ANION_CHANNELS}
    corrob.discard("");  corrob.discard("nan")
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)
    n = nc = 0
    for i in target:
        atoms = _RADICAL_CLUSTER_ATOMS.get(str(ledger.at[i, "adduct"]))
        if atoms is None:
            continue
        cnt = C.parse_formula(str(ledger.at[i, "neutral_formula"] or ""))
        if cnt.get("C", 0) < 1:
            continue
        if sum(cnt.get(e, 0) for e in ("O", "N", "S", "P", "F", "Cl", "Br", "I", "Si")):
            continue                                 # only pure-hydrocarbon mislabels
        ion = dict(cnt)
        for e, k in atoms.items():
            ion[e] = ion.get(e, 0) + k               # closed-shell neutral == ion composition
        if not C.dbe_ok(ion)[0] or not C.oxygen_ok(ion)[0]:
            continue                                 # not a valid closed-shell molecule
        new_neutral = C.format_formula(ion)
        is_corrob = new_neutral in corrob
        ledger.at[i, "neutral_formula"] = new_neutral
        ledger.at[i, "adduct"] = "[M]-."
        if "ion_formula" in ledger.columns:
            ledger.at[i, "ion_formula"] = new_neutral + "-"
        if "dbe" in ledger.columns:
            ledger.at[i, "dbe"] = C.dbe(ion)
        if str(ledger.at[i, "tier"]) == "Assigned":
            ledger.at[i, "tier"] = "Candidate"
        if is_corrob:
            # corroborated: the relabel clears both flags (it always cleared
            # below_assignability)
            L.reset_flags(ledger, i)
        else:
            # uncorroborated: a lead; a hard flag an earlier demote set stays
            # (a row both mark stays hard)
            L.mark_lead(ledger, i, "radical_anion")
        if "confidence" in ledger.columns:
            ledger.at[i, "confidence"] = ("Good (radical anion, corroborated)"
                                          if is_corrob else "Low (radical anion)")
        note = (f"radical anion M-. of {new_neutral}: the {new_neutral}- ion composition "
                "is a closed-shell neutral (dbe_ok), so its [M-H]- reading would need an "
                "odd-electron neutral -- it is M-. of the closed-shell neutral, not a "
                "hydrocarbon+CO3 adduct; "
                + ("corroborated by an independent [M-H]-/[M+Br]- assignment of the same neutral"
                   if is_corrob else "uncorroborated best-guess (no [M-H]-/[M+Br]- partner)"))
        for col in ("commentary",):
            if col in ledger.columns:
                prev = str(ledger.at[i, col] or "")
                ledger.at[i, col] = (prev + "; " + note) if prev and prev != "nan" else note
        if "tier_reason" in ledger.columns:
            ledger.at[i, "tier_reason"] = note
        n += 1
        nc += int(is_corrob)
    log(f"[cleanup] relabeled {n} hydrocarbon FG-cluster anions as radical anions M-. "
        f"({nc} corroborated by [M-H]-/[M+Br]-)")
    return {"radical_relabeled": n, "radical_corroborated": nc}


def _ts_pair_r(ts_peaks, mz_a: float, mz_b: float, *, tol: float = 0.004,
               min_partner: float = 300.0, min_seen: int = 4):
    """Batch time-correlation of two ion masses: Pearson r on log1p per-sample
    max heights (absent sample = 0 -- co-absence is signal for an event pair).
    Returns (r, n_samples) or (None, n) when the partner is not genuinely
    present (max < min_partner or seen in < min_seen samples) or a series is
    constant."""
    pk = ts_peaks
    if "peak_id" in pk.columns:
        pk = pk.drop_duplicates(["sample_item_id", "peak_id"])
    smp = pk["sample_item_id"].unique()
    if len(smp) < 6:
        return None, len(smp)
    prof = {}
    for key, mz0 in (("a", mz_a), ("b", mz_b)):
        d = pk[(pk["mz"] - mz0).abs() <= tol]
        ts = d.groupby("sample_item_id")["height"].max()
        prof[key] = np.array([float(ts.get(s, 0.0)) for s in smp])
    b = prof["b"]
    if b.max() < min_partner or int((b > 0).sum()) < min_seen:
        return None, len(smp)
    a, b = np.log1p(prof["a"]), np.log1p(b)
    if a.std() == 0 or b.std() == 0:
        return None, len(smp)
    return float(np.corrcoef(a, b)[0, 1]), len(smp)


def annotate_easyic_ambiguity(ledger: pd.DataFrame, *, ts_peaks=None,
                              ts_r_min: float = 0.9, profile=None,
                              log=print) -> dict:
    """EasyIC⁺ fragmentation / clustering ambiguity (easyic context only). A
    low-pressure charge-transfer source FRAGMENTS, and one running on solvent
    vapour also CLUSTERS, so four MS1-irreducible readings recur (the first
    three all observed on the 2026-08-31 gin headspace run):

      1. A CnH2n "[M+H]+" commit (the alkene reading) is the SAME ion as an
         alcohol's in-source dehydration [CnH2n+2O + H - H2O]+. When that
         alcohol is independently committed on its own hydride channel [M-H]+
         (its ion sits exactly +O away), the dehydration reading is
         corroborated -> RELABEL onto the alcohol (the radical-anion ruling:
         stays a visible Candidate). Uncorroborated -> keep the alkene,
         append the ambiguity note. (Gin: C4H8/C5H10 [M+H]+ were dehydrated
         butanol/amyl alcohol -- the C4H9O+/C5H11O+ partners were present.)
      2. Any heteroatom-free CxHyOz "[M+H]+" is ion-identical to
         [CxH(y+2)Oz - H]+: protonated CARBONYL vs hydride-abstracted ALCOHOL
         (59.049 = acetone AND propanol, both real in the gin). Commentary
         only -- MS1 cannot split them, and both may contribute.
      3. A pure-hydrocarbon cation with DBE >= 2 may be a FRAGMENT of a larger
         analyte (monoterpenes fragment; C7H9+ etc.), not the intact neutral.
         Commentary only.
      4. A CLUSTER-vs-covalent reading: a source that runs on solvent vapour
         builds proton- and hydride-bound clusters of it, and a cluster is the
         SAME ION as its covalent isomer -- C4H11O2+ is both protonated
         C4H10O2 (a butanediol) and [EtOH-H]+.EtOH, C4H9O+ is both protonated
         C4H8O and that dimer's -H2O condensation product. Exactly the case-2
         situation, one ionisation step further out. `solvent_clusters`
         COMMITS such an ion as the cluster when the full ladder is behind it
         (monomer present and strong, rung below observed, spacing exact); this
         note is for the rows it did NOT take -- a ladder broken by an unpicked
         rung, a condensation ion far too bright for its parent, or a run with
         the cluster channel switched off. The covalent reading is kept and the
         cluster reading recorded beside it. Commentary only, and it fires only
         while a constituent solvent's own monomer is strong in the SAME
         spectrum (`solvent_clusters.covalent_alias_notes`).

    Cases 1-3 skip LOCKED rows (the pass-0 ethanol hydride lock already carries
    its own observation-based commentary). Case 4 deliberately does not -- see
    the sweep at the end of the function -- but it is excluded at source on the
    rows `solvent_clusters` itself committed.

    `profile` is the run's ContextProfile; it supplies the source solvents for
    case 4 and defaults to the easyic context, which is the only context this
    stage runs under.

    With a batch `ts_peaks` table, a SECOND corroboration route opens: a
    single spectrum cannot tell genuine-butene + genuine-MEK from dehydrated
    butanol + its hydride ion, but the BATCH can -- the dehydration pair
    (CnH2n·H+ and CnH2n+1O+, exactly +O apart) rises and falls together.
    Pearson r on log heights across the batch >= `ts_r_min` (with the partner
    genuinely present) promotes the note to the relabel, and the carbonyl
    commit sitting ON the partner mass gets the correlation evidence appended
    to its dual-reading note (the alcohol contributes on that channel too)."""
    if "neutral_formula" not in ledger.columns or "adduct" not in ledger.columns:
        return {"easyic_dehydration": 0, "easyic_dual": 0, "easyic_fragment": 0,
                "easyic_cluster": 0}
    out = {"easyic_dehydration": 0, "easyic_dual": 0, "easyic_fragment": 0,
           "easyic_cluster": 0}
    # case 4, built from the SAME library the commit layer uses, so the two
    # cannot describe the chemistry differently
    cluster_notes = SC.covalent_alias_notes(
        ledger, profile if profile is not None else X.get_context("easyic"))
    # alcohols committed on the hydride channel corroborate a dehydration ion
    alcohols = {str(ledger.at[j, "neutral_formula"] or "")
                for j in ledger.index
                if str(ledger.at[j, "adduct"]) == "[M-H]+"
                and str(ledger.at[j, "role"]) == L.ROLE_M0}
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)
    partner_hits = []   # (partner_mz, alkene_mz, alcohol_formula, r, n)
    for i in target:
        if "locked" in ledger.columns and bool(ledger.at[i, "locked"]):
            continue
        add = str(ledger.at[i, "adduct"])
        nf = str(ledger.at[i, "neutral_formula"] or "")
        if not nf or nf == "nan":
            continue
        cnt = C.parse_formula(nf)
        hetero = sum(cnt.get(e, 0)
                     for e in ("N", "S", "P", "F", "Cl", "Br", "I", "Si"))
        nC, nH, nO = cnt.get("C", 0), cnt.get("H", 0), cnt.get("O", 0)
        note = None
        if add == "[M+H]+" and hetero == 0 and nO == 0 and nC >= 3 \
                and nH == 2 * nC:
            alc = C.format_formula({"C": nC, "H": nH + 2, "O": 1})
            basis = None
            if alc in alcohols:
                basis = (f"corroborated by {alc} committed on its own hydride "
                         "channel [M-H]+")
            elif ts_peaks is not None and len(ts_peaks) and "mz" in ledger.columns:
                # the batch can tell the pair apart: the dehydration ion and
                # its +O hydride partner rise and fall TOGETHER; independent
                # butene + MEK would not.
                mz_i = float(ledger.at[i, "mz"])
                r, nsm = _ts_pair_r(ts_peaks, mz_i, mz_i + C.M["O"])
                if r is not None and r >= ts_r_min:
                    basis = ("corroborated by batch time-correlation with its "
                             f"hydride-channel ion at m/z {mz_i + C.M['O']:.4f} "
                             f"(r={r:.2f} over {nsm} samples)")
                    partner_hits.append((mz_i + C.M["O"], mz_i, alc, r, nsm))
            if basis:
                ledger.at[i, "neutral_formula"] = alc
                ledger.at[i, "adduct"] = "[M+H-H2O]+"
                if "dbe" in ledger.columns:
                    ledger.at[i, "dbe"] = C.dbe(alc)
                if str(ledger.at[i, "tier"]) == "Assigned":
                    ledger.at[i, "tier"] = "Candidate"
                if "confidence" in ledger.columns:
                    ledger.at[i, "confidence"] = \
                        "Good (easyic dehydration, corroborated)"
                note = (f"in-source dehydration of {alc}: same ion as the {nf} "
                        f"[M+H]+ alkene reading; {basis} (EasyIC fragments "
                        "alcohols)")
                out["easyic_dehydration"] += 1
            else:
                note = (f"EasyIC ambiguity: this ion is {nf} [M+H]+ (alkene) OR "
                        f"an alcohol's in-source dehydration [{alc}+H-H2O]+ "
                        f"(no corroborating {alc} [M-H]+ in this sample)")
                out["easyic_dual"] += 1
        elif add == "[M+H]+" and hetero == 0 and nO >= 1:
            alc = C.format_formula({"C": nC, "H": nH + 2, "O": nO})
            note = (f"EasyIC ambiguity: same ion is [{nf}+H]+ (carbonyl/ether) "
                    f"and [{alc}-H]+ (alcohol via hydride abstraction) -- MS1 "
                    "cannot distinguish; both may contribute")
            out["easyic_dual"] += 1
        elif add in ("[M+H]+", "[M]+.") and hetero == 0 and nO == 0 \
                and C.dbe(cnt) >= 2:
            note = (f"fragmenting source: {nf} may be a FRAGMENT of a larger "
                    "analyte (monoterpenes/aromatics fragment under EasyIC), "
                    "not the intact neutral")
            out["easyic_fragment"] += 1
        if note and "commentary" in ledger.columns:
            prev = str(ledger.at[i, "commentary"] or "")
            ledger.at[i, "commentary"] = \
                (prev + "; " + note) if prev and prev != "nan" else note
    # case 4, appended in its own sweep: it does NOT skip locked rows the way
    # the loop above does. A lock says no pass may CHANGE this reading -- which
    # is why case 1, the only one that relabels, has to respect it -- but the
    # pass that locked a High grid winner never weighed a cluster reading at
    # all, and that is exactly where the note earns its place (C4H11O2+ and
    # C4H9O+ are both locked pass-1 backbone rows on the run this came from).
    # Committed solvent clusters are excluded at source (they carry their own,
    # better, commentary); this only ever adds a sentence.
    if "commentary" in ledger.columns:
        for i, cnote in cluster_notes.items():
            _append_commentary(ledger, i, cnote)
            out["easyic_cluster"] += 1
    # symmetric upgrade: the carbonyl commit sitting ON a time-corroborated
    # partner mass carries an alcohol contribution too -- append the evidence
    # to its dual-reading note (reading kept; the batch cannot apportion the
    # carbonyl/alcohol split, only prove the alcohol is in there).
    if partner_hits and "commentary" in ledger.columns and "mz" in ledger.columns:
        for pmz, amz, alc, r, nsm in partner_hits:
            near = ledger.index[(ledger["mz"] - pmz).abs() <= 0.004]
            for j in near:
                if str(ledger.at[j, "role"]) != L.ROLE_M0 \
                        or str(ledger.at[j, "adduct"]) != "[M+H]+":
                    continue
                extra = (f"batch time-correlation with the -H2O dehydration ion "
                         f"at m/z {amz:.4f} (r={r:.2f} over {nsm} samples) -- a "
                         f"significant {alc} [M-H]+ (alcohol) contribution on "
                         "this channel")
                prev = str(ledger.at[j, "commentary"] or "")
                ledger.at[j, "commentary"] = \
                    (prev + "; " + extra) if prev and prev != "nan" else extra
    log(f"[cleanup] easyic ambiguity: {out['easyic_dehydration']} dehydration "
        f"relabels, {out['easyic_dual']} dual-reading notes, "
        f"{out['easyic_fragment']} fragment notes, "
        f"{out['easyic_cluster']} solvent-cluster alias notes"
        + (f", {len(partner_hits)} TS-corroborated pairs" if partner_hits else ""))
    return out


# Positive-mode N-carrying reagent-cluster cations. A PURE HYDROCARBON has no
# site to bind these (and would show [M+H]+ if it ionized at all), so the
# cluster's N(/O) belongs to the ANALYTE: re-read as [M+H]+ of the N-heterocycle
# obtained by absorbing the cluster into the neutral. {atoms added to neutral M
# to reach the [M+H]+ neutral M'} = (cluster cation composition) - H.
_REAGENT_N_CLUSTERS = {
    "[M+NH4]+": {"N": 1, "H": 3},                      # ion-H = M + NH3
    "[M+(CH4N2O)H]+": {"C": 1, "H": 4, "N": 2, "O": 1},  # ion-H = M + CH4N2O (urea)
    "[M+C3H7NH3]+": {"C": 3, "H": 9, "N": 1},            # ion-H = M + C3H9N (propylamine)
}


def relabel_reagent_n_adducts(ledger: pd.DataFrame, *, log=print) -> dict:
    """Positive-mode plausibility arbitration. A pure hydrocarbon assigned via an
    N-carrying reagent-cluster cation ([M+NH4]+ / uronium [M+(CH4N2O)H]+) is
    implausible: a hydrocarbon has no basic/polar site to bind the cluster, and a
    real one would ionize as [M+H]+. The reagent N is better read as ANALYTE N ->
    re-read as [M+H]+ of the N-heterocycle M' = M + (cluster - H) (C5H6
    [M+(CH4N2O)H]+ -> C6H10N2O [M+H]+; C5H6 [M+NH4]+ -> C5H9N [M+H]+).

    SKIPPED when the same hydrocarbon also has its own [M+H]+ row -- then it is a
    genuine hydrocarbon (e.g. a terpene C10H16 that legitimately forms [M+NH4]+),
    so its cluster adducts are left alone. The specific N-heterocycle is rarely
    cross-channel-confirmed and the region is often reagent background, but the
    protonated-heterocycle label is the saner best-guess and stays visible. It is
    the SAME ION as the reading it replaces, so it keeps its tier and confidence
    (the tier answers "is the ion right?"; tiers.REAGENT_N_OPEN_MARK): the doubt
    is the split's, which the note says and the evidence level decides. Until
    0.10 the re-read was set to Candidate, "Low (reagent-N re-read)" and a
    tentative_lead (setter `reagent_n`, still read on older ledgers) whatever the
    files had shown (the trimethylamine ion of a uronium field batch, Assigned in
    16 of 17 files, came out of the merge as Candidate); a lead on a row that
    keeps Assigned would list it among the single-sample workbook's "Below
    assignability" rows as well. Positive adducts only (negative reagents never
    hit these).

    That skip key is a PRESENCE test, so on a batch it is applied ONCE to the
    merged ledger (assign_batch.run; the per-file stage is gated off with
    assign.run(reagent_n_relabel=False)): per file, whether the hydrocarbon's own
    [M+H]+ row was picked flips with each file's S/N, and the same ion then came
    out as C15H22 [M+NH4]+ in fourteen files and C15H25N [M+H]+ in the fifteenth.
    Works on a merged frame as it does on a ledger: `role` is optional, and the
    columns it annotates (ion_formula, dbe, commentary, tier_reason) are each
    written only when present."""
    if "neutral_formula" not in ledger.columns or "adduct" not in ledger.columns:
        return {"reagent_n_relabeled": 0}
    hc_with_mh = {str(ledger.at[j, "neutral_formula"] or "")
                  for j in ledger.index if str(ledger.at[j, "adduct"]) == "[M+H]+"}
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)
    n = 0
    for i in target:
        add = _REAGENT_N_CLUSTERS.get(str(ledger.at[i, "adduct"]))
        if add is None:
            continue
        f_raw = str(ledger.at[i, "neutral_formula"] or "")
        cnt = C.parse_formula(f_raw)
        if cnt.get("C", 0) < 1:
            continue
        if sum(cnt.get(e, 0) for e in ("O", "N", "S", "P", "F", "Cl", "Br", "I", "Si")):
            continue                                  # only pure-hydrocarbon mislabels
        if f_raw in hc_with_mh:
            continue                                  # genuine hydrocarbon (has its own [M+H]+)
        m2 = {e: cnt.get(e, 0) + add.get(e, 0) for e in set(cnt) | set(add)}
        if not C.dbe_ok(m2)[0] or not C.oxygen_ok(m2)[0]:
            continue                                  # not a valid closed-shell neutral
        new = C.format_formula(m2)
        add_label = str(ledger.at[i, "adduct"])       # the reading being replaced
        ledger.at[i, "neutral_formula"] = new
        ledger.at[i, "adduct"] = "[M+H]+"
        if "ion_formula" in ledger.columns:
            ledger.at[i, "ion_formula"] = C.format_formula({**m2, "H": m2.get("H", 0) + 1}) + "+"
        if "dbe" in ledger.columns:
            ledger.at[i, "dbe"] = C.dbe(m2)
        note = (f"re-read {f_raw} {add_label} as [M+H]+ "
                f"of {new}: a pure hydrocarbon has no site to bind the reagent N-cluster and "
                "would show [M+H]+ if it ionized -- the cluster N belongs to the analyte "
                "(N-heterocycle), not [M+reagent]+ of a hydrocarbon; tentative (this region "
                "is often reagent background); the same ion, so the tier stands and the "
                "split stays open")
        if "commentary" in ledger.columns:
            prev = str(ledger.at[i, "commentary"] or "")
            ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
        if "tier_reason" in ledger.columns:
            ledger.at[i, "tier_reason"] = note
        n += 1
    log(f"[cleanup] re-read {n} hydrocarbon reagent-N-cluster adducts as [M+H]+ of an N-heterocycle")
    return {"reagent_n_relabeled": n}


# ¹⁵N-labelled ammonium CIMS: the in-source DECLUSTERING cascade. At the
# transfer RF of the 2026-09-10 exploratory file the [M+^NH4]+ cluster
# splits with the proton staying on the analyte ([M+H]+ at 0.3-0.95 x the
# adduct), and the protonated oxygenate then loses water ([M+H-H2O]+); a second
# route keeps the ammonium and loses water ([M+^NH4-H2O]+). MS2 of the
# C11H14O2 parent showed exactly this (197.130 -> 179.107 -> 161.096, plus
# 179.120), and the C12H18O2 parent (213.162 -> 195.151 / 177.127) had NO
# surviving [M+H]+ at all. In MS1 the dehydration ions are ion-identical to the
# [M+H]+ / [M+^NH4]+ of the alkene/enone X-H2O, so the assigner reads them as a
# SECOND neutral. This pass re-reads them onto the hydrate X -- the EasyIC
# dehydration ruling with the labelled adduct as the corroborating channel:
#   * X must own an M0 on the labelled channel [M+^NH4]+, AND either its
#     protonated form [M+H]+ or its ammonium-retaining water loss
#     [M+^NH4-H2O]+ must be present (so a dehydration is expected);
#   * an UNEXPLAINED peak at X's [M+H-H2O]+ / [M+^NH4-H2O]+ mass is committed
#     to X on that alias (Candidate);
#   * the alkene reading Y=X-H2O sitting on those masses is relabelled only when
#     Y's OWN labelled adduct is weak relative to its protonated form
#     (I[Y+^NH4] < own_adduct_max x I[Y+H]) -- a genuine oxygenate in this source
#     shows its adduct at >= its protonated form; otherwise the row keeps Y and
#     gets the ambiguity note. When Y has NO protonated form at all there is
#     nothing to measure its adduct against, and the fallback is parent-relative:
#     the row is relabelled only while it is <= own_adduct_max x the PARENT's
#     adduct, i.e. a minor satellite of X. That fallback applies ONLY in the
#     no-[Y+H]+ case -- a Y that has a protonated form is judged on the weakness
#     gate alone, which is what protects a genuine oxygenate sitting next to a
#     bright hydrate. Relabelled rows stay visible (Assigned ->
#     Candidate). A second water loss is annotated, never relabelled.


def relabel_ammonium_dehydration(ledger: pd.DataFrame, *, adduct: str = "[M+^NH4]+",
                                 ppm: float = 4.0, own_adduct_max: float = 0.5,
                                 log=print) -> dict:
    """Re-read the in-source dehydration ions of ¹⁵N-ammonium-adduct parents (see
    the module note above). Returns counts."""
    out = {"nh4_deh_committed": 0, "nh4_deh_relabeled": 0, "nh4_deh_ambiguous": 0,
           "nh4_deh_parents": 0}
    need = {"mz", "height", "role", "adduct", "neutral_formula", "peak_id"}
    if not need.issubset(ledger.columns):
        return out
    mz = ledger["mz"].to_numpy(dtype=float)
    idx = np.asarray(ledger.index)
    has_tier = "tier" in ledger.columns

    def rows_at(target: float) -> list:
        tol = target * ppm * 1e-6
        return [idx[k] for k in np.where(np.abs(mz - target) <= tol)[0]]

    def height(i) -> float:
        v = ledger.at[i, "height"]
        return 0.0 if pd.isna(v) else float(v)

    def locked(i) -> bool:
        # only a PASS-0 (known-species) lock is immutable here: the pass-1 backbone
        # lock is score-based and the re-read keeps the SAME ion (a different
        # neutral reading of it), so the hydrate's own labelled channel outranks it
        if not ("locked" in ledger.columns and bool(ledger.at[i, "locked"])):
            return False
        p = pd.to_numeric(ledger.at[i, "pass_no"], errors="coerce") if "pass_no" in ledger.columns else 1
        return (not pd.isna(p)) and int(p) == 0

    def set_alias(i, X: str, alias: str, note: str, *, relabel: bool):
        cnt = C.parse_formula(X)
        ion = dict(cnt)
        if alias == "[M+H-H2O]+":
            ion["H"] = ion.get("H", 0) - 1; ion["O"] = ion.get("O", 0) - 1
        else:                                   # [M+^NH4-H2O]+
            ion["H"] = ion.get("H", 0) + 2; ion["O"] = ion.get("O", 0) - 1
            ion["^N"] = ion.get("^N", 0) + 1
        ion = {k: v for k, v in ion.items() if v}
        theo = C.ion_mz(X, alias)
        if relabel:
            ledger.at[i, "neutral_formula"] = X
            ledger.at[i, "adduct"] = alias
            ledger.at[i, "ion_formula"] = C.format_formula(ion) + "+"
            if "dbe" in ledger.columns:
                ledger.at[i, "dbe"] = C.dbe(X)
            if "ppm_error" in ledger.columns:
                ledger.at[i, "ppm_error"] = (float(ledger.at[i, "mz"]) - theo) / theo * 1e6
            if "method" in ledger.columns:
                prev = str(ledger.at[i, "method"] or "")
                ledger.at[i, "method"] = (prev + "; nh4-dehydration") if prev and prev != "nan" \
                    else "nh4-dehydration"
            if "confidence" in ledger.columns:
                ledger.at[i, "confidence"] = "Good (in-source dehydration, corroborated)"
        else:
            L.commit_assignment(
                ledger, ledger.at[i, "peak_id"], neutral_formula=X, adduct=alias,
                ion_formula=C.format_formula(ion) + "+", ion_score=0.0,
                ppm_error=(float(ledger.at[i, "mz"]) - theo) / theo * 1e6,
                pass_no=8, method="nh4-dehydration",
                confidence="Good (in-source dehydration, corroborated)", commentary=note)
        if has_tier:
            # an alias reading is never Assigned-grade: an Assigned row drops to
            # Candidate and a row committed from an UNEXPLAINED peak (tier still
            # the ledger default pd.NA, whose str() is '<NA>') gets Candidate too;
            # a row already in another tier keeps it
            t = ledger.at[i, "tier"]
            if _is_na(t) or str(t) in ("Assigned", "nan", "None", ""):
                ledger.at[i, "tier"] = "Candidate"
            if "tier_reason" in ledger.columns:
                ledger.at[i, "tier_reason"] = ("in-source dehydration alias of a labelled-"
                                               "adduct parent (relabel-only channel)")
        if relabel:
            _note(ledger, i, note)
            if "commentary" in ledger.columns:
                prev = str(ledger.at[i, "commentary"] or "")
                ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note

    m0 = ledger["role"].astype(str).eq(L.ROLE_M0)
    parents = [i for i in ledger.index[m0 & ledger["adduct"].astype(str).eq(adduct)]
               if not (has_tier and str(ledger.at[i, "tier"]) not in ("Assigned", "Candidate"))]
    for i in parents:
        if str(ledger.at[i, "adduct"]) != adduct:
            continue                    # re-read onto a hydrate by an earlier parent
        X = _norm_formula(ledger.at[i, "neutral_formula"])
        if not X:
            continue
        cnt = C.parse_formula(X)
        if cnt.get("O", 0) < 1 or cnt.get("H", 0) < 2 or cnt.get("C", 0) < 1:
            continue
        ycnt = dict(cnt); ycnt["H"] -= 2; ycnt["O"] -= 1
        ycnt = {k: v for k, v in ycnt.items() if v}
        if not C.dbe_ok(ycnt)[0]:
            continue
        Y = C.format_formula(ycnt)
        hX = height(i)
        mz_mh = C.ion_mz(X, "[M+H]+")
        mz_d = C.ion_mz(X, "[M+H-H2O]+")
        mz_ad = C.ion_mz(X, "[M+^NH4-H2O]+")
        rows_mh, rows_d, rows_ad = rows_at(mz_mh), rows_at(mz_d), rows_at(mz_ad)
        h_mh = max((height(j) for j in rows_mh), default=0.0)
        h_ad = max((height(k) for k in rows_ad), default=0.0)
        if h_mh <= 0 and h_ad <= 0:
            continue                    # no declustering product -> no dehydration expected
        # a dehydration product cannot much exceed its parent's brightest form:
        # C12H18O2 gave [M+H-H2O]+ at 0.84x its adduct, C11H14O2 at 0.30x -- a
        # 2 kcps parent must not claim 9 kcps acetone as "propanediol - H2O"
        ceiling = 1.5 * max(hX, h_mh)
        out["nh4_deh_parents"] += 1
        basis = (f"parent {X} owns [M+^NH4]+ at m/z {float(ledger.at[i, 'mz']):.4f} "
                 f"({hX:.3g} cps)" + (f", its [M+H]+ is present ({h_mh:.3g} cps)" if h_mh > 0 else "")
                 + (f", its [M+^NH4-H2O]+ is present ({h_ad:.3g} cps)" if h_ad > 0 else ""))
        # (b) the ammonium-retaining water-loss site == Y's own labelled adduct
        for k in rows_ad:
            if locked(k):
                continue
            role = str(ledger.at[k, "role"])
            nf = _norm_formula(ledger.at[k, "neutral_formula"])
            if height(k) > ceiling:
                if role == L.ROLE_M0 and nf == Y:
                    _note(ledger, k, f"ambiguity: same ion as the in-source dehydration [M+^NH4-H2O]+ "
                              f"of {X}, but brighter ({height(k):.3g} cps) than 1.5x that parent's "
                              f"strongest form ({max(hX, h_mh):.3g} cps); kept as {Y}")
                    out["nh4_deh_ambiguous"] += 1
                continue
            if role == L.ROLE_UNEXPLAINED:
                set_alias(k, X, "[M+^NH4-H2O]+",
                          f"in-source dehydration [M+^NH4-H2O]+ of {X}: {basis}", relabel=False)
                out["nh4_deh_committed"] += 1
            elif role == L.ROLE_M0 and str(ledger.at[k, "adduct"]) == adduct and nf == Y:
                h_yh = max((height(j) for j in rows_d
                            if str(ledger.at[j, "role"]) == L.ROLE_M0
                            and str(ledger.at[j, "adduct"]) == "[M+H]+"
                            and _norm_formula(ledger.at[j, "neutral_formula"]) == Y),
                           default=0.0)
                weak_own = h_yh > 0 and height(k) < own_adduct_max * h_yh
                # the parent-relative fallback is ONLY for a Y with no protonated
                # form of its own: with no [Y+H]+ there is nothing to measure the
                # adduct against, so the evidence left is that the row is a minor
                # satellite of the parent's adduct. A Y that HAS a [M+H]+ is judged
                # on the weakness gate alone -- otherwise a genuine oxygenate whose
                # adduct is healthy (0.6x its own protonated form) would still be
                # eaten by any brighter hydrate parent next to it.
                if weak_own or (h_yh <= 0 and height(k) <= own_adduct_max * hX):
                    set_alias(k, X, "[M+^NH4-H2O]+",
                              f"re-read as the in-source dehydration [M+^NH4-H2O]+ of {X} "
                              f"(was {Y} [M+^NH4]+, the same ion): {basis}; {Y}'s own "
                              f"adduct is {height(k):.3g} cps vs {h_yh:.3g} cps protonated"
                              f"{'' if h_yh else ' (no protonated form)'}", relabel=True)
                    out["nh4_deh_relabeled"] += 1
                else:
                    why = (f"its own adduct is strong: {height(k):.3g} cps vs "
                           f"{h_yh:.3g} cps protonated") if h_yh > 0 else (
                           f"it has no protonated form and is not a minor satellite of the "
                           f"parent adduct: {height(k):.3g} cps vs {hX:.3g} cps")
                    _note(ledger, k, f"ambiguity: {Y} [M+^NH4]+ is the same ion as the "
                                     f"in-source dehydration [M+^NH4-H2O]+ of {X} ({basis}); "
                                     f"kept as {Y} ({why})")
                    out["nh4_deh_ambiguous"] += 1
        # (a) the protonated-then-dehydrated site == Y's [M+H]+
        for j in rows_d:
            if locked(j):
                continue
            role = str(ledger.at[j, "role"])
            nf = _norm_formula(ledger.at[j, "neutral_formula"])
            if height(j) > ceiling:
                if role == L.ROLE_M0 and nf == Y:
                    _note(ledger, j, f"ambiguity: same ion as the in-source dehydration [M+H-H2O]+ of "
                              f"{X}, but brighter ({height(j):.3g} cps) than 1.5x that parent's "
                              f"strongest form ({max(hX, h_mh):.3g} cps); kept as {Y}")
                    out["nh4_deh_ambiguous"] += 1
                continue
            if role == L.ROLE_UNEXPLAINED:
                set_alias(j, X, "[M+H-H2O]+",
                          f"in-source dehydration [M+H-H2O]+ of {X}: {basis}", relabel=False)
                out["nh4_deh_committed"] += 1
            elif role == L.ROLE_M0 and str(ledger.at[j, "adduct"]) == "[M+H]+" and nf == Y:
                if h_ad < own_adduct_max * height(j):
                    set_alias(j, X, "[M+H-H2O]+",
                              f"re-read as the in-source dehydration [M+H-H2O]+ of {X} (was "
                              f"{Y} [M+H]+, the same ion): {basis}; {Y}'s own [M+^NH4]+ is "
                              f"only {h_ad:.3g} cps vs {height(j):.3g} cps here", relabel=True)
                    out["nh4_deh_relabeled"] += 1
                else:
                    _note(ledger, j, f"ambiguity: {Y} [M+H]+ is the same ion as the in-source "
                                     f"dehydration [M+H-H2O]+ of {X} ({basis}); kept as {Y} "
                                     f"(its own [M+^NH4]+ is {h_ad:.3g} cps)")
                    out["nh4_deh_ambiguous"] += 1
        # a SECOND water loss is annotated on the parent only
        mz_d2 = mz_d - C.neutral_mass("H2O")
        h_d2 = max((height(j) for j in rows_at(mz_d2)), default=0.0)
        if h_d2 > 0:
            _note(ledger, i, f"second in-source water loss [M+H-2H2O]+ present at m/z "
                             f"{mz_d2:.4f} ({h_d2:.3g} cps)")
    log(f"[cleanup] nh4 dehydration: {out['nh4_deh_parents']} labelled-adduct parents with a "
        f"declustering product; {out['nh4_deh_committed']} unexplained dehydration ions "
        f"committed, {out['nh4_deh_relabeled']} alkene readings re-read, "
        f"{out['nh4_deh_ambiguous']} left ambiguous")
    return out


# ---------------------------------------------------------------------------
# ION-ONLY rows: the electron-attachment line beside each committed acid
# ---------------------------------------------------------------------------
# On a nitrate CIMS the bright O-rich acids show a second line +1.00783 Da (one H)
# above their [M-H]-: the composition of the ACID ITSELF as a radical anion, exact
# to 0.05 mDa and pinned by its own 13C. It is not chemistry of the air -- over a
# multi-day batch the family is anti-correlated with its acids (r -0.8..-0.9),
# moves as one class and collapses 25x within an hour while the [M+NO3]- cluster
# of the same formula stays flat: a SOURCE-STATE effect, unconverted primary ions
# (an electron / O2-.) attaching to compounds with a high electron affinity. The
# ion composition is committed; the ionization process and the neutral stay
# open; nothing existing moves. The peak sits 4.47 mDa above the parent's 13C
# line (H - 13C shift), which is why the stage needs the two separability
# guards below and is NEVER a grid channel (every even-mass peak would gain a
# CHO radical-anion reading against the organonitrate [M-H]- and 13C lines).
ION_ONLY_ADDUCT = "[M]-."
ION_ONLY_METHOD = "ion_only:electron_attachment"
ION_ONLY_PARENT_ADDUCT = "[M-H]-"
#: |z| on the calibrated mass gate a candidate must pass (the Z_TAIL of the
#: labelled rescue / the tier demote: 2.6 sigma)
ION_ONLY_Z = 2.6
#: the window when the run is uncalibrated (no cal_mu): +-3 ppm
ION_ONLY_PPM_UNCAL = 3.0
#: the H - 13C shift: the +H position sits this far ABOVE the parent's 13C line
ION_ONLY_GAP_DA = C.M["H"] - 1.0033548
#: separability, read off the file's own picked peaks: a picker that reports
#: adjacent peaks this close together demonstrably resolves the 13C / +H pair
#: (an Orbitrap below ~m/z 350 picks hundreds of such pairs per file, a ~4k
#: TOF none anywhere -- its M+1 is one blended peak). Slack for centroid error.
ION_ONLY_SEP_SLACK = 1.25
#: ... counted within +- this many Da of the parent (resolution falls with mass)
ION_ONLY_SEP_HALF_WINDOW_DA = 50.0
#: ... and at least this many pairs before the region counts as resolving
ION_ONLY_SEP_MIN_PAIRS = 3


def _resolved_pair_centres(mz_all: np.ndarray) -> np.ndarray:
    """m/z of every adjacent picked-peak pair closer than the 13C/+H gap
    (x slack): where the picker demonstrably resolves peaks at that spacing."""
    s = np.sort(mz_all[np.isfinite(mz_all)])
    if len(s) < 2:
        return np.empty(0)
    d = np.diff(s)
    return ((s[1:] + s[:-1]) / 2.0)[d <= ION_ONLY_SEP_SLACK * ION_ONLY_GAP_DA]


def _resolves_at(centres: np.ndarray, mz: float) -> bool:
    lo, hi = mz - ION_ONLY_SEP_HALF_WINDOW_DA, mz + ION_ONLY_SEP_HALF_WINDOW_DA
    return int(((centres >= lo) & (centres <= hi)).sum()) >= ION_ONLY_SEP_MIN_PAIRS


def commit_ion_only_electron_attachment(ledger: pd.DataFrame, cfg=None, *, log=print) -> dict:
    """Commit the +1.00783 Da electron-attachment line of every committed
    [M-H]- parent as an ION-ONLY Candidate row on `[M]-.` (module note above).

    Per parent (a committed M0 on `[M-H]-`, any tier, flagged neither below
    assignability nor a tentative lead, at least one carbon): the UNEXPLAINED,
    unlocked peak -- never an M0, isotopologue, reagent or artifact, nor a peak a
    stage emptied and locked (the element-evidence clear) -- nearest the parent
    neutral's M-. mass and inside the calibrated gate (|z| <= ION_ONLY_Z via
    passes.core.z_of, the mass-dependent centre when fitted; +-ION_ONLY_PPM_UNCAL
    ppm uncalibrated). Two guards keep
    a 13C line, or an unresolved 13C/+H blend, out of the bucket:
      * the GATE guard -- the gate's half-width at that m/z must be under half
        the 4.47 mDa gap, else the gate itself cannot tell the two positions
        apart (a badly calibrated instrument);
      * the RESOLUTION guard -- the file's own picked peaks must show at least
        ION_ONLY_SEP_MIN_PAIRS adjacent pairs at <= 1.25 x the gap within
        +-50 Da of the parent, else the picker does not resolve that spacing
        there (every ~4k TOF; an Orbitrap above ~m/z 400).
    The new row: neutral = the parent's composition, adduct "[M]-.", ion
    formula "<composition>-", method `ion_only:electron_attachment`, pass 9,
    tier Candidate, confidence "Good (ion only)", `ion_only_of` = the parent's
    peak_id, the shift in mDa and the height ratio in the commentary; never an
    anchor or series tie (those are evidence axes), never locked, never below
    assignability. The parent row is not touched. Returns counts."""
    channels = tuple(getattr(cfg, "ion_only_channels", None) or ())
    out = {"ion_only_committed": 0, "ion_only_parents": 0, "ion_only_candidates": 0,
           "ion_only_skipped_gate": 0, "ion_only_skipped_unresolved": 0,
           "ion_only_channels": list(channels)}
    if ION_ONLY_ADDUCT not in channels:
        return out
    need = {"mz", "height", "role", "adduct", "neutral_formula", "peak_id"}
    if not need.issubset(ledger.columns):
        return out
    if "ion_only_of" not in ledger.columns:
        ledger["ion_only_of"] = pd.NA
    from peaky.assignment.passes import core as PC

    mz_all = pd.to_numeric(ledger["mz"], errors="coerce").to_numpy(dtype=float)
    centres = _resolved_pair_centres(mz_all)
    role = ledger["role"].astype(str)
    # a LOCKED unexplained peak stays unexplained (the element-evidence stage
    # locks the peaks it clears): never an ion-only row
    free = (~ledger["locked"].map(L._truthy).astype(bool) if "locked" in ledger.columns
            else pd.Series(True, index=ledger.index))
    has_tier = "tier" in ledger.columns
    m0 = (role == L.ROLE_M0) & ledger["adduct"].astype(str).eq(ION_ONLY_PARENT_ADDUCT)
    # a flagged parent -- below assignability OR a tentative lead (C19(c): the
    # split must not open a lead-only acid to the bucket) -- lends no ion-only row
    m0 &= ~L.flagged(ledger)
    parents = ledger.index[m0]
    heights = pd.to_numeric(ledger["height"], errors="coerce")
    # the brightest parent claims first (a peak is committed once; a later parent
    # whose line is now an M0 sees no unexplained peak there)
    parents = sorted(parents, key=lambda i: -(heights.at[i] if pd.notna(heights.at[i]) else 0.0))
    mu = getattr(cfg, "cal_mu", None)
    sigma = getattr(cfg, "cal_sigma", None)
    calibrated = mu is not None and sigma is not None
    tof_model = PC.tof_error_model(cfg) if cfg is not None else None
    for i in parents:
        X = _norm_formula(ledger.at[i, "neutral_formula"])
        if not X:
            continue
        cnt = C.parse_formula(X)
        if cnt.get("C", 0) < 1:
            continue
        out["ion_only_parents"] += 1
        theo = C.ion_mz(X, ION_ONLY_ADDUCT)
        # the gate half-width at this mass, in Da
        if calibrated:
            half_ppm = ION_ONLY_Z * float(PC.cal_sigma_at(cfg, theo))
        else:
            half_ppm = ION_ONLY_PPM_UNCAL
        half_da = half_ppm * theo * 1e-6
        if half_da >= ION_ONLY_GAP_DA / 2.0:
            out["ion_only_skipped_gate"] += 1
            continue
        if not _resolves_at(centres, theo):
            out["ion_only_skipped_unresolved"] += 1
            continue
        # the nearest UNEXPLAINED peak inside the gate; on a TOF-class run with the batch's
        # error model a candidate may sit out to ION_ONLY_Z x the model's cap (each one then
        # judged at its own S/N below), never past half the gap to the next line
        reach_da = half_da
        if calibrated and tof_model is not None:
            reach_da = min(max(half_da, ION_ONLY_Z * float(tof_model["cap"]) * theo * 1e-6),
                           0.999 * ION_ONLY_GAP_DA / 2.0)
        un = ledger.index[(role == L.ROLE_UNEXPLAINED) & free
                          & (np.abs(mz_all - theo) <= reach_da)]
        if not len(un):
            continue
        out["ion_only_candidates"] += 1
        best, best_ppm = None, None
        for j in un:
            ppm = (float(ledger.at[j, "mz"]) - theo) / theo * 1e6
            if calibrated:
                z = PC.z_of(ppm, cfg, mz=theo, snr=PC.peak_snr(ledger, ledger.at[j, "peak_id"], cfg))
                if z is None or z > ION_ONLY_Z:
                    continue
            elif abs(ppm) > ION_ONLY_PPM_UNCAL:
                continue
            if best is None or abs(ppm) < abs(best_ppm):
                best, best_ppm = j, ppm
        if best is None:
            continue
        j = best
        h_par = float(heights.at[i]) if pd.notna(heights.at[i]) else 0.0
        h_un = float(heights.at[j]) if pd.notna(heights.at[j]) else 0.0
        ratio = (h_un / h_par) if h_par > 0 else float("nan")
        delta_mda = (float(ledger.at[j, "mz"]) - float(ledger.at[i, "mz"])) * 1e3
        ion = {k: v for k, v in cnt.items() if v}
        parent_pid = ledger.at[i, "peak_id"]
        parent_ion = str(ledger.at[i, "ion_formula"]) if "ion_formula" in ledger.columns else f"{X} {ION_ONLY_PARENT_ADDUCT}"
        L.commit_assignment(
            ledger, ledger.at[j, "peak_id"], neutral_formula=X, adduct=ION_ONLY_ADDUCT,
            ion_formula=C.format_formula(ion) + "-", ion_score=0.0,
            ppm_error=best_ppm, pass_no=9, method=ION_ONLY_METHOD,
            confidence="Good (ion only)",
            commentary=(f"ion-only: radical anion {X}-. at +{delta_mda:.2f} mDa from its "
                        f"{ION_ONLY_PARENT_ADDUCT} parent {parent_ion} (peak {parent_pid}); "
                        f"{ratio:.2f}x the parent ({h_un:.3g} vs {h_par:.3g} cps); the composition "
                        f"is pinned by exact mass, the ionization process and the neutral are open"))
        if has_tier:
            ledger.at[j, "tier"] = "Candidate"
            if "tier_reason" in ledger.columns:
                ledger.at[j, "tier_reason"] = ("ion-only: composition pinned by exact mass; "
                                               "ionization process and neutral open")
        L.reset_flags(ledger, j)          # never below assignability, never a lead
        ledger.at[j, "ion_only_of"] = parent_pid
        out["ion_only_committed"] += 1
    if out["ion_only_skipped_unresolved"] and not out["ion_only_committed"] and not out["ion_only_candidates"]:
        log(f"[ion-only] skipped: the picker does not resolve peaks at the 13C/+H spacing "
            f"({ION_ONLY_GAP_DA * 1e3:.2f} mDa) near any of the {out['ion_only_parents']} "
            f"{ION_ONLY_PARENT_ADDUCT} parents ({out['ion_only_skipped_unresolved']} unresolved"
            + (f", {out['ion_only_skipped_gate']} gate too wide" if out["ion_only_skipped_gate"] else "")
            + ") -- no ion-only row committed")
    elif out["ion_only_skipped_gate"] and not out["ion_only_committed"] and not out["ion_only_candidates"]:
        log(f"[ion-only] skipped: the calibrated mass gate cannot separate the +H position from "
            f"the 13C line for any of the {out['ion_only_parents']} parents "
            f"({out['ion_only_skipped_gate']} gate too wide) -- no ion-only row committed")
    else:
        log(f"[ion-only] {out['ion_only_committed']} {ION_ONLY_ADDUCT} row(s) committed beside "
            f"{out['ion_only_parents']} {ION_ONLY_PARENT_ADDUCT} parents ({out['ion_only_candidates']} "
            f"had an unexplained peak in the gate; skipped {out['ion_only_skipped_unresolved']} "
            f"unresolved, {out['ion_only_skipped_gate']} gate too wide)")
    return out


def _norm_formula(f) -> str:
    """Canonicalise a neutral formula string (re-parse + re-format) so parent
    lookups compare like-for-like regardless of element ordering."""
    try:
        return C.format_formula(C.parse_formula(str(f)))
    except Exception:
        return ""


def _rejudge_skeleton_cap(ledger: pd.DataFrame, i, xf: str, note: str, profile) -> str:
    """The cluster re-read of a covalent row the NOx-skeleton tier cap made
    Candidate (relabel_nitrate_clusters): Assigned back only when the cap was its
    one demotion and the cluster reading X does not rely on the skeleton -- X
    passes the run's windows on its raw reading and no demote leg depends on the
    skeleton (plausibility.skeleton_reliance, as a filtered reading), the row was
    not capped through re-arbitration (the swap itself rested on the skeleton),
    no later demote flagged it (below_assignability / tentative_lead), it was not
    capped for standing on a skeleton-reliant row (a one hop), the rows that
    independently show X are not all capped themselves, and the run's profile is
    known. X is judged as the row's proposer read the covalent
    formula: a filtering proposer's X must pass the raw windows, a window-free
    proposer's answers to the demote legs only. Otherwise it stays Candidate, its
    reason still led by the cap mark. Returns the tier_reason to write."""
    from peaky.assignment import plausibility as P
    from peaky.assignment import satellites as SAT
    from peaky.assignment import tiers as T

    def _flag(col):
        v = ledger.at[i, col] if col in ledger.columns else None
        return bool(v) if isinstance(v, (bool, np.bool_)) else False

    method = str(ledger.at[i, "method"]) if "method" in ledger.columns else ""
    reason = str(ledger.at[i, "tier_reason"]) if isinstance(ledger.at[i, "tier_reason"], str) else ""
    # the rows that independently show X (what the re-read leans on): all capped?
    m0 = ledger["role"].astype(str) == L.ROLE_M0
    corr = ledger[m0 & (ledger["neutral_formula"].astype(str) == xf)
                  & ledger["adduct"].astype(str).isin(["[M-H]-", "[M+^NO3]-"])]
    corr_reasons = corr["tier_reason"].map(lambda v: v if isinstance(v, str) else "") if len(corr) else []
    why = None
    if profile is None or not getattr(profile, "nox_skeleton", False):
        why = "the run's skeleton profile is not known here"
    elif T._HOP_ANCHOR in reason or T._HOP_COMPLETION in reason:
        why = "it was capped for standing on a skeleton-reliant row, which the re-read does not change"
    elif len(corr) and all(rs.startswith(T.NOX_SKELETON_CAP_MARK) for rs in corr_reasons):
        why = f"the cluster parent {xf} is seen only on rows the cap holds Candidate"
    elif method.startswith(SAT.REARB_PREFIX):
        why = "re-arbitration chose the covalent reading only on its organonitrate-skeleton reading"
    elif _flag("below_assignability") or _flag("tentative_lead"):
        why = "a later check flagged the row below assignability"
    else:
        # X judged as the covalent row's proposer read it: a filtering proposer's X
        # must pass the raw windows; a window-free one's answers to the demotes only
        filtered = T.consults_context_filter(method)
        rel = P.skeleton_reliance(xf, profile, filtered=filtered, mass_degenerate=T._degeneracy(ledger.loc[i])[1])
        if rel is not None:
            why = f"the cluster parent {xf} {rel}"
        elif filtered and not X.filter_by_profile(xf, dataclasses.replace(profile, nox_skeleton=False))[0]:
            why = f"the cluster parent {xf} fails the context windows on its raw reading"
    if why is None:
        ledger.at[i, "tier"] = T.TIER_ASSIGNED
        return note + ("; Assigned: the cluster reading does not rest on the organonitrate-skeleton reading "
                       "that capped the covalent one")
    return f"{T.NOX_SKELETON_CAP_MARK}: Candidate as the covalent reading was ({why}); {note}"


def relabel_nitrate_clusters(ledger: pd.DataFrame, *, log=print, profile=None) -> dict:
    """¹⁵N-nitrate isobar arbitration. In a ¹⁵N-NO₃⁻ CIMS run of a NOx-oxidation
    experiment the chamber holds abundant *unlabelled* ¹⁴NO₃⁻; a highly-oxygenated
    analyte X clusters with it to give [X+¹⁴NO₃]⁻ -- which is the EXACT same ion
    (same composition, same mass) as the deprotonated covalent organonitrate [Y−H]⁻
    with Y = X + HNO₃ (e.g. [C10H14O3+¹⁴NO₃]⁻ == C10H15NO6 [M−H]⁻). The formula
    grid enumerates only the covalent reading (¹⁴NO₃ is deliberately NOT a scoring
    channel for the labelled profile, to avoid an uncontrolled exact-isobar
    competitor), so every ¹⁴NO₃ cluster is mislabeled as a covalent organonitrate.
    Mass alone cannot separate the two.

    Re-read [Y−H]⁻ (Y a covalent ¹⁴N-organonitrate: N≥1, O≥3, no ¹⁵N) as the cluster
    [X+NO₃]⁻ when the parent X = Y − HNO₃ is INDEPENDENTLY present -- assigned
    elsewhere as its own deprotonated [X−H]⁻ and/or as the ¹⁵N reagent cluster
    [X+¹⁵NO₃]⁻. Either channel is accepted (the lenient corroboration bar: [X−H]⁻
    proves X exists, [X+¹⁵NO₃]⁻ proves X clusters with nitrate; in a NOx run with a
    ~98% ¹⁵N reagent the chamber ¹⁴NO₃⁻ cluster then vastly outweighs the ¹⁵N one).
    Peaks whose parent is not independently seen keep the covalent organonitrate
    label -- this IS a NOx run and genuine organonitrates are real products.

    Tier is PRESERVED: the cluster reading rests on the SAME ion, mass and score as
    the covalent one (exact isobar) plus the extra parent corroboration, so whatever
    tier the covalent fit earned is exactly what the cluster reading deserves.

    Gated by the caller on the labelled-nitrate profile (label_isotope '^N'); it is
    only meaningful when ¹⁴NO₃ is off the scoring grid.

    One exception to the preserved tier: a covalent reading the NOx-skeleton tier
    cap made Candidate (tiers.NOX_SKELETON_CAP_MARK; `profile` = the run's) is
    judged again on its cluster reading (`_rejudge_skeleton_cap`): Assigned back
    only when the cap was its one demotion and X does not rely on the skeleton,
    else still Candidate, its reason still led by the cap mark."""
    if "neutral_formula" not in ledger.columns or "adduct" not in ledger.columns:
        return {"nitrate_cluster_relabeled": 0}
    # parents independently present, by channel (normalised neutral strings).
    def _present(adduct):
        rows = ledger.index[ledger["adduct"].astype(str) == adduct]
        out = set()
        for j in rows:
            nf = _norm_formula(ledger.at[j, "neutral_formula"])
            if nf and C.parse_formula(nf).get("C", 0) >= 1:
                out.add(nf)
        return out
    parent_mh = _present("[M-H]-")
    parent_clu15 = _present("[M+^NO3]-")
    corroborated = parent_mh | parent_clu15
    if not corroborated:
        return {"nitrate_cluster_relabeled": 0}

    has_conf = "confidence" in ledger.columns
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)
    n = 0
    for i in target:
        if str(ledger.at[i, "adduct"]) != "[M-H]-":
            continue
        cnt = C.parse_formula(str(ledger.at[i, "neutral_formula"] or ""))
        if cnt.get("^N", 0):                          # a real ¹⁵N covalent product, not a ¹⁴NO₃ cluster
            continue
        if cnt.get("C", 0) < 1 or cnt.get("N", 0) < 1 or cnt.get("O", 0) < 3:
            continue                                   # not an organonitrate-ester reading
        # parent X = Y − HNO₃ (drop one covalent nitrate ester: -H, -N, -3 O).
        x = {e: cnt.get(e, 0) for e in set(cnt)}
        x["H"] = x.get("H", 0) - 1
        x["N"] = x.get("N", 0) - 1
        x["O"] = x.get("O", 0) - 3
        if any(x.get(e, 0) < 0 for e in ("H", "N", "O")):
            continue
        x = {e: v for e, v in x.items() if v > 0}
        if not C.dbe_ok(x)[0] or not C.oxygen_ok(x)[0]:
            continue                                   # X not a valid closed-shell neutral
        xf = C.format_formula(x)
        if xf not in corroborated:
            continue                                   # parent not independently detected
        via = ("[M-H]- + [M+^NO3]-" if (xf in parent_mh and xf in parent_clu15)
               else "[M-H]-" if xf in parent_mh else "[M+^NO3]-")
        ion = C.format_formula({**x, "N": x.get("N", 0) + 1, "O": x.get("O", 0) + 3}) + "-"
        ledger.at[i, "neutral_formula"] = xf
        ledger.at[i, "adduct"] = "[M+NO3]-"
        if "ion_formula" in ledger.columns:
            ledger.at[i, "ion_formula"] = ion
        if "dbe" in ledger.columns:
            ledger.at[i, "dbe"] = C.dbe(x)
        if has_conf:
            ledger.at[i, "confidence"] = "Good (¹⁴NO₃ cluster re-read)"
        note = (f"re-read as [{xf}+NO₃]⁻ chamber-¹⁴NO₃ cluster: exact isobar of the "
                f"covalent organonitrate [M−H]⁻, and the cluster parent {xf} is "
                f"independently detected (via {via}); in a ¹⁵N-nitrate NOx run the "
                "free chamber ¹⁴NO₃⁻ cluster dominates, so this is the ¹⁴NO₃ adduct, "
                "not a covalent organonitrate (mass cannot distinguish them)")
        if "commentary" in ledger.columns:
            prev = str(ledger.at[i, "commentary"] or "")
            ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
        if "tier_reason" in ledger.columns:
            from peaky.assignment import tiers as T
            prev_reason = ledger.at[i, "tier_reason"]
            prev_reason = str(prev_reason) if isinstance(prev_reason, str) else ""
            if prev_reason.startswith(T.NOX_SKELETON_CAP_MARK) and "tier" in ledger.columns:
                note = _rejudge_skeleton_cap(ledger, i, xf, note, profile)
            ledger.at[i, "tier_reason"] = note
        n += 1
    log(f"[cleanup] re-read {n} covalent-organonitrate [M-H]- as chamber-¹⁴NO₃ clusters "
        f"(corroborated parent)")
    return {"nitrate_cluster_relabeled": n}


#: Elements whose presence takes a neutral out of the ionization-plausibility
#: test: S, P, the halogens and Si each open their own route to an anion (a
#: thiol or sulfonic acid, a phosphate, a halide-bearing acid, a silanol), so a
#: formula carrying any of them is never judged here.
_IONIZATION_EXEMPT_ELEMENTS = ("S", "P", "F", "Cl", "Br", "I", "Si")


def anion_implausible(formula) -> str | None:
    """Why `formula` cannot ionize on an anion channel that needs an acidic
    proton or an H-bond site to hold the anion ([M-H]- and every anion
    cluster), or None when it can. Heavy-isotope labels fold into their
    element ('^N' is N), so a labelled neutral is judged like its natural one.

    * 'hydrocarbon': C >= 1 and no O, N, S, P, halogen or Si at all.
    * 'N-only' (C14, definition D4): C >= 1, N >= 1, no S / P / halogen / Si,
      and O = 0, or O = 1 with DBE <= 1, or O = 2 with DBE <= 0. No carboxylic
      acid (two O and a C=O) and no phenol (an aromatic ring, DBE >= 4 with its
      O) fits such a formula. The O = 1, DBE 1 leg still admits an amide or a
      urea, and the O = 0 leg an aryl amine or an azole N-H, which can be acidic:
      a formula cannot tell those apart, and the rule reads them all as a mass
      coincidence (the census cost, docs/ASSIGNMENT_DETAIL.md §5.6c)."""
    cnt = C.fold_isotopes(C.parse_formula(str(formula or "")))
    if cnt.get("C", 0) < 1:
        return None
    if any(cnt.get(e, 0) for e in _IONIZATION_EXEMPT_ELEMENTS):
        return None
    n_n, n_o = cnt.get("N", 0), cnt.get("O", 0)
    if n_n == 0:
        return "hydrocarbon" if n_o == 0 else None
    dbe = C.dbe(cnt)
    if n_o == 0 or (n_o == 1 and dbe <= 1) or (n_o == 2 and dbe <= 0):
        return "N-only"
    return None


def demote_implausible_ionization(ledger: pd.DataFrame, *, log=print) -> dict:
    """Demote M0s whose ionization is chemically impossible for the assigned neutral.
    A PURE HYDROCARBON (no O/N/S/P/halogen/Si) has no acidic proton to lose and no
    H-bond donor / polar site to anchor an anion cluster, so it cannot ionize as
    [M-H]- or as a halide/carbonate/nitrate/sulfate/carboxylate cluster — regardless
    of how well the exact mass + isotope pattern fit (the pattern of a C/H ion just
    confirms the C count). Such an assignment is a mass coincidence (e.g. C7H10/C7H12
    [M-H]-, C2H2 [M+CO3]-): Assigned->Candidate + below_assignability. The same holds
    for an N-ONLY neutral (C14; `anion_implausible`): an amine, amino-alcohol or
    amino-ether with no room for a carboxylic acid or a phenol. A uniform mass shift
    keeps every inter-peak spacing, so a shifted spectrum rebuilds H-saturated N2
    formulas on both anion channels (C21H46N2 as [M-H]- and [M+^NO3]-) with the
    two-channel axes intact; only this chemistry rejects them. Electron attachment
    ([M]-./[M+O2]-) is exempt (the one route an electron-poor hydrocarbon has).
    Negative-mode anion channels only; positive adducts are left alone."""
    n = n_only = 0
    has_ba = "below_assignability" in ledger.columns
    target = (ledger.index[ledger["role"] == L.ROLE_M0]
              if "role" in ledger.columns else ledger.index)
    for i in target:
        formula = ledger.at[i, "neutral_formula"]
        why = anion_implausible(formula)
        if why is None:
            continue                                 # has a site an anion channel can use
        ad = str(ledger.at[i, "adduct"])
        if not ad.endswith("-") or ad in _EA_ADDUCTS:
            continue                                 # only FG-requiring anion channels
        if str(ledger.at[i, "tier"]) == "Assigned":
            ledger.at[i, "tier"] = "Candidate"
        if has_ba:
            ledger.at[i, "below_assignability"] = True
        if "commentary" in ledger.columns:
            if why == "hydrocarbon":
                note = (f"pure hydrocarbon via {ad}: no acidic proton / H-bond site to "
                        "ionize -- implausible (mass coincidence)")
            else:
                cnt = C.fold_isotopes(C.parse_formula(str(formula)))
                note = (f"N-only neutral via {ad} (O {cnt.get('O', 0)}, DBE {C.dbe(cnt):g}): no "
                        "carboxylic acid or phenol fits the formula -- implausible (mass coincidence)")
            prev = str(ledger.at[i, "commentary"] or "")
            ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
        n += 1
        n_only += why == "N-only"
    log(f"[cleanup] demoted {n} implausible-ionization M0 via an anion channel "
        f"({n - n_only} heteroatom-free, {n_only} N-only)")
    return {"ionization_demoted": n, "ionization_demoted_n_only": n_only}


def demote_speculative_residual(ledger: pd.DataFrame, cfg=None, *, log=print) -> dict:
    """Demote speculative residual-tail commits that reached Assigned on weak
    evidence (plausibility-audit rule-gaps). Targets ONLY method startswith
    'residual' (the pass-4 residual explainer / series gap-fill) — so pass-0/1/2
    grid analytes and known-species are untouched. Demote Assigned->Candidate
    when any of:
      * off-calibration: |z| > cal_z_accept (committed beyond the calibrated
        window) -- + below_assignability: the mass disagrees with the calibration;
      * uncorroborated multi-N: n_iso==0 AND N>=3 (a Br-doublet confirms the adduct
        Br, not the neutral's C/N backbone);
      * series gap-fill with no anchors ('0 supporting anchors' in the commentary);
      * sole minor-background channel (n_iso==0, adduct in minor_channels, and the
        neutral has no primary-channel partner);
    the last three + tentative_lead (C19(c)): unsupported, not contradicted."""
    if "method" not in ledger.columns or "tier" not in ledger.columns:
        return {"residual_demoted": 0}
    from peaky.assignment.passes import core as PC
    # the run's minor channels: less [M]-. where the run's own profile lists it (the
    # negative fluoranthene source; PC.minor_channels_of), the bare tuple elsewhere
    minor = set(PC.minor_channels_of(cfg) if getattr(cfg, "minor_channels", None)
                else ("[M+CO3]-", "[M+O2]-", "[M]-."))
    mu = getattr(cfg, "cal_mu", None)
    sigma = getattr(cfg, "cal_sigma", None) or 0.5
    zacc = getattr(cfg, "cal_z_accept", 2.0)
    tof_model = PC.tof_error_model(cfg) if cfg is not None else None
    carry = getattr(cfg, "axis_edge_carry", None)      # the batch axis model's edge carry
    has_mz = "mz" in ledger.columns
    has_ba = "below_assignability" in ledger.columns
    is_m0 = ledger["role"] == L.ROLE_M0 if "role" in ledger.columns else pd.Series(True, index=ledger.index)
    # neutrals with a primary-channel (non-minor) M0 assignment somewhere
    primary = set()
    if "adduct" in ledger.columns:
        prim = ledger[is_m0 & ~ledger["adduct"].astype(str).isin(minor)]
        primary = set(prim["neutral_formula"].astype(str))
    n = 0
    for i in ledger.index[is_m0 & (ledger["tier"] == "Assigned")]:
        if not str(ledger.at[i, "method"] or "").startswith("residual"):
            continue
        cnt = C.parse_formula(str(ledger.at[i, "neutral_formula"] or ""))
        ni = _iso_count(ledger.at[i, "isotopologues"]) if "isotopologues" in ledger.columns else 0
        ad = str(ledger.at[i, "adduct"]) if "adduct" in ledger.columns else ""
        ppm = ledger.at[i, "ppm_error"]
        # at the row's m/z: a row just outside the batch axis model's scope is judged at
        # the centre plus the model's edge (masscal.carried_centre)
        centre = MC.carried_centre(carry, mu, ledger.at[i, "mz"]) if carry and has_mz else mu
        # on a TOF-class run with the batch's error model, at the reading's own precision -- the sigma the gate
        # that committed it used (passes.reading_sigma): else a pass-4 row it accepted reads 'off-calibration' here
        sig_i = (PC.reading_sigma(cfg, sigma, ledger.at[i, "mz"] if has_mz else None, ledger,
                                  ledger.at[i, "peak_id"])
                 if tof_model is not None else sigma)
        z = abs((float(ppm) - centre) / sig_i) if (mu is not None and pd.notna(ppm)) else 0.0
        comm = str(ledger.at[i, "commentary"] or "")
        reason = None
        lead = None            # the lead's setter code (ledger.LEAD_SETTERS); None = hard
        if mu is not None and z > zacc:
            reason = f"off-calibration (z={z:.1f} > {zacc})"
        elif ni == 0 and cnt.get("N", 0) >= 3:
            reason, lead = f"N{cnt.get('N', 0)} with no isotope corroboration", "spec_n3"
        elif "0 supporting anchors" in comm:
            reason, lead = "series gap-fill with no supporting anchors", "spec_gapfill"
        elif ni == 0 and ad in minor and str(ledger.at[i, "neutral_formula"]) not in primary:
            reason, lead = f"sole minor channel ({ad}), no isotope or primary-channel support", "spec_minor"
        if reason is None:
            continue
        ledger.at[i, "tier"] = "Candidate"
        if lead:
            L.mark_lead(ledger, i, lead)
        elif has_ba:
            ledger.at[i, "below_assignability"] = True
        if "commentary" in ledger.columns:
            note = f"speculative residual fit -- {reason}; not Assigned-grade"
            prev = comm
            ledger.at[i, "commentary"] = (prev + "; " + note) if prev and prev != "nan" else note
        n += 1
    log(f"[cleanup] demoted {n} speculative-residual M0 (weak Assigned residual fits)")
    return {"residual_demoted": n}


# ---- reagent-precursor / brominated-background halocarbons -----------------
# A bromomethane reagent-precursor fragment (CH2Br2 -> CHBr2-, m/z 170.845) is
# MASS-DEGENERATE with an absurd bare-element + reagent-cluster reading (neutral
# "C" via [M+HBr+Br]-): the SAME ion at the SAME mass. Scoring ties exactly and
# the neutral-halogen complexity penalty then hands the win to the bare-element
# cluster, so the report names "neutral C". We catch these on the INVARIANT ION
# COMPOSITION (independent of which neutral the fitter guessed -> robust to
# ion-formula string ordering). The >=2 bromines are isotope-confirmable and the
# match is exact composition, so this is safe. Br-CIMS only.
#   (ion neutral-composition, true neutral, true adduct, label, role)
_REAGENT_HALOCARBONS = [
    ("CHBr2",    "CH2Br2",    "[M-H]-", "dibromomethane (Br-CIMS reagent precursor)", L.ROLE_REAGENT),
    ("CBr3",     "CHBr3",     "[M-H]-", "bromoform (Br-CIMS reagent precursor)",      L.ROLE_REAGENT),
    ("C2HBr2O2", "C2H2Br2O2", "[M-H]-", "dibromoacetic acid (brominated background)", L.ROLE_M0),
]


def _ion_comp(s):
    """Canonical element-count tuple of an ion formula (charge/radical stripped)."""
    try:
        return tuple(sorted(C.parse_formula(str(s).rstrip("+-.")).items()))
    except Exception:
        return None


def relabel_reagent_halocarbons(ledger: pd.DataFrame, *, reagent=None, log=print) -> dict:
    """Reclassify bromomethane reagent-precursor / brominated-background ions that
    the degenerate 'bare element + [M+HBr+Br]-' reading mislabels (see note above).
    Reagent precursors (CH2Br2/CHBr3) -> role=reagent, out of the analyte pool;
    a named brominated background (dibromoacetic acid) keeps M0 but gets its real
    neutral + a note. Matched on the invariant ion composition. Br-CIMS only -- gate
    on the REAGENT ELEMENT (cfg.reagent_element), not the context profile."""
    if "ion_formula" not in ledger.columns or reagent != "Br":
        return {"relabeled": 0}                    # bromide-reagent specific
    targets = {c: t for t in _REAGENT_HALOCARBONS
               for c in (_ion_comp(t[0]),) if c}
    comps = ledger["ion_formula"].map(_ion_comp)
    n = 0
    for i in ledger.index:
        t = targets.get(comps.at[i])
        if t is None or bool(ledger.at[i, "locked"]):
            continue
        _, neutral, adduct, label, role = t
        if role == L.ROLE_REAGENT:
            L.mark_reagent(ledger, ledger.at[i, "peak_id"], f"reagent precursor: {label}")
        else:                                      # named background: fix neutral+adduct so
            ledger.at[i, "neutral_formula"] = neutral   # (neutral, adduct) match the ion
            ledger.at[i, "adduct"] = adduct
            ledger.at[i, "commentary"] = label
        n += 1
    if n:
        log(f"[cleanup] reagent-halocarbon relabel: {n} ion(s) reclassified")
    return {"relabeled": n}


def run_cleanup(client, sample_id, ledger, profile, cfg, *, log=print) -> dict:
    """Orchestrate the cleanup steps (recovery first, so a recovered molecule
    isn't then mislabelled a cluster/artifact; satellite reclaim last)."""
    rec = recover_isotope_gated(client, sample_id, ledger, profile, cfg, log=log)
    # Br-CIMS only: the defect+1.998-twin heuristic reads ANY heavy-halogen
    # cluster region as "bromide" (under iodide it grabbed the I2NO2-/IBr.I-
    # neighborhood with a false bromide note), so gate on the reagent element.
    if getattr(cfg, "reagent_element", None) == "Br":
        clu = label_bromide_clusters(ledger, client, sample_id, log=log)
    else:
        clu = {"labelled": 0, "covalent_ties": 0}
    rhc = relabel_reagent_halocarbons(ledger, reagent=getattr(cfg, "reagent_element", None),
                                      log=log)
    art = flag_ringing_artifacts(ledger, log=log)
    sat = reclaim_satellites(ledger, cfg=cfg, log=log)
    tails = reclaim_envelope_tails(ledger, log=log)   # deep poly-halogen envelope (k>=2)
    # NB: demote_unconfirmed_fluorine is NOT called here -- it must run AFTER
    # tiers.apply_tiers (which recomputes tier and would re-promote the F-monster).
    # assign.run calls it post-tiering.
    return {"recovered": rec["recovered"], "halogen_twin_swaps": rec.get("halogen_twin_swaps", 0),
            "clusters": clu["labelled"],
            "cluster_covalent_ties": clu.get("covalent_ties", 0),
            "reagent_halocarbons": rhc["relabeled"],
            "artifacts": art["flagged"], "reclaimed_satellites": sat["reclaimed"],
            "envelope_tails": tails["tails"]}


# Which X the time trace can speak for. NH4+ binds a MULTIFUNCTIONAL oxygenate
# (>= 2 O on >= 5 C) as an adduct; a small or mono-oxygenated carbonyl binds it
# weakly, and the source makes its amide / imine X+NH3 from it, which then tracks
# the carbonyl by construction. MS2 on a 2026 chamber campaign (NH4+ composite and the Ur+
# side channel, 2026-10): X with >= 2 O were [M+NH4]+ adducts 117:4 and 35:8; X
# with <= 1 O were protonated amines/amides 18:16 and 22:16; the 15 tracked
# [M+NH4]+ readings MS2 refuted (C4H6O, C5H8O, C3H4O2, CH3NO ...) are all weak.
AMINE_WEAK_MAX_O = 1      # X with at most this many O is weak ...
AMINE_WEAK_MAX_C = 4      # ... and so is X with at most this many C


def nh4_weak_neutral(X) -> bool:
    """X whose [M+NH4]+ reading neither its time trace nor a default can settle
    against the protonated amide/amine X+NH3 (AMINE_WEAK_MAX_O / _MAX_C)."""
    cnt = C.parse_formula(str(X))
    return cnt.get("O", 0) <= AMINE_WEAK_MAX_O or cnt.get("C", 0) <= AMINE_WEAK_MAX_C


# ... but a TRACKING verdict settles a larger mono-oxygenate: the same MS2 set had the tracked weak X with
# >= 7 C right as [M+NH4]+ adducts 9:1 (C7H10O ... C13H22O; the one wrong a pure hydrocarbon, C12H20), against
# 10:13 for C <= 6. The tracking cap keeps C <= AMINE_WEAK_TRACKED_MAX_C and hydrocarbons only (user, 2026-10-28).
AMINE_WEAK_TRACKED_MAX_C = 6


#: what the amine gate's tracking-weak keep and the urea-adduct note end with: the doubt is the
#: split's (which neutral the ion is), so the tier stands
SPLIT_OPEN_NOTE = "the split stays open, the tier reads the ion"


def nh4_weak_tracked(X) -> bool:
    """A weak X (`nh4_weak_neutral`) whose tracking [M+NH4]+ trace still pins nothing: <= AMINE_WEAK_TRACKED_MAX_C
    C, or no O at all (a hydrocarbon has nothing to hold NH4+)."""
    cnt = C.parse_formula(str(X))
    return nh4_weak_neutral(X) and (cnt.get("C", 0) <= AMINE_WEAK_TRACKED_MAX_C or cnt.get("O", 0) == 0)


def prefer_amine_over_ammonium(ledger: pd.DataFrame, *, ts_peaks=None,
                               r_min: float = 0.6, r_reject: float = 0.2,
                               min_overlap: int = 12, protected=None,
                               nh4_main: bool = False, log=print) -> dict:
    """Uronium / positive urea-CIMS: a [M+NH4]+ adduct of a CHO neutral X is mass-
    AND isotope-identical to [M+H]+ of the amine X+NH3 (the SAME ion formula), so
    the accurate mass + isotope pattern CANNOT distinguish an ammonium adduct of X
    from a protonated amine X+NH3. The one discriminator is TIME: a true ammonium
    adduct of X must track X's own [M+H]+/urea parent trace, because it is the same
    molecule ionised two ways.

    POLICY -- per [M+NH4]+-mass neutral X, with a batch time series (2 h-binned
    log-correlation r of the [M+NH4]+ trace vs the best of X's [M+H]+ /
    [M+(CH4N2O)H]+ parent traces):

      * KEEP as [M+NH4]+ adduct when it TRACKS a shaped parent (r >= r_min,
        overlap >= min_overlap) -- confirmed same molecule. A WEAK X that
        tracking cannot settle (`nh4_weak_tracked`: a weak X with <= 6 C, or
        no O) is kept with a note, its tier untouched: its source-made amide
        tracks the carbonyl too, so tracking cannot tell the two apart -- the
        same ion either way, so the doubt is the split's.
      * a multifunctional X (>= 2 O on >= 5 C) that is not confirmed stays the
        [M+NH4]+ adduct (tier unchanged): NH4+ adducts of such oxygenates are the
        rule, in NH4+ CIMS and on the Ur+ side channel alike (see AMINE_WEAK_*).
        One exception: where [M+NH4]+ is a SIDE channel (`nh4_main` False, the
        uronium run), X's parent channels absent from the time series still
        refute the adduct (a real X would show its urea cluster) and X is
        re-read; on an NH4+ run (`nh4_main`, the profile's own adduct) many
        oxygenates show no other channel, so their absence says nothing.
      * OTHERWISE (a weak X) default to [M+H]+ of the protonated CHON (amine
        X+NH3): independent time trace (r <= r_reject), only weak tracking
        (r_reject<r<r_min), a flat unconfirmable parent, or a parent absent
        from the TS. The re-read keeps the tier the vote gave the ion (below).

    Overriding exceptions (keep [M+NH4]+):
      * X contains Si: ammonium adducts of siloxanes are real contaminant chemistry;
        the +NH3 re-read would fabricate an "aminosiloxane".
      * X is PROTECTED -- identity established by curation/cross-channel evidence
        independent of the NH4 channel (reflist-rescue / known-species / certified
        provenance; pass the neutral-formula set as `protected`). Holds e.g. NBBS.
      * the amine X+NH3 is valence-impossible (saturated X -> negative DBE): the
        ammonium reading is the only valid one, kept, unconfirmed.

    Without a time series (single-sample run) nothing can be confirmed, so every
    non-Si/protected [M+NH4]+ of a weak X defaults to the protonated CHON; a
    multifunctional X keeps its adduct reading.

    A re-read changes neutral_formula + adduct only: the ion/m-z/score/ppm are
    identical, so the row keeps the tier the vote gave the ion (the tier answers
    "is the ion right?"; tiers.REAGENT_N_OPEN_MARK). Which neutral the ion is --
    the amine default or the adduct -- is the split, which the evidence level
    keeps open (docs/EVIDENCE_LEVELS.md §6.5). Until 0.10 every re-read and every
    unconfirmed amine-impossible keep was capped at Candidate, which decided the
    tier per batch from a 2-h trace test and flipped one ion's tier from batch to
    batch. Nothing here caps a tier: a tracking weak X kept as [M+NH4]+
    (`nh4_weak_tracked`) carries a note that its split is open. Mutates in place;
    returns a summary."""
    keys = ["relabeled", "kept_covary", "kept_protected", "kept_si", "forced_nh4",
            "kept_covary_weak", "kept_default"]
    if not {"neutral_formula", "adduct"} <= set(ledger.columns):
        return {k: 0 for k in keys}
    protected = {str(p) for p in (protected or ())}
    is_m0 = (ledger["role"] == L.ROLE_M0) if "role" in ledger.columns \
        else pd.Series(True, index=ledger.index)

    verdict = _covariation_verdict(ledger, ts_peaks, r_min, r_reject, min_overlap)
    counts = {k: 0 for k in keys}

    def _reread(i, X, *, why):
        """DEFAULT reading for an unconfirmed [M+NH4]+ mass: read it as [M+H]+ of the
        protonated CHON (the amine X+NH3). Ammonium adducts are rare, so the CHON
        reading wins unless the adduct is confirmed by tracking. If the amine is
        valence-impossible the ammonium reading is the only valid one -- keep it,
        unconfirmed. Either way the ion and its tier stand: the doubt is the split's."""
        cnt = C.parse_formula(X)
        cnt["N"] = cnt.get("N", 0) + 1
        cnt["H"] = cnt.get("H", 0) + 3
        ok, _ = C.dbe_ok(cnt)
        if not ok:                                        # amine impossible -> keep NH4
            _note(ledger, i, f"[M+NH4]+ kept (amine valence-impossible), unconfirmed "
                  f"({why}); the split stays open, the tier reads the ion")
            counts["forced_nh4"] += 1
            return
        ledger.at[i, "neutral_formula"] = C.format_formula(cnt)
        ledger.at[i, "adduct"] = "[M+H]+"
        _note(ledger, i, f"read as protonated CHON (amine {C.format_formula(cnt)}): "
              f"[M+NH4]+ of {X} not confirmed ({why}); the same ion, so the tier stands "
              "and the split stays open")
        counts["relabeled"] += 1

    _WHY = {"reject": "independent time trace",
            "ambiguous": "only weak tracking",
            "presence-cap": "parent flat, adduct unconfirmable",
            "presence-reread": "parent channels absent from TS",
            "presence-keep": "no time series to confirm"}

    for i in ledger.index[is_m0 & (ledger["adduct"] == "[M+NH4]+")]:
        X = str(ledger.at[i, "neutral_formula"] or "")
        if not X or X == "nan":
            continue
        if C.parse_formula(X).get("Si"):                  # siloxane adduct -> keep
            counts["kept_si"] += 1
            continue
        if X in protected:                                # curated identity -> keep
            counts["kept_protected"] += 1
            continue
        v, r, ov = verdict(X)
        weak = nh4_weak_neutral(X)
        if v == "keep" and nh4_weak_tracked(X):           # tracks, but so would its source-made amide
            _note(ledger, i, f"[M+NH4]+ tracks parent (r={r:.2f}), but {X} is small or "
                  f"mono-oxygenated: its amide {X}+NH3 [M+H]+ tracks it too; {SPLIT_OPEN_NOTE}")
            counts["kept_covary_weak"] += 1
            continue
        if v == "keep":                                   # tracks a shaped parent -> real adduct
            _note(ledger, i, f"[M+NH4]+ confirmed: tracks parent (r={r:.2f})")
            counts["kept_covary"] += 1
            continue
        why = _WHY.get(v, "unconfirmed")
        if v in ("reject", "ambiguous"):
            why += f" (r={r:.2f})"
        if not weak and (nh4_main or v != "presence-reread"):   # multifunctional oxygenate: the adduct is the rule
            _note(ledger, i, f"[M+NH4]+ kept by default: {X} is a multifunctional oxygenate "
                  f"(>= {AMINE_WEAK_MAX_O + 1} O, >= {AMINE_WEAK_MAX_C + 1} C), unconfirmed ({why})")
            counts["kept_default"] += 1
            continue
        _reread(i, X, why=why)                            # DEFAULT for a weak X: protonated CHON, tier kept

    mode = "co-variation" if ts_peaks is not None else "presence"
    log(f"[uronium-amine] ({mode}) default->CHON: {counts['relabeled']} read as "
        f"protonated CHON (tier kept); {counts['kept_covary']} kept as [M+NH4]+ adduct "
        f"(tracks parent) + {counts['kept_covary_weak']} tracking but weak (noted, tier kept); "
        f"{counts['kept_default']} multifunctional oxygenates kept as [M+NH4]+ by default; "
        f"{counts['kept_protected']} protected + {counts['kept_si']} Si "
        f"kept; {counts['forced_nh4']} amine-impossible kept-NH4")
    return counts


def note_implausible_urea_adducts(ledger: pd.DataFrame, *, log=print) -> dict:
    """Positive urea-CIMS: an [M+(CH4N2O)H]+ reading of X is the same ion as
    [M+H]+ of X+urea, so the isotopes cannot separate them. Two kinds of X make
    the adduct the weaker reading -- a pure hydrocarbon (no heteroatom to hold
    the urea; relabel_reagent_n_adducts re-reads those unless the hydrocarbon
    has its own [M+H]+ row) and an X that already carries >= 2 N (a urea-like
    neutral, whose X+urea is a protonated N4 compound as often). MS2 on a 2026 chamber
    campaign's Ur+ composite: [C8H14+UrH]+ was C9H18N2O [M+H]+, [C2H6N2O+UrH]+ was
    C3H10N4O2 [M+H]+; the N1 amide adducts (C3H7NO, C5H9NO ...) were right.
    The doubt is which neutral the ion is -- the split -- not whether the ion is
    right (the tier answers that), so such rows keep their reading and their
    tier and carry a note (SPLIT_OPEN_NOTE); the evidence level keeps the split
    open. Until the merge of the ion-level tiers this capped them Candidate.
    Mutates in place."""
    out = {"noted": 0}
    if not {"neutral_formula", "adduct", "tier"} <= set(ledger.columns):
        return out
    is_m0 = (ledger["role"] == L.ROLE_M0) if "role" in ledger.columns \
        else pd.Series(True, index=ledger.index)
    for i in ledger.index[is_m0 & (ledger["adduct"] == "[M+(CH4N2O)H]+")]:
        X = str(ledger.at[i, "neutral_formula"] or "")
        if not X or X == "nan":
            continue
        cnt = C.parse_formula(X)
        hydrocarbon = set(cnt) <= {"C", "H"}
        n_rich = cnt.get("N", 0) >= 2
        if not (hydrocarbon or n_rich) or cnt.get("Si"):
            continue
        _note(ledger, i, f"urea adduct of {'a hydrocarbon' if hydrocarbon else 'an N-rich neutral'} "
              f"{X}: the same ion as protonated {X}+CH4N2O; {SPLIT_OPEN_NOTE}")
        out["noted"] += 1
    if out["noted"]:
        log(f"[urea-adduct] {out['noted']} urea adducts of hydrocarbon / N-rich neutrals noted (split open, tier kept)")
    return out


#: the notes the two batch-level re-reads write on a merged row (relabel_reagent_n_adducts,
#: prefer_amine_over_ammonium; the amine note before 0.10 read "..., Candidate: ..."):
#: what `reread_source` reads back
_REREAD_HC_RE = re.compile(r"re-read (\S+) (\[M\+[^\]]*\]\+) as \[M\+H\]\+ of (\S+?):")
_REREAD_AMINE_RE = re.compile(r"read as protonated CHON \(amine (\S+)\)(?:, Candidate)?: "
                              r"\[M\+NH4\]\+ of (\S+) not confirmed")


def reread_source(tier_reason) -> tuple[str, str] | None:
    """The (neutral, adduct) reading a batch-level re-read replaced, read back
    from the note it wrote on the row's tier_reason; None when the row carries
    no such note. The re-read row is the same ion as that reading: the
    evidence level of its pooled pair is the ion's (evidence.stamp_merged)."""
    t = "" if _is_na(tier_reason) else str(tier_reason)
    m = _REREAD_AMINE_RE.search(t)
    if m:
        return m.group(2), "[M+NH4]+"
    m = _REREAD_HC_RE.search(t)
    if m:
        return m.group(1), m.group(2)
    return None


def _is_na(v) -> bool:
    """Scalar NA test that is safe on the ledger's mixed object cells (pd.NA
    raises on truth-testing, so `cell or ""` is not an option)."""
    return v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))


def _append_commentary(ledger, i, msg):
    """Append `msg` to the row's commentary ('; '-joined); NA-safe."""
    prev = ledger.at[i, "commentary"]
    prev = "" if _is_na(prev) else str(prev)
    if prev in ("nan", "<NA>", "None"):
        prev = ""
    ledger.at[i, "commentary"] = f"{prev}; {msg}" if prev else str(msg)


def _note(ledger, i, msg):
    """Append `msg` to the row's tier_reason (' | '-joined); NA-safe -- the
    ledger default is pd.NA."""
    if "tier_reason" not in ledger.columns:
        return
    prev = ledger.at[i, "tier_reason"]
    prev = "" if _is_na(prev) else str(prev)
    if prev in ("nan", "<NA>", "None"):
        prev = ""
    ledger.at[i, "tier_reason"] = f"{prev} | {msg}" if prev else str(msg)


def _covariation_verdict(ledger, ts_peaks, r_min, r_reject, min_overlap, parents=("[M+H]+", "[M+(CH4N2O)H]+")):
    """Return verdict(neutral) -> (tag, r, overlap). The tag drives the gate
    (``parents`` = X's parent channels: [M+H]+ and the urea cluster as built; the
    level layer's PAm gate passes [M+H]+ and the propylaminium cluster):

      'keep'            r >= r_min against a SHAPED parent -> real adduct.
      'reject'          r <= r_reject against a shaped parent -> re-read to amine.
      'ambiguous'       r between the thresholds -> weak tracking, unconfirmed.
      'presence-keep'   no shaped parent overlaps testably, but X IS assigned as
                        [M+H]+/urea in the ledger (the no-TS path).
      'presence-cap'    same, on the TS path (a present-but-flat parent cannot
                        confirm the adduct).
      'presence-reread' no shaped parent AND X is absent as [M+H]+/urea -> the
                        parent channels are missing, which refutes the ammonium
                        reading (a real X would protonate / form the dominant urea
                        adduct); re-read to the amine.

    Only 'keep' keeps the [M+NH4]+ reading in `prefer_amine_over_ammonium`; every
    other tag re-reads it (the tier stands either way).

    A parent is a valid correlation target only if it is SHAPED (cv >= FLAT_CV): a
    flat parent (steady background) has no time structure to track, and two flat
    traces correlate at noise level, so flat parents route to the presence branch
    instead of producing a spurious reject. Without a time series the gate degrades
    to the binary presence test ('presence-keep' / 'presence-reread')."""
    corrob = set(ledger.loc[ledger["adduct"].isin(list(parents)),
                            "neutral_formula"].dropna().astype(str))
    if ts_peaks is None:
        return lambda X: (("presence-keep" if X in corrob else "presence-reread"),
                          float("nan"), 0)

    import numpy as np
    from peaky.batch import cluster as CL
    mat, tbins = _binned_matrix(ts_peaks)
    bm = tbins.sort_values(); arr = bm.to_numpy(); idx = bm.index.to_numpy()

    def _logtrace(neutral, adduct):
        try:
            mz = C.ion_mz(neutral, adduct)
        except Exception:
            return None
        i = np.searchsorted(arr, mz); best = None
        for j in (i - 1, i):
            if 0 <= j < len(arr):
                ppm = abs(arr[j] - mz) / mz * 1e6
                if ppm <= 8 and (best is None or ppm < best[1]):
                    best = (idx[j], ppm)
        if best is None:
            return None
        col = mat[best[0]].to_numpy(float).copy()
        col[~(col > 0)] = np.nan                          # undetected bins -> NaN
        return np.log10(col)

    def _shaped(logtrace):                                # cv over detected bins
        lin = 10.0 ** logtrace[np.isfinite(logtrace)]
        m = float(lin.mean()) if len(lin) else 0.0
        return m > 0 and float(lin.std()) / m >= CL.FLAT_CV

    def verdict(X):
        nh4 = _logtrace(X, "[M+NH4]+")
        best_r, best_ov = float("nan"), 0
        shaped_parent = False           # did any testable parent carry real shape?
        if nh4 is not None:
            for ref in parents:
                t = _logtrace(X, ref)
                if t is None:
                    continue
                ok = np.isfinite(nh4) & np.isfinite(t)
                if int(ok.sum()) < min_overlap:
                    continue                              # sparse parent: cannot correlate
                shaped_parent = shaped_parent or _shaped(t[ok])
                rr = float(np.corrcoef(nh4[ok], t[ok])[0, 1])
                if not np.isfinite(best_r) or rr > best_r:
                    best_r, best_ov = rr, int(ok.sum())
        if np.isfinite(best_r):
            if best_r >= r_min:                           # co-varies -> real adduct
                return ("keep", best_r, best_ov)          # (high r itself proves shape)
            if best_r <= r_reject and shaped_parent:      # a shaped parent it fails to track
                return ("reject", best_r, best_ov)        # -> independent -> amine
            if best_r > r_reject:                         # weak-but-positive tracking
                return ("ambiguous", best_r, best_ov)
            # low r but every testable parent is FLAT: correlation is noise, not a
            # verdict -> fall through to presence.
        # no shaped parent gave a verdict -> presence decides. Present (even if
        # flat) keeps the ammonium reading but capped; absent refutes it -> re-read.
        return (("presence-cap" if X in corrob else "presence-reread"), best_r, best_ov)
    return verdict


def _binned_matrix(ts_peaks, *, bin_hours: float = 2.0):
    """Time-bin a batch peak table into a (time-bin x m/z-bin) median-intensity
    matrix. Denoises the per-sample trace and aligns irregular acquisition onto a
    fixed grid so the [M+NH4]+/parent log-correlation is stable. Falls back to the
    raw per-sample matrix when the table has no `datetime_utc`."""
    import numpy as np
    from peaky.batch import timeseries as TS
    mat, bin_mz = TS.build_matrix(ts_peaks)
    if "datetime_utc" not in getattr(ts_peaks, "columns", ()):
        return mat, bin_mz
    tmap = (ts_peaks[["sample_item_id", "datetime_utc"]].drop_duplicates()
            .set_index("sample_item_id")["datetime_utc"])
    dt = pd.to_datetime(tmap.reindex(mat.index))
    if dt.isna().all():
        return mat, bin_mz
    step = np.timedelta64(int(bin_hours * 3600), "s")
    binkey = dt.values.astype("datetime64[s]").astype("int64") // step.astype("int64")
    binned = mat.groupby(binkey).median()
    return binned, bin_mz
