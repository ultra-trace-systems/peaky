"""Plume-solvent clusters read from the physics of association (a non-analyte batch rule; the
association model).

For a bimolecular association at a fixed reaction time the cluster's height in each spectrum
is h_cl = k * h_P * h_S: the parent ion's height times the solvent ion's. `episode_evidence.
read_solvent_clusters` relabels a merged row that sits at parent + solvent and decides its tier
on a within-episode pair test (the cluster's r on parent x solvent must beat r on the solvent
alone by 0.2, with a parent CV >= 0.3 over the episode). Those two clauses cannot be met by a
flat parent -- and the parents of a field batch are flat (CV 0.07-0.15): parent x solvent is
then the solvent's own profile and the gain is zero by construction, whatever the line is.
This module tests the SAME model over the whole batch instead, with clauses a flat parent can
pass or fail:

RULE (batch stamp, Orbitrap class; the plume solvents of `solvent_clusters.episode_solvents`):
  * the solvent's ion series h_S: its brightest form among the profile's channels (the
    proton-bound urea cluster of NMP, 160.108, on a uronium batch);
  * for every Assigned merged parent P on [M+H]+ / [M+NH4]+ with a stamped series, the line at
    m_P + M(solvent) -- whatever the stamp calls it: an unknown trace, or a merged row (a
    cluster reading or a covalent one) -- detected in >= MIN_DET spectra holding P and S;
  * k = median of h_cl / (h_P h_S) over the detections; the prediction is k h_P h_S;
  * PRESENT WHERE IT MUST BE: over the spectra where the prediction is >= HI_X (3) x the
    spectrum's noise edge (at least MIN_HI of them) the line is detected in >= SENS_MIN (0.8);
  * ABSENT WHERE IT CANNOT BE: over the spectra where the prediction is < edge / LO_X (3) while
    the PARENT is at or above its median (at least MIN_LO = 50 of them: the batch must hold
    spectra with the parent and without the plume) the line is detected in <= FPR_MAX (2 %).
    An ion that merely sits at the mass is present everywhere: it has no such spectra (its k
    makes every prediction high) or is seen in them. The parent clause keeps the solvent, not
    the parent, as the cause: where the parent itself switches off (zero-air blocks) every ion
    of the sampled air is absent with it;
  * k IS AN ASSOCIATION EFFICIENCY: a cluster is a fraction of its parent's ions, so
    k x (the solvent ion's 95th-percentile height) <= K_FRAC_MAX (0.5); and within one batch
    (one reaction time, one solvent) the k of real clusters agree within a decade or so: k must
    lie within BAND_X (10x) of the median k of the lines passing the clauses above, and at least
    BAND_MIN_N (2) lines must pass for the batch to have a band at all -- a lone line is not
    supported. (Measured on two uronium field batches: clusters 1e-8 .. 3e-7 per count,
    coincident ions >= 1.8e-5.)
A line that passes is SUPPORTED. What follows:
  * an UNKNOWN trace becomes a NEW merged row (Candidate, tier_reason says why, no evidence
    level: a batch-born row has no pooled per-file pair);
  * an EXISTING merged row keeps its reading and its TIER; it receives the evidence record in
    the new column `solvent_evidence` (and the table says what its tier would be if tiers were
    allowed to follow: `tier_if_followed`). This module never writes a tier of an existing row.
DECOYS: the cluster position moved by nonanalyte.DECOY_DA_WIDE (relation-clean offsets), the whole
test re-run (the batch's k band from the true run); a batch whose decoy record fails
nonanalyte.gate_record (95 % false-share bound > 5 %) on its true hits adds nothing and its
evidence records say so (`rule off in this batch`); since the rule's revision a failed decoy-SOLVENT null
also stops row creation, and the rule then writes evidence only (no tier, no row).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.batch import colcodes as CC

__version__ = "0.3.1"  # whole-column text reads as shared objects (colcodes.object_array)

MIN_DET = 4               # detections needed to measure k
HI_X = 3.0                # the prediction stands above the noise: >= 3x the spectrum's edge
LO_X = 3.0                # the prediction is below the noise: < edge / 3
MIN_HI = 5                # spectra predicted high needed to read the sensitivity: 5 of 5 seen bounds it at
                          # >= 0.55 (95 %, Clopper-Pearson); the first version's 3 of 3 bounded it at 0.37
DECOY_SOLVENTS_MAX = 12   # other bright (plume-like first) Assigned species tried as the "solvent"
PLUME_LIFT = 5.0          # plume-like: the 95th percentile of the ion's height >= 5x its median
MIN_LO = 50
SENS_MIN = 0.8
FPR_MAX = 0.02
K_FRAC_MAX = 0.5          # k x q95(h_S): the cluster is at most half its parent at the solvent's brightest
BAND_X = 10.0             # the batch's own k band: within 10x of the median k of the passing lines
BAND_MIN_N = 2            # lines needed to form the batch's band (a lone line supports nothing)
POS_SIGMA = 3.0
MIN_SPECTRA = 30          # a parent / solvent series needs this many spectra
ADDUCTS = {"[M+H]+": "[M+({s})H]+", "[M+NH4]+": "[M+({s})NH4]+"}
EVIDENCE_TYPE = "solvent association (h_cl = k h_P h_S)"
COLS = ["record_id", "neutral_formula", "parent_adduct", "adduct", "mz", "solvent", "solvent_ion_mz", "k", "n_det",
        "n_hi", "sens", "sens_lb95", "n_lo", "fpr", "k_frac", "k_band_lo", "k_band_hi", "line", "row_neutral",
        "row_adduct", "row_tier", "testable", "supported", "accepted", "status", "tier_if_followed", "evidence"]


def association(hc: np.ndarray, hP: np.ndarray, hS: np.ndarray, edge: np.ndarray) -> dict | None:
    """The association-model numbers of one line: k, n_det, n_hi, sens, n_lo, fpr (None with fewer
    than MIN_DET detections in the spectra holding parent and solvent)."""
    ok = np.isfinite(hP) & np.isfinite(hS) & (hP > 0) & (hS > 0)
    det = np.isfinite(hc) & ok
    if int(det.sum()) < MIN_DET:
        return None
    k = float(np.median(hc[det] / (hP[det] * hS[det])))
    pred = np.where(ok, k * hP * hS, np.nan)
    e = np.nan_to_num(edge, nan=np.inf)
    hi = ok & (pred >= HI_X * e)
    # ... with the PARENT at or above its median: the solvent's absence, not the parent's, must explain
    # the line's absence (in a batch where the parent itself switches on and off -- zero-air blocks --
    # any ion of the sampled air is "absent where the product is low")
    lo = ok & (pred < np.asarray(edge, dtype=float) / LO_X) & (hP >= np.median(hP[ok]))
    n_hi, n_lo = int(hi.sum()), int(lo.sum())
    sens = float(det[hi].mean()) if n_hi >= MIN_HI else np.nan
    lb = np.nan
    if n_hi >= MIN_HI:
        from scipy.stats import beta as _beta
        x = int(det[hi].sum())
        lb = float(_beta.ppf(0.05, x, n_hi - x + 1)) if x > 0 else 0.0     # one-sided 95 % lower bound
    return {"k": k, "n_det": int(det.sum()), "n_hi": n_hi, "sens": sens, "sens_lb95": lb, "n_lo": n_lo,
            "fpr": float(det[lo].mean()) if n_lo >= MIN_LO else np.nan,
            "testable": bool(n_hi >= MIN_HI and n_lo >= MIN_LO)}


def clauses(a: dict, hs_q95: float) -> bool:
    """Present where it must be, absent where it cannot be, k a fraction of the parent."""
    return bool(np.isfinite(a["sens"]) and a["sens"] >= SENS_MIN and np.isfinite(a["fpr"]) and a["fpr"] <= FPR_MAX
                and a["k"] * hs_q95 <= K_FRAC_MAX)


def candidates(merged, ts, spec, hours, curve=None, tol=None, *, sigma_ppm, shifts=(0.0,), edge=None,
               decoy_solvents: bool = False, info: dict | None = None) -> dict:
    """{shift: [one dict per (parent, solvent) line with >= MIN_DET detections]} (no band, no gate).
    With `decoy_solvents` the "solvent" is, in turn, each of up to DECOY_SOLVENTS_MAX other bright
    Assigned species of the batch (plume-like ones first: q95 >= PLUME_LIFT x median), with its own
    neutral mass and its own series -- the association model's null: how often does an ion at parent + (some other
    molecule) pass the same clauses."""
    from peaky.assignment import solvent_clusters as SC
    from peaky.batch import ratiotest as RT
    from peaky.chem import chemistry as C
    n_spec = len(hours)
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    h_all = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    o = np.argsort(mz, kind="mergesort")
    ms, hs_, ss = mz[o], h_all[o], spec[o]
    if edge is None:
        edge = RT.edges(spec, h_all, n_spec)
    role = CC.object_array(ts["role"])
    nf = CC.object_array(ts["neutral_formula"])
    ad = CC.object_array(ts["adduct"])
    tier = CC.object_array(ts["tier"])

    def at(m):
        w = POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * m
        a, b = np.searchsorted(ms, [m - w, m + w])
        idx = np.arange(a, b)
        h = np.full(n_spec, np.nan)
        if len(idx):
            s, hh = ss[idx], hs_[idx]
            k = np.lexsort((hh, s))
            idx, s = idx[k], s[k]
            last = np.r_[s[1:] != s[:-1], True]
            h[s[last]] = hs_[idx[last]]
            return h, o[idx[last]]
        return h, o[idx]

    m0 = (role == "M0") & pd.notna(nf) & (tier == "Assigned")
    out = {sh: [] for sh in shifts}
    sel = np.flatnonzero(m0 & np.isin(ad, list(ADDUCTS)))
    if not len(sel):
        return out
    grp = pd.DataFrame({"n": nf[sel], "a": ad[sel], "i": sel}).groupby(["n", "a"])["i"].apply(np.array)
    real = {sv.formula for sv in SC.episode_solvents()}
    solvents = []                                    # (formula, neutral mass, ion series, ion m/z)
    if not decoy_solvents:
        for solv in SC.episode_solvents():
            forms = []
            for a in ("[M+H]+", "[M+(CH4N2O)H]+", "[M+NH4]+"):
                try:
                    forms.append(C.ion_mz(solv.formula, a))
                except Exception:  # noqa: BLE001
                    continue
            best, hS, mS = -1.0, None, None
            for m_ in forms:
                h_, _ = at(m_)
                v = float(np.nansum(h_))
                if v > best and np.isfinite(h_).sum() >= MIN_SPECTRA:
                    best, hS, mS = v, h_, m_
            if hS is not None:
                solvents.append((solv.formula, C.neutral_mass(solv.formula), hS, mS))
    else:
        m0a = (role == "M0") & pd.notna(nf) & (tier == "Assigned")
        pool = []
        for (n, a), rows in pd.DataFrame({"n": nf[m0a], "a": ad[m0a], "i": np.flatnonzero(m0a)}).groupby(
                ["n", "a"])["i"].apply(np.array).items():
            if n in real or len(rows) < MIN_SPECTRA:
                continue
            hD = np.full(n_spec, np.nan)
            hD[spec[rows]] = h_all[rows]
            q95, q50 = np.nanquantile(hD, 0.95), np.nanmedian(hD)
            try:
                mD = C.neutral_mass(n)
            except Exception:  # noqa: BLE001
                continue
            pool.append((bool(q95 >= PLUME_LIFT * q50), float(q95), n, mD, hD, float(np.median(mz[rows]))))
        seen, pick = set(), []
        for plume, q95, n, mD, hD, mi in sorted(pool, key=lambda t: (not t[0], -t[1])):
            if n in seen:
                continue                             # one channel per species: its brightest
            seen.add(n)
            pick.append((plume, n, mD, hD, mi))
            if len(pick) >= DECOY_SOLVENTS_MAX:
                break
        solvents = [(n, mD, hD, mi) for _pl, n, mD, hD, mi in pick]
        if info is not None:
            info["decoy_solvents"] = [n for _pl, n, _m, _h, _i in pick]
            info["decoy_solvents_plume_like"] = int(sum(1 for t in pick if t[0]))
    for sform, msolv, hS, mS in solvents:
        q95 = float(np.nanquantile(hS, 0.95))
        for (n, a), rows in grp.items():
            if n == sform or len(rows) < MIN_SPECTRA:
                continue
            hP = np.full(n_spec, np.nan)
            hP[spec[rows]] = h_all[rows]
            mP = float(np.median(mz[rows]))
            lab = ADDUCTS[a].format(s=sform)
            for sh in shifts:
                mcl = mP + msolv + sh
                hc, rows_c = at(mcl)
                A = association(hc, hP, hS, edge)
                if A is None:
                    continue
                # what the stamp calls the line: an unknown trace, or a merged row's reading
                rr = role[rows_c]
                stamped = pd.notna(rr)
                line, rn, ra, rt = "unknown trace", None, None, None
                if stamped.mean() >= 0.5:
                    j = rows_c[stamped]
                    rn = pd.Series(nf[j]).mode().iloc[0] if pd.notna(nf[j]).any() else None
                    ra = pd.Series(ad[j]).mode().iloc[0] if pd.notna(ad[j]).any() else None
                    rt = pd.Series(tier[j]).mode().iloc[0] if pd.notna(tier[j]).any() else None
                    kind = pd.Series(rr[stamped]).mode().iloc[0]
                    line = ("merged row (this cluster)" if (rn == n and ra == lab) else
                            "merged row (another reading)" if kind == "M0" and rn is not None else f"stamped {kind}")
                wcl = POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * mcl
                out[sh].append(dict(record_id=f"solvent_association:{mcl - wcl:.6f}-{mcl + wcl:.6f}:1",
                                    neutral_formula=n, parent_adduct=a, adduct=lab, mz=mcl, solvent=sform,
                                    solvent_ion_mz=mS, k_frac=A["k"] * q95, line=line, row_neutral=rn, row_adduct=ra,
                                    row_tier=rt, _clauses=clauses(A, q95), **A))
    return out


def _band(props: list[dict]):
    """The batch's own k band: within BAND_X of the (geometric) median k of the lines that pass the
    clauses. None with fewer than BAND_MIN_N such lines: one line is no band."""
    ks = [p["k"] for p in props if p["_clauses"]]
    if len(ks) < BAND_MIN_N:
        return None
    med = float(np.exp(np.median(np.log(ks))))
    return med / BAND_X, med * BAND_X


def _supported(p: dict, band) -> bool:
    """The clauses hold AND k lies in the batch's own band. A batch without a band (fewer than
    BAND_MIN_N lines pass the clauses) supports nothing: a lone line's k cannot be cross-checked."""
    return bool(p["_clauses"] and band is not None and band[0] <= p["k"] <= band[1])


def measure(merged, ts, spec, hours, curve=None, tol=None, *, sigma_ppm, decoys=True, shifts=None):
    """(table of every line tested, the gate record).

    `supported` = the clauses hold and k lies in the batch's band. `accepted` (the rule may CREATE a
    row) needs two nulls to hold in this batch:
      * shifted positions (nonanalyte.gate_record on DECOY_DA_WIDE offsets). This null alone is too
        easy: parent + solvent is a real formula difference and is occupied 20-30 times more often
        than a position moved by 5-60 mDa;
      * decoy solvents (`solvent_null`): the same test with other bright Assigned species as the
        "solvent" at parent + their own mass. D passes among n_d tested lines bound the chance rate
        per tested line at poisson_ub(D) / n_d; times the lines tested with the real solvent that is
        the expected number of false supported lines; over the supported lines, the false share.
        Above FALSE_SHARE_MAX (or with no decoy solvent to try) the rule creates NO row in the batch
        and writes evidence only."""
    from peaky.batch import nonanalyte as NA
    shifts = NA.clean_offsets(NA.DECOY_DA_WIDE) if shifts is None else shifts
    allp = candidates(merged, ts, spec, hours, sigma_ppm=sigma_ppm, shifts=(0.0,) + (tuple(shifts) if decoys else ()))
    band = _band(allp[0.0])
    true = allp[0.0]
    for p in true:
        p["supported"] = _supported(p, band)
        p["k_band_lo"], p["k_band_hi"] = band if band else (None, None)
    n_true = sum(1 for p in true if p["supported"])
    dh = [sum(1 for p in allp[d] if _supported(p, band)) for d in shifts] if decoys else []
    g = NA.gate_record(dh, n_true)
    g["k_band"] = list(band) if band else None
    g["lines_tested"] = len(true)
    # the decoy-solvent null
    null = {"measured": False}
    if decoys:
        info: dict = {}
        dp = candidates(merged, ts, spec, hours, sigma_ppm=sigma_ppm, decoy_solvents=True, info=info)[0.0]
        n_d = len(dp)
        D = sum(1 for p in dp if _supported(p, band))
        null = {"measured": n_d > 0, "decoy_solvents": info.get("decoy_solvents", []),
                "plume_like": info.get("decoy_solvents_plume_like", 0), "lines_tested": n_d, "passes": D}
        if n_d and n_true:
            rate_ub = NA.poisson_ub(D) / n_d
            null.update(rate=D / n_d, rate_ub95=rate_ub, expected_false=D / n_d * len(true),
                        expected_false_ub95=rate_ub * len(true), false_share=D / n_d * len(true) / n_true,
                        false_share_ub95=rate_ub * len(true) / n_true)
    g["solvent_null"] = null
    fs = null.get("false_share_ub95")
    creates = bool(n_true and not g["off"] and (not decoys or (fs is not None and fs <= NA.FALSE_SHARE_MAX)))
    g["creates_rows"] = creates
    g["verdict_rows"] = ("rows may be created" if creates else "no true hits" if not n_true else
                         "evidence only: the decoy-solvent null does not hold 5 %" if not g["off"]
                         else "evidence only: shifted-position decoys")
    fs_txt = (f"false share by decoy solvents about {null['false_share']:.0%} (95 % bound {fs:.0%})"
              if fs is not None else "false share not measured (no decoy solvent)")
    for p in true:
        p["accepted"] = bool(p["supported"] and creates)
        p["status"] = ("supported" if p["supported"] else
                       f"not testable (fewer than {MIN_HI} spectra predicted high or {MIN_LO} predicted low)"
                       if not p["testable"] else
                       f"clauses hold, but the batch has no k band (fewer than {BAND_MIN_N} such lines)"
                       if (p["_clauses"] and band is None)
                       else "clauses hold, k outside the batch's band" if p["_clauses"] else "refuted")
        cl = p["line"] == "merged row (this cluster)"
        other = p["line"] == "merged row (another reading)"
        # what a tier-following rule would do (REPORTED ONLY -- no tier is written here)
        p["tier_if_followed"] = (("parent's tier (Assigned)" if p["supported"] else "Candidate (co-occurs only)") if cl
                                 else "re-read as this cluster, parent's tier (Assigned)" if (other and p["supported"])
                                 else None)
        p["evidence"] = (
            f"{EVIDENCE_TYPE}: {p['neutral_formula']} {p['parent_adduct']} + {p['solvent']}; "
            f"k {p['k']:.3g} per count (k x q95 solvent {p['k_frac']:.2g}); "
            f"present in {p['sens']:.0%} of {p['n_hi']} spectra predicted >= {HI_X:g}x the edge "
            f"(>= {p['sens_lb95']:.0%} at 95 %), in {p['fpr']:.1%} of {p['n_lo']} predicted < edge/{LO_X:g}; "
            f"{p['n_det']} detections; {p['status']}"
            + (f"; rule in this batch: {n_true} supported of {len(true)} lines tested, {fs_txt}"
               if p["supported"] else ""))
    tab = pd.DataFrame([{k: v for k, v in p.items() if k in COLS} for p in true], columns=COLS)
    return tab, g


def new_rows(merged: pd.DataFrame, tab: pd.DataFrame) -> pd.DataFrame:
    """merged + one Candidate row per accepted cluster on an UNKNOWN trace (no level; tier_reason
    says why). Existing rows are not touched."""
    if not len(tab) or not tab.accepted.any():
        return merged
    a = tab[tab.accepted & (tab.line == "unknown trace")].drop_duplicates(["neutral_formula", "adduct"])
    have = set(zip(merged["neutral_formula"], merged["adduct"]))
    a = a[[(n, d) not in have for n, d in zip(a.neutral_formula, a.adduct)]]
    if not len(a):
        return merged
    add = pd.DataFrame({"mz": a.mz.to_numpy(), "neutral_formula": a.neutral_formula.to_numpy(),
                        "adduct": a.adduct.to_numpy(), "tier": "Candidate",
                        "tier_reason": [f"r3 solvent cluster: {e}" for e in a.evidence],
                        "solvent_cluster_of": a.neutral_formula.to_numpy(), "admitted_by": "r3:solvent_cluster",
                        "evidence_record_id": a.record_id.to_numpy(), "solvent_evidence": a.evidence.to_numpy()})
    from peaky.batch.pool15n import append_rows
    return append_rows(merged, add)


def annotate(merged: pd.DataFrame, tab: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(merged with the evidence record on the EXISTING rows that carry THIS cluster reading and
    whose test gave an answer, how many). A record is written only where the test was run on the
    row's own reading and came out supported or refuted: never on a row under another reading
    (those lines stay in the table), never on an untestable line. Only the column
    `solvent_evidence` is written: reading and tier stay as they are."""
    if not len(tab):
        return merged, 0
    ex = tab[(tab.line == "merged row (this cluster)") & tab.row_neutral.notna()
             & (tab.supported.astype(bool) | (tab.status == "refuted"))]
    if not len(ex):
        return merged, 0
    ev = {(r.row_neutral, r.row_adduct): r.evidence for r in ex.itertuples()}
    out = merged.copy()
    cur = (CC.object_array(out["solvent_evidence"]).copy() if "solvent_evidence" in out.columns
           else np.full(len(out), None, object))
    n = 0
    for i, key in enumerate(zip(out["neutral_formula"], out["adduct"])):
        if key in ev:
            cur[i] = ev[key]
            n += 1
    out["solvent_evidence"] = cur
    return out, n
