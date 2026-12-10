"""The peak budget on the STAMPED batch time series, and the batch's unassigned traces
(the non-analyte tables).

WHY THE STAMP. Unassigned was counted on the per-file ledgers, which are pre-merge and
cover about 25 spectra of a 2,000-spectrum batch. What a reader sees is the stamped batch
series: every peak of every spectrum carries the merged ledger's identity or none. So the
budget counts there, per class, peaks and summed height side by side.

CLASSES. From the stamp's `role` (M0 by tier / iso_child / reagent / artifact / none) and,
where the non-analyte labelling (batch/nonanalyte.py) gave an unstamped peak (or an 'artifact'
stamp on a reagent library line) an identity, from its `origin` column: `reagent` (with
`origin_basis` = added reagent / source ion / suspected reagent), `artifact` (side band /
harmonic) or `isotopologue`. With no `origin`
column the table is the role-only budget exactly (the identity test against the analysis
script that defined it).

TRACES. A trace is a run of unknown peaks (no role, no origin) whose sorted m/z gaps are
at most HALF A FWHM of the batch's width model -- the resolution limit: two centroids
further apart are two peaks. The stamp window (6 ppm, with a 1.5 mDa floor = 24 ppm at
m/z 62) would merge resolved lines; a fixed ppm gap ignores the width model. Without a
width model the gap is GAP_PPM_FALLBACK. A trace is PERSISTENT when it is present in at
least PERSIST of the batch's spectra (the audit's definition). Each persistent trace gets
its median / p95 height, the stamped ion whose per-spectrum log height co-varies best
with it (Pearson r over the spectra holding both), and a descriptive `behaviour` (flat /
varying by the cv of its hourly medians) -- a description, never a class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.batch import colcodes as CC

__version__ = "0.1.1"  # whole-column text reads as shared objects; neighbours reads the identities of the traces' tallest peaks only

PERSIST = 0.5              # a persistent trace is present in >= half the spectra (the audit's rule)
GAP_FWHM = 0.5             # traces split where the m/z gap exceeds half a FWHM
GAP_PPM_FALLBACK = 3.0     # ... or this many ppm without a width model
MIN_COVARY_SPECTRA = 30    # neutral_pairs.COVARY_MIN_SPECTRA
FLAT_CV = 0.10             # hourly-median cv at or under this reads 'flat' (descriptive only)

CLASS_ORDER = ["M0 Assigned", "M0 Candidate", "isotopologue", "reagent", "artifact", "unassigned"]


def peak_class(ts: pd.DataFrame) -> np.ndarray:
    """One class per stamped peak (module note)."""
    role = CC.object_array(ts["role"]) if "role" in ts.columns else np.full(len(ts), None, object)
    tier = CC.object_array(ts["tier"]) if "tier" in ts.columns else np.full(len(ts), None, object)
    out = np.select([(role == "M0") & (tier == "Assigned"), role == "M0", role == "iso_child",
                     pd.isna(role), role == "reagent"],
                    ["M0 Assigned", "M0 Candidate", "isotopologue", "unassigned", "reagent"], "artifact").astype(object)
    if "origin" in ts.columns:
        org = CC.object_array(ts["origin"])
        new = np.isin(out, ["unassigned", "artifact"]) & pd.notna(org)
        out[new] = org[new]
    return out


def table(ts: pd.DataFrame, *, detail: bool = True) -> pd.DataFrame:
    """One row per class: peaks, summed height, and each as a share of the batch. With
    `detail` a labelled class is split by `origin_basis` (e.g. reagent / added reagent)."""
    cls = peak_class(ts)
    if detail and "origin_basis" in ts.columns:
        b = CC.object_array(ts["origin_basis"])
        lab = (pd.notna(b) & pd.notna(CC.object_array(ts["origin"])))
        cls = cls.copy()
        cls[lab] = [f"{c} / {x}" for c, x in zip(cls[lab], b[lab])]
        # one label family for the reagent class: a peak the stamp itself made reagent (per-file
        # reagent rows, the water ladder) is 'reagent / stamped'
        cls[cls == "reagent"] = "reagent / stamped"
    h = pd.to_numeric(ts["height"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    g = pd.DataFrame({"class": cls, "h": h}).groupby("class").agg(peaks=("h", "size"), signal=("h", "sum"))
    g["peak_share"] = g.peaks / max(len(ts), 1)
    g["signal_share"] = g.signal / max(float(h.sum()), 1e-12)
    return g.reset_index()


def unknown_mask(ts: pd.DataFrame) -> np.ndarray:
    m = ts["role"].isna().to_numpy().copy() if "role" in ts.columns else np.ones(len(ts), bool)
    if "origin" in ts.columns:
        m = m & ts["origin"].isna().to_numpy()
    return m


def trace_ids(mz: np.ndarray, *, resolution=None) -> np.ndarray:
    """Trace number per (m/z-sorted) peak: a new trace wherever the gap to the previous
    peak exceeds GAP_FWHM x FWHM(m), or GAP_PPM_FALLBACK ppm without a width model."""
    if not len(mz):
        return np.zeros(0, dtype=np.int64)
    gap = np.diff(mz)
    if resolution is not None:
        lim = GAP_FWHM * (float(resolution.coef) * np.power(mz[1:], float(resolution.exponent))
                          + float(getattr(resolution, "offset", 0.0) or 0.0))
    else:
        lim = mz[1:] * GAP_PPM_FALLBACK * 1e-6
    return np.r_[0, np.cumsum(gap > lim)].astype(np.int64)


def traces(ts: pd.DataFrame, spec: np.ndarray, n_spec: int, *, resolution=None,
           mask: np.ndarray | None = None) -> pd.DataFrame:
    """Every unknown trace (or every trace of the peaks in `mask`): trace, mz (median), n_peaks,
    n_spectra, presence, h_med, h_p95, mz_lo, mz_hi. `.attrs['peaks']` = (row positions, trace)."""
    m = unknown_mask(ts) if mask is None else mask
    pos = np.flatnonzero(m)
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)[pos]
    o = np.argsort(mz, kind="mergesort")
    pos, mz = pos[o], mz[o]
    tid = trace_ids(mz, resolution=resolution)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)[pos]
    d = pd.DataFrame({"trace": tid, "mz": mz, "h": h, "spec": spec[pos]})
    g = d.groupby("trace").agg(mz=("mz", "median"), mz_lo=("mz", "min"), mz_hi=("mz", "max"),
                               n_peaks=("h", "size"), n_spectra=("spec", "nunique"),
                               h_med=("h", "median"), h_p95=("h", lambda x: float(np.quantile(x, 0.95))))
    g["presence"] = g.n_spectra / max(n_spec, 1)
    out = g.reset_index()
    out.attrs["peaks"] = (pos, tid)
    return out


def _corr_best(X: np.ndarray, MX: np.ndarray, Y: np.ndarray, MY: np.ndarray, min_n: int):
    """Pairwise-complete Pearson r of every row of X against every row of Y (log heights,
    masks MX / MY); returns (best index, best r, n) per X row."""
    Xz, Yz = np.where(MX, X, 0.0), np.where(MY, Y, 0.0)
    fx, fy = MX.astype(float), MY.astype(float)
    n = fx @ fy.T
    sx, sy = Xz @ fy.T, fx @ Yz.T
    sxx, syy = (Xz * Xz) @ fy.T, fx @ (Yz * Yz).T
    sxy = Xz @ Yz.T
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sy / n
        vx = sxx - sx * sx / n
        vy = syy - sy * sy / n
        r = cov / np.sqrt(vx * vy)
    r[(n < min_n) | ~np.isfinite(r)] = -np.inf
    b = np.argmax(r, axis=1)
    rb = r[np.arange(len(b)), b]
    return b, np.where(np.isfinite(rb), rb, np.nan), n[np.arange(len(b)), b]


def persistent_unknowns(ts: pd.DataFrame, spec: np.ndarray, hours: np.ndarray, *, resolution=None,
                        persist: float = PERSIST) -> pd.DataFrame:
    """The persistent unknown traces with their facts (module note). Columns: trace, mz,
    mz_lo, mz_hi, n_peaks, n_spectra, presence, h_med, h_p95, cv_hourly, behaviour,
    covary_ion, covary_r, covary_n."""
    n_spec = len(hours)
    tr = traces(ts, spec, n_spec, resolution=resolution)
    pos, tid = tr.attrs["peaks"]
    keep = tr[tr.presence >= persist].reset_index(drop=True)
    cols = ["trace", "mz", "mz_lo", "mz_hi", "n_peaks", "n_spectra", "presence", "h_med", "h_p95",
            "cv_hourly", "behaviour", "covary_ion", "covary_r", "covary_n"]
    if not len(keep):
        return pd.DataFrame(columns=cols)
    h_all = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    sel = np.isin(tid, keep.trace.to_numpy())
    X = np.full((len(keep), n_spec), np.nan)
    row_of = pd.Series(np.arange(len(keep)), index=keep.trace.to_numpy())
    r_i = row_of.reindex(tid[sel]).to_numpy()
    s_i = spec[pos[sel]]
    hv = h_all[pos[sel]]
    o = np.lexsort((hv, s_i, r_i))
    r_i, s_i, hv = r_i[o], s_i[o], hv[o]
    last = np.r_[(r_i[1:] != r_i[:-1]) | (s_i[1:] != s_i[:-1]), True]
    X[r_i[last], s_i[last]] = hv[last]
    # hourly cv (descriptive)
    hb = np.floor(np.asarray(hours, dtype=float)).astype(np.int64)
    cvs = []
    for x in X:
        ok = np.isfinite(x)
        med = pd.Series(x[ok]).groupby(hb[ok]).median()
        cvs.append(float(med.std() / med.mean()) if len(med) >= 3 and med.mean() > 0 else np.nan)
    keep["cv_hourly"] = cvs
    keep["behaviour"] = np.where(np.asarray(cvs) <= FLAT_CV, "flat", "varying")
    # the best co-varying stamped M0 ion
    role = CC.object_array(ts["role"])
    ion = CC.object_array(ts["ion_formula"])
    m0 = np.flatnonzero((role == "M0") & pd.notna(ion))
    keep["covary_ion"], keep["covary_r"], keep["covary_n"] = None, np.nan, 0
    if len(m0):
        codes, uniq = pd.factorize(ion[m0])
        cnt = np.bincount(codes)
        good = np.flatnonzero(cnt >= MIN_COVARY_SPECTRA)
        if len(good):
            gi = pd.Series(np.arange(len(good)), index=good)
            k = np.isin(codes, good)
            Y = np.full((len(good), n_spec), np.nan)
            ci = gi.reindex(codes[k]).to_numpy()
            si = spec[m0[k]]
            hy = h_all[m0[k]]
            o = np.lexsort((hy, si, ci))
            ci, si, hy = ci[o], si[o], hy[o]
            last = np.r_[(ci[1:] != ci[:-1]) | (si[1:] != si[:-1]), True]
            Y[ci[last], si[last]] = hy[last]
            with np.errstate(divide="ignore", invalid="ignore"):
                LX, LY = np.log10(X), np.log10(Y)
            MX, MY = np.isfinite(LX) & (X > 0), np.isfinite(LY) & (Y > 0)
            b, rb, nb = _corr_best(LX, MX, LY, MY, MIN_COVARY_SPECTRA)
            keep["covary_ion"] = [uniq[good[j]] if np.isfinite(r) else None for j, r in zip(b, rb)]
            keep["covary_r"] = np.round(rb, 3)
            keep["covary_n"] = nb.astype(int)
    out = keep[cols].copy()
    out.attrs["matrix"] = X          # per-spectrum heights (traces x spectra), for the batch rules
    return out


# ---- X4: neighbour fields of the unassigned traces (record fields only: no rule, no label) ---------
#
# Two statements a reviewer needs before reading a trace's isotope tests or its mass error (a diagnosis
# on one urea batch found three readings of bright unknown traces that were statements about a NEIGHBOUR):
#   * POSITION CROWDED BY X -- a centroid-shift study's crowding definition: a foreign line of at
#     least CROWD_FRAC x the trace's height within CROWD_FWHM line widths. It was not adopted as a
#     rule; here it is a recorded fact only.
#   * MASS DISTURBED BY NEIGHBOUR -- the strongest line within NB_REACH_FWHM widths (the shift
#     study's neighbour), its height ratio and distance, and the centroid shift that study MEASURED
#     for that geometry on Orbitrap (SHIFT_TABLE: one urea-reagent Orbitrap campaign batch, isotope lines of reference ions, median
#     shift toward the neighbour with its 95 % bootstrap CI). `mass_disturbed` = yes where that CI
#     excludes zero, no where it includes zero, `not measured` where the bin holds fewer than
#     SHIFT_MIN_N lines, `not run` off the Orbitrap class (no shift is measurable on a TOF). The study
#     states that its selection of reference ions makes these values a lower bound.
# Subjects: every unknown trace (no role, no origin) that is CONSIDERED (scorer S/N >= SN_CONSIDERED in
# at least one spectrum; every trace when the series carries no S/N), the half-FWHM join of `traces`.
CROWD_FWHM = 2.5
CROWD_FRAC = 0.5
NB_REACH_FWHM = 6.0
NB_MIN_RATIO = 0.3              # the study's bins start at 0.3x; a fainter neighbour is not a neighbour here
SN_CONSIDERED = 5.0
SHIFT_MIN_N = 5
SHIFT_SOURCE = "centroid-shift study, one urea-reagent Orbitrap campaign batch (isotope lines of reference ions, local baseline)"
#: ((ratio lo, hi), (distance lo, hi) in line widths) -> (median shift toward the neighbour ppm, CI lo, CI hi, n)
SHIFT_TABLE = {
    ((0.3, 3.0), (0.8, 1.5)): (-0.452, -0.560, -0.252, 5),
    ((0.3, 3.0), (1.5, 2.5)): (0.058, 0.004, 0.087, 105),
    ((0.3, 3.0), (2.5, 4.0)): (0.034, 0.017, 0.055, 185),
    ((0.3, 3.0), (4.0, 6.0)): (0.008, -0.005, 0.020, 322),
    ((3.0, 10.0), (1.5, 2.5)): (0.155, 0.111, 0.251, 35),
    ((3.0, 10.0), (2.5, 4.0)): (0.091, 0.049, 0.142, 59),
    ((3.0, 10.0), (4.0, 6.0)): (-0.007, -0.051, 0.034, 71),
    ((10.0, 30.0), (1.5, 2.5)): (0.294, -0.118, 0.716, 6),
    ((10.0, 30.0), (2.5, 4.0)): (0.167, 0.084, 0.263, 26),
    ((10.0, 30.0), (4.0, 6.0)): (-0.007, -0.043, 0.095, 29),
    ((30.0, np.inf), (2.5, 4.0)): (0.105, -0.248, 0.438, 6),
    ((30.0, np.inf), (4.0, 6.0)): (0.175, 0.037, 0.422, 16),
}
NEIGHBOUR_COLS = ["record_id", "mz", "mz_lo", "mz_hi", "n_spectra", "h_med", "sn_max", "fwhm_da", "crowded",
                  "crowd_mz", "crowd_ratio", "crowd_widths", "crowd_ident", "nb_mz", "nb_ratio", "nb_widths", "nb_side",
                  "nb_ident", "shift_bin", "shift_toward_ppm", "shift_ci_lo", "shift_ci_hi", "shift_n", "shift_mz_ppm",
                  "mass_disturbed"]


def shift_lookup(ratio: float, widths: float):
    """(bin label, (median toward ppm, CI lo, CI hi, n)) of SHIFT_TABLE, or (label, None)."""
    for (rl, rh), (dl, dh) in SHIFT_TABLE:
        if rl <= ratio < rh and dl <= widths < dh:
            return f"{rl:g}-{rh:g}x, {dl:g}-{dh:g} widths", SHIFT_TABLE[((rl, rh), (dl, dh))]
    rb = next((f"{a:g}-{b:g}x" for a, b in ((0.3, 3.0), (3.0, 10.0), (10.0, 30.0), (30.0, np.inf)) if a <= ratio < b),
              f"{ratio:.2g}x")
    return f"{rb}, {widths:.2g} widths (no bin)", None


def _ident(ts: pd.DataFrame, rows: np.ndarray | None = None) -> np.ndarray:
    """A short identity per peak: ion formula (+ isotope label) of a reading, the origin basis of a
    labelled peak, the role otherwise; 'unknown' with neither. With `rows` (positions), the identities
    of those peaks only (each peak's identity reads its own row alone)."""
    n = len(ts) if rows is None else len(rows)
    g = lambda c: (CC.object_array(ts[c] if rows is None else ts[c].iloc[rows]) if c in ts.columns
                   else np.full(n, None, object))
    role, ion, iso, basis = g("role"), g("ion_formula"), g("iso_label"), g("origin_basis")
    out = np.full(n, "unknown", dtype=object)
    k = pd.notna(role)
    out[k] = role[k]
    ki = k & pd.notna(ion)
    out[ki] = ion[ki]
    kc = ki & (role == "iso_child") & pd.notna(iso)
    out[kc] = [f"{a} {b}" for a, b in zip(ion[kc], iso[kc])]
    kr = ki & (role == "reagent")
    out[kr] = [f"reagent {a}" for a in ion[kr]]
    kb = pd.notna(basis)
    out[kb] = [f"{b} ({a})" if a not in ("unknown", "artifact") else str(b) for a, b in zip(out[kb], basis[kb])]
    return out


def neighbours(ts: pd.DataFrame, spec: np.ndarray, n_spec: int, *, resolution=None,
               orbitrap: bool = False) -> tuple[pd.DataFrame, dict]:
    """X4 (note above): (one row per considered unknown trace with its neighbour fields, record)."""
    rec = {"crowding": f"a foreign line >= {CROWD_FRAC} x the trace's median height within {CROWD_FWHM} line widths "
                       "(the crowding definition of the centroid-shift study; evidence only)",
           "neighbour": f"the strongest line within {NB_REACH_FWHM} line widths, >= {NB_MIN_RATIO} x the trace",
           "shift_table": SHIFT_SOURCE if orbitrap else "not run (no shift is measurable on this instrument class)",
           "considered": f"S/N >= {SN_CONSIDERED} in at least one spectrum"}
    if resolution is None or not len(ts):
        rec["state"] = "not run (no width model)" if resolution is None else "empty stamp"
        return pd.DataFrame(columns=NEIGHBOUR_COLS), rec
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    sn = (pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(dtype=float)
          if "signal_to_noise" in ts.columns else np.full(len(ts), np.inf))
    unk = unknown_mask(ts)
    parts = []
    for flag in (True, False):                       # unknown traces, then the traces of every other peak
        pos = np.flatnonzero((unk == flag) & np.isfinite(mz) & np.isfinite(h))
        if not len(pos):
            continue
        o = np.argsort(mz[pos], kind="mergesort")
        pos = pos[o]
        tid = trace_ids(mz[pos], resolution=resolution)
        d = pd.DataFrame({"t": tid, "mz": mz[pos], "h": h[pos], "sn": sn[pos], "s": spec[pos], "row": pos})
        g = d.groupby("t")
        a = g.agg(mz=("mz", "median"), mz_lo=("mz", "min"), mz_hi=("mz", "max"), h_med=("h", "median"),
                  sn_max=("sn", "max"), n_spectra=("s", "nunique"))
        a["ident"] = _ident(ts, d.loc[g["h"].idxmax().to_numpy(), "row"].to_numpy())   # the tallest peak's
        a["unknown"] = flag
        parts.append(a.reset_index(drop=True))
    allt = pd.concat(parts, ignore_index=True).sort_values("mz", kind="mergesort").reset_index(drop=True)
    M, H = allt["mz"].to_numpy(float), allt["h_med"].to_numpy(float)
    fw_of = lambda m: float(resolution.coef) * m ** float(resolution.exponent) + float(getattr(resolution, "offset", 0.0) or 0.0)
    subj = np.flatnonzero(allt["unknown"].to_numpy() & (allt["sn_max"].to_numpy(float) >= SN_CONSIDERED))
    rows = []
    for i in subj:
        m, hs = M[i], H[i]
        fw = fw_of(m)
        a, b = np.searchsorted(M, [m - NB_REACH_FWHM * fw, m + NB_REACH_FWHM * fw])
        j = np.arange(a, b)
        j = j[j != i]
        dist = np.abs(M[j] - m) / fw
        ratio = H[j] / hs
        r = {"record_id": f"{allt.mz_lo[i]:.6f}-{allt.mz_hi[i]:.6f}", "mz": m, "mz_lo": allt.mz_lo[i],
             "mz_hi": allt.mz_hi[i], "n_spectra": int(allt.n_spectra[i]), "h_med": hs, "sn_max": allt.sn_max[i],
             "fwhm_da": fw, "crowd_ident": "none", "nb_ident": "none", "nb_side": "none"}
        c = (dist <= CROWD_FWHM) & (ratio >= CROWD_FRAC)
        if c.any():
            k = j[c][np.argmax(H[j[c]])]
            r.update(crowded="yes", crowd_mz=M[k], crowd_ratio=H[k] / hs, crowd_widths=abs(M[k] - m) / fw,
                     crowd_ident=allt.ident[k])
        else:
            r["crowded"] = "no"
        nbm = ratio >= NB_MIN_RATIO
        if nbm.any():
            k = j[nbm][np.argmax(H[j[nbm]])]
            wd, rt = abs(M[k] - m) / fw, H[k] / hs
            r.update(nb_mz=M[k], nb_ratio=rt, nb_widths=wd, nb_side="+" if M[k] > m else "-", nb_ident=allt.ident[k])
            if not orbitrap:
                r.update(shift_bin="none", mass_disturbed="not run")
            else:
                lab, v = shift_lookup(rt, wd)
                r["shift_bin"] = lab
                if v is None or v[3] < SHIFT_MIN_N:
                    r["mass_disturbed"] = "not measured"
                else:
                    sg = 1.0 if M[k] > m else -1.0
                    r.update(shift_toward_ppm=v[0], shift_ci_lo=v[1], shift_ci_hi=v[2], shift_n=v[3],
                             shift_mz_ppm=sg * v[0], mass_disturbed="yes" if (v[1] > 0 or v[2] < 0) else "no")
        else:
            r.update(shift_bin="isolated", mass_disturbed="no" if orbitrap else "not run")
        rows.append(r)
    out = pd.DataFrame(rows, columns=NEIGHBOUR_COLS)
    rec.update(state="ran", n_subjects=int(len(out)), n_crowded=int((out.crowded == "yes").sum()) if len(out) else 0,
               mass_disturbed=out.mass_disturbed.value_counts().to_dict() if len(out) else {})
    return out, rec
