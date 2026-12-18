"""The 15N pool: 15N analogues of committed N-species on a 15N-labelled reagent (a non-analyte batch rule).

On a 15N-nitrate source part of every N-species reads with one 15N in the NEUTRAL: an
unknown line Y at m_X + 0.99703 Da (one 14N -> 15N) beside a committed reading X, at roughly
the height of X, its share following one batch-wide pool ratio. The per-file 15N-product
rescue judges ~25 spectra of one file and blocks them; the batch series decides.

RULE (labelled profiles on Orbitrap-class batches; at m/z 230 the swap and the 13C line are
4.6 FWHM apart, on a TOF they blend). Candidates: every merged analyte row X whose neutral
carries n >= 1 14N (the adduct's 15N does not count), and the unknown trace Y at
m_X + 0.99703 within POS_SIGMA x sqrt(2) x sigma (no committed reading there by construction).
  * q_X(t) = h_Y / h_X as hourly medians (>= MIN_HOURS hours holding both).
  * (a) far above the natural 15N line: log10 median q >= log10(n x 0.00368) + 5 s(h_Y), s the
    batch noise curve's log10 sd at Y's height;
  * (b) Y follows the batch-wide pool: r(log q_X, log k_pool) over the hours >= the 99th
    percentile of the same statistic with k_pool's DAYS permuted (N_PERM permutations; the
    null keeps the diel structure every species shares, so it is conservative). k_pool(t) is
    the leave-one-out hourly median of log q over the candidate pairs with both lines >=
    BRIGHT_X x the edge;
  * (c) Y's own 13C line, where it is present with Y in >= MIN_SPECTRA spectra, reads X's
    carbon count: |n_obs - n_C| <= max(1, 0.2 n_C), n_obs from the median ratio and the 13C
    reading bias (neutral_pairs rule U's clause).
A passing Y becomes a NEW merged row, tier CANDIDATE, no evidence level in this round. Its
primary reading is the H15NO3-ligand cluster of the N-free neutral M0 = X - HNO3
([M0+H^NO3+^NO3]-) where M0 is admissible, the covalent 15N reading (X' = one N -> ^N, X's
adduct) the open alternative: the two are the same ion (MS1-degenerate), and the pool ratio all
pairs follow is what the ligand reading predicts (the source's H15NO3 / H14NO3). Columns
ligand_15n_ratio (q) and ligand_15n_share (q / (1 + q)) on both rows; X gets r3_note where its
own [X+^NO3]- reading equally reads as the H14NO3-ligand cluster of M0 (reading kept).
DECOYS: the Y position moved by DECOY_MDA (1.5-15.5 mDa, relation-clean); a batch whose decoy
record fails nonanalyte.gate_record (95 % false-share bound > 5 %) adds nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.batch import colcodes as CC

__version__ = "0.1.3"  # 0.1.3: library_masses adds no isotope line to a source metal oxide; 0.1.2: whole-column text reads as shared objects (colcodes.object_array)

D15N = 0.9970348944
R15N = 0.003680
R13 = 0.010815
C13_BIAS = 0.92
POS_SIGMA = 3.0
MIN_HOURS = 20
MIN_SPECTRA = 30
BRIGHT_X = 20.0
N_PERM = 200
NULL_Q = 0.99
DECOY_MDA = tuple(sg * x for x in np.arange(1.5, 16.0, 0.5) for sg in (-1, 1))   # relation-cleaned at use
DECOY_OFF_SHARE = 0.01
REASON = "15N pool reading: covalent vs H15NO3 ligand open (MS2)"
COLS = ["neutral_formula", "adduct", "mz_x", "n_N", "n_C", "mz_y", "n_hours", "q_med", "a_floor", "a_ok", "r_pool",
        "r_null99", "b_ok", "c13_n_obs", "c_ok", "accepted", "status"]


def _labelled_neutral(nf: str) -> str | None:
    from peaky.chem import chemistry as C
    d = dict(C.parse_formula(nf))
    if d.get("N", 0) < 1:
        return None
    d["N"] -= 1
    if d["N"] == 0:
        del d["N"]
    d["^N"] = d.get("^N", 0) + 1
    return C.format_formula(d)


def library_masses(profile: str | None) -> np.ndarray:
    """The m/z of every batch-library ion of the profile (reagents.batch_library), its predicted
    isotope lines and its one-14N twin: positions a pool partner Y may never take -- a reagent
    ion is a separate class, never an analyte row (a fixed design choice)."""
    if not profile:
        return np.empty(0)
    from peaky.batch import timeseries as TS
    from peaky.chem import reagents as RG
    out = []
    for e in RG.batch_library(profile):
        out.append(e["mz"])
        if not RG.predictable_isotopes(e["ion_formula"]):
            continue        # a source metal oxide: no isotope table (its isotopologues are library rows)
        out += [e["mz"] + d for d, _r, _l in TS._predicted_lines(e["ion_formula"])]
        from peaky.batch.nonanalyte import library_lines
        out += [e["mz"] + d for d, _r, _l in library_lines(e["ion_formula"])]
        if "^N" in e["ion_formula"]:
            out.append(e["mz"] - D15N)
    return np.sort(np.asarray(out, dtype=float))


def candidates(merged, ts, spec, hours, curve, *, sigma_ppm, edge, shifts=(0.0,), seed=0,
               exclude_mz=None) -> dict:
    from peaky.chem import chemistry as C
    n_spec = len(hours)
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    h_all = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    o = np.argsort(mz, kind="mergesort")
    ms, hs_, ss = mz[o], h_all[o], spec[o]
    unk = ts["role"].isna().to_numpy()[o]

    def at(m, unknown_only=True):
        w = POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * m
        a, b = np.searchsorted(ms, [m - w, m + w])
        idx = np.arange(a, b)
        if unknown_only:
            idx = idx[unk[idx]]
        h = np.full(n_spec, np.nan)
        if len(idx):
            s, hh = ss[idx], hs_[idx]
            k = np.lexsort((hh, s))
            idx, s = idx[k], s[k]
            last = np.r_[s[1:] != s[:-1], True]
            h[s[last]] = hs_[idx[last]]
        return h

    hb = np.floor(np.asarray(hours, dtype=float)).astype(np.int64)
    ub = np.unique(hb)
    day_of = ub // 24
    nf = CC.object_array(ts["neutral_formula"])
    ad = CC.object_array(ts["adduct"])
    m0 = (CC.object_array(ts["role"]) == "M0") & pd.notna(nf)
    sel = np.flatnonzero(m0)
    grp = pd.DataFrame({"n": nf[sel], "a": ad[sel], "i": sel}).groupby(["n", "a"])["i"].apply(np.array)
    base = []
    for (n, a), rows in grp.items():
        nN = int(C.parse_formula(str(n)).get("N", 0))
        if nN < 1 or len(rows) < MIN_SPECTRA:
            continue
        hX = np.full(n_spec, np.nan)
        hX[spec[rows]] = h_all[rows]
        base.append((n, a, float(np.median(mz[rows])), nN, int(C.parse_formula(str(n)).get("C", 0)), hX))
    out = {sh: [] for sh in shifts}
    rng = np.random.default_rng(seed)
    udays = np.unique(day_of)
    pos_of_hour = {int(h): i for i, h in enumerate(ub)}
    perm_idx = []
    for _ in range(N_PERM):
        mp = dict(zip(udays, rng.permutation(udays)))
        perm_idx.append(np.array([pos_of_hour.get(int(mp[d] * 24 + (hh % 24)), -1) for d, hh in zip(day_of, ub)]))

    def hourly(lq):
        s = pd.Series(lq).groupby(hb).median()
        return s.reindex(ub).to_numpy(dtype=float)

    for sh in shifts:
        pairs = []
        for n, a, mX, nN, nC, hX in base:
            mY = mX + D15N + sh * 1e-3
            lib_pos = False
            if exclude_mz is not None and len(exclude_mz):
                w = POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * mY
                k = np.searchsorted(exclude_mz, mY)
                near = [exclude_mz[j] for j in (k - 1, k) if 0 <= j < len(exclude_mz)]
                # a library (reagent) position: never a pool row; it still informs the pool ratio
                # (H15NO3.15NO3- over H14NO3.15NO3- IS the source's H15NO3 / H14NO3 ratio)
                lib_pos = any(abs(x - mY) <= max(w, 1e-6 * mY) for x in near)
            hY = at(mY)
            both = np.isfinite(hX) & np.isfinite(hY)
            if both.sum() < MIN_SPECTRA:
                continue
            lq = np.full(n_spec, np.nan)
            lq[both] = np.log10(hY[both] / hX[both])
            qh = hourly(lq)
            bright = both & (hX >= BRIGHT_X * edge) & (hY >= BRIGHT_X * edge)
            lqb = np.full(n_spec, np.nan)
            lqb[bright] = lq[bright]
            pairs.append(dict(n=n, a=a, mX=mX, mY=mY, nN=nN, nC=nC, hX=hX, hY=hY, both=both, qh=qh, lib=lib_pos,
                              qbh=hourly(lqb), n_hours=int(np.isfinite(qh).sum())))
        if not pairs:
            continue
        QB = np.vstack([p["qbh"] for p in pairs])
        for i, p in enumerate(pairs):
            q_med = float(10 ** np.nanmedian(p["qh"])) if p["n_hours"] else np.nan
            hY_med = float(np.nanmedian(p["hY"][p["both"]]))
            floor = np.log10(p["nN"] * R15N) + 5 * float(curve.s(hY_med))
            a_ok = bool(np.isfinite(q_med) and np.log10(q_med) >= floor)
            r, r99, b_ok = np.nan, np.nan, False
            if p["n_hours"] >= MIN_HOURS and a_ok:
                others = np.delete(QB, i, axis=0)
                with np.errstate(all="ignore"):
                    kp = np.nanmedian(others, axis=0) if len(others) else np.full(len(ub), np.nan)
                ok = np.isfinite(p["qh"]) & np.isfinite(kp)
                if ok.sum() >= MIN_HOURS:
                    x, y = p["qh"][ok], kp[ok]
                    r = float(np.corrcoef(x, y)[0, 1])
                    nulls = []
                    kp_ext = np.r_[kp, np.nan]
                    for pi in perm_idx:
                        # each hour's pool value from the same hour of day of a permuted day
                        tgt = kp_ext[pi[ok]]
                        k2 = np.isfinite(tgt)
                        if k2.sum() >= MIN_HOURS:
                            nulls.append(np.corrcoef(x[k2], tgt[k2])[0, 1])
                    r99 = float(np.nanquantile(nulls, NULL_Q)) if nulls else np.nan
                    b_ok = bool(np.isfinite(r) and np.isfinite(r99) and r >= r99)
            # (c) Y's 13C line
            c_n, c_ok = np.nan, True
            if a_ok and b_ok:
                h13 = at(p["mY"] + 1.0033548378, unknown_only=False)
                bb = np.isfinite(h13) & np.isfinite(p["hY"])
                if bb.sum() >= MIN_SPECTRA:
                    c_n = float(np.median(h13[bb] / p["hY"][bb])) / (R13 * C13_BIAS)
                    c_ok = abs(c_n - p["nC"]) <= max(1.0, 0.2 * p["nC"])
            acc = a_ok and b_ok and c_ok and not p["lib"]
            out[sh].append(dict(neutral_formula=p["n"], adduct=p["a"], mz_x=p["mX"], n_N=p["nN"], n_C=p["nC"],
                                mz_y=p["mY"], n_hours=p["n_hours"], q_med=q_med, a_floor=10 ** floor, a_ok=a_ok,
                                r_pool=r, r_null99=r99, b_ok=b_ok, c13_n_obs=c_n, c_ok=c_ok, accepted=acc,
                                status="pool row" if acc else
                                ("library position: reference only, never a row" if p["lib"] else
                                 None) or
                                ("13C contradicts" if (a_ok and b_ok) else "not the pool" if a_ok else
                                 "natural 15N level")))
    return out


def measure(merged, ts, spec, hours, curve, *, sigma_ppm, edge, decoys=True, shifts=None, profile=None):
    from peaky.batch import nonanalyte as NA
    if shifts is None:
        shifts = tuple(x * 1e3 for x in NA.clean_offsets(tuple(d * 1e-3 for d in DECOY_MDA), (D15N,)))
    allp = candidates(merged, ts, spec, hours, curve, sigma_ppm=sigma_ppm, edge=edge,
                      shifts=(0.0,) + (tuple(shifts) if decoys else ()), exclude_mz=library_masses(profile))
    tab = pd.DataFrame(allp[0.0], columns=COLS)
    n_true = int(tab.accepted.sum()) if len(tab) else 0
    dh = [sum(1 for p in allp[d] if p["accepted"]) for d in shifts] if decoys else []
    g = NA.gate_record(dh, n_true)
    if g["off"] and len(tab):
        tab.loc[tab.accepted, "status"] = "rule off in this batch (decoy rate)"
        tab["accepted"] = False
    return tab, g


#: boolean merged columns whose neutral value for a batch-born row is True (no file disagrees)
TRUE_BY_DEFAULT = ("formula_agree", "ion_agree")


def append_rows(merged: pd.DataFrame, add: pd.DataFrame) -> pd.DataFrame:
    """merged + batch-born rows `add`, sorted by m/z, with the merged ledger's column types
    kept: a boolean column gets False for the new rows (True for the agreement columns: no
    file disagrees with a row no file holds), an integer column 0. A NaN in a boolean column
    turns it into floats, and the run's summary (`~merged["formula_agree"]`) then fails."""
    out = pd.concat([merged, add], ignore_index=True)
    new = np.arange(len(merged), len(out))
    for c in merged.columns:
        dt = merged[c].dtype
        if pd.api.types.is_bool_dtype(dt):
            fill = c in TRUE_BY_DEFAULT
            v = out[c].to_numpy(dtype=object).copy()
            v[new] = [fill if (x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA) else bool(x)
                      for x in v[new]]
            out[c] = v.astype(bool)
        elif pd.api.types.is_integer_dtype(dt):
            out[c] = out[c].fillna(0).astype(dt)
    return out.sort_values("mz", kind="mergesort").reset_index(drop=True)


LIGAND_ADDUCT = "[M+H^NO3+^NO3]-"
REASON_LIGAND = ("15N pool reading: the 15N nitrate / H15NO3 ligand on the N-free neutral vs a covalent 15N "
                 "group (split open; MS1-degenerate, MS2)")
NOTE_14N = "also reads {m} {a} (the 14N partner on the N-free neutral); reading and tier unchanged"


#: the 15N-pool reading on the N-free neutral M0 = X - HNO3, per X adduct: an [X+^NO3]- pair is
#: the H15NO3 / H14NO3 ligand on M0.(15NO3-); an [X-H]- pair is the 15N / 14N nitrate on M0
NFREE_READING = {"[M+^NO3]-": ("[M+H^NO3+^NO3]-", "[M+HNO3+^NO3]-"), "[M-H]-": ("[M+^NO3]-", "[M+NO3]-")}


def nfree_neutral(neutral: str, adduct: str) -> str | None:
    """The N-free neutral M0 = X - HNO3 of an [X+^NO3]- or [X-H]- reading with ONE nitrogen, when M0
    is an admissible closed-shell neutral (integer DBE >= 0, at least one C and one O):
    [X+^NO3]- = [M0+HNO3+^NO3]- (its 15N analogue [M0+H^NO3+^NO3]-) and [X-H]- = [M0+NO3]- (its
    15N analogue [M0+^NO3]-) are the same ions (NFREE_READING)."""
    from peaky.chem import chemistry as C
    if adduct not in NFREE_READING:
        return None
    d = dict(C.parse_formula(str(neutral)))
    if d.get("N", 0) != 1 or d.get("^N", 0) or d.get("H", 0) < 1 or d.get("O", 0) < 3:
        return None
    d["H"] -= 1
    d["O"] -= 3
    del d["N"]
    d = {k: v for k, v in d.items() if v}
    if not d.get("C") or not d.get("O"):
        return None     # a hydrocarbon M0 (nitro-aromatics: X - HNO3 = CnHm) binds no HNO3 ligand
    try:
        ok, _why = C.dbe_ok(d)
    except Exception:  # noqa: BLE001
        return None
    return C.format_formula(d) if ok else None


def _ion_of(neutral: str, adduct: str) -> str:
    from peaky.chem import chemistry as C
    comp = dict(C.parse_formula(neutral))
    for el, cnt in C.adduct_group(adduct).items():
        comp[el] = comp.get(el, 0) + cnt
    return C.format_formula({k: v for k, v in comp.items() if v}) + ("-" if C.adduct_charge(adduct) < 0 else "+")


def new_rows(merged: pd.DataFrame, tab: pd.DataFrame) -> pd.DataFrame:
    """merged + one Candidate pool row per accepted Y. Its PRIMARY reading is the H15NO3-ligand
    cluster of the N-free neutral ([M0+H^NO3+^NO3]-) where M0 = X - HNO3 is admissible -- the
    pool ratio every pair follows is then the source's H15NO3 / H14NO3 ratio -- with the covalent
    15N reading as the open alternative (`alternatives`); otherwise the covalent reading. Both rows
    get `pool_partner`, `ligand_15n_ratio` (q = h_Y / h_X: H15NO3 / H14NO3) and
    `ligand_15n_share` (q / (1 + q)); an X row whose [X+^NO3]- reading equally reads as the
    H14NO3-ligand cluster of M0 gets `r3_note` (its reading and tier are unchanged)."""
    from peaky.chem import chemistry as C
    if not len(tab) or not tab.accepted.any():
        return merged
    a = tab[tab.accepted]
    have = set(zip(merged["neutral_formula"], merged["adduct"]))
    rows = []
    out = merged.copy()
    for c, v in (("pool_partner", pd.NA), ("ligand_15n_ratio", np.nan), ("ligand_15n_share", np.nan),
                 ("r3_note", pd.NA)):
        if c not in out.columns:
            out[c] = v
    for r in a.itertuples():
        cov = _labelled_neutral(r.neutral_formula)
        if cov is None:
            continue
        m0 = nfree_neutral(r.neutral_formula, r.adduct)
        nl, ad = (m0, NFREE_READING[r.adduct][0]) if m0 else (cov, r.adduct)
        if (nl, ad) in have or (cov, r.adduct) in have:
            continue
        try:
            mz = C.ion_mz(nl, ad)
        except Exception:  # noqa: BLE001
            mz = r.mz_y
        share = r.q_med / (1 + r.q_med)
        alt = (f"{cov} {r.adduct} (covalent 15N; split open)" if m0 else
               "H15NO3-ligand reading not admissible (no closed-shell N-free neutral)")
        rows.append({"mz": mz, "neutral_formula": nl, "adduct": ad, "ion_formula": _ion_of(nl, ad),
                     "tier": "Candidate", "tier_reason": REASON_LIGAND if m0 else REASON,
                     "alternatives": alt, "admitted_by": "r3:pool15N",
                     # contract 1 (v3): a record-made row carries the id of its evidence record
                     # (`<type>:<mz_lo>-<mz_hi>:<n>`; the span is the partner line's m/z +- 1 ppm)
                     "evidence_record_id": (f"ligand_cluster_ratio:{r.mz_y * (1 - 1e-6):.6f}-"
                                            f"{r.mz_y * (1 + 1e-6):.6f}:1"),
                     "pool_partner": f"{r.neutral_formula} {r.adduct}",
                     "ligand_15n_ratio": r.q_med, "ligand_15n_share": share})
        k = (out["neutral_formula"] == r.neutral_formula) & (out["adduct"] == r.adduct)
        out.loc[k, "pool_partner"] = f"{nl} {ad}"
        out.loc[k, "ligand_15n_ratio"] = r.q_med
        out.loc[k, "ligand_15n_share"] = share
        if m0:
            out.loc[k, "r3_note"] = NOTE_14N.format(m=m0, a=NFREE_READING[r.adduct][1])
        have.add((nl, ad))
    if not rows:
        return merged
    return append_rows(out, pd.DataFrame(rows))
