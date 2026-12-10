"""Merged readings that are another line's isotope line (the non-analyte rules' isotope-line withdrawal).

A merged row R whose line is, across the batch, the 13C / 2x13C / natural 15N / 18O line of a
taller line P at m_R - Delta is not an analyte reading: it is P's isotopologue. The per-file
passes and `iso_checks.satellite_rows` test only merged-row parents; this test reads the batch
stamp and also catches P that the stamp left unknown or labelled non-analyte.

RULE. For every merged analyte row R with a stamped series in >= MIN_SPECTRA spectra:
  * EXEMPT when R shows its own 13C line at its own carbon count (h13/hR within
    satellites.SAT_OWN_13C_BAND of the predicted ratio in the spectra holding both): a real
    ion's isotope physics stands.
  * For each PHYSICALLY BOUNDED spacing (SPACINGS) P is the tallest peak at m_R - Delta within
    POS_SIGMA x sqrt(2) x the batch's sigma in each spectrum, taller than R (median), and
    present with R in >= MIN_SPECTRA spectra. The median ratio k = h_R / h_P must lie in the
    physically possible range, times the batch's own read / natural range (`read_range`: the
    RANGE_Q quantiles of read / natural over the batch's own 13C lines, the central 99 %, upper end
    at most natural; isotope lines read low beside a bright parent, 0.65-0.95 of natural). A
    height-dependent range (`range_at`, used by X3) was tried for this rule and
    reverted: in the 12-batch replay it failed the rule's gate in one batch and lost 8 true withdrawals:
      - P with an ion formula (stamped): that ion's predicted line;
      - P without one: the atom counts P's MASS AND MASS DEFECT allow (`composition_bounds`):
        every C/H/N/O/S ion (with up to two labelled N on a 15N profile; valence caps on H and O)
        within the position window of m_P is enumerated, and the line's ratio must fit the range
        of carbon (13C, 2x13C), natural-nitrogen (15N) or oxygen (18O) counts among them. A parent
        no such ion fits has no bound and is not used (the first bound, 1..(m_P - 1)/12 carbons,
        let a neighbour at any ratio from 0.5 % to 50 % pass).
    Spacings with no bound without a formula (34S, 37Cl, 81Br, 29Si, 30Si) are NOT used.
  * The parent's OWN isotope pattern must agree (`_pattern`): a 13C line at ratio k implies
    n = k / (R13 x bias) carbons, so P's 2x13C line is predicted at n (n - 1) / 2 R13^2 of P;
    where that prediction stands above 3x the spectrum's edge in >= MIN_SPECTRA spectra the line
    must be there at 0.5-2x the prediction, else the reading is kept. A 2x13C line needs P's 13C
    line, and its own ratio must follow from that line's carbon count. (18O, 15N: no second line
    of P is bounded without its formula; not testable, recorded so.)
  * The ratio test must PASS (ratiotest.proportional with the batch's own noise curve and
    tolerances, common mode removed) -- never untestable -- and the slope must lie in the
    TWO-SIDED range of the batch's own committed 13C pairs (Tolerance.beta_lo .. beta_hi, their
    2.5th and 97.5th percentiles): a bright parent compresses, so its line grows faster than it
    (beta 1.1-1.8 is common in these batches) but never much slower; the symmetric tolerance
    |beta - 1| <= 0.7-0.8 let unrelated neighbours with beta 0.2-0.5 pass.
  * A row Assigned in >= PROTECT_FILES files is withdrawn only when P is a stamped Assigned M0
    (its own reading); otherwise it is noted, not withdrawn.

The 14N impurity twin of a reagent ion is NOT withdrawn here: a twin that is a reading keeps it
(annotated in tables/nonanalyte_ions.csv; a fixed design choice).

DECOYS. The same test at Delta + d for the offsets nonanalyte.DECOY_DA_WIDE (5-60 mDa, 1.1 mDa
apart, both signs) that reproduce no real mass relation for any spacing (nonanalyte.clean_offsets:
H, 2H, H2, 37Cl, 81Br, 30Si ... dropped); the run withdraws nothing in a batch whose decoy record
fails nonanalyte.gate_record (95 % false-share bound > 5 %) on its true hits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.batch import colcodes as CC

__version__ = "0.4.0"  # written into its evidence records (rule_version): a memory-only change keeps it

SPACINGS = {"13C": 1.0033548378, "2x13C": 2.0067096756, "15N": 0.9970348944, "18O": 2.0042457600}
R13 = 0.010815                  # 13C/12C per carbon (1.07 / 98.93)
C13_BIAS = 0.92                 # Orbitrap 13C lines read low (measured): the FALLBACK centre
R15, R18 = 0.003680, 0.002050
RATIO_X = 1.5                   # FALLBACK only (a batch with < RANGE_MIN_PAIRS measured 13C lines): within 1.5x
#: the batch's read / natural range at a line's height (`range_at`): the RANGE_K batch 13C lines nearest in log
#: height give a centre (median of log read / natural) and a robust standard deviation (RANGE_MAD x MAD); the range is
#: centre +- RANGE_Z sd. RANGE_Z is the two-sided 99 % quantile of the normal distribution (a statistical constant, not
#: fitted to any batch). RANGE_K = 30: the MAD scale of 30 values has a relative standard error of about 21 %.
RANGE_Q = (0.005, 0.995)        # the withdrawal's read / natural range: the central 99 % of the batch's own 13C lines, all heights
                                # (the height-dependent range for the withdrawal failed its gate in one batch
                                # and lost 8 true withdrawals in the replay: reverted; X3 reads `range_at`)
RANGE_K = 30
RANGE_Z = 2.5758
RANGE_MAD = 1.4826
RANGE_HI_MAX = 1.0              # ... its upper end at most natural (above it the batch's lines are blends)
RANGE_MIN_PAIRS = 20            # ions needed to measure the range from the batch
RANGE_BAND = (0.3, 3.0)         # a line outside this band of natural is not that ion's 13C line at all (a blend)
MIN_SPECTRA = 30
POS_SIGMA = 3.0
PROTECT_FILES = 3
SAT_OWN_13C_BAND = (0.5, 2.0)   # satellites.SAT_OWN_13C_BAND
DECOY_OFF_SHARE = 0.01
#: 24 decoy spacing offsets (Da): the per-offset false rate is estimated to 1/24 hit, not 1/8
DECOY_DA = tuple(sorted({round(sg * x, 4) for sg in (-1, 1) for x in
                         (0.0071, 0.0089, 0.0119, 0.0137, 0.0163, 0.0181, 0.0211, 0.0233, 0.0257, 0.0277, 0.0293,
                          0.0311)}))
COLS = ["neutral_formula", "adduct", "tier", "ion_formula", "mz", "spacing", "parent_mz", "parent_ion", "parent_role",
        "k", "k_lo", "k_hi", "bound_from", "n_implied", "pattern", "pattern_q", "n", "beta", "se", "f_hour", "verdict",
        "own_13C", "n_files_winner", "action", "note", "h_line", "q_lo", "q_med", "q_hi"]
EDGE_X = 3.0                    # a predicted line is detectable at >= 3x the spectrum's edge
PATTERN_BAND = (0.5, 2.0)       # the parent's own second line: 0.5-2x its prediction
PATTERN_MIN_SHARE = 0.5         # ... present in at least half the spectra where it is predicted detectable
#: the composition space of an unformulated parent (ion level): element masses, H from the residual
_M = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.972071, "^N": 15.0001088982}
_M_E = 0.00054857990946
MAX_N, MAX_S, MAX_LABEL = 4, 2, 2


def composition_bounds(m_ion: float, sign: str, tol_da: float, labelled: bool = False) -> dict | None:
    """The carbon / natural-nitrogen / oxygen count ranges of every C/H/N/O/S ion (plus up to
    MAX_LABEL labelled N when `labelled`) whose mass lies within tol_da of m_ion: the bound a
    parent's mass and mass defect put on its isotope lines. Valence caps: H <= 2 C + 3 N + 3 (an
    ammonium adduct of a saturated molecule), O <= 2 (C + S) + 3 N + 4; a labelled N arrives as
    nitrate (O >= 3 per labelled N). None when nothing fits."""
    atoms = float(m_ion) + (-_M_E if sign == "-" else _M_E)      # an anion carries one electron more
    c = np.arange(0, int(atoms // 12) + 1)
    n = np.arange(0, MAX_N + 1)
    o = np.arange(0, int(atoms // _M["O"]) + 1)
    sv = np.arange(0, MAX_S + 1)
    lv = np.arange(0, (MAX_LABEL if labelled else 0) + 1)
    C_, N_, O_, S_, L_ = np.meshgrid(c, n, o, sv, lv, indexing="ij", sparse=True)
    rest = atoms - (C_ * _M["C"] + N_ * _M["N"] + O_ * _M["O"] + S_ * _M["S"] + L_ * _M["^N"])
    h = np.rint(rest / _M["H"])
    ok = ((h >= 0) & (np.abs(rest - h * _M["H"]) <= tol_da) & (h <= 2 * C_ + 3 * (N_ + L_) + 3)
          & (O_ <= 2 * (C_ + S_) + 3 * (N_ + L_) + 4) & (O_ >= 3 * L_) & (C_ + N_ + O_ + S_ + L_ >= 1))
    if not ok.any():
        return None
    ci, ni, oi, _si, _li = np.nonzero(ok)
    return {"C": (int(c[ci].min()), int(c[ci].max())), "N": (int(n[ni].min()), int(n[ni].max())),
            "O": (int(o[oi].min()), int(o[oi].max())), "n": int(ok.sum())}


def read_range(pk, groups, spec_of, h_all, mz_all, ion_all, n_spec: int, w_of) -> dict:
    """The batch's own read / natural isotope-ratio model, measured here and not taken from a
    constant: for every stamped M0 with a formula that predicts a 13C line, the median of
    h(m + 13C) / h(m) over the spectra holding both (any role at the 13C position, so an
    upstream acceptance band does not truncate it), divided by the natural ratio, and the median
    height of that 13C line; ions whose value lies outside RANGE_BAND are blends and left out.
    The range at a given line height is `range_at` (module note: the RANGE_K lines nearest in log
    height, centre +- RANGE_Z robust sd, at most natural). {lo, med, hi} here are that range at
    the median line height (for the record). With fewer than RANGE_MIN_PAIRS lines: the fallback
    (1 / RATIO_X, C13_BIAS, RATIO_X) at every height."""
    from peaky.batch import timeseries as TS
    qs, hs = [], []
    for (_n, _a), rows in groups.items():
        if len(rows) < MIN_SPECTRA:
            continue
        ion = pd.Series(ion_all[rows]).mode()
        if not len(ion) or not isinstance(ion.iloc[0], str):
            continue
        rel = {lab: r for _d, r, lab in TS._predicted_lines(ion.iloc[0])}.get("13C")
        if not rel:
            continue
        m = float(np.median(mz_all[rows]))
        hR = np.full(n_spec, np.nan)
        hR[spec_of[rows]] = h_all[rows]
        h13, _ = pk.at(m + SPACINGS["13C"], w_of(m))
        both = np.isfinite(h13) & np.isfinite(hR)
        if both.sum() >= MIN_SPECTRA:
            q = float(np.median(h13[both] / hR[both])) / rel
            if RANGE_BAND[0] <= q <= RANGE_BAND[1]:
                qs.append(q)
                hs.append(float(np.median(h13[both])))
    if len(qs) < RANGE_MIN_PAIRS:
        return {"model": "fallback", "lo": 1.0 / RATIO_X, "med": C13_BIAS, "hi": RATIO_X, "n": len(qs),
                "source": f"fallback ({len(qs)} measured 13C lines < {RANGE_MIN_PAIRS})"}
    lh = np.log10(np.maximum(np.asarray(hs, float), 1e-9))
    o = np.argsort(lh, kind="mergesort")
    k = int(min(RANGE_K, len(qs)))
    rng = {"model": "height", "n": len(qs), "k": k, "z": RANGE_Z,
           "_lh": lh[o], "_lq": np.log(np.asarray(qs, float))[o],
           "source": (f"batch: the {k} of {len(qs)} 13C lines nearest in log height, median log read / natural "
                      f"+- {RANGE_Z} x {RANGE_MAD} MAD, upper end at most natural")}
    lo, hi = np.quantile(qs, RANGE_Q)
    # the withdrawal (and the record's lo / med / hi): the batch-wide central 99 %, upper end at most natural
    rng.update(lo=float(lo), med=float(np.median(qs)), hi=float(min(float(hi), RANGE_HI_MAX)),
               source_t5=f"batch: {RANGE_Q[0]:.1%}-{RANGE_Q[1]:.1%} quantiles of read / natural over {len(qs)} 13C lines")
    rng["by_height"] = [dict(h=round(10 ** float(x), 1), **dict(zip(("lo", "med", "hi"),
                                                                  [round(v, 4) for v in range_at(rng, 10 ** float(x))])))
                        for x in np.quantile(lh, (0.05, 0.25, 0.5, 0.75, 0.95))]
    return rng


def range_at(rng: dict | None, h: float) -> tuple[float, float, float]:
    """(lo, centre, hi) of read / natural for a line of median height h (counts): the read of the
    batch's 13C lines at that height (`read_range`, module note). A fallback model, or no usable
    height, gives the batch-wide values."""
    if rng is None:
        return 1.0 / RATIO_X, C13_BIAS, RATIO_X
    if rng.get("model") != "height" or h is None or not np.isfinite(h) or h <= 0:
        return float(rng["lo"]), float(rng["med"]), float(rng["hi"])
    lh, lq, k = rng["_lh"], rng["_lq"], int(rng["k"])
    idx = np.argsort(np.abs(lh - np.log10(float(h))), kind="mergesort")[:k]
    v = lq[idx]
    c = float(np.median(v))
    s = RANGE_MAD * float(np.median(np.abs(v - c)))
    z = float(rng.get("z", RANGE_Z))
    return float(np.exp(c - z * s)), float(np.exp(c)), float(min(np.exp(c + z * s), RANGE_HI_MAX))


def range_record(rng: dict | None) -> dict | None:
    """The model without its arrays (for the JSON records)."""
    return None if rng is None else {k: v for k, v in rng.items() if not k.startswith("_")}


def _bounds(label: str, m_p: float, parent_ion, comp: dict | None = None, rng: dict | None = None,
            q: tuple | None = None):
    """(k_lo, k_hi, where the bound comes from) of the line's ratio to its parent, or None. `q` =
    (lo, centre, hi) of read / natural at the line's height (`range_at`); without it `rng`'s
    batch-wide values (`read_range`), or the fallback."""
    from peaky.batch import timeseries as TS
    if q is not None:
        qlo, qhi = q[0], q[2]
    else:
        qlo, qhi = (rng["lo"], rng["hi"]) if rng else (1.0 / RATIO_X, RATIO_X)
    if isinstance(parent_ion, str) and parent_ion:
        lines = {lab: rel for _d, rel, lab in TS._predicted_lines(parent_ion)}
        if label == "2x13C":
            r1 = lines.get("13C")
            if r1 is None:
                return None
            from peaky.chem import chemistry as C
            n = C.parse_formula(parent_ion.rstrip("+-")).get("C", 0)
            if n < 2:
                return None
            pred = r1 * r1 / 2.0 * (n - 1) / n
        else:
            pred = lines.get(label)
            if pred is None:
                return None
        return pred * qlo, pred * qhi, "parent formula"
    if comp is None:
        return None                                  # no C/H/N/O/S ion at this mass: no bound
    src = f"mass defect ({comp['n']} C/H/N/O/S ions)"
    if label in ("13C", "2x13C"):
        lo, hi = comp["C"]
        if label == "13C":
            return (max(lo, 1) * R13 * qlo, hi * R13 * qhi, src) if hi >= 1 else None
        lo = max(lo, 2)
        return ((lo * (lo - 1) / 2 * R13 ** 2 * qlo, hi * (hi - 1) / 2 * R13 ** 2 * qhi, src)
                if hi >= 2 else None)
    if label == "15N":
        lo, hi = comp["N"]
        return (max(lo, 1) * R15 * qlo, hi * R15 * qhi, src) if hi >= 1 else None
    lo, hi = comp["O"]
    return (max(lo, 1) * R18 * qlo, hi * R18 * qhi, src) if hi >= 1 else None


def _pattern(pk, label: str, m_p: float, h_p: np.ndarray, k: float, w: float, edge: np.ndarray,
             bias: float = C13_BIAS):
    """(state, q, implied carbon count): does the parent's OWN isotope pattern agree with the line
    being its `label` line at ratio k? 'consistent' / 'inconsistent' / 'not detectable' /
    'not testable' (module note)."""
    if label == "13C":
        n = k / (R13 * bias)
        r2 = n * max(n - 1.0, 0.0) / 2.0 * R13 ** 2
        h2, _ = pk.at(m_p + SPACINGS["2x13C"], w)
        E = np.isfinite(h_p) & (h_p * r2 >= EDGE_X * np.nan_to_num(edge, nan=np.inf))
        if int(E.sum()) < MIN_SPECTRA:
            return "not detectable", np.nan, n
        seen = np.isfinite(h2[E])
        q = float(np.median(h2[E][seen] / h_p[E][seen])) / r2 if seen.any() else 0.0
        ok = seen.mean() >= PATTERN_MIN_SHARE and PATTERN_BAND[0] <= q <= PATTERN_BAND[1]
        return ("consistent" if ok else "inconsistent"), q, n
    if label == "2x13C":
        h1, _ = pk.at(m_p + SPACINGS["13C"], w)
        both = np.isfinite(h1) & np.isfinite(h_p)
        if int(both.sum()) < MIN_SPECTRA:
            return "inconsistent", 0.0, np.nan       # no 13C line: there is no 2x13C line either
        n = float(np.median(h1[both] / h_p[both])) / (R13 * bias)
        pred = n * max(n - 1.0, 0.0) / 2.0 * R13 ** 2 * bias        # the 2x13C line reads low like the 13C line
        q = k / pred if pred > 0 else np.inf
        return ("consistent" if PATTERN_BAND[0] <= q <= PATTERN_BAND[1] else "inconsistent"), q, n
    return "not testable", np.nan, np.nan


class _Peaks:
    def __init__(self, ts, spec, n_spec):
        mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
        self.o = np.argsort(mz, kind="mergesort")
        self.mz = mz[self.o]
        self.h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)[self.o]
        self.spec = spec[self.o]
        self.role = CC.object_array(ts["role"])[self.o]
        self.ion = CC.object_array(ts["ion_formula"])[self.o]
        self.tier = CC.object_array(ts["tier"])[self.o]
        self.n_spec = n_spec

    def at(self, m, w):
        a, b = np.searchsorted(self.mz, [m - w, m + w])
        h = np.full(self.n_spec, np.nan)
        idx = np.arange(a, b)
        if len(idx):
            s, hh = self.spec[idx], self.h[idx]
            o = np.lexsort((hh, s))
            idx, s = idx[o], s[o]
            last = np.r_[s[1:] != s[:-1], True]
            h[s[last]] = self.h[idx[last]]
            return h, idx[last]
        return h, idx


def candidates(merged: pd.DataFrame, ts: pd.DataFrame, spec: np.ndarray, hours: np.ndarray, curve, tol, *,
               sigma_ppm: float, common=None, shift: float = 0.0) -> list[dict]:
    """One proposal per (row, spacing) whose parent and bound exist (withdraw / note / kept)."""
    return candidates_multi(merged, ts, spec, hours, curve, tol, sigma_ppm=sigma_ppm, common=common,
                            shifts=(shift,))[shift]


def candidates_multi(merged: pd.DataFrame, ts: pd.DataFrame, spec: np.ndarray, hours: np.ndarray, curve, tol, *,
                     sigma_ppm: float, common=None, shifts=(0.0,), info: dict | None = None) -> dict:
    """{shift: proposals} -- the stamp is indexed once for the true spacings and every decoy. `info`
    (a dict) receives the batch's read / natural range."""
    from peaky.batch import ratiotest as RT
    from peaky.batch import timeseries as TS
    n_spec = len(hours)
    pk = _Peaks(ts, spec, n_spec)
    nf = CC.object_array(ts["neutral_formula"])
    ad = CC.object_array(ts["adduct"])
    h_all = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    mz_all = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    ion_all = CC.object_array(ts["ion_formula"])
    tier_all = CC.object_array(ts["tier"])
    m0 = (CC.object_array(ts["role"]) == "M0") & pd.notna(nf)
    key = pd.Series(CC.pair_keys(nf[m0], ad[m0]))       # == list(zip(...)), one tuple per distinct pair
    grp = pd.DataFrame({"k": key.to_numpy(), "i": np.flatnonzero(m0)}).groupby("k")["i"].apply(np.array)
    res_by = {sh: [] for sh in shifts}
    edge = RT.edges(spec, h_all, n_spec)
    labelled = any("^N" in str(x) for x in pd.unique(ad[m0]))
    comp_cache: dict = {}
    rng = read_range(pk, grp, spec, h_all, mz_all, ion_all, n_spec,
                     lambda m: POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * m)
    if info is not None:
        info["ratio_range"] = rng
    nfw = (merged.set_index(["neutral_formula", "adduct"])["n_files_winner"].to_dict()
           if "n_files_winner" in merged.columns else {})
    for (n, a), rows in grp.items():
        if len(rows) < MIN_SPECTRA:
            continue
        hR = np.full(n_spec, np.nan)
        hR[spec[rows]] = h_all[rows]
        mR = float(np.median(mz_all[rows]))
        ionR = pd.Series(ion_all[rows]).mode()
        ionR = ionR.iloc[0] if len(ionR) else None
        tierR = pd.Series(tier_all[rows]).mode().iloc[0]
        w = POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * mR
        h_line = float(np.nanmedian(hR))
        qR = (float(rng["lo"]), float(rng["med"]), float(rng["hi"]))   # the withdrawal: the batch-wide range (module note)
        # the own-13C exemption
        own = None
        if isinstance(ionR, str):
            lines = {lab: rel for _d, rel, lab in TS._predicted_lines(ionR)}
            if "13C" in lines:
                h13, _ = pk.at(mR + SPACINGS["13C"], w)
                both = np.isfinite(h13) & np.isfinite(hR)
                if both.sum() >= MIN_SPECTRA:
                    q = float(np.median(h13[both] / hR[both])) / lines["13C"]
                    own = SAT_OWN_13C_BAND[0] <= q <= SAT_OWN_13C_BAND[1]
        for shift, label, d in [(sh, lb, dd) for sh in shifts for lb, dd in SPACINGS.items()]:
            out = res_by[shift]
            mP = mR - (d + shift)
            hP, idx = pk.at(mP, w)
            both = np.isfinite(hP) & np.isfinite(hR)
            if both.sum() < MIN_SPECTRA or np.median(hP[both]) <= np.median(hR[both]):
                continue
            prole = pd.Series(pk.role[idx]).mode()
            prole = prole.iloc[0] if len(prole) else None
            pion = pd.Series(pk.ion[idx]).mode()
            pion = pion.iloc[0] if (len(pion) and prole in ("M0", "reagent")) else None
            ptier = pd.Series(pk.tier[idx]).mode()
            ptier = ptier.iloc[0] if len(ptier) else None
            mPo = float(np.median(pk.mz[idx])) if len(idx) else mP
            comp = None
            if pion is None:
                ck = round(mPo, 4)
                if ck not in comp_cache:
                    comp_cache[ck] = composition_bounds(mPo, "-" if str(a).endswith("-") else "+", w, labelled)
                comp = comp_cache[ck]
            b = _bounds(label, mP, pion, comp, rng, q=qR)
            if b is None:
                continue
            k = float(np.median(hR[both] / hP[both]))
            inb = b[0] <= k <= b[1]
            pat, pq_, nimp = _pattern(pk, label, mPo, hP, k, w, edge, qR[1]) if inb else ("", np.nan, np.nan)
            pat_ok = pat in ("consistent", "not detectable", "not testable")
            st = (RT.proportional(hR, hP, hours, curve, tol, common=common) if (inb and pat_ok)
                  else {"verdict": "out of bound" if not inb else "parent pattern disagrees"})
            if st.get("verdict") == RT.PASS and not tol.in_range(st["beta"], st["se"]):
                # an isotope line against its OWN parent: the slope must lie in the two-sided range of
                # the batch's committed 13C pairs (a line never grows much slower than its parent)
                st["verdict"] = "slope outside the batch's 13C range"
            ok = inb and pat_ok and st.get("verdict") == RT.PASS and not own
            nwin = nfw.get((n, a))
            action = "kept"
            if ok:
                action = "withdraw"
                if (tierR == "Assigned" and nwin is not None and nwin >= PROTECT_FILES
                        and not (prole == "M0" and ptier == "Assigned")):
                    action = "note (Assigned in >= 3 files, parent not an Assigned reading)"
            out.append(dict(neutral_formula=n, adduct=a, tier=tierR, ion_formula=ionR, mz=mR, spacing=label,
                            parent_mz=float(np.median(pk.mz[idx])) if len(idx) else mP, parent_ion=pion,
                            parent_role=prole, k=k, k_lo=b[0], k_hi=b[1], bound_from=b[2], n_implied=nimp,
                            pattern=pat, pattern_q=pq_, n=int(both.sum()), beta=st.get("beta"),
                            se=st.get("se"), f_hour=st.get("f_hour"), verdict=st.get("verdict"), own_13C=own,
                            n_files_winner=nwin, action=action,
                            note=("own 13C line at its carbon count: exempt" if (own and inb) else ""),
                            h_line=h_line, q_lo=qR[0], q_med=qR[1], q_hi=qR[2]))
    return res_by


def measure(merged, ts, spec, hours, curve, tol, *, sigma_ppm, common=None, decoys=True,
            shifts=None) -> tuple[pd.DataFrame, dict]:
    """(table of proposals, record with the decoy counts and the batch switch)."""
    from peaky.batch import nonanalyte as NA
    shifts = NA.clean_offsets(NA.DECOY_DA_WIDE, tuple(SPACINGS.values())) if shifts is None else shifts
    info: dict = {}
    allp = candidates_multi(merged, ts, spec, hours, curve, tol, sigma_ppm=sigma_ppm, common=common,
                            shifts=(0.0,) + (tuple(shifts) if decoys else ()), info=info)
    tab = pd.DataFrame(allp[0.0], columns=COLS)
    n_true = int((tab.action == "withdraw").sum()) if len(tab) else 0
    dh = [sum(1 for p in allp[d] if p["action"] != "kept") for d in shifts] if decoys else []
    g = NA.gate_record(dh, n_true)
    g["ratio_range"] = range_record(info.get("ratio_range"))
    if g["off"] and len(tab):
        tab.loc[tab.action == "withdraw", "action"] = "note (rule off in this batch: decoy rate)"
    return tab, g


def withdraw(merged: pd.DataFrame, tab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(merged without the withdrawn rows, the withdrawn rows' table)."""
    if not len(tab):
        return merged, tab
    w = tab[tab.action == "withdraw"].drop_duplicates(["neutral_formula", "adduct"])
    if not len(w):
        return merged, w
    keys = set(zip(w.neutral_formula, w.adduct))
    drop = np.array([(n, a) in keys for n, a in zip(merged["neutral_formula"], merged["adduct"])])
    return merged[~drop].reset_index(drop=True), w


# ---- X3: isotope lines of a trace, claimed at the trace level -------------------------------
#
# The per-file passes and the stamp leave two kinds of isotope line unknown: (1) fine-structure lines
# of a FORMULATED parent that the stamp does not predict or did not keep (33S, 2H, 17O; lines under
# the stamp's 0.1 % floor; lines that failed its per-spectrum window), and (2) every isotope line of
# a parent that is itself UNASSIGNED (nothing predicts them). Such a line is labelled an isotope line
# of that trace -- an evidence record and an `origin` label, no formula claim for either trace -- when:
#   * POSITION: the unknown trace's median m/z lies within POS_SIGMA sqrt(2) sigma of the parent's
#     median m/z + the spacing (the withdrawal's own window);
#   * RATIO: the median of h_line / h_parent over >= MIN_SPECTRA shared spectra lies in the bound:
#     (1) the formula's predicted ratio for that substitution (n atoms x the natural ratio; only
#     elements in the formula; natural N only); (2) for an unassigned parent, 13C only, the carbon
#     range its mass and mass defect allow (`composition_bounds`) -- each times the batch's read /
#     natural range at the line's height (`range_at`);
#   * PATTERN (13C of an unassigned parent): the parent's own 2x13C line must agree where it is
#     detectable (`_pattern`);
#   * TIME: the ratio test passes (`ratiotest.proportional`, common mode removed) with the slope in
#     the batch's two-sided 13C range; where the parent does not vary enough to test (untestable),
#     the line must be present in >= X3_PRESENCE of the spectra where it is predicted >= 3x the
#     edge (at least MIN_SPECTRA of them). A ratio test that FAILS is never overridden.
# One label per line (the tallest parent it passes at). Each class is gated on its own decoys: the
# same test at the spacing + the relation-clean offsets of nonanalyte.DECOY_DA_WIDE, the class off
# in the batch unless nonanalyte.gate_record's 95 % false-share bound is <= 5 %.
#: (label, spacing Da, element key in the formula, natural heavy / light ratio per atom (IUPAC))
X3_SPACINGS = (("13C", 1.0033548378, "C", 0.010815), ("15N", 0.9970348944, "N", R15),
               ("2H", 1.0062767, "H", 0.000115), ("17O", 1.0042169, "O", 0.000381),
               ("33S", 0.9993878, "S", 0.007896), ("29Si", 0.9995681, "Si", 0.050800),
               ("18O", 2.0042458, "O", 0.002055), ("34S", 1.9957959, "S", 0.044742),
               ("30Si", 1.9968430, "Si", 0.033527), ("37Cl", 1.9970499, "Cl", 0.319960),
               ("81Br", 1.9979535, "Br", 0.972780))
X3_PRESENCE = 0.8                # solvent_trace.SENS_MIN: present in >= 80 % where it must be seen
X3_CLASSES = ("formulated parent", "unassigned parent")
X3_COLS = ["record_id", "evidence_type", "rule", "rule_version", "instrument_class", "subject_kind", "subject_key",
           "mz", "mz_lo", "mz_hi", "reading", "result", "sense", "judged_on", "why_code", "gate_id", "gate_verdict",
           "flags", "class", "spacing", "parent_mz", "parent_ion", "delta_ppm", "k", "k_lo", "k_hi", "bound_from",
           "n_carbon_implied", "pattern", "n_spectra", "path", "beta", "se", "presence_where_predicted", "h_line"]


def _fmt_span(lo: float, hi: float) -> str:
    return f"{lo:.6f}-{hi:.6f}"


class _StampPeaks(_Peaks):
    """`_Peaks.at` over a nonanalyte.Stamp (every role), without sorting the batch again."""

    def __init__(self, st):
        self.mz, self.h, self.spec, self.n_spec = st.mz, st.h, st.spec, st.n_spec


def _x3_lines(ion: str, labelled: bool) -> list[tuple]:
    """[(label, spacing, predicted ratio)] of an ion formula's single substitutions (X3_SPACINGS);
    two labels on one unresolvable line (33S / 29Si 0.18 mDa, 37Cl / 30Si 0.2 mDa) keep the larger."""
    from peaky.chem import chemistry as C
    d = C.parse_formula(str(ion).rstrip("+-"))
    out = []
    for lab, dm, el, r in X3_SPACINGS:
        n = int(d.get(el, 0))
        if n >= 1:
            out.append((lab, dm, n * r))
    keep = []
    for x in sorted(out, key=lambda t: -t[2]):
        if all(abs(x[1] - y[1]) > 0.0005 for y in keep):
            keep.append(x)
    return sorted(keep, key=lambda t: t[1])


def trace_lines(st, ts: pd.DataFrame, spec: np.ndarray, n_spec: int, hours, curve, tol, *, sigma_ppm: float,
                common=None, decoys: bool = True) -> tuple[list[dict], dict, pd.DataFrame]:
    """X3 (note above): (proposals in nonanalyte's format, {class: gate record}, evidence records of
    the labelled lines). Reads the stamp `st` as the earlier rules left it (unknown and unlabelled
    traces are candidates)."""
    from peaky.batch import nonanalyte as NA
    from peaky.batch import ratiotest as RT
    U = NA.Traces(st, st.unknown & ~st.labelled)
    h_all = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    mz_all = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    role = CC.object_array(ts["role"])
    ion_all = CC.object_array(ts["ion_formula"])
    nf = CC.object_array(ts["neutral_formula"]) if "neutral_formula" in ts.columns else ion_all
    ad = CC.object_array(ts["adduct"]) if "adduct" in ts.columns else np.full(len(ts), None, object)
    m0 = (role == "M0") & pd.notna(ion_all)
    pk = _StampPeaks(st)
    edge = RT.edges(spec, h_all, n_spec)
    labelled = any("^N" in str(x) for x in pd.unique(ad[m0]))
    sign = "-" if np.mean([str(x).endswith("-") for x in ion_all[m0]] or [0.0]) > 0.5 else "+"
    wf = lambda m: POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * m
    # the batch's read / natural model (the same as the withdrawal's)
    key = pd.Series(CC.pair_keys(nf[m0], ad[m0]))       # == list(zip(...)), one tuple per distinct pair
    grp = (pd.DataFrame({"k": key.to_numpy(), "i": np.flatnonzero(m0)}).groupby("k")["i"].apply(np.array)
           if m0.any() else {})
    rng = read_range(pk, grp, spec, h_all, mz_all, ion_all, n_spec, wf)
    # formulated parents: one per ion formula, the tallest M0 peak per spectrum
    fpar = []
    if m0.any():
        for ion, rows in pd.DataFrame({"ion": ion_all[m0], "i": np.flatnonzero(m0)}).groupby("ion")["i"]:
            rows = rows.to_numpy()
            if len(np.unique(spec[rows])) < MIN_SPECTRA:
                continue
            hp = np.full(n_spec, np.nan)
            o = np.argsort(h_all[rows], kind="mergesort")
            hp[spec[rows[o]]] = h_all[rows[o]]          # the tallest wins (written last)
            fpar.append((float(np.median(mz_all[rows])), str(ion), hp, _x3_lines(str(ion), labelled)))
    ser_cache: dict = {}

    def ser(i):
        if i not in ser_cache:
            ser_cache[i] = U.series(i)
        return ser_cache[i]

    comp_cache: dict = {}

    def test(i_l, mP, hP, ion, lab, dm, pred, shift):
        """One (line, parent, spacing) at `shift`: a dict, or None when not a candidate."""
        hL, pL = ser(i_l)
        both = np.isfinite(hL) & np.isfinite(hP)
        if both.sum() < MIN_SPECTRA or np.nanmedian(hP[both]) <= np.nanmedian(hL[both]):
            return None
        k = float(np.median(hL[both] / hP[both]))
        h_line = float(np.nanmedian(hL))
        q = range_at(rng, h_line)
        w = wf(mP)
        if ion is not None:
            b = (pred * q[0], pred * q[2], "parent formula")
        else:
            ck = round(mP, 4)
            if ck not in comp_cache:
                comp_cache[ck] = composition_bounds(mP, sign, w, labelled)
            b = _bounds("13C", mP, None, comp_cache[ck], q=q)
        r = dict(i=i_l, k=k, n=int(both.sum()), h_line=h_line, pos=pL, hL=hL, lab=lab, mP=mP, ion=ion,
                 delta_ppm=(float(U.mz[i_l]) - (mP + dm + shift)) / (mP + dm) * 1e6, accepted=False,
                 k_lo=b[0] if b else np.nan, k_hi=b[1] if b else np.nan, bound_from=b[2] if b else "no bound",
                 pattern="", nimp=np.nan, beta=np.nan, se=np.nan, path="", pres=np.nan, verdict="")
        if b is None or not (b[0] <= k <= b[1]):
            r["verdict"] = "out of bound" if b else "no bound (outside the C/H/N/O/S space)"
            return r
        if ion is None:
            pat, _q, nimp = _pattern(pk, "13C", mP, hP, k, w, edge, q[1])
            r.update(pattern=pat, nimp=nimp)
            if pat == "inconsistent":
                r["verdict"] = "parent pattern disagrees"
                return r
        elif lab == "13C":
            r["nimp"] = k / (R13 * q[1])
        stt = RT.proportional(hL, hP, hours, curve, tol, common=common)
        r.update(beta=stt.get("beta"), se=stt.get("se"))
        if stt.get("verdict") == RT.PASS:
            if not tol.in_range(stt["beta"], stt["se"]):
                r["verdict"] = "slope outside the batch's 13C range"
                return r
            r.update(path="ratio test", accepted=True, verdict="PASS")
            return r
        if stt.get("verdict") != RT.UNTESTABLE:
            r["verdict"] = f"ratio test {stt.get('verdict')}"
            return r
        E = np.isfinite(hP) & (hP * k >= EDGE_X * np.nan_to_num(edge, nan=np.inf))
        if int(E.sum()) < MIN_SPECTRA:
            r["verdict"] = "untestable, too few spectra where the line must be seen"
            return r
        pres = float(np.isfinite(hL[E]).mean())
        r.update(pres=pres, path="presence where predicted (parent too flat for the ratio test)")
        r["accepted"] = pres >= X3_PRESENCE
        r["verdict"] = f"present in {pres:.0%} where predicted" + ("" if r["accepted"] else f" < {X3_PRESENCE:.0%}")
        return r

    def run(shift):
        """{class: {line: best accepted result}}, and every tested result at shift 0."""
        best = {c: {} for c in X3_CLASSES}
        tested = []
        if not len(U.mz):
            return best, tested
        jobs = []
        for mP, ion, hP, lines in fpar:
            for lab, dm, pred in lines:
                jobs.append(("formulated parent", mP, hP, ion, lab, dm, pred))
        for ip in range(len(U.mz)):
            jobs.append(("unassigned parent", float(U.mz[ip]), None, None, "13C", SPACINGS["13C"], ip))
        for cls, mP, hP, ion, lab, dm, extra in jobs:
            t = mP + dm + shift
            for i_l in U.near(t, wf(t)):
                if cls == "unassigned parent":
                    if i_l == extra:
                        continue
                    hP_, _p = ser(extra)
                    r = test(i_l, mP, hP_, None, lab, dm, None, shift)
                else:
                    r = test(i_l, mP, hP, ion, lab, dm, extra, shift)
                if r is None:
                    continue
                r["cls"] = cls
                if shift == 0.0:
                    tested.append(r)
                if r["accepted"]:
                    old = best[cls].get(i_l)
                    hp_new = np.nanmedian(r["hL"]) / max(r["k"], 1e-12)
                    if old is None or hp_new > np.nanmedian(old["hL"]) / max(old["k"], 1e-12):
                        best[cls][i_l] = r
        # one label per line over both classes: a formulated parent first (it explains more)
        for i_l in list(best["unassigned parent"]):
            if i_l in best["formulated parent"]:
                del best["unassigned parent"][i_l]
        return best, tested

    best0, tested = run(0.0)
    recs, props, erows = {}, [], []
    spac_of = {"formulated parent": tuple(x[1] for x in X3_SPACINGS), "unassigned parent": (SPACINGS["13C"],)}
    offs_of = {c: (NA.clean_offsets(NA.DECOY_DA_WIDE, sp) if decoys else ()) for c, sp in spac_of.items()}
    dec = {d: run(d)[0] for d in sorted(set(offs_of["formulated parent"]) | set(offs_of["unassigned parent"]))}
    for cls in X3_CLASSES:
        offs = offs_of[cls]
        dh = [len(dec[d][cls]) for d in offs]
        g = NA.gate_record(dh, len(best0[cls]))
        g["ratio_range"] = range_record(rng)
        recs[cls] = g
        gid = f"trace_isotope_line.{cls.replace(' ', '_')}"
        for i_l, r in sorted(best0[cls].items()):
            ok = not g["off"]
            par = f"{r['mP']:.4f} ({r['ion'] if r['ion'] else 'no formula'})"
            basis = f"{r['lab']} line of " + (r["ion"] if r["ion"] else "an unassigned trace")
            props.append(dict(rule="trace isotope line", label=f"{r['lab']} line of {par}", ion_formula=None,
                              iso_label=r["lab"], origin="isotopologue", basis=basis, mz_target=float(U.mz[i_l]),
                              pos=r["pos"] if ok else None, presence=float(np.isfinite(r["hL"]).mean()),
                              h_med=float(np.nanmedian(r["hL"])), parent=par, ratio_med=r["k"],
                              ratio_expected=(r["k_lo"] + r["k_hi"]) / 2, judged=r["n"], pass_share=r["pres"],
                              status=(f"labelled ({cls}; {r['path']})" if ok else "class off in this batch (decoy rate)"),
                              accepted=ok, x3_class=cls,
                              note=(f"bound {r['k_lo']:.3g}-{r['k_hi']:.3g} ({r['bound_from']}); {r['verdict']}; "
                                    f"position {r['delta_ppm']:+.2f} ppm")))
            pp = U.pos_of[i_l]
            erows.append({"record_id": f"isotope_line:{_fmt_span(float(st.mz[pp].min()), float(st.mz[pp].max()))}:1",
                          "evidence_type": "isotope_line", "rule": "trace isotope line", "rule_version": __version__,
                          "instrument_class": "orbitrap", "subject_kind": "trace", "subject_key": "none",
                          "mz": float(U.mz[i_l]), "mz_lo": float(st.mz[pp].min()), "mz_hi": float(st.mz[pp].max()),
                          "reading": "none", "result": "passed", "sense": "confirm", "judged_on": "link",
                          "why_code": "none", "gate_id": gid,
                          "gate_verdict": "accepted" if ok else "rejected", "flags": "none", "class": cls,
                          "spacing": r["lab"], "parent_mz": r["mP"], "parent_ion": r["ion"] or "none",
                          "delta_ppm": r["delta_ppm"], "k": r["k"], "k_lo": r["k_lo"], "k_hi": r["k_hi"],
                          "bound_from": r["bound_from"], "n_carbon_implied": r["nimp"], "pattern": r["pattern"] or "none",
                          "n_spectra": r["n"], "path": r["path"], "beta": r["beta"], "se": r["se"],
                          "presence_where_predicted": r["pres"], "h_line": r["h_line"]})
    # the candidates that were tested and not taken (the table lists them; no record, no label)
    taken = {(c, i) for c in X3_CLASSES for i in best0[c]}
    for r in tested:
        if (r["cls"], r["i"]) in taken and r["accepted"]:
            continue
        par = f"{r['mP']:.4f} ({r['ion'] if r['ion'] else 'no formula'})"
        props.append(dict(rule="trace isotope line", label=f"{r['lab']} line of {par}", ion_formula=None,
                          iso_label=r["lab"], origin="isotopologue", basis=None, mz_target=float(U.mz[r["i"]]),
                          pos=None, presence=float(np.isfinite(r["hL"]).mean()), h_med=float(np.nanmedian(r["hL"])),
                          parent=par, ratio_med=r["k"], judged=r["n"], pass_share=r["pres"],
                          status=("passed, another parent taken" if r["accepted"] else f"not read ({r['verdict']})"),
                          accepted=False, x3_class=r["cls"],
                          note=f"bound {r['k_lo']:.3g}-{r['k_hi']:.3g} ({r['bound_from']})"))
    return props, recs, pd.DataFrame(erows, columns=X3_COLS)
