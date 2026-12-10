"""The batch's ratio test: "this line is a fixed multiple of that line", decided on the
stamped batch time series with the batch's own noise model (the non-analyte rules).

WHY A RATIO, NOT A SLOPE. The first version regressed log h_line on log h_parent (OLS)
and asked for slope 1 within 3 standard errors. On the batch's own committed 13C/12C
pairs -- pairs whose ratio is a constant of nature -- that test failed 58-69 % of the
testable pairs on two Orbitrap batches. Three mechanisms, all measured:

* **Regression dilution.** A flat parent (reagent and background ions vary by 2-5 %)
  carries its own measurement noise in the regressor, so the OLS slope is biased toward
  0 (one 13C line against its 12C line: 0.83 +- 0.02). The standard error measures the
  slope's scatter, not this bias.
* **Over-strict on rich data.** With 200-2,000 spectra the slope's se reaches 0.005, and
  small systematic non-linearities (detector, AGC) fail a 3-se band.
* **Autocorrelation.** Consecutive spectra are not independent; a per-spectrum se is too
  small.

So the test reads the per-spectrum LOG RATIO y = log10(h_line / h_parent) -- the common
injection / AGC noise of one spectrum cancels in it -- and asks whether y depends on
x = log10 h_parent beyond what the parent's own measurement noise forces:

    cov(y, x) / var(x) = (beta - 1) - var_noise(parent) / var(x)

(errors in variables). The second term is the dilution, computed from the noise curve
below, so beta = 1 + slope + var_noise / var(x) is unbiased. Its standard error is a
delete-one-HOUR jackknife (hour blocks carry the autocorrelation). The slope tolerance
is not a constant: it is the 97.5th percentile of |beta - 1| over the batch's OWN
testable 13C/12C pairs (`calibrate`), with 3 se on top. The residual scatter of y is
compared with the noise curve's prediction, again against the 97.5th percentile of that
ratio on the 13C pairs. Presence is not a PASS clause (a weak line the picker drops is
censored, not absent); it is reported.

UNTESTABLE when the parent's dynamic range is too small to estimate beta: fewer than
MIN_SPECTRA usable spectra or MIN_BLOCKS hours, a reliability var_true/var(x) under
MIN_RELIABILITY (the parent's variation is mostly its own noise), or a jackknife se over
SE_MAX. Flatness alone decides nothing.

THE NOISE CURVE. s(h) = sqrt(a^2/h + b^2) is the sd of the log10 ratio of a pair whose
weaker line has height h: a the counting term, b the multiplicative floor. It is measured
once per batch from the 13C/12C pairs of the stamp (a committed M0 and its iso_child 13C
line, same ion formula, same spectrum), each ion's log ratio centred on its own median
(that removes the carbon count), as a 1.4826-MAD per height bin, then fitted by
non-negative least squares on s^2. The fit needs NOISE_MIN_BINS height bins that each
hold NOISE_MIN_IONS distinct ions (the number of PAIRS says nothing: one batch had 6,073
pairs from 4 ions). Otherwise the FALLBACK: b = FALLBACK_B and a from the batch's median
height / (S/N)^2 (counting statistics), recorded with a flag -- never a stop.

COMMON MODE. Sensitivity, ion load and sampling drifts move every ion together; two
unrelated molecules then hold a near-constant ratio and pass any ratio test. So the
parent's variation is read AFTER the batch's common mode (`common_mode`: the median
centred log height of the near-ubiquitous stamped ions), and the ratio must also carry no
slow structure of its own: the hourly F of the log ratio (`hour_f`, between-hour over
within-hour variance) at most the 97.5th percentile of the batch's 13C pairs.

ACCEPTANCE GATE (not met yet; measured on 12 reference batches, cross-validated): FAIL <= 5 %
of the testable 13C pairs and PASS <= 1 % of decoy pairs (a persistent line against an
unrelated persistent line of similar height). Common-mode removal and the hourly F bring the
decoy PASS rate to 0-2.3 %, but the 13C pairs themselves are not proportional often enough:
bright parents compress (beta 1.3-1.7 for the brightest ions), weak 13C lines near the edge
read high, and batches with few bright ions have 2-20 testable pairs to calibrate from. No
batch rule reads this test until the gate holds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from peaky.batch import colcodes as CC

__version__ = "0.1.1"  # whole-column text reads as shared objects (colcodes.object_array); spectrum_index numbers the distinct ids (no per-row id string or Timestamp)

LN10 = np.log(10.0)
MIN_SPECTRA = 30          # neutral_pairs.COVARY_MIN_SPECTRA: the co-variation minimum peaky already uses
MIN_BLOCKS = 6            # hour blocks needed for a jackknife se
SE_MAX = 0.10             # beta must be estimable to +-0.1 (design P5)
MIN_RELIABILITY = 0.5     # var_true / var(x): the parent's variation must be mostly real
EDGE_X = 3.0              # a usable spectrum has the parent at >= 3x its spectrum's edge
TOL_Q = 0.975             # the calibration quantile of |beta-1| and of the residual ratio
TOL_BETA_DEFAULT = 0.10   # when the batch has too few testable 13C pairs to calibrate
TOL_F_DEFAULT = 2.0       # hourly-structure F of the ratio when the batch cannot calibrate it
HOUR_MIN_SPECTRA = 3      # an hour block counts in the F statistic with this many spectra
CAL_MIN_PAIRS = 20        # testable 13C pairs needed to calibrate from the batch
NOISE_BINS = 12           # quantile bins of the weaker height
NOISE_MIN_BINS = 8        # occupied bins needed to fit the curve ...
NOISE_MIN_IONS = 5        # ... each holding this many distinct ions
NOISE_MIN_PAIRS_BIN = 20
NOISE_MIN_PER_ION = 10    # an ion's pairs are centred on its own median: it needs a few
FALLBACK_B = 0.02
B_EXPECTED = (0.005, 0.05)  # a b outside this range is flagged (the model may be wrong), not a stop

PASS, FAIL, UNTESTABLE = "PASS", "FAIL", "untestable"


@dataclass
class NoiseCurve:
    """s(h) = sqrt(a^2/h + b^2): sd of the log10 ratio of a pair whose weaker line is h."""
    a: float
    b: float
    source: str = "fit"               # 'fit' | 'fallback'
    flag: str | None = None
    n_pairs: int = 0
    n_ions: int = 0
    n_bins: int = 0
    bins: list = field(default_factory=list)

    def s(self, h) -> np.ndarray:
        h = np.maximum(np.asarray(h, dtype=float), 1e-9)
        return np.sqrt(self.a ** 2 / h + self.b ** 2)

    def line_var(self, h) -> np.ndarray:
        """Independent log10 variance of ONE line of height h (half the pair floor)."""
        h = np.maximum(np.asarray(h, dtype=float), 1e-9)
        return self.a ** 2 / h + 0.5 * self.b ** 2

    def record(self) -> dict:
        return {"a": round(float(self.a), 5), "b": round(float(self.b), 5), "source": self.source,
                "flag": self.flag, "n_pairs": int(self.n_pairs), "n_ions": int(self.n_ions),
                "n_bins": int(self.n_bins)}


@dataclass
class Tolerance:
    beta: float = TOL_BETA_DEFAULT
    f: float = TOL_F_DEFAULT
    source: str = "default"
    n_pairs: int = 0
    #: the two-sided slope range of the batch's own 13C pairs (their 1 - TOL_Q and TOL_Q quantiles of
    #: beta). The pairs are not symmetric about 1: a bright parent compresses, so its line grows FASTER
    #: (beta 1.1-1.8 is common), never much slower. `beta` (|beta - 1|) spans both tails with the wider
    #: one; a rule whose direction is known (line vs its own parent: isotrace) reads this range instead.
    beta_lo: float | None = None
    beta_hi: float | None = None

    def record(self) -> dict:
        r = {"tol_beta": round(float(self.beta), 4), "tol_f": round(float(self.f), 3),
             "source": self.source, "n_pairs": int(self.n_pairs)}
        if self.beta_lo is not None:
            r.update(beta_lo=round(float(self.beta_lo), 4), beta_hi=round(float(self.beta_hi), 4))
        return r

    def in_range(self, beta: float, se: float) -> bool:
        """beta within the batch's two-sided 13C slope range (3 se on top); with no calibrated range,
        the symmetric tolerance."""
        if self.beta_lo is None:
            return abs(beta - 1.0) <= max(3.0 * se, self.beta)
        return self.beta_lo - 3.0 * se <= beta <= self.beta_hi + 3.0 * se


# ---- the series ----------------------------------------------------------------------

def spectrum_index(ts: pd.DataFrame, *, sample_col: str = "sample_item_id",
                   time_col: str = "datetime_utc") -> tuple[np.ndarray, np.ndarray]:
    """(spec, hours): a spectrum number per ts row (0..n-1, in time order) and the hour of
    each spectrum (float hours since the first). Without timestamps every spectrum is its
    own hour (the jackknife then runs per spectrum)."""
    # one code per distinct id string (`pd.factorize`, first-appearance order, as `pd.unique`): the
    # spectra are numbered over the distinct ids and the rows read their spectrum by code, so no
    # per-row id string and no per-row hash lookup is made (the same numbers as reindexing the ids)
    sid_s = ts[sample_col].astype(str)
    codes, uniq = pd.factorize(sid_s, use_na_sentinel=True)
    if not len(codes) or codes.min() < 0:
        return _spectrum_index_rows(ts, sid_s.to_numpy(), time_col)     # a missing id, no rows: the row path
    ids = pd.Index(np.asarray(uniq, dtype=object), dtype=object)
    if time_col in ts.columns:
        t = pd.to_datetime(ts[time_col], utc=True, errors="coerce")
        # the first stamp per id on the datetime column itself (its object view is one Timestamp per row)
        first = pd.Series(t.to_numpy(), dtype=object).groupby(codes).first() if t.dtype == object else \
            pd.Series(t.array, copy=False).groupby(codes).first()
        first.index = ids[first.index.to_numpy()]
        first = first.sort_index()                       # the ids in sorted order, as a groupby on them
        order = first.sort_values(kind="mergesort").index
        tt = first.reindex(order)
        hours = ((tt - tt.min()).dt.total_seconds() / 3600.0).to_numpy(dtype=float)
        hours = np.where(np.isfinite(hours), hours, np.arange(len(hours), dtype=float))
    else:
        order = ids
        hours = np.arange(len(order), dtype=float)
    idx = pd.Series(np.arange(len(order)), index=order)
    return idx.reindex(ids).to_numpy(dtype=np.int64)[codes], hours


def _spectrum_index_rows(ts: pd.DataFrame, sid: np.ndarray, time_col: str) -> tuple[np.ndarray, np.ndarray]:
    """`spectrum_index` row by row (the ids as a per-row object array): the path for a series with a
    missing sample id, whose rows the reindex leaves without a spectrum, and for an empty one."""
    if time_col in ts.columns:
        t = pd.to_datetime(ts[time_col], utc=True, errors="coerce")
        first = pd.Series(t.to_numpy()).groupby(sid).first()
        order = first.sort_values(kind="mergesort").index
        tt = first.reindex(order)
        hours = ((tt - tt.min()).dt.total_seconds() / 3600.0).to_numpy(dtype=float)
        hours = np.where(np.isfinite(hours), hours, np.arange(len(hours), dtype=float))
    else:
        order = pd.Index(pd.unique(sid))
        hours = np.arange(len(order), dtype=float)
    idx = pd.Series(np.arange(len(order)), index=order)
    return idx.reindex(sid).to_numpy(dtype=np.int64), hours


def series(spec: np.ndarray, height: np.ndarray, mask: np.ndarray, n_spec: int) -> np.ndarray:
    """The per-spectrum height of the peaks in `mask` (the tallest one per spectrum; NaN
    where none)."""
    out = np.full(n_spec, np.nan)
    if mask.any():
        s, h = spec[mask], height[mask]
        o = np.lexsort((h, s))
        s, h = s[o], h[o]
        last = np.r_[s[1:] != s[:-1], True]
        out[s[last]] = h[last]
    return out


def edges(spec: np.ndarray, height: np.ndarray, n_spec: int, q: float = 0.01) -> np.ndarray:
    """The noise edge per spectrum: the q quantile of its picked heights (sideband.EDGE_Q)."""
    e = pd.Series(height).groupby(spec).quantile(q)
    return e.reindex(range(n_spec)).to_numpy(dtype=float)


# ---- the noise curve ------------------------------------------------------------------

C13_SHIFT = 1.0033548378   # 13C - 12C
C13_WIN_FWHM = 0.5         # the 13C line is looked up within half a FWHM (resolution physics) ...
C13_WIN_PPM = 3.0          # ... or this many ppm without a width model


def c13_pairs(ts: pd.DataFrame, spec: np.ndarray, *, resolution=None) -> pd.DataFrame:
    """[spec, ion, h12, h13]: the batch's 13C/12C pairs -- every committed M0 peak with an
    ion formula, and the tallest peak in the same spectrum at its m/z + 1.00335 within half
    a FWHM that no OTHER ion owns (unstamped, or stamped as this ion's own 13C line). A slot
    held by another reading, a reagent or an artifact is skipped (no other stamp on the
    slot)."""
    role = CC.object_array(ts["role"])
    ion = CC.object_array(ts["ion_formula"])
    lab = CC.object_array(ts["iso_label"]) if "iso_label" in ts.columns else np.full(len(ts), None, object)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    m0 = np.flatnonzero((role == "M0") & pd.notna(ion) & np.isfinite(mz) & (h > 0))
    cols = ["spec", "ion", "h12", "h13"]
    if not len(m0):
        return pd.DataFrame(columns=cols)
    key = spec.astype(float) * 1e4 + mz
    o = np.argsort(key, kind="mergesort")
    ks = key[o]
    tgt = mz[m0] + C13_SHIFT
    if resolution is not None:
        w = C13_WIN_FWHM * (float(resolution.coef) * np.power(tgt, float(resolution.exponent))
                            + float(getattr(resolution, "offset", 0.0) or 0.0))
    else:
        w = tgt * C13_WIN_PPM * 1e-6
    kt = spec[m0].astype(float) * 1e4 + tgt
    lo = np.searchsorted(ks, kt - w, side="left")
    hi = np.searchsorted(ks, kt + w, side="right")
    best = np.full(len(m0), -1, dtype=np.int64)
    for i in np.flatnonzero(hi > lo):
        cand = o[lo[i]:hi[i]]
        r = role[cand]
        own = pd.isna(r) | ((r == "iso_child") & (ion[cand] == ion[m0[i]]) & (lab[cand] == "13C"))
        if not own.all():
            continue            # another ion's stamp on the slot
        best[i] = cand[np.argmax(h[cand])]
    ok = best >= 0
    j = pd.DataFrame({"spec": spec[m0[ok]], "ion": ion[m0[ok]], "h12": h[m0[ok]], "h13": h[best[ok]]})
    j = j[(j.h12 > 0) & (j.h13 > 0)]
    # one pair per (spectrum, ion): the M0 is one-to-one already
    return j.drop_duplicates(["spec", "ion"]).reset_index(drop=True)


def noise_curve(pairs: pd.DataFrame, *, height_sn: tuple | None = None) -> NoiseCurve:
    """Fit s(h) on the 13C/12C pairs (`c13_pairs`); `height_sn` = (heights, s/n) of the
    batch's peaks for the fallback's counting term."""
    j = pairs.copy()
    n_pairs_all = len(j)
    if len(j):
        j["lr"] = np.log10(j.h13 / j.h12)
        cnt = j.groupby("ion").lr.transform("size")
        j = j[cnt >= NOISE_MIN_PER_ION].copy()
    rows = []
    if len(j):
        med = j.groupby("ion").lr.transform("median")
        j["lr"] = j.lr - med
        # the weaker line's height PREDICTED from the strong line and the ion's own median
        # ratio: binning on the observed weak height would select its downward fluctuations
        hw = np.minimum(j.h12.to_numpy(), j.h12.to_numpy() * 10 ** med.to_numpy())
        j["hw"] = hw
        q = np.unique(np.quantile(hw, np.linspace(0, 1, NOISE_BINS + 1)))
        for lo, hi in zip(q[:-1], q[1:]):
            s = j[(j.hw >= lo) & (j.hw < hi if hi < q[-1] else j.hw <= hi)]
            if len(s) >= NOISE_MIN_PAIRS_BIN and s.ion.nunique() >= NOISE_MIN_IONS:
                mad = 1.4826 * float(np.median(np.abs(s.lr - s.lr.median())))
                rows.append((float(np.sqrt(lo * hi)) if lo > 0 else float(hi), mad, int(s.ion.nunique()), len(s)))
    n_ions = int(j.ion.nunique()) if len(j) else 0
    if len(rows) >= NOISE_MIN_BINS:
        from scipy.optimize import nnls
        H = np.array([r[0] for r in rows])
        S = np.array([r[1] for r in rows])
        A = np.c_[1.0 / H, np.ones_like(H)]
        w = 1.0 / np.maximum(S ** 2, 1e-12)            # relative least squares on s^2
        coef, _ = nnls(A * w[:, None], S ** 2 * w)
        a, b = float(np.sqrt(max(coef[0], 0.0))), float(np.sqrt(max(coef[1], 0.0)))
        flag = None
        if not (B_EXPECTED[0] <= b <= B_EXPECTED[1]):
            flag = f"b={b:.4f} outside {B_EXPECTED[0]}-{B_EXPECTED[1]}"
        return NoiseCurve(a=a, b=b, source="fit", flag=flag, n_pairs=len(j), n_ions=n_ions,
                          n_bins=len(rows), bins=[(round(r[0], 1), round(r[1], 5), r[2], r[3]) for r in rows])
    # fallback: counting statistics from the batch's own S/N (var ln h = h / SN^2 / h)
    a = 0.05
    if height_sn is not None:
        hh, sn = (np.asarray(x, dtype=float) for x in height_sn)
        ok = np.isfinite(hh) & np.isfinite(sn) & (sn > 0) & (hh > 0)
        if ok.any():
            a = float(np.sqrt(np.median(hh[ok] / sn[ok] ** 2))) / LN10
    return NoiseCurve(a=a, b=FALLBACK_B, source="fallback",
                      flag=f"fallback: {len(rows)} height bins with >= {NOISE_MIN_IONS} ions "
                           f"(need {NOISE_MIN_BINS}); {n_pairs_all} pairs, {n_ions} ions",
                      n_pairs=n_pairs_all, n_ions=n_ions, n_bins=len(rows),
                      bins=[(round(r[0], 1), round(r[1], 5), r[2], r[3]) for r in rows])


# ---- the test -------------------------------------------------------------------------

def _fit(x, y, blocks, vnoise):
    """EIV-corrected beta and its delete-one-block jackknife se. Returns (beta, se, slope,
    resid, reliability)."""
    vx = float(np.var(x))
    if vx <= 0:
        return np.nan, np.inf, np.nan, None, 0.0
    cxy = float(np.mean((x - x.mean()) * (y - y.mean())))
    slope = cxy / vx
    beta = 1.0 + slope + vnoise / vx
    rel = max(0.0, 1.0 - vnoise / vx)
    resid = y - (y.mean() + slope * (x - x.mean()))
    ub, inv = np.unique(blocks, return_inverse=True)
    nb = len(ub)
    if nb < 2:
        return beta, np.inf, slope, resid, rel
    # block sums for a fast jackknife
    n_b = np.bincount(inv, minlength=nb).astype(float)
    sx = np.bincount(inv, x, nb)
    sy = np.bincount(inv, y, nb)
    sxx = np.bincount(inv, x * x, nb)
    sxy = np.bincount(inv, x * y, nb)
    N, SX, SY, SXX, SXY = n_b.sum(), sx.sum(), sy.sum(), sxx.sum(), sxy.sum()
    vn_tot = vnoise * N
    n_ = N - n_b
    mx = (SX - sx) / n_
    my = (SY - sy) / n_
    vxj = (SXX - sxx) / n_ - mx ** 2
    cj = (SXY - sxy) / n_ - mx * my
    with np.errstate(divide="ignore", invalid="ignore"):
        bj = 1.0 + cj / vxj + (vn_tot / N) / vxj
    bj = bj[np.isfinite(bj)]
    if len(bj) < 2:
        return beta, np.inf, slope, resid, rel
    se = float(np.sqrt((len(bj) - 1) / len(bj) * np.sum((bj - bj.mean()) ** 2)))
    return beta, se, slope, resid, rel


def common_mode(spec: np.ndarray, height: np.ndarray, ion, n_spec: int, *, min_presence: float = 0.9) -> np.ndarray:
    """The batch's common-mode factor per spectrum (log10): the median over the near-ubiquitous
    stamped ions (present in >= min_presence of the spectra) of each ion's log height centred on
    its own median. Sensitivity, ion load and sampling drifts move every ion together; that
    shared variation says nothing about a line's origin, so the ratio test reads the parent's
    variation AFTER it (`statistics(common=...)`). NaN-free (0 where nothing is known)."""
    ion = np.asarray(ion, dtype=object)
    ok = pd.notna(ion) & np.isfinite(height) & (height > 0)
    if not ok.any():
        return np.zeros(n_spec)
    d = pd.DataFrame({"ion": ion[ok], "spec": spec[ok], "lh": np.log10(height[ok])})
    d = d.groupby(["ion", "spec"]).lh.max().reset_index()
    pres = d.groupby("ion").spec.size() / max(n_spec, 1)
    d = d[d.ion.isin(pres[pres >= min_presence].index)]
    if not len(d):
        return np.zeros(n_spec)
    d["c"] = d.lh - d.groupby("ion").lh.transform("median")
    cm = d.groupby("spec").c.median().reindex(range(n_spec)).to_numpy(dtype=float)
    return np.nan_to_num(cm, nan=0.0)


def statistics(h_line, h_par, hours, curve: NoiseCurve, *, edge=None, free=False, common=None) -> dict:
    """The raw numbers of the ratio test (no verdict): n, n_blocks, beta, se, reliability,
    k (median ratio), s_res, res_x (residual sd over the noise curve's), presence."""
    hl = np.asarray(h_line, dtype=float)
    hp = np.asarray(h_par, dtype=float)
    ok = np.isfinite(hl) & np.isfinite(hp) & (hl > 0) & (hp > 0)
    if edge is not None:
        ok &= hp >= EDGE_X * np.nan_to_num(np.asarray(edge, dtype=float), nan=0.0)
    n = int(ok.sum())
    par_ok = np.isfinite(hp) & (hp > 0)
    presence = float(np.isfinite(hl[par_ok]).mean()) if par_ok.any() else np.nan
    out = {"n": n, "presence": presence}
    if n < MIN_SPECTRA:
        return out
    x = np.log10(hp[ok])
    y = np.log10(hl[ok]) - (0.0 if free else x)
    if common is not None and not free:
        # the parent's OWN variation: the batch's common mode removed (`common_mode`); the
        # ratio y is unchanged by it, the regressor and its reliability are not. (A power law
        # is not a ratio: the common mode does not cancel in log h_line, so the free fit
        # reads the raw series.)
        x = x - np.asarray(common, dtype=float)[ok]
    blocks = np.floor(np.asarray(hours, dtype=float)[ok]).astype(np.int64)
    vnoise = float(np.mean(curve.line_var(hp[ok])))
    if free:
        # beta of log h_line on log h_parent, EIV-corrected (the power law of a harmonic)
        vx = float(np.var(x))
        b0, se, slope, resid, rel = _fit(x, y - x, blocks, vnoise) if vx > 0 else (np.nan, np.inf, np.nan, None, 0)
        beta = b0
    else:
        beta, se, slope, resid, rel = _fit(x, y, blocks, vnoise)
    s_pred = float(np.sqrt(np.mean(curve.s(np.minimum(hl[ok], hp[ok])) ** 2)))
    s_res = float(np.std(resid)) if resid is not None else np.nan
    # hourly structure of the ratio (beta = 1), or of the power-law residual (free beta)
    out["f_hour"] = hour_f(resid if (free and resid is not None) else np.log10(hl[ok]) - np.log10(hp[ok]), blocks)
    out.update(n_blocks=int(len(np.unique(blocks))), beta=float(beta), se=float(se), reliability=float(rel),
               k=float(10 ** np.median(np.log10(hl[ok]) - np.log10(hp[ok]))), s_res=s_res,
               res_x=float(s_res / s_pred) if s_pred > 0 else np.nan)
    return out


def hour_f(y: np.ndarray, blocks: np.ndarray) -> float:
    """Between-hour over within-hour variance of the log ratio y (one-way ANOVA F, hours with
    >= HOUR_MIN_SPECTRA spectra): ~1 when the ratio is constant up to its spectrum-to-spectrum
    noise, large when it carries slow structure of its own (two molecules with different
    histories). NaN with fewer than MIN_BLOCKS usable hours."""
    d = pd.DataFrame({"b": blocks, "y": y}).groupby("b").y.agg(["mean", "var", "size"])
    d = d[d["size"] >= HOUR_MIN_SPECTRA]
    if len(d) < MIN_BLOCKS:
        return float("nan")
    within = float(np.average(d["var"], weights=d["size"] - 1))
    if within <= 0:
        return float("nan")
    return float(d["mean"].var() / (within / d["size"].mean()))


def verdict(st: dict, tol: Tolerance, *, beta_range: tuple | None = None) -> str:
    """PASS / FAIL / untestable from `statistics`. `beta_range` (lo, hi) replaces the
    beta = 1 clause (a harmonic's amplitude is a power law of its parent's)."""
    if st.get("n", 0) < MIN_SPECTRA or "beta" not in st:
        return UNTESTABLE
    if st["n_blocks"] < MIN_BLOCKS or st["reliability"] < MIN_RELIABILITY or not np.isfinite(st["se"]) \
            or st["se"] > SE_MAX:
        return UNTESTABLE
    if beta_range is not None:
        ok_b = beta_range[0] - 3 * st["se"] <= st["beta"] <= beta_range[1] + 3 * st["se"]
    else:
        ok_b = abs(st["beta"] - 1.0) <= max(3.0 * st["se"], tol.beta)
    f = st.get("f_hour", np.nan)
    ok_r = (not np.isfinite(f)) or f <= tol.f
    return PASS if (ok_b and ok_r) else FAIL


def proportional(h_line, h_par, hours, curve: NoiseCurve, tol: Tolerance, *, edge=None, common=None) -> dict:
    """The one test of "h_line is a fixed multiple of h_par" (module note):
    {verdict, beta, se, k, s_res, res_x, n, n_blocks, reliability, presence}."""
    st = statistics(h_line, h_par, hours, curve, edge=edge, common=common)
    st["verdict"] = verdict(st, tol)
    return st


def power_law(h_line, h_par, hours, curve: NoiseCurve, tol: Tolerance, *, edge=None, common=None,
              beta_range: tuple = (0.5, 16.0)) -> dict:
    """h_line = k * h_par^beta with beta free in `beta_range` and the residual at the noise
    floor (a harmonic: its amplitude is not linear in its parent's)."""
    st = statistics(h_line, h_par, hours, curve, edge=edge, free=True, common=common)
    st["verdict"] = verdict(st, tol, beta_range=beta_range)
    return st


def calibrate(stats_rows: list[dict]) -> Tolerance:
    """The batch's tolerances from the `statistics` of its own 13C/12C pairs: the TOL_Q
    quantile of |beta - 1| and of the hourly F over the testable ones."""
    rows = [r for r in stats_rows if "beta" in r and r["n_blocks"] >= MIN_BLOCKS
            and r["reliability"] >= MIN_RELIABILITY and np.isfinite(r["se"]) and r["se"] <= SE_MAX
            and np.isfinite(r.get("f_hour", np.nan))]
    if len(rows) < CAL_MIN_PAIRS:
        return Tolerance(source=f"default ({len(rows)} testable 13C pairs < {CAL_MIN_PAIRS})", n_pairs=len(rows))
    db = np.array([abs(r["beta"] - 1.0) for r in rows])
    bb = np.array([r["beta"] for r in rows])
    fx = np.array([r["f_hour"] for r in rows])
    return Tolerance(beta=float(np.quantile(db, TOL_Q)), f=float(max(np.quantile(fx, TOL_Q), 1.0)),
                     source="13C pairs", n_pairs=len(rows), beta_lo=float(np.quantile(bb, 1.0 - TOL_Q)),
                     beta_hi=float(np.quantile(bb, TOL_Q)))


def c13_statistics(ts: pd.DataFrame, spec: np.ndarray, hours: np.ndarray, curve: NoiseCurve,
                   edge: np.ndarray | None = None, *, min_spectra: int = MIN_SPECTRA,
                   pairs: pd.DataFrame | None = None, resolution=None, common=None) -> pd.DataFrame:
    """One `statistics` row per committed ion with a 13C line in >= min_spectra spectra."""
    n_spec = len(hours)
    pr = c13_pairs(ts, spec, resolution=resolution) if pairs is None else pairs
    rows = []
    for ion, g in pr.groupby("ion"):
        if len(g) < min_spectra:
            continue
        h12 = np.full(n_spec, np.nan)
        h13 = np.full(n_spec, np.nan)
        h12[g.spec.to_numpy()] = g.h12.to_numpy()
        h13[g.spec.to_numpy()] = g.h13.to_numpy()
        st = statistics(h13, h12, hours, curve, edge=edge, common=common)
        st["ion"] = ion
        # the parent's and the line's typical heights: the bright-parent compression (beta > 1
        # for the brightest parents) and the weak-line bias (13C lines near the edge read high)
        st["h12_med"] = float(g.h12.median())
        st["h13_med"] = float(g.h13.median())
        rows.append(st)
    return pd.DataFrame(rows)
