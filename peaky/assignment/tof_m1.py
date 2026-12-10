"""The M+1 line of a TOF-class run: its full-formula prediction, the run's own height-dependent model of how
high a true line reads, the one-sided 13C carbon clamp that reads it, and the minor-line verdicts the local
scorer asks for.

Why a TOF needs its own reading. On an Orbitrap the 13C line is one resolved line and the 13C carbon clamp
(iso_response.contradicts) reads its height against R13C x n_c in both directions. On a TOF at R ~ 4-30k three
things break that:

* everything at nominal +1 is one line: 13C (+1.00335), 15N (-6.3 mDa from it), 17O (+0.9), 2H (+2.9), 33S
  (-4.0). A high-O nitrate cluster carries ~1 % absolute of non-carbon M+1 (C10H14O9 [M+NO3]-: N1, O12, H14),
  so a true C10 reads ~C10.9 against 13C alone. `m1_ratio` is the whole nominal +1 share.
* the line reads HIGH, and more so the dimmer it is: the TOF picker subtracts no baseline (an additive floor
  under every weak line) and the RO2 / +H neighbour 4.47 mDa above the 13C position sits inside the same
  peak. Measured as observed / full-formula prediction over every committed M0 with a peak at +1.00336
  (children and unclaimed satellites alike) on three TOF benches -- two field reagents and a chamber
  nitrate -- the median falls from 3-4x where the expected line is a few times the picker's edge to 1.1x
  where it is ~500x, its 0.75 quantile from ~7x to 1.2x. One multiplicative constant over-relaxes bright
  peaks (where the over-claim monsters live) and under-relaxes dim ones. Every one of 316 13C-ratio clears
  on those benches was in the EXCESS direction; 35 cleared a true chamber product, 21 a reviewed field one.
* the run cannot learn the inflation from its committed 13C children: a child exists only if it passed the
  sweeper's attach cap and its parent the clamp -- a sample truncated by what it calibrates.

So the run fits `fit` ONCE, from a population no clamp or cap has touched (every committed M0 at or above the
height floor with a peak within `audit_sat_ppm` of M+1.00336 that is its own child or unclaimed), before the
pre-pass-4 clamp and never again (a widened attach cap would otherwise feed its own estimate). The model is a
pair of non-increasing curves over x = log10(expected M+1 height / the file's detection edge): the median
reading `med` and the Q_HI quantile `hi`, the CEILING a true line is allowed to read up to. Under MIN_POINTS
points (a chamber file commits a handful of M0s before pass 4) the run reads the PRIOR -- the same curves
pooled over the three benches -- and says so (`source`).

Two readers. `contradicts` (the 13C carbon clamp on a TOF): a DEFICIT beyond the carbon tolerance refutes as
always; an EXCESS refutes only when it is beyond the tolerance AND the line reads above the run's ceiling at
its height -- a bright C11 claim whose M+1 says C16 (1.45x) is still cleared where the ceiling is ~1.2x, a
dim line 2x high is not. `LineJudge` (the local scorer on a TOF) decides when a minor carbon / oxygen
line that is absent or off its prediction is evidence at all, and how far above it a line reads at no cost.
"""
from __future__ import annotations

import math

import numpy as np

from peaky.chem import chemistry as C

D13C = 1.0033548378             # 13C - 12C
DH = 1.00782503207              # one hydrogen: the structural neighbour of a nominal +n line is M0 + n H
R13C = 0.010816                 # 13C / 12C per carbon
#: the nominal +1 share per atom (heavy / light isotope ratio): 13C, 2H, 15N, 17O, 33S, 29Si. A TOF blends
#: every one of them into the 13C line. '^N' (an enriched 15N label) adds none: its light impurity sits at -1.
M1_PER_ATOM = {"C": R13C, "H": 0.000115, "N": 0.003654, "O": 0.000381, "S": 0.0079, "Si": 0.0507}
MIN_C = 4                       # an M0 enters the population from this carbon count (a line worth reading)
MIN_POINTS = 12                 # points a run's own model needs; else the PRIOR
BIN = 0.5                       # log10 bin width of x
MIN_PER_BIN = 4                 # a sparser bin joins the next one (the bright tail forms a knot of its own)
Q_HI = 0.75                     # the ceiling: this quantile of a bin's readings
RATIO_FLOOR = 1.0               # the ceiling never sits under the prediction (a line at its share is no excess)
RATIO_CAP = 12.0                # ... nor above this (a reading beyond is another species, not the floor)
Y_MAX = 50.0                    # a population point reading beyond this is not the M0's line at all: dropped
#: the PRIOR: per-bin median / 0.75 quantile of observed over full-formula M+1, made non-increasing (weighted
#: PAVA); x = log10(expected M+1 height / detection edge) at the bin centres (the end bins open). Provenance:
#: `population` over three TOF benches (two field reagents, one chamber nitrate; 114 files, n = 1483) as the
#: `tof_m1` stage sees it -- the M0s committed by pass 3, with every 13C-ratio clear of a pass 1-3 claim put back
#: as its M0 (the claim parsed from the clear's commentary), so neither the clamp nor the attach cap has
#: truncated it -- rebuilt from the benches' final ledgers. Bin counts 67 / 335 / 291 / 256 / 231 / 303; the
#: chamber bench gives 58 of the points, so the curves are mostly the field's. The final-ledger population of
#: the same benches reads looser bright (0.75 quantile 1.58x at x 2.25, 3.4x at 1.75): pass 4 onward commits
#: dimmer, more blended M0s. A fallback, not a measurement: a run with MIN_POINTS points of its own reads those.
PRIOR = {"x": [0.25, 0.75, 1.25, 1.75, 2.25, 2.75],
         "med": [4.72, 3.25, 3.25, 1.45, 1.14, 1.06],
         "hi": [9.19, 6.17, 6.17, 2.98, 1.29, 1.16]}
#: a minor line's structural neighbour (M0 + n H, the RO2 / homologue position) is unresolved from it within
#: this many FWHM: the +H radical 4.47 mDa above 13C, the +H2 homologue 11.4 mDa above 18O (0.35 FWHM at
#: R ~ 10k, m/z 330)
NEIGHBOUR_FWHM = 0.5
#: the TOF picker fits one nominal mass greedily and stops at a 10 % residual (postprocess.TOF_SAT_RESIDUAL):
#: a line expected under this share of the tallest OTHER peak within +-0.5 Da can be hidden by it
PICKER_RESIDUAL = 0.10
NOMINAL_HALF_DA = 0.5


def m1_ratio(counts_or_formula) -> float:
    """The whole nominal +1 share of an ion (M+1 / M0, first order): 13C + 2H + 15N + 17O + 33S + 29Si."""
    cnt = counts_or_formula if isinstance(counts_or_formula, dict) else C.parse_formula(str(counts_or_formula))
    return float(sum(M1_PER_ATOM.get(el, 0.0) * n for el, n in cnt.items() if n > 0))


def carbon_read(counts_or_formula, h0: float, h_sat: float) -> float:
    """The carbon count the M+1 line reads once the formula's own non-carbon +1 share is taken off."""
    cnt = counts_or_formula if isinstance(counts_or_formula, dict) else C.parse_formula(str(counts_or_formula))
    other = m1_ratio(cnt) - M1_PER_ATOM["C"] * cnt.get("C", 0)
    return (h_sat / h0 - other) / R13C


def x_of(pred: float, h0: float, edge: float | None) -> float | None:
    """x = log10(the expected M+1 height / the detection edge); None where either is unknown."""
    if not (edge and edge > 0 and pred > 0 and h0 and h0 > 0):
        return None
    return math.log10(pred * h0 / edge)


def _pava_down(y, w):
    """Weighted pool-adjacent-violators: the non-INCREASING fit of y (a brighter line never reads higher)."""
    from peaky.assignment.iso_response import _pava
    return [-v for v in _pava([-float(v) for v in y], w)]


def _curve(model: dict | None, key: str, x: float | None) -> float:
    m = model or PRIOR
    xs, ys = m["x"], m[key]
    if x is None or not np.isfinite(x):
        return float(ys[-1])              # unknown height: the brightest knot (the strictest reading)
    return float(np.interp(x, xs, ys))    # held flat beyond either end


def ceiling(model: dict | None, x: float | None) -> float:
    """How high (observed / full-formula prediction) a true M+1 line may read at x: the model's `hi` curve
    (the PRIOR without a model; the brightest knot where x is unknown)."""
    return _curve(model, "hi", x)


def typical(model: dict | None, x: float | None) -> float:
    """The model's median reading at x."""
    return _curve(model, "med", x)


def prior_record() -> dict:
    return {"source": "prior", "n": 0, "x": list(PRIOR["x"]), "med": list(PRIOR["med"]),
            "hi": list(PRIOR["hi"]), "q_hi": Q_HI}


def population(ledger, cfg, *, edge: float | None) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) over the fixed population: every committed M0 (carbon >= MIN_C; no Si, whose 29Si line
    outweighs the 13C one) whose height clears the satellite floor, with the nearest peak within
    `cfg.audit_sat_ppm` of M0 + 1.00336 that is its own isotope child or unexplained; y = that peak's
    height / (full-formula M+1 x M0 height)."""
    import pandas as pd

    from peaky.assignment import ledger as L

    floor = cfg.audit_floor_cps if cfg.audit_floor_cps is not None else cfg.height_cutoff
    pk = ledger[["peak_id", "mz", "height", "role", "parent_peak_id"]].copy()
    pk["mz"] = pd.to_numeric(pk["mz"], errors="coerce")
    pk["height"] = pd.to_numeric(pk["height"], errors="coerce")
    pk = pk[pk["mz"].notna() & (pk["height"] > 0)].sort_values("mz")
    mz, h = pk["mz"].to_numpy(), pk["height"].to_numpy()
    role, parent, pid = pk["role"].astype(str).to_numpy(), pk["parent_peak_id"].to_numpy(), pk["peak_id"].to_numpy()
    xs, ys = [], []
    for r in ledger[ledger["role"] == L.ROLE_M0].itertuples(index=False):
        cnt = C.parse_formula(str(r.ion_formula))
        if cnt.get("C", 0) < MIN_C or cnt.get("Si", 0):
            continue
        h0 = float(r.height) if r.height == r.height else 0.0
        if not (h0 > 0 and h0 >= floor):
            continue
        t = float(r.mz) + D13C
        a, b = np.searchsorted(mz, [t * (1 - cfg.audit_sat_ppm * 1e-6), t * (1 + cfg.audit_sat_ppm * 1e-6)])
        if b <= a:
            continue
        j = a + int(np.argmin(np.abs(mz[a:b] - t)))
        if not (role[j] == L.ROLE_UNEXPLAINED or (role[j] == L.ROLE_ISO and parent[j] == r.peak_id)):
            continue
        pred = m1_ratio(cnt)
        x = x_of(pred, h0, edge)
        y = h[j] / (pred * h0)
        if x is None or not (0 < y < Y_MAX) or pid[j] == r.peak_id:
            continue
        xs.append(x)
        ys.append(y)
    return np.asarray(xs, float), np.asarray(ys, float)


def fit(ledger, cfg, *, edge: float | None = None) -> dict:
    """The run's M+1 model: {source 'fitted' | 'prior', n, x, med, hi, q_hi, edge}. `edge` defaults to the
    run's detection edge (cfg.noise_edge_cps, else the ledger's own heights). Under MIN_POINTS population
    points the PRIOR curves, with `n` the points the run had."""
    from peaky.assignment.passes.config import noise_edge

    if edge is None:
        edge = getattr(cfg, "noise_edge_cps", None) or noise_edge(ledger["height"].to_numpy(dtype=float))
    xs, ys = population(ledger, cfg, edge=edge)
    out = prior_record()
    out.update(n=int(len(xs)), edge=None if edge is None else float(edge))
    if len(xs) < MIN_POINTS:
        return out
    groups, acc = [], np.zeros(len(xs), bool)
    for lo in np.arange(math.floor(xs.min() / BIN) * BIN, xs.max() + BIN, BIN):
        acc |= (xs >= lo) & (xs < lo + BIN)
        if acc.sum() >= MIN_PER_BIN:
            groups.append(acc)
            acc = np.zeros(len(xs), bool)
    if acc.any():
        if not groups:
            return out
        groups[-1] = groups[-1] | acc
    cw = [float(g.sum()) for g in groups]
    med = _pava_down([float(np.clip(np.median(ys[g]), RATIO_FLOOR, RATIO_CAP)) for g in groups], cw)
    hi = _pava_down([float(np.clip(np.quantile(ys[g], Q_HI), RATIO_FLOOR, RATIO_CAP)) for g in groups], cw)
    hi = [max(a, b) for a, b in zip(hi, med)]          # the ceiling never under the median
    out.update(source="fitted", x=[round(float(xs[g].mean()), 4) for g in groups],
               med=[round(v, 4) for v in med], hi=[round(v, 4) for v in hi])
    return out


def model_for(ledger, cfg, *, log=None) -> dict | None:
    """The run's model on a TOF-class run (cfg.instrument_class 'tof'), fitted from `ledger` on first use and
    kept on cfg.tof_m1_model -- never re-estimated within the run; None on any other run."""
    if getattr(cfg, "instrument_class", None) != "tof":
        return None
    if getattr(cfg, "tof_m1_model", None) is None:
        cfg.tof_m1_model = fit(ledger, cfg)
        if log is not None:
            log(f"[tof-m1] {describe(cfg.tof_m1_model)}")
    return cfg.tof_m1_model


def describe(model: dict | None) -> str:
    """One line for the log and the record."""
    m = model or prior_record()
    knots = ", ".join(f"{10 ** x:.0f}:{md:.2f}/{hi:.2f}" for x, md, hi in zip(m["x"], m["med"], m["hi"]))
    src = (f"fitted on {m['n']} M0s" if m.get("source") == "fitted"
           else f"the prior ({m.get('n', 0)} M0s < {MIN_POINTS})")
    return (f"M+1 model, {src}: observed / full-formula M+1 by expected height in edges "
            f"(median / {Q_HI:g} ceiling) {knots}")


def contradicts(model: dict | None, ion_formula, n_c: int, *, h0: float, h_sat: float, edge: float | None,
                tol: float | None = None) -> tuple[bool, float, str]:
    """The 13C carbon clamp on a TOF: (contradicted, the carbon count read, the note for the commentary).
    `ion_formula`: the ion's formula or its element counts.

    The count is read against the full nominal +1 share (`carbon_read`). A deficit beyond the tolerance
    (max(2.5, 0.35 n_c), the clamp's own) refutes; an excess refutes only beyond the tolerance AND above the
    run's ceiling at the line's height (`ceiling`)."""
    cnt = ion_formula if isinstance(ion_formula, dict) else C.parse_formula(str(ion_formula))
    tol = max(2.5, 0.35 * n_c) if tol is None else tol
    pred = m1_ratio(cnt)
    c_read = carbon_read(cnt, h0, h_sat)
    d = c_read - n_c
    ratio = (h_sat / h0) / pred if pred > 0 else float("inf")
    x = x_of(pred, h0, edge)
    ceil = ceiling(model, x)
    src = (f"fitted n={model['n']}" if model and model.get("source") == "fitted"
           else f"prior, {(model or {}).get('n', 0)} M0s < {MIN_POINTS}")
    if d < -tol:
        return True, c_read, f"TOF: an M+1 deficit, {ratio:.2f}x its full-formula prediction"
    if d > tol and ratio > ceil:
        return True, c_read, (f"TOF: M+1 {ratio:.2f}x its full-formula prediction; the run's M+1 model reads "
                              f"{typical(model, x):.2f}x typical, ceiling {ceil:.2f}x at this height ({src})")
    return False, c_read, ""


class LineJudge:
    """The local scorer's TOF minor-line verdicts for one peak table: built once per scoring call from the
    sample's TOF record ({"resolution": a width model's as_dict or None, "edge": the detection edge,
    "m1": the run's M+1 model or None}) and the table's sorted m/z and heights.

    `verdict(pmz, n_nominal, label, pred, h0, rel_obs, k)` answers for one minor carbon / oxygen line
    whose ratio-test failed or which found no peak: "neutral" (excluded from the score: no evidence either
    way) or "classic" (the score's own reading: an absent line is charged where it should be visible).
      * over-tall (a peak in the window reading above its tolerance): neutral while it reads within its
        `allowance` -- the M+1 up to the run's ceiling at its height (an M+1 well above the model is still
        charged: the over-claim monster), another minor line when its structural neighbour (M0 + n H) sits
        within NEIGHBOUR_FWHM x FWHM of it (the excess may be that neighbour).
      * deficit (a peak reading under its tolerance): neutral only where the picker's dynamic range would
        hide the line (expected under PICKER_RESIDUAL x the tallest other peak at that nominal mass); on a
        resolvable line a deficit is evidence.
      * absent (no peak in the window): neutral where the dynamic range would hide it, or where a picked peak
        within NEIGHBOUR_FWHM x FWHM holds the line merged with an unresolved neighbour (the M+1 within the
        ceiling, as above).
    Without a width model the neighbour tests do not run (no FWHM to judge them by)."""

    def __init__(self, rec: dict, mzs: np.ndarray, hts: np.ndarray):
        from peaky.assignment import evidence as EV

        self.model = rec.get("m1")
        self.edge = rec.get("edge")
        klass, fwhm = EV.instrument(rec.get("resolution"))
        self.fwhm = fwhm if klass == "tof" else None
        self.mzs, self.hts = mzs, hts

    def _near(self, m: float, half: float) -> tuple[int, int]:
        return tuple(np.searchsorted(self.mzs, [m - half, m + half]))

    def unresolved(self, pmz: float, mz0: float, n: int) -> bool:
        if self.fwhm is None or n < 1:
            return False
        return abs(pmz - (mz0 + n * DH)) < NEIGHBOUR_FWHM * float(self.fwhm(pmz))

    def hidden(self, pmz: float, expected_h: float) -> bool:
        """Expected under PICKER_RESIDUAL x the tallest peak within +-0.5 Da that is not the line itself (none
        within NEIGHBOUR_FWHM x FWHM of it; without a width model, none within 1 mDa)."""
        own = NEIGHBOUR_FWHM * float(self.fwhm(pmz)) if self.fwhm is not None else 1e-3
        a, b = self._near(pmz, NOMINAL_HALF_DA)
        if b <= a:
            return False
        m, h = self.mzs[a:b], self.hts[a:b]
        h = h[np.abs(m - pmz) >= own]
        return bool(h.size) and expected_h < PICKER_RESIDUAL * float(np.nanmax(h))

    def merged_peak(self, pmz: float) -> int | None:
        """The tallest picked peak within NEIGHBOUR_FWHM x FWHM of the line (where the merged line went)."""
        if self.fwhm is None:
            return None
        a, b = self._near(pmz, NEIGHBOUR_FWHM * float(self.fwhm(pmz)))
        return None if b <= a else a + int(np.nanargmax(self.hts[a:b]))

    def allowance(self, pmz: float, mz0: float, label: str, pred: float, h0: float) -> float:
        """How high (observed / prediction) a minor line may read at no cost -- the one rule both readers of an
        excess use: the ratio test's matched band (local_scoring scores a line inside it at its prediction,
        and one beyond it on the excess over the allowance only) and the over-tall verdict past it. The M+1:
        the run's ceiling at its height, whatever the width (the model measures the picker's floor and the
        +H neighbour together, as a true line reads them). Another minor line: unlimited beside an
        unresolved structural neighbour, else 1 (any excess is charged)."""
        if str(label) == "13C":
            return ceiling(self.model, x_of(pred, h0, self.edge))
        return math.inf if self.unresolved(pmz, mz0, int(round(pmz - mz0))) else 1.0

    def within_ceiling(self, label: str, pred: float, h0: float, rel: float) -> bool:
        if str(label) != "13C":
            return True
        return rel <= pred * ceiling(self.model, x_of(pred, h0, self.edge))

    def verdict(self, pmz: float, mz0: float, label: str, pred: float, h0: float, rel_obs: float | None) -> str:
        n = int(round(pmz - mz0))
        if rel_obs is not None and rel_obs > pred:                      # over-tall
            return "neutral" if rel_obs <= pred * self.allowance(pmz, mz0, label, pred, h0) else "classic"
        if self.hidden(pmz, pred * h0):                                 # deficit / absent the picker hides
            return "neutral"
        if rel_obs is None and self.unresolved(pmz, mz0, n):            # absent: merged with its neighbour?
            k = self.merged_peak(pmz)
            if k is not None and self.within_ceiling(label, pred, h0, float(self.hts[k]) / h0):
                return "neutral"
        return "classic"
