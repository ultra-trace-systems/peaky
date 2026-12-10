"""The TOF mass axis the evidence windows read: a centre and a spread that follow m/z.

`peaky mass-qc` (batch.massqc) measures a TOF batch against formula-certain
reference ions and, by design, never applies what it finds: its calibrants are
the anchor ions, clean at TOF resolution over a narrow m/z span. That leaves the
evidence scale without a TOF window. On a field nitrate TOF the reference ions sit
near 0 ppm up to m/z ~235 and then climb (+3.5 at m/z 250, +5.3 at 292, +8.5 at
308) while every anchor is below m/z 221, so the anchor-tier verdict is "clean"
and a constant window would be centred on the wrong place exactly where the
organic clusters are.

This module fits that shape from the SAME probe table, over every usable
reference ion (not only the anchors):

  usable   found, occurrence >= MIN_OCC (massqc's usable occurrence), trace sigma <= MAX_SIGMA_PPM,
           |offset| <= MAX_ABS_PPM, its 81Br twin agreeing where it has one,
           not one of the batch's bright ions (BRIGHT_X x the usable median
           height: the reagent ions saturate and read off the analyte axis), and
           not a reagent's own ion however faint (REAGENT_IONS: NO3-, NO2-, NO3-.H2O,
           NO3-.HNO3, NO3-.(HNO3)2, Br-, Br-.H2O, HBr.Br-, with their isotopologues): they
           form in the source, not in the sample flow, and read off the analyte axis
           -- one NO2- at m/z 46, the cleanest trace in the batch, outweighed the
           hinge a field nitrate TOF's thirteen analyte ions agreed on (2 ppm) and
           put a constant 16 ppm on the m/z instead
  model    a constant, or a hinge  c(m) = a + s * max(0, m - m0)  (m0 on a grid),
           the hinge only when it predicts held-out ions better than the
           constant (leave-one-out RMS <= LOO_GAIN x the constant's, or -- 0.5.0 -- the
           same gain on the median absolute leave-one-out error, recorded as
           `selected_by` 'robust LOO': one blended reference ion must not hide a
           rise the others agree on; with >= MIN_IONS ions only) and has at
           least MIN_ABOVE ions above its knee; with MIN_IONS_LINE-MIN_IONS-1 usable
           ions the alternative is a straight line from the first ion, with
           MIN_IONS_FEW-MIN_IONS_LINE-1 a constant only (a cold chamber run's few small acids); every ion weighs 1/trace-sigma^2
           (a noisy trace is a weak or partly blended ion); outliers beyond CLIP_K robust
           sigmas are dropped and the fit repeated (in-instrument small ions and
           blends read several ppm off on a TOF)
  sigma    sigma(m) = max(SIGMA_FLOOR_PPM, 1.4826 MAD of the kept residuals),
           growing by GROWTH_PPM_PER_DA per Da outside the fitted span
  applied  to the m/z (assign_batch._apply_tof_axis) unless its largest centre is
           under MIN_APPLY_PPM or above MAX_APPLY_PPM, or its sigma is above
           MAX_APPLY_SIGMA_PPM: reference ions that scatter that far agree on no axis
  scope    a position above the last (or below the first) kept ion is
           `extrapolated`: the evidence scale gives such a row no level above 5a
           (a level-5 mass must sit in the calibrated window)

Self-calibration (batch.tofselfcal, 0.5.0). The reference list ends near m/z 308 and a cold chamber run sees few
of its ions, so the batch's own persistent peaks may extend the axis: a ladder admits a peak only where exactly one
closed-shell ion composition of the run's context lies inside a window as wide as the axis is uncertain there, and
refits. An ADOPTED self-calibrated axis carries a `form` (FORMS: a constant, a line, the two-parameter flight-time
error A + B/sqrt(m), or that plus C sqrt(m) -- the error of a quadratic term in the sqrt(m/z)-vs-time calibration,
which keeps rising above m/z 400 where A + B/sqrt(m) flattens) with its `coef`; beyond its span it is continued at
its end slope (capped at `slope_cap` ppm/Da) for at most `cont_da` Da and then held. It also carries the levels'
'self-calibrated' scope: the reference span (`ref_first`/`ref_last`, NaN without one), the self-calibrants'
leave-one-out sigma (`self_sigma`) and each self-calibrant's leave-one-out shift (`self_cal`, `self_delta`). A
position inside the fitted span but outside the reference span is calibrated only by the context's formula space:
its window sigma is max(sigma, self_sigma), and it reads `extrapolated` (5a ceiling) unless self_sigma <=
SELF_SCOPE_MAX_SIGMA_PPM -- the held-out self-calibrants measure how well the ladder predicts a peak it did not
use, which is what a level-5 window needs, where a flat 5a cap would hold every such ion at 5a however well the
ladder predicts. A self-calibrant is never judged on its own zero: its levels read it at its leave-one-out error.
An axis that is not adopted is today's record, byte for byte (the new keys appear only on a self-calibrated axis).

On a bromide batch the reagent's own list ends near m/z 193. A dual-reagent
instrument carries NO3- clusters over into its Br- spectra, at the masses of the
nitrate core, so `probe_extra` also probes the nitrate core there; an ion that is
not present simply does not qualify.

Those probe rows also say whether the batch carries the other reagent over at
all (`carryover`): NO3- itself in >= CARRY_MIN_OCC of the spectra and
>= CARRY_MIN_CLUSTERS nitrate clusters of non-reagent neutrals usable for the fit.
The evidence levels then count that reagent's cluster channel (CARRY_ADDUCT) among
an ion's mass competitors (levels.context.build_run_context): a TFA.NO3- line in a
bromide spectrum must not read "unique" because [M+NO3]- is no channel of the
reagent's profile.

Recorded as batch_summary['mass_axis']['tof_axis'] (its `carryover` record with
it) and tables/tof_axis.csv. assign_batch applies the axis to the batch's m/z
(`_apply_tof_axis`, 0.2.0); the levels then read the residual axis.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__version__ = "0.5.6"  # from_dict reads loo_constant / loo_hinge back (a record read and written again kept them as null)
                       # 0.5.5: below_span / above_span split at the span midpoint (a position between an end's EDGE_K window
                       #   and the end itself is outside on that side, never the self-calibrated ceiling)
                       # 0.5.4: + TofAxis.above_span (the levels' 5a ceiling leaves the side above the last anchor too)
                    # 0.5.3: + TofAxis.below_span (the levels' 5a ceiling leaves the side below the first anchor)
                    # 0.5.2: + the measured extrapolation term E(d) (EXTRAP_CURVE, extrap_record / attach_extrap / extrap_at)
                    # 0.5.1: the robust LOO rule only in the hinge branch (>= MIN_IONS ions)
                    # 0.5.0: a self-calibrated axis (batch.tofselfcal): TOF-physics forms, a capped continuation, the
                    #   'self-calibrated' levels scope; robust (median-absolute) LOO may pick the hinge too
                    # 0.4.2: few usable ions: a constant (>= 3) or a straight line from the first ion (>= 4)
                    # 0.4.1: an unmeasured trace spread (a few-spectrum batch) no longer reads as a noisy trace
                    # 0.4.0: the reagent's own ions never anchor the axis; an axis sigma above MAX_APPLY_SIGMA_PPM is held
                    # 0.3.1: + carryover readings; the nitrate core probed on any nitrate-free negative reagent
                    # 0.3.0: carryover (the other reagent a batch carries over); 0.2.0: applied to the m/z
__all__ = ["TofAxis", "usable", "reagent_ion", "fit", "fit_from_table", "fit_from_run", "probe_extra",
           "extrap_record", "attach_extrap", "extrap_at"]

MIN_OCC = 0.5                     # massqc.USABLE_OCC
MAX_SIGMA_PPM = 4.0               # a weak high-mass trace is noisier on a TOF; offsets beyond the clip go anyway
MAX_ABS_PPM = 30.0
BRIGHT_X = 100.0
CLIP_K = 3.0
CLIP_MIN_PPM = 2.0
SIGMA_FLOOR_PPM = 2.0             # analyte lines scatter ~1.5-2 ppm about a TOF axis even where the reference ions sit tighter
GROWTH_PPM_PER_DA = 0.03
EDGE_K = 3.0                      # `TofAxis.extrapolated`: the window's half-width beyond the span's end ions
MIN_APPLY_PPM = 0.4               # applied to the m/z when its largest centre over the span reaches this (axislock's LOCK_APPLY_PPM)
MAX_APPLY_PPM = MAX_ABS_PPM       # ... and held above this: an offset no reference ion could be used at
MAX_APPLY_SIGMA_PPM = MAX_SIGMA_PPM   # ... and held when its sigma exceeds this: the reference ions agree on no axis
KIND = "tof_axis"                 # the record's kind (massqc.fit_from_record reads it)
CARRY_SOURCE = "carry-over nitrate core"    # the probe rows `probe_extra` adds (assign_batch._fit_tof_axis)
CARRY_ADDUCT = "[M+NO3]-"         # the carried-over reagent's cluster channel
CARRY_MIN_OCC = 0.9               # `carryover`: NO3- itself in >= 90 % of the spectra ...
CARRY_MIN_CLUSTERS = 3            # ... and >= 3 nitrate clusters of non-reagent neutrals usable for the fit
CARRY_REAGENT_NEUTRALS = frozenset({"HNO3", "HNO2", "H2O", "H2N2O6"})   # the reagent's own ions, not clusters
#: a reagent's own ions, as "neutral|channel" (the twin_key of an 81Br isotopologue names its base): the nitrate
#: reagent (either label) and the bromide reagent ladder. Never an axis reference (`usable`).
REAGENT_IONS = frozenset(
    [f"{n}|{c}" for n in ("HNO3", "HNO2") for c in ("[M-H]-",)]
    + [f"{n}|{c}" for n in ("H2O", "HNO3", "H2N2O6") for c in ("[M+NO3]-", "[M+^NO3]-")]
    + ["HBr|[M-H]-", "H3BrO|[M-H]-", "H2Br2|[M-H]-", "H2Br2|[M-H]-(2x81Br)"])
MIN_IONS = 6
#: fewer usable ions (a cold chamber run sees few small acids): with MIN_IONS_LINE..MIN_IONS-1 a constant or a
#: straight line from the first ion (the line only when it predicts held-out ions LOO_GAIN x better), with
#: MIN_IONS_FEW..MIN_IONS_LINE-1 a constant; fewer is no fit
MIN_IONS_LINE = 4
MIN_IONS_FEW = 3
MIN_ABOVE = 3
LOO_GAIN = 0.8
KNEES = np.arange(120.0, 301.0, 5.0)
#: the self-calibrated axis forms (batch.tofselfcal): ppm offset as a function of m/z, simplest first. 'tof2' is the
#: two-parameter flight-time calibration error (a gain and a zero-time error: A + B/sqrt(m)); 'tof3' adds the error of
#: a quadratic term in sqrt(m/z) = a t + b + c t^2, which contributes C sqrt(m) and keeps rising at high m/z
FORMS = ("const", "line", "tof2", "tof3")
#: a self-calibrated position inside the fitted span but outside the reference span is in the calibrated window
#: (levels) only while the self-calibrants' leave-one-out sigma is at most this; above it the span reads extrapolated
SELF_SCOPE_MAX_SIGMA_PPM = 2.5
SELF_SCOPE = "self-calibrated"
SELF_MATCH_DA = 2e-4              # `self_delta`: a pair's theoretical m/z within this of a self-calibrant's is that ion
ROBUST_LOO = "robust LOO"         # `selected_by`: the hinge picked by the median-absolute leave-one-out error alone
#: E(d), the axis's extrapolation term past its fitted span (levels.axis: the mass bound beyond the span). The MAXIMUM
#: absolute held-out calibrant error per distance bin past the span, measured on the axis peaky applies (its form with
#: the capped continuation) on a chamber nitrate TOF bench: 4 days, 435 held-out instances. Bins are (lo, hi] Da past
#: the span's nearer end, ppm; beyond the farthest measured distance the last value is held. A LOWER bound: the
#: calibrants were selected inside the ladder's own window and none sits above m/z ~414.
EXTRAP_CURVE = ((0.0, 25.0, 8.01), (25.0, 50.0, 9.10), (50.0, 75.0, 13.42), (75.0, 100.0, 15.19),
                (100.0, 150.0, 15.82), (150.0, 250.0, 16.04))
EXTRAP_STATISTIC = "max_abs"
EXTRAP_SOURCE = "held-out calibrant error past the fitted span, chamber nitrate TOF bench (4 days, n 435)"


def form_design(mz, form: str) -> np.ndarray:
    """The design matrix of a self-calibrated axis form (FORMS) at m/z."""
    m = np.asarray(mz, float)
    one = np.ones_like(m)
    if form == "const":
        return one[:, None]
    if form == "line":
        return np.c_[one, m / 100.0]
    if form == "tof2":
        return np.c_[one, 10.0 / np.sqrt(m)]
    if form == "tof3":
        return np.c_[one, 10.0 / np.sqrt(m), np.sqrt(m / 100.0)]
    raise ValueError(f"unknown TOF axis form {form!r}; known: {FORMS}")


def continued(mz, fn, first: float, last: float, slope_cap: float, cont_da: float) -> np.ndarray:
    """`fn` (a ppm offset over m/z) inside [first, last]; beyond either end continued at the end's slope (clipped to
    +-slope_cap ppm/Da) for at most cont_da Da, then held: the shape is measured only inside the span, and a slope
    carried on without a cap would move a run fitted to m/z 420 by +68 ppm at m/z 1100."""
    m = np.atleast_1d(np.asarray(mz, float))
    out = np.asarray(fn(np.clip(m, first, last)), float).copy()
    d = 0.5
    for end, sgn in ((last, 1.0), (first, -1.0)):
        v = np.asarray(fn(np.array([end - d, end + d])), float)
        sl = float(np.clip((v[1] - v[0]) / (2 * d), -slope_cap, slope_cap))
        dist = np.clip(sgn * (m - end), 0.0, cont_da)
        out = out + np.where(dist > 0, sgn * sl * dist, 0.0)
    return out


@dataclass
class TofAxis:
    a: float                  # ppm: the centre below the knee (the constant for model 'constant'); a self-calibrated
                              #   axis: its representative centre (the form's intercept is coef[0])
    s: float = 0.0            # ppm per Da above the knee
    m0: float = 0.0           # the knee (m/z)
    sigma: float = SIGMA_FLOOR_PPM
    first: float = 0.0        # m/z span of the kept ions
    last: float = 0.0
    n: int = 0                # kept ions
    model: str = "constant"
    growth: float = GROWTH_PPM_PER_DA
    loo_constant: float = float("nan")
    loo_hinge: float = float("nan")
    ions: pd.DataFrame = field(default=None, repr=False, compare=False)
    # ---- a self-calibrated axis (batch.tofselfcal); '' / () / 0 / NaN on a reference fit, which keeps its record
    form: str = ""                # FORMS: the centre is form_design(m, form) @ coef inside the span
    coef: tuple = ()
    slope_cap: float = 0.0        # ppm/Da: the end slope's cap beyond the span ...
    cont_da: float = 0.0          # ... continued for at most this many Da, then held
    scope: str = ""               # SELF_SCOPE: the levels' self-calibrated scope (kept by `residual`)
    ref_first: float = float("nan")   # the reference span inside the fitted one (NaN: no reference axis)
    ref_last: float = float("nan")
    self_sigma: float = float("nan")  # the self-calibrants' leave-one-out sigma (1.4826 median |LOO error|)
    self_cal: tuple = ()          # ((theoretical m/z, leave-one-out shift ppm), ...) per self-calibrant
    selected_by: str = ""         # ROBUST_LOO when only the median-absolute LOO picked the hinge (`fit`)

    def centre(self, mz) -> np.ndarray:
        """Expected ppm offset (observed - theory) at m/z. A self-calibrated axis: its form inside the span and its
        capped continuation beyond it (`continued`)."""
        m = np.asarray(mz, float)
        if self.form:
            out = continued(m, self._form_fn, self.first, self.last, self.slope_cap, self.cont_da)
            return out.reshape(m.shape) if m.ndim else out[0]
        return self.a + self.s * np.clip(m - self.m0, 0.0, None)

    def _form_fn(self, m):
        return form_design(np.atleast_1d(m), self.form) @ np.asarray(self.coef, float)

    def _self_only(self, m) -> np.ndarray:
        """Inside the fitted span (`_outside` False) but outside the reference span: calibrated by the context's
        formula space alone (the 'self-calibrated' scope; all of the span when there is no reference axis)."""
        if self.scope != SELF_SCOPE:
            return np.zeros(np.shape(m), bool)
        if not (np.isfinite(self.ref_first) and np.isfinite(self.ref_last)):
            return ~self._outside(m)
        return ~self._outside(m) & self._outside(m, self.ref_first, self.ref_last)

    def sigma_at(self, mz) -> np.ndarray:
        m = np.asarray(mz, float)
        out = np.clip(m - self.last, 0.0, None) + np.clip(self.first - m, 0.0, None)
        sig = self.sigma + self.growth * out
        if self.scope == SELF_SCOPE and np.isfinite(self.self_sigma):
            sig = np.where(self._self_only(m), np.maximum(sig, self.self_sigma), sig)
        return sig

    def _outside(self, m, first=None, last=None) -> np.ndarray:
        first = self.first if first is None else first
        last = self.last if last is None else last
        m = np.asarray(m, float)
        hi = last * (1 + (float(self.centre(last)) + EDGE_K * self.sigma) * 1e-6)
        lo = first * (1 + (float(self.centre(first)) - EDGE_K * self.sigma) * 1e-6)
        return (m > hi) | (m < lo)

    def extrapolated(self, mz) -> np.ndarray:
        """An OBSERVED m/z outside the fitted span: the span's ends are theoretical masses, so an end ion's own
        peak sits at its m/z plus the axis offset -- a position within EDGE_K sigma of the window at an end is
        inside. On a self-calibrated axis a position calibrated by the context's formula space alone (`_self_only`)
        is extrapolated too unless the self-calibrants' leave-one-out sigma is at most SELF_SCOPE_MAX_SIGMA_PPM."""
        m = np.asarray(mz, float)
        out = self._outside(m)
        if self.scope == SELF_SCOPE and not (np.isfinite(self.self_sigma)
                                             and self.self_sigma <= SELF_SCOPE_MAX_SIGMA_PPM):
            out = out | self._self_only(m)
        return out

    def below_span(self, mz) -> np.ndarray:
        """An OBSERVED m/z below the fitted span's first anchor, past its EDGE_K window (`_outside` on the low side).
        The levels give it no 5a ceiling (the ceiling there broke more readings than it fixed on the TOF reference identifications);
        `extrapolated` still includes it, so the F2 note and the axis-bound table read it as beyond, side below."""
        m = np.asarray(mz, float)
        # the side is decided against the span's midpoint, not against `first`: a position between the EDGE_K window
        # and `first` (an end offset beyond EDGE_K sigma) is outside the window on this side and must not fall back to
        # `extrapolated`'s ceiling
        return self._outside(m) & (m < 0.5 * (self.first + self.last))

    def above_span(self, mz) -> np.ndarray:
        """An OBSERVED m/z above the fitted span's last anchor, past its EDGE_K window (`_outside` on the high side).
        The levels give it no 5a ceiling either (on the surest reference identifications the ceiling there broke 6
        readings, fixed 4); `extrapolated` still includes it, so the F2 note and the axis-bound table read it as
        beyond, side above."""
        m = np.asarray(mz, float)
        return self._outside(m) & (m >= 0.5 * (self.first + self.last))

    def self_delta(self, mz_theory) -> float:
        """The ppm a self-calibrant's own reading moves by when judged on the axis fitted WITHOUT it (its
        leave-one-out error less its residual): 0 for an ion that calibrated nothing. Its levels never read the
        zero it made for itself."""
        if not self.self_cal or not np.isfinite(mz_theory):
            return 0.0
        arr = np.asarray(self.self_cal, float)
        j = int(np.argmin(np.abs(arr[:, 0] - float(mz_theory))))
        return float(arr[j, 1]) if abs(arr[j, 0] - float(mz_theory)) <= SELF_MATCH_DA else 0.0

    def window(self, mz, k: float = 3.0):
        """(lo, hi) ppm bounds of the observed-minus-theory error at m/z."""
        c, s = self.centre(mz), self.sigma_at(mz)
        return c - k * s, c + k * s

    # ---- the correction interface (batch.massqc: in_scope / apply_correction / invert_correction; io's per-sample
    # axis): the m/z a TOF batch is corrected by. It reaches every m/z, and beyond the fitted span it holds its value
    # at the span's end: the shape is measured only inside it (a hinge carried on would have moved a nitrate TOF's
    # m/z 1100 by +66 ppm on a slope fitted to m/z 292), and a correction dropped to 0 there would put a step at the
    # end. The evidence levels mark positions beyond the span `extrapolated` whatever moved them.
    @property
    def mz_range(self) -> tuple:
        return (float(self.first), float(self.last))

    @property
    def K(self) -> int:
        if self.form:
            return 0 if self.form == "const" else len(self.coef) - 1
        return 0 if self.model == "constant" or self.s == 0 else 1

    def predict(self, mz, extrapolate: bool = False) -> np.ndarray:
        """The ppm to remove at m/z: the centre inside the fitted span; beyond it, with ``extrapolate``, the centre at
        the span's nearer end (else NaN) -- on a self-calibrated axis its capped continuation (`continued`)."""
        m = np.asarray(mz, float)
        if extrapolate:
            if self.form:
                return np.asarray(self.centre(m), float)
            return np.asarray(self.centre(np.clip(m, self.first, self.last)), float)
        return np.where((m >= self.first) & (m <= self.last), np.asarray(self.centre(m), float), np.nan)

    def in_scope(self, mz) -> np.ndarray:
        return np.isfinite(np.asarray(mz, float))

    def peak_ppm(self, mz_range=None) -> float:
        """The largest |centre| over the fitted span (what applying it moves at most there); a self-calibrated axis,
        whose continuation moves m/z beyond its span, over the batch's whole m/z range ``mz_range`` as well."""
        lo, hi = self.first, self.last
        if self.form and mz_range is not None and all(np.isfinite(mz_range)):
            lo, hi = min(lo, float(mz_range[0])), max(hi, float(mz_range[1]))
            g = np.r_[np.linspace(lo, hi, 400), self.first, self.last,
                      self.first - self.cont_da, self.last + self.cont_da]
            g = g[(g >= lo) & (g <= hi)]
            return float(np.nanmax(np.abs(self.predict(g, extrapolate=True))))
        g = np.linspace(self.first, self.last, 200) if self.last > self.first else np.array([self.first])
        return float(np.nanmax(np.abs(self.centre(g))))

    def residual(self) -> "TofAxis":
        """The axis of the m/z this one corrected: centred at 0 everywhere, the same spread, span and growth (and
        the self-calibrated scope, which the levels read)."""
        return TofAxis(a=0.0, s=0.0, m0=0.0, sigma=self.sigma, first=self.first, last=self.last, n=self.n,
                       model="constant", growth=self.growth, loo_constant=self.loo_constant,
                       loo_hinge=self.loo_hinge, scope=self.scope, ref_first=self.ref_first,
                       ref_last=self.ref_last, self_sigma=self.self_sigma, self_cal=self.self_cal)

    def as_dict(self) -> dict:
        d = dict(model=self.model, a=round(self.a, 4), s=round(self.s, 5), m0=self.m0,
                 sigma=round(self.sigma, 4), first=round(self.first, 4), last=round(self.last, 4),
                 n=int(self.n), growth=self.growth, loo_constant=_r(self.loo_constant),
                 loo_hinge=_r(self.loo_hinge), version=__version__, kind=KIND)
        if self.selected_by:
            d["selected_by"] = self.selected_by
        if self.form:
            d.update(form=self.form, coef=[round(float(c), 6) for c in self.coef], slope_cap=self.slope_cap,
                     cont_da=self.cont_da)
        if self.scope:
            d.update(scope=self.scope, ref_first=_r(self.ref_first), ref_last=_r(self.ref_last),
                     self_sigma=_r(self.self_sigma),
                     self_cal=[[round(float(m), 4), round(float(x), 3)] for m, x in self.self_cal])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TofAxis":
        nan = float("nan")
        num = lambda k: nan if d.get(k) is None else float(d[k])
        return cls(a=float(d["a"]), s=float(d.get("s", 0.0)), m0=float(d.get("m0", 0.0)),
                   sigma=float(d.get("sigma", SIGMA_FLOOR_PPM)), first=float(d.get("first", 0.0)),
                   last=float(d.get("last", 0.0)), n=int(d.get("n", 0)), model=str(d.get("model", "constant")),
                   growth=float(d.get("growth", GROWTH_PPM_PER_DA)), loo_constant=num("loo_constant"),
                   loo_hinge=num("loo_hinge"), selected_by=str(d.get("selected_by", "")),
                   form=str(d.get("form", "")), coef=tuple(float(c) for c in d.get("coef", ())),
                   slope_cap=float(d.get("slope_cap", 0.0)), cont_da=float(d.get("cont_da", 0.0)),
                   scope=str(d.get("scope", "")), ref_first=num("ref_first"), ref_last=num("ref_last"),
                   self_sigma=num("self_sigma"),
                   self_cal=tuple((float(m), float(x)) for m, x in d.get("self_cal", ())))


def _r(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


def usable(t: pd.DataFrame) -> pd.Series:
    """Why each probed ion is or is not used ('' = used)."""
    why = pd.Series("", index=t.index, dtype=object)
    found = t["found"].astype(bool) if "found" in t else pd.Series(False, index=t.index)
    why[~found] = "not found"
    occ = pd.to_numeric(t.get("occurrence"), errors="coerce")
    sig = pd.to_numeric(t.get("sigma_ppm"), errors="coerce")
    off = pd.to_numeric(t.get("offset_ppm"), errors="coerce")
    why[(why == "") & ~(occ >= MIN_OCC)] = f"occurrence < {MIN_OCC:g}"
    # a spread the probe could not measure (a batch of a few spectra) is no noisy trace: the ion is offered at the
    # weight of a MAX_SIGMA_PPM trace (`fit`); five-spectrum chamber batches lost every reference ion to this gate
    why[(why == "") & (sig > MAX_SIGMA_PPM)] = f"trace sigma > {MAX_SIGMA_PPM:g} ppm"
    why[(why == "") & ~(off.abs() <= MAX_ABS_PPM)] = f"|offset| > {MAX_ABS_PPM:g} ppm"
    if "twin_ok" in t:
        tw = t["twin_ok"]
        why[(why == "") & tw.notna() & (tw.astype(str).str.lower() == "false")] = "81Br twin disagrees"
    h = pd.to_numeric(t.get("height"), errors="coerce")
    ok = why == ""
    if ok.sum() >= 3 and h[ok].notna().any():
        med = float(np.nanmedian(h[ok]))
        why[ok & (h > BRIGHT_X * med)] = f"bright (> {BRIGHT_X:g}x the median): reagent-like"
    why[(why == "") & reagent_ion(t)] = "a reagent's own ion: formed in the source, off the analyte axis"
    return why


def reagent_ion(t: pd.DataFrame) -> pd.Series:
    """Whether each probed ion is a reagent's own ion (REAGENT_IONS), by its twin_key, else neutral|channel."""
    if not {"neutral", "channel"} <= set(t.columns):
        return pd.Series(False, index=t.index)
    key = t["neutral"].astype(str) + "|" + t["channel"].astype(str)
    if "twin_key" in t:
        tk = t["twin_key"].fillna("").astype(str)
        key = key.where(tk == "", tk)
    return key.isin(REAGENT_IONS)


def _wmedian(y, w):
    o = np.argsort(y); c = np.cumsum(w[o])
    return float(y[o][np.searchsorted(c, 0.5 * c[-1])])


def _hinge_ls(m, y, m0, w):
    x = np.clip(m - m0, 0.0, None)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(np.c_[np.ones_like(m), x] * sw[:, None], y * sw, rcond=None)
    return float(coef[0]), float(coef[1])


def _best_hinge(m, y, w):
    best = None
    for m0 in KNEES:
        if (m > m0).sum() < MIN_ABOVE or (m <= m0).sum() < 2:
            continue
        a, s = _hinge_ls(m, y, m0, w)
        sse = float(np.sum(w * (y - (a + s * np.clip(m - m0, 0, None))) ** 2))
        if best is None or sse < best[0]:
            best = (sse, a, s, float(m0))
    return best


def _line_ls(m, y, w):
    """A straight line from the first ion: c(m) = a + s * (m - min(m)) -- a hinge whose knee is the first ion."""
    m0 = float(np.min(m))
    a, s = _hinge_ls(m, y, m0, w)
    return a, s, m0


def _loo_line(m, y, w, robust: bool = False):
    err = []
    for i in range(len(m)):
        k = np.ones(len(m), bool); k[i] = False
        a, s, m0 = _line_ls(m[k], y[k], w[k])
        err.append(y[i] - (a + s * max(0.0, m[i] - m0)))
    return _loo_stat(np.asarray(err), w, robust)


def _loo_stat(err, w, robust: bool) -> float:
    """The weighted RMS of leave-one-out errors, or (``robust``) their weighted median absolute value: one blended
    or in-source ion reading 5 ppm off the rest dominates an RMS and can hide a rise the other ions agree on."""
    if robust:
        return _wmedian(np.abs(err), np.asarray(w, float))
    return float(np.sqrt(np.sum(w * np.square(err)) / np.sum(w)))


def _loo(m, y, w, hinge: bool, robust: bool = False):
    """weighted leave-one-out RMS prediction error (``robust``: the weighted median absolute error)"""
    err = []
    for i in range(len(m)):
        k = np.ones(len(m), bool); k[i] = False
        if hinge:
            b = _best_hinge(m[k], y[k], w[k])
            if b is None:
                return float("nan")
            _, a, s, m0 = b
            p = a + s * max(0.0, m[i] - m0)
        else:
            p = _wmedian(y[k], w[k])
        err.append(y[i] - p)
    return _loo_stat(np.asarray(err), w, robust)


def fit(m, y, trace_sigma=None) -> TofAxis | None:
    """Fit the axis to theoretical m/z `m` and measured offsets `y` (ppm). Each ion weighs
    1 / max(trace_sigma, 0.5)^2: a noisy trace (a weak or partly blended ion) counts less than a clean one."""
    m = np.asarray(m, float); y = np.asarray(y, float)
    ts_ = np.full(len(m), 1.0) if trace_sigma is None else np.asarray(trace_sigma, float)
    w = 1.0 / np.square(np.clip(np.where(np.isfinite(ts_), ts_, MAX_SIGMA_PPM), 0.5, None))
    keep = np.isfinite(m) & np.isfinite(y)
    if keep.sum() < MIN_IONS_FEW:
        return None
    for _ in range(5):
        mk, yk, wk = m[keep], y[keep], w[keep]
        nk = int(keep.sum())
        lc, lh, b = _loo(mk, yk, wk, False), float("nan"), None
        rc = rh = float("nan")
        if nk >= MIN_IONS:                       # constant or a hinge on the knee grid
            b = _best_hinge(mk, yk, wk)
            lh = _loo(mk, yk, wk, True) if b is not None else float("nan")
            if b is not None:
                rc, rh = _loo(mk, yk, wk, False, robust=True), _loo(mk, yk, wk, True, robust=True)
            b = b[1:] if b is not None else None
        elif nk >= MIN_IONS_LINE:                # few ions: constant or a straight line from the first ion
            b, lh = _line_ls(mk, yk, wk), _loo_line(mk, yk, wk)
        # the RMS rule as before, OR (with >= MIN_IONS ions: the hinge branch) the same gain on the median-absolute LOO
        # error: a hinge every ion but one or two agrees on is no longer lost to the one blended ion that inflates the
        # constant's and the hinge's RMS alike. Not on 4-5 ions: a median of that few errors is one ion's error, and
        # two small acids reading alike would draw a straight line on their own
        by_rms = b is not None and np.isfinite(lh) and lh <= LOO_GAIN * lc
        by_robust = (b is not None and np.isfinite(rh) and np.isfinite(rc) and rc > 0
                     and rh <= LOO_GAIN * rc)
        use_h = by_rms or by_robust
        if use_h:
            a, s, m0 = b
        else:
            a, s, m0 = _wmedian(yk, wk), 0.0, 0.0
        res = y - (a + s * np.clip(m - m0, 0, None))
        sig = max(SIGMA_FLOOR_PPM, 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep])))))
        new = keep & (np.abs(res) <= max(CLIP_K * sig, CLIP_MIN_PPM))
        if new.sum() < MIN_IONS_FEW or (new == keep).all():
            break
        keep = new
    mk = m[keep]
    return TofAxis(a=a, s=s, m0=m0, sigma=sig, first=float(mk.min()), last=float(mk.max()), n=int(keep.sum()),
                   model="hinge" if use_h else "constant", loo_constant=lc, loo_hinge=lh,
                   selected_by=ROBUST_LOO if (use_h and not by_rms) else "",
                   ions=pd.DataFrame(dict(mz=m, offset_ppm=y, kept=keep, resid_ppm=res)))


def fit_from_table(table: pd.DataFrame) -> tuple[TofAxis | None, pd.DataFrame]:
    """Fit from a massqc probe table (tables/mass_axis.csv); returns the axis and the table with
    `tof_axis_use` (why an ion is not used, '' = offered to the fit) and `tof_axis_kept` / `tof_axis_resid_ppm`."""
    t = table.copy()
    t["tof_axis_use"] = usable(t)
    t["tof_axis_kept"] = False
    t["tof_axis_resid_ppm"] = np.nan
    off = t[t.tof_axis_use == ""]
    ax = fit(off["mz_theory"].to_numpy(float), off["offset_ppm"].to_numpy(float),
             pd.to_numeric(off.get("sigma_ppm"), errors="coerce").to_numpy(float)) if len(off) else None
    if ax is not None:
        t.loc[off.index, "tof_axis_kept"] = ax.ions["kept"].to_numpy()
        t.loc[off.index, "tof_axis_resid_ppm"] = ax.ions["resid_ppm"].to_numpy()
        t.loc[off.index[~ax.ions["kept"].to_numpy()], "tof_axis_use"] = "outlier (beyond the clip)"
    return ax, t


def fit_from_run(run_dir: str) -> TofAxis | None:
    """The axis of an existing run directory: the recorded fit when present, else a fit of
    tables/tof_axis.csv or tables/mass_axis.csv (runs made before this module)."""
    import json
    try:
        rec = json.load(open(os.path.join(run_dir, "batch_summary.json"))).get("mass_axis", {}).get("tof_axis")
        if rec and rec.get("fitted", True) and "a" in rec:
            return TofAxis.from_dict(rec)
    except (OSError, ValueError):
        pass
    for name in ("tof_axis.csv", "mass_axis.csv"):
        p = os.path.join(run_dir, "tables", name)
        if os.path.exists(p):
            return fit_from_table(pd.read_csv(p))[0]
    return None


def carryover(table: pd.DataFrame | None, reagent: str) -> dict | None:
    """The other reagent a batch carries over, from its probe table as `fit_from_table` returns it (with `source`
    and `tof_axis_use`): on a reagent `probe_extra` probes for (bromide), NO3- found in >= CARRY_MIN_OCC of the
    spectra and >= CARRY_MIN_CLUSTERS [M+NO3]- clusters of non-reagent neutrals usable for the fit ->
    {'reagent': 'NO3', 'adduct': CARRY_ADDUCT, 'occurrence', 'n_clusters', 'clusters': [neutral, ...],
    'readings': [[neutral, adduct, identity], ...] (the located clusters, which the batch's files commit as
    known readings: assign_batch, passes.run_pass0_known)}; else None."""
    if probe_extra(reagent) is None or table is None or not len(table) or "source" not in table:
        return None
    t = table[table["source"].astype(str) == CARRY_SOURCE]
    if not len(t):
        return None
    found = t["found"].astype(bool) if "found" in t else pd.Series(False, index=t.index)
    occ = pd.to_numeric(t.get("occurrence"), errors="coerce")
    ion = t[(t["neutral"].astype(str) == "HNO3") & (t["channel"].astype(str) == "[M-H]-") & found]
    o = float(occ[ion.index].max()) if len(ion) else 0.0
    use = t["tof_axis_use"].fillna("").astype(str) if "tof_axis_use" in t else usable(t)
    cl = t[(t["channel"].astype(str) == CARRY_ADDUCT) & ~t["neutral"].astype(str).isin(CARRY_REAGENT_NEUTRALS)
           & (use == "")]
    if not (o >= CARRY_MIN_OCC and len(cl) >= CARRY_MIN_CLUSTERS):
        return None
    ident = cl["identity"].astype(str) if "identity" in cl else pd.Series("", index=cl.index)
    readings = sorted({(str(n), CARRY_ADDUCT, str(i)) for n, i in zip(cl["neutral"], ident)})
    return dict(reagent="NO3", adduct=CARRY_ADDUCT, occurrence=round(o, 3), n_clusters=int(len(cl)),
                clusters=sorted(cl["neutral"].astype(str).unique().tolist()),
                readings=[list(r) for r in readings])


def probe_extra(reagent: str):
    """Extra formula-certain references a batch of this reagent may carry: the nitrate core on any negative
    reagent without a nitrate channel of its own (bromide, iodide: a dual-reagent instrument carries NO3- clusters
    over, and ambient HNO3 makes NO3- in a single-reagent one), else None. Whether the batch holds them is the
    data's to say (`carryover`)."""
    from peaky.chem import profiles as PR
    try:
        prof = PR.resolve(str(reagent))
    except (KeyError, ValueError):
        return None
    if str(prof.polarity) != "-" or any("NO3" in str(a) for a in prof.adducts):
        return None
    from peaky.chem import reference_ions as RI
    return RI.get("NO3")


def extrap_record() -> dict:
    """The measured extrapolation term E(d) (EXTRAP_CURVE) as the axis record carries it
    (``mass_axis.tof_axis.extrap``): its source, statistic, the (lo, hi] Da bins with their ppm, that it is a lower
    bound, and the farthest distance it was measured at (beyond it the last value is held)."""
    return dict(source=EXTRAP_SOURCE, statistic=EXTRAP_STATISTIC,
                curve=[[float(lo), float(hi), float(e)] for lo, hi, e in EXTRAP_CURVE],
                bins="(lo, hi] Da past the fitted span's nearer end", unit="ppm", lower_bound=True,
                d_max_measured=float(EXTRAP_CURVE[-1][1]))


def attach_extrap(info: dict) -> dict:
    """Write `extrap_record` into ``info['tof_axis']`` when it records a fitted axis (a TOF batch's mass-axis record;
    the levels' copy and batch_summary['mass_axis'] share it). Nothing else changes; returns ``info``."""
    rec = (info or {}).get("tof_axis")
    if isinstance(rec, dict) and rec.get("fitted"):
        rec["extrap"] = extrap_record()
    return info


def extrap_at(d: float, rec: dict | None = None) -> tuple[float, bool]:
    """(E ppm, held) at ``d`` Da past the fitted span from an extrap record (default `extrap_record`): the value of the
    (lo, hi] bin holding d, and whether d lies beyond the farthest measured distance (the last bin's value held there).
    NaN for d <= 0 (inside the span there is no extrapolation term) or an empty curve."""
    curve = (rec or extrap_record()).get("curve") or []
    d = float(d)
    if not curve or not np.isfinite(d) or d <= 0:
        return float("nan"), False
    for lo, hi, e in curve:
        if float(lo) < d <= float(hi):
            return float(e), False
    last = curve[-1]
    if d > float(last[1]):
        return float(last[2]), True
    return float(curve[0][2]), False            # below the first bin's lower edge (a curve that starts above 0)
