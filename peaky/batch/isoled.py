"""The isotope-led search: a bright line the batch left unassigned but whose heavy-isotope partner line
(37Cl, 81Br or 34S) it measured is searched again in a small inorganic / halogen element space, with the
count of the isotope-bearing element fixed by the measured ratio. The outcome is an ION FORMULA BY ISOTOPE-LED
SEARCH with a grade (single formula / candidate / several / none / count not fixed): not an evidence level and not a
merged-ledger row. It lives in tables/isotope_led.csv (+ .json, + the decoy table) and in the record's
`iso_led_*` columns only; the merged ledger is never written. (Taking it through the level stage is a later
step.)

WHY. A line like ICl2- (m/z 196.8427, an interhalogen anion) ends a nitrate-CIMS batch as `unassigned`
with why_code `nothing_enumerable`: the ambient context enumerates no iodine (max_I = 0) and the pass-0
reactive-iodine registry is a NEUTRAL registry scored through the run's own ion channels, so ICl2- (ICl
bound to Cl-) is reachable there only in a run with a chloride channel. Its 37Cl partner (+1.99705 Da) at
0.64 x the line fixes two chlorines, and two Cl with one I is the only ion of the element space within the
run's mass window. Measured on two finished urban nitrate-CIMS Orbitrap batches: area ratio 0.645 / 0.649
against 0.640 expected over 19 / 4 spectra.

THE RULE (per unassigned record row, state `unassigned` only; a non-analyte or isotope-line row is never read)
  1. measure. In every spectrum the tallest stamped peak within WINDOW_FWHM x the width model's FWHM of the
     record's m/z is the line (the centre, not the trace's span); at each element's spacing (`SPACING`) its
     partner is the tallest peak within WINDOW_FWHM x FWHM of line + spacing. Over the spectra holding both:
     the pooled ratio partner / line (area when the series has areas for every pair, else height x
     ((m + d) / m) ** exponent, the width model's height-to-area correction), its relative standard error (sd
     of the per-spectrum log ratios / sqrt n), r(log line, log partner), the partner's median offset and its
     standard error, the partner's MEDIAN per-spectrum S/N and how often the partner is another ion's committed
     line (role M0). The same is read one spacing BELOW the line.
  2. heavy line. A line whose lower partner is present (>= NMIN_SPECTRA spectra, PRESENCE_MIN, co-varying as in
     step 3) at a ratio this-line / lower that fixes a count of that element is that lower line's heavy
     isotopologue: no search (why `m0_is_heavy_line`).
  3. trigger, strictly. The line is seen in >= NMIN_SPECTRA spectra (a line seen in fewer never triggers); the
     partner is present with it in >= NMIN_SPECTRA spectra and in >= PRESENCE_MIN of the line's spectra;
     r >= R_MIN where >= R_NMIN spectra hold both; the partner's MEDIAN per-spectrum S/N >= PARTNER_MIN_SNR
     (no pooling over spectra: a 0.9-S/N line seen 670 times is not a measured partner); not another ion's
     committed line in more than COMMITTED_MAX of them.
  4. one element per partner peak. The three spacings lie within 2.2 mDa of each other (37Cl 1.997050, 81Br
     1.997954, 34S 1.995796), so on a TOF, and on an Orbitrap at higher m/z, the three windows hold the SAME
     physical peak. Elements whose partner rows are the same peak in >= SAME_PEAK_FRAC of the shared spectra are
     one partner. Its measured offset decides the element: an element is a hypothesis when |offset - spacing|
     <= the run's mass accuracy for a difference of two positions there (OFFSET_POS_K x the run's calibrated
     mass window at the partner m/z, step 6, or OFFSET_SE_K x the offset's own standard error, whichever is
     larger). One element left: decided. Several:
     every one of them is searched and the outcome is at most `several`. None: the partner is not an isotope
     line of the element space (why `partner_off_spacing`).
  5. count, by likelihood. The ratio's uncertainty is sigma = sqrt(sigma_line^2 + sigma_resp^2): sigma_line the
     standard error of the pooled ln ratio from its per-spectrum scatter, sigma_resp the run's isotope-line
     accuracy at the partner's S/N (`response_sigma`). With d_n = ln(ratio / (n x PER_ATOM)) for n in 1..N_MAX,
     the count is FIXED at the best n only when |d_best| <= SIGMA_K x sigma AND the likelihood ratio of the best
     over the runner-up under a normal error of that sigma, exp((d_runner^2 - d_best^2) / (2 sigma^2)), is >=
     LR_MIN; otherwise `count_not_fixed` (why `between_bars` or `beyond_3_sigma`). An undecided partner (step 4)
     carries every (element, n) within SIGMA_K x sigma. No refusal: a line's own scatter enters through
     sigma_line.
  6. search. Every ion of the element space (`BOUNDS`; charge from the run's polarity; even-electron;
     H <= 2 C + N + H_EXTRA) that carries, for EVERY partner, one of that partner's (element, n) hypotheses,
     within the run's calibrated mass window (tables/axis_bound.csv: |centre_ppm| + bound_ppm at the nearest
     m/z; else MASS_SIGMA_K x the run sigma; else MASS_FALLBACK_PPM). Then every candidate's own fine structure
     (iso_checks.fine_structure, local arithmetic) must reproduce each partner's measured ratio at its measured
     offset within SIGMA_K x sigma, and predict below ABSENT_FRAC x one atom's line at each element
     measured absent where one atom's line would reach ABSENT_MIN_SNR.
  7. chance, per run. Every record that reached the search with every element decided is searched again at
     decoy positions: its m/z shifted by +-(2 x its mass window + d), d in CHANCE_BASE_DA (outside its own
     window, the partners' measured ratios and offsets kept). The share of decoy trials that leave exactly one
     formula is the run's chance of a single-formula fit (tables/isotope_led_decoys.csv per record, the run's
     totals in isotope_led.json). One formula left is graded `single_formula` only when that chance is <=
     CHANCE_MAX over >= CHANCE_MIN_TRIALS trials; else `candidate` ("candidate, chance level x %").
     Several left (or one with an undecided element): `several`; none: `none` (why `isotope_led_no_fit`).

THE RESPONSE SIGMA (`response_sigma`). The isotope-line accuracy the run's own isotope audit uses: on an
Orbitrap-class run each file's minor-line response (assignment/iso_response: the median `y` and lower quantile
`lo` of observed / expected 13C line ratios against the line's expected S/N, fitted on many committed CHO / CHON
ions); at x = log10(partner S/N) sigma = ln(y / lo) / z(1 - Q_LO), the median over the files, floored at
SIGMA_RESP_FLOOR (y and lo are capped at 1, which hides the upward spread). Else the 13C / 12C pairs of the
run's ratio calibration (tables/ratio_calibration.csv, verdict PASS, >= RATIO_CAL_MIN): 1.4826 x median
|ln(k / (n_C x 13C per carbon))|. Else SIGMA_RESP_DEFAULT.

THE COMMITTED-ION READINGS (`run_tolerance`), information only. The same measurement on the run's committed ions
carrying Cl, Br or S gives TOL_K x 1.4826 x median |ln(measured / predicted)| per element. It is recorded and
gates nothing: those readings include wrong or blended assignments of the main search (Cl5-Cl7 readings at 2-3x
their expected M+2), so their scatter measures the assignments, not the instrument's ratio accuracy.

THE SWITCH. ``PEAKY_ISOTOPE_LED`` ("1" on, "0" / unset / empty off; anything else refused at run start).
Off, nothing here runs and every output is byte-identical. On, the batch (`batch_hook`) adds columns to
tables/unassigned_record.csv (every existing column's text unchanged) and writes tables/isotope_led.csv,
tables/isotope_led_decoys.csv and tables/isotope_led.json. No other file changes: not merged_ledger.csv, not
evidence_levels.csv, not batch_summary.json.

A FINISHED RUN. ``python -m peaky.batch.isoled RUN_DIR OUT_DIR`` (`apply_to_run`) reads RUN_DIR's
tables/unassigned_record.csv, its stamp (per_file/_batch_ts.parquet; else data/*_ts.parquet, which carries no
roles: no committed-line guard and the default tolerance), tables/axis_bound.csv and batch_summary.json (the
polarity: its `polarity`, else its reagent's profile; never parsed from the label), and writes the same outputs
into OUT_DIR/tables. No rerun, no server call, no network.

THE INTERHALOGEN REGISTRY (`INTERHALOGEN_IONS`): the ions the reference data shows (ICl2-) and its direct
analogues. A reading whose ion is one of them names it in its text; the name never changes the grade.
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os

import numpy as np
import pandas as pd

from peaky.batch import iso_checks as IC
from peaky.chem import chemistry as CH

__version__ = "0.3.1"  # 0.3.1: several only from individually fixed counts; the run note when no count can be fixed; 0.3.0: the count fixed by likelihood under sigma = sqrt(sigma_line^2 + sigma_resp^2) (>= 20 over the runner-up, within 3 sigma); no element refusal from committed-ion readings (information only); 0.2.0: no ledger rows; one element per partner peak; strict trigger; refusal over the cap; per-run decoy chance; 0.1.0: the isotope-led search (off by default)

# ----------------------------------------------------------------------------------------------- switch
SWITCH_ENV = "PEAKY_ISOTOPE_LED"
SWITCH_DEFAULT = False


def switch_on(env=None) -> bool:
    """The isotope-led switch: env "1" on, "0" off, unset / empty the default (off); any other value refused."""
    env = os.environ if env is None else env
    v = str(env.get(SWITCH_ENV, "") or "").strip()
    if v == "":
        return SWITCH_DEFAULT
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH_ENV}={v!r}: the isotope-led switch takes '0' (off) or '1' (on), unset or empty "
                         "for its default (off); refused at run start, before any work")
    return v == "1"


def check_switch(env=None) -> bool:
    """The run-start refusal of a bad switch value (`switch_on` raises); returns the state."""
    return switch_on(env)


# ----------------------------------------------------------------------------------------------- constants
#: the element space of the search: small inorganic / halogen ions of negative- and positive-mode CIMS.
#: C <= 3 covers the small chlorinated / brominated acids (dichloroacetate C2HCl2O2-); N <= 3 and O <= 8 the
#: nitrate-cluster forms of a halide (HCl.NO3-, ClNO2.NO3-, a halide on HNO3.NO3-: N2O6) and the sulfate ones
#: (HSO4-, SO5); S <= 2 the bisulfate dimer core; Cl <= 4 / Br <= 3 the counts the ratio can fix (N_MAX); I <= 2
#: the interhalogen and iodide-cluster anions (ICl2-, I2Cl-). The space is small on purpose: it holds the ions a
#: halogen line can be with no organic skeleton to hide behind, so one survivor means something.
BOUNDS = {"C": (0, 3), "H": (0, 4), "N": (0, 3), "O": (0, 8), "S": (0, 2), "Cl": (0, 4), "Br": (0, 3), "I": (0, 2)}
#: H <= 2 C + N + H_EXTRA: acid and water ligands on an inorganic core (H2SO4.HSO4- carries 3)
H_EXTRA = 4
_Z = {"C": 6, "H": 1, "N": 7, "O": 8, "S": 16, "Cl": 17, "Br": 35, "I": 53}
#: the trigger isotopes: element, the heavy - light spacing (iso_checks._ISO, the run's isotope table) and the
#: heavy line per atom of the light one
SPACING = {"Cl": IC._ISO["Cl"][1][0], "Br": IC._ISO["Br"][1][0], "S": IC._ISO["S"][2][0]}
PER_ATOM = {"Cl": IC._ISO["Cl"][1][1] / IC._ISO["Cl"][0][1], "Br": IC._ISO["Br"][1][1] / IC._ISO["Br"][0][1],
            "S": IC._ISO["S"][2][1] / IC._ISO["S"][0][1]}
LABEL = {"Cl": "37Cl", "Br": "81Br", "S": "34S"}
#: the counts the ratio is asked to fix (the element space's own bounds)
N_MAX = {"Cl": 4, "Br": 3, "S": 2}
#: the measurement window: +- this many FWHM of the width model around a position
WINDOW_FWHM = 0.5
WINDOW_FALLBACK_PPM = 3.0      # no width model: the window in ppm
#: the trigger (module note, step 3): line and partner both in >= NMIN_SPECTRA spectra (never fewer), the partner
#: in >= PRESENCE_MIN of the line's spectra (rule H's LOCK_FRAC)
PRESENCE_MIN = IC.LOCK_FRAC
NMIN_SPECTRA = 3
#: co-variation, where there are enough spectra to read it (rule H's LOCK_RMIN)
R_MIN, R_NMIN = IC.LOCK_RMIN, 8
#: the partner's MEDIAN per-spectrum S/N reaches this (no sqrt(n) pooling)
PARTNER_MIN_SNR = 10.0
#: a partner that is another ion's committed line (stamp role M0) in more than this share is not this line's
COMMITTED_MAX = 0.5
#: two elements' partner rows that are the same row in >= this share of their shared spectra are one peak
SAME_PEAK_FRAC = 0.5
#: the offset is the difference of two positions, each within the run's calibrated mass window: its accuracy is
#: OFFSET_POS_K x that window at the partner m/z (on the reference Orbitrap runs one window, 0.47-0.53 ppm, put
#: partners 0.06-0.18 mDa from the 37Cl spacing just outside), widened to OFFSET_SE_K standard errors of the
#: offset's own scatter
OFFSET_POS_K, OFFSET_SE_K = 2.0, 3.0
#: the committed-ion readings (module note): information only
TOL_K, TOL_MIN_IONS = 3.0, 5
#: the count (module note, step 5): best count within SIGMA_K sigma, likelihood ratio over the runner-up >= LR_MIN
SIGMA_K, LR_MIN = 3.0, 20.0
#: the response sigma (module note): no measurement -> SIGMA_RESP_DEFAULT; floor; ratio-calibration pairs needed
SIGMA_RESP_DEFAULT, SIGMA_RESP_FLOOR, RATIO_CAL_MIN = 0.10, 0.05, 10
#: no count can be fixed above this sigma: the widest gap from a count to its nearest neighbour is ln 2 (n = 1
#: against 2), and a ratio read exactly at n = 1 reaches the likelihood bar only when ln2^2 / (2 sigma^2) >=
#: ln LR_MIN: sigma <= ln 2 / sqrt(2 ln 20) = 0.283. A run whose response sigma alone exceeds it reads no ratios
SIGMA_USABLE_MAX = float(np.log(2) / np.sqrt(2 * np.log(LR_MIN)))
R13C = 0.010816                 # 13C / 12C per carbon (assignment/iso_response.R13C)
#: a calibrating ion's predicted partner reaches this S/N (the line's median S/N x the predicted ratio)
CAL_SNR = 30.0
#: an element is measured absent (and its absence informative) where one atom's line would reach this S/N
ABSENT_MIN_SNR = 10.0
#: an element measured absent: a candidate may carry no more than this share of one atom's line there
ABSENT_FRAC = 0.5
#: the mass window when the run records none (no axis_bound.csv, no sigma)
MASS_FALLBACK_PPM = 5.0
MASS_SIGMA_K = 3.0
#: the decoy shifts (module note, step 7): +-(2 x the record's mass window + d) for each d, in Da. The first four
#: are the shifts an independent check used (10-50 mDa); the rest fill the same range for more trials
CHANCE_BASE_DA = tuple(round(0.005 * k, 3) for k in range(1, 13))       # 5, 10, ..., 60 mDa
#: one formula left is a `single_formula` only when the run's decoy chance of one is <= CHANCE_MAX over >=
#: CHANCE_MIN_TRIALS trials. 1 %: on the reference runs an Orbitrap's decoy rate is 0.5 % (3 of 576) and a
#: field TOF's 4.0 % (19 of 472) against 5 of 59 at the true positions -- half the TOF singles chance; at 1 %
#: at most about one in ten of a run's singles (true rates 5-10 % of searched lines) can be chance. 100 trials:
#: one decoy hit already reads 1 %, so fewer trials cannot show the bound
CHANCE_MAX, CHANCE_MIN_TRIALS = 0.01, 100
#: a reading lists at most this many formulas
MAX_LISTED = 10
WHY_NO_FIT = "isotope_led_no_fit"
STAGE = "isotope_led"
READING = "ion formula by isotope-led search"

#: the interhalogen ions the reference data shows (ICl2-) and their direct analogues, by ion formula (Hill)
INTERHALOGEN_IONS = {
    "Cl2I": "dichloroiodate ICl2- (ICl.Cl-)",
    "Br2I": "dibromoiodate IBr2- (IBr.Br-)",
    "BrClI": "bromochloroiodate IBrCl- (IBr.Cl- / ICl.Br-)",
    "ClI": "iodine monochloride ICl (radical anion)",
    "BrI": "iodine monobromide IBr (radical anion)",
}

#: the outcomes; TRIGGERED are those of a record whose partner passed the trigger
OUTCOMES = ("single_formula", "candidate", "several", "none", "count_not_fixed", "no_count",
            "heavy_line", "no_trigger", "not_eligible")
TRIGGERED = ("single_formula", "candidate", "several", "none", "count_not_fixed", "no_count")
NEW_COLUMNS = ["iso_led_outcome", "iso_led_why", "iso_led_element", "iso_led_partner_mz", "iso_led_offset_da",
               "iso_led_ratio", "iso_led_expected", "iso_led_n_spectra", "iso_led_partner_snr", "iso_led_sigma_line",
               "iso_led_sigma_resp", "iso_led_sigma", "iso_led_d_best", "iso_led_lr",
               "iso_led_count", "iso_led_formulas", "iso_led_window_ppm", "iso_led_chance", "iso_led_reading"]
TABLE_COLUMNS = ["record_id", "mz", "sn_max", *NEW_COLUMNS, "iso_led_detail"]
DECOY_COLUMNS = ["record_id", "mz", "window_ppm", "n_trials", "n_single", "n_several", "n_none", "note"]


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


# ----------------------------------------------------------------------------------------------- the series
class Series:
    """The stamped series as m/z-sorted arrays: spectrum code, m/z, height, area (or NaN), S/N, role."""

    def __init__(self, ts: pd.DataFrame, resolution=None):
        from peaky.batch import ratiotest as RT
        spec, _ = RT.spectrum_index(ts)
        mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(float)
        ok = np.isfinite(mz)
        o = np.flatnonzero(ok)[np.argsort(mz[ok], kind="mergesort")]
        self.mz = mz[o]
        self.spec = np.asarray(spec)[o].astype(np.int64)
        self.h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(float)[o]
        self.a = (pd.to_numeric(ts["area"], errors="coerce").to_numpy(float)[o] if "area" in ts.columns
                  else np.full(len(o), np.nan))
        self.sn = (pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(float)[o]
                   if "signal_to_noise" in ts.columns else np.full(len(o), np.nan))
        # roles as flags (a stamp of millions of rows holds no per-row text here): M0, and the ion formula of
        # the committed (M0, tier Assigned) rows only -- the run's tolerance reads those
        self.has_role = "role" in ts.columns
        self.m0 = (np.asarray(ts["role"].eq("M0").fillna(False), dtype=bool)[o] if self.has_role
                   else np.zeros(len(o), dtype=bool))
        cal = self.m0 & (np.asarray(ts["ion_formula"].notna(), dtype=bool)[o] if "ion_formula" in ts.columns
                         else False)
        if "tier" in ts.columns:
            cal &= np.asarray(ts["tier"].eq("Assigned").fillna(False), dtype=bool)[o]
        self.cal_idx = np.flatnonzero(cal)
        self.cal_ion = (ts["ion_formula"].to_numpy(dtype=object)[o[self.cal_idx]] if len(self.cal_idx)
                        else np.zeros(0, dtype=object))
        self.has_ion = "ion_formula" in ts.columns
        self.res = resolution

    def half(self, mz: float) -> float:
        """The measurement half-window in Da at `mz`."""
        if self.res is not None:
            try:
                w = WINDOW_FWHM * float(self.res.fwhm(float(mz)))
                if np.isfinite(w) and w > 0:
                    return w
            except Exception:  # noqa: BLE001 -- a width model that cannot read the mass: the ppm window
                pass
        return float(mz) * WINDOW_FALLBACK_PPM * 1e-6

    def exponent(self) -> float:
        return float(getattr(self.res, "exponent", 1.0)) if self.res is not None else 0.0

    def _tallest(self, idx: np.ndarray) -> dict:
        """{spectrum: row} the tallest row of each spectrum among `idx`."""
        if not len(idx):
            return {}
        h = np.where(np.isfinite(self.h[idx]), self.h[idx], -np.inf)
        o = np.lexsort((-h, self.spec[idx]))
        s = self.spec[idx][o]
        first = np.concatenate([[True], s[1:] != s[:-1]])
        return {int(sp): int(i) for sp, i in zip(s[first], idx[o][first])}

    def lines(self, lo: float, hi: float) -> dict:
        a, b = np.searchsorted(self.mz, lo, "left"), np.searchsorted(self.mz, hi, "right")
        return self._tallest(np.arange(a, b))

    def partners(self, base: dict, shift: float, half: float) -> dict:
        """{spectrum: row}: per spectrum of `base`, the tallest peak within `half` of its line + `shift`."""
        if not base:
            return {}
        t = {sp: self.mz[i] + shift for sp, i in base.items()}
        lo, hi = min(t.values()) - half, max(t.values()) + half
        a, b = np.searchsorted(self.mz, lo, "left"), np.searchsorted(self.mz, hi, "right")
        idx = np.arange(a, b)
        if not len(idx):
            return {}
        tgt = np.array([t.get(int(s), np.nan) for s in self.spec[idx]])
        keep = np.abs(self.mz[idx] - tgt) <= half
        return self._tallest(idx[keep])


def measure(S: Series, base: dict, shift: float) -> dict:
    """The partner of the line `base` ({spectrum: row}) at `shift` Da (module note, step 1). The partner rows
    are kept under "_rows" ({spectrum: row}; not written out)."""
    m0 = float(np.median([S.mz[i] for i in base.values()])) if base else float("nan")
    out = {"shift": shift, "n_line": len(base), "n_both": 0, "presence": 0.0, "ratio": float("nan"),
           "kind": "", "se_rel": float("nan"), "r": float("nan"), "partner_mz": float("nan"),
           "offset_da": float("nan"), "offset_se": float("nan"), "sn_partner": float("nan"), "committed": 0.0,
           "sn_line": float("nan"), "_rows": {}}
    if not base:
        return out
    sn = [S.sn[i] for i in base.values() if np.isfinite(S.sn[i])]
    out["sn_line"] = float(np.median(sn)) if sn else float("nan")
    p = S.partners(base, shift, S.half(m0 + shift))
    both = sorted(sp for sp in p if sp in base)
    out["n_both"] = len(both)
    out["presence"] = len(both) / len(base)
    out["_rows"] = {sp: p[sp] for sp in both}
    if not both:
        return out
    i0 = np.array([base[sp] for sp in both])
    i1 = np.array([p[sp] for sp in both])
    off = S.mz[i1] - S.mz[i0]
    out["offset_da"] = float(np.median(off))
    if len(off) >= 2:
        out["offset_se"] = float(1.2533 * np.std(off, ddof=1) / np.sqrt(len(off)))
    snp = S.sn[i1][np.isfinite(S.sn[i1])]
    out["sn_partner"] = float(np.median(snp)) if len(snp) else float("nan")
    out["partner_mz"] = float(np.median(S.mz[i1]))
    if S.has_role:
        out["committed"] = float(np.mean(S.m0[i1]))
    a0, a1 = S.a[i0], S.a[i1]
    if np.all(np.isfinite(a0) & np.isfinite(a1) & (a0 > 0) & (a1 > 0)):
        v0, v1, kind = a0, a1, "area"
    else:
        corr = ((m0 + shift) / m0) ** S.exponent() if m0 > 0 else 1.0
        v0, v1, kind = S.h[i0], S.h[i1] * corr, "height"
    good = np.isfinite(v0) & np.isfinite(v1) & (v0 > 0) & (v1 > 0)
    if not good.any():
        return out
    v0, v1 = v0[good], v1[good]
    lr = np.log(v1 / v0)
    out.update(ratio=float(v1.sum() / v0.sum()), kind=kind,
               se_rel=float(np.std(lr, ddof=1) / np.sqrt(len(lr))) if len(lr) >= 2 else float("nan"))
    if len(lr) >= 3 and np.var(np.log(v0)) > 0 and np.var(np.log(v1)) > 0:
        out["r"] = float(np.corrcoef(np.log(v0), np.log(v1))[0, 1])
    return out


def counts_within(ratio: float, element: str, sigma: float) -> list[int]:
    """The counts n in 1..N_MAX whose n x PER_ATOM lies within SIGMA_K x sigma (ln) of `ratio`."""
    if not (np.isfinite(ratio) and ratio > 0):
        return []
    return [n for n in range(1, N_MAX[element] + 1)
            if abs(np.log(ratio / (n * PER_ATOM[element]))) <= SIGMA_K * sigma]


def fix_count(ratio: float, element: str, sigma: float) -> dict:
    """The count by likelihood (module note, step 5): {n (best), fixed, d_best, d_runner, lr, why}."""
    out = {"n": None, "fixed": False, "d_best": float("nan"), "d_runner": float("nan"), "lr": float("nan"),
           "why": "no_ratio"}
    if not (np.isfinite(ratio) and ratio > 0 and np.isfinite(sigma) and sigma > 0):
        return out
    d = sorted(((np.log(ratio / (n * PER_ATOM[element])), n) for n in range(1, N_MAX[element] + 1)),
               key=lambda x: abs(x[0]))
    (db, nb), (dr, _nr) = d[0], d[1]
    ln_lr = (dr ** 2 - db ** 2) / (2 * sigma ** 2)
    out.update(n=nb, d_best=float(db), d_runner=float(dr), lr=float(np.exp(min(ln_lr, 700.0))))
    if abs(db) > SIGMA_K * sigma:
        out["why"] = "beyond_3_sigma"
    elif ln_lr < np.log(LR_MIN):
        out["why"] = "between_bars"
    else:
        out.update(fixed=True, why="")
    return out


def _enough(m: dict) -> bool:
    """Line and partner both in >= NMIN_SPECTRA spectra; a line seen in fewer never triggers."""
    return m["n_line"] >= NMIN_SPECTRA and m["n_both"] >= NMIN_SPECTRA


def _covaries(m: dict) -> bool:
    return m["n_both"] < R_NMIN or (np.isfinite(m["r"]) and m["r"] >= R_MIN)


def _present(m: dict) -> bool:
    """The trigger (module note, step 3)."""
    if not _enough(m) or m["presence"] < PRESENCE_MIN or not np.isfinite(m["ratio"]):
        return False
    if not _covaries(m):
        return False
    if not (np.isfinite(m["sn_partner"]) and m["sn_partner"] >= PARTNER_MIN_SNR):
        return False                      # the partner's MEDIAN per-spectrum S/N; never pooled over spectra
    return m["committed"] <= COMMITTED_MAX


def _z_lo() -> float:
    from scipy.stats import norm
    from peaky.assignment import iso_response as IR
    return float(norm.ppf(1.0 - IR.Q_LO))


def response_sigma(responses, ratio_cal, sn_partner) -> tuple[float, str]:
    """(sigma_resp, source) at the partner's S/N (module note)."""
    from peaky.assignment import iso_response as IR
    fits = [r for r in (responses or []) if isinstance(r, dict) and r.get("x") and r.get("y")]
    if fits:
        x = float(np.log10(sn_partner)) if np.isfinite(_num(sn_partner)) and sn_partner > 0 else None
        z = _z_lo()
        sg = [float(np.log(IR.scale(r, x) / IR.band_scale(r, x)) / z) for r in fits]
        return max(float(np.median(sg)), SIGMA_RESP_FLOOR), f"iso_response ({len(fits)} files)"
    if ratio_cal is not None and len(ratio_cal) and {"ion", "k", "verdict"} <= set(ratio_cal.columns):
        dev = []
        for ion, k in ratio_cal.loc[ratio_cal["verdict"].astype(str) == "PASS", ["ion", "k"]].itertuples(index=False):
            try:
                c = CH.parse_formula(str(ion).rstrip("+-.").strip()).get("C", 0)
            except Exception:  # noqa: BLE001 -- an ion text the parser cannot read is not a pair
                continue
            k = _num(k)
            if c >= 1 and np.isfinite(k) and k > 0:
                dev.append(abs(np.log(k / (c * R13C))))
        if len(dev) >= RATIO_CAL_MIN:
            return max(1.4826 * float(np.median(dev)), SIGMA_RESP_FLOOR), f"ratio_calibration ({len(dev)} 13C pairs)"
    return SIGMA_RESP_DEFAULT, "default"


def line_sigma(m: dict, responses, ratio_cal) -> tuple[float, float, float, str]:
    """(sigma, sigma_line, sigma_resp, source) of a partner measurement."""
    sl = _num(m.get("se_rel"))
    sl = sl if np.isfinite(sl) else 0.0
    sr, src = response_sigma(responses, ratio_cal, m.get("sn_partner"))
    return float(np.hypot(sl, sr)), sl, sr, src


def _same_peak(a: dict, b: dict) -> bool:
    common = [sp for sp in a if sp in b]
    return bool(common) and np.mean([a[sp] == b[sp] for sp in common]) >= SAME_PEAK_FRAC


def partner_groups(up: dict, present: list) -> list[list]:
    """The present elements grouped by physical partner peak (module note, step 4), in SPACING order."""
    groups: list[list] = []
    for e in present:
        for g in groups:
            if any(_same_peak(up[e]["_rows"], up[o]["_rows"]) for o in g):
                g.append(e)
                break
        else:
            groups.append([e])
    return groups


def elements_at(offset_da: float, acc_da: float) -> list:
    """The elements whose spacing lies within `acc_da` of the measured offset."""
    if not np.isfinite(offset_da):
        return []
    return [e for e in SPACING if abs(offset_da - SPACING[e]) <= acc_da]


# ----------------------------------------------------------------------------------------------- the space
_SPACE: dict = {}


def space(charge: int) -> tuple[np.ndarray, np.ndarray, list]:
    """(masses sorted, count matrix in that order, element order) of every ion of the element space with this
    charge: even-electron, H <= 2 C + N + H_EXTRA, at least one S / Cl / Br (no trigger element: no search)."""
    if charge in _SPACE:
        return _SPACE[charge]
    els = list(BOUNDS)
    grids = np.meshgrid(*[np.arange(lo, hi + 1) for lo, hi in BOUNDS.values()], indexing="ij")
    cnt = np.stack([g.ravel() for g in grids], axis=1).astype(np.int64)
    k = {e: j for j, e in enumerate(els)}
    electrons = sum(cnt[:, k[e]] * _Z[e] for e in els) - charge
    keep = (electrons % 2 == 0) & (cnt[:, k["H"]] <= 2 * cnt[:, k["C"]] + cnt[:, k["N"]] + H_EXTRA)
    keep &= (cnt[:, k["S"]] + cnt[:, k["Cl"]] + cnt[:, k["Br"]]) >= 1
    cnt = cnt[keep]
    mass = cnt @ np.array([CH.M[e] for e in els]) - charge * CH.M_E
    o = np.argsort(mass, kind="mergesort")
    _SPACE[charge] = (mass[o], cnt[o], els)
    return _SPACE[charge]


_FS: dict = {}


def predicted_at(counts: dict, shift: float, half: float) -> float:
    """The candidate's isotopologue share within `half` Da of `shift`, relative to its all-light line."""
    key = tuple(sorted((e, int(n)) for e, n in counts.items() if n))
    if key not in _FS:
        fs = IC.fine_structure(dict(key))
        _FS[key] = (fs["shift"].to_numpy(float), fs["rel"].to_numpy(float))
    s, r = _FS[key]
    base = r[np.abs(s) <= half].sum()
    return float(r[np.abs(s - shift) <= half].sum() / base) if base > 0 else float("nan")


def search(mz: float, window_ppm: float, constraints: list, charge: int) -> list[dict]:
    """Every ion of the space within `window_ppm` of `mz` that satisfies EVERY constraint: a constraint is a
    list of (element, n) alternatives, one of which the ion must carry exactly. [{formula, counts, ppm}], by
    |ppm|."""
    mass, cnt, els = space(charge)
    lo = np.searchsorted(mass, mz * (1 - window_ppm * 1e-6), "left")
    hi = np.searchsorted(mass, mz * (1 + window_ppm * 1e-6), "right")
    out, seen = [], set()
    for j in range(lo, hi):
        c = {e: int(n) for e, n in zip(els, cnt[j]) if n}
        if not all(any(c.get(e, 0) == n for e, n in alts) for alts in constraints):
            continue
        f = CH.format_formula(c)
        if f in seen:
            continue
        seen.add(f)
        out.append({"formula": f, "counts": c, "ppm": (mz - mass[j]) / mass[j] * 1e6, "ion_mz": float(mass[j])})
    out.sort(key=lambda d: (abs(d["ppm"]), d["formula"]))
    return out


# ----------------------------------------------------------------------------------------------- run inputs
def mass_window(mz: float, axis_bound: pd.DataFrame | None, sigma_ppm) -> tuple[float, str]:
    """(half-window ppm, source) at `mz` (module note, step 6)."""
    if axis_bound is not None and len(axis_bound) and {"mz", "bound_ppm"} <= set(axis_bound.columns):
        am = pd.to_numeric(axis_bound["mz"], errors="coerce").to_numpy(float)
        j = int(np.nanargmin(np.abs(am - mz)))
        b = _num(axis_bound["bound_ppm"].iloc[j])
        c = _num(axis_bound["centre_ppm"].iloc[j]) if "centre_ppm" in axis_bound.columns else 0.0
        if np.isfinite(b) and b > 0:
            return abs(c if np.isfinite(c) else 0.0) + b, "axis_bound"
    s = _num(sigma_ppm)
    if np.isfinite(s) and s > 0:
        return MASS_SIGMA_K * s, "3 x run sigma"
    return MASS_FALLBACK_PPM, "fallback"


def run_tolerance(S: Series) -> dict:
    """The committed-ion readings per element (module note; information only):
    {element: {tol, n_ions, source[, median_abs_dev]}}."""
    out = {e: {"tol": float("nan"), "n_ions": 0,
               "source": "fewer than %d calibrating ions" % TOL_MIN_IONS} for e in SPACING}
    if not S.has_role or not S.has_ion:
        for e in out:
            out[e]["source"] = "the series carries no roles"
        return out
    idx = S.cal_idx
    if not len(idx):
        return out
    devs = {e: [] for e in SPACING}
    ions = pd.Series(S.cal_ion.astype(str))
    for ion, grp in ions.groupby(ions, sort=True):
        f = ion.rstrip("+-.").strip()
        try:
            c = CH.parse_formula(f)
        except Exception:  # noqa: BLE001 -- an ion text the parser cannot read is not a calibrant
            continue
        if any(k.startswith("^") for k in c):
            continue
        rows = idx[grp.index.to_numpy()]
        base = S._tallest(rows)
        mzc = float(np.median(S.mz[rows]))
        for el in SPACING:
            if c.get(el, 0) <= 0:
                continue
            m = measure(S, base, SPACING[el])
            exp = predicted_at(c, SPACING[el], S.half(mzc + SPACING[el]))
            if not (np.isfinite(exp) and exp > 0) or not np.isfinite(m["sn_line"]) or m["sn_line"] * exp < CAL_SNR:
                continue
            if m["n_both"] < NMIN_SPECTRA or m["presence"] < PRESENCE_MIN or not np.isfinite(m["ratio"]):
                continue
            devs[el].append(abs(np.log(m["ratio"] / exp)))
    for el, d in devs.items():
        out[el]["n_ions"] = len(d)
        if len(d) >= TOL_MIN_IONS:
            q = TOL_K * 1.4826 * float(np.median(d))
            src = f"{TOL_K:g} x 1.4826 x median |ln(measured/expected)| over {len(d)} committed {el} ions"
            out[el].update(tol=float(q), median_abs_dev=float(np.median(d)), source=src)
    return out


# ----------------------------------------------------------------------------------------------- one line
def _blank(window) -> dict:
    res = {c: "" for c in NEW_COLUMNS}
    res.update(iso_led_outcome="no_trigger", iso_led_partner_mz=np.nan, iso_led_offset_da=np.nan,
               iso_led_ratio=np.nan, iso_led_expected=np.nan, iso_led_n_spectra=np.nan,
               iso_led_partner_snr=np.nan, iso_led_sigma_line=np.nan, iso_led_sigma_resp=np.nan,
               iso_led_sigma=np.nan, iso_led_d_best=np.nan, iso_led_lr=np.nan, iso_led_chance=np.nan,
               iso_led_window_ppm=round(float(window[0]), 4))
    return res


def _clean(m: dict) -> dict:
    return {k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else v) for k, v in m.items()
            if not k.startswith("_")}


def fit(ctx: dict, mz: float, charge: int) -> list[dict]:
    """The candidates at `mz` that reproduce every partner of `ctx` and every measured absence (step 6)."""
    cons = [[(e, n) for e, n, _t in p["alts"]] for p in ctx["parts"]]
    left = []
    for c in search(mz, ctx["window_ppm"], cons, charge):
        ok, preds = True, {}
        for p in ctx["parts"]:
            hit = False
            for e, n, tl in p["alts"]:
                if c["counts"].get(e, 0) != n:
                    continue
                q = predicted_at(c["counts"], p["offset_da"], p["half"])
                preds[LABEL[e]] = q
                if np.isfinite(q) and q > 0 and abs(np.log(p["ratio"] / q)) <= tl:
                    hit = True
            ok &= hit
        for e, half in ctx["absent"]:
            q = predicted_at(c["counts"], SPACING[e], half)
            if np.isfinite(q) and q > ABSENT_FRAC * PER_ATOM[e]:
                ok = False
        if ok:
            left.append(dict(c, predicted=preds))
    return left


def judge(S: Series, row: dict, *, window: tuple[float, str], charge: int, responses=None,
          ratio_cal=None) -> tuple[dict, dict | None]:
    """(the outcome columns + detail of one record row, the search context or None) (module note, steps 1-6).
    A single fit is returned as outcome `single_fit`, graded by `build` against the run's decoy chance."""
    res = _blank(window)
    detail: dict = {}
    if str(row.get("state")) != "unassigned":
        res["iso_led_outcome"] = "not_eligible"
        return dict(res, iso_led_detail=json.dumps({"state": str(row.get("state"))})), None
    mz = _num(row["mz"])
    base = S.lines(mz - S.half(mz), mz + S.half(mz))
    if len(base) < NMIN_SPECTRA:
        res["iso_led_why"] = "line_in_fewer_spectra"
        return dict(res, iso_led_detail=json.dumps({"n_line": len(base)})), None
    up = {e: measure(S, base, SPACING[e]) for e in SPACING}
    down = {e: measure(S, base, -SPACING[e]) for e in SPACING}
    detail["partners"] = {LABEL[e]: _clean(up[e]) for e in SPACING}
    # step 2: this line is a heavy isotopologue of a line one spacing below
    for e, m in down.items():
        if _enough(m) and m["presence"] >= PRESENCE_MIN and np.isfinite(m["ratio"]) and _covaries(m) \
                and counts_within(1.0 / m["ratio"], e, line_sigma(m, responses, ratio_cal)[0]):
            res.update(iso_led_outcome="heavy_line", iso_led_why="m0_is_heavy_line", iso_led_element=LABEL[e],
                       iso_led_partner_mz=round(m["partner_mz"], 6))
            detail["heavy_of"] = {"element": e, "lower_mz": m["partner_mz"], "ratio_this_over_lower": 1.0 / m["ratio"]}
            return dict(res, iso_led_detail=json.dumps(detail, default=str)), None
    # step 3: the trigger
    present = [e for e in SPACING if _present(up[e])]
    if not present:
        return dict(res, iso_led_detail=json.dumps(detail, default=str)), None
    # step 4: one element per partner peak
    parts, off_spacing = [], []
    for g in partner_groups(up, present):
        m = max((up[e] for e in g), key=lambda x: x["n_both"])
        pos = mz + m["offset_da"]
        acc = OFFSET_POS_K * window[0] * pos * 1e-6
        if np.isfinite(m["offset_se"]):
            acc = max(acc, OFFSET_SE_K * m["offset_se"])
        els = elements_at(m["offset_da"], acc)
        if not els:
            off_spacing.append({"group": g, "offset_da": m["offset_da"], "accuracy_da": acc})
            continue
        parts.append({"m": m, "elements": els, "accuracy_da": acc, "group": g})
    detail["off_spacing"] = off_spacing
    head = max(parts, key=lambda p: p["m"]["ratio"] * (p["m"]["sn_line"] if np.isfinite(p["m"]["sn_line"]) else 1)) \
        if parts else None
    if head is not None:
        hm = head["m"]
        res.update(iso_led_partner_mz=round(hm["partner_mz"], 6), iso_led_offset_da=round(hm["offset_da"], 6),
                   iso_led_ratio=round(hm["ratio"], 4), iso_led_n_spectra=int(hm["n_both"]),
                   iso_led_partner_snr=round(hm["sn_partner"], 2))
    res["iso_led_element"] = ";".join("|".join(LABEL[e] for e in p["elements"]) for p in parts)
    if not parts:
        res.update(iso_led_outcome="no_count", iso_led_why="partner_off_spacing")
        return dict(res, iso_led_detail=json.dumps(detail, default=str)), None
    # step 5: the counts, by likelihood under sigma = sqrt(sigma_line^2 + sigma_resp^2)
    unfixed = []
    for p in parts:
        m, p["alts"] = p["m"], []
        sg, sl, sr, _src = line_sigma(m, responses, ratio_cal)
        p["sigma"] = (sg, sl, sr)
        if len(p["elements"]) == 1:
            e = p["elements"][0]
            f = fix_count(m["ratio"], e, sg)
            p["fix"] = f
            if f["fixed"]:
                p["alts"] = [(e, f["n"], SIGMA_K * sg)]
            else:
                unfixed.append(f["why"])
        else:
            fx = {e: fix_count(m["ratio"], e, sg) for e in p["elements"]}
            p["alts"] = [(e, f["n"], SIGMA_K * sg) for e, f in fx.items() if f["fixed"]]
            if not p["alts"]:
                unfixed.append("no_element_count_fixed")
        p.update(ratio=m["ratio"], offset_da=m["offset_da"], half=S.half(mz + m["offset_da"]))
    sg, sl, sr = head["sigma"]
    res.update(iso_led_sigma=round(sg, 4), iso_led_sigma_line=round(sl, 4), iso_led_sigma_resp=round(sr, 4))
    if "fix" in head:
        res.update(iso_led_d_best=round(head["fix"]["d_best"], 4),
                   iso_led_lr=float(f"{head['fix']['lr']:.4g}") if np.isfinite(head["fix"]["lr"]) else np.nan)
    res["iso_led_count"] = ";".join("|".join(f"{e}{n}" for e, n, _t in p["alts"]) for p in parts)
    detail["counts"] = [{"elements": p["elements"], "sigma": p["sigma"], "fix": p.get("fix")} for p in parts]
    if unfixed:
        res.update(iso_led_outcome="count_not_fixed", iso_led_why=";".join(sorted(set(unfixed))))
        return dict(res, iso_led_detail=json.dumps(detail, default=str)), None
    if any(not p["alts"] for p in parts):
        res.update(iso_led_outcome="no_count", iso_led_why="ratio_fits_no_count")
        return dict(res, iso_led_detail=json.dumps(detail, default=str)), None
    # step 6: the search and the whole-pattern fit
    used = {e for p in parts for e in p["elements"]}
    absent = [(e, S.half(mz + SPACING[e])) for e, m in up.items() if e not in used and m["presence"] == 0
              and np.isfinite(m["sn_line"]) and m["sn_line"] * PER_ATOM[e] >= ABSENT_MIN_SNR]
    ctx = {"mz": mz, "window_ppm": float(window[0]), "absent": absent,
           "decided": all(len(p["elements"]) == 1 for p in parts),
           "parts": [{k: p[k] for k in ("alts", "ratio", "offset_da", "half", "elements")} for p in parts],
           "head": parts.index(head)}
    left = fit(ctx, mz, charge)
    detail["absent_elements"] = [e for e, _h in absent]
    detail["n_left"] = len(left)
    if not left:
        res.update(iso_led_outcome="none", iso_led_why=WHY_NO_FIT)
        return dict(res, iso_led_detail=json.dumps(detail, default=str)), ctx
    sign = "-" if charge < 0 else "+"
    hl = LABEL[head["elements"][0]] if len(head["elements"]) == 1 else None
    if hl is not None and hl in left[0]["predicted"]:
        res["iso_led_expected"] = round(left[0]["predicted"][hl], 4)
    res["iso_led_formulas"] = ";".join(f"{c['formula']}{sign} {c['ppm']:+.2f} ppm" for c in left[:MAX_LISTED])
    detail["left"] = [{k: v for k, v in c.items() if k != "counts"} for c in left[:MAX_LISTED]]
    if len(left) == 1 and ctx["decided"]:
        res["iso_led_outcome"] = "single_fit"
    else:
        res.update(iso_led_outcome="several", iso_led_why="" if len(left) > 1 else "element_not_decided")
    return dict(res, iso_led_detail=json.dumps(detail, default=str)), ctx


def decoy_offsets(mz: float, window_ppm: float) -> list[float]:
    """The decoy shifts of a record (module note, step 7): +-(2 x window + d), d in CHANCE_BASE_DA."""
    w = window_ppm * mz * 1e-6
    return [s * (2 * w + d) for d in CHANCE_BASE_DA for s in (-1, 1)]


def decoys(ctx: dict, charge: int) -> dict:
    """{n_trials, n_single, n_several, n_none} of one record's decoy trials."""
    out = {"n_trials": 0, "n_single": 0, "n_several": 0, "n_none": 0}
    for off in decoy_offsets(ctx["mz"], ctx["window_ppm"]):
        n = len(fit(ctx, ctx["mz"] + off, charge))
        out["n_trials"] += 1
        out["n_single" if n == 1 else "n_several" if n > 1 else "n_none"] += 1
    return out


def _upper95(k: int, n: int) -> float:
    """The one-sided 95 % upper (Clopper-Pearson) bound of k hits in n trials."""
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    from scipy.stats import beta
    return float(beta.ppf(0.95, k + 1, n - k))


def chance_record(trials: list[dict]) -> dict:
    """The run's chance of a single-formula fit from its decoy trials, and whether it allows `single_formula`."""
    n = int(sum(t["n_trials"] for t in trials))
    k = int(sum(t["n_single"] for t in trials))
    p = k / n if n else float("nan")
    return {"n_records": len(trials), "n_trials": n, "n_single": k,
            "n_several": int(sum(t["n_several"] for t in trials)), "chance": p, "upper95": _upper95(k, n),
            "bound": CHANCE_MAX, "min_trials": CHANCE_MIN_TRIALS,
            "single_allowed": bool(n >= CHANCE_MIN_TRIALS and p <= CHANCE_MAX)}


def _reading(r: dict, charge: int, chance: dict) -> str:
    """The record's reading text: what was searched, with which element, and the grade."""
    o = r["iso_led_outcome"]
    if o not in ("single_formula", "candidate", "several", "none"):
        return ""
    sign = "-" if charge < 0 else "+"
    d = json.loads(r["iso_led_detail"])
    head = (f"{READING}: {r['iso_led_element']} partner at m/z {r['iso_led_partner_mz']:.5f} "
            f"(offset {r['iso_led_offset_da']:.5f}), measured ratio {r['iso_led_ratio']:.3f} over "
            f"{int(r['iso_led_n_spectra'])} spectra (sigma {r['iso_led_sigma']:.3f}) fixes {r['iso_led_count']}")
    pct = f"{100 * chance['chance']:.1f} %" if np.isfinite(chance["chance"]) else "unmeasured"
    if o in ("single_formula", "candidate"):
        c = d["left"][0]
        name = INTERHALOGEN_IONS.get(c["formula"])
        grade = "single formula" if o == "single_formula" else f"candidate, chance level {pct}"
        exp = f", expected ratio {r['iso_led_expected']:.3f}" if np.isfinite(_num(r["iso_led_expected"])) else ""
        return (f"{head}; {grade}: {c['formula']}{sign} {c['ppm']:+.2f} ppm{exp} within +-"
                f"{r['iso_led_window_ppm']:.2f} ppm (run chance of a single fit {pct})"
                + (f"; {name}" if name else ""))
    if o == "several":
        return (f"{head}; several: {d.get('n_left', 0)} ions fit within +-{r['iso_led_window_ppm']:.2f} ppm: "
                f"{r['iso_led_formulas']}")
    return f"{head}; none: no ion of the element space fits within +-{r['iso_led_window_ppm']:.2f} ppm"


# ----------------------------------------------------------------------------------------------- tables
def build(record: pd.DataFrame, S: Series, *, axis_bound=None, sigma_ppm=None,
          charge: int = -1, responses=None, ratio_cal=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(per-row table: record_id, mz, sn_max + NEW_COLUMNS + detail; the decoy table; header)."""
    tols = run_tolerance(S)
    rows, ctxs = [], []
    for row in record.to_dict("records"):
        r, ctx = judge(S, row, window=mass_window(_num(row["mz"]), axis_bound, sigma_ppm), charge=charge,
                       responses=responses, ratio_cal=ratio_cal)
        rows.append({"record_id": row["record_id"], "mz": row["mz"], "sn_max": row.get("sn_max"), **r})
        ctxs.append(ctx)
    trials = []
    for row, ctx in zip(rows, ctxs):
        if ctx is not None and ctx["decided"]:
            t = decoys(ctx, charge)
            trials.append({"record_id": row["record_id"], "mz": row["mz"], "window_ppm": ctx["window_ppm"], **t})
    chance = chance_record(trials)
    s_run, s_src = response_sigma(responses, ratio_cal, np.inf)      # its smallest (brightest) value
    usable = s_run <= SIGMA_USABLE_MAX
    note = "usable" if usable else f"isotope ratios not usable on this run (sigma {s_run:.3f}, source {s_src})"
    if not usable:
        trials.append({"record_id": "", "note": note})
    for r in rows:
        if r["iso_led_outcome"] == "single_fit":
            if chance["single_allowed"]:
                r["iso_led_outcome"] = "single_formula"
            else:
                r.update(iso_led_outcome="candidate",
                         iso_led_why="chance_above_bound" if chance["n_trials"] >= CHANCE_MIN_TRIALS
                         else "too_few_decoy_trials")
        if r["iso_led_outcome"] in ("single_formula", "candidate", "several", "none"):
            r["iso_led_chance"] = round(chance["chance"], 5) if np.isfinite(chance["chance"]) else np.nan
        r["iso_led_reading"] = _reading(r, charge, chance)
    t = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    dec = pd.DataFrame(trials, columns=DECOY_COLUMNS)
    outcomes = {o: int((t["iso_led_outcome"] == o).sum()) for o in OUTCOMES}
    header = {"version": __version__, "switch": SWITCH_ENV, "reading": READING, "charge": int(charge),
              "calibrant_tolerance": tols, "sigma_resp_source": response_sigma(responses, ratio_cal, np.nan)[1],
              "sigma_k": SIGMA_K, "lr_min": LR_MIN, "sigma_usable_max": SIGMA_USABLE_MAX, "isotope_ratios": note,
              "bounds": BOUNDS, "n_rows": int(len(t)), "outcomes": outcomes,
              "n_triggered": int(sum(outcomes[o] for o in TRIGGERED)), "chance": chance,
              "single_formula": [{"mz": float(r["mz"]), "reading": r["iso_led_reading"]}
                                 for r in rows if r["iso_led_outcome"] == "single_formula"]}
    return t, dec, header


def _with_columns(src_path: str, table: pd.DataFrame) -> str:
    """The CSV text of `src_path` with NEW_COLUMNS appended, every existing field's text as it was (rows matched
    by position: `table` is built from the same file, row for row)."""
    with open(src_path, newline="") as fh:
        rows = list(csv.reader(fh))
    newtxt = io.StringIO()
    table[NEW_COLUMNS].to_csv(newtxt, index=False)
    add = list(csv.reader(io.StringIO(newtxt.getvalue())))
    if len(add) != len(rows):
        raise ValueError("isotope-led columns do not align with the record's rows")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for a, b in zip(rows, add):
        w.writerow(a + b)
    return buf.getvalue()


def write(tab_dir: str, record_src: str, S: Series, *, axis_bound=None, sigma_ppm=None, charge: int = -1,
          responses=None, ratio_cal=None, log=print) -> dict:
    """Run the stage on a record CSV and write its outputs into `tab_dir`: tables isotope_led.csv,
    isotope_led_decoys.csv, isotope_led.json, and unassigned_record.csv with the columns added (written last,
    through a temporary file: a failure before it leaves the record as it was). Nothing else is written."""
    record = pd.read_csv(record_src, low_memory=False)
    table, dec, header = build(record, S, axis_bound=axis_bound, sigma_ppm=sigma_ppm, charge=charge,
                               responses=responses, ratio_cal=ratio_cal)
    text = _with_columns(record_src, table)
    table.to_csv(os.path.join(tab_dir, "isotope_led.csv"), index=False)
    dec.to_csv(os.path.join(tab_dir, "isotope_led_decoys.csv"), index=False)
    with open(os.path.join(tab_dir, "isotope_led.json"), "w") as fh:
        json.dump(header, fh, indent=1, default=str)
    dst = os.path.join(tab_dir, "unassigned_record.csv")
    tmp = dst + ".isoled.tmp"
    with open(tmp, "w", newline="") as fh:
        fh.write(text)
    os.replace(tmp, dst)
    ch = header["chance"]
    log(f"[isoled] response sigma from {header['sigma_resp_source']}; {header['isotope_ratios']}")
    log(f"[isoled] {READING} on {len(table)} record rows ({header['n_triggered']} triggered): {header['outcomes']}; "
        f"decoy chance of a single fit {ch['n_single']}/{ch['n_trials']} (bound {CHANCE_MAX:g} over >= "
        f"{CHANCE_MIN_TRIALS} trials: {'met' if ch['single_allowed'] else 'not met'}) -> tables/isotope_led.csv")
    return header


def _read_csv(path):
    """A run table, or None when it is missing or empty (a run with no 13C pairs writes an empty calibration)."""
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return None


SERIES_COLS = ("sample_item_id", "datetime_utc", "mz", "height", "area", "signal_to_noise", "role", "ion_formula",
               "tier")


def batch_hook(tab_dir: str, out_dir: str, ts, *, resolution=None, polarity: str = "-", sigma_ppm=None,
               responses=None, log=print, env=None) -> dict | None:
    """The batch's call, after merged_ledger.csv is written: off (the default) does nothing and returns None;
    on, runs `write` on the run's own record and stamp. The merged ledger is never written. Never fails the
    batch (a failure is logged and leaves the record as it was)."""
    if not switch_on(env):
        return None
    try:
        rec = os.path.join(tab_dir, "unassigned_record.csv")
        if ts is None or not os.path.exists(rec):
            return {"ran": False, "reason": "no record or no series"}
        S = Series(ts[[c for c in SERIES_COLS if c in ts.columns]], resolution)
        h = write(tab_dir, rec, S, axis_bound=_read_csv(os.path.join(tab_dir, "axis_bound.csv")),
                  responses=responses, ratio_cal=_read_csv(os.path.join(tab_dir, "ratio_calibration.csv")),
                  sigma_ppm=sigma_ppm, charge=1 if str(polarity) in ("+", "positive") else -1, log=log)
        return dict(h, ran=True)
    except Exception as e:  # noqa: BLE001 -- an added diagnostic stage never fails a finished batch
        log(f"[isoled] WARNING the isotope-led search did not run: {type(e).__name__}: {e}")
        return {"ran": False, "error": f"{type(e).__name__}: {e}"}


# ----------------------------------------------------------------------------------------------- a finished run
def run_charge(batch_summary: dict) -> int:
    """The ions' charge of a finished run from its batch_summary: its `polarity` ("+" / "-" / "positive" /
    "negative"), else the polarity of its `reagent`'s profile (chem.profiles). The label text is never parsed.
    Neither: refused (ValueError)."""
    bs = batch_summary or {}
    pol = str(bs.get("polarity") or "").strip().lower()
    if pol in ("+", "positive"):
        return 1
    if pol in ("-", "negative"):
        return -1
    reagent = bs.get("reagent")
    if reagent:
        from peaky.chem import profiles as P
        try:
            p = P.resolve(str(reagent)).polarity
        except (KeyError, ValueError):
            p = None
        if p in ("+", "-"):
            return 1 if p == "+" else -1
    raise ValueError("batch_summary names no polarity and no known reagent: the ions' charge is not known")


def file_responses(batch_summary: dict) -> list:
    """The per-file isotope-line responses a run recorded (per_file[].iso_response: `measured`, else `fit`)."""
    out = []
    for st in (batch_summary or {}).get("per_file") or []:
        ir = (st or {}).get("iso_response") if isinstance(st, dict) else None
        if isinstance(ir, dict):
            r = ir.get("measured") or ir.get("fit")
            if isinstance(r, dict) and r.get("x"):
                out.append(r)
    return out


def apply_to_run(run_dir: str, out_dir: str, log=print) -> dict:
    """The stage on a finished run folder (module note), into `out_dir`/tables (never into the run folder)."""
    import pyarrow.parquet as pq

    from peaky.batch import unassigned_record as UR
    run_dir, out_dir = os.path.abspath(run_dir), os.path.abspath(out_dir)
    if os.path.commonpath([out_dir, run_dir]) == run_dir:
        raise ValueError("apply_to_run writes into another folder, never into the run folder or below it")
    bs = {}
    try:
        with open(os.path.join(run_dir, "batch_summary.json")) as fh:
            bs = json.load(fh)
    except (OSError, ValueError):
        pass
    charge = run_charge(bs)
    tab = os.path.join(out_dir, "tables")
    os.makedirs(tab, exist_ok=True)
    stamp = os.path.join(run_dir, "per_file", "_batch_ts.parquet")
    paths = [stamp] if os.path.exists(stamp) else sorted(glob.glob(os.path.join(run_dir, "data", "*_ts.parquet")))
    if not paths:
        raise FileNotFoundError(f"{run_dir}: no stamped series (per_file/_batch_ts.parquet) and no data/*_ts.parquet")
    names = pq.read_schema(paths[0]).names
    cols = [c for c in SERIES_COLS if c in names]
    # the text columns dictionary-encoded (categoricals): a stamp of millions of rows as Python strings does
    # not fit a small memory cap
    text = [c for c in ("sample_item_id", "role", "ion_formula", "tier") if c in cols]
    ts = pd.concat([pq.read_table(p, columns=cols, read_dictionary=text).to_pandas() for p in paths],
                   ignore_index=True)
    inp = UR.rebuild_inputs(run_dir)
    S = Series(ts, inp["resolution"])
    del ts
    h = write(tab, os.path.join(run_dir, "tables", "unassigned_record.csv"), S,
              responses=file_responses(bs), ratio_cal=_read_csv(os.path.join(run_dir, "tables", "ratio_calibration.csv")),
              axis_bound=_read_csv(os.path.join(run_dir, "tables", "axis_bound.csv")), sigma_ppm=inp["sigma_ppm"],
              charge=charge, log=log)
    h["applied_to"] = {"run": os.path.basename(run_dir), "series": [os.path.relpath(p, run_dir) for p in paths],
                       "charge": charge}
    with open(os.path.join(tab, "isotope_led.json"), "w") as fh:
        json.dump(h, fh, indent=1, default=str)
    return h


if __name__ == "__main__":      # python -m peaky.batch.isoled RUN_DIR OUT_DIR
    import argparse
    ap = argparse.ArgumentParser(prog="python -m peaky.batch.isoled",
                                 description="The isotope-led search on a finished run folder, into OUT_DIR.")
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    apply_to_run(a.run_dir, a.out_dir)
