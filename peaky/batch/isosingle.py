"""The single-spectrum form of the isotope checks (switch PEAKY_ISO_SINGLE, default off).

The batch isotope checks read a committed formula's isotope claims off the stamped time series and need
several spectra: rule C (the 13C carbon count) C_NMIN = 8 spectra where the 13C line is bright enough, REQ (a
required heavy line) REQ_NMIN = 3 spectra where the line is detectable, and the evidence levels' line tests
(a competitor's or the committed reading's own lines, `levels.lines`) NMIN_FILES = 3 files. A run of one file
-- or a batch whose pairs are seen in a few files -- gets no isotope evidence at all, however bright its lines:
on a one-file ambient Orbitrap run 630 of 631 carbon checks and every REQ row were untestable although 174
13C lines cleared the S/N gate in the one spectrum, and no competitor was excluded by its isotope lines (on a
19-file batch of the same instrument 273 rows were). A candidate line left at 5a ('competitors left') there
kept, for example, a chlorinated competitor whose 37Cl line it predicts at S/N ~11,000 with nothing at that
position.

This module is the single-spectrum form of the SAME checks, used only where the several-spectra form cannot
run (too few spectra / files); a row the several-spectra form tests keeps exactly its result. It acts per row:
any row with very few usable spectra (a pair seen in one or two files, a 13C line bright enough in fewer than
C_NMIN spectra) takes it, also inside a large pool, not only in a batch of few spectra. Off (the
default) nothing changes, byte for byte.

  rule C  (`c13_spectrum`, `c13_verdict`): in each spectrum where rule C's own gate passes (the 13C line
          predicted >= C_KDL x the spectrum's edge and, with the server S/N, at S/N >= C_MIN_SNR13), the
          measured carbon count against the formula's, judged by the per-file 13C rule
          (`iso_response.contradicts`, raw AND response-corrected, same direction) at a tolerance
          max(2.5, 0.35 nC, C_SE_K x sigma_C): sigma_C = nC x hypot(1 / line S/N, sigma_resp), the line's own
          noise (its predicted S/N, read down by the file's response) and the run's ratio-response spread
          (`response_sigma`: ln(median / lower quantile) of the file's iso_response fit at the line's S/N over
          the normal quantile of its Q_LO; SIGMA_RESP_DEFAULT without a fit, floored at SIGMA_RESP_FLOOR). A
          spectrum with NO peak at the 13C position counts only where the line is predicted at S/N >=
          LINE_SNR_MIN (below it a dim line the scans' floor removed reads 0 C). Several spectra (< C_NMIN):
          every one must give the same verdict (agree, or contradict in the same direction), else untestable.
  REQ     (`line_verdict`): a line no spectrum makes testable (< REQ_NMIN detectable) is judged in the
          spectra where it is predicted at S/N >= LINE_SNR_MIN (the M0's S/N x the line's ratio x the
          batch's line efficiency) and >= REQ_DET_X x the floor: absent from every one of them -> absent;
          present in every one -> present; else untestable.
  levels  (`levels.lines.single_spectrum_a`): a competitor's (and, with lowering, the committed reading's)
          single-substitution heavy line (37Cl, 81Br, 34S, 29Si, 30Si) testable in fewer than nmin files is
          judged the same way in the files where it is predicted at S/N >= LINE_SNR_MIN and >= DET_X x the
          file's height gate: no peak inside the position window in every such file -> the reading is
          excluded ('isotopes exclude', the text says single-spectrum form); the line in band in every such
          file -> the reading stays and its record says so.

The gate LINE_SNR_MIN = 100 is far above the detection floor: an Orbitrap peak list keeps lines down to
S/N ~3, and a line near the scans' floor reads low in the summed list -- the measured iso_response clips at
FLOOR = 0.3 of its natural share (a one-file ambient run: 0.30 up to line S/N ~80, 0.92 from ~250). A line
predicted at S/N 100 therefore reads at S/N >= 30 even at that worst response, ten times the listing floor;
its absence is not a dim line lost. The heavy-line test asks for NO peak in the window (a peak there that is
too low is not an absence: untestable), so a shifted or partly resolved line never excludes.

What is a raise and what a lowering: a competitor excluded by its missing line, and a single-form 13C
agreement (the batch 13C fact, `levels.source.batch_c13_text`, still under its strict tolerance), can only
raise a level. A single-form contradiction (rule C contradict, REQ absent, the committed reading's own line
absent) lowers one: it is computed and written (the verdict, the note) whenever the switch is on, and acts
(the `veto` column, the committed reading's contradiction) only with the sub-option PEAKY_ISO_SINGLE=lower.

The switch: PEAKY_ISO_SINGLE unset / '' / 0 / off -> off; 1 / on -> the single-spectrum form (raises
only); lower -> the single-spectrum form with its lowerings. A PEAKY_* variable: a run records it and a
replay restores the recorded value (io/replay.steering_env).
"""
from __future__ import annotations

import math
import os

import numpy as np

__version__ = "0.1.1"  # 0.1.1: c13_tol (the single-spectrum tolerance, one definition: rule C's single form and test (c) on a single-form count); 0.1.0: the single-spectrum form of rule C, REQ and the level stage's heavy-line test (a)

ENV = "PEAKY_ISO_SINGLE"
MODE_OFF, MODE_ON, MODE_LOWER = "off", "on", "lower"
_OFF = frozenset({"", "0", "off", "false", "no"})
_ON = frozenset({"1", "on", "true", "yes"})
#: the text every single-form note and fact opens with (the levels read it to tell the form apart)
MARK = "single-spectrum form"
#: a heavy line's (or a missing 13C line's) predicted S/N for its absence to count (module note: 10 x the listing
#: floor S/N ~3 at the iso_response clip FLOOR 0.3)
LINE_SNR_MIN = 100.0
#: the response spread without a fit, and its floor (relative, on the 13C / M0 ratio)
SIGMA_RESP_DEFAULT = 0.10
SIGMA_RESP_FLOOR = 0.05
#: the single-spectrum tolerance in sigma_C (rule C's own C_TOL_SE)
C_SE_K = 3.0
#: the single-spectrum tolerance's floors: absolute carbons and relative to nC (the several-spectra rule's
#: iso_checks.C_TOL_ABS / C_TOL_REL are 1.5 / 0.25)
C_TOL_ABS_1, C_TOL_REL_1 = 2.5, 0.35
#: the note of a single-form lowering written while the lowering sub-option is off
NOT_APPLIED = f"not applied ({ENV}=lower is off)"


def mode(environ=None) -> str:
    """MODE_OFF | MODE_ON | MODE_LOWER from PEAKY_ISO_SINGLE (module note); an unknown value raises."""
    env = os.environ if environ is None else environ
    v = str(env.get(ENV, "") or "").strip().lower()
    if v in _OFF:
        return MODE_OFF
    if v in _ON:
        return MODE_ON
    if v == MODE_LOWER:
        return MODE_LOWER
    raise ValueError(f"{ENV}={v!r}: use 0 / off, 1 / on, or lower")


def enabled(environ=None) -> bool:
    """The single-spectrum form is on (its raises)."""
    return mode(environ) != MODE_OFF


def lowering(environ=None) -> bool:
    """... and its lowerings act (the sub-option)."""
    return mode(environ) == MODE_LOWER


def _z_lo() -> float:
    from statistics import NormalDist

    from peaky.assignment import iso_response as IR
    return float(NormalDist().inv_cdf(1.0 - IR.Q_LO))


def response_sigma(resp, x) -> float:
    """The run's ratio-response spread (relative) at x = log10(the line's expected S/N): ln(median / lower
    quantile) of the file's iso_response fit there over the normal quantile of its Q_LO, floored at
    SIGMA_RESP_FLOOR; SIGMA_RESP_DEFAULT without a fit."""
    from peaky.assignment import iso_response as IR
    if not isinstance(resp, dict) or not resp.get("x") or not resp.get("y"):
        return SIGMA_RESP_DEFAULT
    med, lo = IR.scale(resp, x), IR.band_scale(resp, x)
    if not (med > 0 and lo > 0):
        return SIGMA_RESP_DEFAULT
    return max(float(math.log(max(med / lo, 1.0)) / _z_lo()), SIGMA_RESP_FLOOR)


def c13_tol(n_c: int, sigma: float) -> float:
    """The single-spectrum carbon tolerance max(C_TOL_ABS_1, C_TOL_REL_1 x nC, C_SE_K x sigma): rule C's single form
    judges a spectrum at it, and the level stage's test (c) excludes a competitor on a single-form count only
    outside it (`levels.lines.carbon_test`)."""
    return max(C_TOL_ABS_1, C_TOL_REL_1 * n_c, C_SE_K * sigma)


def c13_spectrum(*, n_c: int, h0: float, h1: float, a0: float, a1: float, snr0: float, resp=None,
                 occupied: bool = False) -> dict:
    """One spectrum's single-form 13C reading of a formula with ``n_c`` carbons: dict(verdict 'agree' |
    'contradict' | 'untestable', c (the count reported: response-corrected where read), c_raw (height / R13C),
    c_height (height count / the response median), sigma (sigma_C), tol, sign (+1 too many, -1 too few, 0),
    why). ``h1`` / ``a1`` 0 = no peak at the 13C position."""
    from peaky.assignment import iso_response as IR
    snr_ok = snr0 is not None and np.isfinite(snr0) and snr0 > 0
    x = math.log10(snr0 * n_c * IR.R13C) if snr_ok else None
    med = IR.scale(resp, x)
    snr_line = snr0 * n_c * IR.R13C * med if snr_ok else float("nan")
    s_resp = response_sigma(resp, x)
    s_line = 1.0 / snr_line if np.isfinite(snr_line) and snr_line > 0 else 0.0
    sigma = n_c * float(np.hypot(s_line, s_resp))
    tol = c13_tol(n_c, sigma)
    out = dict(verdict="untestable", c=float("nan"), c_raw=float("nan"), c_height=float("nan"), sigma=sigma,
               tol=tol, sign=0, why="")
    if not (h0 > 0):
        out["why"] = "no M0 height"
        return out
    if not (h1 > 0):
        # no peak at the 13C position: a 0-carbon reading counts only for a line far above the floor
        if not (np.isfinite(snr_line) and snr0 * n_c * IR.R13C >= LINE_SNR_MIN):
            out["why"] = f"no 13C peak, line predicted under S/N {LINE_SNR_MIN:g}"
            return out
    area_ok = bool(a0 and a1 and a0 > 0 and a1 > 0)
    bad, c = IR.contradicts(resp, float(n_c), h0=h0, h_sat=h1, a0=a0 if area_ok else None,
                            a_sat=a1 if area_ok else None, snr0=snr0 if snr_ok else None, tol=tol,
                            area_mode=True)
    out["c_raw"] = (h1 / h0) / IR.R13C_RAW
    out["c_height"] = (h1 / h0) / IR.R13C / med
    out["c"] = float(c)
    d = float(c) - n_c
    if bad and d > 0 and occupied:
        out["why"] = "too many carbons on a +1 slot another pair's line holds"
        return out
    out["verdict"] = "contradict" if bad else "agree"
    out["sign"] = (1 if d > 0 else -1) if bad else 0
    return out


def c13_verdict(reads: list) -> tuple[str, str]:
    """(verdict, why) over a pair's single-form spectra: 'agree' / 'contradict' when every spectrum read gives
    it (a contradiction in one direction), else 'untestable'."""
    vs = [r["verdict"] for r in reads]
    if not vs or "untestable" in vs:
        bad = next((r["why"] for r in reads if r["verdict"] == "untestable"), "no spectrum")
        return "untestable", bad
    if all(v == "agree" for v in vs):
        return "agree", ""
    if all(v == "contradict" for v in vs) and len({r["sign"] for r in reads}) == 1:
        return "contradict", ""
    return "untestable", "the spectra disagree"


def c13_note(verdict: str, reads: list, n_c: int, n_spectra: int, why: str, lower: bool) -> str:
    """The rule-C note of a single-form row."""
    ok = [r for r in reads if np.isfinite(r["c"])]
    if ok:
        c = float(np.mean([r["c"] for r in ok]))
        txt = (f"{MARK}: 13C reads {c:.1f} C for {n_c} (raw {np.mean([r['c_raw'] for r in ok]):.1f}, "
               f"sigma {np.mean([r['sigma'] for r in ok]):.1f}, tol {np.mean([r['tol'] for r in ok]):.1f}) "
               f"in {len(reads)} of {n_spectra} spectra")
    else:
        txt = f"{MARK}: {len(reads)} of {n_spectra} spectra bright enough"
    if verdict == "untestable":
        return f"{txt}; untestable ({why})"
    if verdict == "contradict" and not lower:
        return f"{txt}; contradicts the formula, {NOT_APPLIED}"
    return txt


def line_verdict(bright: np.ndarray, present: np.ndarray, in_band=None) -> str | None:
    """A heavy line over the spectra / files where it is predicted bright (``bright``): 'absent' when no peak
    is at its position in every one of them, 'present' when it is there (and, with ``in_band``, in band) in
    every one, else None (untestable). None when no spectrum is bright."""
    bright = np.asarray(bright, dtype=bool)
    if not bright.any():
        return None
    pres = np.asarray(present, dtype=bool)[bright]
    if not pres.any():
        return "absent"
    ok = pres if in_band is None else (pres & np.asarray(in_band, dtype=bool)[bright])
    return "present" if ok.all() else None


def responses_of(per_stats) -> dict:
    """{sample id: the file's iso_response fit} from a batch's per-file stats (the fits rule C's single form
    reads); a file without one is left out (SIGMA_RESP_DEFAULT, no correction)."""
    out = {}
    for st in per_stats or ():
        if not isinstance(st, dict):
            continue
        fit = (st.get("iso_response") or {}).get("fit") if isinstance(st.get("iso_response"), dict) else None
        if isinstance(fit, dict) and fit.get("x") and fit.get("y"):
            out[str(st.get("sample_id"))] = fit
    return out
