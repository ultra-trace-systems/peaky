"""Non-analyte lines in the batch stamp: reagent and source ions, their isotope
lines, the reagent's 14N impurity twins; line-shape satellites, FT side bands, one-sided
side bands and harmonics.

WHAT IT DOES. Labels peaks the stamp left UNKNOWN (no role) with new columns -- `origin`
(reagent / isotopologue / artifact, the stamp's own spelling), `origin_basis` (why the identity
is known: added reagent / source ion / suspected reagent / reagent isotope line / side band /
harmonic n=...), `origin_rule` and `origin_parent`. The library rules may also class a peak the
stamp marked 'artifact' (a per-file ringing flag is no reading; on a nitrate batch the 15NO3-
line itself is stamped 'artifact'). It never touches an M0, iso_child or reagent stamp, never
writes `role`, `ion_formula` or `tier`, and changes no ledger row: a library ion that is a
committed reading (HCO3- [M-H]- of H2CO3, 14NO3-) keeps its reading and is only annotated
in the table. Reagent ions are a separate class outside the evidence-level ladder.

THE RULES (each a position test at the batch's own precision plus a co-occurrence or ratio
test; each with its OWN decoys -- the same test at non-physical shifted positions):

* library M0 (`reagents.batch_library`): an in-window library ion whose unknown line is
  present in >= LIB_MIN_PRESENCE of the spectra within half a FWHM of its exact mass.
* library isotope lines (`timeseries._predicted_lines` shifts and atom-count-aware ratios):
  parent in the window -- the line is judged in every spectrum holding both, passes where
  h_line / (h_parent * rel) lies in the per-file passes' window (PRED_RATIO_MIN..MAX), and is
  labelled where it passes, if it passed in >= SAT_MIN_SHARE of >= SAT_MIN_JUDGED judged
  spectra (the stamp's own track-coherence rule). Parent OUTSIDE the window (the urea dimer
  below a 122-600 window) -- two of its lines in the window must hold their predicted
  mutual ratio within SAT_PAIR_X in >= SAT_MIN_SHARE of the spectra holding both; a single
  out-of-window line is listed, not labelled.
* 14N impurity twins: a library ion with j 15N atoms has its one-14N twin at -0.99703 Da at
  about j*f of its height. f is measured in the batch (the 5th percentile over spectra of
  h_twin / h_parent / j -- ambient HNO3 only ADDS 14N, so the lower envelope is the
  impurity -- the lowest over the library ions with >= TWIN_MIN_SPECTRA judged spectra whose
  parent is not saturated: its own first isotope line not read > SAT_LINE_X x its prediction),
  falling back to the label purity. A twin that is a committed reading is annotated with
  `impurity_share`, from an f measured on the OTHER library ions (never its own pair; never
  subtracted, never relabelled); an unknown twin whose median ratio
  is within [1/TWIN_X, TWIN_X] * j*f in a coherent track is labelled.

* side bands (Orbitrap class only): an FT side-band PAIR is symmetric in m/z about
  its parent to first order. For every bright parent trace P (any role; median height >=
  PARENT_MIN_X x the batch's median noise edge) and every unknown trace L at 0.5 FWHM_P <=
  |m_L - m_P| <= SB_MAX_REL x m_P, no taller than P / SB_MAX_FRAC: the mirror trace L' must
  sit at 2 m_P - m_L within max(SB_POS_SIGMA x sqrt(2) x the batch's sigma, SB_POS_FWHM line widths), at a
  height within SB_AMP_X of L's (the two halves of one modulation are equal to first order), and the PAIR must
  co-vary -- the L/L' log ratio passes the ratio test against the batch's tolerances
  (ratiotest.proportional; the parent itself is often flat or saturated, so the pair is
  tested against itself, not against P), or, untestable, the two are present together in
  >= SB_COPRESENCE of the spectra holding either. Both are labelled artifact / side band.
* harmonics (Orbitrap class only): m is proportional to f^-2, so the n-th harmonic of
  a bright parent sits at m_P / n^2 (n = 2, 3, 4). An unknown trace within the position
  window of m_P / n^2 is a harmonic when its height is a power law of the parent's
  (ratiotest.power_law, beta free in [1, n^2]: the harmonic amplitude is not linear).

* line-shape satellites, per-parent gates, one-sided side bands: see the note above
  `_Ring` below. The line-shape rule runs first; the side-band rule reads what it left.

DECOYS. Every rule is re-run at the shifted positions DECOY_DA_WIDE (non-physical offsets that
avoid every isotope, side-band and adduct spacing of the reagent chemistry; for the side bands
the mirror moved by 3-22.5 line widths, for the harmonics the m_P/n^2 position moved by 4-62 ppm,
for the line-shape and one-sided rules the candidate window displaced); a
decoy hit is a shifted position that passes the same test. Each offset re-runs the rule's whole candidate set, so
the decoy hits per offset estimate the chance hits expected among the rule's true hits; the rule
is switched off in a batch (labels withdrawn, the reason recorded) unless the exact Poisson 95 %
upper bound on its false share is <= 5 % (`gate_record`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from peaky.batch import colcodes as CC
from peaky.chem import reagents as RG

__version__ = "0.3.4"  # 0.3.4: library_lines predicts no line for an element without an isotope table (a source metal oxide); 0.3.3: whole-column text reads as shared objects (colcodes.object_array); 0.3.2: label works on a shallow copy of the stamp (only whole columns are set)

LIB_MIN_PRESENCE = 0.5          # reagent_water.MIN_PRESENCE: half the spectra
SAT_MIN_JUDGED = 10             # timeseries.PRED_TRACK_MIN_N
SAT_MIN_SHARE = 0.5             # timeseries.PRED_TRACK_MIN_SHARE
SAT_RATIO = (0.3, 3.5)          # timeseries.PRED_RATIO_MIN / MAX (the per-file passes' window)
SAT_PAIR_X = 2.0                # two out-of-window satellites: mutual ratio within 2x of predicted
TWIN_SHIFT = 0.99703489         # 15N - 14N
TWIN_X = 2.0
TWIN_MIN_SPECTRA = 30
TWIN_F_Q = 0.05
LABEL_PURITY = 0.98             # the 15N label's purity when the batch cannot measure f
WIN_FWHM = 0.5                  # position window: half a FWHM (resolution physics)
WIN_PPM_FALLBACK = 3.0          # ... or 3 ppm without a width model
#: decoy offsets (Da): clear of 13C/15N/18O/34S/37Cl spacings and of every reagent side band
DECOY_DA = tuple(sorted({round(sg * x, 4) for sg in (-1, 1) for x in
                         (0.0071, 0.0089, 0.0119, 0.0137, 0.0163, 0.0181, 0.0211, 0.0233, 0.0257, 0.0277, 0.0293,
                          0.0311)}))   # each rule keeps those clear of real mass relations (clean_offsets)
DECOY_OFF_SHARE = 0.01          # (the first, flat gate; superseded by gate_record's false-share bound)

DECOY_PPM = tuple(sg * x for x in (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0) for sg in (-1, 1))
#: the cheap position rules (library ions, their isotope lines and twins; harmonics) get many decoy
#: offsets: with 0 decoy hits the 95 % bound on the chance rate is 3 / n per offset, so a rule with
#: a single true hit needs n >= 60 to pass the 5 % false-share bound
DECOY_DA_WIDE = tuple(round(sg * (0.005 + 0.0011 * k), 4) for k in range(51) for sg in (-1, 1))
DECOY_PPM_WIDE = tuple(sg * x for x in np.arange(4.0, 64.0, 1.5) for sg in (-1, 1))
#: real mass relations (Da) a decoy offset must not reproduce: hydrogen, 2H, H2 and the common
#: isotope spacings -- an offset that lands on one tests a physical relation, not chance
MASS_RELATIONS = (1.0078250, 1.0062767, 2.0156501, 1.0033548, 2.0067097, 0.9970349, 1.0042169, 2.0042458,
                  1.9957959, 1.9970499, 1.9979535, 0.9995681, 1.9967830, 2.0003897)
DECOY_CLEAR_DA = 0.0005


def clean_offsets(offsets, spacings=(0.0,), tol: float = DECOY_CLEAR_DA) -> tuple:
    """The decoy offsets (Da) that reproduce no real mass relation: for every base spacing
    Delta of the rule, Delta + d must stay > tol from every MASS_RELATIONS entry and every
    difference of two of them (the spacing-free case: d itself)."""
    rel = np.asarray(MASS_RELATIONS)
    diffs = [a - b for a in rel for b in rel if a != b and abs(a - b) < 0.05]
    out = []
    for d in offsets:
        ok = True
        for D in spacings:
            # a shifted spacing must not BE a relation; a shifted position (D = 0) must not sit at
            # the difference of two relations (13C vs 15N, H vs 13C, 37Cl vs 18O, H2 vs 2x13C ...)
            forb = diffs if D == 0.0 else rel
            if min(abs(D + d - f) for f in forb) <= tol:
                ok = False
        if ok:
            out.append(d)
    return tuple(out)


FALSE_SHARE_MAX = 0.05     # a rule is accepted in a batch when the 95 % upper bound on its false share is <= 5 %
GATE_CONF = 0.95


def poisson_ub(k: int, conf: float = GATE_CONF) -> float:
    """Exact (Garwood) upper confidence bound on a Poisson mean from k observed events:
    chi2_conf(2(k + 1)) / 2 -- 2.996 (~3) at k = 0, 4.74 at k = 1, 6.30 at k = 2."""
    from scipy.stats import chi2
    return float(chi2.ppf(conf, 2 * (int(k) + 1)) / 2.0)


def gate_record(dh: list, n_true: int, off: bool | None = None) -> dict:
    """The rule-level decoy gate, from first principles (module note, DECOYS).

    Each decoy offset re-runs the rule's WHOLE candidate set at a non-physical position, so the
    decoy hits of one offset are a draw of the chance hits expected among the rule's true-position
    hits. With D hits over n offsets the chance rate per offset is lambda = D / n, its exact Poisson
    95 % upper bound lambda_ub = poisson_ub(D) / n (3 / n at D = 0), the expected false hits among
    the true ones lambda, and the 95 % upper bound on the rule's false share ub95 = lambda_ub / T for
    T true hits. The rule is ACCEPTED when ub95 <= FALSE_SHARE_MAX (5 %), i.e. T >= 20 lambda_ub: a
    rule with many true hits survives a stray decoy hit, one with few true hits needs a clean decoy
    record and enough offsets. With no decoys measured (n = 0) there is no gate (accepted)."""
    n = len(dh)
    tot = int(sum(dh))
    T = int(n_true)
    lam = float(tot / n) if n else 0.0
    lam_ub = poisson_ub(tot) / n if n else float("nan")
    ub95 = (lam_ub / T) if (n and T) else None
    accept = (ub95 is not None and ub95 <= FALSE_SHARE_MAX) or not n or not T
    return {"true": T, "decoy_hits": [int(x) for x in dh], "n_offsets": n, "decoy_total": tot,
            "decoy_mean": lam, "lambda": lam, "lambda_ub95": lam_ub, "expected_false": lam,
            "false_share_ub95": ub95, "verdict": ("accepted" if (accept and T) else "no true hits" if not T
                                                  else "rejected (false-share bound > 5 %)"),
            "off": (not accept) if off is None else bool(off)}


PARENT_MIN_X = 100.0            # a side-band / harmonic parent: median height >= 100x the median edge
PARENT_MIN_PRESENCE = 0.5
SB_MAX_REL = 1e-3               # the search bound (a cost bound: 4x the largest offset seen)
SB_MAX_FRAC = 2.0               # a side band is at most half its parent's height (sideband.SAT_HOLD_MIN_X)
SB_POS_SIGMA = 3.0              # the mirror position window: 3 sqrt(2) sigma ...
SB_POS_FWHM = 1.25              # ... or 1.25 line widths of the parent, whichever is wider: the two halves of
                                # a discrete side-band pair sit up to one line-shape period (1.05 widths)
                                # apart from mirror symmetry (measured: 0.99, 1.05, 1.08 at three parents)
#: side-band decoys: the mirror moved by 3 .. 22.5 line widths (clear of the position window), both signs
SB_DECOY_FW = tuple(sg * (3.0 + 0.5 * k) for k in range(40) for sg in (1, -1))
SB_COPRESENCE = 0.9
SB_AMP_X = 5.0                  # the two halves of a side-band pair: heights within 5x of each other
TRACE_MIN_SPECTRA = 30          # neutral_pairs.COVARY_MIN_SPECTRA
HARMONIC_N = (2, 3, 4)

ORIGIN_COLS = ("origin", "origin_basis", "origin_rule", "origin_parent")
TABLE_COLS = ["rule", "label", "ion_formula", "iso_label", "origin", "basis", "mz_target", "mz_obs", "presence",
              "n_labelled", "h_med", "parent", "ratio_med", "ratio_expected", "judged", "pass_share", "status",
              "impurity_share", "impurity_share_raw", "note"]


class Stamp:
    """The stamped series as m/z-sorted arrays, with per-spectrum lookups."""

    def __init__(self, ts: pd.DataFrame, spec: np.ndarray, n_spec: int, resolution=None):
        self.n = len(ts)
        self.n_spec = n_spec
        self.res = resolution
        mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
        self.o = np.argsort(mz, kind="mergesort")
        self.mz = mz[self.o]
        self.h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)[self.o]
        self.spec = spec[self.o]
        role = CC.object_array(ts["role"]) if "role" in ts.columns else np.full(self.n, None, object)
        self.unknown = pd.isna(role)[self.o]
        # an 'artifact' stamp is no reading: a library rule may give it the reagent class (a
        # per-file ringing flag on the reagent's own line); M0 / iso_child / reagent stamps never move
        self.relabel_ok = self.unknown | (role[self.o] == "artifact")
        self.reading = np.isin(role[self.o].astype(object), ["M0", "iso_child", "reagent"])
        self.role = role[self.o]
        self.lo, self.hi = (float(np.nanmin(mz)), float(np.nanmax(mz))) if self.n else (0.0, 0.0)
        self.labelled = np.zeros(self.n, dtype=bool)     # sorted positions already labelled

    def win(self, m: float) -> float:
        if self.res is not None:
            return WIN_FWHM * (float(self.res.coef) * m ** float(self.res.exponent)
                               + float(getattr(self.res, "offset", 0.0) or 0.0))
        return m * WIN_PPM_FALLBACK * 1e-6

    def in_window(self, m: float) -> bool:
        return self.lo <= m <= self.hi

    def at(self, m: float, *, unknown_only: bool = True, free_only: bool = False, library: bool = False):
        """(heights per spectrum, sorted position per spectrum (-1 none)) of the tallest peak
        within half a FWHM of m."""
        w = self.win(m)
        a, b = np.searchsorted(self.mz, [m - w, m + w])
        h = np.full(self.n_spec, np.nan)
        pos = np.full(self.n_spec, -1, dtype=np.int64)
        if b > a:
            idx = np.arange(a, b)
            if unknown_only:
                idx = idx[(self.relabel_ok if library else self.unknown)[idx]]
            if free_only:
                idx = idx[~self.labelled[idx]]
            if len(idx):
                s, hh = self.spec[idx], self.h[idx]
                o = np.lexsort((hh, s))
                idx, s = idx[o], s[o]
                last = np.r_[s[1:] != s[:-1], True]
                h[s[last]] = self.h[idx[last]]
                pos[s[last]] = idx[last]
        return h, pos


def _row(**kw) -> dict:
    r = {c: None for c in TABLE_COLS}
    r.update(kw)
    return r


def _nan_med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


# ---- the rules (one function each: (stamp, ..., shift) -> list of proposals) -------------

def library_m0(st: Stamp, lib: list[dict], shift: float = 0.0) -> list[dict]:
    out = []
    for e in lib:
        m = e["mz"] + shift
        if not st.in_window(m):
            continue
        h, pos = st.at(m, free_only=True, library=True)
        pres = float(np.isfinite(h).mean())
        _ha, posa = st.at(m, unknown_only=False)
        stamped = posa[(posa >= 0)]
        stamped = stamped[st.reading[stamped]] if len(stamped) else stamped
        reading = len(stamped) >= LIB_MIN_PRESENCE * st.n_spec
        srole = pd.Series(st.role[stamped]).mode().iloc[0] if reading else None
        ok = pres >= LIB_MIN_PRESENCE
        out.append(dict(rule="library", label=e["label"], ion_formula=e["ion_formula"], iso_label=None,
                        origin="reagent", basis=e["basis"], mz_target=m, pos=pos if ok else None,
                        presence=pres, h_med=_nan_med(h), status=("labelled" if ok else
                                                                  f"already stamped ({srole}; kept, annotated)"
                                                                  if reading else "absent"),
                        parent=None, accepted=ok, reading=reading))
    return out


def _parent_series(st: Stamp, e: dict):
    return st.at(e["mz"], unknown_only=False)[0]


#: the isotope lines of a library ion: (label, mass shift, per-atom abundance ratio, element[s]).
#: 17O and 2H are included -- on a reagent ion at 1e6-1e7 counts they are bright lines (15NO3-
#: 17O at ~7e3, the uronium monomer's 2H at ~2e3) that the analyte satellite set leaves out
_LINE_SHIFT = {"13C": 1.0033548378, "15N": 0.9970348944, "2H": 1.0062767, "17O": 1.0042169, "18O": 2.0042458,
               "2x13C": 2.0067096756, "2x18O": 4.0084915, "13C15N": 2.0003897, "13C18O": 3.0076006}
_PER_ATOM = {"C": 0.010815, "N": 0.003693, "H": 0.000115, "O17": 0.000381, "O18": 0.002055}
LIB_LINE_MIN_REL = 1e-4


def library_lines(ion_formula: str) -> list[tuple]:
    """[(shift, rel, label)] of a library ion's isotope lines with rel >= LIB_LINE_MIN_REL:
    13C, natural 15N (14N atoms only; a ^N label has no natural partner), 2H, 17O, 18O and the
    double substitutions 2x13C, 2x18O, 13C15N, 13C18O (binomial counts). None for an ion with an
    element outside chemistry.M (a metal-oxide source ion: its isotopologues are library rows)."""
    from peaky.chem import chemistry as C
    if not RG.predictable_isotopes(ion_formula):
        return []           # an element without an isotope table (a source metal oxide): no lines
    d = C.parse_formula(str(ion_formula).rstrip("+-"))
    nc, nn, nh, no = d.get("C", 0), d.get("N", 0), d.get("H", 0), d.get("O", 0)
    r = {"13C": nc * _PER_ATOM["C"], "15N": nn * _PER_ATOM["N"], "2H": nh * _PER_ATOM["H"],
         "17O": no * _PER_ATOM["O17"], "18O": no * _PER_ATOM["O18"],
         "2x13C": nc * (nc - 1) / 2 * _PER_ATOM["C"] ** 2, "2x18O": no * (no - 1) / 2 * _PER_ATOM["O18"] ** 2,
         "13C15N": nc * nn * _PER_ATOM["C"] * _PER_ATOM["N"], "13C18O": nc * no * _PER_ATOM["C"] * _PER_ATOM["O18"]}
    return sorted((_LINE_SHIFT[k], v, k) for k, v in r.items() if v >= LIB_LINE_MIN_REL)


def library_satellites(st: Stamp, lib: list[dict], shift: float = 0.0) -> list[dict]:
    out = []
    for e in lib:
        lines = [(d, rel, lab) for d, rel, lab in library_lines(e["ion_formula"])
                 if st.in_window(e["mz"] + d + shift)]
        if not lines:
            continue
        if st.in_window(e["mz"]):
            hp = _parent_series(st, e)
            for d, rel, lab in lines:
                m = e["mz"] + d + shift
                hl, pos = st.at(m, free_only=True, library=True)
                both = np.isfinite(hl) & np.isfinite(hp)
                q = hl[both] / (hp[both] * rel)
                passed = np.zeros(st.n_spec, bool)
                passed[both] = (q >= SAT_RATIO[0]) & (q <= SAT_RATIO[1])
                judged = int(both.sum())
                share = float(passed.sum() / judged) if judged else 0.0
                ok = judged >= SAT_MIN_JUDGED and share >= SAT_MIN_SHARE
                out.append(dict(rule="library isotope line", label=f"{e['label']} {lab}", ion_formula=e["ion_formula"],
                                iso_label=lab, origin="isotopologue", basis="reagent isotope line", mz_target=m,
                                pos=np.where(passed, pos, -1) if ok else None, presence=float(np.isfinite(hl).mean()),
                                h_med=_nan_med(hl), parent=e["label"], ratio_med=float(np.median(q)) if judged else np.nan,
                                ratio_expected=rel, judged=judged, pass_share=share,
                                status="labelled" if ok else "not coherent", accepted=ok))
        else:
            # parent outside the scan window: two lines must hold their mutual ratio
            ser = [(d, rel, lab, *st.at(e["mz"] + d + shift, free_only=True, library=True)) for d, rel, lab in lines]
            done = set()
            if len(ser) == 1:
                # a single line in the window: its exact position and its presence (the library M0
                # rule's test); the rule-level decoys bound the chance hit
                d, rel, lab, hh, pp = ser[0]
                pres = float(np.isfinite(hh).mean())
                ok = pres >= LIB_MIN_PRESENCE
                out.append(dict(rule="library isotope line (parent out of window)", label=f"{e['label']} {lab}",
                                ion_formula=e["ion_formula"], iso_label=lab, origin="isotopologue",
                                basis="reagent isotope line", mz_target=e["mz"] + d + shift,
                                pos=pp if ok else None, presence=pres, h_med=_nan_med(hh),
                                parent=f"{e['label']} (out of window); single line by presence",
                                ratio_expected=rel, status="labelled" if ok else "absent", accepted=ok))
            for i in range(len(ser)):
                for j in range(i + 1, len(ser)):
                    d1, r1, l1, h1, p1 = ser[i]
                    d2, r2, l2, h2, p2 = ser[j]
                    both = np.isfinite(h1) & np.isfinite(h2)
                    judged = int(both.sum())
                    q = (h1[both] / h2[both]) / (r1 / r2)
                    passed = np.zeros(st.n_spec, bool)
                    passed[both] = (q >= 1 / SAT_PAIR_X) & (q <= SAT_PAIR_X)
                    share = float(passed.sum() / judged) if judged else 0.0
                    ok = judged >= SAT_MIN_JUDGED and share >= SAT_MIN_SHARE
                    for (d, rel, lab, hh, pp) in ((d1, r1, l1, h1, p1), (d2, r2, l2, h2, p2)):
                        if ok and lab in done:
                            continue
                        out.append(dict(rule="library isotope line (parent out of window)",
                                        label=f"{e['label']} {lab}", ion_formula=e["ion_formula"], iso_label=lab,
                                        origin="isotopologue", basis="reagent isotope line", mz_target=e["mz"] + d + shift,
                                        pos=np.where(passed, pp, -1) if ok else None,
                                        presence=float(np.isfinite(hh).mean()), h_med=_nan_med(hh),
                                        parent=f"{e['label']} (out of window); pair {l1}/{l2}",
                                        ratio_med=float(np.median(q)) if judged else np.nan, ratio_expected=r1 / r2,
                                        judged=judged, pass_share=share,
                                        status="labelled" if ok else "pair not coherent", accepted=ok))
                        if ok:
                            done.add(lab)
    return out


def _n15(formula: str) -> int:
    from peaky.chem import chemistry as C
    return int(C.parse_formula(str(formula).rstrip("+-")).get("^N", 0))


SAT_LINE_X = 1.5      # a parent whose own isotope line reads > 1.5x its prediction is compressed (saturated)


def _saturated(st: Stamp, e: dict, hp: np.ndarray):
    """(flag, observed/predicted) of a library parent's own first isotope line: a saturated
    (compressed) parent reads its line high. None when the line is not measurable."""
    from peaky.batch import timeseries as TS
    lines = TS._predicted_lines(e["ion_formula"])
    if not lines:
        return None, np.nan
    d, rel, _lab = lines[0]
    hl = st.at(e["mz"] + d, unknown_only=False)[0]
    both = np.isfinite(hl) & np.isfinite(hp)
    if both.sum() < TWIN_MIN_SPECTRA:
        return None, np.nan
    q = float(np.median(hl[both] / hp[both])) / rel
    return bool(q > SAT_LINE_X), q


def impurity_f(st: Stamp, lib: list[dict], exclude: str | None = None) -> tuple[float, str, list]:
    """(f, source, per-ion rows): the batch's 14N impurity fraction of the 15N reagent -- the
    lowest p05 of twin / parent / j over the library ions whose parent is NOT saturated (its own
    isotope line not read high; the ion `exclude` left out, so a twin's impurity share is never
    measured from its own pair)."""
    rows = []
    for e in lib:
        j = _n15(e["ion_formula"])
        if j < 1 or not st.in_window(e["mz"] - TWIN_SHIFT) or not st.in_window(e["mz"]):
            continue
        hp = _parent_series(st, e)
        ht = st.at(e["mz"] - TWIN_SHIFT, unknown_only=False)[0]
        both = np.isfinite(hp) & np.isfinite(ht)
        if both.sum() >= TWIN_MIN_SPECTRA:
            r = ht[both] / hp[both] / j
            sat, q = _saturated(st, e, hp)
            rows.append({"label": e["label"], "j": j, "n": int(both.sum()), "f_p05": float(np.quantile(r, TWIN_F_Q)),
                         "ratio_med_over_j": float(np.median(r)), "h_parent_med": float(np.median(hp[both])),
                         "own_line_obs_over_pred": q, "saturated": sat})
    use = [r for r in rows if r["saturated"] is False and r["label"] != exclude]
    src = "batch (p05 of twin/parent/j, lowest over unsaturated ions"
    if not use:
        use = [r for r in rows if r["saturated"] is None and r["label"] != exclude]
        src = "batch (p05 of twin/parent/j, lowest over ions whose saturation could not be checked"
    if use:
        # the LOWEST lower envelope: ambient 14N (HNO3, HONO) only raises an ion's twin ratio
        best = min(use, key=lambda r: r["f_p05"])
        return float(best["f_p05"]), f"{src}; from {best['label']})", rows
    return (1 - LABEL_PURITY) / LABEL_PURITY, f"label purity {LABEL_PURITY}", rows


def impurity_twins(st: Stamp, lib: list[dict], f: float, shift: float = 0.0) -> list[dict]:
    out = []
    for e in lib:
        j = _n15(e["ion_formula"])
        m = e["mz"] - TWIN_SHIFT + shift
        if j < 1 or not st.in_window(m) or not st.in_window(e["mz"]):
            continue
        hp = _parent_series(st, e)
        ha, posa = st.at(m, unknown_only=False)
        hu, posu = st.at(m, free_only=True, library=True)
        both_a = np.isfinite(ha) & np.isfinite(hp)
        st_pos = posa[both_a]
        is_reading = len(st_pos) > 0 and st.reading[st_pos].mean() >= 0.5
        if is_reading:
            if shift == 0.0:
                # the impurity share from an f measured on the OTHER library ions (not this pair)
                f_o, f_src, _r = impurity_f(st, lib, exclude=e["label"])
                raw = float(np.median(j * f_o * hp[both_a] / ha[both_a]))
                # the share of the twin's height the reagent's 14N impurity explains, in [0, 1]; a raw
                # value above 1 means the twin is smaller than f (from the OTHER ions) predicts -- the
                # line is all impurity at that f and the ions' f values differ (noted, clipped to 1)
                share = min(max(raw, 0.0), 1.0)
                note = (f"impurity f from {f_src}; raw share {raw:.3f} > 1: the ions' f differ, the twin is "
                        f"all impurity at this f" if raw > 1 else f"impurity f from {f_src}")
                out.append(dict(rule="14N impurity twin", label=f"{e['label']} 14N twin", ion_formula=e["ion_formula"],
                                iso_label="14N", origin=None, basis="added reagent", mz_target=m, pos=None,
                                presence=float(np.isfinite(ha).mean()), h_med=_nan_med(ha), parent=e["label"],
                                ratio_med=float(np.median(ha[both_a] / hp[both_a])), ratio_expected=j * f,
                                judged=int(both_a.sum()), status="reading kept (annotated)", impurity_share=share,
                                impurity_share_raw=raw, note=note, accepted=False, reading=True))
            continue
        both = np.isfinite(hu) & np.isfinite(hp)
        judged = int(both.sum())
        q = hu[both] / (hp[both] * j * f)
        passed = np.zeros(st.n_spec, bool)
        passed[both] = (q >= 1 / TWIN_X) & (q <= TWIN_X)
        share = float(passed.sum() / judged) if judged else 0.0
        ok = judged >= SAT_MIN_JUDGED and share >= SAT_MIN_SHARE
        out.append(dict(rule="14N impurity twin", label=f"{e['label']} 14N twin", ion_formula=e["ion_formula"],
                        iso_label="14N", origin="reagent", basis="added reagent", mz_target=m,
                        pos=np.where(passed, posu, -1) if ok else None, presence=float(np.isfinite(hu).mean()),
                        h_med=_nan_med(hu), parent=e["label"], ratio_med=float(np.median(q)) * j * f if judged else np.nan,
                        ratio_expected=j * f, judged=judged, pass_share=share,
                        status="labelled" if ok else "not at the impurity ratio", accepted=ok))
    return out


# ---- FT side bands and harmonics ------------------------------------------------------------

class Traces:
    """The traces of a set of sorted peak positions (half-FWHM join), with their per-spectrum
    height series."""

    def __init__(self, st: Stamp, mask_sorted: np.ndarray, min_spectra: int = TRACE_MIN_SPECTRA):
        from peaky.batch import budget_ts as BT
        pos = np.flatnonzero(mask_sorted)
        tid = BT.trace_ids(st.mz[pos], resolution=st.res)
        self.pos_of = {}
        rows = []
        if len(pos):
            starts = np.r_[0, np.flatnonzero(np.diff(tid)) + 1]
            ends = np.r_[starts[1:], len(pos)]
            for a, b in zip(starts, ends):
                pp = pos[a:b]
                ns = len(np.unique(st.spec[pp]))
                if ns < min_spectra:
                    continue
                rows.append((float(np.median(st.mz[pp])), float(np.median(st.h[pp])), ns / st.n_spec))
                self.pos_of[len(rows) - 1] = pp
        self.mz = np.array([r[0] for r in rows])
        self.hmed = np.array([r[1] for r in rows])
        self.pres = np.array([r[2] for r in rows])
        self.st = st

    def series(self, i: int):
        """(heights per spectrum, sorted position per spectrum) of trace i (tallest per spectrum)."""
        st = self.st
        pp = self.pos_of[i]
        h = np.full(st.n_spec, np.nan)
        pos = np.full(st.n_spec, -1, dtype=np.int64)
        s, hh = st.spec[pp], st.h[pp]
        o = np.lexsort((hh, s))
        pp, s = pp[o], s[o]
        last = np.r_[s[1:] != s[:-1], True]
        h[s[last]] = st.h[pp[last]]
        pos[s[last]] = pp[last]
        return h, pos

    def near(self, m: float, tol: float) -> list[int]:
        a, b = np.searchsorted(self.mz, [m - tol, m + tol])
        return list(range(a, b))


SB_PAIR_R = 0.5    # the two halves of a pair co-vary: r of their log heights over the shared spectra


def _pair_test(h1, h2, hours, curve, tol) -> tuple[bool, dict]:
    """A side-band pair co-varies: the ratio test on L / L' passes, or the two halves are present
    together (>= SB_COPRESENCE of the spectra holding either) with log heights correlated at >=
    SB_PAIR_R. The amplitudes of a saturated parent's side bands follow the ion load and need not
    hold one ratio (a 64x asymmetric pair around a fluorinated acid fails the ratio test), so the
    ratio test alone is not required; the rule's own decoys bound the chance pairs."""
    from peaky.batch import ratiotest as RT
    st = RT.proportional(h1, h2, hours, curve, tol)
    both = np.isfinite(h1) & np.isfinite(h2)
    either = np.isfinite(h1) | np.isfinite(h2)
    cop = float(both.sum() / either.sum()) if either.any() else 0.0
    st["copresence"] = cop
    r = float(np.corrcoef(np.log(h1[both]), np.log(h2[both]))[0, 1]) if both.sum() >= TRACE_MIN_SPECTRA else np.nan
    st["r_pair"] = r
    if st["verdict"] == RT.PASS:
        return True, st
    if both.sum() >= TRACE_MIN_SPECTRA and cop >= SB_COPRESENCE and np.isfinite(r) and r >= SB_PAIR_R:
        return True, st
    return False, st


class SBContext:
    """Shared inputs of the side-band and harmonic rules (built once per label call)."""

    def __init__(self, st: Stamp, hours, sigma_ppm, curve, tol):
        self.st, self.hours, self.curve, self.tol = st, hours, curve, tol
        self.sigma = float(sigma_ppm) if sigma_ppm is not None and np.isfinite(float(sigma_ppm)) else 0.25
        edge = pd.Series(st.h).groupby(st.spec).quantile(0.01)
        self.edge_med = float(edge.median()) if len(edge) else 0.0
        allt = Traces(st, np.ones(st.n, dtype=bool))
        keep = (allt.pres >= PARENT_MIN_PRESENCE) & (allt.hmed >= PARENT_MIN_X * self.edge_med)
        self.parents = [(float(allt.mz[i]), float(allt.hmed[i]), allt.series(i)[0]) for i in np.flatnonzero(keep)]
        self.common = None
        self.refresh()

    def refresh(self):
        """Rebuild the unknown traces after a rule labelled peaks (each side-band rule reads the stamp as
        the rules before it left it)."""
        st = self.st
        self.unk = Traces(st, st.unknown & ~st.labelled)
        self._ser = {}
        self._ring = None

    def ser(self, i):
        if i not in self._ser:
            self._ser[i] = self.unk.series(i)
        return self._ser[i]

    def postol(self, m):
        return SB_POS_SIGMA * np.sqrt(2.0) * self.sigma * 1e-6 * m


def sidebands(cx: SBContext, shift: float = 0.0) -> list[dict]:
    st, U = cx.st, cx.unk
    out, used = [], set()
    if not len(U.mz):
        return out
    for mp, hp, _hs in cx.parents:
        fw = 2 * st.win(mp)
        for i in U.near(mp, SB_MAX_REL * mp):
            dl = U.mz[i] - mp
            if dl < fw * 0.5 or U.hmed[i] > hp / SB_MAX_FRAC or i in used:
                continue
            mirror = 2 * mp - U.mz[i] + shift * fw          # decoys: the mirror moved by `shift` line widths
            tol = max(cx.postol(mirror), SB_POS_FWHM * fw)
            # the two halves of one modulation have equal amplitudes to first order: within SB_AMP_X,
            # the closest in height first (a 64x weaker "partner" is a lobe of the parent's own line)
            cands = [j for j in U.near(mirror, tol) if j != i and U.hmed[j] <= hp / SB_MAX_FRAC and j not in used
                     and 1.0 / SB_AMP_X <= U.hmed[j] / U.hmed[i] <= SB_AMP_X]
            cands.sort(key=lambda j: abs(np.log(U.hmed[j] / U.hmed[i])))
            for j in cands:
                h1, p1 = cx.ser(i)
                h2, p2 = cx.ser(j)
                ok, stt = _pair_test(h1, h2, cx.hours, cx.curve, cx.tol)
                if not ok:
                    continue
                used.update((i, j))
                for (hh, pp, mm) in ((h1, p1, U.mz[i]), (h2, p2, U.mz[j])):
                    out.append(dict(rule="side band", label=f"side band of {mp:.4f} at {mm - mp:+.4f}",
                                    ion_formula=None, iso_label=None, origin="artifact", basis="side band",
                                    mz_target=mm, pos=pp, presence=float(np.isfinite(hh).mean()), h_med=_nan_med(hh),
                                    parent=f"{mp:.4f}", ratio_med=stt.get("k"), judged=stt.get("n"),
                                    pass_share=stt.get("copresence"),
                                    status=f"labelled (pair test {stt.get('verdict')})", accepted=True))
                break
    return out


# ---- line-shape satellites, per-parent gates, one-sided side bands --------------------------
#
# WHAT THE DATA SHOW (12 field batches; confirmed by an independent lattice test at 11 parent ions
# in 9 batches): the unknown traces close to a bright parent sit on ONE lattice of FREQUENCY
# offsets. A side lobe of a truncated / apodised transient, and a side band of a fixed modulation
# frequency, lie at a fixed frequency offset from their line; with m ~ f^-2 that is dm ~ m^(3/2).
# So u = dm / m_P^1.5 is the same number at every parent of a batch (measured exponent between
# parents an octave apart: 1.49-1.51), and the comb is mirror-symmetric about the parent's own
# centroid to 0.03-0.07 line widths. Far from the line the same parent carries a periodic comb
# (period ~1.03 line widths) that is not replicated at weaker parents.
# The parents are AGC-held (flat within +-4 %), so "the satellite tracks its parent" and "exists
# only above a saturation height" cannot be tested; position can.
#
# RULE. An unknown trace L at x line widths from a parent P (RING_X_MIN <= |x| <= RING_X_MAX, at
# most RING_MAX_FRAC of P) is a line-shape satellite when BOTH hold:
#   * MIRROR: a non-reading trace (at most RING_MAX_FRAC of P) sits at -x within RING_TOL_X line
#     widths about the same parent;
#   * LATTICE (the positive evidence): |u| of L is occupied about ANOTHER bright parent of the
#     batch (a non-reading trace there, either sign, within RING_TOL_X of P's line widths, at the
#     same relative height within RING_RATIO_X) -- one frequency lattice shared by two ions; or L's
#     pair belongs to a periodic comb of P: at least RING_COMB_MIN mirror pairs chained at one or
#     two periods of P's own comb (the median spacing of consecutive pairs, 0.8-1.3 line widths).
# A line with a matching offset at another parent but no mirror is NOT labelled (the "shared offset
# only" clause of the first version: its chance share could not be bounded, 22-28 % under a
# same-density null).
#
# GATE, per parent -- what it measures. NOT a decoy rate. Displacing the candidate window tests
# empty mass regions (9 of 10 such windows hold no candidate), so its "0 hits" bounds nothing.
# The null used here has candidates: the unrelated lines inside P's own window. Each of them is
# either labelled by chance or left unconfirmed, so their number is at most U / (1 - c), where U is
# the number of UNCONFIRMED candidates in the window and c the COVERAGE: the share of the window in
# which a line dropped at a random offset would be labelled by the forest that is there (mirror
# AND lattice; the relative-height clause is ignored, so c is an upper value). The expected false
# labels are at most c U / (1 - c); a parent is kept when that is at most FALSE_SHARE_MAX of its
# labels. The record says so in its field names (`unconfirmed`, `coverage`, `expected_false_max`,
# `false_share_max`); it has no `decoy_*` field.
# The exponent is reported per batch (`exponent_scan`: cross-parent matches at 1.40 .. 1.60) -- it
# peaks at 1.5 where the parents are far enough apart in mass to tell.
RING_X_MIN = 1.5        # closer than this is the parent's own line (traces join at half a FWHM)
RING_X_MAX = 150.0      # the search bound in line widths (the farthest comb seen: +-135)
RING_TOL_X = 0.15       # position agreement in line widths (measured: mirror 0.03-0.07, across parents 0.03-0.12)
RING_MAX_FRAC = 0.01    # a line-shape satellite is at most 1 % of its parent (measured: <= 0.7 %)
RING_RATIO_X = 3.0      # the same satellite of two parents has the same relative height within 3x
RING_EXPONENT = 1.5     # a fixed frequency offset: dm ~ m^(3/2)
RING_COMB_MIN = 4       # mirror pairs chained at the comb period that make a comb
RING_COMB_P = (0.8, 1.3)   # the comb period lies in this range of line widths (measured 1.025-1.05)
RING_COV_STEP = 0.02    # coverage is read on a grid of this step (line widths)
RING_EXP_SCAN = (1.40, 1.45, 1.50, 1.55, 1.60)


def _window_clear(lo: float, hi: float) -> bool:
    """A displaced window [lo, hi] (Da, relative to the parent) holds no real mass relation of the
    parent: no isotope / hydrogen spacing, none of their pairwise sums (2, 3, 4 Da) or differences."""
    rel = np.asarray(MASS_RELATIONS)
    forb = np.r_[rel, [x + y for x in rel for y in rel], [x - y for x in rel for y in rel if x != y]]
    forb = np.r_[forb, -forb]
    return not bool(((forb >= lo - DECOY_CLEAR_DA) & (forb <= hi + DECOY_CLEAR_DA)).any())


class _Ring:
    """Every (parent, neighbour trace) pair of the batch: x in the parent's line widths, the
    frequency offset u = dm / m_P^exponent, the relative height. Witnesses are non-reading traces
    (unknown or artifact-stamped); candidates are the mostly-unknown ones."""

    def __init__(self, cx: "SBContext", exponent: float = RING_EXPONENT):
        st = cx.st
        W = Traces(st, ~st.reading & ~st.labelled)        # a stamped reading never witnesses
        self.W, self.cx = W, cx
        self.fw = np.array([2 * st.win(mp) for mp, _h, _s in cx.parents])
        self.mp = np.array([mp for mp, _h, _s in cx.parents])
        self.hp = np.array([h for _m, h, _s in cx.parents])
        self.bound = np.minimum(SB_MAX_REL * self.mp, RING_X_MAX * self.fw) if len(self.mp) else np.zeros(0)
        ex, er, ep, et = [], [], [], []
        for ip in range(len(self.mp)):
            for i in W.near(self.mp[ip], self.bound[ip]):
                x = (W.mz[i] - self.mp[ip]) / self.fw[ip]
                if abs(x) < RING_X_MIN or W.hmed[i] > RING_MAX_FRAC * self.hp[ip]:
                    continue
                ex.append(x), er.append(W.hmed[i] / self.hp[ip]), ep.append(ip), et.append(i)
        self.x, self.r = np.asarray(ex, float), np.asarray(er, float)
        self.p, self.t = np.asarray(ep, np.int64), np.asarray(et, np.int64)
        unk = np.array([st.unknown[W.pos_of[i]].mean() >= 0.5 for i in range(len(W.mz))], dtype=bool)
        self.cand = unk[self.t] if len(self.t) else np.zeros(0, bool)
        self.exponent = exponent
        # per parent: sorted x, and |u| in frequency units (line widths of the parent x fw / m^e)
        self.of = {ip: np.flatnonzero(self.p == ip) for ip in range(len(self.mp))}
        self.kf = self.fw / np.power(self.mp, exponent) if len(self.mp) else np.zeros(0)   # u per line width
        self.au = np.abs(self.x) * self.kf[self.p] if len(self.x) else np.zeros(0)
        self._solve()

    # -- the two clauses, for real entries and for a hypothetical line at offset xs of parent ip
    def _mirror(self, ip: int, xs: np.ndarray, skip: np.ndarray | None = None) -> np.ndarray:
        e = self.of[ip]
        xe = np.sort(self.x[e])
        if not len(xe):
            return np.zeros(len(xs), bool)
        a = np.searchsorted(xe, -xs - RING_TOL_X, "left")
        b = np.searchsorted(xe, -xs + RING_TOL_X, "right")
        return b > a

    def _shared(self, ip: int, xs: np.ndarray, rs: np.ndarray | None = None) -> np.ndarray:
        """|u| of a line at xs about parent ip is occupied about another parent (either sign); with
        `rs` (relative heights) the witness must also agree within RING_RATIO_X."""
        o = np.flatnonzero(self.p != ip)
        out = np.zeros(len(xs), bool)
        if not len(o):
            return out
        k = np.argsort(self.au[o])
        au, ro = self.au[o][k], self.r[o][k]
        u = np.abs(xs) * self.kf[ip]
        tol = RING_TOL_X * self.kf[ip]
        a = np.searchsorted(au, u - tol, "left")
        b = np.searchsorted(au, u + tol, "right")
        if rs is None:
            return b > a
        for j in np.flatnonzero(b > a):
            w = ro[a[j]:b[j]]
            out[j] = bool(((w <= rs[j] * RING_RATIO_X) & (w >= rs[j] / RING_RATIO_X)).any())
        return out

    def _comb_of(self, ip: int):
        """(period, teeth) of parent ip's periodic comb, or (None, empty): teeth = the |x| of its
        mirror pairs that chain at one or two periods, when at least RING_COMB_MIN do."""
        e = self.of[ip]
        if not len(e):
            return None, np.zeros(0)
        m = self._mirror(ip, self.x[e])
        a = np.sort(np.abs(self.x[e][m]))
        if len(a) < 2:
            return None, np.zeros(0)
        a = a[np.r_[True, np.diff(a) > RING_TOL_X]]            # the two halves of a pair are one tooth
        d = np.diff(a)
        d = d[(d >= RING_COMB_P[0]) & (d <= RING_COMB_P[1])]
        if len(d) < RING_COMB_MIN - 1:
            return None, np.zeros(0)
        per = float(np.median(d))
        dist = np.abs(a[:, None] - a[None, :])
        chained = ((np.abs(dist - per) <= RING_TOL_X) | (np.abs(dist - 2 * per) <= RING_TOL_X)).any(axis=1)
        teeth = a[chained]
        return (per, teeth) if len(teeth) >= RING_COMB_MIN else (None, np.zeros(0))

    def _on_comb(self, ip: int, xs: np.ndarray) -> np.ndarray:
        per, teeth = self.comb[ip]
        if per is None:
            return np.zeros(len(xs), bool)
        d = np.abs(np.abs(xs)[:, None] - teeth[None, :])
        return ((d <= RING_TOL_X) | (np.abs(d - per) <= RING_TOL_X) | (np.abs(d - 2 * per) <= RING_TOL_X)).any(axis=1)

    def _solve(self):
        n = len(self.x)
        self.comb = {ip: self._comb_of(ip) for ip in self.of}
        self.mirror, self.shared, self.oncomb = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        for ip, e in self.of.items():
            if len(e):
                self.mirror[e] = self._mirror(ip, self.x[e])
                self.shared[e] = self._shared(ip, self.x[e], self.r[e])
                self.oncomb[e] = self._on_comb(ip, self.x[e])
        self.label = self.cand & self.mirror & (self.shared | self.oncomb)

    def coverage(self, ip: int) -> float:
        """The share of parent ip's window in which a line dropped at a random offset would be
        labelled by the forest that is there (mirror AND lattice; no height clause: an upper value)."""
        xb = self.bound[ip] / self.fw[ip]
        g = np.arange(RING_X_MIN, xb, RING_COV_STEP)
        g = np.r_[-g[::-1], g]
        if not len(g):
            return 0.0
        ok = self._mirror(ip, g) & (self._shared(ip, g) | self._on_comb(ip, g))
        return float(ok.mean())

    def exponent_scan(self) -> dict:
        """Cross-parent position matches (candidate entries with a mirror whose |u| is occupied at
        another parent) at each trial exponent: the lattice is a FREQUENCY lattice where the count
        peaks at 1.5. Only parents far enough apart in mass can tell the exponents apart."""
        out = {}
        for e in RING_EXP_SCAN:
            kf = self.fw / np.power(self.mp, e)
            au = np.abs(self.x) * kf[self.p]
            cnt = 0
            for ip, idx in self.of.items():
                o = np.flatnonzero(self.p != ip)
                if not len(idx) or not len(o):
                    continue
                s_ = np.sort(au[o])
                u = au[idx][self.mirror[idx] & self.cand[idx]]
                tol = RING_TOL_X * kf[ip]
                cnt += int((np.searchsorted(s_, u + tol, "right") > np.searchsorted(s_, u - tol, "left")).sum())
            out[f"{e:.2f}"] = cnt
        return out


def _ring(cx: SBContext) -> _Ring:
    if getattr(cx, "_ring", None) is None:
        cx._ring = _Ring(cx)
    return cx._ring


def lineshape(cx: SBContext, shift: float = 0.0) -> list[dict]:
    """Line-shape satellites of a bright parent (module note, line-shape satellites): mirror AND lattice. One parent
    per trace: the brightest parent it is confirmed at. (`shift` is unused: this rule has no
    shifted-position decoy; its gate is `lineshape_gate`.)"""
    R = _ring(cx)
    st = cx.st
    best: dict = {}
    for e in np.flatnonzero(R.label):
        t = int(R.t[e])
        if t not in best or R.hp[R.p[e]] > R.hp[R.p[best[t]]]:
            best[t] = int(e)
    out = []
    for t, e in sorted(best.items()):
        mp = float(R.mp[R.p[e]])
        pp = R.W.pos_of[t]
        h = np.full(st.n_spec, np.nan)
        pos = np.full(st.n_spec, -1, dtype=np.int64)
        s_, hh = st.spec[pp], st.h[pp]
        o = np.lexsort((hh, s_))
        pp, s_ = pp[o], s_[o]
        last = np.r_[s_[1:] != s_[:-1], True]
        h[s_[last]] = st.h[pp[last]]
        pos[s_[last]] = pp[last]
        how = "mirror + " + ("same frequency offset at another parent" if R.shared[e] else "periodic comb")
        out.append(dict(rule="line-shape satellite", label=f"line-shape satellite of {mp:.4f} at {R.x[e]:+.2f} FWHM",
                        ion_formula=None, iso_label=None, origin="artifact", basis="line-shape satellite",
                        mz_target=float(R.W.mz[t]), pos=pos, presence=float(np.isfinite(h).mean()),
                        h_med=_nan_med(h), parent=f"{mp:.4f}", ratio_med=float(R.r[e]), ratio_expected=None,
                        judged=None, pass_share=None, status=f"labelled ({how})", accepted=True,
                        note=f"x = {R.x[e]:+.3f} line widths; dm / m^1.5 = {R.x[e] * R.kf[R.p[e]]:+.4e}"))
    return out


def lineshape_gate(cx: SBContext, props: list[dict]) -> dict:
    """The per-parent gate of the line-shape rule (module note, line-shape satellites, GATE): for every parent with
    labels, the expected false labels are at most coverage x unconfirmed / (1 - coverage); the
    parent is kept when that is at most FALSE_SHARE_MAX of its labels. This is a bound from the
    unconfirmed candidates of the parent's own window, NOT a decoy rate."""
    R = _ring(cx)
    lab: dict = {}
    for p_ in props:
        if p_.get("accepted"):
            lab[p_["parent"]] = lab.get(p_["parent"], 0) + 1
    per, keep = {}, []
    for ip in range(len(R.mp)):
        key = f"{R.mp[ip]:.4f}"
        e = R.of[ip]
        n_c = int(R.cand[e].sum()) if len(e) else 0
        T = lab.get(key, 0)
        if not n_c and not T:
            continue
        # unconfirmed = the parent's candidates that carry no label (whatever parent labelled them)
        labelled_t = {int(R.t[j]) for j in np.flatnonzero(R.label)}
        U = int(sum(1 for j in e if R.cand[j] and int(R.t[j]) not in labelled_t))
        c = R.coverage(ip)
        exp_false = c * U / (1.0 - c) if c < 1.0 else float("inf")
        share = (exp_false / T) if T else None
        ok = bool(T and share <= FALSE_SHARE_MAX)
        per_, teeth = R.comb[ip]
        per[key] = {"true": T, "candidates": n_c, "unconfirmed": U, "coverage": c, "expected_false_max": exp_false,
                    "false_share_max": share, "comb_period_fwhm": per_, "comb_teeth": int(len(teeth)),
                    "verdict": ("accepted" if ok else "no true hits" if not T
                                else "rejected (expected false labels > 5 % of the labels)"), "off": bool(T) and not ok}
        if ok:
            keep.append(key)
    T = sum(per[k]["true"] for k in keep)
    ef = float(sum(per[k]["expected_false_max"] for k in keep))
    scan = R.exponent_scan() if len(R.x) else {}
    top = max(scan.values()) if scan else 0
    return {"true": T, "null": "unconfirmed candidates of the parent's own window x coverage (not a decoy rate)",
            "unconfirmed": int(sum(per[k]["unconfirmed"] for k in keep)), "expected_false_max": ef,
            "false_share_max": (ef / T) if T else None,
            "verdict": "accepted" if T else "no true hits" if not any(v["true"] for v in per.values())
            else "rejected (expected false labels > 5 % of the labels)",
            "off": not T and any(v["true"] for v in per.values()), "per_parent": per, "parents_accepted": keep,
            "parents_tested": len(per), "true_all_parents": int(sum(v["true"] for v in per.values())),
            "lattice": {"exponent": RING_EXPONENT, "exponent_scan": scan,
                        # resolved = the batch's parents are far enough apart in mass to tell the exponents
                        # apart: the count peaks at 1.5 and falls to half or less at 1.40 AND at 1.60
                        "exponent_resolved": bool(scan and top >= 6 and scan.get("1.50", 0) == top
                                                  and max(scan.get("1.40", 0), scan.get("1.60", 0)) <= top / 2)}}


# one-sided side band: one line beside a parent, its mirror absent FOR A STATED REASON -- the mirror
# position lies outside the scan range, or a brighter line sits on it (masked), or a partner at
# 1 / SB_AMP_X of the line would be under the noise (EDGE_X x the batch's median edge). A line whose
# partner would have been seen and is not there is no side band: it is left unlabelled. The line
# can only be read where the parent VARIES (the ratio test must be testable and PASS): a fixed
# multiple of its parent through the parent's own variation, the batch's common mode removed.
ONE_X_MAX = 12.0          # the window: +-12 line widths about the parent
ONE_MAX_FRAC = 0.5        # at most half the parent (SB_MAX_FRAC)
ONE_MIN_R = 0.9           # log heights correlate at >= 0.9 over the shared spectra
ONE_EDGE_X = 3.0          # a partner is 'under the noise' below 3x the batch's median edge
#: the window moved by j window widths (200 windows: one true hit needs >= 60 clean offsets per half)
ONE_DECOY_J = tuple(sg * j for j in range(1, 101) for sg in (1, -1))


#: isotopic fine structure of a C/H/N/O species: the differences of two isotope spacings at one nominal
#: mass (17O vs 13C 0.9 mDa, 2H vs 17O 2.1, 2x13C vs 18O 2.5, 2H vs 13C 2.9, 18O vs 13C15N 3.9,
#: 13C vs 15N 6.3, 17O vs 15N 7.2, 2H vs 15N 9.2). A line at such an offset from a parent that is
#: itself an isotope line is another isotope line of the same species: it co-varies by nature
_FINE_M1 = (1.0033548378, 0.9970348944, 1.0062767, 1.0042169)
_FINE_M2 = (2.0042458, 2.0067096756, 2.0003897)
_FINE = np.array(sorted({round(a - b, 6) for grp in (_FINE_M1, _FINE_M2) for a in grp for b in grp if a != b}))


def _one_windows_clear(mp: float, fw: float, j: int) -> bool:
    """A decoy window (the +-ONE_X_MAX window moved by j widths) must hold no real mass relation
    of the parent (isotope lines co-vary with it: a physical relation, not chance)."""
    c = j * 2 * ONE_X_MAX * fw
    return _window_clear(c - ONE_X_MAX * fw, c + ONE_X_MAX * fw)


def _one_clear(st: Stamp, mp: float, j: int) -> bool:
    fw = 2 * st.win(mp)
    c = mp + j * 2 * ONE_X_MAX * fw
    return _one_windows_clear(mp, fw, j) and st.lo <= c - ONE_X_MAX * fw and c + ONE_X_MAX * fw <= st.hi


def onesided(cx: SBContext, shift: float = 0.0) -> list[dict]:
    """One-sided side bands (module note, one-sided side bands). `shift` = j moves the window by j window widths
    (decoys: the same test on the unknown traces of a window that holds no relation of the
    parent). A parent's decoy windows are the ONE_DECOY_J that are clear for it."""
    from peaky.batch import ratiotest as RT
    st, U = cx.st, cx.unk
    out = []
    if not len(U.mz):
        return out
    j = int(round(shift))
    for mp, hp, hs in cx.parents:
        fw = 2 * st.win(mp)
        if j and not _one_clear(st, mp, j):
            continue
        c = mp + j * 2 * ONE_X_MAX * fw
        for i in U.near(c, ONE_X_MAX * fw):
            if abs(U.mz[i] - mp) < RING_X_MIN * fw or U.hmed[i] > hp * ONE_MAX_FRAC:
                continue
            if np.abs(_FINE - (U.mz[i] - c)).min() <= cx.postol(mp):
                continue           # an isotopic fine-structure position of the parent's own species: no side band
            # why the mirror is absent (the centre of the decoy window stands in for the parent)
            mirror = 2 * c - U.mz[i]
            why = None
            if not st.in_window(mirror):
                why = "mirror outside the scan range"
            elif U.hmed[i] / SB_AMP_X < ONE_EDGE_X * cx.edge_med:
                why = "partner would be under the noise"
            else:
                a, b = np.searchsorted(st.mz, [mirror - SB_POS_FWHM * fw, mirror + SB_POS_FWHM * fw])
                if b > a and np.median(st.h[a:b]) > U.hmed[i] and len(np.unique(st.spec[a:b])) >= TRACE_MIN_SPECTRA:
                    why = "mirror masked by a brighter line"
            if why is None:
                if not j:
                    out.append(dict(rule="one-sided side band",
                                    label=f"one-sided side band of {mp:.4f} at {U.mz[i] - mp:+.4f}",
                                    ion_formula=None, iso_label=None, origin="artifact", basis="side band (one-sided)",
                                    mz_target=U.mz[i], pos=None, h_med=float(U.hmed[i]), parent=f"{mp:.4f}",
                                    status="not read (its mirror would have been seen and is absent)", accepted=False))
                continue
            hl, pl = cx.ser(i)
            stt = RT.proportional(hl, hs, cx.hours, cx.curve, cx.tol, common=cx.common)
            both = np.isfinite(hl) & np.isfinite(hs)
            r = (float(np.corrcoef(np.log(hl[both]), np.log(hs[both]))[0, 1])
                 if both.sum() >= TRACE_MIN_SPECTRA else np.nan)
            ok = stt["verdict"] == RT.PASS and np.isfinite(r) and r >= ONE_MIN_R
            if not ok and j:
                continue
            out.append(dict(rule="one-sided side band", label=f"one-sided side band of {mp:.4f} at {U.mz[i] - mp:+.4f}",
                            ion_formula=None, iso_label=None, origin="artifact", basis="side band (one-sided)",
                            mz_target=U.mz[i], pos=pl if ok else None, presence=float(np.isfinite(hl).mean()),
                            h_med=_nan_med(hl), parent=f"{mp:.4f}", ratio_med=stt.get("k"), judged=stt.get("n"),
                            pass_share=r, status=(f"labelled (ratio test PASS, r {r:.2f}; {why})" if ok else
                                                  f"not read (ratio test {stt['verdict']}, r {r:.2f})"),
                            accepted=ok))
    return out


def one_decoy_shifts(cx: SBContext) -> dict:
    """{parent label: the decoy window numbers clear for it} (the per-parent offset count)."""
    return {f"{mp:.4f}": [j for j in ONE_DECOY_J if _one_clear(cx.st, mp, j)] for mp, _h, _s in cx.parents}


GATE_SPLIT_MIN = 2     # per-parent gates: offsets are split into a selecting and a confirming half


def gate_per_parent(props: list[dict], dprops: list[list[dict]], clear: dict | None = None) -> dict:
    """The decoy gate PER PARENT, so one parent's forest does not switch a rule off for a
    clean region -- without selecting parents on the decoys that then vouch for them.

    The decoy offsets are split in two interleaved halves (alternate +/- pairs): one selects (a
    parent is kept when `gate_record` accepts its own true hits against its own decoy hits on that
    half), the other confirms (the kept
    parents' pooled true hits against their pooled decoy hits on the other half -- offsets the
    selection never saw, so the pooled chance rate is unbiased). The family is accepted when the
    confirming gate accepts; otherwise the rule is off in the batch. `clear` ({parent: offset
    indices usable for it}) restricts a parent's offsets (one-sided windows). Returns the
    confirming record with `per_parent`, `parents_accepted`, `batch_wide` (the old whole-batch
    gate on every offset, reported, not used)."""
    n = len(dprops)

    def cnt(pp):
        c: dict = {}
        for p in pp:
            if p.get("accepted"):
                c[p["parent"]] = c.get(p["parent"], 0) + 1
        return c

    tc = cnt(props)
    dc = [cnt(dp) for dp in dprops]
    parents = sorted(set(tc) | {k for c in dc for k in c})
    # the offset lists run (+d1, -d1, +d2, -d2, ...): the halves alternate PAIRS, so each holds both signs
    # and the whole range of distances (a split by parity would put every + shift in one half)
    sel = [i for i in range(n) if (i // 2) % 2 == 0]
    con = [i for i in range(n) if (i // 2) % 2 == 1]
    per, keep = {}, []
    for par in parents:
        use = set(range(n)) if clear is None else set(clear.get(par, []))
        g = gate_record([dc[i].get(par, 0) for i in sel if i in use], tc.get(par, 0))
        g["decoy_hits_confirm"] = [dc[i].get(par, 0) for i in con if i in use]
        per[par] = g
        if tc.get(par, 0) and not g["off"] and (n < GATE_SPLIT_MIN or (g["n_offsets"] and g["decoy_hits_confirm"])):
            keep.append(par)
    T = sum(tc[par] for par in keep)
    if n < GATE_SPLIT_MIN:
        g = gate_record([], T)
    elif clear is None:
        # the same offsets for every parent: the kept parents' pooled hits per confirming offset
        g = gate_record([sum(dc[i].get(par, 0) for par in keep) for i in con], T)
    else:
        # per-parent offset sets: the expected false hits of the family are the sum of the parents'
        # chance rates; bounded by the SUM of the parents' 95 % bounds on the confirming half
        # (conservative: wider than the bound of the sum)
        ub, tot, nmin = 0.0, 0, None
        for par in keep:
            dh = per[par]["decoy_hits_confirm"]
            ub += poisson_ub(sum(dh)) / len(dh) if dh else float("inf")
            tot += sum(dh)
            nmin = len(dh) if nmin is None else min(nmin, len(dh))
        fs = (ub / T) if T else None
        acc = fs is not None and fs <= FALSE_SHARE_MAX
        g = {"true": T, "decoy_hits": [per[par]["decoy_hits_confirm"] for par in keep], "n_offsets": nmin or 0,
             "decoy_total": tot, "decoy_mean": None, "lambda": None, "lambda_ub95": ub if T else None,
             "expected_false": None, "false_share_ub95": fs,
             "verdict": ("accepted" if (acc and T) else "no true hits" if not T
                         else "rejected (false-share bound > 5 %)"),
             "off": bool(T) and not acc}
    if g["off"]:
        keep = []
    g["per_parent"] = per
    g["parents_accepted"] = keep
    g["parents_tested"] = len(parents)
    g["batch_wide"] = gate_record([sum(c.values()) for c in dc], sum(tc.values()))
    g["true_all_parents"] = int(sum(tc.values()))
    return g


def harmonics(cx: SBContext, shift: float = 0.0) -> list[dict]:
    from peaky.batch import ratiotest as RT
    st, U = cx.st, cx.unk
    out = []
    if not len(U.mz):
        return out
    for mp, hp, hs in cx.parents:
        for n in HARMONIC_N:
            m = mp / n ** 2 * (1 + shift * 1e-6)
            if not st.in_window(m):
                continue
            for i in U.near(m, max(cx.postol(m), st.win(m))):
                hl, pl = cx.ser(i)
                stt = RT.power_law(hl, hs, cx.hours, cx.curve, cx.tol, beta_range=(1.0, float(n * n)))
                ok = stt["verdict"] == RT.PASS
                out.append(dict(rule="harmonic", label=f"harmonic n={n} of {mp:.4f}", ion_formula=None, iso_label=None,
                                origin="artifact", basis=f"harmonic n={n}", mz_target=U.mz[i], pos=pl if ok else None,
                                presence=float(np.isfinite(hl).mean()), h_med=_nan_med(hl), parent=f"{mp:.4f}",
                                ratio_med=stt.get("beta"), ratio_expected=None, judged=stt.get("n"),
                                status=f"{'labelled' if ok else 'not a power law'} (beta {stt.get('beta', np.nan):.2f}, "
                                       f"{stt['verdict']})", accepted=ok))
    return out


# ---- the driver ---------------------------------------------------------------------------

def _apply(st: Stamp, props: list[dict], cols: dict) -> int:
    n = 0
    for p in props:
        if not p.get("accepted") or p.get("pos") is None:
            continue
        pos = p["pos"]
        pos = pos[pos >= 0]
        okm = st.relabel_ok if p.get("rule", "").startswith(("library", "14N", "withdrawn")) else st.unknown
        pos = pos[okm[pos] & ~st.labelled[pos]]
        st.labelled[pos] = True
        rows = st.o[pos]
        cols["origin"][rows] = p["origin"]
        cols["origin_basis"][rows] = p["basis"]
        cols["origin_rule"][rows] = p["rule"]
        cols["origin_parent"][rows] = p.get("parent") or p.get("label")
        p["n_labelled"] = int(len(pos))
        if len(pos):
            p["mz_obs"] = float(np.median(st.mz[pos]))
        n += len(pos)
    return n


def _decoys(fn, *args, shifts=DECOY_DA) -> list[int]:
    return [sum(1 for p in fn(*args, shift=d) if p.get("accepted")) for d in shifts]


def withdrawn_lines(st: Stamp, withdrawn: pd.DataFrame, sigma_ppm=None, peaks_sorted: dict | None = None) -> list[dict]:
    """The peaks of a reading the isotope-line rule (batch/isotrace.py) withdrew are that parent
    trace's isotope line: they must not fall back to 'unassigned'. Labelled (origin 'isotopologue',
    a basis naming the spacing, `origin_parent` naming the parent trace -- its m/z, and its ion
    formula when it has one, also when it has none):
      * every peak the withdrawn reading held as its M0 on the stamp the withdrawal was decided on
        (`peaks_sorted`: {(neutral, adduct): sorted positions}, from tables/r3_withdrawn_peaks.csv),
        whatever its m/z -- a reading's own peaks 0.25 mDa outside the position window are its
        peaks all the same;
      * every peak within the position window of the withdrawn reading's m/z (3 sqrt(2) sigma, the
        window the withdrawal itself used; half a line width without a measured sigma -- a
        neighbour 0.9 mDa away at m/z 280 is inside half a line width and is NOT this line).
    Only peaks with no reading: unknown, or stamped 'artifact' (a per-file ringing flag is no
    reading; the re-stamp gives the withdrawn line's peaks that stamp where the per-file ledgers
    flagged them, and the withdrawal is the better-founded explanation). Peaks the re-stamp gave
    to the parent as iso_child are stamped readings and are not touched."""
    out = []
    for r in withdrawn.itertuples():
        m = float(r.mz)
        h, pos = st.at(m, free_only=True, library=True)
        if sigma_ppm is not None and np.isfinite(float(sigma_ppm)):
            w = SB_POS_SIGMA * np.sqrt(2.0) * float(sigma_ppm) * 1e-6 * m
            far = (pos >= 0) & (np.abs(st.mz[np.clip(pos, 0, None)] - m) > w)
            pos, h = np.where(far, -1, pos), np.where(far, np.nan, h)
        own = (peaks_sorted or {}).get((r.neutral_formula, r.adduct))
        if own is not None and len(own):
            own = own[st.relabel_ok[own] & ~st.labelled[own]]
            hs = np.full(st.n_spec, np.nan)
            hs[st.spec[own]] = st.h[own]
            h = np.where(np.isfinite(h), h, hs)
            pos = np.unique(np.r_[pos[pos >= 0], own]).astype(np.int64)
        pion = getattr(r, "parent_ion", None)
        pion = pion if isinstance(pion, str) and pion else "no formula"
        par = f"{float(r.parent_mz):.4f} ({pion})"
        out.append(dict(rule="withdrawn isotope line", label=f"{r.spacing} line of {par}; was {r.neutral_formula} {r.adduct}",
                        ion_formula=None, iso_label=str(r.spacing), origin="isotopologue",
                        basis=f"{r.spacing} line of another trace (withdrawn reading)", mz_target=m, pos=pos,
                        presence=float(np.isfinite(h).mean()), h_med=_nan_med(h), parent=par,
                        ratio_med=float(r.k), ratio_expected=None, status="labelled", accepted=True))
    return out


def _peak_positions(ts: pd.DataFrame, st: Stamp, peaks: pd.DataFrame | None) -> dict | None:
    """{(neutral, adduct): sorted stamp positions} of the peaks listed in `peaks` (sample_item_id,
    mz, neutral_formula, adduct: the withdrawn readings' own M0 peaks), matched on the exact
    (sample, m/z) pair; peaks not found are skipped."""
    if peaks is None or not len(peaks) or "sample_item_id" not in ts.columns:
        return None
    mz = pd.to_numeric(ts["mz"], errors="coerce").to_numpy(dtype=float)
    want = pd.to_numeric(peaks["mz"], errors="coerce").to_numpy(dtype=float)
    rows = np.flatnonzero(np.isin(mz, want))
    if not len(rows):
        return {}
    inv = np.empty(len(st.o), dtype=np.int64)
    inv[st.o] = np.arange(len(st.o))
    left = pd.DataFrame({"sample_item_id": ts["sample_item_id"].iloc[rows].astype(str).to_numpy(), "mz": mz[rows],
                         "pos": inv[rows]})
    right = pd.DataFrame({"sample_item_id": peaks["sample_item_id"].astype(str).to_numpy(), "mz": want,
                          "key": list(zip(peaks["neutral_formula"], peaks["adduct"]))})
    j = left.merge(right, on=["sample_item_id", "mz"], how="inner")
    return {k: np.unique(g.pos.to_numpy()).astype(np.int64) for k, g in j.groupby("key")}


RULES = ("library", "library isotope line", "14N impurity twin", "line-shape satellite", "side band",
         "one-sided side band", "harmonic", "trace isotope line")
#: the side-band and line-shape rules in the order they read the stamp (each sees the labels of those before it)
WP2_RULES = ("line-shape satellite", "side band", "one-sided side band", "harmonic")
PER_PARENT = ("side band", "one-sided side band")       # decoy-gated per parent (gate_per_parent)


def label(ts: pd.DataFrame, profile: str, spec: np.ndarray, n_spec: int, *, resolution=None,
          rules=RULES, decoys: bool = True, hours=None, sigma_ppm=None, orbitrap: bool | None = None,
          curve=None, tol=None, withdrawn: pd.DataFrame | None = None,
          withdrawn_peaks: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(ts with the ORIGIN_COLS, the non-analyte table, the record). Unknown peaks only. `withdrawn`
    = the readings the isotope-line rule withdrew (rows of tables/r3_withdrawals.csv with action
    'withdraw'): their peaks are labelled as the parent trace's isotope line; `withdrawn_peaks` =
    those readings' own M0 peaks on the stamp the withdrawal was decided on
    (tables/r3_withdrawn_peaks.csv). The record's `_trace_isotope_lines` (a DataFrame, X3's evidence
    records) is for the caller to write, not for the JSON record."""
    out = ts.copy(deep=False)       # shallow: only whole ORIGIN columns are set on it (Copy-on-Write)
    cols = {c: (CC.object_array(out[c]).copy() if c in out.columns else np.full(len(out), None, object))
            for c in ORIGIN_COLS}
    st = Stamp(out, spec, n_spec, resolution)
    lib = RG.batch_library(profile)
    record: dict = {"profile": profile, "library": len(lib), "rules": {}}
    table: list[dict] = []
    steps = []
    if "library" in rules:
        steps.append(("library", library_m0, (st, lib)))
    if "library isotope line" in rules:
        steps.append(("library isotope line", library_satellites, (st, lib)))
    if "14N impurity twin" in rules:
        f, fsrc, frows = impurity_f(st, lib)
        record["impurity_f"] = {"f": f, "source": fsrc, "ions": frows}
        steps.append(("14N impurity twin", lambda s, l, shift=0.0: impurity_twins(s, l, f, shift), (st, lib)))
    if orbitrap is None:
        orbitrap = resolution is not None and resolution.r_at(200.0) >= 50000
    for name, fn, args in steps:
        props = fn(*args)
        n_true = sum(1 for p in props if p.get("accepted"))
        shifts = clean_offsets(DECOY_DA_WIDE, (0.0, 0.9970349, 1.0033548, 2.0042458, 1.0042169, 1.0062767))
        dh = _decoys(fn, *args, shifts=shifts) if (decoys and lib) else []
        g = gate_record(dh, n_true)
        if g["off"]:
            for p in props:
                if p.get("accepted"):
                    p["accepted"], p["status"] = False, "rule off in this batch (decoy rate)"
        n_lab = _apply(st, props, cols)
        record["rules"][name] = dict(g, peaks_labelled=n_lab)
        for p in props:
            table.append(_row(**{k: v for k, v in p.items() if k in TABLE_COLS}))
    if withdrawn is not None and len(withdrawn):
        props = withdrawn_lines(st, withdrawn, sigma_ppm, _peak_positions(out, st, withdrawn_peaks))
        n_lab = _apply(st, props, cols)
        record["rules"]["withdrawn isotope line"] = {
            "true": sum(1 for p in props if p.get("n_labelled")), "peaks_labelled": n_lab,
            "gate": "the withdrawal's own decoy gate (tables/r3_after_merge.json); no second gate here"}
        for p in props:
            table.append(_row(**{k: v for k, v in p.items() if k in TABLE_COLS}))
    wp2 = [r for r in WP2_RULES if r in rules] if (orbitrap and hours is not None) else []
    cx = None
    for name in wp2:
        # the side-band and line-shape rules read the stamp as the rules before them left it (labelled peaks excluded)
        if cx is None:
            from peaky.batch import ratiotest as RT
            cv = curve if curve is not None else RT.NoiseCurve(a=1.0, b=RT.FALLBACK_B, source="default")
            cx = SBContext(st, hours, sigma_ppm, cv, tol if tol is not None else RT.Tolerance())
            if "ion_formula" in out.columns:
                cx.common = RT.common_mode(spec, pd.to_numeric(out["height"], errors="coerce").to_numpy(dtype=float),
                                           np.where(CC.object_array(out["role"]) == "M0",
                                                    CC.object_array(out["ion_formula"]), None), n_spec)
            record["wp2"] = {"parents": len(cx.parents), "unknown_traces": int(len(cx.unk.mz)),
                             "edge_med": cx.edge_med}
        fn, shifts = {"line-shape satellite": (lineshape, ()), "side band": (sidebands, SB_DECOY_FW),
                      "one-sided side band": (onesided, ONE_DECOY_J), "harmonic": (harmonics, DECOY_PPM_WIDE)}[name]
        props = fn(cx)
        if name == "line-shape satellite":
            # its own gate: a bound from the unconfirmed candidates, with the lattice as positive evidence
            g = lineshape_gate(cx, props) if decoys else {"true": sum(1 for p in props if p.get("accepted")),
                                                          "parents_accepted": sorted({p["parent"] for p in props}),
                                                          "verdict": "not gated", "off": False}
            keep = set(g["parents_accepted"])
            for p in props:
                if p.get("accepted") and p["parent"] not in keep:
                    p["accepted"] = False
                    p["status"] = "rule off for this parent (expected false labels > 5 %)"
        elif name in PER_PARENT:
            dprops = [fn(cx, shift=d) for d in shifts] if decoys else []
            clear = None
            if name == "one-sided side band":
                cl = one_decoy_shifts(cx)
                clear = {par: [i for i, j in enumerate(shifts) if j in set(js)] for par, js in cl.items()}
            g = gate_per_parent(props, dprops, clear)
            keep = set(g["parents_accepted"])
            for p in props:
                if p.get("accepted") and p["parent"] not in keep:
                    p["accepted"] = False
                    p["status"] = ("rule off in this batch (decoy rate)" if not keep else
                                   "rule off for this parent (decoy rate)")
        else:
            n_true = sum(1 for p in props if p.get("accepted"))
            g = gate_record(_decoys(fn, cx, shifts=shifts) if decoys else [], n_true)
            if g["off"]:
                for p in props:
                    if p.get("accepted"):
                        p["accepted"], p["status"] = False, "rule off in this batch (decoy rate)"
        n_lab = _apply(st, props, cols)
        cx.refresh()
        record["rules"][name] = dict(g, peaks_labelled=n_lab)
        for p in props:
            table.append(_row(**{k: v for k, v in p.items() if k in TABLE_COLS}))
    # X3: isotope lines of a trace (formulated or unassigned parent), after every other rule (it reads
    # only what they left unknown, and changes none of their witnesses); Orbitrap class, measured sigma
    if ("trace isotope line" in rules and orbitrap and hours is not None and sigma_ppm is not None
            and np.isfinite(float(sigma_ppm))):
        from peaky.batch import isotrace as IT
        from peaky.batch import ratiotest as RT
        cv = curve if curve is not None else RT.NoiseCurve(a=1.0, b=RT.FALLBACK_B, source="default")
        tl = tol if tol is not None else RT.Tolerance()
        common = cx.common if cx is not None else (
            RT.common_mode(spec, pd.to_numeric(out["height"], errors="coerce").to_numpy(dtype=float),
                           np.where(CC.object_array(out["role"]) == "M0",
                                    CC.object_array(out["ion_formula"]), None), n_spec)
            if "ion_formula" in out.columns else None)
        props, recs, etab = IT.trace_lines(st, out, spec, n_spec, hours, cv, tl, sigma_ppm=float(sigma_ppm),
                                           common=common, decoys=decoys)
        for cls, g in recs.items():
            n_lab = _apply(st, [p for p in props if p.get("x3_class") == cls], cols)
            record["rules"][f"trace isotope line ({cls})"] = dict(g, peaks_labelled=n_lab)
        record["_trace_isotope_lines"] = etab
        for p in props:
            table.append(_row(**{k: v for k, v in p.items() if k in TABLE_COLS}))
    for c in ORIGIN_COLS:
        out[c] = cols[c]
    tab = pd.DataFrame(table, columns=TABLE_COLS)
    return out, tab, record
