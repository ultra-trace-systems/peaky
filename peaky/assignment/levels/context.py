"""The run context of the evidence scale: everything one SOURCE (a batch's
pooled files, one file, or a decoy arm) needs before its pairs are levelled.

A `RunContext` carries the width model and instrument class, the per-file peak
arrays (`FileArr`: every row with height > 0, its gate and scan edges), the
calibrated mass window of every file and of the run, the enumeration space
(the families with real evidence, without cross-family mixtures; D4) with its
shadow and channels, the isotope position window (`position_sigma`), the measured
per-element line efficiency, the observed carbon counts (+ their single-file se
model), the labelled reagent's 15N twin ratios and the indexes of committed
readings and their predicted isotope lines.

The calibrated window of a file is the degeneracy audit's own calibration when
the run persisted it (``per_file[i].degeneracy_cal``); runs made before it was
persisted fall back to `fit_windows`: the (mu, sigma) that reproduces the
stored ``degeneracy_density`` values, found by a grid around the recomputed
calibration. An uncalibrated file takes (median(ppm_error - ppm_error_cal), the
run sigma); the run window is the median of the per-file windows.

A TOF-class source with a fitted mass axis (``mass_axis['tof_axis']``,
batch.tofaxis) is assessed under the TOF test set: the window at a pair's pooled
m/z is the axis's centre(m) +- K_SIGMA sigma(m) (`RunContext.window_at`; no
per-file windows: a TOF peak's per-file position wanders), the isotope position
window is TOF_POS_FWHM of the FWHM, only nominal lines whose 34S/37Cl/81Br share
dominates are testable and only 37Cl/81Br lines give a positive fact
(`lines.tof_lines`), there are no carbon counts, silicon opens the level space only
on a siloxane-step chain (29Si/30Si sit inside the 13C/18O lines' width: silicon is
as isotope-blind there as fluorine), and the HNO3 cluster twin joins the split's
decompositions (TOF_TWIN_ADDUCTS).

An Orbitrap source whose batch applied a lock model carries its reach (`RunContext.lock_reach`,
levels.lockreach): where the model's edge carry carried a line, the scorer judged it at the file's centre plus
the carry, and so does the level window (`RunContext.window_at` for the pooled m/z, `RunContext.file_window` for
each file's m/z); a pair past the lock span that the carry does not cover is judged exactly as before.

Pure (frames in, objects out) except `source_inputs_from_run_dir`, which reads
a run directory into the in-memory inputs.

A run directory's per-file ledgers are read as the batch's level stage reads them
(`level_view` = `targeted.merge_view`): a TARGETED file speaks for the batch only on
its merge scope, every row outside it is 'unsearched' with its reading cleared; a
full-run file (no merge_scope column) is its ledger itself, untouched. The file's
own per_file/<sid>_ledger.csv keeps the out-of-scope readings (they served its
calibration and its per-file evidence). Measured: an offline re-level of a nitrate
campaign pool read the raw ledgers and counted those rows -- per-pair file counts
up to 44 (19 at most in the batch), pairs read only out of scope, a few levels moved;
read through the view, its n_files, pair set and every raw fact column equal the
batch's own tables on every shared pair.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from peaky.assignment import cleanup as CL
from peaky.assignment import degeneracy as DG
from peaky.assignment import tiers as T
from peaky.assignment.levels import isoseries as IS
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import lockreach as LR
from peaky.assignment.levels import space as SP
from peaky.batch import iso_checks as IC
from peaky.chem import chemistry as C
from peaky.chem import isotopes as ISO
from peaky.chem import contexts as X
from peaky.chem import profiles as PR
from peaky.chem import reagents as RG

__version__ = "0.3.6"  # 0.3.6: _single_counts note: competitors excluded on it only at the single form's own tolerance; it acts per row, also inside a large pool; 0.3.5: carbon_counts reads rule C's single-spectrum form (PEAKY_ISO_SINGLE; _single_counts) for a pair nothing else reads; 0.3.4: decompositions(opened=) passes Opened.vk_sets to Space.opened (the VK exemption of
# the level option hc0_vk; empty unless it is on)
# 0.3.3 (version note, no behaviour change): decompositions(opened=) -- the per-row element
# opening (levels.hc0) enumerates in the reading's space with the row's own elements opened
# 0.3.2: source_inputs_from_run_dir reads each per-file ledger through targeted.merge_view (`level_view`), as the batch's level stage does
# 0.3.1: memory: the batch time series is read without its pandas attrs (`series_frame`), without the
# unread peak_id / iso_label columns, on one reader thread; no level moves
# 0.3.0: gradient step 3: ctx.m10 (isoseries' series index + bands); TS_COLUMNS + signal_to_noise
# 0.2.0: the run's own 13C band (ctx.c13_band, efficiency c13_points; the 13C gate); 0.1.1 docstring: no 5a cap past the carry (the cap was dropped)
# 0.1.0: RunContext.lock_reach: the Orbitrap window carried by the edge carry (window_at, file_window)

K_SIGMA = 3.0                 # the calibrated half-window, in sigma
NMIN_FILES = 3                # files where an isotope test is possible (a batch)
# C47: a contaminant family opens the run's space (its competitors for EVERY
# pair) only from >= this many files (1 on a one-file source) -- the other
# 2-file minima of the scale (ROUTE_COFILES, LADDER_MIN_FILES). On the uronium
# run the scale was validated on, ONE Candidate row in ONE file opened
# `fluorinated` for all 1196 pairs (131 moved behind F competitors).
FAMILY_MIN_FILES = 2
# D4: a family that committed rows opened (`contaminant:<family>` M0 rows, the degeneracy audit's
# `opened_families`) counts for a file only on REAL evidence there (`family_evidence`): a row of the family
# that is Assigned, or whose own diagnostic isotope line the file committed (its iso child / isotopologue
# record, the tier engine's bookkeeping). Fluorine has no minor isotope and a fluorinated row's Assigned tier
# rests on mass alone, so 'fluorinated' needs a CF2-step chain of >= FAMILY_F_CHAIN_MIN Assigned F-bearing
# readings: distinct neutrals one CF2 apart (the step plausibility.demote_off_budget accepts as fluorine
# evidence), on any adduct -- a perfluoroacid series a file commits partly as [M-H]- and partly as a nitrate
# cluster is one series (a neutral read on both counts once). The context's declared pass-3 families and the
# reagent's own family are the context's space, not an opening: kept. Before, Candidate junk rows in >= 2 files
# opened 'fluorinated' on a uronium run and its competitors (C2H-6N2O2 == FPSi, 0.064 mDa) parked the CHO urea
# adducts at 5a.
FAMILY_DIAG_LINES = {"S": ("34S",), "Si": ("29Si", "30Si"), "Cl": ("37Cl",), "Br": ("81Br",)}
FAMILY_F_CHAIN_MIN = 3
NMIN_FILES_ARM = 1            # a single-file source ("adapted" minima)
ORBI_MIN_PPM, ORBI_K = 1.0, 4.0   # the isotope position window without a fit: 1 ppm (ISO.position_window_ppm's floor)
DEFAULT_FWHM_DA = 0.02        # the line merge width without a width model
NH4_ALIAS = {"[M+H]+": "[M+NH4]+"}   # the same-ion alias [X+NH4]+ = [X+NH3+H]+ (decompositions)
TWIN_Q = 0.10                 # a file's 15N twin ratio: the 10th percentile of h(15N twin)/h(14N cluster) ...
TWIN_MIN_PAIRS = 3            # ... over >= 3 neutrals ...
TWIN_BRIGHT_X = 10.0          # ... whose 14N cluster is >= 10 x the file's height gate
# the TOF test set (see the module docstring)
TOF_POS_FWHM = 0.15           # the TOF isotope position window: 0.15 x FWHM (a weak TOF centroid scatters ~10-20 ppm)
TOF_TWIN_ADDUCTS = {"[M+NO3]-": "[M+HNO3+NO3]-", "[M+Br]-": "[M+HNO3+Br]-"}   # (M-HNO3).HNO3.X- reads the same ion
SILOXANE_STEP = {"C": 2, "H": 6, "O": 1, "Si": 1}   # one dimethylsiloxane unit
FAMILY_SI_CHAIN_MIN = 3       # a TOF opens silicon on >= 3 Assigned Si readings one siloxane unit apart
TOF_DIAG_LINES = {"Cl": ("37Cl",), "Br": ("81Br",)}   # the diagnostic lines a TOF resolves from the 13C / 18O lines
SCAN_MARGIN = 0.5             # a line within 0.5 Da of the file's first / last peak (or beyond) is untestable
EDGE_PERCENTILE = 1.0         # a file's "edge" height: the 1st percentile of its peak heights (no gate known)
C_NMIN_TS = IC.C_NMIN         # rule C's own minimum (time-series spectra)
# the window fit (D10 fallback): enumerate each noted row once in a wide window, then grid (mu, sigma) until the
# stored densities are reproduced. Each tuple keeps the reference's literal operands (np.arange's float grid).
FIT_PARITY_MIN = 0.99         # the recomputed calibration is kept when it reproduces >= 99 % of the stored densities
FIT_WIDE_K, FIT_WIDE_PAD = 2.5, 0.6          # wide window: mu0 -/+ (2.5 K_SIGMA sigma0 + 0.6) ppm
FIT_MU_COARSE = (0.25, 0.2501, 0.025)        # np.arange(mu0 - 0.25, mu0 + 0.2501, 0.025)
FIT_SIGMA_COARSE = (0.15, 0.85, 1.4, 0.01)   # np.arange(max(0.15, 0.85 s0), 1.4 s0, 0.01)
FIT_MU_FINE = (0.0125, 0.01251, 0.0025)      # np.arange(mu1 - 0.0125, mu1 + 0.01251, 0.0025)
FIT_SIGMA_FINE = (0.01, 0.01001, 0.002)      # np.arange(s1 - 0.01, s1 + 0.01001, 0.002)
DENSITY_EPS = 1e-12           # the stored density's inclusive window edges
# the batch time-series columns the scale reads (pairs' TS groups; the amine gate's binned matrix; the series line
# test; the same-air channel). peak_id and iso_label were read and never used: no level reader takes them (memory:
# on a composite they were a quarter of the series frame)
TS_COLUMNS = ("sample_item_id", "datetime_utc", "mz", "height", "role", "neutral_formula", "adduct",
              "ion_formula", "signal_to_noise")


def _ev():
    from peaky.assignment import evidence as EV
    return EV


def series_frame(ts: pd.DataFrame | None) -> pd.DataFrame | None:
    """The batch time series as the levels read it: the same frame without its pandas ``attrs`` (a shallow copy:
    no data is copied; the caller's frame keeps its attrs). A batch writes its run record into the parquet's attrs
    (the server segments, warnings, provenance: ~0.25 MB of JSON on a 1 M-row series, 2.5 MB on a 6 M-row composite)
    and pandas deep-copies a frame's attrs into every frame derived from it -- every column selection, mask, sort and
    group. The levels never read them; on a composite the per-pair groups alone held one copy each (a 1.1 M-row
    series: +0.5 GB in `routes.ts_groups`). None stays None."""
    if ts is None or not getattr(ts, "attrs", None):
        return ts
    out = ts.copy(deep=False)
    out.attrs = {}
    return out


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class SourceInputs:
    """A source's in-memory inputs: the batch summary (reagent, context,
    reflists_active, resolution, per_file stats), the per-file ledgers as the
    levels read them ({sample_id: frame}, sorted by sample id; `level_view`:
    a full-run file's whole ledger, a targeted file's merge view), the merged ledger, the batch
    time series, and the iso_checks / label_twins tables (None when absent)."""
    summary: dict
    per_file: dict
    merged: pd.DataFrame | None = None
    ts: pd.DataFrame | None = None
    iso_checks: pd.DataFrame | None = None
    label_twins: pd.DataFrame | None = None


def level_view(ledger: pd.DataFrame | None) -> pd.DataFrame | None:
    """One per-file ledger as the batch's evidence levels read it (module note):
    `targeted.merge_view` -- a full-run ledger (no merge_scope column) is returned
    itself, the same object; a targeted one as a copy whose out-of-scope rows are
    'unsearched'. assign_batch's level stage reads its per-file ledgers so."""
    if ledger is None:
        return None
    from peaky.assignment import targeted as TGT
    return TGT.merge_view(ledger)


def source_inputs_from_run_dir(path: str, *, float_precision: str | None = None,
                               ts_columns=TS_COLUMNS) -> SourceInputs:
    """Read a batch run directory: batch_summary.json, per_file/*_ledger.csv
    (sorted; each read through `level_view`, as the batch's level stage reads it),
    merged_ledger.csv, per_file/_batch_ts.parquet (``ts_columns``
    that exist; None = all; without its pandas attrs, `series_frame`), tables/iso_checks.csv,
    tables/label_twins.csv.
    Every CSV is read with ``low_memory=False`` and ``float_precision``: by
    default pandas' own parser, the one the batch's level stage reads its
    per-file ledgers with, so a post-hoc re-level sees the same floats
    ('round_trip' reproduces the written in-memory floats exactly; the default
    parser can differ in the last ulp, which moves a fitted window by ~1e-16 ppm)."""
    def _csv(p):
        return pd.read_csv(p, low_memory=False, float_precision=float_precision) if os.path.isfile(p) else None

    with open(os.path.join(path, "batch_summary.json")) as fh:
        summary = json.load(fh)
    tofrec = (summary.get("mass_axis") or {}).get("tof_axis") or {}
    if tofrec.get("fitted") and "carryover" not in tofrec and os.path.isfile(os.path.join(path, "tables", "tof_axis.csv")):
        # a run made before batch.tofaxis 0.3.0 recorded no carry-over: read it off the probe table it wrote
        from peaky.batch import tofaxis as _TA
        co = _TA.carryover(_csv(os.path.join(path, "tables", "tof_axis.csv")), str(summary.get("reagent") or ""))
        if co:
            tofrec["carryover"] = co
    per_file = {}
    for fp in sorted(glob.glob(os.path.join(path, "per_file", "*_ledger.csv"))):
        # as the batch's level stage reads it (assign_batch: level_ledgers = merge_view(...)): a targeted
        # file's out-of-scope rows are no readings of the batch
        per_file[re.sub(r"_ledger\.csv$", "", os.path.basename(fp))] = level_view(_csv(fp))
    ts = None
    tp = os.path.join(path, "per_file", "_batch_ts.parquet")
    if os.path.isfile(tp):
        cols = None
        if ts_columns is not None:
            import pyarrow.parquet as pq
            have = set(pq.ParquetFile(tp).schema.names)
            cols = [c for c in ts_columns if c in have]
        # memory: one reader thread (the threaded decode's buffers peaked ~1.4x higher on a composite series; the
        # frame is the same) and the arrow pool's freed decode buffers handed back
        import pyarrow as pa
        ts = series_frame(pd.read_parquet(tp, columns=cols, use_threads=False))
        pa.default_memory_pool().release_unused()
    return SourceInputs(summary=summary, per_file=per_file,
                        merged=_csv(os.path.join(path, "merged_ledger.csv")), ts=ts,
                        iso_checks=_csv(os.path.join(path, "tables", "iso_checks.csv")),
                        label_twins=_csv(os.path.join(path, "tables", "label_twins.csv")))


def pair_key(frame: pd.DataFrame, n="neutral_formula", a="adduct") -> list[tuple[str, str]]:
    return list(zip(frame[n].fillna("").astype(str), frame[a].fillna("").astype(str)))


def label_alien(label_twins: pd.DataFrame | None) -> frozenset:
    """The (neutral, adduct) pairs label_twins.csv marks ``alien`` (rule K 14N lines)."""
    if label_twins is None or "alien" not in label_twins.columns or not len(label_twins):
        return frozenset()
    return frozenset(pair_key(label_twins[label_twins["alien"].map(_ev().truthy)]))


# ---------------------------------------------------------------------------
# per-file arrays
# ---------------------------------------------------------------------------
class FileArr:
    """One file's peaks (every row with a finite m/z and height > 0, whatever
    its role), sorted by m/z, with its height gate, scan edges and the set of
    refuted readings ('neutral|adduct') whose M0 does not own its peak."""

    def __init__(self, led: pd.DataFrame, gate: float):
        d = led.copy()
        d["mz"] = pd.to_numeric(d["mz"], errors="coerce")
        d["height"] = pd.to_numeric(d["height"], errors="coerce")
        d["area"] = pd.to_numeric(d["area"], errors="coerce") if "area" in d.columns else d["height"]
        d = d[np.isfinite(d["mz"]) & (d["height"] > 0)].sort_values("mz", kind="mergesort")
        self.mz = d["mz"].to_numpy(float)
        self.h = d["height"].to_numpy(float)
        self.a = d["area"].fillna(0).to_numpy(float)
        self.role = d["role"].astype(str).to_numpy()
        #: a peak a per-file stage marked 'artifact' (an Orbitrap side lobe, cleanup's ringing): not a
        #: line of the profile. It is left out of every line pick; a position only artifacts hold is
        #: untestable ('shadowed'), never empty -- the rule of the element-evidence predicate and REQ
        self.art = self.role == "artifact"
        self.parent = d["parent_peak_id"].astype(object).where(d["parent_peak_id"].notna(), "").astype(str).to_numpy()
        self.pid = d["peak_id"].astype(str).to_numpy()
        self.pk = (d["neutral_formula"].fillna("").astype(str) + "|" + d["adduct"].fillna("").astype(str)).to_numpy()
        self.label = d["iso_label"].astype(object).where(d["iso_label"].notna(), "").astype(str).to_numpy() \
            if "iso_label" in d.columns else np.array([""] * len(d))
        self.gate = float(gate)
        self.scan_start = float(self.mz.min()) if len(self.mz) else float("nan")
        self.scan_end = float(self.mz.max()) if len(self.mz) else float("nan")
        self.refuted: set = set()
        self.edge = float(np.percentile(self.h, EDGE_PERCENTILE)) if len(self.h) else float("nan")

    def window(self, t: float, tol_da: float):
        lo = np.searchsorted(self.mz, t - tol_da, "left")
        hi = np.searchsorted(self.mz, t + tol_da, "right")
        return lo, hi

    def probe(self, span, tol_da: float, anchor_pid: str, shadow_da: float = 0.0, h_exp: float = 0.0, own=()):
        """('absent'|'shadowed'|'occupied'|'free', height, index) of the tallest
        peak within tol of the line's span. Nothing there: a line displaced
        toward a >= 3x taller neighbour within 25 ppm still counts (the
        isotopes module's N1 reach); else 'shadowed' when a peak >= SHADOW_FRAC
        x the expected height sits within ``shadow_da``. A refuted reading's M0
        and the reading's own twin (``own``) are free; any other M0 / reagent
        row or another parent's iso child is 'occupied'. An artifact row (a
        side lobe, ringing) is no line: the pick is the tallest OTHER peak
        within tol, and a span only artifacts hold is 'shadowed' (untestable)
        -- a lobe beside a line neither occupies it nor empties it. A missing
        line in the ringing zone of a much brighter peak (cleanup's RING_* rule)
        is 'shadowed' too."""
        lo_t, hi_t = span
        lo = np.searchsorted(self.mz, lo_t - tol_da, "left")
        hi = np.searchsorted(self.mz, hi_t + tol_da, "right")
        if hi > lo and self.art[lo:hi].all():
            return "shadowed", 0.0, -1
        if hi <= lo:
            reach = ISO.NEIGHBOUR_REACH_PPM * 1e-6 * hi_t
            l2 = np.searchsorted(self.mz, lo_t - reach, "left")
            h2 = np.searchsorted(self.mz, hi_t + reach, "right")
            best_c = -1
            for c in range(l2, h2):
                if self.pid[c] == anchor_pid or self.art[c]:
                    continue
                cm = self.mz[c]
                r = cm - hi_t if cm > hi_t else cm - lo_t
                ref = hi_t if cm > hi_t else lo_t
                for nb in range(l2, h2):
                    if nb == c or self.h[nb] < ISO.NEIGHBOUR_RATIO * self.h[c]:
                        continue
                    dj = self.mz[nb] - ref
                    if np.sign(dj) == np.sign(r) and abs(r) <= ISO.NEIGHBOUR_FRACTION * abs(dj):
                        if best_c < 0 or abs(r) < abs(self.mz[best_c] - ref):
                            best_c = c
                        break
            if best_c >= 0:
                lo, hi = best_c, best_c + 1
        if hi <= lo:
            if shadow_da > tol_da:
                lo2 = np.searchsorted(self.mz, lo_t - shadow_da, "left")
                hi2 = np.searchsorted(self.mz, hi_t + shadow_da, "right")
                if hi2 > lo2 and float(self.h[lo2:hi2].max()) >= LN.SHADOW_FRAC * h_exp:
                    return "shadowed", 0.0, -1
            if h_exp > 0:
                # inside a saturating line's ringing zone (cleanup.flag_ringing_artifacts: >= MIN_RING_PARENT cps,
                # >= RING_FACTOR x this line, within RING_DMZ) a missing line says nothing: the picker drops weak
                # peaks there and cleanup marks the ones it keeps as artifacts (an NH4+ composite's pinonic-acid
                # 2x13C / 18O lines, 9-12 mDa under the C10H18O3 [M+NH4]+ M0 at 1.6 M cps)
                lo3 = np.searchsorted(self.mz, lo_t - CL.RING_DMZ, "left")
                hi3 = np.searchsorted(self.mz, hi_t + CL.RING_DMZ, "right")
                if hi3 > lo3 and float(self.h[lo3:hi3].max()) >= max(CL.MIN_RING_PARENT, CL.RING_FACTOR * h_exp):
                    return "shadowed", 0.0, -1
            return "absent", 0.0, -1
        best = lo + int(np.argmax(np.where(self.art[lo:hi], -np.inf, self.h[lo:hi])))
        r = self.role[best]
        if r == "M0" and (self.pk[best] in self.refuted or self.pk[best] in own):
            return "free", float(self.h[best]), best
        if r in ("M0", "reagent") or (r == "iso_child" and self.parent[best] != anchor_pid):
            return "occupied", float(self.h[best]), best
        return "free", float(self.h[best]), best

    def any_peak(self, t: float, tol_da: float) -> bool:
        lo, hi = self.window(t, tol_da)
        return hi > lo

    def tallest(self, t: float, tol_da: float) -> float:
        """The tallest peak (any role) within tol of t, 0 when none."""
        lo, hi = self.window(t, tol_da)
        return float(self.h[lo:hi].max()) if hi > lo else 0.0

    def shoulder(self, j: int, da: float, factor: float) -> bool:
        """Peak j sits within ``da`` of a peak more than ``factor`` x taller."""
        lo, hi = self.window(self.mz[j], da)
        return bool(hi > lo and float(self.h[lo:hi].max()) > factor * self.h[j])

    def in_scan(self, lo_t: float, hi_t: float) -> bool:
        """The line lies inside the scan (>= SCAN_MARGIN inside the first and last peaks)."""
        return bool(lo_t >= self.scan_start + SCAN_MARGIN and hi_t <= self.scan_end - SCAN_MARGIN)


# ---------------------------------------------------------------------------
# pairs and their per-file observations
# ---------------------------------------------------------------------------
def parse_alts(v) -> list[dict]:
    """A per-file row's ``alternatives`` JSON (formula, adduct, ppm, scores); [] otherwise."""
    if not isinstance(v, str) or not v.strip().startswith("["):
        return []
    try:
        x = json.loads(v)
    except Exception:  # noqa: BLE001
        return []
    return [e for e in x if isinstance(e, dict) and e.get("formula") and e.get("adduct")]


def pairs_from_files(files_led: dict, facts: pd.DataFrame) -> dict:
    """One record per pair of ``facts`` (neutral_formula, adduct, mz, ion,
    ppm): ``obs`` = per file, the pair's BRIGHTEST M0 row (sid, mz, h, area,
    pid, ppm); ``alts`` = the ``alternatives`` of all its M0 rows, each as
    (alt, the row's tied flag, sid); ``own_pk`` = the 14N twin of a
    [M+^NO3]- reading (its own line, probed as free)."""
    truthy = _ev().truthy
    obs = defaultdict(list)
    alts = defaultdict(list)
    for sid, led in files_led.items():
        m0 = led[led["role"] == "M0"].copy()
        m0["hh"] = pd.to_numeric(m0["height"], errors="coerce")
        m0["aa"] = pd.to_numeric(m0["area"], errors="coerce") if "area" in m0.columns else m0["hh"]
        m0["sn"] = pd.to_numeric(m0["signal_to_noise"], errors="coerce") if "signal_to_noise" in m0.columns \
            else np.nan
        m0 = m0.sort_values("hh", ascending=False, kind="mergesort")
        seen = set()
        for r in m0.itertuples(index=False):
            k = (str(r.neutral_formula) if isinstance(r.neutral_formula, str) else "",
                 str(r.adduct) if isinstance(r.adduct, str) else "")
            if not k[0] or not k[1]:
                continue
            tied = truthy(getattr(r, "tied", False))
            for e in parse_alts(getattr(r, "alternatives", None)):
                alts[k].append((e, tied, sid))
            if k in seen:
                continue
            seen.add(k)
            obs[k].append(dict(sid=sid, mz=float(r.mz), h=float(r.hh) if np.isfinite(r.hh) else 0.0,
                               area=float(r.aa) if np.isfinite(r.aa) else 0.0, pid=str(r.peak_id),
                               snr=float(r.sn) if np.isfinite(r.sn) else np.nan,
                               ppm=float(pd.to_numeric(getattr(r, "ppm_error", np.nan), errors="coerce"))))
    out = {}
    for r in facts.itertuples(index=False):
        k = (r.neutral_formula, r.adduct)
        own = {f"{k[0]}|[M+NO3]-"} if k[1] == "[M+^NO3]-" else set()
        out[k] = dict(key=k, pairkey=f"{k[0]}|{k[1]}", mz=float(r.mz), ion=r.ion, ppm=getattr(r, "ppm", np.nan),
                      obs=obs.get(k, []), alts=alts.get(k, []), own_pk=own)
    return out


# ---------------------------------------------------------------------------
# the calibrated windows
# ---------------------------------------------------------------------------
def file_cal(led: pd.DataFrame):
    """The file's mass calibration (mu, sigma) ppm recomputed on its ledger
    (``tiers._calibrate``), None when uncalibrated."""
    m0 = led[led["role"] == "M0"]
    kids = led.loc[led["role"] == "iso_child", "parent_peak_id"].value_counts()
    cal = T._calibrate(m0, kids)
    return None if cal is None else (float(cal[0]), float(cal[1]))


def mu_stamp(led: pd.DataFrame) -> float:
    """An uncalibrated file's window centre: median(ppm_error - ppm_error_cal) over its M0 rows (NaN when none,
    and when the ledger has no ``ppm_error_cal`` at all: tiers.stamp_calibrated_ppm writes it only when it could
    centre the file -- a decoy arm with nothing Assigned has none)."""
    if "ppm_error" not in led.columns or "ppm_error_cal" not in led.columns:
        return np.nan
    m0 = led[led["role"] == "M0"]
    pce = pd.to_numeric(m0["ppm_error"], errors="coerce") - pd.to_numeric(m0["ppm_error_cal"], errors="coerce")
    return float(pce.median()) if pce.notna().any() else np.nan


def run_space_args(summary: dict) -> tuple:
    """(reagent, context, reflists_active) of a batch summary. The context is
    the run's ContextProfile when the summary records run-level switches
    (``context_flags``: the NOx-skeleton reading, the small-acid band and its
    strict form), else its name."""
    ctx = summary["context"]
    flags = summary.get("context_flags")
    if flags:
        ctx = X.as_profile(ctx, flags)
    if tof_axis_of(summary) is not None:
        # the TOF test set: a TOF cannot test silicon by any line (29Si / 30Si sit inside the 13C / 18O lines'
        # width), so the context's own Si cap is zero there and only an evidenced siloxane family (its chain,
        # `family_evidence`) reopens it -- as fluorine opens only on its CF2 chain
        prof = X.as_profile(ctx)
        if getattr(prof, "max_Si", 0):
            ctx = dataclasses.replace(prof, max_Si=0)
    return summary["reagent"], ctx, summary.get("reflists_active")


def file_families(summary: dict, led: pd.DataFrame) -> tuple[str, ...]:
    """The contaminant families a file opened, without GKA evidence
    (``degeneracy.opened_families`` on its final ledger)."""
    ctx = X.get_context(summary["context"])
    reagent = RG.reagent_for_adducts(list(PR.resolve(summary["reagent"]).adducts))
    return DG.opened_families(ctx, reagent, None, led)


def cf2_chain(neutrals) -> int:
    """The longest CF2-step chain among ``neutrals``: distinct neutral
    formulas, each one CF2 from the next, whatever adduct each was read on (a
    neutral read on two adducts counts once; 0 when none)."""
    return step_chain(neutrals, {"C": 1, "F": 2}, "F")


def step_components(neutrals, step: dict, need: str) -> list:
    """The chains among ``neutrals``: sets of distinct formulas linked one ``step`` apart (members keep >= 1 C and
    >= 0 of every element; ``need`` is the element the chain is about, e.g. F for CF2, Si for a siloxane unit)."""
    ns: set = set()
    for n in neutrals:
        if isinstance(n, str) and n:
            try:
                f = C.format_formula({el: v for el, v in C.parse_formula(n).items() if v})
            except Exception:  # noqa: BLE001 -- an unreadable formula is no member
                continue
            if f:
                ns.add(f)
    out = []
    seen: set = set()
    for n0 in ns:
        if n0 in seen:
            continue
        comp, stack = {n0}, [n0]
        while stack:
            cnt = C.parse_formula(stack.pop())
            for k in (-1, 1):
                c = dict(cnt)
                for el, v in step.items():
                    c[el] = c.get(el, 0) + k * v
                if c.get("C", 0) < 1 or c.get(need, 0) < 0 or any(v < 0 for v in c.values()):
                    continue
                f = C.format_formula({el: v for el, v in c.items() if v})
                if f in ns and f not in comp:
                    comp.add(f)
                    stack.append(f)
        seen |= comp
        out.append(comp)
    return out


def step_chain(neutrals, step: dict, need: str) -> int:
    """The longest chain among ``neutrals`` (`step_components`); 0 when none."""
    return max((len(c) for c in step_components(neutrals, step, need)), default=0)


def chain_members(neutrals, step: dict, need: str, k: int) -> frozenset:
    """The formulas (canonical) on a chain of >= ``k`` members (`step_components`)."""
    return frozenset(f for c in step_components(neutrals, step, need) if len(c) >= k for f in c)


def _has_el(neutral, el: str) -> bool:
    try:
        return isinstance(neutral, str) and C.parse_formula(neutral).get(el, 0) > 0
    except Exception:  # noqa: BLE001 -- an unreadable formula carries nothing
        return False


def _has_f(neutral) -> bool:
    try:
        return isinstance(neutral, str) and C.parse_formula(neutral).get("F", 0) > 0
    except Exception:  # noqa: BLE001 -- an unreadable formula carries nothing
        return False


def family_evidence(led: pd.DataFrame, family: str, *, tof: bool = False) -> str:
    """The file's real evidence for ``family`` in the level space ('' when
    none; D4): 'fluorinated', a CF2-step chain of >= FAMILY_F_CHAIN_MIN
    Assigned F-bearing neutrals (`cf2_chain`, any route, on any adduct); any
    other family, an Assigned ``contaminant:<family>`` M0 row, or such a row
    whose own diagnostic line (FAMILY_DIAG_LINES of the family's elements) the
    file committed as its isotope child or recorded in its ``isotopologues`` -- a
    line of an element the row's NEUTRAL carries and its adduct adds none of
    (the 81Br line of an [M+Br]- reagent cluster is the adduct's, no evidence).
    On a TOF (``tof``) silicon needs a siloxane-step chain of >= FAMILY_SI_CHAIN_MIN
    Assigned Si readings, as fluorine needs its CF2 chain, and only the 37Cl / 81Br
    lines (TOF_DIAG_LINES) are diagnostic."""
    if "role" not in led.columns or "neutral_formula" not in led.columns:
        return ""
    m0 = led[led["role"] == "M0"]
    tier = m0["tier"].astype(str) if "tier" in m0.columns else pd.Series("", index=m0.index)
    els = SP.family_elements(family)
    if "F" in els:
        ok = (tier == T.TIER_ASSIGNED) & m0["neutral_formula"].map(_has_f)
        k = cf2_chain(m0.loc[ok, "neutral_formula"])
        return f"a CF2-step chain of {k} Assigned F readings" if k >= FAMILY_F_CHAIN_MIN else ""
    if tof and "Si" in els:
        ok = (tier == T.TIER_ASSIGNED) & m0["neutral_formula"].map(lambda f: _has_el(f, "Si"))
        k = step_chain(m0.loc[ok, "neutral_formula"], SILOXANE_STEP, "Si")
        return f"a siloxane-step chain of {k} Assigned Si readings" if k >= FAMILY_SI_CHAIN_MIN else ""
    if "method" not in m0.columns:
        return ""
    meth = m0["method"].astype(str)
    own = m0[meth.map(lambda m: m.startswith("contaminant:") and m.split(":")[1] == family)]
    if not len(own):
        return ""
    if (tier.loc[own.index] == T.TIER_ASSIGNED).any():
        return "an Assigned row"
    diag = TOF_DIAG_LINES if tof else FAMILY_DIAG_LINES
    if not any(diag.get(el) for el in els):
        return ""
    kids: dict = defaultdict(set)
    if "iso_label" in led.columns and "parent_peak_id" in led.columns:
        ch = led[led["role"] == "iso_child"]
        for p, lab in zip(ch["parent_peak_id"].astype(str), ch["iso_label"]):
            if isinstance(lab, str):
                kids[p].update(x for x in lab.split("+") if x)
    iso = own["isotopologues"] if "isotopologues" in own.columns else pd.Series(None, index=own.index)
    ad = own["adduct"] if "adduct" in own.columns else pd.Series("", index=own.index)
    for pid, n, a, cell in zip(own["peak_id"].astype(str), own["neutral_formula"], ad, iso):
        want = {lab for el in SP.own_heteroatoms(n, a) & els for lab in diag.get(el, ())}
        got = _diag_isotopes(set(T._iso_labels(cell)) | kids.get(pid, set())) & want
        if got:
            return f"its own {'/'.join(sorted(got))} line"
    return ""


def _diag_isotopes(labels) -> set:
    """The heavy isotopes the label parts name, in the spelling of
    FAMILY_DIAG_LINES: '37Cl2', '2x37Cl' and '37Cl(pair)' read 37Cl,
    '81Br37Cl(pair)' both, either line of '81Br/37Cl(pair)' each
    (`isotopes.parse_label_part`); an unreadable part as written."""
    out: set = set()
    for lab in labels:
        for part in ISO.split_label(lab):
            kind, v = ISO.parse_label_part(part)
            if kind == "set":
                out.update(v)
            elif kind == "alt":
                out.update(k for h in v for k in h)
            else:
                out.add(part)
    return out


def evidenced_families(summary: dict, led: pd.DataFrame, fams=None) -> tuple[str, ...]:
    """The families a file opens in the LEVEL space (D4): its ``fams``
    (default `file_families`) minus a family only committed rows opened that
    has no real evidence in the file (`family_evidence`); the context's
    declared pass-3 families and the reagent's own family are kept."""
    fams = file_families(summary, led) if fams is None else tuple(fams)
    if not fams:
        return ()
    reagent = RG.reagent_for_adducts(list(PR.resolve(summary["reagent"]).adducts))
    declared = set(DG.opened_families(X.get_context(summary["context"]), reagent, None, None))
    tof = tof_axis_of(summary) is not None
    if tof:
        # a declared family whose element a TOF cannot test by any line (silicon) needs the batch's own evidence too
        declared = {f for f in declared if "Si" not in SP.family_elements(f)}
    return tuple(f for f in fams if f in declared or family_evidence(led, f, tof=tof))


def tof_carryover_of(summary: dict) -> dict | None:
    """The other reagent a TOF batch carries over (batch.tofaxis.carryover, recorded with its axis), else None."""
    rec = ((summary.get("mass_axis") or {}).get("tof_axis") or {}).get("carryover")
    return dict(rec) if rec and rec.get("adduct") else None


def tof_axis_of(summary: dict):
    """The batch's fitted TOF axis (batch.tofaxis.TofAxis) when the source is TOF class and recorded one, else None."""
    if _ev().instrument(summary.get("resolution"))[0] != "tof":
        return None
    rec = ((summary.get("mass_axis") or {}).get("tof_axis") or {})
    if not rec.get("fitted") or "a" not in rec:
        return None
    from peaky.batch.tofaxis import TofAxis
    return TofAxis.from_dict(rec)


def density_in_window(found: dict, assigned_ion, outside, mu: float, sigma: float, k: float = K_SIGMA):
    """``measure_degeneracy``'s density for a (mu, sigma) window, from a wide
    enumeration ``found``: (density or NaN, competitors [(neutral, adduct, ppm)])."""
    lo, hi = mu - k * sigma, mu + k * sigma
    inwin = {ion: v for ion, v in found.items() if lo - DENSITY_EPS <= v[2] <= hi + DENSITY_EPS}
    comp = [v for ion, v in inwin.items() if ion != assigned_ion]
    density = float(len(inwin))
    if assigned_ion is None or assigned_ion not in inwin:
        if outside is not None:
            density = float(len(comp) + 1)
            if density < DG.DEGEN_LOWER_DECIDES:
                return float("nan"), comp
    return density, comp


class _ParityScorer:
    """Vectorised ``density_in_window`` over a file's noted rows: (exact, within
    +-1) counts of the stored densities a (mu, sigma) window reproduces."""

    def __init__(self, rows: list):
        self.n = len(rows)
        ppm, rid, own = [], [], []
        for i, (found, ai, _srs, _st) in enumerate(rows):
            for ion, v in found.items():
                ppm.append(v[2])
                rid.append(i)
                own.append(ai is not None and ion == ai)
        self.ppm = np.array(ppm, float)
        self.rid = np.array(rid, np.int64)
        self.own = np.array(own, bool)
        self.outside = np.array([r[2] is not None for r in rows], bool)
        self.stored = np.array([r[3] for r in rows], float)

    def __call__(self, mu: float, sigma: float, k: float = K_SIGMA) -> tuple[int, int]:
        lo, hi = mu - k * sigma, mu + k * sigma
        inw = (self.ppm >= lo - DENSITY_EPS) & (self.ppm <= hi + DENSITY_EPS)
        cnt = np.bincount(self.rid[inw], minlength=self.n).astype(float)
        own_in = np.bincount(self.rid[inw & self.own], minlength=self.n) > 0
        d = cnt.copy()
        low = ~own_in & self.outside
        d[low] = cnt[low] + 1.0
        d[low & (d < DG.DEGEN_LOWER_DECIDES)] = np.nan
        st = self.stored
        eq = (np.isnan(d) & np.isnan(st)) | (d == st)
        w1 = eq | (np.isfinite(d) & np.isfinite(st) & (np.abs(d - st) <= 1))
        return int(eq.sum()), int(w1.sum())


def fit_window(led: pd.DataFrame, space: SP.Space, cal=None) -> dict:
    """D10 fallback for one file: the (mu, sigma) that reproduces the stored
    ``degeneracy_density`` of its noted M0 rows. ``cal`` defaults to the
    recomputed calibration; kept when it reproduces >= FIT_PARITY_MIN of them,
    else a coarse then a fine grid around it (first best kept). Returns
    {cal, n_m0, n_noted, mu_stamp (uncalibrated) | parity_cal, parity_fit, fit}."""
    cal = file_cal(led) if cal is None else cal
    m0 = led[led["role"] == "M0"]
    rec = dict(cal=cal, n_m0=len(m0))
    if cal is None:
        rec["mu_stamp"] = mu_stamp(led)
        rec["n_noted"] = int(m0["degeneracy_note"].notna().sum()) if "degeneracy_note" in m0.columns else 0
        return rec
    mu0, s0 = cal
    lo, hi = mu0 - FIT_WIDE_K * K_SIGMA * s0 - FIT_WIDE_PAD, mu0 + FIT_WIDE_K * K_SIGMA * s0 + FIT_WIDE_PAD
    rows = []
    if "degeneracy_note" in m0.columns:
        for r in m0.itertuples(index=False):
            notev = r.degeneracy_note if isinstance(r.degeneracy_note, str) else None
            if notev is None:
                continue
            nf, ad = str(r.neutral_formula), str(r.adduct)
            chans = space.adducts + ([ad] if ad in C.ADDUCT_SHIFTS and ad not in space.adducts else [])
            found = space.enumerate(float(r.mz), lo, hi, chans)
            ai = space.canon(nf, ad) if ad in C.ADDUCT_SHIFTS else None
            srs = space.space_reason(nf) if ai is not None else "no ion composition"
            rows.append((found, ai, srs, float(pd.to_numeric(r.degeneracy_density, errors="coerce"))))
    score = _ParityScorer(rows)
    e0, w0 = score(mu0, s0)
    best = (e0, w0, mu0, s0)
    if rows and e0 < FIT_PARITY_MIN * len(rows):
        for mu in np.arange(mu0 - FIT_MU_COARSE[0], mu0 + FIT_MU_COARSE[1], FIT_MU_COARSE[2]):
            for sg in np.arange(max(FIT_SIGMA_COARSE[0], s0 * FIT_SIGMA_COARSE[1]), s0 * FIT_SIGMA_COARSE[2],
                                FIT_SIGMA_COARSE[3]):
                e, w = score(mu, sg)
                if e > best[0]:
                    best = (e, w, mu, sg)
        m1, s1 = best[2], best[3]
        for mu in np.arange(m1 - FIT_MU_FINE[0], m1 + FIT_MU_FINE[1], FIT_MU_FINE[2]):
            for sg in np.arange(s1 - FIT_SIGMA_FINE[0], s1 + FIT_SIGMA_FINE[1], FIT_SIGMA_FINE[2]):
                e, w = score(mu, sg)
                if e > best[0]:
                    best = (e, w, mu, sg)
    rec.update(n_noted=len(rows), parity_cal=(e0, w0), parity_fit=(best[0], best[1]),
               fit=(float(best[2]), float(best[3])))
    return rec


def fit_windows(summary: dict, per_file: dict, *, catalog=None) -> dict:
    """D10 fallback for every file: {sid: {fams, fams_ev, src: 'fit'} +
    fit_window's record}. Each file is fitted in ITS OWN space (its own opened
    families, as the degeneracy audit enumerated them); ``fams_ev`` = the
    families it opens in the level space (`evidenced_families`)."""
    reagent, context, active = run_space_args(summary)
    spaces: dict = {}
    out = {}
    for sid, led in per_file.items():
        fams = file_families(summary, led)
        sp = spaces.get(fams)
        if sp is None:
            sp = spaces[fams] = SP.Space(reagent, context, active, fams, catalog=catalog)
        out[sid] = dict(fams=fams, fams_ev=evidenced_families(summary, led, fams), src="fit", **fit_window(led, sp))
    return out


def family_union(win: dict, key: str = "fams") -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the run's families, the families dropped): a family counts when at
    least FAMILY_MIN_FILES of the files' window records (``key``: `fams`,
    what the files opened; `fams_ev`, what they hold real evidence for) name
    it (every family on a one-file source), in first-seen order (C47)."""
    need = min(FAMILY_MIN_FILES, max(1, len(win)))
    counts: dict = {}
    for w in win.values():
        for f in dict.fromkeys(w.get(key, ()) or ()):
            counts[f] = counts.get(f, 0) + 1
    kept = tuple(f for f, c in counts.items() if c >= need)
    dropped = tuple(f for f, c in counts.items() if c < need)
    return kept, dropped


def level_families(summary: dict, per_file: dict, win: dict) -> tuple[tuple, tuple, tuple]:
    """(the level space's families, the families >= FAMILY_MIN_FILES files
    opened that it refuses for want of evidence, the families fewer files
    opened -- C47's dropped). A family enters the level space when >=
    FAMILY_MIN_FILES files hold real evidence for it (`evidenced_families`,
    the records' ``fams_ev``; recomputed from a record's ``fams`` and the
    file's ledger where a record lacks it), in the opened families' order (D4)."""
    opened, dropped = family_union(win)
    ev = {}
    for sid, w in win.items():
        e = w.get("fams_ev")
        if e is None:
            led = per_file.get(sid)
            e = evidenced_families(summary, led, w.get("fams", ()) or ()) if led is not None else ()
        ev[sid] = {"fams_ev": e}
    kept = set(family_union(ev, key="fams_ev")[0])
    return (tuple(f for f in opened if f in kept), tuple(f for f in opened if f not in kept), dropped)


def level_spaces(summary: dict, fams, fams_open, *, catalog=None):
    """(the level space: ``fams`` without cross-family mixtures; the SHADOW
    space: every family >= FAMILY_MIN_FILES files opened, ``fams_open``, with
    mixtures -- the scale's space before D4, whose extra competitors are listed
    as not counted -- or None when it enumerates the same profiles)."""
    args = run_space_args(summary)
    if tof_axis_of(summary) is not None:
        # the TOF test set: silicon opens only on its siloxane chain (`family_evidence`), in the shadow too -- a
        # shadow-only Si reading counts against a committed reading whose own heteroatom no line confirms
        # (competitors.unconfirmed_heteroatoms), and on a TOF no line ever confirms S or I
        fams_open = tuple(f for f in fams_open if f in fams or "Si" not in SP.family_elements(f))
    space = SP.Space(*args, fams, catalog=catalog, mixtures=False)
    # the curated formulas are the same in both: equal profiles enumerate the same ions (a family the audit adds
    # no profile for, unevidenced, is no shadow worth enumerating twice)
    if DG.space_profiles(space.ctx, tuple(fams_open)) == space.profiles:
        return space, None
    return space, SP.Space(*args, fams_open, catalog=catalog)


def run_windows(summary: dict, per_file: dict, *, catalog=None) -> dict:
    """The window record of every file: PRIMARY the persisted degeneracy-stage
    calibration (``per_file[i].degeneracy_cal`` = {mu, sigma} | null), else
    the D10 fallback (`fit_windows`) for the files that lack it. A file the
    batch calibrated on a borrowed window (``per_file[i].tier_calibration`` =
    'pooled', the batch's pooled core, assignment/calpool.py; 'campaign' /
    'lent', a calibration file, assignment/calfile.py) is marked ``pooled``: `window_table`
    reads its window as its own, and the run window off it only when no file
    calibrated alone. Each record carries the file's opened families
    (``fams``) and the families it opens in the level space (``fams_ev``,
    `evidenced_families`)."""
    stats = {p.get("sample_id"): p for p in (summary.get("per_file") or [])}
    out, missing = {}, {}
    for sid, led in per_file.items():
        st = stats.get(sid) or {}
        if "degeneracy_cal" in st:
            cal = st["degeneracy_cal"]
            fams = file_families(summary, led)
            rec = dict(fams=fams, fams_ev=evidenced_families(summary, led, fams), src="degeneracy_cal",
                       n_m0=int((led["role"] == "M0").sum()))
            if cal:
                rec.update(cal=(float(cal["mu"]), float(cal["sigma"])), fit=(float(cal["mu"]), float(cal["sigma"])))
                if st.get("tier_calibration") in T.BORROWED_SOURCES:
                    rec["pooled"] = True
            else:
                rec.update(cal=None, mu_stamp=mu_stamp(led))
            out[sid] = rec
        else:
            missing[sid] = led
    fitted = fit_windows(summary, missing, catalog=catalog) if missing else {}
    return {sid: out[sid] if sid in out else fitted[sid] for sid in per_file}


def window_table(win: dict) -> tuple[dict, tuple[float, float]]:
    """({sid: (mu, sigma)}, run window): the run window is the median of the
    calibrated files' (mu, sigma) -- of the files that calibrated alone, the
    batch's pooled windows (`pooled`) only when none did: a pooled window is
    the batch's own core again, not one more file's; an uncalibrated file takes
    (its mu_stamp, else the run mu; the run sigma)."""
    fitted = ([w["fit"] for w in win.values() if w.get("fit") and not w.get("pooled")]
              or [w["fit"] for w in win.values() if w.get("fit")])
    run_window = (float(np.median([f[0] for f in fitted])), float(np.median([f[1] for f in fitted]))) \
        if fitted else (float("nan"), float("nan"))
    windows = {}
    for sid, w in win.items():
        if w.get("fit"):
            windows[sid] = w["fit"]
        else:
            mu = w.get("mu_stamp", np.nan)
            windows[sid] = (mu if np.isfinite(mu) else run_window[0], run_window[1])
    return windows, run_window


# ---------------------------------------------------------------------------
# the run context
# ---------------------------------------------------------------------------
class RunContext:
    """Everything one source needs to level its pairs (Orbitrap class)."""

    def __init__(self, name, files: dict, gates: dict, windows: dict, run_window, space: SP.Space, klass: str, rp,
                 sig_fit, eff: dict, nmin: int, channels: list, decomp_adducts: list, labelled: bool, *,
                 purity: float = ISO.LABEL_PURITY_15N):
        self.name = name
        self.files = files            # sid -> FileArr
        self.gates = gates            # sid -> height gate (cps)
        self.windows = windows        # sid -> (mu, sigma) ppm
        self.run_window = run_window  # (mu, sigma) ppm
        self.space = space
        self.klass = klass
        self.rp = rp
        self.sig_fit = sig_fit        # isotopes.PositionSigma | None
        self.eff = eff                # element -> line efficiency
        self.nmin = nmin
        self.channels = channels      # the enumeration channels (the profile's adducts)
        self.engine_channels = list(channels)
        self.run_channels: list = []
        self.carryover = None         # the other reagent a TOF batch carries over (tof_carryover_of)
        self.decomp_adducts = decomp_adducts
        self.labelled = labelled
        self.purity = float(purity)   # the labelled reagent's isotopic purity (the 14N impurity line)
        self.c13: dict = {}           # (n, a) -> dict(c, se, n, src)
        self.c13_band = None          # the run's own 13C band (lines.c13_band; the 13C gate); None = not measured
        self.m10 = None               # isoseries.StampedSeries: the series line test (Orbitrap batch); None = the vote
        self.cse = None               # single-file se model
        self.twin_q: dict = {}        # sid -> lower-bound h(15N twin) / h(14N cluster) (labelled run)
        self.m0_mz = np.array([])     # every committed, unrefuted M0 m/z of the source (all files), sorted
        self.m0_pk = np.array([], dtype=object)
        self.isolines: dict = {}      # sid -> the predicted isotope lines of its committed readings
        self.alien: frozenset = frozenset()
        self.window_records: dict = {}
        self.families: tuple = ()
        self.families_dropped: tuple = ()   # opened by fewer than FAMILY_MIN_FILES files (C47)
        self.families_unevidenced: tuple = ()   # opened by enough files, real evidence in too few (D4)
        self.space_shadow = None      # the space of every opened family with mixtures (D4: listed, not counted)
        self.n_13c_children = 0
        self.cl37_flips = 0
        self.cl37_blend = 0
        self.tof_axis = None          # batch.tofaxis.TofAxis: the TOF test set (None on an Orbitrap)
        self.lock_reach = None        # levels.lockreach.LockReach: an Orbitrap batch's applied lock model (or None)

    def window_at(self, mz) -> tuple[float, float]:
        """(mu, sigma) ppm of the calibrated window at ``mz``: the run window, on a TOF the axis's
        centre(m) and sigma(m), on an Orbitrap whose lock model's edge carry carried ``mz`` the run
        centre plus the carry (lockreach.LockReach.centre_shift)."""
        if self.tof_axis is None or not np.isfinite(mz):
            if self.lock_reach is not None and self.tof_axis is None and np.isfinite(mz):
                c = self.lock_reach.centre_shift(mz)
                if c:
                    return float(self.run_window[0]) + c, self.run_window[1]
            return self.run_window
        return float(self.tof_axis.centre(mz)), float(self.tof_axis.sigma_at(mz))

    def file_window(self, sid, mz=np.nan) -> tuple[float, float]:
        """(mu, sigma) ppm of file ``sid``'s calibrated window at that file's m/z ``mz``: its own window
        (the run window when it has none), its centre plus the edge carry where the batch lock model's
        carry carried ``mz`` (lockreach; an Orbitrap only, exactly as the scorer judged that line)."""
        mu, sg = self.windows.get(sid, self.run_window)
        if self.lock_reach is not None and self.tof_axis is None:
            c = self.lock_reach.centre_shift(mz)
            if c:
                return float(mu) + c, sg
        return mu, sg

    def pair_window(self, mz, obs=(), ts_mz=None) -> tuple[float, float]:
        """(mu, sigma) ppm of one pair's calibrated window: `window_at`, and on a TOF its sigma widened by the pair's
        own position uncertainty -- its files' m/z against its pooled m/z (median offset, and the (1.4826 MAD) / sqrt(n)
        scatter) and its merged time-series m/z (``ts_mz``) against it, added in quadrature: a position its own
        records disagree on (a trace that mixed in a neighbour) is known no better than that."""
        mu, sg = self.window_at(mz)
        if self.tof_axis is None or not np.isfinite(mz):
            return mu, sg
        parts = [0.0]
        e = np.array([(o["mz"] - mz) / mz * 1e6 for o in (obs or ()) if np.isfinite(o.get("mz", np.nan))], float)
        if len(e):
            med = float(np.median(e))
            parts += [med, 1.4826 * float(np.median(np.abs(e - med))) / np.sqrt(len(e))]
        if ts_mz is not None and np.isfinite(ts_mz):
            parts.append((float(ts_mz) - mz) / mz * 1e6)
        return mu, float(np.sqrt(sg ** 2 + sum(p * p for p in parts)))

    def fwhm(self, mz) -> float:
        return float(self.rp.fwhm(mz)) if self.rp is not None else DEFAULT_FWHM_DA

    def tol_da(self, mz, h_exp) -> float:
        """The isotope position window (Da) at ``mz`` for a line of predicted
        height ``h_exp``: max(1 ppm, 4 sigma(h)) from the position-sigma fit, 1 ppm without one."""
        if self.tof_axis is not None:
            return max(ORBI_MIN_PPM * mz * 1e-6, TOF_POS_FWHM * self.fwhm(mz))
        if self.sig_fit is not None and h_exp and h_exp > 0:
            w = ISO.position_window_ppm(h_exp, self.sig_fit)
        else:
            w = ORBI_MIN_PPM
        return w * mz * 1e-6

    def decompositions(self, counts: dict, n, a, adducts=None, *, opened=None) -> list[dict]:
        """``opened`` (levels.hc0.Opened): enumerate in the reading's space with the row's own elements
        opened (Space.opened). Only levels.split passes it; step 1 never does."""
        ads = self.decomp_adducts if adducts is None else adducts
        sp = SP.space_of(self, n)                                           # the reading's own space
        if opened is not None:
            sp = sp.opened(opened.els, opened.min_c, vk_sets=getattr(opened, "vk_sets", frozenset()))
        return SP.decompositions(sp, counts, n, a, ads)

    def lines(self, counts: dict, fwhm: float, anchor_shift: float) -> list[dict]:
        out = LN.cand_lines(counts, fwhm, anchor_shift, self.purity)
        return LN.tof_lines(out) if self.tof_axis is not None else out


def position_sigma(per_file: dict):
    """(isotopes.fit_position_sigma over every 13C iso child's residual (ppm vs
    its parent + D13C) by height, the number of children)."""
    res, hs = [], []
    for _sid, led in per_file.items():
        m0 = led[led["role"] == "M0"].set_index("peak_id")
        iso = led[(led["role"] == "iso_child") & (led["iso_label"].astype(str).str.strip() == "13C")]
        for r in iso.itertuples(index=False):
            p = r.parent_peak_id
            if p not in m0.index:
                continue
            pm = m0.loc[p, "mz"]
            pm = float(pm.iloc[0]) if isinstance(pm, pd.Series) else float(pm)
            res.append((float(r.mz) - pm - IC.D13C) / pm * 1e6)
            hs.append(float(r.height))
    return ISO.fit_position_sigma(res, hs), len(res)


def build_run_context(summary: dict, per_file: dict, win: dict, *, nmin: int = NMIN_FILES, name: str = "",
                      catalog=None) -> RunContext:
    """The context of a source before its line efficiency / carbon counts /
    indexes (`prepare_context` adds them): width model + class, FileArr per file
    with its gate (``height_gate_cps``, else ``noise_edge_cps``, else the file's
    1st-percentile height), the windows (``win`` = `run_windows`), the space
    over the families >= FAMILY_MIN_FILES files hold real evidence for, without
    cross-family mixtures (`level_families`, `level_spaces`; D4) and its shadow
    (the space of every family >= FAMILY_MIN_FILES files opened, C47), the position-sigma fit, the
    channels (profile adducts), the decomposition adducts (+ every committed
    non-ion-only adduct with a composition, + [M+NH4]+ beside [M+H]+), and the
    15N twin ratios. Raises ValueError on a source the scale does not assess."""
    from peaky.chem.resolution import Resolution
    res = summary.get("resolution")
    klass = _ev().instrument(res)[0] or "tof"
    tof_axis = tof_axis_of(summary) if klass == "tof" else None
    if klass != "orbitrap" and tof_axis is None:
        raise ValueError(f"not assessed on this instrument class ({klass})")
    rp = Resolution.from_dict(res) if (res or {}).get("coef") else None
    gates = {p["sample_id"]: float(p.get("height_gate_cps") or p.get("noise_edge_cps") or 0.0)
             for p in summary["per_file"]}
    files = {sid: FileArr(led, gates.get(sid, np.nan)) for sid, led in per_file.items()}
    for sid, fa in files.items():
        if not np.isfinite(fa.gate) or fa.gate <= 0:
            fa.gate = fa.edge
            gates[sid] = fa.edge
    windows, run_window = window_table(win)
    if tof_axis is not None:
        # the TOF window is the axis's, at the pair's m/z (window_at); this constant stands where no m/z is known
        run_window = (float(tof_axis.a), float(tof_axis.sigma))
        windows = {sid: run_window for sid in per_file}
    fams, fams_unev, fams_dropped = level_families(summary, per_file, win)
    space, shadow = level_spaces(summary, fams, family_union(win)[0], catalog=catalog)
    sig_fit, n13 = position_sigma(per_file)
    labelled = any("^" in a for a in space.adducts)
    committed_adducts = []
    for led in per_file.values():
        committed_adducts += [x for x in led.loc[led["role"] == "M0", "adduct"].dropna().astype(str).unique()]
    # an acid-cluster side channel (C.ACID_CLUSTER_CHANNELS) opens per FILE on that file's evidence: one acting
    # file's cluster rows must not put the channel into every file's run-wide grid. The levels see it only as the
    # TOF same-ion twin of [M+NO3]- (TOF_TWIN_ADDUCTS, below), where a fitted TOF axis says so.
    committed_adducts = [x for x in committed_adducts if x not in C.ACID_CLUSTER_CHANNELS]
    run_channels = list(dict.fromkeys(list(space.adducts) + [x for x in committed_adducts if x in C.ADDUCT_SHIFTS]))
    channels = list(space.adducts)
    decomp = list(dict.fromkeys(channels + [x for x in committed_adducts
                                            if x not in SP.ION_ONLY and SP.adduct_delta(x) is not None]))
    decomp += [v for k_, v in NH4_ALIAS.items() if k_ in decomp and v not in decomp]
    if tof_axis is not None:
        decomp += [v for k_, v in TOF_TWIN_ADDUCTS.items() if k_ in decomp and v not in decomp]
    purity = space.prof.purity if getattr(space.prof, "purity", None) is not None else ISO.LABEL_PURITY_15N
    ctx = RunContext(name, files, gates, windows, run_window, space, klass, rp, sig_fit, {}, nmin, channels, decomp,
                     labelled, purity=purity)
    ctx.run_channels = run_channels
    carry = tof_carryover_of(summary) if tof_axis is not None else None
    if carry and carry["adduct"] in C.ADDUCT_SHIFTS and carry["adduct"] not in ctx.channels:
        # the reagent the batch carries over (a bromide TOF's nitrate): its cluster channel is a mass competitor of
        # every ion -- enumerated, never an engine channel, never a decomposition of the committed ion
        ctx.channels = list(ctx.channels) + [carry["adduct"]]
    ctx.carryover = carry
    ctx.window_records = win
    ctx.families = fams
    ctx.families_dropped = fams_dropped
    ctx.families_unevidenced = fams_unev
    ctx.space_shadow = shadow
    ctx.n_13c_children = n13
    ctx.tof_axis = tof_axis
    if klass == "orbitrap":
        # an applied lock model's reach and edge carry: the window beyond the scope (levels.lockreach)
        ctx.lock_reach = LR.lock_reach_of(summary, per_file, windows)
    ctx.twin_q = twin_ratios(ctx, per_file)
    return ctx


def twin_ratios(ctx: RunContext, files_led: dict) -> dict:
    """Labelled run: per file, the TWIN_Q quantile of h([M+^NO3]-)/h([M+NO3]-)
    over the neutrals committed on both with the 14N cluster >= TWIN_BRIGHT_X
    x the gate (>= TWIN_MIN_PAIRS such neutrals)."""
    out = {}
    if not ctx.labelled:
        return out
    for sid, led in files_led.items():
        m = led[led["role"] == "M0"]
        h = pd.to_numeric(m["height"], errors="coerce")
        nf = m["neutral_formula"].astype(str)
        h14 = h[m["adduct"] == "[M+NO3]-"].groupby(nf[m["adduct"] == "[M+NO3]-"]).max()
        h15 = h[m["adduct"] == "[M+^NO3]-"].groupby(nf[m["adduct"] == "[M+^NO3]-"]).max()
        j = pd.concat([h14, h15], axis=1, keys=["h14", "h15"]).dropna()
        j = j[j["h14"] >= TWIN_BRIGHT_X * ctx.gates.get(sid, np.inf)]
        if len(j) >= TWIN_MIN_PAIRS:
            out[sid] = float(np.quantile(j["h15"] / j["h14"], TWIN_Q))
    return out


def _anchor_shift(mz: float, n: str, a: str) -> float:
    """m/z minus the reading's mono ion m/z when the peak is not the mono line (>= 0.3 Da), else 0."""
    try:
        ash = mz - C.ion_mz(n, a)
    except Exception:  # noqa: BLE001
        ash = 0.0
    return 0.0 if abs(ash) < 0.3 else ash


def efficiency(ctx: RunContext, facts: pd.DataFrame, files_led: dict, nmin: int, *, c13_points: list | None = None) -> dict:
    """Per element: the median seen/theory height of the committed readings'
    single-element lines that are present (free) in >= 50 % of >= ``nmin``
    detectable files, clipped to [0.25, 1], over >= 3 pairs: {el: (eff, n pairs)}.
    Evaluated with no efficiency applied.

    ``c13_points`` (a list, filled in place; the 13C gate): the run's 13C calibration points for `lines.c13_band` -- per
    committed reading no isotope check or label twin refutes, the median log(seen / theory) of its 13C line over its
    files at predicted S/N >= lines.DET_SNR where the line is there, when it is testable (free or absent) in >=
    ``nmin`` such files and there in >= half of them."""
    pairs = pairs_from_files(files_led, facts)
    refuted = refuted_readings(facts) if c13_points is not None else set()
    eff0 = ctx.eff
    ctx.eff = {}
    per = defaultdict(list)
    for k, pr in pairs.items():
        if not pr["obs"]:
            continue
        n, a = k
        cnt = SP.ion_counts_of(n, a, pr["ion"])
        if not cnt:
            continue
        ash = _anchor_shift(pr["mz"], n, a)
        c = dict(name="", counts=cnt, lines=ctx.lines(cnt, ctx.fwhm(pr["mz"]), ash))
        for r in LN.eval_candidate(ctx, c, pr["obs"], pr["pairkey"]):
            L = r["L"]
            if c13_points is not None and L["label"] == LN.C13_LABEL and L["mode"] != "reagent14N" \
                    and f"{n}|{a}" not in refuted:
                t13 = [p for p in r["per"] if p[3] and p[0] in ("free", "absent")]
                s13 = [p for p in t13 if p[0] == "free" and p[1] > 0 and p[2] > 0]
                if len(t13) >= nmin and len(s13) >= 0.5 * len(t13):
                    c13_points.append(float(np.median([np.log(p[1] / p[2]) for p in s13])))
            if len(L["elements"]) != 1 or L["mode"] == "reagent14N":
                continue
            det = [p for p in r["per"] if p[3] and p[0] not in ("occupied", "shadowed")]
            if len(det) < nmin:
                continue
            seen = [p for p in det if p[0] == "free"]
            if len(seen) < 0.5 * len(det):
                continue
            per[L["elements"][0]].append(float(np.median([p[1] / p[2] for p in seen])))
    ctx.eff = eff0
    return {el: (float(np.clip(np.median(v), 0.25, 1.0)), len(v)) for el, v in per.items() if len(v) >= 3}


def bias_area(iso_tab: pd.DataFrame | None) -> float:
    """Rule C's area bias from tables/iso_checks.csv (0 when absent)."""
    if iso_tab is None or "bias_area" not in iso_tab.columns:
        return 0.0
    b = pd.to_numeric(iso_tab.loc[iso_tab["check"] == "C", "bias_area"], errors="coerce").dropna()
    return float(b.iloc[0]) if len(b) else 0.0


def carbon_counts(ctx: RunContext, iso_tab: pd.DataFrame | None, facts: pd.DataFrame, files_led: dict, nmin: int,
                  prof_adducts, bias: float):
    """Test (c)'s observed carbon counts {(n, a): dict(c, se, n, src)}: rule
    C's pooled time-series reading (tables/iso_checks.csv) where it is testable
    (>= C_NMIN spectra, occupancy <= C_OCC_MAX; scan_edge / exempt_14N kept as
    NaN), else the same reading over the per-file ledgers (>= ``nmin`` used
    files, occupancy <= C_OCC_MAX x used; a file counts where rule C would count
    its spectrum: the 13C line >= C_KDL x the edge and, with the row's server
    S/N, a predicted 13C S/N >= IC.C_MIN_SNR13). Also returns the per-file deviations
    from rule C that `se_model` reads."""
    truthy = _ev().truthy
    out = {}
    src_ts = {}
    if iso_tab is not None and len(iso_tab):
        c = iso_tab[iso_tab["check"] == "C"]
        for r in c.itertuples(index=False):
            k = (r.neutral_formula, r.adduct)
            if r.verdict in ("scan_edge", "exempt_14N"):
                src_ts[k] = dict(c=np.nan, se=np.nan, n=int(r.n_used), src=f"rule C {r.verdict}")
                continue
            occ = float(r.occupied) if pd.notna(r.occupied) else 0.0
            if pd.notna(r.c_area) and int(r.n_used) >= C_NMIN_TS and not (occ > IC.C_OCC_MAX):
                src_ts[k] = dict(c=float(r.c_area), se=float(r.se_area) if pd.notna(r.se_area) else np.nan,
                                 n=int(r.n_used), src=f"rule C, {int(r.n_used)} spectra")
    pairs = pairs_from_files(files_led, facts)
    io_set = set(pair_key(facts[facts["ion_only"].map(truthy)])) if "ion_only" in facts.columns else set()
    prof = type("P", (), {"adducts": prof_adducts})()
    per_file_dev = []
    for k, pr in pairs.items():
        if k in src_ts and (np.isfinite(src_ts[k]["c"]) or "exempt" in src_ts[k]["src"]
                            or "scan_edge" in src_ts[k]["src"]):
            out[k] = src_ts[k]
        n, a = k
        cnt = SP.ion_counts_of(n, a, pr["ion"])
        nC = int(cnt.get("C", 0))
        if nC < 1 or not pr["obs"]:
            continue
        if a in SP.ION_ONLY or (k in io_set):
            continue          # rule C's scope: stamped, not ion-only pairs
        if IC._labelled_sibling(a, prof):
            out.setdefault(k, dict(c=np.nan, se=np.nan, n=0, src="exempt_14N"))
            continue
        mzm = pr["mz"]
        wf = ((mzm + 1.0) / mzm) ** 1.5
        oth = cnt.get("O", 0) * IC.R17O
        a0s, a1s, used, occ, cf, xs = [], [], 0, 0, [], []
        for o in pr["obs"]:
            fa = ctx.files[o["sid"]]
            if not (o["h"] * nC * IC.R13C >= IC.C_KDL * fa.edge):
                continue
            sn = o.get("snr", np.nan)
            if np.isfinite(sn) and sn * nC * IC.R13C < IC.C_MIN_SNR13:
                continue          # rule C's own S/N condition: under its window's floor the 13C line reads 0 C
            t = o["mz"] + IC.D13C
            lo, hi = fa.window(t, IC.C_TOL_PPM * t * 1e-6)
            a1 = 0.0
            if hi > lo:
                j = lo + int(np.argmin(np.abs(fa.mz[lo:hi] - t)))
                a1 = fa.a[j]
                r_ = fa.role[j]
                if r_ == "M0" or (r_ == "iso_child" and fa.parent[j] != o["pid"]):
                    occ += 1
            if o["area"] <= 0:
                continue
            used += 1
            a0s.append(o["area"])
            a1s.append(a1)
            cf.append(((a1 / o["area"]) / wf - oth) / IC.R13C / (1 + bias))
            xs.append(math.log10(o["h"] * nC * IC.R13C / max(fa.edge, 1e-9)))
        if used == 0:
            continue
        x0, x1 = np.array(a0s), np.array(a1s)
        rr = x1.sum() / x0.sum()
        res_ = x1 - rr * x0
        se = (np.sqrt(used / max(used - 1, 1) * (res_ ** 2).sum()) / x0.sum() / wf / IC.R13C) if used > 1 else np.nan
        cpool = ((rr / wf - oth) / IC.R13C) / (1 + bias)
        if k in src_ts and np.isfinite(src_ts[k]["c"]) and src_ts[k]["c"] > 0:
            # rule C can read a zero 13C area over the whole series (no 13C line at all, a wrong formula):
            # no relative deviation exists against a zero carbon count
            for c_, x_ in zip(cf, xs):
                per_file_dev.append((x_, c_ / src_ts[k]["c"] - 1.0, src_ts[k]["c"], cpool))
        if k not in out and used >= nmin and occ <= IC.C_OCC_MAX * used:
            if used == 1 and ctx.cse is not None:
                se = ctx.cse(xs[0]) * cpool
            out[k] = dict(c=float(cpool), se=float(se) if np.isfinite(se) else np.nan, n=used,
                          src=f"per-file 13C, {used} files")
    _single_counts(out, iso_tab)
    return out, per_file_dev


def _single_counts(out: dict, iso_tab) -> None:
    """Test (c)'s observed count from rule C's single-spectrum form (switch PEAKY_ISO_SINGLE, batch/isosingle.py), in
    place, for a pair no other reading above gives one: its 'agree' rows, and -- with the lowering sub-option -- its
    'contradict' rows (without the sub-option a count that contradicts the committed reading must not exclude that
    reading's competitors). Test (c) reads it for the competitors only (lines._single_count_held: the committed
    reading is judged by the single form's own verdict) and excludes a competitor on it only outside the single form's
    own tolerance (`isosingle.c13_tol`). It acts per row: any pair whose rule-C row has very few usable spectra takes
    it, also inside a large pool. Off: nothing is added."""
    from peaky.batch import isosingle as ISG
    if not ISG.enabled() or iso_tab is None or not len(iso_tab) or "note" not in iso_tab.columns:
        return
    ok = ("agree", "contradict") if ISG.lowering() else ("agree",)
    c = iso_tab[(iso_tab["check"] == "C") & iso_tab["note"].astype(str).str.startswith(ISG.MARK)
                & iso_tab["verdict"].isin(ok)]
    for r in c.itertuples(index=False):
        k = (r.neutral_formula, r.adduct)
        if k in out or not pd.notna(r.c_area):
            continue
        out[k] = dict(c=float(r.c_area), se=float(r.se_area) if pd.notna(r.se_area) else np.nan, n=int(r.n_used),
                      src=f"rule C {ISG.MARK}, {int(r.n_used)} spectra")


SE_BINS = [-1, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 10]   # log10 S/N of the expected 13C line
SE_MIN_N = 5                                       # deviations per bin for a robust sd
SE_DEFAULT = 0.3                                   # relative se where no bin has one


def se_model(dev):
    """The single-file 13C-count relative se by the log10 S/N of the expected
    13C line (1.4826 MAD of the per-file deviations from rule C, per bin;
    empty bins take the nearest filled one): (f(x) -> se, table rows)."""
    if not dev:
        return None, []
    d = pd.DataFrame(dev, columns=["x", "rel", "c_ts", "c_pf"])
    bins = SE_BINS
    d["b"] = pd.cut(d["x"], bins)
    tab = d.groupby("b", observed=False)["rel"].agg(
        lambda s: 1.4826 * np.median(np.abs(s - np.median(s))) if len(s) >= SE_MIN_N else np.nan)
    edges = np.array(bins)
    vals = np.array(tab.to_numpy(float), dtype=float, copy=True)
    fin = np.where(np.isfinite(vals))[0]
    for i in range(len(vals)):
        if not np.isfinite(vals[i]) and len(fin):
            vals[i] = vals[fin[np.argmin(np.abs(fin - i))]]

    def f(x):
        i = int(np.clip(np.searchsorted(edges, x) - 1, 0, len(vals) - 1))
        return float(vals[i]) if np.isfinite(vals[i]) else SE_DEFAULT
    rows = [dict(bin=str(b), rel_sd=float(v), n=int((d["b"] == b).sum())) for b, v in zip(tab.index, vals)]
    return f, rows


ISOLINE_MIN_RATIO = 1e-4      # an indexed isotope line predicts >= 1e-4 x its reading's M0


def prepare_indexes(ctx: RunContext, files_led: dict) -> None:
    """The source's committed, unrefuted M0 positions (``m0_mz`` / ``m0_pk``)
    and, per file, every isotope line (ratio >= 1e-4, x efficiency) of every
    committed, unrefuted reading's brightest M0 (``isolines``)."""
    mzs, pks = [], []
    for sid, led in files_led.items():
        fa = ctx.files[sid]
        m0 = led[led["role"] == "M0"].copy()
        m0["hh"] = pd.to_numeric(m0["height"], errors="coerce")
        m0["mm"] = pd.to_numeric(m0["mz"], errors="coerce")
        m0 = m0[np.isfinite(m0["mm"]) & (m0["hh"] > 0) & m0["neutral_formula"].notna() & m0["adduct"].notna()]
        m0 = m0.sort_values("hh", ascending=False, kind="mergesort").drop_duplicates(["neutral_formula", "adduct"])
        rows = []
        pk_pos = {}
        for r in m0.itertuples(index=False):
            pk = f"{r.neutral_formula}|{r.adduct}"
            if pk in fa.refuted:
                continue
            mzs.append(float(r.mm))
            pks.append(pk)
            pk_pos[pk] = (float(r.mm), float(r.hh))
            cnt = SP.ion_counts_of(str(r.neutral_formula), str(r.adduct), getattr(r, "ion_formula", None))
            if not cnt:
                continue
            ash = _anchor_shift(float(r.mm), str(r.neutral_formula), str(r.adduct))
            for L in ctx.lines(cnt, ctx.fwhm(float(r.mm)), ash):
                if L["mode"] == "reagent14N" or L["ratio"] < ISOLINE_MIN_RATIO:
                    continue
                eff = min([ctx.eff.get(e, 1.0) for e in L["elements"]] or [1.0])
                rows.append((float(r.mm) + L["d"], min(L["span"][0], L["d"]), max(L["span"][1], L["d"]),
                             L["ratio"] * eff, pk, str(r.neutral_formula), L["label"]))
        rows.sort(key=lambda t: t[0])
        ctx.isolines[sid] = dict(c=np.array([t[0] for t in rows]), lo=np.array([t[1] for t in rows]),
                                 hi=np.array([t[2] for t in rows]), r=np.array([t[3] for t in rows]),
                                 pk=[t[4] for t in rows], neutral=[t[5] for t in rows], label=[t[6] for t in rows],
                                 pos=pk_pos)
    o = np.argsort(np.array(mzs, float), kind="mergesort")
    ctx.m0_mz = np.array(mzs, float)[o]
    ctx.m0_pk = np.array(pks, dtype=object)[o]


def refuted_readings(facts: pd.DataFrame) -> set:
    """'neutral|adduct' of the pairs an isotope check or the label twin vetoes (iso_veto | label_veto)."""
    truthy = _ev().truthy
    m = pd.Series(False, index=facts.index)
    for c in ("iso_veto", "label_veto"):
        if c in facts.columns:
            m = m | facts[c].map(truthy).astype(bool)
    return {f"{n}|{a}" for n, a in pair_key(facts[m])}


def prepare_context(inputs: SourceInputs, facts: pd.DataFrame, *, win: dict | None = None, nmin: int = NMIN_FILES,
                    name: str = "", catalog=None) -> RunContext:
    """A batch source's full context, in the reference's order: windows
    (``win``, default `run_windows`) -> `build_run_context` -> line efficiency
    -> carbon counts + se model -> refuted readings (``facts``' iso / label
    vetoes) -> `prepare_indexes` -> the series line test's index and bands
    (``ctx.m10``, `isoseries.prepare`; an Orbitrap with a stamped series).
    ``facts`` = the pair table (neutral_formula,
    adduct, mz, ion, ppm, ion_only, iso_veto, label_veto)."""
    pf = inputs.per_file
    win = run_windows(inputs.summary, pf, catalog=catalog) if win is None else win
    ctx = build_run_context(inputs.summary, pf, win, nmin=nmin, name=name, catalog=catalog)
    pts: list = []
    eff = efficiency(ctx, facts, pf, nmin, c13_points=pts)
    ctx.eff = {k: v[0] for k, v in eff.items()}
    ctx.eff_pairs = {k: v[1] for k, v in eff.items()}
    ctx.c13_band = LN.c13_band(pts)                  # the 13C gate: the run's own 13C band
    if ctx.tof_axis is None:
        c13, dev = carbon_counts(ctx, inputs.iso_checks, facts, pf, nmin, ctx.space.adducts, bias_area(inputs.iso_checks))
        ctx.cse, ctx.cse_rows = se_model(dev)
        ctx.c13 = c13
    else:                                     # a TOF's 13C line is blended with the +H homologue: no carbon counts
        ctx.cse, ctx.cse_rows, ctx.c13 = None, [], {}
    ctx.alien = label_alien(inputs.label_twins)
    refuted = refuted_readings(facts)
    for fa in ctx.files.values():
        fa.refuted = refuted
    prepare_indexes(ctx, pf)
    # gradient step 3: the isotope-line fact read off the stamped series, bands per (label, predicted-S/N bin)
    ctx.m10 = IS.prepare(ctx, inputs.ts, pf, facts, refuted)
    return ctx
