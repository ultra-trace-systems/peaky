"""The mass axis's bound at any m/z, and the F2 note beyond a TOF axis's calibrated span.

ONE function answers for a position (`axis_at`; `axis_view` for many): where it sits against the batch's mass axis
and how far a mass may be off there. Three things read it -- the level code's F2 note (`level_columns`), the table
`tables/axis_bound.csv` with its header `batch_summary['axis_bound']` (`batch_outputs`), and the merged ledger's note
(`stamp_merged`) -- so the levels, the table and the records cannot disagree.

TOF (a batch.tofaxis.TofAxis: the axis the levels read, `levels.context.tof_axis_of`):

  state    ``in_span``   inside the calibrated window (`TofAxis.extrapolated` False: the levels' own test, which
                         gives the span's end ions EDGE_K sigma of slack); d = 0
           ``margin``    0 < d <= margin_da (F1-B measures the margin; until then MARGIN_DA is None and no position
                         is in a margin: trusted = in_span only)
           ``beyond``    extrapolated: past the fitted span (side ``above`` / ``below``), or inside it on a
                         self-calibrated stretch the levels do not trust (side ``self_only``, d = 0: the
                         self-calibrants' leave-one-out sigma is above tofaxis.SELF_SCOPE_MAX_SIGMA_PPM)
           ``no_axis``   a TOF batch with no fitted axis: nothing is known (bound null)
  d        Da past the fitted span's nearer end (theoretical span ends), 0 inside
  sigma_in the axis sigma clipped into the span (`TofAxis.sigma_at`; the levels' window sigma there)
  E(d)     the measured extrapolation term, read from ``mass_axis.tof_axis.extrap`` (tofaxis.attach_extrap), else the
           module default (tofaxis.extrap_record): the maximum absolute held-out error per distance bin, held at its
           last value beyond the farthest measured distance (bound_source says so)
  B        in span: K_SIGMA x sigma_in (the levels' window); d > 0: sqrt((K_SIGMA sigma_in)^2 + E(d)^2); the
           self-only stretch keeps the levels' window K_SIGMA x sigma_in

Orbitrap (read-only, no level effect): ``in_span`` (inside the applied lock domain, holes excluded; the axis_ok span
when nothing was applied) / ``carried`` (within the edge carry's reach_da past a domain end the carry records) /
``beyond`` / ``no_window`` (no file of the batch calibrated: no run window, bound null). The bound is the run window's
K_SIGMA x sigma (m/z-free); no extrapolation term is measured there. axis_trusted: true in span, null on ``carried``
(the levels judge there on the carried centre where the carry passes its own check: a level rule not built here),
false beyond and without a window.

THE F2 NOTE (a TOF batch with a fitted axis). For every levelled pair the levels mark ``tof_above_span`` (above the
last anchor) or ``tof_below_span`` (below the first anchor) -- no 5a ceiling on either side, the note only -- or
``tof_extrapolated`` (the untrusted self-calibrated stretch, which has d = 0 and so gets no note) AND whose
pooled pair m/z lies d > 0 Da beyond the span, every OTHER ion the run's level space proposes on the level channels
within +-B of that m/z (minus the pair's own ion composition) is named: evidence_levels.csv carries
``axis_d_beyond_da``, ``axis_bound_ppm`` and ``axis_readings`` (JSON list, nearest first: neutral, adduct, ppm, the
levels' own status of that reading -- left / uncounted / excluded / none -- and its best per-file pass score where
a file's alternatives JSON holds the same ion). The merged ledger copies them for the pair (`stamp_merged`):
``axis_ambiguity`` (text, with the count and the nearest N_NAMED), ``axis_alternatives`` (JSON), and the nearest
N_NAMED appended to
``alternatives`` as 'axis: <neutral> <adduct> +x.x ppm' after the vote's own text, which stays an exact prefix. The
note never claims the reading unique (B is a measured LOWER bound). It is computed after the decision and the record:
reading, tier, level, claim and every other cell stay as they were. The text names the side (above / below the span;
below it E(d) is the curve measured above, and bound_source says so). A TOF batch with no fitted axis flags every
merged row 'no fitted TOF axis: mass bound unknown' and names nothing. Orbitrap batches get no new column.

PAST THE TRUSTED AXIS A READING STAYS ASSIGNED. The note says 'no trusted axis here: mass bound unknown' (B is a
measured lower bound, never the bound) and names the nearest readings; it never removes the reading, and no code
path moves a committed reading to the unassigned record because of the axis (MARGIN_DA only names a state). A check
against reference identifications: removing the readings past span + 50 Da broke 30 and fixed 7 on the surest set.
"""
from __future__ import annotations

import json
import math
import os
import warnings

import numpy as np
import pandas as pd

from peaky.assignment.levels import context as CX
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import space as SP
from peaky.batch import tofaxis as TA
from peaky.chem import chemistry as C

__version__ = "0.1.6"  # 0.1.6: an axis_readings status is left only for the counted segment of competitors_left;
                       # a not-counted reading is uncounted (was left)
                       # 0.1.5: the side of an outside position follows TofAxis (span midpoint; d = 0 just inside an end)
                       # 0.1.4: the note gates on tof_above_span too (the 5a ceiling left the side above the last anchor)
                       # 0.1.3: the note also below the first anchor (tof_below_span); its text says 'no trusted axis here:
                       # mass bound unknown, at least +-B'; past the trusted axis a reading stays assigned
                       # 0.1.2: reach_stop: no unkept ion above the top reads none (empty-frame fix); 0.1.1: Orbitrap carried rows: axis_trusted null; the note names its side; a re-stamp replaces
                       # its own entries; the level columns never stop the levels; header gate / reach_stop;
                       # the text names the pooled pair m/z it was computed at
                       # 0.1.0: axis_at / axis_view, tables/axis_bound.csv + batch_summary.axis_bound, the F2 note

K_SIGMA = CX.K_SIGMA
GRID_STEP_DA = 1.0
TABLE = "axis_bound.csv"
FRAME = "batch-corrected m/z (the merged ledger's and the levels' frame)"
COLUMNS = ("mz", "axis_state", "axis_side", "axis_trusted", "d_beyond_da", "centre_ppm", "sigma_in_ppm",
           "extrap_ppm", "bound_ppm", "bound_source", "nearest_anchor_mz", "nearest_anchor_kind", "anchor_gap_da",
           "applied_ppm")
IN_SPAN, MARGIN, BEYOND, NO_AXIS, CARRIED, NO_WINDOW = "in_span", "margin", "beyond", "no_axis", "carried", "no_window"
SIDE_IN, SIDE_ABOVE, SIDE_BELOW, SIDE_SELF = "in", "above", "below", "self_only"
TRUSTED_STATES = frozenset({IN_SPAN, MARGIN})
#: states whose trust the level rule has not set yet: axis_trusted is null there. An Orbitrap position on the edge
#: carry is judged on the carried centre where the carry passes its own check (a level rule not built here)
UNDECIDED_STATES = frozenset({CARRIED})
#: F1-B's trusted margin past the span (Da); not measured yet: trusted = in_span only. It never removes a reading:
#: past the trusted axis a committed reading stays assigned with the F2 note (a check against reference identifications: removing the
#: readings past span + 50 Da broke 30 and fixed 7 on the surest set)
MARGIN_DA = None
MARGIN_SOURCE = "not measured yet: trusted = in_span only"
SRC_WINDOW = "levels window"
SRC_SELF = "levels window (self-calibrated stretch, not trusted)"
SRC_HELD = "held beyond measured d"
SRC_DEFAULT = "module default"
SRC_RUN_WINDOW = "run window"
SRC_HOLE = "run window (inside a lock-domain hole)"
#: appended to bound_source below a TOF span: E(d) was measured past the span's upper end only
SRC_BELOW = "measured above the span; below it unmeasured"
NO_AXIS_TEXT = "no fitted TOF axis: mass bound unknown"
#: the F2 note's statement past the trusted axis (its B is a measured lower bound, never the bound)
NO_TRUST_TEXT = "no trusted axis here: mass bound unknown"
NO_WINDOW_TEXT = "no run window: no file of the batch calibrated"
UNRECORDED_WINDOW_TEXT = ("run window not recorded in the batch summary: the levels fit it from the ledgers "
                          "(context.fit_windows)")
#: the header's pointer to the scorer's TOF mass-error model (a separate sigma; not this table's bound)
GATE_POINTER = "gate.tof_error"
#: evidence_levels.csv's trailing F2 columns (a TOF batch with a fitted axis only)
LEVEL_COLUMNS = ("axis_d_beyond_da", "axis_bound_ppm", "axis_readings")
#: the merged ledger's F2 columns (a TOF batch only)
MERGED_COLUMNS = ("axis_ambiguity", "axis_alternatives")
ALT_TAG = "axis:"        # the merged `alternatives` entries F2 appends ('axis: NF AD +x.x ppm'; 3rd token never 'xN')
N_NAMED = 5              # readings named in the text and in `alternatives`; the JSON holds every one
MZ_SOURCE = "pooled pair m/z (tables/evidence_levels.csv mz, the position the levels judged)"
LEVELS_STATUS = ("left", "uncounted", "excluded", "none")


# ---------------------------------------------------------------------------
# the record readers
# ---------------------------------------------------------------------------
def _instrument(summary: dict) -> str | None:
    from peaky.assignment import evidence as EV
    res = (summary or {}).get("resolution")
    if res:
        return EV.instrument(res)[0]
    ma = (summary or {}).get("mass_axis") or {}
    return "tof" if "tof_axis" in ma else ("orbitrap" if ma else None)


def tof_record(summary: dict) -> dict | None:
    """The fitted TOF axis record (``mass_axis.tof_axis`` with ``fitted`` and a centre), else None."""
    rec = (((summary or {}).get("mass_axis") or {}).get("tof_axis") or {})
    return rec if rec.get("fitted") and "a" in rec else None


def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f


def _r(v, nd):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _row(**kw) -> dict:
    out = dict.fromkeys(COLUMNS[1:])
    out.update(kw)
    st = out.get("axis_state")
    out["axis_trusted"] = None if st in UNDECIDED_STATES else st in TRUSTED_STATES
    return out


# ---------------------------------------------------------------------------
# the view: one axis, many positions
# ---------------------------------------------------------------------------
class AxisView:
    """A batch's mass axis read at any m/z (`at`). Build with `axis_view`."""

    instrument: str | None = None

    def at(self, mz) -> dict:                          # pragma: no cover -- every view overrides it
        raise NotImplementedError

    def table(self, mz_range) -> pd.DataFrame:
        """One row per GRID_STEP_DA over ``mz_range`` (floor .. ceil), the COLUMNS."""
        lo, hi = (_num(x) for x in (mz_range or (np.nan, np.nan)))
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi < lo:
            return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
        grid = np.arange(math.floor(lo), math.ceil(hi) + GRID_STEP_DA / 2, GRID_STEP_DA)
        rows = [dict(mz=float(m), **self.at(float(m))) for m in grid]
        return pd.DataFrame(rows, columns=list(COLUMNS))

    def header(self, table: pd.DataFrame | None = None) -> dict:
        return {}


def _nearest(anchors, m) -> tuple:
    if not anchors:
        return None, None, None
    mz, kind = min(anchors, key=lambda x: (abs(x[0] - m), x[0]))
    return _r(mz, 4), kind, _r(abs(mz - m), 2)


class TofView(AxisView):
    instrument = "tof"

    def __init__(self, ax, *, extrap=None, applied=None, anchors=None, record=None, reach_stop=None):
        self.ax = ax
        self.reach_stop = reach_stop
        self.record = dict(record or {})
        self.extrap = dict(extrap) if extrap else None
        self.extrap_src = "mass_axis.tof_axis.extrap" if extrap else SRC_DEFAULT
        self.applied = TA.TofAxis.from_dict(applied) if applied else None
        self.anchors = sorted((float(m), str(k)) for m, k in (anchors or ()) if np.isfinite(_num(m)))
        if ax is not None and not self.anchors:
            self.anchors = [(float(ax.first), "reference"), (float(ax.last), "reference")]

    def _extrap(self) -> dict:
        return self.extrap or TA.extrap_record()

    def source_text(self, held: bool) -> str:
        rec = self._extrap()
        txt = f"extrap {rec.get('statistic', TA.EXTRAP_STATISTIC)}, {rec.get('source', '')}".rstrip(", ")
        if self.extrap is None:
            txt += f" ({SRC_DEFAULT})"
        if held:
            txt = f"{SRC_HELD} ({_num(rec.get('d_max_measured')):g} Da; {txt})"
        return txt

    def at(self, mz) -> dict:
        m = _num(mz)
        ax = self.ax
        if ax is None:
            return _row(axis_state=NO_AXIS, bound_source=NO_AXIS_TEXT)
        if not np.isfinite(m):
            return _row(axis_state=BEYOND, bound_source="no m/z")
        first, last = float(ax.first), float(ax.last)
        d = max(0.0, m - last, first - m)
        ext = bool(np.asarray(ax.extrapolated(m)))
        s_in = float(np.asarray(ax.sigma_at(min(max(m, first), last))))
        centre = float(np.asarray(ax.centre(m)))
        a_mz, a_kind, a_gap = _nearest(self.anchors, m)
        applied = (float(np.asarray(self.applied.predict(m, extrapolate=True))) if self.applied is not None else 0.0)
        base = dict(centre_ppm=_r(centre, 3), sigma_in_ppm=_r(s_in, 3), nearest_anchor_mz=a_mz,
                    nearest_anchor_kind=a_kind, anchor_gap_da=a_gap, applied_ppm=_r(applied, 3))
        if not ext:
            return _row(axis_state=IN_SPAN, axis_side=SIDE_IN, d_beyond_da=0.0, bound_ppm=_r(K_SIGMA * s_in, 3),
                        bound_source=SRC_WINDOW, **base)
        if d <= 0 and not (bool(np.asarray(ax.below_span(m))) or bool(np.asarray(ax.above_span(m)))):
            # extrapolated inside the fitted span: the self-calibrated stretch the levels do not trust (d = 0)
            return _row(axis_state=BEYOND, axis_side=SIDE_SELF, d_beyond_da=0.0, bound_ppm=_r(K_SIGMA * s_in, 3),
                        bound_source=SRC_SELF, **base)
        e, held = TA.extrap_at(d, self._extrap())
        b = math.hypot(K_SIGMA * s_in, e) if np.isfinite(e) else K_SIGMA * s_in
        state = MARGIN if (MARGIN_DA is not None and d <= MARGIN_DA) else BEYOND
        # the side as TofAxis decides it (split at the span midpoint): a position just inside an end but outside
        # its EDGE_K window reads that side with d = 0
        side = SIDE_ABOVE if m >= 0.5 * (first + last) else SIDE_BELOW
        src = self.source_text(held) + (f"; {SRC_BELOW}" if side == SIDE_BELOW else "")
        return _row(axis_state=state, axis_side=side, d_beyond_da=_r(d, 3),
                    extrap_ppm=_r(e, 3), bound_ppm=_r(b, 3), bound_source=src, **base)

    def header(self, table=None) -> dict:
        ax = self.ax
        out = dict(instrument="tof", k_sigma=K_SIGMA, margin_da=MARGIN_DA, margin_source=MARGIN_SOURCE)
        if ax is None:
            out.update(axis=None, why=NO_AXIS_TEXT)
            return out
        anc = [m for m, _k in self.anchors]
        top = max(anc) if anc else None
        out.update(span=[_r(ax.first, 4), _r(ax.last, 4)],
                   ref_span=([_r(ax.ref_first, 4), _r(ax.ref_last, 4)] if np.isfinite(ax.ref_first) else None),
                   scope=ax.scope or "reference", self_sigma=_r(ax.self_sigma, 4), sigma=_r(ax.sigma, 4),
                   extrap=self._extrap(), extrap_from=self.extrap_src,
                   top_anchor_mz=_r(top, 4) if top is not None else None,
                   n_anchors_top_25da=(int(sum(1 for m in anc if m >= top - 25.0)) if top is not None else 0),
                   anchor_kinds={str(k): int(v) for k, v in
                                 pd.Series([k for _m, k in self.anchors]).value_counts().items()},
                   applied=self.applied is not None,
                   reach_stop=self.reach_stop or dict(next_candidate_mz=None, why="not looked up (no axis tables)"),
                   gate=dict(pointer=GATE_POINTER, why="the scorer's TOF mass-error model, recorded there when the "
                             "batch built one; a separate sigma from this table's bound"))
        return out


class OrbiView(AxisView):
    instrument = "orbitrap"

    def __init__(self, summary: dict, *, anchors=None):
        from peaky.batch import massqc as MQ
        self.MQ = MQ
        ma = (summary or {}).get("mass_axis") or {}
        self.ma = ma
        sc = ma.get("scope_mz")
        self.scope = (float(sc[0]), float(sc[1])) if sc and len(sc) == 2 else None
        self.fit = None
        if ma.get("applied") and ma.get("wave"):
            try:
                self.fit = MQ.fit_from_record(ma.get("wave"))
            except Exception:  # noqa: BLE001 -- an unreadable wave: the recorded scope stands
                self.fit = None
        ec = ma.get("edge_carry") or ((ma.get("wave") or {}).get("stats") or {}).get("edge_carry") or {}
        self.carry = ec
        self.reach = _num(ec.get("reach_da")) if ec else float("nan")
        locks = ma.get("locks") or {}
        self.holes = [tuple(map(float, h)) for h in (locks.get("holes") or [])]
        self.mu, self.sigma, self.n_cal, self.n_unrecorded = run_window(summary)
        self.anchors = sorted((float(m), str(k)) for m, k in (anchors or ()) if np.isfinite(_num(m)))

    def _inside(self, m) -> bool:
        if self.fit is not None:
            try:
                return bool(np.asarray(self.MQ.in_scope(self.fit, np.array([m])))[0])
            except Exception:  # noqa: BLE001 -- a frame set maps per item: the recorded scope stands
                pass
        if self.scope is None:
            return False
        return self.scope[0] <= m <= self.scope[1] and not any(lo <= m <= hi for lo, hi in self.holes)

    def _applied(self, m) -> float:
        if self.fit is None:
            return 0.0
        try:
            out = float(np.asarray(self.MQ.apply_correction(self.fit, np.array([m])))[0])
        except Exception:  # noqa: BLE001
            return float("nan")
        return (m - out) / m * 1e6

    def at(self, mz) -> dict:
        m = _num(mz)
        win = np.isfinite(self.sigma)
        a_mz, a_kind, a_gap = _nearest(self.anchors, m)
        base = dict(centre_ppm=_r(self.mu, 3) if win else None, sigma_in_ppm=_r(self.sigma, 3) if win else None,
                    bound_ppm=_r(K_SIGMA * self.sigma, 3) if win else None,
                    bound_source=SRC_RUN_WINDOW if win else (UNRECORDED_WINDOW_TEXT if self.n_unrecorded
                                                             else NO_WINDOW_TEXT),
                    nearest_anchor_mz=a_mz, nearest_anchor_kind=a_kind, anchor_gap_da=a_gap)
        if self.scope is None or not np.isfinite(m):
            return _row(axis_state=BEYOND if win else NO_WINDOW, **base)
        lo, hi = self.scope
        d = max(0.0, m - hi, lo - m)
        side = SIDE_ABOVE if m > hi else SIDE_BELOW if m < lo else SIDE_IN
        if self._inside(m):
            state, applied = IN_SPAN, self._applied(m)
        elif d <= 0:
            state, applied = BEYOND, None
            if win:
                base["bound_source"] = SRC_HOLE
        else:
            rec = self.carry.get(side) if isinstance(self.carry, dict) else None
            carried = bool(rec) and np.isfinite(self.reach) and d <= self.reach
            state = CARRIED if carried else BEYOND
            applied = _num(rec.get("ppm")) if carried else None
        if not win:
            state = NO_WINDOW
        return _row(axis_state=state, axis_side=side, d_beyond_da=_r(d, 3),
                    applied_ppm=_r(applied, 3) if applied is not None else None, **base)

    def header(self, table=None) -> dict:
        ec = self.carry if isinstance(self.carry, dict) else {}
        return dict(instrument="orbitrap", k_sigma=K_SIGMA, level_effect="none (read-only)",
                    trusted_rule=("in_span true; carried null until the level rule on the edge carry is built; "
                                  "beyond / no_window false"),
                    files_without_recorded_window=self.n_unrecorded,
                    span=[_r(x, 4) for x in self.scope] if self.scope else None,
                    verdict=self.ma.get("verdict"), applied=bool(self.ma.get("applied")),
                    holes=[list(h) for h in self.holes],
                    edge_carry=(dict(reach_da=ec.get("reach_da"), sides=sorted(k for k in ("above", "below") if ec.get(k)))
                                if ec else None),
                    run_window=(dict(mu=_r(self.mu, 4), sigma=_r(self.sigma, 4), n_files=self.n_cal)
                                if np.isfinite(self.sigma) else None))


def run_window(summary: dict) -> tuple[float, float, int, int]:
    """(mu, sigma, n files, n files without a recorded window) of the Orbitrap run window as the levels take it
    (`context.window_table`): the median of the files' persisted degeneracy calibrations -- the files that calibrated
    alone, the pooled ones only when none did; NaN when no file calibrated. A file whose stats lack the
    ``degeneracy_cal`` key is fitted by the levels from its ledger (`context.fit_windows`), which this summary-only
    reader cannot repeat: it is counted, and with no recorded window the table says so (UNRECORDED_WINDOW_TEXT)."""
    pf = (summary or {}).get("per_file") or []
    n_unrec = sum(1 for p in pf if "degeneracy_cal" not in p)
    own = [p["degeneracy_cal"] for p in pf if p.get("degeneracy_cal") and p.get("tier_calibration") != "pooled"]
    cals = own or [p["degeneracy_cal"] for p in pf if p.get("degeneracy_cal")]
    cals = [c for c in cals if np.isfinite(_num(c.get("mu"))) and np.isfinite(_num(c.get("sigma")))]
    if not cals:
        return float("nan"), float("nan"), 0, n_unrec
    return (float(np.median([_num(c["mu"]) for c in cals])), float(np.median([_num(c["sigma"]) for c in cals])),
            len(cals), n_unrec)


def axis_view(obj, *, extrap=None, anchors=None, instrument=None, reach_stop=None) -> AxisView:
    """The view `axis_at` reads: ``obj`` = a batch summary (``mass_axis``, ``resolution``, ``per_file``), a
    batch.tofaxis.TofAxis (a TOF with that axis; ``extrap`` its record) or None (a TOF without an axis).
    ``anchors`` = [(m/z, kind)] (`anchors_from_tables`; kind reference / self / stepping / user / lock)."""
    if isinstance(obj, AxisView):
        return obj
    if obj is None or isinstance(obj, TA.TofAxis):
        return TofView(obj, extrap=extrap, anchors=anchors)
    klass = instrument or _instrument(obj)
    if klass == "tof":
        rec = tof_record(obj)
        ax = TA.TofAxis.from_dict(rec) if rec else None
        if anchors is None and rec:
            anchors = [(m, "self") for m, _x in (rec.get("self_cal") or ())]
        return TofView(ax, extrap=extrap if extrap is not None else (rec or {}).get("extrap"),
                       applied=(rec or {}).get("applied"), anchors=anchors, record=rec, reach_stop=reach_stop)
    return OrbiView(obj, anchors=anchors)


def axis_at(obj, mz, **kw) -> dict:
    """Where m/z ``mz`` sits against the batch's mass axis and how far a mass may be off there (module docstring):
    axis_state, axis_side, axis_trusted, d_beyond_da, centre_ppm, sigma_in_ppm, extrap_ppm, bound_ppm,
    bound_source, nearest_anchor_mz / _kind, anchor_gap_da, applied_ppm. ``obj`` as `axis_view` takes it (or a
    view)."""
    return axis_view(obj, **kw).at(mz)


def anchors_from_tables(summary: dict, tab_dir: str | None) -> list:
    """[(m/z, kind)] of the axis's anchors: a TOF's kept reference ions (tables/tof_axis.csv, 'reference') and its
    self-calibrants (the record's self_cal, 'self'); an Orbitrap's locks (tables/mass_axis_locks.csv, 'lock')."""
    out = []
    klass = _instrument(summary)
    if klass == "tof":
        p = os.path.join(tab_dir, "tof_axis.csv") if tab_dir else ""
        if p and os.path.isfile(p):
            t = pd.read_csv(p, low_memory=False)
            if {"tof_axis_kept", "mz_theory"} <= set(t.columns):
                keep = t["tof_axis_kept"].astype(str).str.lower().isin(["true", "1", "1.0"])
                out += [(float(x), "reference") for x in pd.to_numeric(t.loc[keep, "mz_theory"], errors="coerce")
                        if np.isfinite(x)]
        rec = tof_record(summary) or {}
        out += [(float(m), "self") for m, _x in (rec.get("self_cal") or ())]
    else:
        p = os.path.join(tab_dir, "mass_axis_locks.csv") if tab_dir else ""
        if p and os.path.isfile(p):
            t = pd.read_csv(p, low_memory=False)
            if "mz" in t.columns:
                out += [(float(x), "lock") for x in pd.to_numeric(t["mz"], errors="coerce") if np.isfinite(x)]
    return out


def reach_stop_from_tables(summary: dict, tab_dir: str | None, anchors) -> dict | None:
    """A TOF axis's ``reach_stop``: the first listed reference ion above the top anchor that the fit did not keep
    (tables/tof_axis.csv; its m/z and why), or none listed (self-calibrants the ladder rejected are not recorded)."""
    if _instrument(summary) != "tof" or tof_record(summary) is None:
        return None
    p = os.path.join(tab_dir, "tof_axis.csv") if tab_dir else ""
    if not (p and os.path.isfile(p)):
        return None
    top = max((m for m, _k in anchors), default=None)
    t = pd.read_csv(p, low_memory=False)
    if top is None or not {"tof_axis_kept", "mz_theory"} <= set(t.columns):
        return None
    m = pd.to_numeric(t["mz_theory"], errors="coerce")
    kept = t["tof_axis_kept"].astype(str).str.lower().isin(["true", "1", "1.0"])
    sel = (m > top + 1e-6) & ~kept
    # m[sel], never the full-length m: assigning a full-length Series to an EMPTY filtered frame makes pandas
    # adopt the Series' index, so `up` would come back full-length and name a reference ion that is not above the top
    up = t.loc[sel].assign(__m=m[sel]).sort_values("__m")
    if not len(up):
        return dict(next_candidate_mz=None, why="no listed reference ion above the top anchor (self-calibrants the "
                                                "ladder rejected are not recorded)")
    r = up.iloc[0]
    why = r.get("tof_axis_use") if "tof_axis_use" in up.columns else None
    return dict(next_candidate_mz=_r(_num(r["__m"]), 4),
                why=f"{r.get('neutral', '')} {r.get('channel', '')}: {why if not _blank(why) else 'not kept'}".strip())


# ---------------------------------------------------------------------------
# the F2 note: the levels' side
# ---------------------------------------------------------------------------
def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0")


def _ion_key(n, a) -> tuple:
    c = SP.ion_counts_of(n, a)
    return tuple(sorted(c.items())) if c else ()


def _comp_status(left: str, excluded: str) -> dict:
    """{ion key: 'left' | 'uncounted' | 'excluded'} of the levels' own competitors of a pair (their names:
    'NF AD[: why]'). 'left' reads only the counted segment of `competitors_left` (decide.counted_competitors_text);
    the readings of a not-counted segment ('not counted (<why>): A; B') are 'uncounted', never 'left'."""
    left = "" if left is None or (not isinstance(left, str) and pd.isna(left)) else str(left)
    unc = "; ".join(seg.split("): ", 1)[1] for seg in left.split(" || ")
                    if seg.strip().startswith(DC.NOT_COUNTED_PREFIX) and "): " in seg)
    out = {}
    for txt, st in ((excluded, "excluded"), (unc, "uncounted"), (DC.counted_competitors_text(left), "left")):
        for e in str(txt or "").replace(" || ", "; ").split("; "):
            p = e.strip().split(" ")
            if len(p) >= 2 and p[1].startswith("["):
                k = _ion_key(p[0], p[1].rstrip(":"))
                if k:
                    out[k] = st
    return out


def _file_scores(per_file: dict, keys: set) -> dict:
    """{(n, a): {ion key: best ion_score}} over the per-file ``alternatives`` JSON of each pair's M0 rows."""
    out: dict = {}
    if not keys:
        return out
    for led in (per_file or {}).values():
        if "alternatives" not in led.columns or "role" not in led.columns:
            continue
        m0 = led[led["role"].astype(str) == "M0"]
        for n, a, alts in zip(m0["neutral_formula"].astype(str), m0["adduct"].astype(str), m0["alternatives"]):
            if (n, a) not in keys:
                continue
            for e in CX.parse_alts(alts):
                s = _num(e.get("ion_score"))
                k = _ion_key(e.get("formula"), e.get("adduct"))
                if not k or not np.isfinite(s):
                    continue
                d = out.setdefault((n, a), {})
                d[k] = max(d.get(k, -np.inf), s)
    return out


def readings_at(ctx, n: str, a: str, mz: float, bound_ppm: float, *, status=None, scores=None) -> list:
    """Every OTHER ion the run's level space (``ctx.space``) proposes on the level channels (``ctx.channels``)
    within +-``bound_ppm`` of the axis centre at ``mz``, minus the pair's own ion composition: [{neutral, adduct,
    ppm, levels, scored}], nearest first."""
    mu = float(np.asarray(ctx.tof_axis.centre(mz))) if getattr(ctx, "tof_axis", None) is not None else 0.0
    own = ctx.space.canon(n, a)
    own_k = _ion_key(n, a)
    status = status or {}
    scores = scores or {}
    out = []
    for ion, (cn, ca, ppm) in ctx.space.enumerate(mz, mu - bound_ppm, mu + bound_ppm, ctx.channels).items():
        if ion == own:
            continue
        k = _ion_key(cn, ca)
        if k and k == own_k:
            continue
        sc = scores.get(k)
        out.append(dict(neutral=str(cn), adduct=str(ca), ppm=round(float(ppm), 2),
                        levels=status.get(k, "none") if k else "none",
                        scored=None if sc is None else round(float(sc), 3)))
    out.sort(key=lambda x: (abs(x["ppm"]), x["neutral"], x["adduct"]))
    return out


def level_columns(src, S, frame: pd.DataFrame) -> pd.DataFrame:
    """The F2 columns (LEVEL_COLUMNS) appended to a TOF source's level frame (the batch's own source with a fitted
    axis; any other source returns ``frame`` as it is). Filled only on pairs the levels mark ``tof_above_span``,
    ``tof_below_span`` or ``tof_extrapolated`` whose pooled pair m/z lies d > 0 Da beyond the span; every other cell of the frame is left as it is. A failure
    is warned and returns ``frame`` without the columns (the note never stops the levels; `batch_outputs` then
    records that no row was annotated)."""
    try:
        return _level_columns(src, S, frame)
    except Exception as exc:  # noqa: BLE001 -- a disclosure never stops the levels
        warnings.warn(f"[axis-bound] F2 level columns failed ({type(exc).__name__}: {exc}): no row annotated",
                      RuntimeWarning, stacklevel=2)
        return frame


def _level_columns(src, S, frame: pd.DataFrame) -> pd.DataFrame:
    ctx = getattr(S, "ctx", None)
    ax = getattr(ctx, "tof_axis", None)
    if ax is None or getattr(src, "main", None) is not None or not len(frame) \
            or "tof_extrapolated" not in frame.columns:
        return frame
    rec = tof_record(src.summary) or {}
    view = TofView(ax, extrap=rec.get("extrap"))
    n_rows = len(frame)
    d_col = [np.nan] * n_rows
    b_col = [np.nan] * n_rows
    r_col = [""] * n_rows
    keys = list(zip(frame["neutral_formula"].astype(str), frame["adduct"].astype(str)))
    mzs = pd.to_numeric(frame["mz"], errors="coerce").to_numpy(float)
    # beyond the span on either side (tof_above_span / tof_below_span, no 5a ceiling), or the 5a ceiling's own flag
    # (tof_extrapolated: an untrusted self-calibrated stretch, d = 0, so no note in the end)
    flags = [frame[c] for c in ("tof_extrapolated", "tof_below_span", "tof_above_span") if c in frame.columns]
    gated = [i for i in range(n_rows) if any(_truthy(f.iloc[i]) for f in flags) and np.isfinite(mzs[i])]
    facts = {}
    for i in gated:
        a = view.at(mzs[i])
        if a["d_beyond_da"] is not None and a["d_beyond_da"] > 0 and a["bound_ppm"] is not None:
            facts[i] = a
    scores = _file_scores(getattr(src, "per_file", {}), {keys[i] for i in facts})
    left = frame["competitors_left"] if "competitors_left" in frame.columns else pd.Series("", index=frame.index)
    excl = frame["competitors_excluded"] if "competitors_excluded" in frame.columns else \
        pd.Series("", index=frame.index)
    for i, a in facts.items():
        n, ad = keys[i]
        rd = readings_at(ctx, n, ad, float(mzs[i]), float(a["bound_ppm"]),
                         status=_comp_status(left.iloc[i], excl.iloc[i]), scores=scores.get((n, ad)))
        d_col[i] = round(float(a["d_beyond_da"]), 2)
        b_col[i] = round(float(a["bound_ppm"]), 2)
        r_col[i] = json.dumps(rd)
    out = frame.copy()
    out["axis_d_beyond_da"] = d_col
    out["axis_bound_ppm"] = b_col
    out["axis_readings"] = r_col
    return out


# ---------------------------------------------------------------------------
# the F2 note: the merged ledger
# ---------------------------------------------------------------------------
def _blank(v) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)) or str(v) in ("", "nan", "<NA>")


def note(mz: float, d: float, b: float, view_row: dict, span, readings: list, committed_ppm: float) -> tuple:
    """(text, JSON) of one row's F2 note: the same readings in both (the text names the count and the nearest
    N_NAMED)."""
    n = len(readings)
    s_in = _num(view_row.get("sigma_in_ppm"))
    e = _num(view_row.get("extrap_ppm"))
    src = view_row.get("bound_source") or ""
    side = view_row.get("axis_side")
    where = {SIDE_ABOVE: "above", SIDE_BELOW: "below"}.get(side, "beyond")
    mu = _num(view_row.get("centre_ppm"))
    # the readings' ppm are against the pair m/z; the window is centred on the axis centre there (0 on an axis whose
    # centre is applied to the m/z): say so when it is not 0
    around = f" of the axis centre ({mu:+.1f} ppm)" if np.isfinite(mu) and abs(mu) >= 0.05 else ""
    named = ", ".join(f"{x['neutral']} {x['adduct']} {x['ppm']:+.1f} ppm" for x in readings[:N_NAMED])
    if n == 0:
        body = (f"no other reading of the run's level space was found inside +-{b:.1f} ppm{around}; the bound is a "
                "measured lower bound, so this does not make the reading unique")
    elif n <= N_NAMED:
        body = (f"{n} other reading{'s' if n != 1 else ''} of the run's level space fit inside +-{b:.1f} ppm{around}: "
                f"{named}")
    else:
        body = (f"{n} other readings of the run's level space fit inside +-{b:.1f} ppm{around}; nearest {N_NAMED}: "
                f"{named} (all {n} in axis_alternatives)")
    # the pooled pair m/z: merged rows that share the pair's (neutral, adduct) at other m/z carry this same note
    text = (f"TOF axis extrapolated: pooled pair m/z {mz:.4f} lies {d:.1f} Da {where} its calibrated span "
            f"({span[0]:.2f}-{span[1]:.2f}); {NO_TRUST_TEXT}, at least +-{b:.1f} ppm ({K_SIGMA:g} x {s_in:.1f} in-span, "
            f"{e:.1f} extrapolation: {src}); {body} (committed reading {committed_ppm:+.1f} ppm). "
            "Reading, tier and level unchanged.")
    js = json.dumps(dict(mz=round(float(mz), 6), mz_source=MZ_SOURCE, span=[round(float(span[0]), 4),
                                                                              round(float(span[1]), 4)],
                         side=side, d_beyond_da=d, bound_ppm=b, centre_ppm=_r(mu, 3), sigma_in_ppm=_r(s_in, 3),
                         k=K_SIGMA, extrap_ppm=_r(e, 3),
                         bound_source=src, committed_ppm=_r(committed_ppm, 2), n_readings=n, readings=readings))
    return text, js


def _strip_axis(text: str) -> str:
    """``text`` without the F2 entries a previous stamp appended after the vote's own text (none: ``text``)."""
    tag = ALT_TAG + " "
    if text.startswith(tag):
        return ""
    k = text.find("; " + tag)
    return text if k < 0 else text[:k]


def stamp_merged(merged: pd.DataFrame, levels: pd.DataFrame | None, summary: dict) -> pd.DataFrame:
    """The merged ledger with the F2 note (module docstring): a TOF batch with a fitted axis gets MERGED_COLUMNS
    (NA off the annotated pairs) and the nearest readings appended to ``alternatives``; a TOF batch without an axis
    gets ``axis_ambiguity`` = NO_AXIS_TEXT on every row and nothing named; any other batch is returned as it is.
    A ledger stamped before is stamped again from the vote's own text: the entries a previous stamp appended are
    replaced, never repeated."""
    if _instrument(summary) != "tof" or merged is None:
        return merged
    out = merged.copy()
    rec = tof_record(summary)
    out["axis_ambiguity"] = pd.Series([NO_AXIS_TEXT if rec is None else pd.NA] * len(out), index=out.index,
                                      dtype=object)
    out["axis_alternatives"] = pd.Series([pd.NA] * len(out), index=out.index, dtype=object)
    if rec is None or levels is None or not len(levels) or "axis_readings" not in levels.columns or not len(out):
        return out
    ax = TA.TofAxis.from_dict(rec)
    view = axis_view(summary)
    span = (float(ax.first), float(ax.last))
    L = levels[levels["axis_readings"].map(lambda v: isinstance(v, str) and v.startswith("["))]
    by = {(str(r.neutral_formula), str(r.adduct)): r for r in L.itertuples(index=False)}
    if "alternatives" not in out.columns:
        out["alternatives"] = pd.Series([pd.NA] * len(out), index=out.index, dtype=object)
    elif out["alternatives"].dtype != object:
        out["alternatives"] = out["alternatives"].astype(object)        # an all-empty column reads float: text goes in
    for i in out.index:
        f = by.get((str(out.at[i, "neutral_formula"]), str(out.at[i, "adduct"])))
        if f is None:
            continue
        mz = float(f.mz)
        rd = json.loads(f.axis_readings)
        try:
            th = float(C.ion_mz(str(f.neutral_formula), str(f.adduct)))
            e0 = (mz - th) / th * 1e6
        except Exception:  # noqa: BLE001 -- an adduct without an ion composition
            e0 = float("nan")
        text, js = note(mz, float(f.axis_d_beyond_da), float(f.axis_bound_ppm), view.at(mz), span, rd, e0)
        out.at[i, "axis_ambiguity"] = text
        out.at[i, "axis_alternatives"] = js
        old = out.at[i, "alternatives"]
        old = "" if _blank(old) else str(old)
        base = _strip_axis(old)
        if rd:
            add = "; ".join(f"{ALT_TAG} {x['neutral']} {x['adduct']} {x['ppm']:+.1f} ppm" for x in rd[:N_NAMED])
            out.at[i, "alternatives"] = f"{base}; {add}" if base else add
        elif base != old:
            out.at[i, "alternatives"] = base if base else pd.NA
    return out


# ---------------------------------------------------------------------------
# the batch's one call
# ---------------------------------------------------------------------------
def run_summary(level_summary: dict | None, axis_info: dict | None) -> dict:
    """The summary the table and the merged note read: the levels' summary (its resolution, per_file and the TOF
    axis the levels judged with -- a same-air registration included) over the batch's whole mass-axis record."""
    s = dict(level_summary or {})
    ma = dict(axis_info or {})
    tof = ((level_summary or {}).get("mass_axis") or {}).get("tof_axis")
    if tof:
        ma["tof_axis"] = tof
    s["mass_axis"] = ma
    return s


def mz_range(*frames) -> tuple:
    """(min, max) finite m/z of the first frame that has any (the batch time series, else the merged ledger)."""
    for f in frames:
        if f is None or not len(f) or "mz" not in f.columns:
            continue
        m = pd.to_numeric(f["mz"], errors="coerce").to_numpy(float)
        m = m[np.isfinite(m)]
        if len(m):
            return float(m.min()), float(m.max())
    return float("nan"), float("nan")


def bound_table(summary: dict, tab_dir: str | None, ts=None, merged=None) -> tuple[pd.DataFrame, dict]:
    """(tables/axis_bound.csv, its batch_summary header) of a batch: one row per GRID_STEP_DA over the batch time
    series' m/z range."""
    rng = mz_range(ts, merged)
    anchors = anchors_from_tables(summary, tab_dir)
    view = axis_view(summary, anchors=anchors, reach_stop=reach_stop_from_tables(summary, tab_dir, anchors))
    t = view.table(rng)
    head = dict(version=__version__, table=f"tables/{TABLE}", frame=FRAME, grid_step_da=GRID_STEP_DA,
                mz_range=[_r(x, 4) for x in rng], n_rows=int(len(t)),
                states={str(k): int(v) for k, v in t["axis_state"].value_counts().items()} if len(t) else {})
    head.update(view.header(t))
    return t, head


def batch_outputs(merged, levels, level_summary, axis_info, ts, tab_dir, *, log=None):
    """assign_batch's one call before merged_ledger.csv is saved: writes tables/axis_bound.csv and returns (the merged
    ledger with the F2 note on a TOF batch, the ``batch_summary['axis_bound']`` header). A failure is logged and
    recorded in the header; the merged ledger then stays as it was."""
    s = run_summary(level_summary, axis_info)
    head: dict = {"version": __version__}
    try:
        t, head = bound_table(s, tab_dir, ts, merged)
        t.to_csv(os.path.join(tab_dir, TABLE), index=False)
    except Exception as exc:  # noqa: BLE001 -- a disclosure table never stops the batch
        head["error"] = f"axis_bound table failed ({type(exc).__name__}: {exc})"
        if log:
            log(f"[axis-bound] {head['error']}")
    try:
        merged = stamp_merged(merged, levels, s)
    except Exception as exc:  # noqa: BLE001 -- the note never stops the batch
        head["merged_error"] = f"F2 note failed ({type(exc).__name__}: {exc})"
        if log:
            log(f"[axis-bound] {head['merged_error']}")
    if _instrument(s) == "tof" and tof_record(s) is not None and levels is not None and len(levels) \
            and "axis_readings" not in levels.columns:
        head["merged_error"] = "the levels carry no F2 columns (level_columns failed): no row annotated"
        if log:
            log(f"[axis-bound] {head['merged_error']}")
    if log and "error" not in head:
        log(f"[axis-bound] tables/{TABLE}: {head.get('n_rows', 0)} rows ({head.get('instrument')}); states "
            f"{head.get('states', {})}")
    return merged, head
