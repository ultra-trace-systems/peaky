"""The Orbitrap level window beyond the batch lock model's reach.

An applied lock model (batch.axislock.AxisModel; a frame model's inner lock model) corrects peak m/z only
inside its scope: its segments' domains, holes excluded. A peak outside keeps its measured m/z, while each
file's centre is fitted on the corrected peaks. A sub-ppm model therefore carries its correction at its first
and last lock into the scorer's centre of every line up to ``reach_da`` beyond it (the EDGE CARRY:
masscal.edge_carry_at / carried_centre). The levels judge a pair in the scorer's frame (`LockReach.state`, read
at the pair's pooled m/z, which is on the served axis like the per-file ledgers):

- ``in_span``: the m/z is the served image of the lock span, a hole or a gap between segments included (the
  model interpolates there; nothing is carried). The window is as before.
- ``carried``: the scorer carried the line (edge_carry_at != 0), and that side's carry passes its check (or the
  check is not run). The window centre is the carried centre: the run centre plus the carry at the pooled m/z,
  and each file's centre plus the carry at that file's m/z (`centre_shift`).
- ``outside``: past the lock span and not carried. That covers past ``reach_da``, a model the batch granted no
  carry, a frame batch (the scorer serves each item its frame map, which carries no edge), and a line carried by
  a side whose carry fails its check (its row records the check: `check_text`). The pair is judged exactly as
  on the base: the window as before, no cap and no level rule (the 5a
  lock-reach cap and its axis_ok variant were dropped: on graded reference identifications the cap broke right levels and caught no wrong ion).

The state is a record only (source: ``orbi_axis_state``); the one thing it moves is the window centre where the
line is ``carried``.

The carry the levels apply is the one the scorer reads (`scorer_carry`, as io_mascope.axis_edge_carry: the
per-item fit's own ``edge_carry``), never ``mass_axis['edge_carry']``: on a frame batch that key can hold the
raw model's carry, which no item is scored under.

The carry's check (`carry_check`). The carry's value is the axis to about 0.1 ppm within its reach
(assign_batch.EDGE_CARRY_DA, measured against an independent axis). The committed Assigned readings the carry
moved are its test. Per side, take each pair's median per-file error from its carried centre (the file's
level-window centre plus the carry at that file's m/z); the decision is the median over pairs and its standard
error SE (SE_MEDIAN x MAD_SIGMA x MAD / sqrt(n), MAD over the pairs' medians). The side FAILS only when that
median lies further than CARRY_CHECK_PPM AND further than CARRY_CHECK_SE standard errors from the carried centre:
a disagreement within the carry's own uncertainty, or within CARRY_CHECK_PPM, passes. The check runs only from
CARRY_CHECK_MIN_PAIRS (3) pairs, so its SE is always defined there (n > 1); an SE of 0 (every pair's median the
same) leaves the CARRY_CHECK_PPM condition alone to decide. With fewer pairs the check is not run and the carry
stands, as the scorer used it.
Every side's result (passes / fails / not run, with n, the standard error of the median and two other
statistics) is written on each row it governs (source: ``orbi_carry_check``). Known limits: the tested
readings were committed inside the carried window, which leans the check toward passing; with few pairs the
statistic's choice can decide the side (docs/EVIDENCE_LEVELS.md section 5.1.1).

Inside the lock domain nothing changes. A TOF batch, a reference wave, a batch without a mass axis, a lock
model the batch did not apply (axis_ok: nothing corrected, nothing carried) and an unreadable lock-model record
(logged) have no lock reach (`lock_reach_of` returns None).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from peaky.assignment import masscal as MC
from peaky.chem import chemistry as C

__version__ = "0.3.1"  # the carry check fails only past CARRY_CHECK_PPM AND past CARRY_CHECK_SE standard errors
# 0.3.0: the 5a lock-reach cap and its axis_ok switch dropped: only the carried centre
# 0.2.0: the scorer's own carry (none on a frame batch), the check recorded on every row, axis_ok switch
# 0.1.0: the carried level window within reach_da; 5a beyond it or where the carry fails its check

#: the batch's mass-axis keys the levels read (assign_batch._levels_mass_axis passes them on an Orbitrap batch)
SUMMARY_KEYS = ("applied", "verdict", "model", "wave", "edge_carry", "scope_mz")
#: the carry's own accuracy (assign_batch.EDGE_CARRY_DA: within 30 Da of the edge its value is the axis to ~0.1 ppm
#: on the flat EasyIC axes; a curved labelled-nitrate axis bends 0.2 -> 0.4 ppm away further out). A side whose
#: carried Assigned readings sit further than this from the carried centre (median over pairs) fails its check
CARRY_CHECK_PPM = 0.1
#: ... and only when it also lies further than this many standard errors of that median: a side
#: fails its check when |median| > CARRY_CHECK_PPM AND |median| > CARRY_CHECK_SE x SE
CARRY_CHECK_SE = 2.0
#: fewer carried Assigned pairs on a side: the check is not run (a median of three ignores one stray reading,
#: axislock.EDGE_LOCKS_MIN); the carry stands as the scorer used it
CARRY_CHECK_MIN_PAIRS = 3
#: the check's recorded spread: the median's standard error = SE_MEDIAN x (MAD_SIGMA x MAD) / sqrt(n) (normal data)
SE_MEDIAN = 1.2533
MAD_SIGMA = 1.4826
#: a committed peak this far (Da) or further from its reading's mono ion is not that line (competitors.ANCHOR_SHIFT_MIN_DA)
MONO_MAX_DA = 0.3
#: the served-image fixed point (AxisModel.invert's iteration count)
INVERT_ITER = 8

IN_SPAN, CARRIED, OUTSIDE = "in_span", "carried", "outside"
STATES = (IN_SPAN, CARRIED, OUTSIDE)


def _lock_model(fit):
    """(the lock model a mass-axis fit applies, frame_inner): an AxisModel itself, a frame model's inner AxisModel;
    (None, False) otherwise (a TOF axis, a reference wave, nothing)."""
    from peaky.batch.axislock import AxisModel
    if isinstance(fit, AxisModel):
        return fit, False
    inner = getattr(fit, "inner", None)
    return (inner, True) if isinstance(inner, AxisModel) else (None, False)


def scorer_carry(fit) -> dict | None:
    """The edge carry the scorer reads off the per-item fit (io_mascope.axis_edge_carry: ``fit.edge_carry``). A
    frame serves each item its own map (FrameSet.for_item), which carries none today; None without a record."""
    item = next(iter(fit.items.values()), None) if hasattr(fit, "for_item") else fit
    rec = getattr(item, "edge_carry", None)
    return dict(rec) if rec else None


@dataclasses.dataclass
class LockReach:
    """The lock model, the edge carry the scorer used (None: no carry), the carry's check per side
    ({'below' | 'above': dict(n_pairs, n_rows, resid_ppm, se_ppm, rows_ppm, mean_ppm, ok, text)}) and whether the
    model is a frame model's inner one."""
    model: object
    carry: dict | None
    check: dict
    frame_inner: bool = False

    def __post_init__(self):
        self._cache: dict = {}

    @property
    def lo(self) -> float:
        return float(self.model.segments[0]["lo"])

    @property
    def hi(self) -> float:
        return float(self.model.segments[-1]["hi"])

    @property
    def reach_da(self) -> float | None:
        return float(self.carry["reach_da"]) if self.carry else None

    def carry_at(self, mz) -> float:
        """The scorer's carry (ppm) at a served m/z: masscal.edge_carry_at."""
        return float(MC.edge_carry_at(self.carry, float(mz))) if self.carry else 0.0

    def in_span(self, mz) -> bool:
        """Is the served m/z the image of a peak inside the lock span? The measured m/z that the model would have
        corrected onto it (the fixed point of m = c / (1 - ppm(m) 1e-6), the nearest segment's model outside every
        domain) lies in a segment's domain, or between the first and the last lock (a hole or a gap between
        segments counts as inside: the model interpolates there)."""
        c = float(mz)
        r = c
        for _ in range(INVERT_ITER):
            p = float(np.asarray(self.model.predict(np.array([r]), extrapolate=True), float)[0])
            if not np.isfinite(p):
                break
            r = c / (1 - p * 1e-6)
        return bool(self.lo <= r <= self.hi or np.asarray(self.model.in_scope(np.array([r])), bool)[0])

    def state(self, mz) -> tuple[str, float]:
        """(state, the carry applied to the window centre in ppm) at a served m/z. `STATES`; ('', 0.0) for a
        non-finite m/z (not judged). A record only: no state caps a level."""
        try:
            m = float(mz)
        except (TypeError, ValueError):
            return "", 0.0
        if not np.isfinite(m):
            return "", 0.0
        if m in self._cache:
            return self._cache[m]
        out = self._state(m)
        self._cache[m] = out
        return out

    def side(self, m: float) -> str:
        return "below" if m < self.lo else "above"

    def _state(self, m: float) -> tuple[str, float]:
        c = self.carry_at(m)
        if c != 0.0:
            chk = self.check.get(self.side(m)) or {}
            if chk.get("ok") is False:
                return OUTSIDE, 0.0         # a failed carry: judged as on the base (check_text records why)
            return CARRIED, c
        if self.in_span(m):
            return IN_SPAN, 0.0
        return OUTSIDE, 0.0

    def check_text(self, mz) -> str:
        """The check of the side whose carry the scorer applied at a served m/z (passes / fails / not run); '' where
        no carry applied (inside the domain, past the reach, in a hole, no carry)."""
        try:
            m = float(mz)
        except (TypeError, ValueError):
            return ""
        if not np.isfinite(m) or self.carry_at(m) == 0.0:
            return ""
        return (self.check.get(self.side(m)) or {}).get("text", "")

    def centre_shift(self, mz) -> float:
        """The ppm the level window's centre moves by at a served m/z: the carry where the state is `carried`, else
        0 (inside the lock span, outside it uncarried, at a side whose carry fails its check)."""
        st, c = self.state(mz)
        return c if st == CARRIED else 0.0


def carry_check(model, carry: dict | None, per_file: dict, windows: dict) -> dict:
    """The edge carry's check per side (see the module docstring): {'below' | 'above': dict(n_pairs, n_rows,
    resid_ppm (the median of the pairs' medians: the decision), se_ppm (its standard error), rows_ppm (the median
    over rows), mean_ppm (the mean of the pairs' medians), ok, text)}; ok None (not run) below
    CARRY_CHECK_MIN_PAIRS pairs. ``windows`` = {sid: (mu, sigma)} of the level windows; a file without a finite
    centre gives no row. {} without a carry."""
    if not carry:
        return {}
    lo = float(model.segments[0]["lo"])
    acc: dict = {"below": {}, "above": {}}
    rows: dict = {"below": [], "above": []}
    th_of: dict = {}
    for sid, led in per_file.items():
        mu = (windows.get(sid) or (np.nan, np.nan))[0]
        if led is None or not len(led) or not np.isfinite(mu):
            continue
        m0 = led[(led["role"].astype(str) == "M0") & (led["tier"].astype(str) == "Assigned")] \
            if {"role", "tier"} <= set(led.columns) else led.iloc[:0]
        if not len(m0):
            continue
        mz = pd.to_numeric(m0["mz"], errors="coerce").to_numpy(dtype=float)
        cv = np.asarray(MC.edge_carry_at(carry, mz), float)
        for j in np.flatnonzero(cv != 0):
            n, a = m0["neutral_formula"].iloc[j], m0["adduct"].iloc[j]
            if not (isinstance(n, str) and n and isinstance(a, str) and a):
                continue
            if (n, a) not in th_of:
                try:
                    th_of[(n, a)] = float(C.ion_mz(n, a))
                except Exception:  # noqa: BLE001 -- an adduct without an ion composition: no error to read
                    th_of[(n, a)] = np.nan
            th = th_of[(n, a)]
            if not (np.isfinite(th) and abs(mz[j] - th) < MONO_MAX_DA):
                continue
            side = "below" if mz[j] < lo else "above"
            r = (mz[j] - th) / th * 1e6 - (mu + cv[j])
            acc[side].setdefault((n, a), []).append(r)
            rows[side].append(r)
    out = {}
    for side, pairs in acc.items():
        meds = np.array([float(np.median(v)) for v in pairs.values()], float)
        n = len(meds)
        res = float(np.median(meds)) if n else float("nan")
        se = (SE_MEDIAN * MAD_SIGMA * float(np.median(np.abs(meds - res))) / np.sqrt(n)) if n > 1 else float("nan")
        rows_med = float(np.median(rows[side])) if rows[side] else float("nan")
        mean = float(np.mean(meds)) if n else float("nan")
        edge = carry.get(side) or {}
        where = f"the edge carry {side} m/z {float(edge.get('mz', np.nan)):.2f} ({float(edge.get('ppm', np.nan)):+.3f} ppm)"
        stats = (f"median of {n} pair medians, SE {se:.3f}; median of {len(rows[side])} rows {rows_med:+.3f}, "
                 f"mean of pair medians {mean:+.3f}")
        if n < CARRY_CHECK_MIN_PAIRS:
            ok, text = None, (f"{where}: check not run ({n} carried Assigned pair(s) < {CARRY_CHECK_MIN_PAIRS}); "
                              "the carry stands")
        elif abs(res) <= CARRY_CHECK_PPM:
            ok, text = True, (f"{where} passes its check: the carried Assigned readings sit {res:+.3f} ppm off the "
                              f"carried centre ({stats}; within {CARRY_CHECK_PPM:g} ppm)")
        elif abs(res) <= CARRY_CHECK_SE * se:
            ok, text = True, (f"{where} passes its check: the carried Assigned readings sit {res:+.3f} ppm off the "
                              f"carried centre ({stats}; more than {CARRY_CHECK_PPM:g} ppm but within "
                              f"{CARRY_CHECK_SE:g} SE = {CARRY_CHECK_SE * se:.3f} ppm)")
        else:
            ok, text = False, (f"{where} fails its check: the carried Assigned readings sit {res:+.3f} ppm off the "
                               f"carried centre ({stats}; more than {CARRY_CHECK_PPM:g} ppm and more than "
                               f"{CARRY_CHECK_SE:g} SE = {CARRY_CHECK_SE * se:.3f} ppm)")
        out[side] = dict(n_pairs=n, n_rows=len(rows[side]), resid_ppm=res, se_ppm=se, rows_ppm=rows_med,
                         mean_ppm=mean, ok=ok, text=text)
    return out


def lock_reach_of(summary: dict, per_file: dict, windows: dict) -> LockReach | None:
    """The source's lock reach: the batch's APPLIED lock model (``mass_axis['applied']`` and a 'locks' wave, or a
    frame model's inner lock model; never an unapplied axis_ok model), the carry the scorer read
    (`scorer_carry`) and the carry's check on the per-file ledgers and level windows; None otherwise. Orbitrap
    sources only (context.build_run_context). A wave record this build cannot read is logged and gives None."""
    ma = (summary or {}).get("mass_axis") or {}
    wave = ma.get("wave")
    if not wave or not bool(ma.get("applied")):
        return None
    from peaky.batch import massqc as MQ
    try:
        fit = MQ.fit_from_record(wave)
    except Exception as exc:  # noqa: BLE001 -- logged: the levels then judge every pair as before
        from loguru import logger
        logger.warning("levels: the batch's lock-model record could not be read ({}: {}); no lock reach -- the "
                       "Orbitrap level window takes no edge carry",
                       type(exc).__name__, exc)
        return None
    model, frame_inner = _lock_model(fit)
    if model is None or not getattr(model, "segments", None):
        return None
    carry = scorer_carry(fit)
    return LockReach(model=model, carry=carry, check=carry_check(model, carry, per_file, windows),
                     frame_inner=frame_inner)
