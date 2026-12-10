"""Targeted assignment: a per-file run that searches formulas only inside given m/z windows.

WHY. The coverage rule (batch/sampling.py) holds every unit that reaches S/N 5 in any spectrum, and
the extra picks it needs beyond the presence cover -- the episode stage's files, the residual
stage's files, a selected time slice -- exist to hold a FEW target units each. A full per-file run
costs the same whatever the pick is for (measured on the Orbitrap campaign batch: ~6 min per
spectrum per job; +205 extra spectra -> ~20 h per job). Most of a file's run is spent proposing
formulas for peaks the pick was not taken for: per file of that batch, pass 7 (certified-neutral
discovery over the residual) 157 s, pass 2 (series growth) 38 s, pass 4 (residual explainers) 22 s,
against pass 1 (the whole-file formula grid, local scorer) 4.5 s and pass 0 0.1 s (21 files, the
stage timings of the batch log).

THE SEAM: admission, after the calibration. A targeted run (`assign.run(target_windows=...)`)
keeps every peak of the file in its ledger and every stage running; what changes is which peaks
the formula PROPOSERS may search:

  * pass 0 (the known list) and pass 1 (the formula grid) search the whole file, as in a full
    run. Their commits are the file's calibration backbone (`passes.calibrate`: ~1,500 rows on a
    campaign file), the mass-trend test, the isotope-line response fit (~420 13C lines) and
    the self-centre; the anchors pass 2 grows series from; and the occupants every later
    competitor / isotope test reads. Restricting them would leave a targeted file uncalibrated --
    its mass gate, trend and tiers then differ from the full run's on the very target lines --
    for a saving of seconds.
  * every proposer after the calibration that draws its peaks through the admission gate
    (`admission.admissible`: pass 2, pass 3 and its cluster resolvers, the pass-4 residual
    explainers' stage B, the pass-6 ladder, the siloxane ladder) admits only rows whose m/z lies
    in a SEARCH WINDOW (the ledger column `in_target`); pass 7 scores only the certificates with
    at least one member peak in a window (`certificate_in_windows`), certificates being found
    over the whole residual exactly as in a full run.
  * nothing else moves: the search windows of the scorer, its sigma (on a TOF another branch sets
    both from a measured error model), the height gate, the brightness path, the isotope /
    competitor / neighbour scoring (every peak stays visible), the axis and wave corrections, the
    cleanup, the tiers and the per-file evidence level all read the whole file as before.

THE SEARCH WINDOWS of a target (`search_windows`): its unit's span over the batch (`mz_lo`..
`mz_hi`, widened by TARGET_TOL_PPM: a per-file centroid of the unit), plus

  * the isotope envelope both ways: the bands k x [ISO_STEP_LO, ISO_STEP_HI] Da (k = 1..ISO_K_MAX,
    +- ISO_PAD_DA) above it (its own 13C / 15N / 34S / 37Cl / 81Br / 18O / 29Si / 30Si lines and
    the k-fold ones of a di-halogen) and below it (the target as the line of a lighter parent).
    The steps bracket every heavy-isotope shift per nominal Da (15N 0.99703 ... 2H 1.00628); the
    pad takes the ion-only [M]-. line beside an [M-H]- (+1.00783 Da) and per-file scatter;
  * the adduct / route partners the run declares: every difference between two channel offsets
    of the run (its analyte channels, the side channels it opened, the reagent-cluster orders the
    certified-neutral pass converges on: `certified_neutral.channel_offsets`), each partner with
    its own isotope envelope.

  * THE SERIES NEIGHBOURHOOD: the target's homologous neighbours -- every sum of up to
    SERIES_DEPTH (None: the run's cfg.series_max_iter, 3) signed steps of pass 2's units (CH2, H2O,
    O, CO, CO2, C2H2O; + C2H6OSi / CF2 with those families: `series_units`), each under every
    partner step, +- TARGET_TOL_PPM, without isotope bands. Pass 2 grows a series one step per
    iteration from the M0 rows it already holds, so a target it commits in iteration k stands on a
    chain of neighbours it committed in iterations < k; when those neighbours sat outside the
    windows the chain broke, and pass 3's isotope-gated organosulfur family took the line instead
    (Candidate; once with another formula). Measured on 10 real targets of an Orbitrap campaign
    batch that passes 2-7 committed in the full run: 3 differed without it (both pass-2 targets
    Assigned -> Candidate; one pass-4 deep-series target re-read), each with its full-run chain
    neighbours one unit step away committed by pass 2 there and absent targeted.

One partner step, one envelope step: a partner's partner is not searched. A target reached only
through a chain longer than the series neighbourhood, or through a family pass 3 opens on series
counts the restricted pass 2 changed, can still read differently from the full run; the
equivalence test on real picks measures how often (docs/SAMPLING.md).

THE LEDGER A TARGETED RUN RETURNS (`finalize`): every row keeps its peak; the rows the run SEARCHED
-- in a window, closed over isotope parent / child, composite host and ion-only links so no kept
row points at a cleared one -- keep their readings; every other row becomes role 'unsearched'
(ledger.ROLE_UNSEARCHED) with its reading cleared. A batch reads an unsearched row as a peak (the
pooled evidence level's isotope probes see it) and never as a reading or as an unexplained line:
a targeted file's silence about a non-target ion is no evidence against it. Every row carries
`targeted` = True (the tag); `in_target` marks the searched rows.

THE MERGE SCOPE (`merge_scope`, the column `merge_scope`). The search windows are wide
on purpose (partner steps, isotope bands both ways), so a targeted file searches -- and reads --
many lines it was not picked for. Those readings were made with a RESTRICTED search (a series
member whose anchor sat outside every window, a rival never proposed) and can differ from the full
run's: on 5 real residual picks of an Orbitrap campaign batch, 3 picks read 2 such rows differently
each (an isotope line read as an M0 Candidate; an Assigned 5a reading left unexplained; a formula
swap), and in the merge they made a phantom row, dropped a reader from a row 10 other files hold,
and put a line in the unidentified table. So a targeted file speaks for the batch only on its
TARGET UNITS: the searched rows on a target's span over the batch (widened by TARGET_TOL_PPM, never
past halfway to the neighbouring unit -- the same membership test as trace-first's residual scope,
assign_batch._residual_scope_keep), closed to a fixed point over the M0 rows of the same neutral
(its partner / adduct rows) and the row links (isotope children and parent, composite host, ion-only
acid). The batch reads a targeted file through `merge_view`: every other row becomes 'unsearched'
with no reading -- it gives no merged reading, does not count as "searched" for absence
(`scope_intervals` -> assign_batch.align's n_files_searched) and enters neither the unidentified
nor the unexplained-blocked table, nor the evidence levels, the vote-drop list or the merged gates.
The file's own ledger (per_file/<sid>_ledger.csv) keeps those rows' readings: they served the
file's calibration and per-file evidence, and say what the file read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__version__ = "0.2.0"   # THE MERGE SCOPE (merge_scope column, merge_view, scope_intervals); targets
                        #   may carry the unit limits ([lo, hi, lo_lim, hi_lim]); THE SERIES NEIGHBOURHOOD (series_units,
                        #   series_shifts, search_windows(series=, series_depth=))
                        # 0.1.0: search windows, the in_target admission column, the finalize step

#: the ledger column a targeted run stamps: True on rows in a search window (the admission seam;
#: after `finalize`, True on every searched row -- windows closed over row links); admission.py
#: owns the name (`admissible` reads it)
from peaky.assignment.admission import TARGET_COL  # noqa: E402
#: the ledger column tagging every row of a targeted run's ledger
TAGGED_COL = "targeted"
#: the ledger column a targeted run stamps on the rows that speak for the batch (module note, THE
#: MERGE SCOPE): its target units' rows closed over their partners and row links (`merge_scope`)
MERGE_COL = "merge_scope"
#: assignment columns the batch's view (`merge_view`) keeps on an out-of-scope row: they describe the
#: PEAK (its de-blended share, its synthetic sub-peak status and host), not a reading
VIEW_KEEP = frozenset({"assigned_fraction", "synthetic", "host_peak_id"})
#: columns outside ledger._ASSIGN_COLS the view also clears: why a row is unexplained (blocked.py)
VIEW_CLEAR = ("blocked_reading", "blocked_by")

#: a target span is widened by this many ppm each side: a unit's span is read over the batch time
#: series, a file's own centroid of it scatters by up to the batch's binning tolerance
#: (sampling.BATCH_TOL_PPM, the tolerance the units are cut with)
TARGET_TOL_PPM = 6.0
#: heavy-isotope envelope: k = 1..ISO_K_MAX steps of ISO_STEP_LO..ISO_STEP_HI Da (the lightest and
#: heaviest heavy-isotope shift per nominal Da: 15N-14N 0.99703, 2H-1H 1.00628; 13C 1.00336, 34S
#: 1.99580 / 2, 37Cl 1.99705 / 2, 81Br 1.99795 / 2, 18O 2.00425 / 2, 29Si 0.99957 all lie inside).
#: 4 steps: a di-bromide / di-chloride's M+4 line, a 34S + 81Br pair
ISO_K_MAX = 4
ISO_STEP_LO = 0.99703
ISO_STEP_HI = 1.00628
#: each band is padded this many Da: the ion-only [M]-. line beside an [M-H]- sits +1.00783 Da (H)
#: above it, 1.6 mDa past the 2H step; the rest is per-file centroid scatter at m/z ~600 (3 ppm)
ISO_PAD_DA = 0.002
#: partner offsets closer than this are one channel (certified_neutral.ALIAS_TOL is 1e-4)
PARTNER_ALIAS_DA = 1e-4
#: THE SERIES NEIGHBOURHOOD (module note): a target's homologous neighbours up to this many unit steps
#: (any mix of pass 2's units, both signs) are searched too; None = the run's own cfg.series_max_iter
#: (pass 2 grows a series one step per iteration, so a member it commits in iteration k stands on a chain
#: of at most k steps from a pass-1 anchor). Measured on 10 real targets of an Orbitrap campaign batch
#: committed by passes 2-7 in the full run: without it 2 of 2 pass-2 targets and 1 of 2 pass-4 targets
#: read differently (their chain ran outside the windows; pass 3 then took the line), with it 10 of 10
#: read the same; at depth 2 (series_max_iter - 1, enough for pass 2 alone) the pass-4 target fell to
#: Candidate again (pass 4 grows from a pass-2 member, one step further)
SERIES_DEPTH = None


def partner_deltas(adducts, reagent=None, *, ion_only=()) -> np.ndarray:
    """The m/z steps from one ion of a neutral to its partners under the run's channels: every
    non-zero difference between two offsets of `certified_neutral.channel_offsets(adducts,
    reagent)` (the analyte and side channels the run scores, each at the reagent-cluster orders a
    molecular reagent adds), plus the ion-only channels' offsets against each of those. Sorted,
    de-duplicated within PARTNER_ALIAS_DA; both signs (a target may be either ion)."""
    from peaky.assignment import certified_neutral as CN
    from peaky.chem import chemistry as C
    offs = [o for (_a, _n, o) in CN.channel_offsets([str(a) for a in (adducts or ())], reagent)]
    extra = [C.ADDUCT_SHIFTS[a] for a in (ion_only or ()) if a in C.ADDUCT_SHIFTS]
    allo = np.asarray(sorted(set(offs) | set(extra)), dtype=float)
    if len(allo) < 2:
        return np.zeros(0)
    d = (allo[:, None] - allo[None, :]).ravel()
    d = np.sort(d[np.abs(d) > PARTNER_ALIAS_DA])
    keep = np.r_[True, np.diff(d) > PARTNER_ALIAS_DA] if len(d) else np.zeros(0, dtype=bool)
    return d[keep]


def isotope_bands(k_max: int | None = None) -> np.ndarray:
    """(2 k_max + 1, 2) offsets [lo, hi] in Da: 0 (the line itself) and the +-k heavy-isotope
    bands (module note); k_max None = ISO_K_MAX."""
    k_max = ISO_K_MAX if k_max is None else k_max
    rows = [(0.0, 0.0)]
    for k in range(1, int(k_max) + 1):
        lo, hi = k * ISO_STEP_LO - ISO_PAD_DA, k * ISO_STEP_HI + ISO_PAD_DA
        rows += [(lo, hi), (-hi, -lo)]
    return np.asarray(sorted(rows), dtype=float)


def merge_intervals(iv) -> np.ndarray:
    """Union of [lo, hi] intervals, sorted and non-overlapping, as an (n, 2) array."""
    a = np.asarray(iv, dtype=float).reshape(-1, 2)
    a = a[np.isfinite(a).all(axis=1) & (a[:, 1] >= a[:, 0])]
    if not len(a):
        return np.zeros((0, 2))
    a = a[np.argsort(a[:, 0], kind="mergesort")]
    out = [a[0].copy()]
    for lo, hi in a[1:]:
        if lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append(np.array([lo, hi]))
    return np.asarray(out)


def _target_array(targets) -> np.ndarray:
    """The targets as an (n, 4) array [lo, hi, lo limit, hi limit] (limits -inf / +inf where none
    are given): an (n, 2) or (n, 4) array-like, a DataFrame with `mz_lo` / `mz_hi` (and optionally
    `mz_lo_lim` / `mz_hi_lim`), or plain m/z values (a span of zero width). Rows with a non-finite
    span are dropped."""
    if targets is None:
        return np.zeros((0, 4))
    if isinstance(targets, pd.DataFrame):
        if {"mz_lo", "mz_hi"} <= set(targets.columns):
            a = targets[["mz_lo", "mz_hi"]].to_numpy(dtype=float)
            if {"mz_lo_lim", "mz_hi_lim"} <= set(targets.columns):
                a = np.c_[a, targets[["mz_lo_lim", "mz_hi_lim"]].to_numpy(dtype=float)]
        else:
            a = np.c_[targets["mz"].to_numpy(dtype=float), targets["mz"].to_numpy(dtype=float)]
    else:
        a = np.asarray(targets, dtype=float)
        if a.ndim == 1:
            a = np.c_[a, a]
    if a.size == 0:
        return np.zeros((0, 4))
    a = a.reshape(len(a), -1)
    if a.shape[1] < 4:
        a = np.c_[a[:, :2], np.full(len(a), -np.inf), np.full(len(a), np.inf)]
    a = a[:, :4].copy()
    a[:, 2] = np.where(np.isnan(a[:, 2]), -np.inf, a[:, 2])
    a[:, 3] = np.where(np.isnan(a[:, 3]), np.inf, a[:, 3])
    return a[np.isfinite(a[:, :2]).all(axis=1)]


def target_spans(targets) -> np.ndarray:
    """The target spans as an (n, 2) array: `targets` is an (n, 2) / (n, 4) array-like of [lo, hi
    (, lo limit, hi limit)] m/z, a DataFrame with `mz_lo` / `mz_hi`, or plain m/z values (a span of
    zero width). The limits (where the batch's neighbouring unit begins) are `_target_array`'s."""
    return _target_array(targets)[:, :2]


def series_units(profile=None) -> tuple:
    """The homologous units pass 2 grows series by on this run (passes.directors.run_pass2):
    series_gka.ORGANIC_UNITS, plus the dimethylsiloxane rung when the profile opens the siloxane / PDMS
    families and CF2 when it opens the fluorinated one. Keep in step with run_pass2."""
    from peaky.assignment import series_gka as G
    units = tuple(G.ORGANIC_UNITS)
    fam = set(getattr(profile, "pass3_families", None) or ())
    if {"siloxane", "pdms"} & fam:
        units = units + ("C2H6OSi",)
    if "fluorinated" in fam:
        units = units + ("CF2",)
    return units


def series_shifts(units=(), depth: int = 0) -> np.ndarray:
    """Every non-zero sum of 1..`depth` signed steps of `units` (formula strings, series_gka.unit_mass),
    sorted, de-duplicated within PARTNER_ALIAS_DA: the neutral-mass offsets of a target's homologous
    neighbours (module note, THE SERIES NEIGHBOURHOOD)."""
    from peaky.assignment import series_gka as G
    if not units or not depth or int(depth) < 1:
        return np.zeros(0)
    steps = sorted({m for u in units for m in (G.unit_mass(u), -G.unit_mass(u))})
    level = {0.0}
    allv: set = set()
    for _ in range(int(depth)):
        level = {round(a + b, 6) for a in level for b in steps}
        allv |= level
    v = np.asarray(sorted(x for x in allv if abs(x) > PARTNER_ALIAS_DA), dtype=float)
    keep = np.r_[True, np.diff(v) > PARTNER_ALIAS_DA] if len(v) else np.zeros(0, dtype=bool)
    return v[keep]


def search_windows(targets, *, adducts, reagent=None, ion_only=(), tol_ppm: float | None = None,
                   k_max: int | None = None, series=(), series_depth: int = 0) -> np.ndarray:
    """The m/z intervals a targeted run searches (module note, THE SEARCH WINDOWS): every target
    span widened by `tol_ppm`, shifted by each partner step (`partner_deltas`; 0 = itself), each of
    those with its isotope bands (`isotope_bands`); plus THE SERIES NEIGHBOURHOOD: the span widened
    by `tol_ppm`, shifted by every homologous offset of `series` units up to `series_depth` steps
    (`series_shifts`) and by each partner step on top (no isotope bands: a chain member is needed as a
    commit, its own lines are scored over the whole file anyway). Merged, sorted, (n, 2). `tol_ppm` /
    `k_max` None = TARGET_TOL_PPM / ISO_K_MAX (read at call time)."""
    tol_ppm = TARGET_TOL_PPM if tol_ppm is None else tol_ppm
    spans = target_spans(targets)
    if not len(spans):
        return np.zeros((0, 2))
    lo = spans[:, 0] * (1.0 - float(tol_ppm) * 1e-6)
    hi = spans[:, 1] * (1.0 + float(tol_ppm) * 1e-6)
    shifts = np.r_[0.0, partner_deltas(adducts, reagent, ion_only=ion_only)]
    bands = isotope_bands(k_max)
    # every (span, partner shift, isotope band) -> [lo + shift + b_lo, hi + shift + b_hi]
    s = shifts[:, None] + bands[None, :, 0]
    t = shifts[:, None] + bands[None, :, 1]
    out_lo = (lo[:, None, None] + s[None]).ravel()
    out_hi = (hi[:, None, None] + t[None]).ravel()
    ser = series_shifts(series, series_depth)
    if len(ser):
        # every (span, series offset, partner shift) -> [lo + o + p, hi + o + p]
        sp = (ser[:, None] + shifts[None, :]).ravel()
        out_lo = np.r_[out_lo, (lo[:, None] + sp[None]).ravel()]
        out_hi = np.r_[out_hi, (hi[:, None] + sp[None]).ravel()]
    keep = out_hi > 0
    return merge_intervals(np.c_[out_lo[keep], out_hi[keep]])


def in_windows(mz, windows) -> np.ndarray:
    """Boolean per m/z: inside one of `windows` (sorted, non-overlapping: `merge_intervals`)."""
    m = np.asarray(mz, dtype=float)
    w = np.asarray(windows, dtype=float).reshape(-1, 2)
    if not len(w) or not m.size:
        return np.zeros(m.shape, dtype=bool)
    j = np.searchsorted(w[:, 0], m, side="right") - 1
    ok = (j >= 0) & np.isfinite(m)
    jj = np.clip(j, 0, len(w) - 1)
    return ok & (m <= w[jj, 1])


def stamp(ledger: pd.DataFrame, windows) -> dict:
    """Stamp the admission column `in_target` on `ledger` (in place) from the search `windows`;
    returns {n_windows, n_peaks, n_in_target}."""
    m = in_windows(pd.to_numeric(ledger["mz"], errors="coerce").to_numpy(dtype=float), windows)
    ledger[TARGET_COL] = m
    return {"n_windows": int(len(np.asarray(windows).reshape(-1, 2))), "n_peaks": int(len(ledger)),
            "n_in_target": int(m.sum())}


def target_mask(ledger: pd.DataFrame) -> np.ndarray | None:
    """The `in_target` admission column as a boolean array, None when the ledger carries none (a
    full run: nothing restricts)."""
    if TARGET_COL not in ledger.columns:
        return None
    return ledger[TARGET_COL].fillna(False).astype(bool).to_numpy()


def certificate_in_windows(cert, target_ids: set) -> bool:
    """Whether a pass-7 certificate has at least one member peak among `target_ids` (the peak ids
    of the rows in a search window)."""
    return any(str(h.peak_id) in target_ids for h in getattr(cert, "hits", ()) or ())


def _closed(ledger: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    """`keep` closed over the row links (isotope parent <-> child, composite host <-> sub-peak,
    ion-only row -> its acid): a kept row's linked rows are kept too, to a fixed point."""
    keep = np.asarray(keep, dtype=bool).copy()
    pid = ledger["peak_id"].astype(str).to_numpy()
    links = [c for c in ("parent_peak_id", "host_peak_id", "ion_only_of") if c in ledger.columns]
    if not links:
        return keep
    ref = {c: ledger[c].astype(object).where(ledger[c].notna(), None).to_numpy() for c in links}
    while True:
        kept_ids = set(pid[keep])
        add = np.zeros(len(keep), dtype=bool)
        for c in links:
            r = ref[c]
            has = np.asarray([x is not None for x in r], dtype=bool)
            # a kept row's referent ...
            want = {str(x) for x, k in zip(r, keep) if k and x is not None}
            add |= np.isin(pid, list(want)) & ~keep
            # ... and every row referring to a kept row
            add |= has & ~keep & np.asarray([x is not None and str(x) in kept_ids for x in r], dtype=bool)
        if not add.any():
            return keep
        keep |= add


def merge_scope(ledger: pd.DataFrame, targets, *, tol_ppm: float | None = None) -> np.ndarray:
    """The rows of a targeted run's ledger that speak for the BATCH (module note, THE MERGE SCOPE):
    the searched rows on a target unit (m/z inside its span over the batch, widened by `tol_ppm`
    (None = TARGET_TOL_PPM) but never past halfway to the batch's neighbouring unit:
    sampling.in_unit_spans with the targets' limits), closed to a fixed point over (a) the M0 rows
    of the same neutral (its partner / adduct rows) and (b) the row links (`_closed`: isotope parent
    <-> child, composite host <-> sub-peak, ion-only row -> its acid). Only searched rows (the
    `in_target` column after `finalize`, every row when the ledger has none) are ever in scope."""
    from peaky.batch import sampling as SS
    tol_ppm = TARGET_TOL_PPM if tol_ppm is None else float(tol_ppm)
    n = len(ledger)
    t = _target_array(targets)
    srch = target_mask(ledger)
    srch = np.ones(n, dtype=bool) if srch is None else srch
    if not len(t) or not n:
        return np.zeros(n, dtype=bool)
    mz = pd.to_numeric(ledger["mz"], errors="coerce").to_numpy(dtype=float)
    keep = SS.in_unit_spans(mz, t[:, 0], t[:, 1], tol_ppm=tol_ppm, lo_lim=t[:, 2], hi_lim=t[:, 3]) & srch
    role = ledger["role"].astype(str).to_numpy() if "role" in ledger.columns else np.full(n, "")
    nf = (ledger["neutral_formula"].astype(object).where(ledger["neutral_formula"].notna(), None).to_numpy()
          if "neutral_formula" in ledger.columns else np.full(n, None, dtype=object))
    is_m0 = (role == "M0") & np.asarray([x is not None and str(x) != "" for x in nf], dtype=bool)
    while True:
        neut = {str(x) for x, k, m in zip(nf, keep, is_m0) if k and m}
        add = is_m0 & srch & ~keep & np.asarray([x is not None and str(x) in neut for x in nf], dtype=bool)
        nxt = _closed(ledger, keep | add) & srch
        if (nxt == keep).all():
            return keep
        keep = nxt


def scope_intervals(ledger: pd.DataFrame, *, tol_ppm: float | None = None, fallback=None):
    """What a targeted file SEARCHED for the batch's absence counts (assign_batch.align's
    `searched`): [lo, hi] m/z intervals, `tol_ppm` (None = TARGET_TOL_PPM) around each row of its
    merge scope (MERGE_COL), merged; None for a ledger without the column (a full run: it searched
    everything) -- or `fallback` (a targeted run's search windows, for a ledger finalized without
    its targets). A targeted file with an empty scope searched nothing: an empty list."""
    if MERGE_COL not in ledger.columns:
        return fallback
    tol_ppm = TARGET_TOL_PPM if tol_ppm is None else float(tol_ppm)
    sc = ledger[MERGE_COL].map(_truthy).to_numpy(dtype=bool)
    mz = pd.to_numeric(ledger["mz"], errors="coerce").to_numpy(dtype=float)[sc]
    mz = mz[np.isfinite(mz)]
    if not len(mz):
        return []
    return merge_intervals(np.c_[mz * (1 - tol_ppm * 1e-6), mz * (1 + tol_ppm * 1e-6)]).tolist()


def _truthy(v) -> bool:
    from peaky.assignment import ledger as L
    return L._truthy(v)


def _clear_rows(ledger: pd.DataFrame, idx, protect) -> None:
    """Reset every column of rows `idx` but `protect` (and role) to its ledger default -- an
    assignment column (ledger._ASSIGN_COLS) to that default, any other to NA -- in place."""
    from peaky.assignment import ledger as L
    for c in list(ledger.columns):
        if c in protect or c == "role":
            continue
        dflt = L._ASSIGN_COLS.get(c, pd.NA)
        col = ledger[c]
        if isinstance(dflt, (bool, np.bool_)):
            if col.dtype != bool:
                ledger[c] = col.astype(object)
            ledger.loc[idx, c] = bool(dflt)
        elif dflt is pd.NA or dflt is None or (isinstance(dflt, float) and np.isnan(dflt)):
            if pd.api.types.is_float_dtype(col):
                ledger.loc[idx, c] = np.nan
            else:
                if not pd.api.types.is_object_dtype(col):
                    ledger[c] = col.astype(object)
                ledger.loc[idx, c] = pd.NA
        else:                                   # a numeric default (assigned_fraction 1.0 ...)
            if pd.api.types.is_integer_dtype(col) or col.dtype == bool:
                ledger[c] = col.astype(float)
            ledger.loc[idx, c] = dflt


def merge_view(ledger: pd.DataFrame) -> pd.DataFrame:
    """The ledger as the BATCH reads it (module note, THE MERGE SCOPE): a full run's ledger itself
    (the same object, untouched); a targeted run's a COPY in which every row outside its merge
    scope (MERGE_COL) is role 'unsearched' with its reading cleared (the assignment columns, the
    assignability flags and the blocked-reading record; the peak, its admission and its tags stay).
    The file's own ledger (per_file/<sid>_ledger.csv) keeps those rows' readings: they served its
    calibration and its per-file evidence, and are not the batch's."""
    if ledger is None or MERGE_COL not in ledger.columns or "role" not in ledger.columns:
        return ledger
    from peaky.assignment import ledger as L
    sc = ledger[MERGE_COL].map(_truthy).to_numpy(dtype=bool)
    off = ~sc & (ledger["role"].astype(str).to_numpy() != L.ROLE_UNSEARCHED)
    if not off.any():
        return ledger
    v = ledger.copy()
    reading = (set(L._ASSIGN_COLS) - VIEW_KEEP) | set(L.ASSIGNABILITY_FLAGS) | {L.LEAD_BY} | set(VIEW_CLEAR)
    _clear_rows(v, v.index[off], protect=set(v.columns) - reading)
    v.loc[v.index[off], "role"] = L.ROLE_UNSEARCHED
    return v


def finalize(ledger: pd.DataFrame, *, peak_cols=(), targets=None) -> dict:
    """Close the targeted run's ledger (module note, THE LEDGER A TARGETED RUN RETURNS), in place:
    `in_target` becomes the SEARCHED set (the window rows closed over row links), every other row
    is role 'unsearched' with every column but its peak columns (`peak_cols`: the fetched peak
    table's, plus the admission and target columns) reset -- an assignment column to its ledger
    default, any other to NA. `targeted` = True on every row. With `targets` (the run's target spans,
    optionally with their unit limits) it also stamps MERGE_COL (`merge_scope`: what the batch may read).
    Returns {n_searched, n_unsearched[, n_merge_scope]}."""
    from peaky.assignment import admission as ADM
    from peaky.assignment import ledger as L
    m = target_mask(ledger)
    if m is None:
        m = np.zeros(len(ledger), dtype=bool)
    keep = _closed(ledger, m)
    ledger[TARGET_COL] = keep
    ledger[TAGGED_COL] = True
    off = ~keep
    if off.any():
        protect = set(peak_cols) | {"peak_id", "mz", "height", "area", "signal_to_noise", "synthetic",
                                    "assigned_fraction", "occurrence", "admitted_by", ADM.BRIGHTNESS_COL,
                                    TARGET_COL, TAGGED_COL, MERGE_COL}
        idx = ledger.index[off]
        _clear_rows(ledger, idx, protect)
        ledger.loc[idx, "role"] = L.ROLE_UNSEARCHED
    out = {"n_searched": int(keep.sum()), "n_unsearched": int(off.sum())}
    if targets is not None:
        sc = merge_scope(ledger, targets)
        ledger[MERGE_COL] = sc
        out["n_merge_scope"] = int(sc.sum())
    return out

