"""Non-analyte batch steps (orchestration): the merged-ledger rules after the residual stage, the
non-analyte labels on the final stamp, and their tables.

Two entry points, both called by assign_batch; a failure in either never fails a batch (the
caller logs it and the run continues without that step):

* `after_merge` -- at '# ---- write the run', once, after the residual stage's merge. On an
  Orbitrap-class batch it switches the off-track stamp guard on and re-stamps once (the
  stamp residual selection read is untouched), then runs the merged-ledger rules: the isotope-line withdrawal removes
  a reading that is another trace's isotope line (batch/isotrace.py), the plume-solvent rule adds a Candidate row
  for an unknown plume-solvent cluster and writes the association evidence of an existing row
  on such a line into the column `solvent_evidence` (batch/solvent_trace.py), the 15N pool adds Candidate
  15N-pool rows on a 15N-nitrate profile (batch/pool15n.py). Withdrawals go to the merge's drop
  log; the batch is re-stamped when a row left or arrived. Existing rows keep their tier.
* `finish` -- after the unidentified-lines table, on the final stamp: labels UNKNOWN peaks (and
  'artifact' stamps on reagent library lines) in new origin* columns -- reagent ions, their
  isotope lines and 14N twins, the withdrawn readings' peaks, line-shape satellites, FT side
  bands, one-sided side bands and harmonics, isotope lines of a trace (X3) -- then
  writes the budget tables and the neighbour fields (X4) on the labelled stamp. It never writes role,
  ion_formula or tier.

Gates. Most rules are gated on their OWN decoys (relation-clean positions): a rule is on in a batch
when the 95 % upper bound on its false share is at most 5 % (nonanalyte.gate_record; per parent for
the side-band-like rules, nonanalyte.gate_per_parent; per class for X3). Two rules are not: the
line-shape rule bounds its false labels from the unconfirmed candidates of each parent's own
window (nonanalyte.lineshape_gate), and the solvent association
creates rows only under its decoy-SOLVENT null and otherwise writes evidence. The withdrawn
readings' peaks take no second gate (the withdrawal's own holds). The ratio test (batch/ratiotest.py)
is a secondary check inside the side-band, isotope-line, plume-solvent and X3 rules; its global calibration gate (13C pairs FAIL <= 5 %,
decoys PASS <= 1 %) is not met on most batches and is not a precondition.

Tables (tables/):
  budget_ts.csv            one row per stamped-peak class (budget_ts.table), origin-aware
  unassigned_traces.csv    persistent unknown traces joined at half a FWHM (budget_ts.persistent_unknowns)
  ratio_calibration.csv    the batch's 13C/12C pairs through the ratio test (with their heights)
  r3_record.json           the noise curve, tolerances and counts of the above
  nonanalyte_ions.csv      every library / isotope / twin / line-shape / side-band / harmonic line tested, with status
  nonanalyte_record.json   the labelling's per-rule gate records and the impurity f
  stamp_offtrack.csv       rows whose anchor or winning track sits away from theory, or with no eligible track
  r3_withdrawals.csv       isotope-line withdrawal candidates and actions (withdraw / note / kept), the read range at the
                           line's height, and for a withdrawn row its M0 / iso_child peak counts
  r3_withdrawn_peaks.csv   the withdrawn readings' own M0 peaks (sample, m/z) on the stamp the
                           withdrawal was decided on: `finish` labels exactly these
  r3_trace_isotope_lines.csv  X3 evidence records (contract 1 columns) of the lines labelled as a trace's
                           isotope line
  trace_neighbours.csv     X4 record fields of every considered unknown trace: position crowded by
                           (a shift study's definition) and mass disturbed by a neighbour (its shift table)
  r3_solvent_clusters.csv  plume-solvent rule: every parent + solvent line tested, its evidence record, tier_if_followed
  pool15n.csv              15N-pool candidates (15N-nitrate profiles)
  r3_after_merge.json      the merged-ledger rules' gate records (and the guard state)
  unassigned_record.csv    one row per considered trace with no ledger reading: what was tested, what
                           failed (batch/unassigned_record.py; off with PEAKY_UNASSIGNED_RECORD=0)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from peaky.batch import budget_ts as BT
from peaky.batch import colcodes as CC
from peaky.batch import nonanalyte as NA
from peaky.batch import ratiotest as RT

__version__ = "0.1.4"  # whole-column text reads as shared objects; freed memory handed back between the steps; 0.1.3: after_merge holds at most the stamp it replaces while it re-stamps


def _release() -> None:
    """Freed memory back to the system between the steps (assign_batch._release_heap; changes no
    object): each step's working arrays are gone by then, and a heap that keeps them raises the
    next step's peak."""
    from peaky.batch.assign_batch import _release_heap
    _release_heap()


def _resolution(rp):
    if rp is None:
        return None
    try:
        from peaky.chem.resolution import Resolution
        return rp if hasattr(rp, "coef") else Resolution.coerce(rp)
    except Exception:  # noqa: BLE001 -- no width model: the ppm fallback
        return None


def measure(ts: pd.DataFrame, resolution=None) -> dict:
    """{budget, traces, calibration, record} from a stamped batch series."""
    res = _resolution(resolution)
    spec, hours = RT.spectrum_index(ts)
    n_spec = len(hours)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    edge = RT.edges(spec, h, n_spec)
    budget = BT.table(ts)
    trc = BT.persistent_unknowns(ts, spec, hours, resolution=res)
    trc = pd.DataFrame(trc.to_dict("list"), columns=list(trc.columns))   # drop the matrix attr
    sn = (pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(dtype=float)
          if "signal_to_noise" in ts.columns else None)
    pairs = RT.c13_pairs(ts, spec, resolution=res)
    curve = RT.noise_curve(pairs, height_sn=(h, sn) if sn is not None else None)
    role = CC.object_array(ts["role"])
    ion = CC.object_array(ts["ion_formula"])
    cm = RT.common_mode(spec, h, np.where(role == "M0", ion, None), n_spec)
    cal = RT.c13_statistics(ts, spec, hours, curve, edge, pairs=pairs, common=cm)
    tol = RT.calibrate(cal.to_dict("records")) if len(cal) else RT.Tolerance()
    if len(cal):
        cal["verdict"] = [RT.verdict(r, tol) for r in cal.to_dict("records")]
    v = cal["verdict"].value_counts().to_dict() if len(cal) else {}
    un = budget.set_index("class")
    record = {
        "noise": curve.record(), "tolerance": tol.record(),
        "c13_pairs": {"n": int(len(cal)), "PASS": int(v.get(RT.PASS, 0)), "FAIL": int(v.get(RT.FAIL, 0)),
                      "untestable": int(v.get(RT.UNTESTABLE, 0))},
        "unassigned_peak_share": float(un.peak_share.get("unassigned", 0.0)),
        "unassigned_signal_share": float(un.signal_share.get("unassigned", 0.0)),
        "n_persistent_unknowns": int(len(trc)), "n_spectra": int(n_spec),
        "gate": ("global ratio-test calibration gate (13C FAIL <= 5 %, decoy PASS <= 1 %) not a precondition; "
                 "the test is a secondary check inside the side-band, isotope-line, plume-solvent and X3 rules; "
                 "each rule carries its own gate "
                 "(see nonanalyte_record.json and r3_after_merge.json)"),
    }
    return {"budget": budget, "traces": trc, "calibration": cal, "record": record}


def write_tables(tab_dir: str, ts: pd.DataFrame | None, resolution=None, *, log=print,
                 orbitrap: bool | None = None) -> dict:
    """Write the budget tables into `tab_dir` (and, X4, tables/trace_neighbours.csv); returns the
    record (empty without a stamp)."""
    if ts is None or not len(ts):
        return {"ran": False}
    m = measure(ts, resolution)
    m["budget"].to_csv(os.path.join(tab_dir, "budget_ts.csv"), index=False)
    m["traces"].to_csv(os.path.join(tab_dir, "unassigned_traces.csv"), index=False)
    m["calibration"].to_csv(os.path.join(tab_dir, "ratio_calibration.csv"), index=False)
    r = m["record"]
    res = _resolution(resolution)
    if orbitrap is None:
        orbitrap = res is not None and res.r_at(200.0) >= 50000
    spec, hours = RT.spectrum_index(ts)
    nb, nrec = BT.neighbours(ts, spec, len(hours), resolution=res, orbitrap=bool(orbitrap))
    nb.to_csv(os.path.join(tab_dir, "trace_neighbours.csv"), index=False)
    r["neighbours"] = nrec
    import json
    with open(os.path.join(tab_dir, "r3_record.json"), "w") as fh:
        json.dump(r, fh, indent=1)
    log(f"[r3] stamped-series budget: unassigned {r['unassigned_peak_share']:.1%} of peaks, "
        f"{r['unassigned_signal_share']:.1%} of signal; {r['n_persistent_unknowns']} persistent unknown "
        f"trace(s); noise curve {r['noise']['source']} (a={r['noise']['a']}, b={r['noise']['b']}) "
        f"-> tables/budget_ts.csv, unassigned_traces.csv, ratio_calibration.csv")
    return dict(r, ran=True)


def ratio_model(ts: pd.DataFrame, resolution=None):
    """(noise curve, tolerance) of the batch's ratio test, from its own 13C/12C pairs."""
    res = _resolution(resolution)
    spec, hours = RT.spectrum_index(ts)
    n_spec = len(hours)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    sn = (pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(dtype=float)
          if "signal_to_noise" in ts.columns else None)
    pairs = RT.c13_pairs(ts, spec, resolution=res)
    curve = RT.noise_curve(pairs, height_sn=(h, sn) if sn is not None else None)
    role = CC.object_array(ts["role"])
    ion = CC.object_array(ts["ion_formula"])
    cm = RT.common_mode(spec, h, np.where(role == "M0", ion, None), n_spec)
    cal = RT.c13_statistics(ts, spec, hours, curve, RT.edges(spec, h, n_spec), pairs=pairs, common=cm)
    tol = RT.calibrate(cal.to_dict("records")) if len(cal) else RT.Tolerance()
    return curve, tol


def withdrawn_readings(tab_dir: str) -> pd.DataFrame | None:
    """The readings `after_merge` withdrew in THIS run (tables/r3_withdrawals.csv, action
    'withdraw'), for `finish` to label their peaks as isotope lines. `after_merge` rewrites the
    table on every run in which the rule runs and removes it otherwise."""
    f = os.path.join(tab_dir, "r3_withdrawals.csv")
    if not os.path.exists(f):
        return None
    try:
        t = pd.read_csv(f)
    except Exception:  # noqa: BLE001 -- an empty table
        return None
    if not len(t) or "action" not in t.columns:
        return None
    w = t[t["action"] == "withdraw"].drop_duplicates(["neutral_formula", "adduct"])
    return w if len(w) else None


WITHDRAWN_PEAK_COLS = ["sample_item_id", "mz", "neutral_formula", "adduct"]


def withdrawn_peaks(tab_dir: str) -> pd.DataFrame | None:
    """The withdrawn readings' own M0 peaks (tables/r3_withdrawn_peaks.csv, written by
    `after_merge` in THIS run, removed otherwise)."""
    f = os.path.join(tab_dir, "r3_withdrawn_peaks.csv")
    if not os.path.exists(f):
        return None
    try:
        t = pd.read_csv(f, dtype={"sample_item_id": str})
    except Exception:  # noqa: BLE001 -- an empty table
        return None
    return t if len(t) and set(WITHDRAWN_PEAK_COLS) <= set(t.columns) else None


def finish(tab_dir: str, ts: pd.DataFrame | None, resolution=None, profile: str | None = None, *,
           sigma_ppm=None, log=print, orbitrap: bool | None = None) -> pd.DataFrame | None:
    """The end-of-run non-analyte step: label the unknown peaks of the final stamp
    (batch/nonanalyte.py: new `origin*` columns only), write tables/nonanalyte_ions.csv, its
    record and X3's evidence records (tables/r3_trace_isotope_lines.csv), then the budget tables and
    the X4 neighbour fields on the labelled stamp. Returns the stamp to write."""
    if ts is None or not len(ts):
        return ts
    res = _resolution(resolution)
    spec, hours = RT.spectrum_index(ts)
    curve, tol = ratio_model(ts, res)
    _release()
    out, tab, rec = NA.label(ts, str(profile or ""), spec, len(hours), resolution=res, hours=hours,
                             sigma_ppm=sigma_ppm, curve=curve, tol=tol, orbitrap=orbitrap,
                             withdrawn=withdrawn_readings(tab_dir), withdrawn_peaks=withdrawn_peaks(tab_dir))
    tab.to_csv(os.path.join(tab_dir, "nonanalyte_ions.csv"), index=False)
    x3 = rec.pop("_trace_isotope_lines", None)
    _x3f = os.path.join(tab_dir, "r3_trace_isotope_lines.csv")
    if x3 is not None:
        x3.to_csv(_x3f, index=False)
    elif os.path.exists(_x3f):
        os.remove(_x3f)                  # the rule did not run here: no stale records
    import json
    with open(os.path.join(tab_dir, "nonanalyte_record.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    n = {k: v.get("peaks_labelled", 0) for k, v in rec.get("rules", {}).items()}
    log(f"[r3] non-analyte lines labelled (unknown peaks only, origin columns): {n} "
        f"-> tables/nonanalyte_ions.csv")
    _release()
    write_tables(tab_dir, out, res, log=log, orbitrap=orbitrap)
    _release()
    if os.environ.get("PEAKY_UNASSIGNED_RECORD", "1") != "0":    # read-only, adds one table
        try:
            from peaky.batch import unassigned_record as UR
            UR.write(tab_dir, out, res, orbitrap=orbitrap, sigma_ppm=sigma_ppm, log=log)
        except Exception as e:  # noqa: BLE001 -- a diagnostic table never fails a finished batch
            log(f"[r3] WARNING tables/unassigned_record.csv not written: {type(e).__name__}: {e}")
            try:
                UR.write_failure(tab_dir, e)     # batch_summary reads it (unassigned_record.status)
            except Exception:  # noqa: BLE001
                pass
    return out


def wp5_profile(adducts) -> bool:
    """The 15N pool runs on a 15N-NITRATE profile only: an adduct carrying the labelled
    nitrate ('^NO3'). A 15N-ammonium source ('[M+^NH4]+') has no H15NO3 pool."""
    return any("^NO3" in str(a) for a in (adducts or []))


def after_merge(res_m: dict, stamp_series, tab_dir: str, *, profile: str | None = None, resolution=None,
                sigma_ppm=None, orbitrap: bool = False, labelled: bool = False, log=print) -> dict:
    """The batch-level non-analyte step on the merged ledger, run once AFTER the residual stage
    (assign_batch `# ---- write the run`): the isotope-line withdrawal removes merged readings that are another
    line's isotope line (batch/isotrace.py; Orbitrap class only; withdrawn only on a PASS
    and only in a batch whose rule-level decoy rate holds). Every withdrawal is recorded in
    the merge's drop log (reason 'isotope line of another trace') and in
    tables/r3_withdrawals.csv with its fit; the batch is re-stamped when a row left. Returns
    res_m (updated in place). The plume-solvent rule then adds a Candidate row for an unknown trace that is a
    committed parent's plume-solvent cluster (batch/solvent_trace.py; tables/
    r3_solvent_clusters.csv), and on a 15N-NITRATE profile (`labelled`: '^NO3' adducts; not a
    15N-ammonium source) a Candidate 15N-pool row for an
    unknown 15N analogue of a committed N-species (batch/pool15n.py; tables/pool15n.csv).
    Existing rows keep their tier."""
    from peaky.batch import isotrace as IT
    merged = res_m.get("merged")
    rec: dict = {"ran": False}
    if orbitrap and merged is not None and res_m.get("ts_annot") is not None and res_m.get("stamp_inputs"):
        # the off-track guard starts here: re-stamp once from the merge as the residual
        # stage left it, so nothing residual selection read has changed
        # the stamp it replaces stays in res_m until the new one is built: a re-stamp that raises leaves
        # the run (which catches a failed non-analyte step) the stamp it had; this stage is not the run's peak
        _aux, _tracks, _rw = res_m["stamp_inputs"]
        res_m.update(stamp_series(merged, _aux, res_m["stamp_tol"], _tracks))
        rec["offtrack_state"] = res_m.get("offtrack_state")
    ts = res_m.get("ts_annot")
    if sigma_ppm is not None and not np.isfinite(float(sigma_ppm)):
        sigma_ppm = None        # no measured scatter: the position tests have no window
    if merged is None or ts is None or not len(ts) or not orbitrap or sigma_ppm is None:
        for _f in ("r3_withdrawals.csv", "r3_withdrawn_peaks.csv"):
            _stale = os.path.join(tab_dir, _f)
            if os.path.exists(_stale):
                os.remove(_stale)        # no withdrawal in this run: `finish` must not read an old table
        res_m["r3_after_merge"] = rec
        return res_m
    res = _resolution(resolution)
    spec, hours = RT.spectrum_index(ts)
    curve, tol = ratio_model(ts, res)
    h = pd.to_numeric(ts["height"], errors="coerce").to_numpy(dtype=float)
    cm = RT.common_mode(spec, h, np.where(CC.object_array(ts["role"]) == "M0",
                                          CC.object_array(ts["ion_formula"]), None), len(hours))
    tab, rec4 = IT.measure(merged, ts, spec, hours, curve, tol, sigma_ppm=float(sigma_ppm), common=cm)
    tab.to_csv(os.path.join(tab_dir, "r3_withdrawals.csv"), index=False)
    kept, w = IT.withdraw(merged, tab)
    _release()
    rec.update({"ran": True, "isotope_line_withdrawal": dict(rec4, withdrawn=int(len(w)))})
    # the withdrawn readings' own peaks on THIS stamp (the one the withdrawal was decided on): `finish`
    # labels exactly these as the parent's isotope line, wherever the re-stamp leaves them unexplained
    wkeys = set(zip(w.neutral_formula, w.adduct)) if len(w) else set()
    _role = CC.object_array(ts["role"])
    _wid = np.full(len(ts), -1, dtype=np.int64)          # index of the withdrawn key per stamp row, -1 none
    if wkeys:
        _nf = CC.object_array(ts["neutral_formula"])
        _ad = CC.object_array(ts["adduct"])
        _sub = np.flatnonzero(pd.Series(_nf).isin({a for a, _b in wkeys}).to_numpy())
        _kl = sorted(wkeys)
        for j, kk in enumerate(_kl):
            _wid[_sub[(_nf[_sub] == kk[0]) & (_ad[_sub] == kk[1])]] = j
        _nf = _ad = _sub = None          # read here only: not held through the rules and the re-stamp
    _inw = _wid >= 0
    wp = ts.loc[_inw & (_role == "M0"), WITHDRAWN_PEAK_COLS] if ("sample_item_id" in ts.columns and wkeys) else None
    _wpf = os.path.join(tab_dir, "r3_withdrawn_peaks.csv")
    if wp is not None and len(wp):
        wp.to_csv(_wpf, index=False)
    elif os.path.exists(_wpf):
        os.remove(_wpf)
    _iso_before = _inw & (_role == "iso_child")
    if len(w):
        dl = res_m.get("drop_log")
        if dl is not None:
            dl.note(merged, kept, "isotope line of another trace")
    # plume-solvent clusters on unknown traces (new Candidate rows, no level)
    from peaky.batch import solvent_trace as SV
    stab, rec6 = SV.measure(kept, ts, spec, hours, curve, tol, sigma_ppm=float(sigma_ppm))
    stab.to_csv(os.path.join(tab_dir, "r3_solvent_clusters.csv"), index=False)
    _release()
    n_before = len(kept)
    kept = SV.new_rows(kept, stab)
    n_added6 = int(len(kept) - n_before)
    # the association evidence on EXISTING rows: a new column only, reading and tier untouched
    kept, n_ev = SV.annotate(kept, stab)
    rec["solvent_clusters"] = dict(rec6, added=n_added6, evidence_on_existing_rows=n_ev)
    # the 15N pool on a labelled profile (new Candidate rows, no level)
    if labelled:
        from peaky.batch import pool15n as PL
        ptab, rec5 = PL.measure(kept, ts, spec, hours, curve, sigma_ppm=float(sigma_ppm),
                                edge=RT.edges(spec, h, len(hours)), profile=profile)
        ptab.to_csv(os.path.join(tab_dir, "pool15n.csv"), index=False)
        n_mid = len(kept)
        kept = PL.new_rows(kept, ptab)
        rec["pool15n"] = dict(rec5, added=int(len(kept) - n_mid))
    # the rules' local reference is dropped before the re-stamp below (its length is all that is read after;
    # res_m keeps the stamp until the new one is in place, as above)
    n_ts = len(ts)
    ts = None
    restamped = False
    if n_ev:
        res_m["merged"] = kept           # the evidence column travels with the ledger (no re-stamp needed)
    if len(w) or rec["solvent_clusters"]["added"] or rec.get("pool15n", {}).get("added"):
        restamped = True
        res_m["merged"] = kept
        if res_m.get("stamp_inputs"):
            _aux, _tracks, _rw = res_m["stamp_inputs"]
            res_m.update(stamp_series(kept, _aux, res_m["stamp_tol"], _tracks))
    if len(w):
        # per withdrawn row: its M0 and iso_child peaks before, and how many of those iso_child peaks the
        # re-stamp leaves with no stamp (lines predicted from the withdrawn formula alone: recorded, not labelled)
        ts2 = res_m.get("ts_annot")
        same = ts2 is not None and len(ts2) == n_ts
        r2 = CC.object_array(ts2["role"]) if same else None
        cnt = {}
        for j, k in enumerate(_kl):
            mk = _wid == j
            iso = mk & _iso_before
            cnt[k] = (int((mk & (_role == "M0")).sum()), int(iso.sum()),
                      int(pd.isna(r2[iso]).sum()) if same else -1)
        acts = tab["action"] == "withdraw"
        for col, j in (("peaks_m0", 0), ("peaks_iso_child", 1), ("iso_child_unstamped_after", 2)):
            tab[col] = np.nan
            tab.loc[acts, col] = [cnt.get((a, b), (np.nan,) * 3)[j]
                                  for a, b in zip(tab.loc[acts, "neutral_formula"], tab.loc[acts, "adduct"])]
        tab.to_csv(os.path.join(tab_dir, "r3_withdrawals.csv"), index=False)
    def _g(name, r):
        return (f"{name}: {r.get('true', 0)} true, decoy {r.get('decoy_mean', 0):.2f}/offset over "
                f"{r.get('n_offsets', 0)}{' -- OFF in this batch' if r.get('off') else ''}")
    log("[r3] merged-ledger rules: " + "; ".join(
        [_g("isotope-line withdrawal", rec4) + f" ({len(w)} withdrawn)",
         _g("solvent clusters", rec6) + f" ({rec['solvent_clusters']['added']} added)"]
        + ([_g("15N pool", rec["pool15n"]) + f" ({rec['pool15n']['added']} added)"] if "pool15n" in rec else []))
        + " -> tables/r3_after_merge.json, r3_withdrawals.csv, r3_solvent_clusters.csv, pool15n.csv"
        + (" (batch re-stamped)" if restamped else ""))
    import json
    with open(os.path.join(tab_dir, "r3_after_merge.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    res_m["r3_after_merge"] = rec
    return res_m
