"""The tier calibration as a FILE: a core pooled over finished runs, read by a batch.

A batch whose files cannot calibrate the tier engine on their own cores
(`tiers.CAL_MIN_N`) and whose own pooled core (assignment/calpool.py) falls
short as well -- a small scan window whose 13C lines sit under the noise edge --
levels nothing. The runs of the same mode over a campaign hold together what no
batch holds alone. Pooling them inside a batch would make the batch depend on
other batches; a batch stays reproducible from its own inputs when the pooled
calibration is an explicit, hashed INPUT instead:

  * ``peaky calibration pool <run dirs...> --out cal.json`` (`pool_runs`):
    the per-file ledgers of finished run dirs of one reagent and polarity, the
    batch pool's core rules (`calpool.core_rows` / `calpool.pool_core`: distinct
    ions isotope-backed in >= POOL_MIN_FILES files, the tallest row per ion,
    >= POOL_MIN_IONS ions spanning >= POOL_MIN_SPAN_FRAC of the committed range)
    over all the runs' files, plus the campaign core's inorganic ions with their
    own isotope line (HSO4- / SO4- on 34S, chlorine species on 37Cl, bromine on
    81Br: `calpool.INORGANIC_ISOTOPES`), and never a reagent identity, a line on
    the reagent library, a row the alias-series hold flagged or a 13C-shadow line
    of the run's label-twin table. Written as JSON (schema SCHEMA, `RECORD_KEYS`).
  * ``peaky batch --tier-calibration cal.json`` (PassConfig.tier_calibration,
    assign_batch.run): a file that calibrates alone keeps its own calibration
    and a file the batch pool calibrates keeps the batch pool's -- byte for byte
    as without the flag. Only a file left uncalibrated by both is lent the
    file's window (calpool.apply_pool: degeneracy, tiers, the degeneracy-keyed
    flags and its own level re-applied in the window, centred on the file's own
    Assigned rows as the batch pool lends it). Its source label (`choose`):
    ``campaign`` when the json's reagent, polarity and scan range match the
    batch; ``lent`` when reagent and polarity match and the scan range differs,
    or -- only with ``--tier-calibration-lent`` -- when the reagent differs on
    the same polarity and instrument class over the same days. Lending never
    happens implicitly across reagents. A lent window passes a mass-accuracy
    transfer check (`transfer`): the receiving batch's own unfloored core
    scatter (its campaign-rule core rows about each file's own centre, >=
    RECV_MIN_ROWS rows of >= RECV_MIN_IONS distinct ions in >= RECV_MIN_FILES
    files) must be at most RECV_X times
    the lending files' median unfloored scatter (the json stores it,
    `width.per_file_raw_sigma`); otherwise the file stays ``none`` and the
    reason is logged. The check asks whether the lender's mass accuracy
    transfers; it is no control of over-grading, which does not move with the
    window's width.
  * ``--tier-calibration-force`` (an explicit, recorded override): a lent
    window of the batch's OWN reagent, polarity and instrument class (another
    scan range, or a json pooled over mixed scan ranges) whose transfer check
    refuses is lent all the same (`choose` force=True). The check's verdict, its
    numbers and the condition that failed stay in the record, marked overridden;
    nothing else moves: the 'campaign' branch, a file that calibrates on its own
    or on the batch's pool, a reagent / polarity / class mismatch and an unusable
    json are as without it, and a json of another reagent
    (``--tier-calibration-lent``) is never forced. When no file needs the json the
    force is not applied (the record reads as without the flag, `force_flag`
    aside). The force overrides the precision check, never the json's identity: a
    forced lend first checks the json's own core against its header
    (`content_failures`): (a) every core ion's charge sign is the json's polarity,
    (b) every core adduct is one its reagent forms, (d) every core row's ion is
    its neutral combined with its adduct, (e) a labelled reagent's core holds at
    least one row on a labelled channel; (c) the overlap of the core with the
    receiving files' Assigned readings is recorded, never a gate
    (`content_record`). The per-m/z-bin flatness of the receiving files' Assigned
    rows about their own centres (`flatness`: bin medians and robust scatters,
    the lent files it cannot read) is logged and recorded as a warning; it never
    changes a level. It is a pooled reading, blind to a defect of some files only
    and to a step under about 2 sigma; on the batch path it, the transfer check
    and the overlap see the cover files only.
  * ``peaky relevel <run dir> --tier-calibration cal.json --out <dir>``
    (`relevel_run`): the same choice on a finished run, the evidence levels
    only (no re-assignment, no re-tier: the tier stage needs the tier-time
    ledger a finished run does not keep). The levels read each per-file ledger
    as the batch's level stage does (`levels.context.level_view`: a targeted
    file through targeted.merge_view); the lend reads the receiving files' FULL
    ledgers, as the batch's calpool does (a file's centre and scatter are its
    mass axis, not a batch reading).

The width a json lends (`width.sigma`) is the RUN sigma -- the median of the
pooled runs' per-file sigmas -- when any of their files calibrated alone (a
file-centred window wants one file's width; the pooled sigma also carries the
spread between files), else the pooled core's sigma (`width.basis` 'run' /
'pool'), as calpool lends inside a batch.

The scan range is read off the data (no run records its method's range): the
median over files of a file's lowest peak m/z, and the highest peak m/z of any
file (`series_facts`). The low edge is the method's (a reagent or background ion
sits within a few Da of it); the high edge is where the spectra stop holding
peaks. Two ranges match (`scan_match`) when the low edges agree within
SCAN_LO_DA or SCAN_LO_FRAC and the high edges within SCAN_HI_X.
"""
from __future__ import annotations

import copy
import datetime as _dt
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

from peaky.assignment import calpool as CP
from peaky.assignment import ledger as L
from peaky.assignment import masscal as MC
from peaky.assignment import tiers as T

__version__ = "0.3.15"  # 0.3.15: the partner record reviewed: a relevel without the partner moves only cross_source, partners and same_air under evidence_levels.partner_record_of_run (n_corroborate and cross_set_strict, the merge vote's, stay); the not-applied text names what the run's record holds; a recorded partner is matched on the run dir its source resolves to, a ledger CSV is never a partner, and only an absent source or a dir without a run refuses; the re-attach registers on the run's tables/tof_axis.csv only (levels.source.attach_same_air axis_fallback=False), keeps cross_source and same_air.run_record as the run's (--partner dirs under partner_sources), and warns when --partner adds a partner the run never had; 0.3.14: a relevel re-attaches the run's partner as the batch does (assign_batch._corroborate_partners; partners, same_air and the run's tables/tof_axis.csv handed to the levels) and records the rebuilt registration against the run's (relevel.partner.mismatch); a recorded partner not found refuses unless --without-partner; --partner replaces a moved one; 0.3.13: a relevel of a run whose levels read a partner (--corroborate) says it did not re-attach it (a stderr warning, relevel.partner and evidence_levels.same_air = the note) and moves the run's own partner keys under evidence_levels.partner_record_of_run; 0.3.12: rename_run (relevel --names-only) refuses a label_alone_4b value other than the run's (it moves levels, not names), read after the one table checked the recorded options and the override; 0.3.11: a relevel checks the recorded level options and the override together, before any roles or universe read, against the one table (naming.option_problems): every problem named in ONE CalibrationError (a recorded value not as naming.options writes it is refused unless an override replaces it); a recorded retired option is dropped WHATEVER its value (level_options_retired {recorded, how}, a log line) and no longer re-recorded; 0.3.10: a relevel checks the run's recorded level options first (_recorded_level_options): an unknown key is refused, naming it; a retired option at the value the record keeps is dropped and recorded (level_options_retired {recorded, now, how}, a log line); a retired option at any other value is refused, naming the key and the value; 0.3.9: a relevel records a recorded retired level option it replaces (level_options_retired: recorded -> now, and a log line); an override or recorded option the levels do not know is refused (levels.universe.check_options); 0.3.8: a relevel override naming a retired level option (naming.RETIRED_OPTIONS) is refused; 0.3.7: the relevel record (batch_summary relevel, run_manifest relevel) lists level_options_defaulted -- every level option the run did not record, with the default the relevel took -- and the relevel logs it; 0.3.6: the relevel record's HC0 refusal is the table the levels loaded (levels.source records it: one load, no second read); names-only reads no HC0 table and records refused "not read (names-only)"; 0.3.5: _relevel_tables records the HC0 table's own builder, where it came from (--hc0-table | run dir) and its load refusal (null: loaded); 0.3.4: _relevel_tables records the sha256 of a run-dir HC0 table too (not only --hc0-table)
#                        0.3.3 (version note, no behaviour change): the name universe -- universe_for_relevel (universe,
#                        roles and level options a relevel uses, recorded), rename_run (relevel --names-only),
#                        _relevel_tables (run identity, HC0 tables, list_membership.csv), relevel_run --hc0-table
#                        0.3.2: relevel_run: the levels read the per-file ledgers through targeted.merge_view (as the batch); the lend reads the receiving files' full ledgers
#                        0.3.1 the forced lend: formula + label guard checks, receiver overlap, per-bin scatter,
#                        not-read files; no force when no file needs the json
#                        0.3.0 the forced same-reagent lend (--tier-calibration-force): content guard, flatness warning
#                        0.2.1 the relevel record states tier_stage "not re-run"
#                        0.2.0 the mass-accuracy transfer check replaces the width-spread gate; mixed scan ranges refused

#: the json schema this module writes and reads
SCHEMA = 1
#: the source a pooled json names itself (a batch reads it as campaign or lent)
SOURCE_CAMPAIGN = T.CAL_SOURCE_CAMPAIGN
#: the mass-accuracy transfer check of a lent window (`transfer`): the receiving batch's own unfloored
#: core scatter must be at most this factor of the lending files' median unfloored scatter ...
RECV_X = 1.5
#: ... measured over at least this many core rows ...
RECV_MIN_ROWS = 40
#: ... of at least this many distinct ions (rows of one bright ion repeated over files are not independent) ...
RECV_MIN_IONS = 8
#: ... in at least this many files
RECV_MIN_FILES = 2
#: two scan ranges' low edges match within this many Da ...
SCAN_LO_DA = 3.0
#: ... or this fraction of the low edge
SCAN_LO_FRAC = 0.05
#: ... and their high edges within this ratio band (the batch's over the json's)
SCAN_HI_X = (0.5, 1.5)
#: lending across reagents needs the acquisition days to overlap within this many days
DAY_SLACK = 1
#: the CLI flag of the forced same-reagent lend (`choose` force=True), as the record names it
FORCE_FLAG = "--tier-calibration-force"
#: the m/z bins of the flatness warning (`flatness`; right-closed) ...
FLAT_BIN_EDGES = (0.0, 100.0, 130.0, 160.0, 200.0, 250.0, 300.0, 400.0, 600.0, float("inf"))
#: ... and the Assigned rows a bin needs to be read
FLAT_BIN_MIN = 30
#: the top-level keys of a calibration json
RECORD_KEYS = ("schema", "source", "reagent", "polarity", "scan_range", "scan_mixed", "instrument_class", "days", "runs",
               "core", "width", "usable", "reason", "fitted_at", "peaky_version")
#: the per-file ledger columns the pool reads
_LEDGER_COLS = ["peak_id", "mz", "height", "role", "neutral_formula", "adduct", "ion_formula", "confidence",
                "ppm_error", "parent_peak_id", "iso_label", "isotopologues", "tier", "tier_reason"]


class CalibrationError(ValueError):
    """A calibration json that cannot be built or read as asked."""


# ---------------------------------------------------------------------------
# facts of a run / a batch series
# ---------------------------------------------------------------------------
def series_facts(ts: pd.DataFrame | None) -> dict:
    """{scan_range: [lo, hi], days: [first, last]} of a batch's peak series
    (sample_item_id, mz[, datetime_utc]): lo = the median over samples of a
    sample's lowest peak m/z, hi = the highest peak m/z of any sample; the UTC
    dates of the first and last spectrum (None without a datetime column). Both
    None on an empty or column-less table."""
    out = {"scan_range": None, "days": None}
    if ts is None or not len(ts) or not {"sample_item_id", "mz"} <= set(ts.columns):
        return out
    mz = pd.to_numeric(ts["mz"], errors="coerce")
    g = mz.groupby(ts["sample_item_id"].astype(str)).agg(["min", "max"]).dropna()
    if len(g):
        out["scan_range"] = [round(float(g["min"].median()), 3), round(float(g["max"].max()), 3)]
    if "datetime_utc" in ts.columns:
        t = pd.to_datetime(ts["datetime_utc"], errors="coerce", utc=True).dropna()
        if len(t):
            out["days"] = [t.min().strftime("%Y-%m-%d"), t.max().strftime("%Y-%m-%d")]
    return out


def _ts_path(run_dir: str) -> str | None:
    """The run's batch series parquet: the manifest's input, else the worker copy, else data/*_ts.parquet."""
    try:
        inp = (json.load(open(os.path.join(run_dir, "run_manifest.json"))) or {}).get("input") or {}
        p = inp.get("ts_parquet")
        if p:
            p = p if os.path.isabs(p) else os.path.join(run_dir, p)
            if os.path.isfile(p):
                return p
    except (OSError, ValueError):
        pass
    for p in [os.path.join(run_dir, "per_file", "_batch_ts.parquet"),
              *sorted(glob.glob(os.path.join(run_dir, "data", "*_ts.parquet")))]:
        if os.path.isfile(p):
            return p
    return None


def _read_series(run_dir: str) -> pd.DataFrame | None:
    p = _ts_path(run_dir)
    if p is None:
        return None
    try:
        return pd.read_parquet(p, columns=["sample_item_id", "mz", "datetime_utc"])
    except Exception:  # noqa: BLE001 -- an older series without datetime_utc
        try:
            return pd.read_parquet(p, columns=["sample_item_id", "mz"])
        except Exception:  # noqa: BLE001
            return None


def _polarity_of(reagent: str | None) -> str | None:
    """'-' / '+' of a reagent profile name (None when unknown)."""
    if not reagent:
        return None
    from peaky.chem import profiles as PR
    try:
        return PR.resolve(str(reagent)).polarity
    except Exception:  # noqa: BLE001 -- a profile this process does not know
        return None


def _klass_of(summary: dict) -> str | None:
    from peaky.assignment import evidence as EV
    return EV.instrument(summary.get("resolution"))[0]


def run_facts(run_dir: str) -> dict:
    """What a finished run dir says about itself: reagent, polarity, instrument
    class, scan range and days (`series_facts` of its series), commit, the files
    (their stats), the batch axis model's edge carry, and the per-file
    calibrations of the files that calibrated alone."""
    run_dir = os.path.expanduser(str(run_dir).rstrip("/"))
    sp = os.path.join(run_dir, "batch_summary.json")
    if not os.path.isfile(sp):
        raise CalibrationError(f"{run_dir}: no batch_summary.json (not a finished batch run dir)")
    summ = json.load(open(sp))
    commit = None
    try:
        commit = ((json.load(open(os.path.join(run_dir, "run_manifest.json"))).get("code") or {})
                  .get("git") or {}).get("commit")
    except (OSError, ValueError):
        pass
    sf = series_facts(_read_series(run_dir))
    per_file = list(summ.get("per_file") or [])
    own = [p["degeneracy_cal"] for p in per_file
           if p.get("degeneracy_cal") and p.get("tier_calibration", T.CAL_SOURCE_PER_FILE) == T.CAL_SOURCE_PER_FILE]
    return {"dir": os.path.basename(run_dir), "path": run_dir, "reagent": summ.get("reagent"),
            "polarity": _polarity_of(summ.get("reagent")), "instrument_class": _klass_of(summ),
            "scan_range": sf["scan_range"], "days": sf["days"], "commit": commit, "per_file": per_file,
            "n_files": len(per_file), "edge_carry": (summ.get("mass_axis") or {}).get("edge_carry"),
            "own_cals": [(float(c["mu"]), float(c["sigma"])) for c in own],
            "own_sids": {str(p.get("sample_id")) for p in per_file if p.get("degeneracy_cal")
                         and p.get("tier_calibration", T.CAL_SOURCE_PER_FILE) == T.CAL_SOURCE_PER_FILE}}


def raw_scatter(ledger: pd.DataFrame, *, carry=None) -> float | None:
    """The unfloored scatter of a file's own calibration core: the scaled MAD of
    its `tiers.core_point` ppm errors (on the batch axis model's carried scale)
    about their median, over the errors within 2 ppm of it (all of them when
    fewer than tiers.CAL_MIN_N are), as `tiers.robust_centre` reads them but
    BEFORE the CAL_SIGMA_FLOOR. None when the file holds fewer than
    tiers.CAL_MIN_N core rows (it cannot calibrate alone)."""
    if ledger is None or not len(ledger) or "role" not in ledger.columns:
        return None
    m0 = ledger[ledger["role"] == L.ROLE_M0]
    kids = ledger.loc[ledger["role"] == L.ROLE_ISO, "parent_peak_id"].value_counts()
    pts = [p for p in (T.core_point(r, kids) for _, r in m0.iterrows()) if p is not None]
    if len(pts) < T.CAL_MIN_N:
        return None
    ppm = np.asarray([p[0] for p in pts], dtype=float)
    if carry:
        ppm = ppm - MC.edge_carry_at(carry, np.asarray([p[1] for p in pts], dtype=float))
    srs = pd.Series(ppm)
    core = srs[(srs - srs.median()).abs() <= 2.0]
    if len(core) < T.CAL_MIN_N:
        core = srs
    return float(1.4826 * (core - core.median()).abs().median())


def receiving_scatter(ledgers: dict, *, reagent=None, polarity: str = "negative", carry=None,
                      exclude_mz=()) -> dict:
    """The receiving batch's own unfloored core scatter for the transfer check:
    the campaign-rule core rows (`calpool.core_rows(inorganic=True)`, the reagent
    library and identity, the alias-series hold, `exclude_mz` shadow lines) of
    every file in `ledgers` ({sid: ledger}) that holds >= CENTRE_MIN_ROWS
    Assigned M0 rows, each about its file's own centre (the median ppm error of
    those Assigned rows, as `calpool.lent_calibration` centres the lent window),
    on the carried scale; {sigma (the scaled MAD of the deviations about their
    median), n_rows, n_ions (distinct ions among the rows), n_files}; sigma None
    without rows. `exclude_mz`: the run's 13C-shadow lines (`_shadow_lines`), as
    the lender side (`pool_runs`) excludes them; a batch decides its lending
    before its label-twin table exists, so it has none to pass."""
    masses = _reagent_masses(reagent)
    devs, nf, ions = [], 0, set()
    for sid in sorted(ledgers, key=str):
        led = ledgers[sid]
        if led is None or not len(led) or not {"role", "tier", "ppm_error", "mz"} <= set(led.columns):
            continue
        rows = CP.core_rows(led, polarity=polarity, reagent_masses=masses, sid=str(sid), inorganic=True,
                            exclude_peaks=_alias_held(led), exclude_mz=exclude_mz)
        a = led[(led["role"] == L.ROLE_M0) & (led["tier"].astype(str) == T.TIER_ASSIGNED)]
        ppm = pd.to_numeric(a["ppm_error"], errors="coerce")
        rp = rows["ppm"].astype(float).to_numpy() if len(rows) else np.empty(0)
        if carry:
            ppm = ppm - MC.edge_carry_at(carry, pd.to_numeric(a["mz"], errors="coerce").to_numpy(dtype=float))
            if len(rows):
                rp = rp - MC.edge_carry_at(carry, rows["mz"].to_numpy(dtype=float))
        if len(ppm.dropna()) < CP.CENTRE_MIN_ROWS or not len(rp):
            continue
        devs += list(rp - float(ppm.median()))
        ions |= set(rows["ion"].astype(str))
        nf += 1
    dv = np.asarray(devs, dtype=float)
    sigma = float(1.4826 * np.median(np.abs(dv - np.median(dv)))) if len(dv) else None
    return {"sigma": None if sigma is None else round(sigma, 4), "n_rows": int(len(dv)), "n_ions": int(len(ions)),
            "n_files": int(nf)}


def _shadow_lines(run_dir: str) -> list:
    """The m/z of the lines the run's label-twin table calls a 13C shadow."""
    p = os.path.join(run_dir, "tables", "label_twins.csv")
    if not os.path.isfile(p):
        return []
    try:
        t = pd.read_csv(p, low_memory=False, usecols=lambda c: c in ("mz", "line_verdict"))
    except (OSError, ValueError):
        return []
    if not {"mz", "line_verdict"} <= set(t.columns):
        return []
    return [float(m) for m in pd.to_numeric(t.loc[t["line_verdict"].astype(str) == "shadow", "mz"],
                                            errors="coerce").dropna()]


def _alias_held(led: pd.DataFrame) -> frozenset:
    """Peak ids of the M0 rows whose tier reason carries the alias-series hold's mark."""
    from peaky.assignment.fluorine import SERIES_ALIAS_MARK
    if "tier_reason" not in led.columns:
        return frozenset()
    hit = led["tier_reason"].astype(str).str.contains(SERIES_ALIAS_MARK, regex=False, na=False)
    return frozenset(led.loc[hit & (led["role"] == L.ROLE_M0), "peak_id"])


def _reagent_masses(reagent: str | None) -> list:
    """The ion masses of the reagent's cluster library (none for a reagent without one)."""
    from peaky.chem import profiles as PR
    from peaky.chem import reagents as RG
    try:
        key = RG.reagent_for_adducts(list(PR.resolve(str(reagent)).adducts or []))
    except Exception:  # noqa: BLE001
        return []
    return [m for (_l, m, _f) in RG.build_library(key)] if key else []


def _spread(sigmas) -> dict:
    s = np.asarray([float(x) for x in sigmas], dtype=float)
    if not len(s):
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": int(len(s)), "min": round(float(s.min()), 4), "median": round(float(np.median(s)), 4),
            "max": round(float(s.max()), 4)}


# ---------------------------------------------------------------------------
# the pool
# ---------------------------------------------------------------------------
def pool_runs(run_dirs, *, allow_mixed: bool = False, scan_range=None, log=print,
              min_ions: int = CP.POOL_MIN_IONS, min_files: int = CP.POOL_MIN_FILES,
              min_span_frac: float = CP.POOL_MIN_SPAN_FRAC) -> dict:
    """The calibration record (RECORD_KEYS) pooled over finished run dirs
    (module note). Refuses (CalibrationError) runs of different reagents,
    polarities or scan ranges (`scan_match`) unless `allow_mixed` -- mixed scan
    ranges are then recorded as their union (`scan_mixed` True) -- and a run dir
    without a batch summary. The width records the lending files' unfloored core
    scatter (`raw_scatter`, `width.per_file_raw_sigma`), the reference of a lent
    window's transfer check (`transfer`).
    `scan_range` ([lo, hi]) overrides the range read off the runs' series. A
    file present in two runs is read once (the first). Never raises on thin
    data: a core that cannot calibrate gives `usable` False and its `reason`."""
    dirs = [os.path.expanduser(str(d).rstrip("/")) for d in run_dirs]
    if not dirs:
        raise CalibrationError("no run dirs given")
    facts = [run_facts(d) for d in dirs]
    reagents = sorted({str(f["reagent"]) for f in facts})
    pols = sorted({str(f["polarity"]) for f in facts})
    if (len(reagents) > 1 or len(pols) > 1) and not allow_mixed:
        raise CalibrationError(f"the runs mix reagents {reagents} / polarities {pols}; pass --allow-mixed "
                               "to pool them anyway")
    ranges = [f["scan_range"] for f in facts if f["scan_range"]]
    mixed_scan = any(not scan_match(ranges[0], r) or not scan_match(r, ranges[0]) for r in ranges[1:])
    if mixed_scan and not allow_mixed:
        raise CalibrationError("the runs mix scan ranges " + ", ".join(
            f"{f['dir']} {f['scan_range']}" for f in facts) + "; pass --allow-mixed to pool them anyway")
    klasses = sorted({str(f["instrument_class"]) for f in facts})
    parts, seen, ledgers_m0, raw = [], set(), [], {}
    runs = []
    for f in facts:
        masses = _reagent_masses(f["reagent"])
        polarity = "positive" if f["polarity"] == "+" else "negative"
        shadows = _shadow_lines(f["path"])
        files = sorted(glob.glob(os.path.join(f["path"], "per_file", "*_ledger.csv")))
        n_read, n_rows = 0, 0
        for p in files:
            sid = os.path.basename(p)[: -len("_ledger.csv")]
            if sid in seen:
                log(f"[calibration] {sid} is in more than one run; read once")
                continue
            seen.add(sid)
            led = pd.read_csv(p, low_memory=False, usecols=lambda c: c in _LEDGER_COLS)
            n_read += 1
            ledgers_m0.append(led.loc[led["role"] == L.ROLE_M0, ["role", "mz"]])
            if sid in f["own_sids"]:
                # the lending file's unfloored scatter (the transfer check's reference)
                r_ = raw_scatter(led, carry=f["edge_carry"])
                if r_ is not None:
                    raw[sid] = round(r_, 4)
            rows = CP.core_rows(led, polarity=polarity, reagent_masses=masses, sid=sid, inorganic=True,
                                exclude_peaks=_alias_held(led), exclude_mz=shadows)
            if len(rows) and f["edge_carry"]:
                rows["ppm"] = rows["ppm"].astype(float) - MC.edge_carry_at(
                    f["edge_carry"], rows["mz"].to_numpy(dtype=float))
            if len(rows):
                parts.append(rows)
                n_rows += len(rows)
            del led
        runs.append({"dir": f["dir"], "commit": f["commit"], "n_files": n_read, "n_core_rows": n_rows})
        log(f"[calibration] {f['dir']}: {n_read} per-file ledgers, {n_rows} core rows")
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CP.CORE_COLUMNS)
    klass = klasses[0] if len(klasses) == 1 else None
    pool = CP.pool_core(rows, CP.committed_mz_range(ledgers_m0), n_files_read=len(seen),
                        min_ions=min_ions, min_files=min_files, min_span_frac=min_span_frac,
                        klass=klass, source=SOURCE_CAMPAIGN)
    own = [c for f in facts for c in f["own_cals"]]
    run_w = ((float(np.median([c[0] for c in own])), float(np.median([c[1] for c in own])), len(own))
             if own else None)
    lo = [f["scan_range"][0] for f in facts if f["scan_range"]]
    hi = [f["scan_range"][1] for f in facts if f["scan_range"]]
    # the scan range: the override, else (one method) the median low edge and the top, else (runs of
    # different ranges pooled with --allow-mixed) the union of the runs' ranges
    sr = ([float(scan_range[0]), float(scan_range[1])] if scan_range is not None
          else None if not lo
          else [round(float(min(lo)), 3), round(float(max(hi)), 3)] if mixed_scan
          else [round(float(np.median(lo)), 3), round(float(max(hi)), 3)])
    days = [d for f in facts if f["days"] for d in f["days"]]
    core = pool.core
    width = None
    if pool.cal is not None:
        mu, sigma, basis = ((run_w[0], run_w[1], "run") if run_w is not None
                            else (float(pool.cal[0]), float(pool.cal[1]), "pool"))
        width = {"mu": round(mu, 4), "sigma": round(sigma, 4), "basis": basis, "model": "constant",
                 "pooled": {"mu": round(float(pool.cal[0]), 4), "sigma": round(float(pool.cal[1]), 4)},
                 "run": ({"mu": round(run_w[0], 4), "sigma": round(run_w[1], 4), "n_files": int(run_w[2])}
                         if run_w is not None else None),
                 "per_file_sigma": _spread([c[1] for c in own]),
                 # the lending files' unfloored core scatter (median + per file): the transfer check's
                 # reference (`transfer`); the floored per-file sigmas above sit on CAL_SIGMA_FLOOR
                 "per_file_raw_sigma": dict(_spread(list(raw.values())), files=dict(sorted(raw.items()))),
                 "abs_floor_mda": float(MC.ABS_FLOOR_MDA)}
    import peaky
    record = {
        "schema": SCHEMA, "source": SOURCE_CAMPAIGN,
        "reagent": reagents[0] if len(reagents) == 1 else reagents,
        "polarity": pols[0] if len(pols) == 1 else pols,
        "scan_range": sr, "scan_mixed": bool(mixed_scan),
        "instrument_class": klass if klass is not None else klasses,
        "days": [min(days), max(days)] if days else None,
        "runs": runs,
        "core": {"n_ions": int(pool.n_ions), "n_rows": int(len(rows)), "n_files": int(pool.n_files),
                 "n_files_read": int(pool.n_files_read), "n_candidate_ions": int(pool.n_candidate_ions),
                 "n_inorganic_ions": int(sum(1 for nf in core["neutral_formula"]
                                             if "C" not in _elements(nf))) if len(core) else 0,
                 "mz_span": [_r(pool.mz_span[0]), _r(pool.mz_span[1])],
                 "mz_range": [_r(pool.mz_range[0]), _r(pool.mz_range[1])],
                 "min_ions": int(min_ions), "min_files": int(min_files), "min_span_frac": float(min_span_frac),
                 "ions": [{"ion": str(r.ion), "neutral_formula": str(r.neutral_formula), "adduct": str(r.adduct),
                           "mz": round(float(r.mz), 5), "ppm": round(float(r.ppm), 4), "sid": str(r.sid)}
                          for r in core.sort_values("mz", kind="mergesort").itertuples(index=False)]},
        "width": width,
        "usable": pool.cal is not None,
        "reason": pool.reason,
        "fitted_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "peaky_version": peaky.__version__,
    }
    return record


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _elements(nf) -> dict:
    from peaky.chem import chemistry as C
    return {k: v for k, v in C.parse_formula(T._txt(nf)).items() if v}


# ---------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------
def dumps(record: dict) -> str:
    """The json text of a record (keys in RECORD_KEYS order, then any others; stable)."""
    keys = [k for k in RECORD_KEYS if k in record] + sorted(k for k in record if k not in RECORD_KEYS
                                                             and not k.startswith("_"))
    return json.dumps({k: record[k] for k in keys}, indent=1, default=str) + "\n"


def write(record: dict, path: str) -> str:
    """Write the record; returns the file's sha256."""
    text = dumps(record).encode("utf-8")
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(text)
    return hashlib.sha256(text).hexdigest()


def sha256_file(path: str) -> str:
    with open(os.path.expanduser(path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load(path: str) -> dict:
    """A calibration json, checked (schema, keys), with `_sha256` (of the file's
    bytes) and `_path` added. CalibrationError on anything else."""
    path = os.path.expanduser(str(path))
    try:
        raw = open(path, "rb").read()
        rec = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise CalibrationError(f"{path}: not a readable calibration json ({e})") from e
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        raise CalibrationError(f"{path}: schema {rec.get('schema') if isinstance(rec, dict) else None!r}, "
                               f"this peaky reads schema {SCHEMA}")
    missing = [k for k in ("source", "reagent", "polarity", "scan_range", "instrument_class", "width", "usable")
               if k not in rec]
    if missing:
        raise CalibrationError(f"{path}: missing keys {missing}")
    if rec["usable"] and not (isinstance(rec["width"], dict) and rec["width"].get("sigma") is not None):
        raise CalibrationError(f"{path}: usable but no width")
    rec["_sha256"] = hashlib.sha256(raw).hexdigest()
    rec["_path"] = os.path.abspath(path)
    return rec


def descriptor(record: dict | None) -> dict | None:
    """The compact record a manifest / batch_summary keeps of a json (no core ion list)."""
    if not record:
        return None
    w = record.get("width") or {}
    return {"sha256": record.get("_sha256"), "path": record.get("_path"), "source": record.get("source"),
            "reagent": record.get("reagent"), "polarity": record.get("polarity"),
            "scan_range": record.get("scan_range"), "scan_mixed": bool(record.get("scan_mixed")),
            "instrument_class": record.get("instrument_class"),
            "days": record.get("days"), "usable": record.get("usable"),
            "runs": [dict(r) for r in record.get("runs") or []],
            "n_ions": (record.get("core") or {}).get("n_ions"),
            "width": ({k: w.get(k) for k in ("mu", "sigma", "basis", "per_file_sigma")}
                      | {"per_file_raw_sigma": {k: v for k, v in (w.get("per_file_raw_sigma") or {}).items()
                                                if k != "files"} or None} if w else None)}


def show_text(record: dict) -> str:
    """The `peaky calibration show` text."""
    c, w = record.get("core") or {}, record.get("width") or {}
    out = [f"calibration json (schema {record.get('schema')}, source {record.get('source')})"
           + (f", sha256 {record['_sha256'][:12]}" if record.get("_sha256") else ""),
           f"  reagent {record.get('reagent')}  polarity {record.get('polarity')}  class "
           f"{record.get('instrument_class')}  scan range {record.get('scan_range')}  days {record.get('days')}",
           f"  runs: {len(record.get('runs') or [])}"]
    for r in record.get("runs") or []:
        out.append(f"    {r.get('dir')}  ({r.get('n_files')} files, commit {str(r.get('commit'))[:9]})")
    out.append(f"  core: {c.get('n_ions')} distinct ions ({c.get('n_inorganic_ions', 0)} inorganic) from "
               f"{c.get('n_rows')} rows in {c.get('n_files')} of {c.get('n_files_read')} files; m/z span "
               f"{c.get('mz_span')} of the committed {c.get('mz_range')}")
    if record.get("usable"):
        pf = w.get("per_file_sigma") or {}
        rw = w.get("per_file_raw_sigma") or {}
        out.append(f"  width: {w.get('mu'):+.3f} ± {w.get('sigma'):.3f} ppm (basis {w.get('basis')}; pooled "
                   f"{(w.get('pooled') or {}).get('mu'):+.3f} ± {(w.get('pooled') or {}).get('sigma'):.3f}; "
                   f"per-file sigma n {pf.get('n')} {pf.get('min')}..{pf.get('max')}; unfloored per-file "
                   f"scatter n {rw.get('n')} median {rw.get('median')} ({rw.get('min')}..{rw.get('max')}))")
    else:
        out.append(f"  NOT USABLE: {record.get('reason')}")
    for i in c.get("ions") or []:
        out.append(f"    {i['mz']:>11.5f}  {i['ppm']:+7.3f} ppm  {i['ion']:<18s} {i['neutral_formula']} {i['adduct']}")
    return "\n".join(out)


def compare(a: dict, b: dict) -> dict:
    """Two jsons side by side: the width ratio (b over a, lent and pooled), the
    centre difference, and the core overlap (shared ions; Jaccard)."""
    wa, wb = a.get("width") or {}, b.get("width") or {}
    ia = {i["ion"] for i in (a.get("core") or {}).get("ions") or []}
    ib = {i["ion"] for i in (b.get("core") or {}).get("ions") or []}

    def ratio(x, y):
        return None if x in (None, 0) or y is None else round(float(y) / float(x), 4)
    pa, pb = (wa.get("pooled") or {}), (wb.get("pooled") or {})
    return {"usable": [bool(a.get("usable")), bool(b.get("usable"))],
            "sigma": [wa.get("sigma"), wb.get("sigma")], "width_ratio": ratio(wa.get("sigma"), wb.get("sigma")),
            "pooled_sigma": [pa.get("sigma"), pb.get("sigma")],
            "pooled_ratio": ratio(pa.get("sigma"), pb.get("sigma")),
            "mu_diff": (None if wa.get("mu") is None or wb.get("mu") is None
                        else round(float(wb["mu"]) - float(wa["mu"]), 4)),
            "n_ions": [len(ia), len(ib)], "shared_ions": len(ia & ib),
            "jaccard": round(len(ia & ib) / len(ia | ib), 4) if (ia | ib) else None,
            "same_reagent": a.get("reagent") == b.get("reagent"), "same_polarity": a.get("polarity") == b.get("polarity"),
            "scan_ranges": [a.get("scan_range"), b.get("scan_range")]}


def compare_text(a: dict, b: dict) -> str:
    c = compare(a, b)
    return "\n".join([
        f"width (lent sigma): {c['sigma'][0]} -> {c['sigma'][1]} ppm, ratio {c['width_ratio']}",
        f"pooled sigma: {c['pooled_sigma'][0]} -> {c['pooled_sigma'][1]} ppm, ratio {c['pooled_ratio']}",
        f"centre difference: {c['mu_diff']} ppm",
        f"core: {c['n_ions'][0]} / {c['n_ions'][1]} ions, {c['shared_ions']} shared (Jaccard {c['jaccard']})",
        f"reagent same: {c['same_reagent']}, polarity same: {c['same_polarity']}, scan ranges {c['scan_ranges']}",
        f"usable: {c['usable']}"])


# ---------------------------------------------------------------------------
# the choice a batch makes
# ---------------------------------------------------------------------------
def scan_match(a, b) -> bool:
    """Whether two [lo, hi] scan ranges read off the data are one method's (module note)."""
    if not a or not b:
        return False
    lo_a, hi_a = float(a[0]), float(a[1])
    lo_b, hi_b = float(b[0]), float(b[1])
    if abs(lo_a - lo_b) > max(SCAN_LO_DA, SCAN_LO_FRAC * max(lo_a, lo_b)):
        return False
    return hi_a > 0 and SCAN_HI_X[0] <= hi_b / hi_a <= SCAN_HI_X[1]


def _days_overlap(a, b) -> bool:
    if not a or not b:
        return False
    d = _dt.timedelta(days=DAY_SLACK)
    a0, a1 = (_dt.date.fromisoformat(str(x)) for x in a)
    b0, b1 = (_dt.date.fromisoformat(str(x)) for x in b)
    return a0 - d <= b1 and b0 - d <= a1


def transfer(record: dict, recv: dict | None) -> tuple[str | None, dict]:
    """The mass-accuracy transfer check of a lent window (module note): (why not
    | None, {lender_raw_median, recv_sigma, n_rows, n_files, ratio, max_ratio}).
    The receiving scatter `recv` (`receiving_scatter`) must be measured on >=
    RECV_MIN_ROWS rows of >= RECV_MIN_IONS distinct ions in >= RECV_MIN_FILES
    files and be at most RECV_X times
    the lending files' median unfloored scatter (`width.per_file_raw_sigma`).
    A more precise receiver passes (it is lent a conservatively wide window)."""
    w = record.get("width") or {}
    lend = (w.get("per_file_raw_sigma") or {}).get("median")
    recv = recv or {}
    det = {"lender_raw_median": lend, "recv_sigma": recv.get("sigma"), "n_rows": int(recv.get("n_rows") or 0),
           "n_ions": int(recv.get("n_ions") or 0), "n_files": int(recv.get("n_files") or 0), "ratio": None,
           "max_ratio": RECV_X}
    if not lend:
        return ("the calibration json records no unfloored scatter of lending files (no file of its runs "
                "calibrated alone), so the transfer of its mass accuracy cannot be checked"), det
    if (det["recv_sigma"] is None or det["n_rows"] < RECV_MIN_ROWS or det["n_ions"] < RECV_MIN_IONS
            or det["n_files"] < RECV_MIN_FILES):
        return (f"the batch's own core scatter is not measurable ({det['n_rows']} core rows of {det['n_ions']} ions "
                f"in {det['n_files']} files; the transfer check needs >= {RECV_MIN_ROWS} rows of >= {RECV_MIN_IONS} "
                f"ions in >= {RECV_MIN_FILES} files)"), det
    det["ratio"] = round(float(det["recv_sigma"]) / float(lend), 3)
    if det["ratio"] > RECV_X:
        return (f"the batch's own core scatter {det['recv_sigma']:.3f} ppm ({det['n_rows']} rows, {det['n_files']} "
                f"files) is {det['ratio']:.2f}x the lending files' median {float(lend):.3f} ppm (at most "
                f"{RECV_X:g}x): the lender's mass accuracy does not transfer"), det
    return None, det


def _failed(record: dict, det: dict) -> list:
    """Which conditions of the transfer check (`transfer`) its record `det` fails, by name:
    lender_scatter (the json records no unfloored lender scatter), measurable (no receiving
    scatter at all), rows / ions / files (under RECV_MIN_*), ratio (over RECV_X)."""
    lend = ((record.get("width") or {}).get("per_file_raw_sigma") or {}).get("median")
    if not lend:
        return ["lender_scatter"]
    out = [] if det.get("recv_sigma") is not None else ["measurable"]
    out += [k for k, n, lo in (("rows", det.get("n_rows"), RECV_MIN_ROWS), ("ions", det.get("n_ions"), RECV_MIN_IONS),
                               ("files", det.get("n_files"), RECV_MIN_FILES)) if int(n or 0) < lo]
    if det.get("recv_sigma") is not None and float(det["recv_sigma"]) / float(lend) > RECV_X:
        out.append("ratio")
    return out


def _profile(reagent):
    """The reagent's profile (peaky.chem.profiles.resolve), None when it resolves to none."""
    from peaky.chem import profiles as PR
    try:
        return PR.resolve(str(reagent))
    except Exception:  # noqa: BLE001
        return None


def _reagent_channels(reagent) -> set | None:
    """The adducts a reagent's profile forms: its analyte channels, its declared side
    channels and ion-only channels, and the unlabelled twin of a labelled channel (a
    labelled reagent's impurity line, '[M+^NO3]-' -> '[M+NO3]-'); None when the reagent
    resolves to no profile."""
    prof = _profile(reagent)
    if prof is None:
        return None
    ch = {str(a) for a in (list(prof.adducts or []) + list(prof.side_channels or [])
                           + list(prof.ion_only_channels or []))}
    return ch | {a.replace("^", "") for a in ch}


def _labelled_channels(reagent) -> set:
    """The isotope-labelled channels of a reagent's profile ('[M+^NO3]-'); empty for an
    unlabelled reagent or one that resolves to no profile."""
    prof = _profile(reagent)
    if prof is None:
        return set()
    return {str(a) for a in (list(prof.adducts or []) + list(prof.side_channels or [])
                             + list(prof.ion_only_channels or [])) if "^" in str(a)}


def _ion_sign(ion) -> str | None:
    """The charge sign an ion formula ends with ('C5H5O4-' -> '-'), None without one."""
    t = str(ion or "").strip()
    return t[-1] if t[-1:] in ("+", "-") else None


def _row_consistent(row: dict) -> bool:
    """Whether a core row's ion IS its neutral combined with its adduct: the same elements
    (a labelled atom kept apart, '^N') and the adduct's charge sign. The ion composition
    is peaky's own (`tiers._ion_counts`, the adduct grammar of `chemistry.adduct_delta`),
    a built-in form's group formula (`chemistry.ADDUCT_GROUPS`) taking precedence, as
    `passes.core` reads it (the grammar cannot see a labelled atom inside a token)."""
    from peaky.chem import chemistry as C
    ion, neutral, adduct = str(row.get("ion") or ""), row.get("neutral_formula"), str(row.get("adduct") or "")
    sign = _ion_sign(ion)
    try:
        if sign is None or C.adduct_charge(adduct) != (1 if sign == "+" else -1):
            return False
    except ValueError:
        return False
    group = C.ADDUCT_GROUPS.get(adduct)
    if group is None:
        cnt = T._ion_counts(neutral, adduct, labelled=True)
    else:
        cnt = dict(C.parse_formula(str(neutral or "")))
        for el, n in group.items():
            cnt[el] = cnt.get(el, 0) + n
        cnt = {k: v for k, v in cnt.items() if v}
    return bool(cnt) and all(v > 0 for v in cnt.values()) and cnt == C.parse_formula(ion[:-1])


def content_failures(record: dict) -> dict:
    """The checks a calibration json's own core fails against its header, by name, with
    why ({} when it passes; module note): (a) every core ion's charge sign is the json's
    polarity; (b) every core adduct is one the json's reagent forms (`_reagent_channels`);
    (d) every core row's ion is its neutral combined with its adduct (`_row_consistent`);
    (e) under an isotope-labelled reagent at least one core row sits on a labelled channel
    (`_labelled_channels`; the unlabelled twin channels stay allowed). A json whose core
    lists no ions ('core'), or whose reagent resolves to no profile ('reagent'), cannot be
    checked and fails."""
    ions = list((record.get("core") or {}).get("ions") or [])
    if not ions:
        return {"core": "it lists no core ions to check"}
    chans = _reagent_channels(record.get("reagent"))
    if chans is None:
        return {"reagent": f"its reagent {record.get('reagent')!r} resolves to no reagent profile"}
    pol, n, out = str(record.get("polarity")), len(ions), {}
    bad_sign = [str(i.get("ion")) for i in ions if _ion_sign(i.get("ion")) != pol]
    if bad_sign:
        out["a"] = (f"{len(bad_sign)} of {n} core ions carry another charge than polarity {pol!r} "
                    f"(e.g. {', '.join(bad_sign[:3])})")
    bad_add = [i for i in ions if str(i.get("adduct")) not in chans]
    if bad_add:
        out["b"] = (f"{len(bad_add)} of {n} core rows read an adduct reagent {record.get('reagent')!r} does not "
                    f"form ({', '.join(sorted({str(i.get('adduct')) for i in bad_add})[:4])}; it forms "
                    f"{', '.join(sorted(chans))})")
    bad_f = [i for i in ions if not _row_consistent(i)]
    if bad_f:
        out["d"] = (f"{len(bad_f)} of {n} core rows name an ion that is not their neutral combined with their adduct "
                    f"(e.g. {', '.join(str(i.get('ion')) + ' from ' + str(i.get('neutral_formula')) + ' ' + str(i.get('adduct')) for i in bad_f[:3])})")
    lab = _labelled_channels(record.get("reagent"))
    if lab and not any(str(i.get("adduct")) in lab for i in ions):
        out["e"] = (f"none of its {n} core rows sits on a labelled channel of the isotope-labelled reagent "
                    f"{record.get('reagent')!r} ({', '.join(sorted(lab))})")
    return out


def content_check(record: dict) -> str | None:
    """Whether a calibration json's own core agrees with its header, for the forced lend
    (module note): None when it does, else why not (`content_failures`, its checks (a)
    (b) (d) (e)). The force overrides the transfer check's precision test only: a json of
    another reagent relabelled in its header fields, or in its core rows' labels, passes
    every metadata check and must not be lent by it."""
    f = content_failures(record)
    if not f:
        return None
    return "the calibration json's core does not match its stated reagent/polarity: " + "; ".join(f.values())


def assigned_pairs(ledgers: dict) -> set:
    """The (neutral, adduct) readings of the Assigned M0 rows of every ledger in
    `ledgers` ({sid: ledger}): the receiver side of the recorded overlap (`content_record`)."""
    out = set()
    for sid in sorted(ledgers, key=str):
        led = ledgers[sid]
        if led is None or not len(led) or not {"role", "tier", "neutral_formula", "adduct"} <= set(led.columns):
            continue
        a = led[(led["role"] == L.ROLE_M0) & (led["tier"].astype(str) == T.TIER_ASSIGNED)]
        out |= set(zip(a["neutral_formula"].astype(str), a["adduct"].astype(str)))
    return out


def content_record(record: dict, receiver_pairs=None) -> dict:
    """The content guard's record of a forced lend (batch_summary
    levels_calibration.file.transfer.content_check): its verdict ('passed' / 'refused'),
    the checks failed (`content_failures`), the core size, the rows whose ion is their
    neutral combined with their adduct, the labelled rows and their fraction (None for
    an unlabelled reagent), and (c) the receiver overlap -- the json's core (neutral,
    adduct) pairs found among `receiver_pairs` (`assigned_pairs` of the receiving files),
    out of the core size; recorded only, never a gate (None when not given)."""
    ions = list((record.get("core") or {}).get("ions") or [])
    f = content_failures(record)
    lab = _labelled_channels(record.get("reagent"))
    n_lab = sum(1 for i in ions if str(i.get("adduct")) in lab)
    out = {"verdict": "refused" if f else "passed", "failed": sorted(f), "n_core": len(ions),
           "n_formula_consistent": sum(1 for i in ions if _row_consistent(i)),
           "n_labelled": n_lab if lab else None,
           "labelled_fraction": round(n_lab / len(ions), 4) if lab and ions else None, "receiver_overlap": None}
    if receiver_pairs is not None:
        rp = set(receiver_pairs)
        k = sum(1 for i in ions if (str(i.get("neutral_formula")), str(i.get("adduct"))) in rp)
        out["receiver_overlap"] = {"n": k, "of": len(ions), "fraction": round(k / len(ions), 4) if ions else None}
    return out


#: what the flatness record says of a lent file it does not read (`flatness` not_read)
FLAT_NOT_READ_CENTRE = ("the calibration json's mu (width.mu): fewer than CENTRE_MIN_ROWS Assigned M0 rows of its "
                        "own, so the lend centres it there, and the flatness reading cannot check it")


def flatness(ledgers: dict, *, sigma: float, carry=None) -> dict:
    """The flatness WARNING of a forced lend (module note; it never changes a level):
    every file in `ledgers` ({sid: ledger}) holding >= CENTRE_MIN_ROWS Assigned M0 rows,
    each row's ppm error (on the carried scale) about its file's own centre (their
    median, as `calpool.lent_calibration` centres the lent window), binned by m/z
    (FLAT_BIN_EDGES); a bin of >= FLAT_BIN_MIN rows whose median deviation exceeds the
    lent width `sigma` is a warning (bin, median, n). Per read bin also its robust
    scatter (MAD x 1.4826 of its rows' deviations about their median) and its outside
    fraction (the rows outside +-K_SIGMA x sigma, levels.context.K_SIGMA); a bin whose
    scatter exceeds the transfer check's RECV_X x `sigma` is a scatter warning (bin,
    scatter, n): rows wider than the lent window, which a median cannot see. Also the
    fraction of all rows outside the window, and the lent files NOT read (`not_read`:
    their Assigned M0 row counts; the lend centres them on the json's mu). A pooled
    reading: blind to a defect of some files only and to a step under about 2 sigma.
    {sigma, k_sigma, half_window, n_rows, n_files, bins {label: [n, median]},
    worst_bin [label, median] | None, warnings [...], outside_frac | None, bin_min_rows,
    bin_scatter {label: {scatter, outside_frac}}, scatter_max_ratio, scatter_warnings
    [...], not_read {n_files, files {sid: n}, centre}}."""
    from peaky.assignment.levels.context import K_SIGMA
    parts, skipped = [], {}
    for sid in sorted(ledgers, key=str):
        led = ledgers[sid]
        if led is None or not len(led) or not {"role", "tier", "ppm_error", "mz"} <= set(led.columns):
            skipped[str(sid)] = 0
            continue
        a = led[(led["role"] == L.ROLE_M0) & (led["tier"].astype(str) == T.TIER_ASSIGNED)]
        mz = pd.to_numeric(a["mz"], errors="coerce").to_numpy(dtype=float)
        ppm = pd.to_numeric(a["ppm_error"], errors="coerce").to_numpy(dtype=float)
        if carry:
            ppm = ppm - MC.edge_carry_at(carry, mz)
        ok = np.isfinite(ppm) & np.isfinite(mz)
        if int(ok.sum()) < CP.CENTRE_MIN_ROWS:
            skipped[str(sid)] = int(np.isfinite(ppm).sum())
            continue
        parts.append(pd.DataFrame({"mz": mz[ok], "dev": ppm[ok] - float(np.median(ppm[ok]))}))
    half = float(K_SIGMA) * float(sigma)
    out = {"sigma": float(sigma), "k_sigma": float(K_SIGMA), "half_window": round(half, 4), "n_rows": 0,
           "n_files": len(parts), "bins": {}, "worst_bin": None, "warnings": [], "outside_frac": None,
           "bin_min_rows": FLAT_BIN_MIN, "bin_scatter": {}, "scatter_max_ratio": RECV_X, "scatter_warnings": [],
           "not_read": {"n_files": len(skipped), "files": skipped, "centre": FLAT_NOT_READ_CENTRE}}
    if not parts:
        return out
    d = pd.concat(parts, ignore_index=True)
    d["out"] = np.abs(d["dev"].to_numpy()) > half
    out["n_rows"] = int(len(d))
    out["outside_frac"] = round(float(d["out"].mean()), 5)
    edges = list(FLAT_BIN_EDGES)
    labels = [f"({edges[i]:g}, {edges[i + 1]:g}]" for i in range(len(edges) - 1)]
    b = pd.cut(d["mz"], edges, labels=labels)
    g = d.groupby(b, observed=True)["dev"].agg(["size", "median"])
    g["scatter"] = d.groupby(b, observed=True)["dev"].agg(lambda x: 1.4826 * float(np.median(np.abs(x - np.median(x)))))
    g["outside"] = d.groupby(b, observed=True)["out"].mean()
    g = g[g["size"] >= FLAT_BIN_MIN]
    out["bins"] = {str(k): [int(r["size"]), round(float(r["median"]), 4)] for k, r in g.iterrows()}
    if len(g):
        worst = g["median"].abs().idxmax()
        out["worst_bin"] = [str(worst), round(float(g.loc[worst, "median"]), 4)]
    out["warnings"] = [{"bin": str(k), "median": round(float(r["median"]), 4), "n": int(r["size"])}
                       for k, r in g.iterrows() if abs(float(r["median"])) > float(sigma)]
    out["bin_scatter"] = {str(k): {"scatter": round(float(r["scatter"]), 4), "outside_frac": round(float(r["outside"]), 5)}
                          for k, r in g.iterrows()}
    out["scatter_warnings"] = [{"bin": str(k), "scatter": round(float(r["scatter"]), 4), "n": int(r["size"]),
                                "outside_frac": round(float(r["outside"]), 5)}
                               for k, r in g.iterrows() if float(r["scatter"]) > RECV_X * float(sigma)]
    return out


def flatness_text(fl: dict) -> list:
    """The run-log lines of a flatness reading (`flatness`)."""
    head = (f"flatness of the receiving files' Assigned rows about their own centres ({fl.get('n_rows')} rows in "
            f"{fl.get('n_files')} files): {100 * float(fl['outside_frac']):.1f} % outside +-{fl.get('half_window')} "
            f"ppm; worst bin {fl.get('worst_bin')}" if fl.get("outside_frac") is not None
            else "flatness: no receiving file holds enough Assigned rows to read")
    nr = fl.get("not_read") or {}
    lines = [head]
    if nr.get("n_files"):
        lines.append(f"flatness: {nr['n_files']} lent file(s) not read (fewer than {CP.CENTRE_MIN_ROWS} Assigned M0 "
                     f"rows); their centre is the calibration json's mu")
    lines += [f"WARNING: m/z bin {w['bin']}: median {w['median']:+.3f} ppm off the file centres over "
              f"{w['n']} rows, beyond the lent width {fl.get('sigma'):.3f} ppm (the axis is not flat there; "
              "a warning only, no level moves)" for w in fl.get("warnings") or []]
    lines += [f"SCATTER WARNING: m/z bin {w['bin']}: robust scatter {w['scatter']:.3f} ppm about the file centres "
              f"over {w['n']} rows, beyond {fl.get('scatter_max_ratio')}x the lent width {fl.get('sigma'):.3f} ppm "
              "(rows wider than the lent window; a warning only, no level moves)"
              for w in fl.get("scatter_warnings") or []]
    return lines


def choose(record: dict | None, *, reagent, polarity, instrument_class, scan_range, days,
           lent_ok: bool = False, recv: dict | None = None,
           detail: dict | None = None, force: bool = False,
           receiver_pairs=None) -> tuple[str | None, str | None]:
    """(source, reason) a batch reads a calibration json as: (CAL_SOURCE_CAMPAIGN
    | CAL_SOURCE_LENT, None) or (None, why not) -- module note. `recv`: the
    batch's own core scatter (`receiving_scatter`), read only by a lent window's
    transfer check; `detail` (a dict) receives that check's record. `force`
    (FORCE_FLAG): a same-reagent lent window whose transfer check refuses is lent
    all the same when the json's core agrees with its header (`content_check`);
    `detail` then also holds `overridden`, `overridden_by`, the check's `verdict`,
    the conditions it `failed`, `ratio_measured` and `content_check` (`content_record`,
    with the overlap of the json's core with `receiver_pairs`, the receiving files'
    Assigned readings, when given). Every other branch is as without it; across
    reagents the force never applies."""
    if not record:
        return None, None
    tag = f"the calibration json {str(record.get('_sha256') or '')[:12]}".rstrip()
    if not record.get("usable"):
        return None, f"{tag} is not usable: {record.get('reason')}"
    if record.get("polarity") != polarity:
        return None, f"{tag} is of polarity {record.get('polarity')!r}, the batch {polarity!r}"
    if instrument_class is None or record.get("instrument_class") != instrument_class:
        return None, (f"{tag} is of instrument class {record.get('instrument_class')!r}, the batch "
                      f"{instrument_class!r}")

    def _lent(what, *, forceable):
        why, det = transfer(record, recv)
        if detail is not None:
            detail.update(det)
        if not why:
            return T.CAL_SOURCE_LENT, None
        if not force:
            return None, f"{tag} ({what}) is not lent: {why}"
        if not forceable:
            return None, f"{tag} ({what}) is not lent: {why} ({FORCE_FLAG} does not apply across reagents)"
        bad = content_check(record)
        if bad:
            return None, f"{tag} ({what}) is not lent: {why}; the forced lend is refused: {bad}"
        if detail is not None:
            lend = ((record.get("width") or {}).get("per_file_raw_sigma") or {}).get("median")
            detail.update(overridden=True, overridden_by=FORCE_FLAG, verdict=why, failed=_failed(record, det),
                          ratio_measured=(round(float(det["recv_sigma"]) / float(lend), 3)
                                          if lend and det.get("recv_sigma") is not None else None),
                          content_check=content_record(record, receiver_pairs))
        return T.CAL_SOURCE_LENT, None
    if record.get("reagent") == reagent:
        # a json pooled over several scan ranges (--allow-mixed) is no one method's: at most lent, transfer-checked
        if scan_match(record.get("scan_range"), scan_range) and not record.get("scan_mixed"):
            return T.CAL_SOURCE_CAMPAIGN, None
        if record.get("scan_mixed"):
            return _lent(f"pooled over mixed scan ranges, union {record.get('scan_range')}", forceable=True)
        return _lent(f"scan range {record.get('scan_range')}, the batch {scan_range}", forceable=True)
    across = f" ({FORCE_FLAG} does not apply across reagents)" if force else ""
    if not lent_ok:
        return None, (f"{tag} is of reagent {record.get('reagent')!r}, the batch {reagent!r}: lending across "
                      "reagents needs --tier-calibration-lent" + across)
    if not _days_overlap(record.get("days"), days):
        return None, (f"{tag} (reagent {record.get('reagent')!r}) covers days {record.get('days')}, the batch "
                      f"{days}: lending across reagents needs the same days" + across)
    return _lent(f"reagent {record.get('reagent')!r}", forceable=False)


def as_pool(record: dict, source: str, *, abs_floor_mda: float = MC.ABS_FLOOR_MDA) -> CP.Pool:
    """The calpool.Pool a json lends as `source` (its width about the json's centre;
    calpool.lent_calibration centres it on each file's own Assigned rows)."""
    w = record["width"]
    c = record.get("core") or {}
    return CP.Pool(cal=T._Cal(float(w["mu"]), float(w["sigma"]), abs_floor_mda=abs_floor_mda, source=source),
                   n_ions=int(c.get("n_ions") or 0), n_files=int(c.get("n_files") or 0),
                   n_files_read=int(c.get("n_files_read") or 0), source=source)


def levels_record(per_stats: list, record: dict | None, *, used_as: str | None, reason: str | None,
                  lent_flag: bool, forced: bool = False, flatness: dict | None = None) -> dict:
    """batch_summary `levels_calibration`: the batch's weakest file source in one
    word (`source`), the files per source, and the calibration json's descriptor
    with how the batch read it (`as`: campaign / lent / None, `reason`). A forced
    lend (FORCE_FLAG; `forced` True) adds `forced` True and its `flatness` reading;
    no other read carries either key."""
    words = (T.CAL_SOURCE_PER_FILE, T.CAL_SOURCE_POOLED, T.CAL_SOURCE_CAMPAIGN, T.CAL_SOURCE_LENT,
             T.CAL_SOURCE_NONE)
    files = {k: sum(1 for x in per_stats if x.get("tier_calibration") == k) for k in words}
    seen = {x.get("tier_calibration") for x in per_stats} - {None}
    src = next((w for w in reversed(words) if w in seen), None)
    file = None
    if record is not None:
        file = dict(descriptor(record), used=bool(used_as) and bool(files.get(used_as)), read_as=used_as,
                    reason=reason, lent_flag=bool(lent_flag))
        if forced:
            file.update(forced=True, flatness=flatness)
    return {"source": src, "files": files, "file": file}


# ---------------------------------------------------------------------------
# the offline re-level
# ---------------------------------------------------------------------------
def lend_to_summary(summary: dict, per_file: dict, record: dict | None, *, lent_ok: bool,
                    facts: dict, force: bool = False) -> tuple[dict, str | None, str | None, dict]:
    """A finished run's batch summary with the json's window lent to every file
    that calibrated neither alone nor on the batch's pool (stats `degeneracy_cal`
    null): `degeneracy_cal` the lent width about the file's own centre (the
    median ppm error of its Assigned M0 rows, on the batch axis model's carried
    scale, when it has CENTRE_MIN_ROWS of them), `tier_calibration` the source.
    `facts`: reagent, polarity, instrument_class, scan_range, days of the run.
    `force` (FORCE_FLAG): `choose` force=True -- only when some file needs the json
    (no file without a calibration of its own: the force is not applied, and the
    record reads as without the flag); a forced lend also sets facts["forced"] True
    and facts["flatness"] (`flatness` on the files it lends to), and its content
    record holds the json core's overlap with those files' Assigned readings.
    Returns (summary copy, source | None, reason | None, {sid: centre word})."""
    out = copy.deepcopy(summary)
    uncal = {st.get("sample_id"): per_file[st.get("sample_id")] for st in out.get("per_file") or []
             if "degeneracy_cal" in st and st["degeneracy_cal"] is None and st.get("sample_id") in per_file}
    recv = receiving_scatter(uncal, reagent=facts.get("reagent"),
                             polarity="positive" if facts.get("polarity") == "+" else "negative",
                             carry=(summary.get("mass_axis") or {}).get("edge_carry"),
                             exclude_mz=_shadow_lines(facts["path"]) if facts.get("path") else ()) if record else None
    det: dict = {}
    src, why = choose(record, lent_ok=lent_ok, recv=recv, detail=det,
                      **({"force": True, "receiver_pairs": assigned_pairs(uncal)} if force and uncal else {}),
                      **{k: facts.get(k) for k in ("reagent", "polarity", "instrument_class", "scan_range", "days")})
    facts["transfer"] = det or None
    centres = {}
    if src is None:
        return out, None, why, centres
    pool = as_pool(record, src)
    carry = (summary.get("mass_axis") or {}).get("edge_carry")
    if det.get("overridden"):
        facts["forced"] = True
        facts["flatness"] = flatness(uncal, sigma=float(record["width"]["sigma"]), carry=carry)
    for st in out.get("per_file") or []:
        sid = st.get("sample_id")
        if "degeneracy_cal" not in st or st["degeneracy_cal"] is not None or sid not in per_file:
            continue
        led = per_file[sid]
        m0 = led[(led["role"] == L.ROLE_M0) & (led["tier"].astype(str) == T.TIER_ASSIGNED)]
        ppm = pd.to_numeric(m0["ppm_error"], errors="coerce")
        if carry:
            ppm = ppm - MC.edge_carry_at(carry, pd.to_numeric(m0["mz"], errors="coerce").to_numpy(dtype=float))
        cal, centre = CP.lent_calibration(pool, ppm)
        st["degeneracy_cal"] = {"mu": float(cal[0]), "sigma": float(cal[1])}
        st["tier_calibration"] = src
        centres[sid] = centre
    return out, src, why, centres


#: what a re-level does to the tier stage (`relevel.tier_stage`): nothing -- the tiers,
#: and the per-file isotope-guard records, of a re-levelled dir are the source run's
TIER_STAGE_NOT_RERUN = "not re-run"


#: relevel.level_options_retired[k]["how"] of a retired option the run recorded (any value: no rule ever read it)
RETIRED_DROPPED = "dropped (retired: no rule read it, so the recorded value never changed a level)"


def _recorded_level_options(summ: dict, options: dict | None = None) -> tuple[dict, dict, dict]:
    """A run's recorded level options and a relevel's override ``options`` checked together before a relevel uses
    them: ``(recorded, retired, given)``. A retired option the run recorded (naming.RETIRED_OPTIONS) is dropped
    WHATEVER its value, and recorded in ``retired`` ({k: {recorded, how}}; the relevel record and manifest
    level_options_retired, a log line): no rule ever read it. Every other problem is refused in ONE CalibrationError
    naming all of them (naming.option_problems against the one table): recorded options that are not a mapping, a
    recorded key the levels do not know, a recorded value not as naming.options writes it (a value the recorded run
    read as something else; an override of that option replaces it and so passes), and in the override an unknown
    key, a retired option or a refused value. ``given``: the override, normalised as it is recorded."""
    from peaky.assignment.levels import naming as NM
    raw = (summ or {}).get("level_options")
    probs = []
    if raw is not None and not isinstance(raw, dict):
        probs.append(f"recorded: level_options {raw!r} is not a mapping of option -> value")
        raw = {}
    lo0 = dict(raw or {})
    retired = {k: {"recorded": lo0.pop(k), "how": RETIRED_DROPPED} for k in NM.RETIRED_OPTIONS if k in lo0}
    over = dict(options or {})
    probs += ["recorded: " + p for p in NM.option_problems({k: v for k, v in lo0.items() if k not in over},
                                                           recorded=True)]
    probs += ["given: " + p for p in NM.option_problems(over)]
    if probs:
        raise CalibrationError("level options refused: " + "; ".join(probs))
    return lo0, retired, NM.normalised(over)


def _log_retired(rec: dict, retired: dict, log) -> None:
    """rec["level_options_retired"] and the log line, when the run recorded a retired option (dropped)."""
    if retired:
        rec["level_options_retired"] = retired
        log("[relevel] recorded retired level option(s) dropped (no rule read them): " + ", ".join(
            f"{k}={v['recorded']!r}" for k, v in retired.items()))


def universe_for_relevel(summ: dict, *, spec: str | None = None, roles_path: str | None = None,
                         options: dict | None = None) -> dict:
    """The universe, roles and level options a relevel uses, set into
    levels.universe.CONFIG. Roles: ``roles_path`` (flag) > the run's recorded roles_toml (its sha256 must match; the
    universe record's, else list_roles.universe_roles) >
    refused when only a sha was recorded > the committed defaults. Universe: ``spec`` > the run's recorded version
    (refused when not installed) > the newest installed build. Options: the recorded ones, ``options`` over them
    (each override recorded). Returns the record for batch_summary / the relevel block."""
    import hashlib

    from peaky.assignment.levels import naming as NM
    from peaky.assignment.levels import universe as UV
    from peaky.lists.universe import schema as SCH
    # the level options first, before any roles or universe read: every problem of the recorded ones and the
    # override named at once; a recorded retired option dropped, whatever its value
    lo0, retired, given = _recorded_level_options(summ, options)
    rec = (summ or {}).get("universe") or None
    # the roles the levels were made with: the universe record's, else (no universe was installed) the ones the run
    # assigned with (list_roles.universe_roles) -- a run assigned with --universe-roles keeps them
    rrec = rec if (rec and (rec.get("roles_toml") or rec.get("roles_sha256"))) else \
        (((summ or {}).get("list_roles") or {}).get("universe_roles") or None)
    if roles_path:
        roles = SCH.load(roles_path, how="flag")
    elif rrec and rrec.get("roles_toml"):
        if hashlib.sha256(rrec["roles_toml"].encode()).hexdigest() != rrec.get("roles_sha256"):
            raise CalibrationError("recorded roles damaged (roles_toml sha256 mismatch): give --universe-roles")
        roles = SCH.from_toml_text(rrec["roles_toml"], how="recorded")
    elif rrec and rrec.get("roles_sha256"):
        raise CalibrationError("the run recorded a roles sha256 without its content: give --universe-roles")
    else:
        roles = SCH.load(how="default")
    recorded = (rec or {}).get("version")
    lo = NM.options({**lo0, **given})
    overrides = {k: {"recorded": lo0.get(k), "now": v} for k, v in given.items() if lo0.get(k) != v}
    # a run recorded before an option existed carries no value for it: the relevel takes the default, and says so
    defaulted = {k: lo[k] for k in sorted(NM.LEVEL_OPTIONS_DEFAULT) if k not in lo0 and k not in given}
    try:
        UV.configure(spec=spec, roles=roles, options=lo, recorded=None if spec else recorded)
        uv = UV.configured(())
    except (FileNotFoundError, SCH.RolesError, UV.LevelOptionsError) as e:   # RolesError: the licence rule
        raise CalibrationError(str(e)) from e
    how = "flag" if spec else ("recorded" if recorded else "newest-local")
    return {"universe": (dict(uv.record(), how=how) if uv is not None else None), "roles_how": roles.how,
            "roles_sha256": roles.sha256, "level_options": lo, "level_option_overrides": overrides,
            "level_options_defaulted": defaulted, "level_options_retired": retired}


def _log_defaulted(uvrec: dict, log) -> None:
    """The relevel's log line naming every level option the run did not record and the default it took (none: no
    line)."""
    d = uvrec.get("level_options_defaulted") or {}
    if d:
        log("[relevel] level option(s) the run did not record, read at the default: "
            + ", ".join(f"{k}={v}" for k, v in d.items()))


# ---------------------------------------------------------------------------
# the run's partner (--corroborate): what its levels read beside its own files
# ---------------------------------------------------------------------------
#: batch_summary evidence_levels keys that describe the run's --corroborate sources and the partners its levels
#: read (assign_batch.run): a relevel that does not re-attach the partner moves them under PARTNER_AS_RUN_KEY.
#: n_corroborate and cross_set_strict stay at the top level: they describe the run's merge vote, which a relevel
#: never re-runs (the tiers of the dir are the run's), and pipeline._switch_record reads cross_set_strict there
PARTNER_RECORD_KEYS = ("cross_source", "partners", "same_air")
#: where a relevel without the partner keeps the run's own partner record (never at the top level, as if applied)
PARTNER_AS_RUN_KEY = "partner_record_of_run"
PARTNER_AS_RUN_NOTE = ("the run's own record of its --corroborate sources: its merge vote read them (the tiers of "
                       "this dir are the run's, and n_corroborate / cross_set_strict beside this block describe that "
                       "vote); this relevel did not re-attach the partner to the levels")
#: what the levels lose when the partner is not re-attached and the run's record does not say which partner it was
#: (partner_not_applied names only what the record holds)
PARTNER_NOT_APPLIED = ("the same-air cross fact, the TOF axis span registered on the partner's anchors and any "
                       "other-source partners are not applied")
#: the relevel flags: a partner run dir that replaces the recorded one (moved), and a relevel without the partner
PARTNER_FLAG = "--partner"
WITHOUT_PARTNER_FLAG = "--without-partner"
#: evidence_levels key of a relevel whose --partner replaced the recorded sources: the run dirs its levels read
#: (cross_source stays the run's list: the merge vote, whose tiers the dir keeps, read that one)
PARTNER_SOURCES_KEY = "partner_sources"
PARTNER_WHY_WITHOUT = f"{WITHOUT_PARTNER_FLAG} given"
PARTNER_WHY_GAVE_NOTHING = ("the partner run dir(s) gave the levels neither a same-air partner nor other-source "
                            "partners (the [assign_batch] --corroborate log lines say why)")


def _run_args_corroborate(run_dir: str) -> list | None:
    """The --corroborate sources of the run's readable argument copy (replay/run_args.json kwargs.corroborate);
    None when there is no such copy or it names no path list."""
    p = os.path.join(run_dir, "replay", "run_args.json")
    try:
        with open(p) as fh:
            kw = (json.load(fh) or {}).get("kwargs") or {}
    except (OSError, ValueError, AttributeError):
        return None
    c = kw.get("corroborate") if isinstance(kw, dict) else None
    return list(c) if isinstance(c, (list, tuple)) else None


def _base(path: str) -> str:
    return os.path.basename(os.path.expanduser(str(path).rstrip("/")))


def _source_name(path: str) -> str:
    """A --corroborate source's name as the batch keys it (evidence_levels.partners, same_air.partner): the name of
    the run dir it resolves to (assign_batch._run_dir_of: the dir itself, or the one run an out dir holds), else
    the name of the path as given (a source no longer here)."""
    from peaky.batch.assign_batch import _run_dir_of
    return _base(_run_dir_of(path) or path)


def _may_be_partner(path: str) -> bool:
    """A source that can have given the levels a partner: not a file and not named as a ledger CSV (a ledger CSV
    feeds the merge vote only). A path no longer here counts, so a moved partner run dir is still named."""
    p = os.path.expanduser(str(path).rstrip("/"))
    return not os.path.isfile(p) and not p.lower().endswith((".csv", ".csv.gz"))


def recorded_partner(run_dir: str, summary: dict) -> dict | None:
    """The partner the run's LEVELS read, from the run's own record; None when they read none.

    The sources: batch_summary ``evidence_levels.cross_source`` (the --corroborate paths as the batch took them),
    else -- a run whose summary has no such key -- ``replay/run_args.json`` kwargs.corroborate. A source counts as
    the levels' partner when the summary names it as one: its run dir's name in ``evidence_levels.partners`` with at
    least one neutral (other-source partners), or as ``evidence_levels.same_air.partner`` (a TOF's same-air
    partner); names are matched on the run dir each source resolves to (`_source_name`), as the batch keys them. A
    summary that records neither key (a run made before the batch recorded them, or the run_args.json copy) counts
    every source that can be a run dir (`_may_be_partner`: no ledger CSV), and none when only ledger CSVs are
    left; a summary whose names match no source counts those sources (else every source). The
    dir of a relevel that did not re-attach the partner keeps the run's record under PARTNER_AS_RUN_KEY: read there.
    Returns {sources (all, in the run's order), level_sources, from, same_air (the run's record or None), partners
    (the run's counts or None)}."""
    ev = (summary or {}).get("evidence_levels") or {}
    if "cross_source" not in ev and isinstance(ev.get(PARTNER_AS_RUN_KEY), dict):
        ev = ev[PARTNER_AS_RUN_KEY]
        sources, where = ev.get("cross_source"), f"batch_summary evidence_levels.{PARTNER_AS_RUN_KEY}.cross_source"
    elif "cross_source" in ev:
        sources, where = ev.get("cross_source"), "batch_summary evidence_levels.cross_source"
    else:
        sources, where = _run_args_corroborate(run_dir), "replay/run_args.json corroborate"
    sources = [str(s) for s in (sources or []) if isinstance(s, str) and s.strip()]
    if not sources:
        return None
    sa = ev.get("same_air") if isinstance(ev.get("same_air"), dict) else None
    counts = ev.get("partners") if isinstance(ev.get("partners"), dict) else None
    if "partners" in ev or "same_air" in ev:
        names = {str(k) for k, v in (counts or {}).items() if _int_or_zero(v) > 0}
        if sa and sa.get("partner"):
            names.add(str(sa["partner"]))
        if not names:
            return None                 # recorded: the levels read no partner (a vote-only source)
        level = ([s for s in sources if _source_name(s) in names] or [s for s in sources if _may_be_partner(s)]
                 or list(sources))
    else:
        level = [s for s in sources if _may_be_partner(s)]
        if not level:
            return None                 # only ledger CSVs: they feed the merge vote, never the levels
    return {"sources": sources, "level_sources": level, "from": where, "same_air": sa, "partners": counts}


def _int_or_zero(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def partner_not_applied(rp: dict | None) -> str:
    """What the levels lose without the run's partner, from the run's record: the same-air cross fact and the
    registered axis span when it records a same-air partner, the other-source partners when it records a count
    above 0; PARTNER_NOT_APPLIED (every kind) when it records neither (a run_args.json source, an older summary)."""
    sa = (rp or {}).get("same_air")
    counts = (rp or {}).get("partners")
    parts = []
    if isinstance(sa, dict) and sa.get("partner"):
        parts.append("the same-air cross fact and the TOF axis span registered on the partner's anchors")
    if isinstance(counts, dict) and any(_int_or_zero(v) > 0 for v in counts.values()):
        parts.append("the other-source partners")
    return " and ".join(parts) + " are not applied" if parts else PARTNER_NOT_APPLIED


def partner_not_reattached(rp: dict, why: str) -> dict:
    """The note a relevel writes (batch_summary evidence_levels.same_air and relevel.partner) when the run's levels
    read a partner and the relevel's do not."""
    return {"re_attached": False, "why": why, "recorded_partner": list(rp["level_sources"]),
            "recorded_in": rp["from"], "not_applied": partner_not_applied(rp)}


def partner_warning(rp: dict, why: str) -> str:
    """The one stderr line of a relevel that does not re-attach the run's partner."""
    return (f"[relevel] WARNING the run's levels read the partner {', '.join(rp['level_sources'])} "
            f"(recorded in {rp['from']}); {why}: {partner_not_applied(rp)}, so levels that stood on them can move")


def _evidence_levels_without_partner(ev: dict, note: dict) -> dict:
    """The copied evidence_levels block of a relevel that did not re-attach the partner: the run's partner keys
    (PARTNER_RECORD_KEYS: cross_source, partners, same_air) moved under PARTNER_AS_RUN_KEY, ``same_air`` = the
    note; the merge-vote keys (n_corroborate, cross_set_strict) stay where the run wrote them. A block an earlier
    relevel already moved keeps the run's record as it stands (only the note is new)."""
    ev = dict(ev)
    if "cross_source" not in ev and isinstance(ev.get(PARTNER_AS_RUN_KEY), dict):
        ev["same_air"] = note
        return ev
    as_run = {k: ev.pop(k) for k in PARTNER_RECORD_KEYS if k in ev}
    ev[PARTNER_AS_RUN_KEY] = dict(as_run, note=PARTNER_AS_RUN_NOTE)
    ev["same_air"] = note
    return ev


def partner_plan(run_dir: str, summary: dict, *, partner=None, without_partner: bool = False) -> dict:
    """What a relevel does with the run's partner, decided before anything heavy is read: {recorded
    (`recorded_partner`), sources (the --corroborate sources to rebuild, None: none), how ('recorded' | PARTNER_FLAG
    | WITHOUT_PARTNER_FLAG | None), note (the not-re-attached note of WITHOUT_PARTNER_FLAG, else None)}.

    ``partner`` (PARTNER_FLAG, a list of run dirs): replaces the recorded sources; each must be a batch run dir.
    Without it the recorded sources are rebuilt; a recorded partner that is absent here (moved, deleted) or a dir
    that is no batch run dir raises CalibrationError naming it, unless ``without_partner``. A source that is a file
    here (a vote-only ledger CSV) is never refused: the batch read it for the merge vote only."""
    from peaky.batch.assign_batch import _run_dir_of
    given = [os.path.expanduser(str(p).rstrip("/")) for p in (partner or []) if str(p).strip()]
    if given and without_partner:
        raise CalibrationError(f"{PARTNER_FLAG} and {WITHOUT_PARTNER_FLAG} exclude each other")
    rp = recorded_partner(run_dir, summary)
    if given:
        bad = [p for p in given if _run_dir_of(p) is None]
        if bad:
            raise CalibrationError(f"{PARTNER_FLAG} {', '.join(bad)}: not a batch run dir "
                                   "(no batch_summary.json beside a per_file/ dir)")
        return {"recorded": rp, "sources": given, "how": PARTNER_FLAG, "note": None}
    if rp is None:
        return {"recorded": None, "sources": None, "how": None, "note": None}
    if without_partner:
        return {"recorded": rp, "sources": None, "how": WITHOUT_PARTNER_FLAG,
                "note": partner_not_reattached(rp, PARTNER_WHY_WITHOUT)}
    missing = [s for s in rp["level_sources"] if not os.path.exists(os.path.expanduser(s))
               or (os.path.isdir(os.path.expanduser(s)) and _run_dir_of(s) is None)]
    if missing:
        raise CalibrationError(
            f"the run's levels read the partner {', '.join(missing)} (recorded in {rp['from']}), which is not a "
            f"batch run dir here: without it the relevel does not give the run's levels ({partner_not_applied(rp)}). "
            f"Pass {PARTNER_FLAG} RUN_DIR where it has moved, or {WITHOUT_PARTNER_FLAG} to relevel without it "
            "(recorded as such)")
    return {"recorded": rp, "sources": list(rp["sources"]), "how": "recorded", "note": None}


def _run_axis_table(run_dir: str):
    """(the run's TOF probe table as the batch wrote it, its path): tables/tof_axis.csv read exactly (round_trip),
    or (None, None) when the run wrote none. The batch handed its levels this table from memory (or none: it was
    empty, or there was no axis), never a table of the run dir; the relevel hands exactly this one and turns the
    levels' own look in the run dir off (`_reattach`: axis_fallback=False)."""
    p = os.path.join(run_dir, "tables", "tof_axis.csv")
    if not os.path.isfile(p):
        return None, None
    return pd.read_csv(p, float_precision="round_trip"), p


def _partner_mismatch(rp: dict | None, same_air: dict | None, counts: dict) -> dict:
    """{field: {run, relevel}} of every field where the rebuilt partner record differs from the run's own
    (evidence_levels.same_air: partner, reagent and each key of ``registered`` -- n_anchors, n_used, last_before,
    last_after, anchors; evidence_levels.partners: each source's count). {} when they agree or there is no record.
    A same_air record an earlier re-attach wrote keeps the run's own as ``run_record``: compared with that."""
    if rp is None:
        return {}
    out = {}

    def diff(path, a, b):
        if a != b:
            out[path] = {"run": a, "relevel": b}

    run_sa = rp.get("same_air")
    if isinstance(run_sa, dict) and isinstance(run_sa.get("run_record"), dict):
        run_sa = run_sa["run_record"]
    if (run_sa is None) != (same_air is None):
        diff("same_air", None if run_sa is None else run_sa.get("partner"),
             None if same_air is None else same_air.get("partner"))
    elif run_sa is not None:
        for k in ("partner", "reagent"):
            diff(f"same_air.{k}", run_sa.get(k), same_air.get(k))
        ra, rb = run_sa.get("registered"), same_air.get("registered")
        if (ra is None) != (rb is None):
            diff("same_air.registered", ra, rb)
        elif ra is not None:
            for k in sorted(set(ra) | set(rb)):
                diff(f"same_air.registered.{k}", ra.get(k), rb.get(k))
    run_counts = rp.get("partners")
    if run_counts is not None:
        for k in sorted(set(map(str, run_counts)) | set(map(str, counts))):
            diff(f"partners.{k}", run_counts.get(k), counts.get(k))
    return out


def _mismatch_text(m: dict) -> str:
    return "; ".join(f"{k}: run {v['run']!r}, relevel {v['relevel']!r}" for k, v in m.items())


def _reattach(src, run_dir: str, plan: dict, *, log=print):
    """(levels, the relevel's partner record): the sources rebuilt exactly as the batch rebuilds them
    (assign_batch._corroborate_partners), the levels handed partners / same_air / the run's probe table
    (`_run_axis_table`, read only for a same-air partner; no look in the run dir for another table: the batch had
    none), and the rebuilt record set beside the run's (`_partner_mismatch`). The registration
    replaces mass_axis.tof_axis in the summary the levels read: as in the batch, that is a private copy, and the
    written summary keeps the run's axis. A rebuild that gives the levels nothing returns the not-re-attached note
    (with the mismatch)."""
    from peaky.assignment import evidence as EV
    from peaky.batch import assign_batch as AB
    sources = plan["sources"]
    partners, counts, same_air = AB._corroborate_partners(sources, log=log)
    table, table_path = _run_axis_table(run_dir) if same_air is not None else (None, None)
    if same_air is not None:
        src.inputs.summary = copy.deepcopy(src.inputs.summary)
    levels = EV.level_source(src, partners=partners or None, same_air=same_air, axis_table=table,
                             axis_fallback=False)
    klass = src.instrument()[0]
    reg = (((src.summary.get("mass_axis") or {}).get("tof_axis") or {}).get("registered")
           if same_air is not None else None)
    sa_rec = ({"partner": same_air.name, "reagent": same_air.reagent, "registered": reg}
              if same_air is not None and klass == "tof" else None)
    rp = plan["recorded"]
    mismatch = _partner_mismatch(rp, sa_rec, counts)
    if not (partners or sa_rec is not None):
        note = (partner_not_reattached(rp, PARTNER_WHY_GAVE_NOTHING) if rp is not None else
                {"re_attached": False, "why": PARTNER_WHY_GAVE_NOTHING, "recorded_partner": None, "recorded_in": None,
                 "not_applied": None})          # the run's levels read no partner: nothing of the run's is lost
        note.update(how=plan["how"], sources=list(sources), mismatch=mismatch)
        log(f"[relevel] partner NOT re-attached: {PARTNER_WHY_GAVE_NOTHING}")
        return levels, note
    out = {"re_attached": True, "how": plan["how"], "sources": list(sources),
           "recorded_partner": None if rp is None else list(rp["level_sources"]),
           "recorded_in": None if rp is None else rp["from"],
           "same_air": sa_rec, "partners": counts, "axis_table": table_path,
           "matches_run": None if rp is None else not mismatch, "mismatch": mismatch}
    log(f"[relevel] partner re-attached ({plan['how']}): {', '.join(sources)}"
        + (f"; same-air {sa_rec['partner']}, registration {reg}" if sa_rec else "")
        + (f"; other-source partners {counts}" if partners else "")
        + ("" if rp is None else ("; matches the run's record" if not mismatch
                                  else f"; DIFFERS from the run's record: {_mismatch_text(mismatch)}")))
    return levels, out


def _run_same_air(sa) -> dict | None:
    """The run's own same-air record {partner, reagent, registered} in an evidence_levels.same_air value: its
    ``run_record`` when an earlier re-attach wrote one, the value itself when it names a partner, else None (a
    not-re-attached note, no partner)."""
    if not isinstance(sa, dict):
        return None
    if isinstance(sa.get("run_record"), dict):
        return sa["run_record"]
    return {k: sa.get(k) for k in ("partner", "reagent", "registered")} if sa.get("partner") else None


def _evidence_levels_reattached(ev: dict, prec: dict) -> dict:
    """The copied evidence_levels block of a relevel that re-attached the partner: partners and same_air are the
    rebuilt ones (same_air with ``re_attached``, ``matches_run``, any ``mismatch`` and ``run_record``: the run's own
    {partner, reagent, registered}, kept through later relevels). cross_source, n_corroborate and cross_set_strict
    stay the run's: they describe its merge vote, whose tiers this dir keeps (a block an earlier relevel moved under
    PARTNER_AS_RUN_KEY is put back). A --partner relevel records the run dirs its levels read under
    PARTNER_SOURCES_KEY."""
    ev = dict(ev)
    run_sa = ev.get("same_air")
    old = ev.pop(PARTNER_AS_RUN_KEY, None)
    if isinstance(old, dict):
        run_sa = old.get("same_air")
        for k in ("cross_source", "n_corroborate", "cross_set_strict"):
            if k in old and k not in ev:
                ev[k] = old[k]
    if "cross_source" not in ev and prec.get("how") != PARTNER_FLAG:
        ev["cross_source"] = list(prec["sources"])      # the run_args.json copy: the sources its vote read
    if prec.get("how") == PARTNER_FLAG:
        ev[PARTNER_SOURCES_KEY] = list(prec["sources"])
    else:
        ev.pop(PARTNER_SOURCES_KEY, None)
    ev["partners"] = prec["partners"]
    sa = prec["same_air"]
    run_record = _run_same_air(run_sa)
    ev["same_air"] = (dict(sa, re_attached=True, matches_run=prec["matches_run"],
                           **({"mismatch": prec["mismatch"]} if prec["mismatch"] else {}),
                           **({"run_record": run_record} if run_record is not None else {}))
                      if sa is not None else None)
    return ev


#: relevel.hc0.refused of a relevel that never read the HC0 table: ``relevel --names-only`` computes no levels
#: and loads no HC0 table (memory-light); a full relevel whose levels stopped before the HC0 step (an instrument the
#: levels do not assess, no committed pair, no run window) did not read it either
HC0_NOT_READ_NAMES_ONLY = "not read (names-only)"
HC0_NOT_READ_LEVELS = "not read (the levels stopped before the HC0 step)"


def _levels_hc0(src):
    """The HC0 table the relevel's levels read (levels.source.prepared records it on the source as ``hc0_read``: a
    levels.hc0.Table, or None when the run has none), or HC0_NOT_READ_LEVELS when the levels never reached that step.
    A table the levels could not load (another run's key) raised there, before any record is written."""
    return src.hc0_read if hasattr(src, "hc0_read") else HC0_NOT_READ_LEVELS


def _relevel_tables(run_dir: str, out_dir: str, levels: pd.DataFrame, merged, hc0_table: str | None, *, hc0,
                    log=print) -> dict:
    """The relevel's run-identity copy, HC0 tables and tables/list_membership.csv. ``hc0``: the HC0
    table the levels read (`_levels_hc0`: a levels.hc0.Table, None for none) or a str saying why none was read
    (HC0_NOT_READ_NAMES_ONLY, HC0_NOT_READ_LEVELS); the record's ``refused`` is that table's load refusal (null:
    loaded) or that str, never a second load."""
    import shutil

    from peaky.assignment.levels import naming as NM
    from peaky.assignment.levels import universe as UV
    from peaky.reporting import run_identity as RID
    out = {"copied": []}
    try:
        out.update(RID.copy_for_relevel(run_dir, out_dir))
        out["copied"].append(RID.IDENTITY_FILE)
    except RID.NoIdentity:
        out["run_key"] = None
    for f in ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv"):
        src = os.path.join(hc0_table, f) if hc0_table else os.path.join(run_dir, "tables", f)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out_dir, "tables", f))
            out["copied"].append(f"tables/{f}")
    rd = hc0_table or os.path.join(run_dir, "tables")
    if os.path.isfile(os.path.join(rd, "hc0_verdicts.json")):
        # the table the levels read (--hc0-table, else the run dir's own: in-run, or a retro table placed there):
        # its sidecar's own builder, where it came from, its sha256 and the refusal the levels loaded it with (null:
        # loaded), or why it was not read
        try:
            with open(os.path.join(rd, "hc0_verdicts.json")) as fh:
                builder = json.load(fh).get("builder")
        except (OSError, ValueError):
            builder = None
        out["hc0"] = {"path": os.path.abspath(rd), "builder": builder,
                      "from": "--hc0-table" if hc0_table else "run dir",
                      "sha256": sha256_file(os.path.join(rd, "hc0_verdicts.json")),
                      "refused": (hc0 if isinstance(hc0, str) else (hc0.refused or None) if hc0 is not None else None)}
    uv = UV.configured(levels["neutral_formula"].astype(str)) if len(levels) else None
    mt = NM.membership_table(levels, uv, merged)
    if mt is not None:
        mt.to_csv(os.path.join(out_dir, "tables", "list_membership.csv"), index=False)
    return out


def relevel_run(run_dir: str, record: dict | None, *, out_dir: str, lent_ok: bool = False, force: bool = False,
                log=print, universe: str | None = None, universe_roles: str | None = None,
                level_options: dict | None = None, hc0_table: str | None = None, partner=None,
                without_partner: bool = False) -> dict:
    """Re-level a finished batch run dir with a calibration json (or none: the
    run's own windows) WITHOUT re-assigning (module note). Writes `out_dir`
    (never the run dir): every top-level file of the run, merged_ledger.csv
    re-stamped, tables/evidence_levels.csv, batch_summary.json with the lent
    per-file windows, `levels_calibration`, the evidence-level counts and
    `levels_not_assessed_reason` recomputed, and `relevel` (what was done).
    The per-file ledgers are not rewritten. `force` (FORCE_FLAG): the forced
    same-reagent lend (`choose`); the record, batch_summary `levels_calibration`
    and the manifest then say so (`force_flag`, `forced`, the overridden verdict,
    the flatness warning). Returns the `relevel` record.

    The run's partner (`recorded_partner`: a --corroborate run dir its levels read) is re-attached as the batch
    attaches it (`partner_plan`, `_reattach`): the recorded sources rebuilt by assign_batch._corroborate_partners,
    the levels handed ``partners`` / ``same_air`` / ``axis_table`` (the run's tables/tof_axis.csv), the rebuilt
    record compared with the run's (``relevel.partner.mismatch``; a mismatch also warns on stderr). ``partner``
    (PARTNER_FLAG): run dirs that replace the recorded sources (a moved partner). A recorded partner that is absent
    here, or a dir that holds no run, REFUSES (a ledger CSV never does), unless ``without_partner``
    (WITHOUT_PARTNER_FLAG): then the relevel says it did not re-attach it -- one WARNING line on stderr,
    ``relevel.partner`` and batch_summary ``evidence_levels.same_air`` = the note (`partner_not_reattached`), and
    the run's own partner keys (PARTNER_RECORD_KEYS) moved under ``evidence_levels.partner_record_of_run``, never
    carried as if applied. ``partner`` on a run whose levels read
    no partner warns that it adds one. A run without a partner and no ``partner``: nothing of this is read or
    written."""
    import shutil
    import sys

    from peaky.assignment import evidence as EV
    run_dir = os.path.expanduser(str(run_dir).rstrip("/"))
    out_dir = os.path.expanduser(str(out_dir).rstrip("/"))
    if os.path.abspath(out_dir) == os.path.abspath(run_dir):
        raise CalibrationError("the re-level writes a new dir, never the run dir itself")
    sp = os.path.join(run_dir, "batch_summary.json")
    if not os.path.isfile(sp):          # run_facts' own refusal, before any partner record is read
        raise CalibrationError(f"{run_dir}: no batch_summary.json (not a finished batch run dir)")
    with open(sp) as fh:
        summ_rec = json.load(fh)
    plan = partner_plan(run_dir, summ_rec, partner=partner,
                        without_partner=without_partner)     # refuses before anything heavy is read
    facts = run_facts(run_dir)
    src = EV.source_from_run_dir(run_dir)      # its per-file ledgers as the batch's levels read them (merge view)
    summ0 = src.inputs.summary
    partner_note = plan["note"]
    if partner_note is not None:
        print(partner_warning(plan["recorded"], partner_note["why"]), file=sys.stderr)
    uvrec = universe_for_relevel(summ0, spec=universe, roles_path=universe_roles, options=level_options)
    _log_defaulted(uvrec, log)
    if hc0_table:
        src.hc0_dir = hc0_table
    summ, used, why, centres = lend_to_summary(summ0, _lend_ledgers(run_dir, summ0, src.per_file, record), record,
                                               lent_ok=lent_ok, facts=facts, **({"force": True} if force else {}))
    src.inputs.summary = summ
    log(f"[relevel] {facts['dir']}: " + (f"{len(centres)} file(s) lent the window as {used} "
                                         f"(centres: {sorted(set(centres.values()))})" if used
                                         else f"no window lent ({why or 'no calibration json'})"))
    forced = bool(facts.get("forced"))
    if forced:
        log(f"[relevel] FORCED ({FORCE_FLAG}): the transfer check refused and is overridden: "
            f"{(facts.get('transfer') or {}).get('verdict')}")
        for line in flatness_text(facts.get("flatness") or {}):
            log(f"[relevel] {line}")
    if plan["sources"] is not None:
        levels, partner_rec = _reattach(src, run_dir, plan, log=log)
        if not partner_rec["re_attached"] and plan["recorded"] is not None:
            partner_note = partner_rec
            print(partner_warning(plan["recorded"], partner_rec["why"]), file=sys.stderr)
        elif not partner_rec["re_attached"]:
            print(f"[relevel] WARNING {PARTNER_FLAG} {', '.join(plan['sources'])}: {PARTNER_WHY_GAVE_NOTHING}; the "
                  "run's levels read no partner either, so nothing is re-attached", file=sys.stderr)
        elif plan["recorded"] is None:
            print(f"[relevel] WARNING the run's levels read no partner; this relevel adds one ({PARTNER_FLAG} "
                  f"{', '.join(plan['sources'])}), so its levels are not the run's", file=sys.stderr)
        if partner_rec["re_attached"] and partner_rec["mismatch"]:
            print(f"[relevel] WARNING the re-attached partner differs from the run's record: "
                  f"{_mismatch_text(partner_rec['mismatch'])}", file=sys.stderr)
    else:
        partner_rec = None
        levels = EV.level_source(src)
    # the merged ledger re-stamped on an exact (round-trip) read of the run's own: the
    # level columns are the new ones, every other column keeps the run's bytes (the
    # level inputs above read the CSVs as the batch reads them)
    mp = os.path.join(run_dir, "merged_ledger.csv")
    merged = (EV.stamp_merged(pd.read_csv(mp, low_memory=False, float_precision="round_trip"), levels)
              if src.inputs.merged is not None and os.path.isfile(mp) else None)
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    for f in os.listdir(run_dir):
        p = os.path.join(run_dir, f)
        if os.path.isfile(p) and f not in ("merged_ledger.csv", "batch_summary.json"):
            shutil.copy2(p, os.path.join(out_dir, f))
    # as the batch writes it: the final merged tier of each reading beside its pooled tier (merged_tier)
    from peaky.batch.assign_batch import final_levels_table
    final_levels_table(EV.for_output(levels), {}, merged)[0].to_csv(
        os.path.join(out_dir, "tables", "evidence_levels.csv"), index=False)
    if merged is not None:
        merged.to_csv(os.path.join(out_dir, "merged_ledger.csv"), index=False)
    na = (EV.levels_not_assessed_reason(levels["evidence"], levels["evidence_level"])
          if len(levels) and {"evidence", "evidence_level"} <= set(levels.columns) else None)
    if na and why:
        na += f" A calibration file was given and not used: {why}."
    merged_counts = {}
    if merged is not None:
        from peaky.batch.assign_batch import _claims_summary
        claims = _claims_summary(merged, levels)
        merged_counts = {"merged_M0": int(len(merged)),
                         "merged_tiers": merged["tier"].value_counts().to_dict() if len(merged) else {},
                         "merged_claims": claims["merged"]}
    rec = {"run_dir": run_dir, "calibration": descriptor(record), "lent_flag": bool(lent_ok), "read_as": used,
           "reason": why, "transfer": facts.get("transfer"), "centres": centres, "n_pairs": int(len(levels)),
           "merged_counts": merged_counts,
           # a finished run keeps no tier-time ledger: no z-tail, no degeneracy cap and no
           # isotope-contradiction guard is re-run, so the tiers are the source run's
           "tier_stage": TIER_STAGE_NOT_RERUN,
           "peaky_version": __import__("peaky").__version__}
    if force:
        rec["force_flag"] = True
    summ = dict(summ)
    summ["levels_calibration"] = levels_record(summ.get("per_file") or [], record, used_as=used, reason=why,
                                               lent_flag=lent_ok, forced=forced, flatness=facts.get("flatness"))
    if summ["levels_calibration"]["file"] is not None:
        summ["levels_calibration"]["file"]["transfer"] = facts.get("transfer")
    summ["levels_not_assessed_reason"] = na
    ev = dict(summ.get("evidence_levels") or {})
    ev["pooled"] = EV.summarize(levels["evidence_level"]) if len(levels) else {}
    if merged is not None:
        ev["merged"] = EV.summarize(merged["evidence_level"]) if len(merged) else {}
    ev["n_pairs"] = int(len(levels))
    if partner_note is not None:
        ev = _evidence_levels_without_partner(ev, partner_note)
        rec["partner"] = partner_note
    elif partner_rec is not None:
        if partner_rec["re_attached"]:
            ev = _evidence_levels_reattached(ev, partner_rec)
        rec["partner"] = partner_rec    # not re-attached (the run read no partner): the block stands as the run's
    summ["evidence_levels"] = ev
    if merged is not None:
        summ["claims"] = claims
    rec.update(_relevel_tables(run_dir, out_dir, levels, merged, hc0_table, hc0=_levels_hc0(src), log=log))
    rec.update({k: uvrec[k] for k in ("roles_how", "roles_sha256", "level_options", "level_option_overrides",
                                       "level_options_defaulted")})
    _log_retired(rec, uvrec["level_options_retired"], log)
    rec["universe"] = {k: (uvrec["universe"] or {}).get(k) for k in ("version", "how")}
    summ["universe"] = uvrec["universe"]
    summ["level_options"] = uvrec["level_options"]
    summ["relevel"] = rec
    with open(os.path.join(out_dir, "batch_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2, default=str)
    _relevel_manifest(run_dir, out_dir, record, rec)
    return rec


def _lend_ledgers(run_dir: str, summary: dict, per_file: dict, record: dict | None) -> dict:
    """The ledgers `lend_to_summary` reads: `per_file` (the levels' merge views) with every file the lend
    can reach (stats `degeneracy_cal` null) replaced by its FULL per_file/<sid>_ledger.csv, read as the
    source reads it (low_memory=False, pandas' default parser) -- the batch's calpool centres and checks a
    receiving file on its whole ledger. Without a calibration json nothing is lent: `per_file` as it is."""
    if not record:
        return per_file
    out = dict(per_file)
    for st in summary.get("per_file") or []:
        sid = st.get("sample_id")
        p = os.path.join(run_dir, "per_file", f"{sid}_ledger.csv")
        if "degeneracy_cal" in st and st["degeneracy_cal"] is None and sid in out and os.path.isfile(p):
            out[sid] = pd.read_csv(p, low_memory=False)
    return out


def _universe_columns_in_place(lv: pd.DataFrame) -> pd.DataFrame:
    """A re-named level table with its columns in the order the levels write them: the naming step's
    universe columns (levels.naming.UNIVERSE_COLUMNS, in that order) as one block right after the
    pair's record columns (neutral_formula, adduct, the scale's COLUMNS, levels.decide.RECORD_COLUMNS),
    i.e. before the window / MS2 / pair-fact / mass-axis columns that follow the record. Only the
    order moves: no column is added or dropped, no value changes."""
    from peaky.assignment.levels import decide as DC
    from peaky.assignment.levels import naming as NM
    from peaky.assignment.levels import scale as SC
    block = [c for c in NM.UNIVERSE_COLUMNS if c in lv.columns]
    if not block:
        return lv
    rest = [c for c in lv.columns if c not in block]
    record = {"neutral_formula", "adduct", *SC.COLUMNS, *DC.RECORD_COLUMNS} - set(block)
    at = max((k + 1 for k, c in enumerate(rest) if c in record), default=len(rest))
    return lv[rest[:at] + block + rest[at:]]


def rename_run(run_dir: str, *, out_dir: str, universe: str | None = None, universe_roles: str | None = None,
               level_options: dict | None = None, log=print) -> dict:
    """``relevel --names-only``: the run's levels re-named by the universe rule (levels.naming) from its own
    tables/evidence_levels.csv -- no pass B, no per-file ledger and no time series is read (memory-light). Only the
    3c-by-name step and the universe columns move; every other column keeps the run's bytes. Writes `out_dir`
    (never the run dir): every top-level file, tables/evidence_levels.csv, the merged ledger re-stamped,
    tables/list_membership.csv, batch_summary.json with `universe`, `level_options`, the evidence-level counts and
    `relevel` (mode names-only)."""
    import shutil

    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import naming as NM
    from peaky.assignment.levels import universe as UV
    run_dir = os.path.expanduser(str(run_dir).rstrip("/"))
    out_dir = os.path.expanduser(str(out_dir).rstrip("/"))
    if os.path.abspath(out_dir) == os.path.abspath(run_dir):
        raise CalibrationError("the re-level writes a new dir, never the run dir itself")
    try:
        # the given options are checked first (the partner rule's on | off, raw | cm and thresholds among them)
        asked = NM.options(level_options)
    except ValueError as e:
        raise CalibrationError(f"relevel --names-only: {e}") from e
    if asked["cluster_partner"] == "on":
        # the partner rule re-decides splits from the run's time series; a re-name reads only the level table
        raise CalibrationError("cluster_partner=on is not applied by relevel --names-only (it re-decides splits "
                               "from the time series): run a full relevel")
    with open(os.path.join(run_dir, "batch_summary.json")) as fh:
        summ = json.load(fh)
    # the recorded options and the override checked together by the one table (a recorded retired option dropped)
    lo0, _retired, given = _recorded_level_options(summ, level_options)
    # a re-name keeps the run's splits: the partner rule's options stay as the run recorded them (one given that
    # differs -- the rule turned off on a run recorded with it on, another r or threshold -- is refused)
    try:
        recorded = NM.options(lo0)
    except ValueError as e:
        raise CalibrationError(f"relevel --names-only: the run's recorded {e}") from e
    from peaky.assignment.levels import clusterpartner as _CPT
    moved = [k for k in _CPT.OPTION_KEYS if (level_options or {}).get(k) is not None and asked[k] != recorded[k]]
    if moved:
        raise CalibrationError("relevel --names-only keeps the run's splits and cannot change "
                               + ", ".join(f"{k} (recorded {recorded[k]}, asked {asked[k]})" for k in moved)
                               + ": run a full relevel")
    lp = os.path.join(run_dir, "tables", "evidence_levels.csv")
    if not os.path.isfile(lp):
        raise CalibrationError(f"{run_dir}: no tables/evidence_levels.csv to re-name")
    lv0 = pd.read_csv(lp, low_memory=False, keep_default_na=False, dtype=str)
    # label_alone_4b moves levels, not names: a re-name cannot apply it, so it never records a value the run's
    # levels were not read with (the recorded options and the override checked first, by the one table)
    was = NM.label_alone_4b(lo0)
    if NM.label_alone_4b({**lo0, **given}) != was:
        raise CalibrationError(f"{NM.LABEL_ALONE_OPTION} moves levels, not names: the run was levelled with "
                               f"{NM.LABEL_ALONE_OPTION}={'on' if was else 'off'}; relevel without --names-only "
                               "to change it")
    uvrec = universe_for_relevel(summ, spec=universe, roles_path=universe_roles, options=level_options)
    _log_defaulted(uvrec, log)
    uv = UV.configured(lv0["neutral_formula"].astype(str))
    tof = bool(len(lv0)) and "test_set" in lv0.columns and lv0["test_set"].astype(str).str.startswith("tof").any()
    lv = NM.apply(lv0.drop(columns=[c for c in NM.UNIVERSE_COLUMNS if c in lv0.columns]), uv, tof=tof,
                  opts=uvrec["level_options"])
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    for f in os.listdir(run_dir):
        p = os.path.join(run_dir, f)
        if os.path.isfile(p) and f not in ("merged_ledger.csv", "batch_summary.json"):
            shutil.copy2(p, os.path.join(out_dir, f))
    mp = os.path.join(run_dir, "merged_ledger.csv")
    merged = None
    if os.path.isfile(mp):
        merged = EV.stamp_merged(pd.read_csv(mp, low_memory=False, float_precision="round_trip"), lv)
        merged.to_csv(os.path.join(out_dir, "merged_ledger.csv"), index=False)
    # merged_tier from the merged ledger, as the full re-level writes it (a run made before the column gains it)
    # the header as the full re-level writes it: the universe columns after the record (the naming step appended
    # them last) and merged_tier placed afresh (beside `tier`), whatever the run's own table had
    from peaky.batch.assign_batch import MERGED_TIER, final_levels_table
    final_levels_table(_universe_columns_in_place(lv).drop(columns=[MERGED_TIER], errors="ignore"), {}, merged)[0] \
        .to_csv(os.path.join(out_dir, "tables", "evidence_levels.csv"), index=False)
    changed = int((lv["evidence_level"].astype(str) != lv0["evidence_level"].astype(str)).sum())
    rec = {"run_dir": run_dir, "mode": "names-only", "n_pairs": int(len(lv)), "n_level_changed": changed,
           "read_as": None, "reason": None, "peaky_version": __import__("peaky").__version__}
    rec.update(_relevel_tables(run_dir, out_dir, lv, merged, None, hc0=HC0_NOT_READ_NAMES_ONLY, log=log))
    rec.update({k: uvrec[k] for k in ("roles_how", "roles_sha256", "level_options", "level_option_overrides",
                                       "level_options_defaulted")})
    _log_retired(rec, uvrec["level_options_retired"], log)
    rec["universe"] = {k: (uvrec["universe"] or {}).get(k) for k in ("version", "how")}
    ev = dict(summ.get("evidence_levels") or {})
    ev["pooled"] = EV.summarize(lv["evidence_level"]) if len(lv) else {}
    if merged is not None:
        ev["merged"] = EV.summarize(merged["evidence_level"]) if len(merged) else {}
    summ.update(evidence_levels=ev, universe=uvrec["universe"], level_options=uvrec["level_options"], relevel=rec)
    with open(os.path.join(out_dir, "batch_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2, default=str)
    _relevel_manifest(run_dir, out_dir, None, rec)
    log(f"[relevel] names-only: {changed} pair level(s) moved of {len(lv)}")
    return rec


def _relevel_manifest(run_dir: str, out_dir: str, record: dict | None, rec: dict) -> None:
    """The re-levelled dir's run_manifest.json: the run's own (code, input, config as the
    run had them), with `input.tier_calibration` (the json's path, sha256, lent flag) when
    a json was given, `output.merged_ledger_sha1` refreshed to the re-stamped merged
    ledger (its level columns are new; every other byte is the run's), and `relevel`:
    the source run dir, the sha1 of its manifest and merged ledger, whether the ledger's
    bytes changed, the json's sha256, how it was read, `tier_stage` ("not re-run") and the
    code that re-levelled."""
    from peaky.reporting import provenance as PV
    src_m = os.path.join(run_dir, "run_manifest.json")
    try:
        man = json.load(open(src_m)) if os.path.isfile(src_m) else {}
    except (OSError, ValueError):
        man = {}
    src_led = PV.sha1_file(os.path.join(run_dir, "merged_ledger.csv"))
    new_led = PV.sha1_file(os.path.join(out_dir, "merged_ledger.csv"))
    man.setdefault("output", {})["merged_ledger_sha1"] = new_led
    # the counts read off the merged ledger, re-counted on the re-stamped one (the claims move with the levels;
    # the tiers do not, and are re-counted all the same)
    counts = man["output"].setdefault("counts", {})
    for k, v in (rec.get("merged_counts") or {}).items():
        counts[k] = v
    if record is not None:
        man.setdefault("input", {})["tier_calibration"] = {"path": record.get("_path"), "sha256": record.get("_sha256"),
                                                           "lent_flag": bool(rec.get("lent_flag"))}
        if rec.get("force_flag"):
            man["input"]["tier_calibration"]["force_flag"] = True
    if man.get("relevel"):
        # the chain is kept: the previous relevel block goes to relevel_chain
        man.setdefault("relevel_chain", []).append(man["relevel"])
    if rec.get("run_key"):
        man["root_run_key"] = man.get("root_run_key") or rec["run_key"]
    man["relevel"] = {"source_run_dir": run_dir, "source_manifest_sha1": PV.sha1_file(src_m) if os.path.isfile(src_m)
                      else None, "source_merged_ledger_sha1": src_led, "merged_ledger_sha1": new_led,
                      "merged_ledger_changed": src_led != new_led,
                      "cal_sha256": record.get("_sha256") if record is not None else None,
                      "read_as": rec.get("read_as"), "reason": rec.get("reason"), "lent_flag": rec.get("lent_flag"),
                      "tier_stage": rec.get("tier_stage"), "peaky_version": rec.get("peaky_version"),
                      "git": PV.git_info(os.path.dirname(os.path.dirname(__file__)))}
    if rec.get("force_flag"):
        man["relevel"]["force_flag"] = True
    for k in ("mode", "run_key", "universe", "roles_how", "roles_sha256", "level_options", "level_option_overrides",
              "level_options_defaulted", "level_options_retired", "copied", "hc0", "partner"):
        if k in rec:
            man["relevel"][k] = rec[k]
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=2, default=str)
