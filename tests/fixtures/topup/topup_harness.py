"""Offline pool harness for the EVIDENCE TOP-UP stage (tests/test_pool_evidence_topup.py).

A two-group synthetic Orbitrap-type pool (every id, timestamp and height synthetic), assigned by
`peaky pool`'s own code (pipeline.run_pooled_batches -> assign_batch.run) with the server and the
per-file engine stubbed. The stand-in engine commits the pool's known lines in every file it runs;
a TARGETED run (`target_windows=`) is closed by the real `targeted.finalize`, so it speaks for the
batch only on its target spans, as a real targeted run does.

The pool (`build_pool`), 12 spectra per group (a00..a11, b00..b11), 10 min apart:

* two unknown PERSISTENT lines in every spectrum (no formula: unidentified units the cover holds);
  b11 carries them 10x brighter, so b11 is the pool's highest-TIC spectrum;
* MARKER lines (no formula), each in two spectra: a03 and b05 hold two each, so the presence
  cover (k_min=2) takes exactly a03 and b05;
* line X = C10H19O6PS2 [M+H]+ (S-bearing) with its 13C and 34S lines, in 8 spectra at distinct
  S/N. The cover reads it in a03 and b05 only; its brightest unread spectrum is a01, and the
  highest-TIC spectrum b11 holds it dimmest. The engine names C7H23O5PSi4 [M+H]+ (0.05 mDa away)
  as its alternative; the spectra carry no silicon line;
* line Z = C12H22O4 [M+H]+ with its 13C line, read by the cover in a03 and b05, brightest in a06;
* line Y = C9H10O2 [M+H]+ with its 13C line in a06 only: a single-spectrum unit the residual
  stage takes a06 for (a targeted pick, targeted at Y; X and Z sit outside its merge scope);
* 20 NOISE picks per spectrum (S/N 1-3, heights 80-250 cps) at m/z no other spectrum has.

`python topup_harness.py <scratch dir>` (cut_golden) cuts the stage-off golden (golden_off/) on the tree it is run
in: the pool with evidence_topup=False, with no installed name universe and no inherited CLI switch (as the test
session runs). The golden tests compare the stage-off pool with it (`golden_differences`: byte for byte; under pandas
>= 3.1 the level table's committed_z_med may move by <= 1e-9); re-cut it only when the stage-off pool itself changes."""
from __future__ import annotations

import csv
import filecmp
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

from peaky.assignment import assign as A  # noqa: E402
from peaky.assignment import evidence as EV  # noqa: E402
from peaky.assignment import ledger as L  # noqa: E402
from peaky.assignment import targeted as TGT  # noqa: E402
from peaky.chem import chemistry as C  # noqa: E402
from peaky.io import io_mascope as IO  # noqa: E402

GROUP_COL = "sample_batch_name"
GROUPS = ("topup test grp-a", "topup test grp-b")
GOLDEN_DIR = os.path.join(HERE, "golden_off")
# run artifact -> its golden's file name (a `*_ledger.csv` name is git-ignored repo-wide)
GOLDEN_FILES = {"tables/selected_samples.csv": "selected_samples.csv",
                "selection_provenance.csv": "selection_provenance.csv",
                "merged_ledger.csv": "merged.golden.csv",
                "tables/evidence_levels.csv": "evidence_levels.csv"}
SUMMARY_GOLDEN = "batch_summary.golden.json"
T0 = pd.Timestamp("2031-05-01", tz="UTC")
RESOLVING_POWER = 200_000

X = ("C10H19O6PS2", "[M+H]+")
X_ALT = ("C7H23O5PSi4", "[M+H]+")
Z = ("C12H22O4", "[M+H]+")
Y = ("C9H10O2", "[M+H]+")
D13C, D34S = 1.003355, 1.995796
R13_X, R34_X, R13_Z, R13_Y = 0.1104, 0.0895, 0.1313, 0.0973
# line X per spectrum: (height, S/N); a03 / b05 are the cover, a06 the residual pick, b11 the top TIC
X_FILES = {"a01": (100000.0, 500.0), "a03": (60000.0, 300.0), "a06": (90000.0, 450.0),
           "b02": (80000.0, 400.0), "a08": (50000.0, 250.0), "b05": (30000.0, 150.0),
           "b08": (40000.0, 200.0), "b11": (20000.0, 100.0)}
Z_FILES = {"a03": (40000.0, 200.0), "b05": (30000.0, 150.0), "a06": (80000.0, 400.0),
           "a01": (20000.0, 100.0), "b02": (16000.0, 80.0)}
Y_FILES = {"a06": (20000.0, 100.0)}
MARKERS = [(412.3311, ("a03", "a09")), (433.2207, ("a03", "a10")),
           (455.1873, ("b05", "b09")), (471.0951, ("b05", "b10"))]
PERSISTENT = [(305.2468, 50000.0), (377.1702, 30000.0)]


#: committed golden -> the columns whose cells may move in their last digits under pandas >= 3.1 (golden_differences):
#: the level stage re-reads its inputs with pandas' default CSV parser, which is exact (round-trip) from pandas 3.1 and
#: was not before, so the per-file z median the levels compute from those inputs moves in its tenth digit
FLOAT_TOLERANT = {os.path.join(GOLDEN_DIR, "evidence_levels.csv"): {"committed_z_med"}}
#: |run - golden| allowed in such a cell (z units): the parser change moves committed_z_med by ~3e-10 on this pool
FLOAT_ABS = 1e-9


def _pandas_parser_exact() -> bool:
    """pandas' default CSV float parser is exact (round-trip) from pandas 3.1."""
    import re
    m = re.match(r"(\d+)\.(\d+)", pd.__version__)
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (3, 1)


def _canonical_csv(rows: list) -> str:
    """`rows` written as the goldens are (pandas' to_csv: minimal quoting, '\\n' line ends)."""
    import io
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def golden_differences(got: str, golden: str, tolerate: bool | None = None) -> list[str]:
    """[] when the run's file matches its committed golden, else what differs ('row <i> <column>: run <x> != golden
    <y>', or a structure or format message).

    A golden matches byte for byte. Under pandas >= 3.1 (or `tolerate=True`), the committed level table
    (FLOAT_TOLERANT) also matches when every cell is equal as raw text except the cells of committed_z_med, which may
    differ by at most FLOAT_ABS, and the run file is written in the goldens' own CSV form (no quoting or line-ending
    change). Header, column and row order, empty cells, levels, tiers, claims, counts, texts and every other float
    column must be equal as text. Under pandas < 3.1 every golden must be equal byte for byte."""
    if filecmp.cmp(got, golden, shallow=False):
        return []
    with open(got, newline="") as fh:
        raw_a = fh.read()
    with open(golden, newline="") as fh:
        raw_b = fh.read()
    a = list(csv.reader(raw_a.splitlines(keepends=True)))
    b = list(csv.reader(raw_b.splitlines(keepends=True)))
    if not b or not a or a[0] != b[0]:
        return [f"header differs: {a[0] if a else None} != {b[0] if b else None}"]
    if len(a) != len(b):
        return [f"{len(a) - 1} rows != golden {len(b) - 1} rows"]
    if tolerate is None:
        tolerate = _pandas_parser_exact()
    cols = FLOAT_TOLERANT.get(os.path.abspath(golden), set()) if tolerate else set()
    out = []
    n_moved = 0                                    # cells that differ as text (tolerated or not)
    for i, (ra, rb) in enumerate(zip(a[1:], b[1:]), start=1):
        if len(ra) != len(rb):
            out.append(f"row {i}: {len(ra)} cells != golden {len(rb)}")
            continue
        for col, x, y in zip(a[0], ra, rb):
            if x == y:
                continue
            n_moved += 1
            if col in cols:
                try:
                    fx, fy = float(x), float(y)
                except ValueError:
                    fx = fy = None
                if fx is not None and math.isfinite(fx) and math.isfinite(fy) and abs(fx - fy) <= FLOAT_ABS:
                    continue
            out.append(f"row {i} {col}: run {x!r} != golden {y!r}")
    if out:
        return out
    if not n_moved:
        return ["bytes differ, every cell equal as text (line endings or quoting)"]
    if raw_b == _canonical_csv(b) and raw_a != _canonical_csv(a):
        return ["only tolerated cells moved, but the run file is not written in the goldens' CSV form"]
    return []                                      # only tolerated z digits moved


def spectra() -> list:
    return [f"{g}{i:02d}" for g in "ab" for i in range(12)]


def build_pool() -> pd.DataFrame:
    """The pooled per-peak table (sample_item_id, sample_item_name, datetime_utc, peak_id, mz,
    height, signal_to_noise, the group column, `key` = the line each row is)."""
    rows = []
    for k, s in enumerate(spectra()):
        g = GROUPS[0] if s[0] == "a" else GROUPS[1]
        jit = 1.0 + (((k * 7) % 11) - 5) * 0.1e-6          # a deterministic +-0.5 ppm per spectrum

        def add(mz, h, sn, key):
            rows.append((s, g, k, float(mz) * jit, float(h), float(sn), key))
        for j in range(20):
            add(60.0 + 13.7 * j + 0.011 * k, 80.0 + 170.0 * ((j * 13 + k) % 20) / 20.0, 1.0 + (j % 3), "noise")
        for i, (mz, h) in enumerate(PERSISTENT):
            f = 10.0 if s == "b11" else 1.0
            add(mz, h * f, h * f / 200.0, f"U{i + 1}")
        for i, (mz, where) in enumerate(MARKERS):
            if s in where:
                add(mz, 2000.0, 10.0, f"M{i + 1}")
        for (n, a), files, iso, key in ((X, X_FILES, ((D13C, R13_X), (D34S, R34_X)), "X"),
                                        (Z, Z_FILES, ((D13C, R13_Z),), "Z"),
                                        (Y, Y_FILES, ((D13C, R13_Y),), "Y")):
            if s in files:
                h, sn = files[s]
                mz0 = C.ion_mz(n, a)
                add(mz0, h, sn, key)
                for d, r in iso:
                    add(mz0 + d, h * r, sn * r, f"{key}_{d:.0f}")
    t = pd.DataFrame(rows, columns=["sample_item_id", GROUP_COL, "k", "mz", "height", "signal_to_noise", "key"])
    t["datetime_utc"] = T0 + pd.to_timedelta(t["k"] * 10, unit="min")
    t["sample_item_name"] = t["sample_item_id"]
    t = t.sort_values(["k", "mz"], kind="mergesort").reset_index(drop=True)
    t["peak_id"] = [f"{s}-{i:03d}" for s, i in zip(t["sample_item_id"], t.groupby("sample_item_id").cumcount())]
    return t[["sample_item_id", "sample_item_name", "datetime_utc", "peak_id", "mz", "height", "signal_to_noise",
              GROUP_COL, "key"]]


KNOWN = {"X": X, "Z": Z, "Y": Y}


def fake_engine(ts: pd.DataFrame):
    """An `assign.run` stand-in: every known line of the spectrum committed Assigned (X with its
    silicon alternative); a targeted run is closed by targeted.finalize on its targets."""
    alt = [{"formula": X_ALT[0], "adduct": X_ALT[1], "ppm": 0.25, "ion_score": 0.9, "compound_score": 0.9}]

    def run(sid, context="ambient-air", target_windows=None, **kw):
        pk = ts[ts["sample_item_id"] == sid]
        led = L.new_ledger(pk[["peak_id", "mz", "height", "signal_to_noise"]].reset_index(drop=True))
        for pid, key in zip(pk["peak_id"], pk["key"]):
            na = KNOWN.get(key)
            if na is None:
                continue
            n, a = na
            L.commit_assignment(led, pid, neutral_formula=n, adduct=a,
                                ion_formula=C.format_formula(EV.ion_composition(n, a, None)) + "+",
                                ion_score=0.95, compound_score=0.95, ppm_error=0.1, pass_no=1,
                                method="cheminfo+grid", confidence="High", commentary="Pass 1",
                                alternatives=alt if key == "X" else None)
        led["tier"] = led["tier"].astype(object)
        led.loc[led["role"] == L.ROLE_M0, "tier"] = "Assigned"
        led["below_assignability"] = False
        if target_windows is not None and len(target_windows):
            led[TGT.TARGET_COL] = True
            TGT.finalize(led, targets=target_windows)
        return {"ledger": led,
                "stats": {"noise_edge_cps": 80.0, "height_gate_cps": 240.0, "side_channels": [],
                          "degeneracy_cal": {"mu": 0.0, "sigma": 0.2}},
                "plausibility_audit": [], "summaries": {}, "problems": []}
    return run


def patch(ts: pd.DataFrame, setattr_=setattr) -> None:
    """Stub the server and the engine (`setattr_` = a pytest monkeypatch's setattr)."""
    setattr_(IO, "connect", lambda *a, **k: "CLIENT")
    setattr_(IO, "fetch_peaks", lambda client, sid, use_cache=True:
             ts[ts["sample_item_id"] == sid][["peak_id", "mz", "height"]].reset_index(drop=True))
    setattr_(IO, "estimate_offset", lambda raw: 0.0)
    setattr_(A, "run", fake_engine(ts))


POOL_KW = dict(k_min=2, episodes=False)


def run_pool(base_out: str, ts: pd.DataFrame, **kw) -> dict:
    """One offline `peaky pool` over the table (`key` dropped), no reports; returns its result
    dict plus the run folder (`out_dir`) and batch_summary.json (`summary`)."""
    from datetime import datetime, timezone

    from peaky import pipeline as PL
    t = ts.drop(columns=["key"], errors="ignore")
    res = PL.run_pooled_batches(batches="topup test grp", reagent="Ur", base_out=base_out,
                                out_name="topup test pool", ts=t, do_report=False,
                                per_group_reports=False, group_by=GROUP_COL,
                                when=datetime(2031, 6, 5, tzinfo=timezone.utc),
                                n_jobs=1, log=kw.pop("log", lambda *a, **k: None),
                                **{"resolving_power": RESOLVING_POWER, **POOL_KW, **kw})
    out = res["ctx"].out_dir
    with open(os.path.join(out, "batch_summary.json")) as fh:
        summ = json.load(fh)
    return {**res, "out_dir": out, "summary": summ}


#: batch_summary keys that hold wall-clock times or this run's own folder (never compared)
_WALL = ("elapsed_s", "wall", "wall_s", "assign_wall_s", "est_extra_wall_s", "s_per_spectrum_job", "out_dir",
         "run_dir", "created_utc", "timings", "stage_timings")


#: what the view writes for list_roles.universe_roles' roles_toml / roles_sha256 when they are the committed
#: sources.toml's (schema.load() when the view is made): the golden never embeds the roles data file, so an edit of
#: it does not break the stage-off golden; roles that differ from it stay in the view as recorded
COMMITTED_ROLES = "<the committed sources.toml>"


def _roles_view(rec):
    from peaky.lists.universe import schema as SCH
    now = SCH.load().as_record()
    return {**rec, **{k: COMMITTED_ROLES for k in ("roles_toml", "roles_sha256") if rec.get(k) == now[k]}}


def summary_view(summ, out_dir: str | None = None):
    """batch_summary.json without its wall-clock keys and with the run folder replaced: what the
    byte-identity test compares (the committed universe roles by name: COMMITTED_ROLES)."""
    if isinstance(summ, dict) and isinstance(summ.get("list_roles"), dict) \
            and isinstance(summ["list_roles"].get("universe_roles"), dict):
        summ = {**summ, "list_roles": {**summ["list_roles"],
                                       "universe_roles": _roles_view(summ["list_roles"]["universe_roles"])}}
    if isinstance(summ, dict):
        return {k: summary_view(v, out_dir) for k, v in summ.items()
                if k not in _WALL and not k.endswith("_wall_s") and not k.startswith("wall")}
    if isinstance(summ, list):
        return [summary_view(v, out_dir) for v in summ]
    if isinstance(summ, str) and out_dir and out_dir in summ:
        return summ.replace(out_dir, "<out>")
    return summ


def cut_golden(out: str, golden_dir: str = GOLDEN_DIR, setattr_=setattr, log=print) -> None:
    """Cut the stage-off golden into ``golden_dir`` from a pool run in ``out``."""
    pts = build_pool()
    patch(pts, setattr_)
    r = run_pool(out, pts, evidence_topup=False)     # the stage-off pool (the pool default turns the stage on)
    os.makedirs(golden_dir, exist_ok=True)
    for f, g in GOLDEN_FILES.items():
        shutil.copyfile(os.path.join(r["out_dir"], f), os.path.join(golden_dir, g))
        log("golden", golden_dir, g)
    with open(os.path.join(golden_dir, SUMMARY_GOLDEN), "w") as fh:
        json.dump(summary_view(r["summary"], r["out_dir"]), fh, indent=1, sort_keys=True, default=str)
    log("golden", golden_dir, SUMMARY_GOLDEN)


def as_the_test_session() -> None:
    """The environment the test session levels under (tests/conftest.py): no installed name universe, no inherited
    CLI switch. peaky, imported above, read $PEAKY_UNIVERSE, $PEAKY_UNIVERSE_ROLES and $PEAKY_LEVEL_OPTIONS at
    import (levels.universe.CONFIG): those in-process settings are reset too."""
    from peaky.assignment.levels import universe as UV
    os.environ["PEAKY_UNIVERSE_DIR"] = os.path.join(HERE, "..", "..", "data", "no-universe-installed")
    for _k in ("PEAKY_LIST_ROLES", "PEAKY_UNIVERSE", "PEAKY_UNIVERSE_ROLES", "PEAKY_LEVEL_OPTIONS",
               "PEAKY_POOL_GATE_AREA", "PEAKY_HC0_VK", "PEAKY_HC0_TIER", "PEAKY_HC0_ASSOC", "PEAKY_HC0_REFERENCE"):
        os.environ.pop(_k, None)
    UV.configure()


if __name__ == "__main__":     # cut the stage-off golden: topup_harness.py <scratch out_dir>
    as_the_test_session()
    cut_golden(sys.argv[1])
