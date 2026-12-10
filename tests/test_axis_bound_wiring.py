"""The axis bound and the F2 note through assign_batch's own code path (not only the module): an offline TOF batch
writes tables/axis_bound.csv and batch_summary['axis_bound'], records E(d) on its axis, and its saved
merged_ledger.csv carries the F2 note on the rows beyond the calibrated span -- the same readings as
evidence_levels.csv -- and nothing else moves; a TOF batch without a fitted axis flags every merged row. The scorer
and the server are stand-ins (assign.run, io.connect / fetch_peaks monkeypatched). Synthetic, offline."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import assign as A
from peaky.assignment import ledger as L
from peaky.assignment.levels import axis as AX
from peaky.batch import assign_batch as AB
from peaky.batch import tofaxis as TA
from peaky.chem import chemistry as C
from peaky.io import io_mascope as IO

#: the readings every file commits; the last (m/z ~431) lies beyond the stand-in axis's span (80-300)
ROWS = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C8H12O4", "[M-H]-"), ("C20H32O10", "[M-H]-")]
AXIS = TA.TofAxis(a=0.0, s=0.0, m0=0.0, sigma=2.0, first=80.0, last=300.0, n=20)


def _batch(tmp_path, monkeypatch, *, with_axis: bool, resolving_power=9000, ts_only_mz=()):
    n = 6
    t0 = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
    ts = pd.DataFrame([dict(sample_item_id=f"s{k}", sample_item_name=f"n{k}", datetime_utc=t0 + pd.Timedelta(hours=k),
                            mz=float(C.ion_mz(nn, a)), height=float(2e4 + 1e3 * k + 10 * j))
                       for k in range(n) for j, (nn, a) in enumerate(ROWS)]
                      + [dict(sample_item_id=f"s{k}", sample_item_name=f"n{k}", datetime_utc=t0 + pd.Timedelta(hours=k),
                              mz=350.0 + j, height=500.0) for k in range(n) for j in range(20)]
                      + [dict(sample_item_id=f"s{k}", sample_item_name=f"n{k}", datetime_utc=t0 + pd.Timedelta(hours=k),
                              mz=float(m), height=300.0) for k in range(n) for m in ts_only_mz])

    def fake_assign(sid, context="ambient-air", **kw):
        led = L.new_ledger(pd.DataFrame([{"peak_id": f"p{i}", "mz": C.ion_mz(nn, a), "height": 1e4}
                                         for i, (nn, a) in enumerate(ROWS)]))
        for i, (nn, a) in enumerate(ROWS):
            L.commit_assignment(led, f"p{i}", neutral_formula=nn, adduct=a, ion_formula=AB._ion_key(nn, a),
                                ion_score=0.88, compound_score=0.88, ppm_error=0.3, pass_no=1, method="cheminfo+grid",
                                confidence="Good", commentary="x")
            led.loc[led["peak_id"] == f"p{i}", "tier"] = "Assigned"
        led["below_assignability"] = False
        return {"ledger": led, "stats": {"noise_edge_cps": 4.0, "height_gate_cps": 10.0},
                "plausibility_audit": [], "summaries": {}, "problems": []}

    if with_axis:
        def fake_fit(probe_ts, reagent, table, tol, info, log, context=None):
            info["_tof_axis_table"] = None
            info["tof_axis"] = {"fitted": True, **AXIS.as_dict()}
        monkeypatch.setattr(AB, "_fit_tof_axis", fake_fit)
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["A"], "mz": [300.1], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", fake_assign)
    AB.run(peaks=ts, ts_peaks=ts, reagent="NO3", batch="test batch", out_dir=str(tmp_path), k_min=n, k_max=n,
           min_gain=0.0, n_jobs=1, residual=False, resolving_power=resolving_power, log=lambda *a: None)
    summ = json.load(open(tmp_path / "batch_summary.json"))
    merged = pd.read_csv(tmp_path / "merged_ledger.csv", dtype=str, keep_default_na=False)
    levels = pd.read_csv(tmp_path / "tables" / "evidence_levels.csv", dtype=str, keep_default_na=False)
    table = pd.read_csv(tmp_path / "tables" / AX.TABLE)
    return summ, merged, levels, table


def test_a_tof_batch_with_an_axis_writes_the_table_and_saves_the_note(tmp_path, monkeypatch):
    summ, merged, levels, table = _batch(tmp_path, monkeypatch, with_axis=True, ts_only_mz=(60.4, 600.3))
    rec = summ["mass_axis"]["tof_axis"]
    assert rec["fitted"] and rec["extrap"] == TA.extrap_record()          # E(d) on the axis record
    head = summ["axis_bound"]
    assert head["instrument"] == "tof" and head["table"] == f"tables/{AX.TABLE}" and "error" not in head
    assert head["span"] == [80.0, 300.0] and head["extrap_from"] == "mass_axis.tof_axis.extrap"
    assert list(table.columns) == list(AX.COLUMNS) and head["n_rows"] == len(table)
    assert {"in_span", "beyond"} <= set(table["axis_state"])
    # the grid spans the batch TIME SERIES' m/z range (60.4-600.3 here), not the merged ledger's
    assert table["mz"].iloc[0] == 60.0 and table["mz"].iloc[-1] == 601.0 and head["mz_range"] == [60.4, 600.3]
    # evidence_levels.csv: the F2 columns trail, filled on the pair beyond the span only
    assert list(levels.columns[-3:]) == list(AX.LEVEL_COLUMNS)
    lv = levels.set_index("neutral_formula")
    assert lv.loc["C20H32O10", "tof_above_span"] == "True" and lv.loc["C20H32O10", "tof_extrapolated"] == "False" and lv.loc["C20H32O10", "axis_readings"].startswith("[")
    assert (lv.drop(index="C20H32O10")["axis_readings"] == "").all()
    # merged_ledger.csv AS SAVED: the note on that row, the same readings as the levels
    assert list(merged.columns[-2:]) == list(AX.MERGED_COLUMNS)
    m = merged.set_index("neutral_formula")
    rd = json.loads(lv.loc["C20H32O10", "axis_readings"])
    assert rd                                                        # the level space proposes other readings there
    js = json.loads(m.loc["C20H32O10", "axis_alternatives"])
    assert js["readings"] == rd and m.loc["C20H32O10", "axis_ambiguity"].startswith("TOF axis extrapolated")
    alt = m.loc["C20H32O10", "alternatives"]
    added = [e for e in alt.split("; ") if e.startswith(AX.ALT_TAG)]
    assert len(added) == min(len(rd), AX.N_NAMED)
    assert (m.drop(index="C20H32O10")[list(AX.MERGED_COLUMNS)] == "").all().all()
    # the level / tier / claim cells are the levels' own (the note changes none of them)
    for n in m.index:
        assert m.loc[n, "evidence_level"] == lv.loc[n, "evidence_level"]


def test_a_tof_batch_without_an_axis_flags_every_saved_row(tmp_path, monkeypatch):
    summ, merged, levels, table = _batch(tmp_path, monkeypatch, with_axis=False)
    assert not (summ["mass_axis"].get("tof_axis") or {}).get("fitted")
    assert "extrap" not in (summ["mass_axis"].get("tof_axis") or {})
    assert summ["axis_bound"]["instrument"] == "tof" and summ["axis_bound"]["why"] == AX.NO_AXIS_TEXT
    assert set(table["axis_state"]) == {"no_axis"}
    assert len(merged) and (merged["axis_ambiguity"] == AX.NO_AXIS_TEXT).all()
    assert (merged["axis_alternatives"] == "").all()
    assert not any(str(v).startswith(AX.ALT_TAG) or f"; {AX.ALT_TAG}" in str(v) for v in merged["alternatives"])
    assert not set(AX.LEVEL_COLUMNS) & set(levels.columns)


def test_an_orbitrap_batch_writes_its_table_and_saves_the_merged_ledger_unchanged(tmp_path, monkeypatch):
    """Through assign_batch.run at Orbitrap resolution: the axis table and header are written (read-only lock-domain
    states), and the saved merged ledger carries no F2 column and no 'axis:' entry."""
    summ, merged, levels, table = _batch(tmp_path, monkeypatch, with_axis=False, resolving_power=120000)
    head = summ["axis_bound"]
    assert head["instrument"] == "orbitrap" and head["level_effect"] == "none (read-only)" and "error" not in head
    assert list(table.columns) == list(AX.COLUMNS) and head["n_rows"] == len(table) > 0
    assert set(table["axis_state"]) <= {"in_span", "carried", "beyond", "no_window"}
    assert not set(AX.MERGED_COLUMNS) & set(merged.columns) and len(merged)
    assert not any(str(v).startswith(AX.ALT_TAG) or f"; {AX.ALT_TAG}" in str(v) for v in merged["alternatives"])
    assert not set(AX.LEVEL_COLUMNS) & set(levels.columns)
