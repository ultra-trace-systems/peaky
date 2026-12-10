"""P: the pool isotopologue gate on the pool's area store, and the stamp rule.

A pooled series carries no `area` (pipeline.TS_COLS), so the merged-ledger isotopologue gate
(iso_checks.satellite_rows) skipped every pool. The pool loader keeps a float32 area store beside the
slim series (iso_checks.GateArea, fingerprinted over index + sample id); each merge reads a FRAME of the
series around the gate's reads through the lean reader, only when the store is aligned. When the gate
strips, every stamp a selection stage reads is the pre-strip ledger's and one post-strip stamp follows
the last selection stage: P changes no pick.

All data synthetic (invented readings, ids and heights).

Run: pytest tests/test_pool_gate_area.py -q
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from peaky.batch import iso_checks as IC
from peaky.chem import chemistry as C
from peaky.chem.resolution import Resolution

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "topup")
sys.path.insert(0, HERE)

import topup_harness as H  # noqa: E402

ORBI = {"coef": 1.2e-7, "exponent": 1.65}
SCALE = {"sigma_ppm": 0.1, "stamp_ppm": 3.0, "merge_ppm": 3.0}
P = ("C8H12O7", "[M+NO3]-")                          # an invented nitrate-like parent
R = ("C14H10O5", "[M-H]-")                           # an unrelated reading put on its 13C line
X = ("C6H10O5", "[M-H]-")                            # a bystander


def quiet(*a, **k):
    pass


def _line13(parent):
    pmz = C.ion_mz(*parent)
    cnt = IC.ion_counts(*parent, None)
    for sh, e, tags in IC._parent_lines(cnt, Resolution.from_dict(ORBI).fwhm(pmz + 1.0)):
        if IC._sat_label(tags) == "13C":
            return pmz + sh, e
    raise AssertionError("no 13C line")


def _merged():
    pmz = C.ion_mz(*P)
    lmz, _e = _line13(P)
    rows = [(pmz, P, "Assigned"), (lmz, R, "Assigned"), (C.ion_mz(*X), X, "Candidate")]
    return pd.DataFrame([dict(mz=float(m), neutral_formula=n, adduct=a, tier=t, ion_score=0.95, tier_reason=pd.NA,
                              alternatives="", ion_only_of=pd.NA) for m, (n, a), t in rows])


def _series(n=11, extra_spectra=3):
    """The parent and the reading on its 13C line (rho ~1) in n spectra, a bystander, a noise floor, and
    `extra_spectra` spectra holding only far lines (no row of theirs falls in the gate frame)."""
    pmz = C.ion_mz(*P)
    lmz, e = _line13(P)
    rows = []
    for i in range(n):
        w = 1e5 * (1.5 + np.sin(i / 2.0))
        for mz, a in ((pmz, w), (lmz, e * w * (1.0 + 0.05 * np.cos(i))), (C.ion_mz(*X), 3e4)):
            rows.append((f"s{i:02d}", mz, 0.75 * a, a))
        rows += [(f"s{i:02d}", 500.0 + 0.41 * j, 5.0, 6.0) for j in range(20)]
    for i in range(extra_spectra):
        rows += [(f"t{i:02d}", 600.0 + 0.37 * j, 7.0, 9.0) for j in range(10)]
    t = pd.DataFrame(rows, columns=["sample_item_id", "mz", "height", "area"])
    t["area"] = t["area"].astype(np.float32).astype(float)        # the values a float32 store holds
    return t.sample(frac=1.0, random_state=3).reset_index(drop=True)   # series order is not m/z order


def _store(ts):
    slim = ts.drop(columns="area")
    st = IC.GateArea(ts["area"].to_numpy(np.float32))
    st.fp = IC.series_fingerprint(slim)
    return slim, st


def _gate(merged, ts, **kw):
    return IC.satellite_rows(merged, ts, resolution=ORBI, mass_scale=SCALE, klass="orbitrap", log=quiet, **kw)


# --------------------------------------------------------------------------- the store, the frame, the reader
def test_pool_series_columns_are_unchanged():
    from peaky import pipeline as PL
    assert "area" not in PL.TS_COLS
    assert "area" not in PL.pool_series_columns(PL.TS_COLS, "grp", [*PL.TS_COLS, "area", "grp", "instrument_type"])


def test_the_store_is_float32_whenever_the_series_has_areas_and_p_is_on(monkeypatch):
    """No roster argument -- the run decides on its measured class (the store's seal / release)."""
    ts = _series()
    st = IC.pool_gate_area(ts, log=quiet)
    assert st.area.dtype == np.float32 and st.n == len(ts) and st.fp is None
    assert np.array_equal(st.area, ts["area"].to_numpy(np.float32))
    assert IC.pool_gate_area(ts.assign(instrument_type="tof"), log=quiet) is not None    # a roster column is no input
    assert IC.pool_gate_area(ts.drop(columns="area"), log=quiet) is None
    assert IC.pool_gate_area(None, log=quiet) is None
    monkeypatch.setenv("PEAKY_POOL_GATE_AREA", "0")
    assert IC.pool_gate_area(ts, log=quiet) is None
    monkeypatch.setenv("PEAKY_POOL_GATE_AREA", "1")
    assert IC.pool_gate_area(ts, log=quiet) is not None
    monkeypatch.setenv("PEAKY_POOL_GATE_AREA", "yes")
    with pytest.raises(ValueError):
        IC.pool_gate_area(ts, log=quiet)


def test_the_deferred_fingerprint_is_the_slim_frames_and_a_release_takes_none(monkeypatch):
    ts = _series()
    slim = ts.drop(columns="area")
    st = IC.pool_gate_area(ts, log=quiet)
    calls = []
    _fp = IC.series_fingerprint
    monkeypatch.setattr(IC, "series_fingerprint", lambda t: calls.append(1) or _fp(t))
    st.defer_fingerprint(slim)
    assert st.fp is None and not calls
    st.seal()
    st.seal()                                                            # sealed once
    assert calls == [1] and st.fp == _fp(slim)
    assert st.aligned(slim) and not st.aligned(slim.iloc[::-1])
    calls.clear()
    st2 = IC.pool_gate_area(ts, log=quiet)
    st2.defer_fingerprint(slim)
    st2.release()
    st2.seal()                                                           # released: nothing to seal
    assert not calls and st2.released and st2.fp is None and not st2.aligned(slim)


def test_the_gate_frame_and_the_lean_reader_give_the_full_series_result():
    ts = _series()
    merged = _merged()
    slim, st = _store(ts)
    frame, sids = IC.gate_frame(slim, st, IC.gate_read_targets(merged), IC.gate_window_ppm(SCALE))
    assert len(frame) < len(ts) and set(frame["sample_item_id"]) < set(ts["sample_item_id"])
    assert list(sids) == sorted(ts["sample_item_id"].unique())     # every spectrum of the whole series
    k1, t1, s1 = _gate(merged, ts)
    k2, t2, s2 = _gate(merged, frame, lean=True, sids=sids)
    assert s1["n_stripped"] == 1
    pd.testing.assert_frame_equal(k1, k2)
    pd.testing.assert_frame_equal(t1, t2)
    assert json.dumps(s1, sort_keys=True, default=str) == json.dumps(s2, sort_keys=True, default=str)
    full, lean = IC._Series(ts[["sample_item_id", "mz", "height", "area"]]), IC._Series(frame, lean=True, sids=sids)
    assert full.n == lean.n and list(full.sids) == list(lean.sids)


def test_the_lean_reader_reads_categorical_ids_as_codes_and_never_as_one_string_per_row(monkeypatch):
    ts = _series()
    merged = _merged()
    slim, st = _store(ts)
    slim["sample_item_id"] = slim["sample_item_id"].astype("category")
    frame, sids = IC.gate_frame(slim, st, IC.gate_read_targets(merged), IC.gate_window_ppm(SCALE))
    assert isinstance(frame["sample_item_id"].dtype, pd.CategoricalDtype)
    seen = []
    _astype = pd.Series.astype

    def spy(self, dtype, *a, **k):
        if dtype is str or dtype == "str":
            seen.append(len(self))
        return _astype(self, dtype, *a, **k)
    monkeypatch.setattr(pd.Series, "astype", spy)
    k2, t2, s2 = _gate(merged, frame, lean=True, sids=sids)
    assert not [n_ for n_ in seen if n_ > 0]            # no row's id read as a string (only empty frames)
    IC._Series(frame.assign(sample_item_id=frame["sample_item_id"].astype(object)))
    assert len(frame) in seen                           # the full reader does (the spy sees it)
    monkeypatch.setattr(pd.Series, "astype", _astype)
    k1, t1, s1 = _gate(merged, ts)
    pd.testing.assert_frame_equal(t1, t2)
    assert s1["n_stripped"] == s2["n_stripped"] == 1


def test_the_target_mask_is_chunked_and_the_frame_does_not_depend_on_the_chunk():
    ts = _series()
    slim, st = _store(ts)
    tg = IC.gate_read_targets(_merged())
    a, sa = IC.gate_frame(slim, st, tg, 1.0)
    b, sb = IC.gate_frame(slim, st, tg, 1.0, chunk=7)
    pd.testing.assert_frame_equal(a, b)
    assert list(sa) == list(sb)


def test_gate_read_targets_hold_every_parent_candidate_and_reagent_position():
    merged = _merged()
    merged["mz_trace"] = [np.nan, merged["mz"].iloc[1] * (1 + 0.3e-6), np.nan]
    rg = pd.DataFrame({"mz": [200.1, 200.1002, 300.2], "ion_formula": ["CH2N2O+", "CH2N2O+", "C2H5+"],
                       "iso_label": ["", "", "13C"]})
    tg = IC.gate_read_targets(merged, rg)
    assert np.isclose(tg, merged["mz"].iloc[0]).any() and np.isclose(tg, merged["mz_trace"].iloc[1]).any()
    assert np.isclose(tg, 200.1001).any() and not np.isclose(tg, 300.2).any()


def test_alignment_reorder_and_duplicates_are_not_aligned_a_moved_mz_stays_aligned():
    ts = _series()
    slim, st = _store(ts)
    assert st.aligned(slim)
    assert not st.aligned(slim.iloc[::-1])
    assert not st.aligned(pd.concat([slim, slim.iloc[:1]]))
    assert not st.aligned(slim.set_axis(slim.index + 1))
    swapped = slim.copy()
    j = int(np.flatnonzero(slim["sample_item_id"].to_numpy() != slim["sample_item_id"].iloc[0])[0])
    swapped.loc[[0, j], "sample_item_id"] = swapped.loc[[j, 0], "sample_item_id"].to_numpy()
    assert swapped["sample_item_id"].iloc[0] != slim["sample_item_id"].iloc[0] and not st.aligned(swapped)
    assert st.aligned(slim.assign(mz=slim["mz"] * (1 + 1e-6)))      # an axis correction moves m/z only
    assert not IC.GateArea(st.area).aligned(slim)                       # no fingerprint taken: never aligned


def test_the_fingerprint_stays_within_32_mb_on_2m_rows():
    n = 2_000_000
    names = np.array([f"sample-{i:04d}" for i in range(1000)], dtype=object)
    ts = pd.DataFrame({"sample_item_id": names[np.arange(n) % 1000], "mz": np.linspace(50, 900, n)})
    tracemalloc.start()
    try:
        IC.series_fingerprint(ts)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= 32 * 2**20, peak


def test_stripped_aux_rows_are_the_isotopologue_verdicts_as_iso_children():
    ts = _series()
    _k, tab, _s = _gate(_merged(), ts)
    aux = IC.stripped_aux_rows(tab)
    assert list(aux.columns) == ["mz", "role", "ion_formula", "iso_label"] and len(aux) == 1
    assert aux.iloc[0]["role"] == "iso_child" and aux.iloc[0]["iso_label"] == "13C"
    assert aux.iloc[0]["ion_formula"] == tab.iloc[0]["parent_ion"]
    assert IC.stripped_aux_rows(tab.assign(verdict="parent removed")).empty
    assert IC.stripped_aux_rows(None).empty


def test_stamping_frame_takes_the_stripped_lines_as_observed_iso_children():
    from peaky.batch import timeseries as TS
    merged = _merged().iloc[[0, 2]].reset_index(drop=True)
    lmz, _e = _line13(P)
    aux = pd.DataFrame({"mz": [lmz], "role": ["iso_child"], "ion_formula": ["C8H12NO10-"], "iso_label": ["13C"]})
    base = TS.stamping_frame(merged, None, tol_ppm=3.0)
    st = TS.stamping_frame(merged, None, tol_ppm=3.0, stripped=aux)
    row = st[np.isclose(st["mz"], lmz)]
    assert len(row) == 1 and row.iloc[0]["role"] == "iso_child" and row.iloc[0]["stamp_source"] == TS.STAMP_OBSERVED
    assert row.iloc[0]["ion_formula"] == "C8H12NO10-" and row.iloc[0]["iso_label"] == "13C"
    # observed beats predicted: the parent's predicted 13C line on that track is dropped
    pb = base[np.isclose(base["mz"], lmz, atol=2e-4)]
    assert (pb["stamp_source"] == TS.STAMP_PREDICTED).all()
    assert not (st.loc[np.isclose(st["mz"], lmz, atol=2e-4), "stamp_source"] == TS.STAMP_PREDICTED).any()


# --------------------------------------------------------------------------- through `peaky pool`
ALIAS = ("C13H14O2", "[M+H]+")       # an invented reading the engine commits on Z's 13C line
ZION = C.format_formula(IC.ion_counts(*H.Z, None)) + "+"


def _view(merged):
    """A merged ledger as a selection stage reads it: every row's (m/z, reading, tier)."""
    return sorted((round(float(m), 4), str(n), str(a), str(t)) for m, n, a, t in
                  zip(merged["mz"], merged["neutral_formula"], merged["adduct"], merged["tier"]))


def _pool(tmp, gate, *, area=True, roster=True, rp=None, **run_kw):
    """One harness pool (two top-up rounds) with areas and an Orbitrap roster; `gate` = PEAKY_POOL_GATE_AREA.
    roster=False: no `instrument_type` column (the shape the pool loader and every cache serve); `rp` = the
    resolving power the run is handed (default the harness's Orbitrap-class one)."""
    from peaky.batch import assign_batch as AB
    from peaky.batch import neutral_pairs as NP
    from peaky.batch import sampling as SS
    from peaky.batch import timeseries as TS
    from peaky.batch import topup as TU
    mp = pytest.MonkeyPatch()
    cap = {"seq": 0, "update": [], "plan": [], "stamp": [], "resid": [], "run_kw": None, "fp_calls": 0,
           "axis_cols": None, "np_cols": [], "plan_view": [], "stamp_view": [], "store": None,
           "store_at_stamp": [], "store_at_frame": [], "store_after_run": None, "fp_at_frame": []}
    try:
        t = H.build_pool()
        if area:
            t["area"] = (t["height"] / 0.75).astype(np.float32).astype(float)
            if roster:
                t["instrument_type"] = "orbi"
        H.patch(t, mp.setattr)
        mp.setitem(H.KNOWN, "Z_1", ALIAS)
        mp.setenv("PEAKY_POOL_GATE_AREA", gate)
        lmz = float(t.loc[t["key"] == "Z_1", "mz"].median())
        _upd, _plan, _sf, _ru, _run = TU.Planner.update, TU.Planner.plan, TS.stamping_frame, SS.residual_universe, AB.run
        _fp, _ma, _npm = IC.series_fingerprint, AB.measure_axis, NP.measure
        _gf = IC.gate_frame

        def upd(self, *, series, ledgers, read_gates):
            near = np.abs(series["mz"].to_numpy(dtype=float) - lmz) <= lmz * 3e-6
            cap["seq"] += 1
            cap["update"].append((cap["seq"], sorted(set(series.loc[near, "neutral_formula"].dropna().astype(str)))))
            return _upd(self, series=series, ledgers=ledgers, read_gates=read_gates)

        def plan(self, merged, *a, **k):
            cap["seq"] += 1
            cap["plan"].append((cap["seq"], ALIAS[0] in set(merged["neutral_formula"].astype(str))))
            cap["plan_view"].append(_view(merged))
            return _plan(self, merged, *a, **k)

        def sf(merged, identified, **k):
            st = k.get("stripped")
            cap["seq"] += 1
            cap["stamp"].append((cap["seq"], ALIAS[0] in set(merged["neutral_formula"].astype(str)),
                                 None if st is None else st[["mz", "role", "ion_formula", "iso_label"]].to_dict("records")))
            cap["stamp_view"].append((cap["seq"], _view(merged)))
            cap["store_at_stamp"].append((cap["seq"], None if cap["store"] is None else cap["store"].released))
            return _sf(merged, identified, **k)

        def ru(rule_src, *a, stamped=None, **k):
            cap["resid"].append(hashlib.sha256(np.asarray(stamped, bool).tobytes()).hexdigest())
            return _ru(rule_src, *a, stamped=stamped, **k)

        def run(*a, **k):
            g = k.get("gate_area")
            cap["run_kw"] = None if g is None else {"n": g.n, "fp": g.fp, "rows": len(k["ts_peaks"])}
            cap["store"] = g
            out = _run(*a, **k)
            cap["store_after_run"] = None if g is None else (g.released, len(g.area))
            return out

        def gf(ts, store, *a, **k):          # seq unchanged: the frame sits after the last recorded event
            cap["store_at_frame"].append((cap["seq"], store.released, len(store.area)))
            cap["fp_at_frame"].append(store.fp)
            return _gf(ts, store, *a, **k)

        def fp(ts):
            cap["fp_calls"] += 1
            return _fp(ts)

        def ma(ts, *a, **k):
            cap["axis_cols"] = list(ts.columns)
            return _ma(ts, *a, **k)

        def npm(ts, *a, **k):
            cap["np_cols"].append(list(ts.columns) if ts is not None else None)
            return _npm(ts, *a, **k)
        mp.setattr(TU.Planner, "update", upd)
        mp.setattr(TU.Planner, "plan", plan)
        mp.setattr(TS, "stamping_frame", sf)
        mp.setattr(SS, "residual_universe", ru)
        mp.setattr(AB, "run", run)
        mp.setattr(IC, "series_fingerprint", fp)
        mp.setattr(AB, "measure_axis", ma)
        mp.setattr(NP, "measure", npm)
        mp.setattr(IC, "gate_frame", gf)
        r = H.run_pool(str(tmp), t, topup_memory_reader=None, **({"resolving_power": rp} if rp is not None else {}),
                       **run_kw)
        r["cap"], r["lmz"] = cap, lmz
        r["merged"] = pd.read_csv(os.path.join(r["out_dir"], "merged_ledger.csv"))
        r["ts"] = pd.read_parquet(os.path.join(r["out_dir"], "per_file", "_batch_ts.parquet"))
        return r
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    return {"on": _pool(tmp_path_factory.mktemp("gate_on"), "1"),
            "off": _pool(tmp_path_factory.mktemp("gate_off"), "0")}


def _picks(r):
    s = r["summary"]
    # level_after is the post-level audit (the levels of the finished run, which the strip changes), not a pick
    tu = {k: v for k, v in (s["selection"].get("evidence_topup") or {}).items()
          if k not in ("wall", "assign_wall_s", "guard", "level_after")}
    for rnd in tu.get("rounds", []):
        for k in [k for k in rnd if "wall" in k]:
            rnd.pop(k)
    return json.dumps({"sample_ids": s["sample_ids"], "by_stage": s.get("n_files_by_stage"),
                       "residual": (s["selection"].get("residual") or {}).get("sample_ids"), "topup": tu},
                      sort_keys=True, default=str)


def test_the_pool_gate_strips_the_alias_on_the_store(pools):
    on, off = pools["on"], pools["off"]
    g = on["summary"]["merge_gates"]["isotopologue"]
    assert g["ran"] and g["n_stripped"] >= 1 and g["area_source"] == "pool area store", g
    assert ALIAS[0] not in set(on["merged"]["neutral_formula"].astype(str))
    tab = pd.read_csv(os.path.join(on["out_dir"], "tables", "isotopologue_rows.csv"))
    st = tab[tab["verdict"] == "isotopologue"]
    assert list(st["neutral_formula"]) == [ALIAS[0]] and st["parent_ion"].iloc[0] == ZION
    assert off["summary"]["merge_gates"]["isotopologue"]["skipped"].startswith("the time series carries no peak areas")
    assert ALIAS[0] in set(off["merged"]["neutral_formula"].astype(str))


def test_l0_l1_the_store_reaches_the_run_aligned_and_no_area_reaches_the_other_readers(pools):
    on, off = pools["on"], pools["off"]
    rk = on["cap"]["run_kw"]
    assert rk is not None and rk["n"] == rk["rows"] and rk["fp"] is None        # deferred: the run seals it
    assert on["cap"]["fp_at_frame"] and all(fp is not None for fp in on["cap"]["fp_at_frame"])
    assert off["cap"]["run_kw"] is None and off["cap"]["fp_calls"] == 0     # no store, no fingerprint
    for r in (on, off):
        assert r["cap"]["axis_cols"] is not None and "area" not in r["cap"]["axis_cols"]
        assert r["cap"]["np_cols"] and all("area" not in (c or []) for c in r["cap"]["np_cols"])


def test_t8s_residual_selection_reads_the_gate_off_stamp(pools):
    on, off = pools["on"], pools["off"]
    assert on["cap"]["resid"] and on["cap"]["resid"] == off["cap"]["resid"]


def test_t8t_cover_residual_and_both_topup_rounds_pick_the_same_files_gate_on_and_off(pools):
    on, off = pools["on"], pools["off"]
    rec = on["summary"]["selection"]["evidence_topup"]
    assert len(on["cap"]["update"]) >= 2 and len(on["cap"]["plan"]) >= 2      # two top-up rounds planned
    assert rec["sample_ids"] or rec["rerun_sample_ids"]
    assert _picks(on) == _picks(off)


def test_t8t_every_round_plans_and_reads_the_pre_strip_ledger_and_stamp(pools):
    on, off = pools["on"], pools["off"]
    assert all(has for _s, has in on["cap"]["plan"])            # the planner's ledger holds the stripped reading
    assert [u for _s, u in on["cap"]["update"]] == [u for _s, u in off["cap"]["update"]]
    second = on["cap"]["update"][1][1]
    assert ALIAS[0] in second                                     # round 2 reads the pre-strip stamp


def test_t8t_one_post_strip_stamp_follows_the_last_selection_stage(pools):
    on = pools["on"]
    last_sel = max(s for s, _ in on["cap"]["plan"] + on["cap"]["update"])
    sel_stamps = [x for x in on["cap"]["stamp"] if x[0] < last_sel]
    assert sel_stamps and all(has and st is None for _s, has, st in sel_stamps)   # pre-strip, no aux row
    post = [x for x in on["cap"]["stamp"] if x[0] > last_sel]
    assert post and not post[0][1]                                # the first stamp after them is post-strip
    rows = post[0][2]
    assert rows and any(r_["role"] == "iso_child" and r_["ion_formula"] == ZION and r_["iso_label"] == "13C"
                        and abs(r_["mz"] - on["lmz"]) <= on["lmz"] * 3e-6 for r_ in rows), rows
    assert all(st is not None for _s, _h, st in post)            # every later stamp carries the stripped line
    ts = on["ts"]
    near = ts[np.abs(ts["mz"] - on["lmz"]) <= on["lmz"] * 3e-6]
    assert len(near) and (near["role"] == "iso_child").all() and (near["ion_formula"] == ZION).all()
    off = pools["off"]
    assert all(st is None for _s, _h, st in off["cap"]["stamp"])


def test_t8t_the_selection_view_is_the_gate_off_ledger_held_as_the_run_without_the_gate_holds_it(pools):
    """The low-file hold fires on the pre-strip alias (Assigned from two files, on Z's 13C line in each): the
    ledger every selection stage reads (each plan's ledger, each selection stamp's ledger) is the gate-off
    run's, tiers included, so the alias reads Candidate there in both arms."""
    on, off = pools["on"], pools["off"]
    held = [v for v in off["cap"]["plan_view"] for r_ in v if r_[1] == ALIAS[0] and r_[3] == "Candidate"]
    assert held, off["cap"]["plan_view"]                          # the hold fired on the alias the planner reads
    assert on["cap"]["plan_view"] == off["cap"]["plan_view"]
    last_sel = max(s for s, _ in on["cap"]["plan"] + on["cap"]["update"])
    sel_on = [v for s, v in on["cap"]["stamp_view"] if s < last_sel]
    sel_off = [v for s, v in off["cap"]["stamp_view"]][:len(sel_on)]
    assert sel_on and sel_on == sel_off
    assert any(r_[1] == ALIAS[0] and r_[3] == "Candidate" for v in sel_on for r_ in v)


def test_t8s_a_tier_1_batch_with_areas_is_unchanged(tmp_path, monkeypatch):
    """A batch whose own series carries areas (no pool store): the gate reads the series as before, every stamp is
    the post-gate ledger's and none carries stripped-line rows."""
    from peaky.assignment import assign as A_
    from peaky.assignment import ledger as L
    from peaky.assignment import tiers as T
    from peaky.batch import assign_batch as AB
    from peaky.batch import timeseries as TS
    from peaky.io import io_mascope as IO
    pmz = C.ion_mz(*P)
    lmz, e = _line13(P)
    t0 = pd.Timestamp("2021-02-18 00:00", tz="UTC")
    rows = []
    for i in range(14):
        w = 1e5 * (1.5 + np.sin(i / 2.0))
        lines = [(pmz, w), (lmz, e * w * (1.0 + 0.05 * np.cos(i)))] + [(60.0 + 3.7 * j, 50.0) for j in range(80)]
        rows += [dict(sample_item_id=f"s{i:02d}", sample_item_name=f"n{i:02d}", signal_to_noise=float(h) / 50.0,
                      datetime_utc=t0 + pd.Timedelta(minutes=10 * i), peak_id=f"s{i:02d}_{k}", mz=float(m),
                      height=0.75 * float(h), area=float(h)) for k, (m, h) in enumerate(lines)]
    pk = pd.DataFrame(rows)

    def fake_assign(sid, context="ambient-air", **kw):
        led = L.new_ledger(pd.DataFrame([("p1", pmz, 1e5), ("p2", lmz, 1e4)], columns=["peak_id", "mz", "height"]))
        for pid, (n, a) in (("p1", P), ("p2", R)):
            L.commit_assignment(led, pid, neutral_formula=n, adduct=a,
                                ion_formula=C.format_formula(T._ion_counts(n, a)) + "-", ion_score=0.9,
                                compound_score=0.9, ppm_error=0.1, pass_no=1, method="cheminfo+grid",
                                confidence="High", commentary="stub")
        T.apply_tiers(led)
        led.loc[led["role"] == L.ROLE_M0, "tier"] = T.TIER_ASSIGNED
        return {"ledger": led, "stats": {"noise_edge_cps": 50.0, "height_gate_cps": 50.0},
                "plausibility_audit": [], "summaries": {}, "problems": []}
    seen = []
    _sf = TS.stamping_frame

    def sf(merged, identified, **k):
        seen.append((R[0] in set(merged["neutral_formula"].astype(str)), k.get("stripped")))
        return _sf(merged, identified, **k)
    monkeypatch.setattr(TS, "stamping_frame", sf)
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pk[pk["sample_item_id"] == sid]
                        [["peak_id", "mz", "height"]].reset_index(drop=True))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A_, "run", fake_assign)
    res = AB.run(peaks=pk, ts_peaks=pk, reagent="NO3", batch="test batch", out_dir=str(tmp_path / "a"), k_min=2,
                 k_max=3, min_gain=0.0, n_jobs=1, resolving_power=Resolution.from_dict(ORBI), mass_axis="off",
                 residual=False, log=quiet)
    g = res["summary"]["merge_gates"]["isotopologue"]
    assert g["n_stripped"] == 1 and "area_source" not in g
    assert seen and all(not has and st is None for has, st in seen)


# --------------------------------------------------------------------------- over three and four top-up rounds
ALIAS2 = ("C11H8O3", "[M+H]+")       # a second invented reading, on X's 13C line: the gate strips two lines


def _pool_rounds(tmp, gate, nmin):
    """The harness pool with two aliases, NMIN_FILES raised to `nmin`, the planner throttled to one pick per plan
    and no in-round follow-up, so the top-up stage needs several real rounds; the same changes in both arms."""
    from peaky.assignment.levels import context as CX
    from peaky.batch import topup as TU
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(CX, "NMIN_FILES", nmin)
        mp.setitem(H.KNOWN, "X_1", ALIAS2)
        _take, _fu = TU.Planner._take, TU.Planner.follow_up

        def take1(self, rec, rows, obs_sids, full_run, scopes, tried, nm):
            _take(self, rec, rows, obs_sids, full_run, scopes, tried, nm)
            rec["picks"] = rec["picks"][:1]

        def fu0(self, obs_of, **k):
            return {"files": {}, "picks": {}, "short": _fu(self, obs_of, **k)["short"]}
        mp.setattr(TU.Planner, "_take", take1)
        mp.setattr(TU.Planner, "follow_up", fu0)
        return _pool(tmp, gate)
    finally:
        mp.undo()


@pytest.fixture(scope="module", params=[5, 6], ids=["nmin5", "nmin6"])
def round_pools(request, tmp_path_factory):
    n = request.param
    return {"on": _pool_rounds(tmp_path_factory.mktemp(f"rounds_on{n}"), "1", n),
            "off": _pool_rounds(tmp_path_factory.mktemp(f"rounds_off{n}"), "0", n)}


def test_t8t_three_and_four_topup_rounds_with_two_strips_pick_the_same_files_gate_on_and_off(round_pools):
    on, off = round_pools["on"], round_pools["off"]
    g = on["summary"]["merge_gates"]["isotopologue"]
    rec = on["summary"]["selection"]["evidence_topup"]
    assert g["ran"] and g["n_stripped"] >= 2, g
    assert len(rec["rounds"]) >= 3, rec["rounds"]
    assert _picks(on) == _picks(off)
    assert on["cap"]["resid"] == off["cap"]["resid"]
    assert [u for _s, u in on["cap"]["update"]] == [u for _s, u in off["cap"]["update"]]
    assert on["cap"]["plan"] and all(has for _s, has in on["cap"]["plan"])   # every plan reads the pre-strip ledger


def test_m_c_the_area_store_is_released_after_the_post_strip_stamp(pools):
    """spec §3.1: the store lives from the loader to the last _merge(); the run releases it right after the
    post-strip stamp (the caller holds the same, now empty, holder)."""
    on, off = pools["on"], pools["off"]
    fr = on["cap"]["store_at_frame"]
    assert len(fr) >= 2 and all(not rel and n == on["cap"]["run_kw"]["n"] for _s, rel, n in fr)   # every merge read it
    last_sel = max(s for s, _ in on["cap"]["plan"] + on["cap"]["update"])
    post = [(s, rel) for s, rel in on["cap"]["store_at_stamp"] if s > last_sel]
    assert post and post[0][1] is False                          # the post-strip stamp is built with the store held
    assert all(rel for _s, rel in post[1:])                       # every later stamp runs without it
    assert on["cap"]["store_after_run"] == (True, 0)
    assert max(s for s, _r, _n in fr) <= post[0][0]               # no gate frame after the post-strip stamp
    assert off["cap"]["store_after_run"] is None and not off["cap"]["store_at_frame"]


def test_m_c_a_released_store_holds_no_areas_and_is_never_aligned():
    ts = pd.DataFrame({"sample_item_id": ["a", "a", "b"], "mz": [100.0, 101.0, 100.0]})
    st = IC.GateArea(np.array([1.0, 2.0, 3.0], np.float32), fp=IC.series_fingerprint(ts))
    assert st.aligned(ts) and not st.released
    st.release()
    assert st.released and len(st.area) == 0 and st.area.dtype == np.float32 and st.n == 3
    assert not st.aligned(ts)


# --------------------------------------------------------------------------- the store without a roster column
# The pool loader (IO.fetch_pooled_peaks) and every pool cache serve no `instrument_type`: the store decision reads the
# batch's MEASURED class (assign_batch.run, cfg.instrument_class from the width model), never a roster column.
TOF_R = 12_000                       # a constant resolving power below the Orbitrap bar: a TOF-class batch
_VOLATILE = ("batch_summary.json", "run_manifest.json")


def _outputs(r) -> dict:
    """sha256 of every file the run wrote (path relative to its folder), batch_summary / manifest apart, the HC0
    sidecar without its run identity."""
    out, root = {}, r["out_dir"]
    for d, _sub, files in os.walk(root):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), root)
            if rel in _VOLATILE or rel.endswith(".log"):
                continue
            with open(os.path.join(d, f), "rb") as fh:
                raw = fh.read()
            if rel.endswith("hc0_verdicts.json"):       # the sidecar names its run (key, token): identity apart
                side = json.loads(raw)
                raw = json.dumps({k: v for k, v in side.items() if k not in ("run_key", "run_token")},
                                 sort_keys=True).encode()
            out[rel] = hashlib.sha256(raw).hexdigest()
    return out


def _summary(r, gate_as="1"):
    """batch_summary as the byte-identity tests compare it: wall keys and the run folder out, the recorded P switch
    set to `gate_as` (the one key two arms that differ only in PEAKY_POOL_GATE_AREA must differ in)."""
    s = H.summary_view(r["summary"], r["out_dir"])
    if isinstance(s.get("halclusters"), dict) and isinstance(s["halclusters"].get("switches"), dict):
        s["halclusters"] = {**s["halclusters"], "switches": {**s["halclusters"]["switches"], "gate_area": gate_as}}
    return json.dumps(s, sort_keys=True, default=str)


@pytest.fixture(scope="module")
def noroster_pools(tmp_path_factory):
    return {"on": _pool(tmp_path_factory.mktemp("noroster_on"), "1", roster=False),
            "off": _pool(tmp_path_factory.mktemp("noroster_off"), "0", roster=False)}


def test_h1b_a_without_a_roster_column_the_measured_orbitrap_class_builds_the_store_and_p1_strips(noroster_pools):
    on, off = noroster_pools["on"], noroster_pools["off"]
    g = on["summary"]["merge_gates"]["isotopologue"]
    assert g["ran"] and g["n_stripped"] >= 1 and g.get("area_source") == "pool area store", g
    assert ALIAS[0] not in set(on["merged"]["neutral_formula"].astype(str))
    tab = pd.read_csv(os.path.join(on["out_dir"], "tables", "isotopologue_rows.csv"))
    st = tab[tab["verdict"] == "isotopologue"]
    assert list(st["neutral_formula"]) == [ALIAS[0]] and st["parent_ion"].iloc[0] == ZION
    fr = on["cap"]["store_at_frame"]
    assert fr and all(not rel and n == on["cap"]["run_kw"]["n"] == on["cap"]["run_kw"]["rows"] for _s, rel, n in fr)
    assert all(fp is not None for fp in on["cap"]["fp_at_frame"])      # every gate frame read an aligned store
    assert on["cap"]["fp_calls"] >= 1 and on["cap"]["store_after_run"] == (True, 0)
    assert off["summary"]["merge_gates"]["isotopologue"]["skipped"].startswith("the time series carries no peak areas")
    assert off["cap"]["run_kw"] is None and off["cap"]["fp_calls"] == 0
    assert ALIAS[0] in set(off["merged"]["neutral_formula"].astype(str))
    assert _picks(on) == _picks(off)                                     # the stamp rule: P changes no pick


def test_h1b_a_with_and_without_the_roster_column_p1_writes_the_same_run(pools, noroster_pools):
    """The roster column is no input of P any more: the Orbitrap pool with and without it writes the same files."""
    a, b = _outputs(pools["on"]), _outputs(noroster_pools["on"])
    assert a == b, sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert _summary(pools["on"]) == _summary(noroster_pools["on"])


def test_h1b_a_p0_without_a_roster_column_is_the_committed_stage_off_pool(tmp_path, monkeypatch):
    """P = 0 on the harness pool WITH areas and without a roster column (the shape every real pool has) is the
    stage-off golden (byte for byte; under pandas >= 3.1 the level table's committed_z_med within 1e-9, see
    topup_harness.golden_differences) (cut before the area store; it holds at the step-1 merge): the area column reaches
    no reader and P = 0 builds nothing."""
    t = H.build_pool()
    t["area"] = (t["height"] / 0.75).astype(np.float32).astype(float)
    H.patch(t, monkeypatch.setattr)
    monkeypatch.setenv("PEAKY_POOL_GATE_AREA", "0")
    calls = []
    _fp = IC.series_fingerprint
    monkeypatch.setattr(IC, "series_fingerprint", lambda ts: calls.append(1) or _fp(ts))
    r = H.run_pool(str(tmp_path), t, evidence_topup=False)
    assert not calls
    for f, g in H.GOLDEN_FILES.items():
        diff = H.golden_differences(os.path.join(r["out_dir"], f), os.path.join(H.GOLDEN_DIR, g))
        assert not diff, (f, diff)
    with open(os.path.join(H.GOLDEN_DIR, H.SUMMARY_GOLDEN)) as fh:
        gold = json.load(fh)
    assert _summary(r) == json.dumps(gold, sort_keys=True, default=str)


@pytest.fixture(scope="module")
def tof_pools(tmp_path_factory):
    return {"on": _pool(tmp_path_factory.mktemp("tof_on"), "1", roster=False, rp=TOF_R),
            "off": _pool(tmp_path_factory.mktemp("tof_off"), "0", roster=False, rp=TOF_R)}


def test_h1b_a_a_tof_class_pool_holds_no_store_takes_no_fingerprint_runs_no_gate_and_is_byte_identical(tof_pools):
    on, off = tof_pools["on"], tof_pools["off"]
    assert on["summary"]["unassigned_record"]["instrument_class"] != "orbitrap"
    # the loader's store reaches the run and is released at its class step, before any merge: no frame, no fingerprint
    assert on["cap"]["fp_calls"] == 0 and not on["cap"]["store_at_frame"] and not on["cap"]["fp_at_frame"]
    assert on["cap"]["run_kw"] is not None and on["cap"]["store_after_run"] == (True, 0)   # handed, then released
    assert all(rel in (None, True) for _s, rel in on["cap"]["store_at_stamp"])
    assert on["summary"]["merge_gates"]["isotopologue"] == off["summary"]["merge_gates"]["isotopologue"]
    assert "area_source" not in on["summary"]["merge_gates"]["isotopologue"]
    assert _outputs(on) == _outputs(off)
    assert _summary(on) == _summary(off)


# --------------------------------------------------------------------------- a direct caller's store without a series
def _tier1_batch(monkeypatch):
    """The tier-1 batch of test_t8s_a_tier_1_batch_with_areas_is_unchanged (invented readings), its stubs installed."""
    from peaky.assignment import assign as A_
    from peaky.assignment import ledger as L
    from peaky.assignment import tiers as T
    from peaky.io import io_mascope as IO
    pmz = C.ion_mz(*P)
    lmz, e = _line13(P)
    t0 = pd.Timestamp("2021-02-18 00:00", tz="UTC")
    rows = []
    for i in range(14):
        w = 1e5 * (1.5 + np.sin(i / 2.0))
        lines = [(pmz, w), (lmz, e * w * (1.0 + 0.05 * np.cos(i)))] + [(60.0 + 3.7 * j, 50.0) for j in range(80)]
        rows += [dict(sample_item_id=f"s{i:02d}", sample_item_name=f"n{i:02d}", signal_to_noise=float(h) / 50.0,
                      datetime_utc=t0 + pd.Timedelta(minutes=10 * i), peak_id=f"s{i:02d}_{k}", mz=float(m),
                      height=0.75 * float(h), area=float(h)) for k, (m, h) in enumerate(lines)]
    pk = pd.DataFrame(rows)

    def fake_assign(sid, context="ambient-air", **kw):
        led = L.new_ledger(pd.DataFrame([("p1", pmz, 1e5), ("p2", lmz, 1e4)], columns=["peak_id", "mz", "height"]))
        for pid, (n, a) in (("p1", P), ("p2", R)):
            L.commit_assignment(led, pid, neutral_formula=n, adduct=a,
                                ion_formula=C.format_formula(T._ion_counts(n, a)) + "-", ion_score=0.9,
                                compound_score=0.9, ppm_error=0.1, pass_no=1, method="cheminfo+grid",
                                confidence="High", commentary="stub")
        T.apply_tiers(led)
        led.loc[led["role"] == L.ROLE_M0, "tier"] = T.TIER_ASSIGNED
        return {"ledger": led, "stats": {"noise_edge_cps": 50.0, "height_gate_cps": 50.0},
                "plausibility_audit": [], "summaries": {}, "problems": []}
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pk[pk["sample_item_id"] == sid]
                        [["peak_id", "mz", "height"]].reset_index(drop=True))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A_, "run", fake_assign)
    return pk


def test_h1b_fix1_a_direct_caller_store_without_a_series_on_an_orbitrap_class_is_released_unsealed(tmp_path,
                                                                                               monkeypatch):
    """assign_batch.run(gate_area=..., ts_peaks=None) on an Orbitrap-class batch (only a direct caller can do this;
    the pooled pipeline always hands the series with the store): nothing to align the store with, so it is released
    at the class step as on a TOF batch -- no fingerprint, and the gate records what the run without a store records,
    never 'pool area store not aligned'."""
    from peaky.batch import assign_batch as AB
    pk = _tier1_batch(monkeypatch)
    calls = []
    _fp = IC.series_fingerprint
    monkeypatch.setattr(IC, "series_fingerprint", lambda t: calls.append(1) or _fp(t))
    st = IC.pool_gate_area(pk, log=quiet)
    st.defer_fingerprint(pk.drop(columns="area"))
    msgs = []
    kw = dict(peaks=pk, ts_peaks=None, reagent="NO3", batch="test batch", k_min=2, k_max=3, min_gain=0.0, n_jobs=1,
              resolving_power=Resolution.from_dict(ORBI), mass_axis="off", residual=False)
    res = AB.run(out_dir=str(tmp_path / "a"), gate_area=st, log=lambda *a, **k: msgs.append(" ".join(map(str, a))),
                 **kw)
    assert "[assign_batch] instrument class: orbitrap" in msgs
    assert not calls and st.released and st.fp is None and len(st.area) == 0
    assert any("pool area store released" in m and "no time series" in m for m in msgs), msgs
    ref = AB.run(out_dir=str(tmp_path / "b"), log=quiet, **kw)
    g, g0 = res["summary"]["merge_gates"]["isotopologue"], ref["summary"]["merge_gates"]["isotopologue"]
    assert g == g0 and "area_source" not in g and g.get("skipped") != IC.POOL_STORE_NOT_ALIGNED
