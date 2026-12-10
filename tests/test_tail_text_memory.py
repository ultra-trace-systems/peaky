"""A batch's tail on a large stamp: what the post-merge rules and the levels read is not copied row by row, and what
no later step reads is not held.

  * a text column of the stamp read as an object array (`colcodes.object_array`) is the old
    ``astype(object).to_numpy()`` element by element, each distinct string one shared object (a string
    column used to come back as one new Python string per row, ~50 bytes, at every read);
  * per-row (neutral, adduct) keys (`colcodes.pair_keys`) are ``list(zip(...))`` row by row, one tuple per
    distinct pair;
  * `ratiotest.spectrum_index` numbers the distinct sample ids (no per-row id string, no per-row Timestamp)
    and gives the numbers and hours the row path gave;
  * `budget_ts._ident(ts, rows)` is the rows of `_ident(ts)`;
  * the pooled series holds its group and name columns as categories (`pipeline._compact_labels`), read as
    the same text;
  * assign_batch drops the per-file ledger dicts after their last reader: the full ledgers are not alive in
    the levels or the post-merge step, the merge's views and the levels' frames not in it.

Each changed reader is checked against a verbatim copy of the old code (or the old expression), and the
whole batch, end to end, against a run with every helper put back to its old expression. Offline."""
from __future__ import annotations

import gc
import sys
import tracemalloc
import weakref
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from peaky import pipeline as PL
from peaky.batch import assign_batch as AB
from peaky.batch import budget_ts as BT
from peaky.batch import colcodes as CC
from peaky.batch import ratiotest as RT
from tests.test_pool_tail_memory import _orbi  # noqa: F401 -- fixture
from tests.test_pool_tail_memory import _outputs, _pool_table, _run_pool
from tests.test_rowterm_memory import _offline, _with_single_spectrum_lines


# --------------------------------------------------------------------------- verbatim references (old code)
def _old_object_array(col):
    return col.astype(object).to_numpy()


def _old_pair_keys(a, b):
    return list(zip(a, b))


def _old_spectrum_index(ts, *, sample_col="sample_item_id", time_col="datetime_utc"):
    sid = ts[sample_col].astype(str).to_numpy()
    if time_col in ts.columns:
        t = pd.to_datetime(ts[time_col], utc=True, errors="coerce")
        first = pd.Series(t.to_numpy()).groupby(sid).first()
        order = first.sort_values(kind="mergesort").index
        tt = first.reindex(order)
        hours = ((tt - tt.min()).dt.total_seconds() / 3600.0).to_numpy(dtype=float)
        hours = np.where(np.isfinite(hours), hours, np.arange(len(hours), dtype=float))
    else:
        order = pd.Index(pd.unique(sid))
        hours = np.arange(len(order), dtype=float)
    idx = pd.Series(np.arange(len(order)), index=order)
    return idx.reindex(sid).to_numpy(dtype=np.int64), hours


def _old_ident(ts):
    n = len(ts)
    g = lambda c: ts[c].astype(object).to_numpy() if c in ts.columns else np.full(n, None, object)
    role, ion, iso, basis = g("role"), g("ion_formula"), g("iso_label"), g("origin_basis")
    out = np.full(n, "unknown", dtype=object)
    k = pd.notna(role)
    out[k] = role[k]
    ki = k & pd.notna(ion)
    out[ki] = ion[ki]
    kc = ki & (role == "iso_child") & pd.notna(iso)
    out[kc] = [f"{a} {b}" for a, b in zip(ion[kc], iso[kc])]
    kr = ki & (role == "reagent")
    out[kr] = [f"reagent {a}" for a in ion[kr]]
    kb = pd.notna(basis)
    out[kb] = [f"{b} ({a})" if a not in ("unknown", "artifact") else str(b) for a, b in zip(out[kb], basis[kb])]
    return out


def _objarr(items) -> np.ndarray:
    """A 1-d object array of `items` (tuples stay elements)."""
    out = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        out[i] = x
    return out


def _same_objects(a, b) -> bool:
    """Element by element: the same type and value; a missing value the same kind of missing."""
    if len(a) != len(b) or np.asarray(a).dtype != np.asarray(b).dtype:
        return False
    for x, y in zip(a, b):
        if type(x) is not type(y):
            return False
        if isinstance(x, tuple):
            if not _same_objects(_objarr(x), _objarr(y)):
                return False
        elif pd.isna(x):
            if not (pd.isna(y) and repr(x) == repr(y)):
                return False
        elif x != y:
            return False
    return True


TEXT = ["C2H3O2-", None, "NO3-", "", "nan", "C2H3O2-", "xé", "a b", "NO3-"]


# --------------------------------------------------------------------------- object_array
@pytest.mark.parametrize("dtype", ["str", "string", "string[python]", object, "category"])
def test_object_array_reads_what_astype_object_read(dtype):
    col = pd.Series(TEXT * 3, dtype=dtype, index=np.arange(27)[::-1] + 5)
    assert _same_objects(CC.object_array(col), _old_object_array(col))
    assert _same_objects(CC.object_array(col.iloc[:0]), _old_object_array(col.iloc[:0]))
    assert _same_objects(CC.object_array(col.iloc[[1, 1]]), _old_object_array(col.iloc[[1, 1]]))   # all missing


def test_object_array_of_numbers_and_mixed_objects_is_the_old_conversion():
    for col in (pd.Series([1.5, np.nan, 3.0]), pd.Series([1, 2]), pd.Series(["a", 1, None, np.nan, 2.5], dtype=object),
                pd.Series([True, False])):
        assert _same_objects(CC.object_array(col), _old_object_array(col))


def test_object_array_returns_a_new_array_the_caller_may_write():
    col = pd.Series(["a", "b", None], dtype="str")
    a = CC.object_array(col)
    a[0] = "changed"
    assert col.tolist()[0] == "a" and CC.object_array(col)[0] == "a"


def test_a_string_column_reads_at_eight_bytes_a_row():
    n = 200_000
    col = pd.Series(np.array([f"C{i % 900}H{i % 37}O{i % 5}-" for i in range(n)], dtype=object), dtype="str")
    gc.collect()
    tracemalloc.start()
    a = CC.object_array(col)
    _cur, new_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del a
    gc.collect()
    tracemalloc.start()
    b = _old_object_array(col)
    _cur, old_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del b
    assert new_peak < 32 * n, new_peak                       # the pointers + the codes; no string per row
    assert old_peak > 48 * n, old_peak                       # the reference makes one string per row


# --------------------------------------------------------------------------- pair_keys
def test_pair_keys_are_zip_row_by_row():
    rng = np.random.default_rng(3)
    a = rng.choice(np.array(["C2H4O2", "HNO3", "é", ""], dtype=object), 400)
    b = rng.choice(np.array(["[M+H]+", "[M+NH4]+", "[M+(CH4N2O)H]+"], dtype=object), 400)
    a[[5, 9]] = None
    b[[9, 11]] = np.nan
    mixed = np.array([1, 1.0, True, "x"] * 100, dtype=object)
    for x, y in ((a, b), (a, mixed), (a[:0], b[:0]), (a[[5]], b[[5]])):
        new, old = CC.pair_keys(x, y), _old_pair_keys(x, y)
        assert isinstance(new, np.ndarray) and new.dtype == object and len(new) == len(old)
        assert all(type(p) is tuple and len(p) == 2 for p in new)
        assert _same_objects(new, _objarr(old))
        # ... and a groupby on them gives the old groups, keys and order
        i = np.arange(len(x))
        g_new = pd.DataFrame({"k": pd.Series(new).to_numpy(), "i": i}).groupby("k")["i"].apply(np.array)
        g_old = pd.DataFrame({"k": pd.Series(old).to_numpy(), "i": i}).groupby("k")["i"].apply(np.array)
        assert list(g_new.index) == list(g_old.index)
        assert all(np.array_equal(p, q) for p, q in zip(g_new, g_old))


def test_pair_keys_share_one_tuple_per_distinct_pair():
    a = np.array(["A", "B"] * 50, dtype=object)
    b = np.array(["x"] * 100, dtype=object)
    k = CC.pair_keys(a, b)
    assert len({id(t) for t in k}) == 2


NUL = ["a", "a\x00z", "a\x00y", "b", "b\x00", "", "\x00", None, "a"]


@pytest.mark.parametrize("dtype", ["str", "string", "string[python]", "string[pyarrow]"])
def test_object_array_keeps_text_that_differs_after_a_nul(dtype):
    for items in (NUL * 3, ["a", "a\x00z", "a\x00y"], ["x", "b", "b\x00"], ["a\x00z", "a\x00y", "a"]):
        col = pd.Series(items, dtype=dtype)
        assert _same_objects(CC.object_array(col), _old_object_array(col)), items


def test_pair_keys_keep_text_that_differs_after_a_nul():
    a = np.array(["b", "b", "b\x00", "a\x00z", "a\x00y", "a", "a"] * 4, dtype=object)
    b = np.array(["", "\x00", "x", "y", "y", "y\x00q", "y\x00r"] * 4, dtype=object)
    new, old = CC.pair_keys(a, b), _old_pair_keys(a, b)
    assert _same_objects(new, _objarr(old))
    assert len({id(t) for t in new}) == len(set(old))          # still one tuple per distinct pair


# --------------------------------------------------------------------------- spectrum_index
def _same_index(new, old) -> bool:
    return (new[0].dtype == old[0].dtype and np.array_equal(new[0], old[0])
            and new[1].dtype == old[1].dtype and new[1].tobytes() == old[1].tobytes())


def _series(n=3000, seed=0, n_ids=60):
    rng = np.random.default_rng(seed)
    ids = np.array([f"s{j:03d}" for j in rng.permutation(n_ids)], dtype=object)
    sid = ids[rng.integers(0, n_ids, n)]
    t0 = pd.Timestamp("2026-06-01", tz="UTC")
    first = {s: t0 + pd.Timedelta(seconds=int(x)) for s, x in zip(ids, rng.integers(0, 50_000, n_ids))}
    first[ids[1]] = first[ids[0]]                       # a tie in time: the id order breaks it
    t = pd.Series([first[s] for s in sid]) + pd.to_timedelta(rng.integers(0, 3, n), unit="us")
    return pd.DataFrame({"sample_item_id": pd.Series(sid, dtype="str"), "datetime_utc": t,
                         "mz": rng.uniform(50, 500, n)})


@pytest.mark.parametrize("case", ["plain", "nat", "no_time", "text_time", "other_tz", "object_ids", "int_ids",
                                  "unicode_ids", "index"])
def test_spectrum_index_numbers_as_the_row_path(case):
    ts = _series()
    if case == "nat":
        ts.loc[ts.index[:400], "datetime_utc"] = pd.NaT
        ts.loc[ts["sample_item_id"] == ts["sample_item_id"].iloc[500], "datetime_utc"] = pd.NaT   # an id with none
    elif case == "no_time":
        ts = ts.drop(columns="datetime_utc")
    elif case == "text_time":
        ts["datetime_utc"] = ts["datetime_utc"].dt.tz_localize(None).astype(str)
    elif case == "other_tz":
        ts["datetime_utc"] = ts["datetime_utc"].dt.tz_convert("Europe/Helsinki")
    elif case == "object_ids":
        ts["sample_item_id"] = ts["sample_item_id"].astype(object)
    elif case == "int_ids":
        ts["sample_item_id"] = ts["sample_item_id"].str[1:].astype(int)
    elif case == "unicode_ids":
        ts["sample_item_id"] = ts["sample_item_id"].str.replace("s0", "é", regex=False)
    elif case == "index":
        ts.index = np.arange(len(ts))[::-1] * 3
    assert _same_index(RT.spectrum_index(ts), _old_spectrum_index(ts))


def test_spectrum_index_breaks_a_tie_in_time_by_the_sorted_ids():
    """Two spectra that start at the same time are numbered in their ids' sorted order, whatever order the
    rows come in."""
    t = pd.Timestamp("2026-06-01", tz="UTC")
    ts = pd.DataFrame({"sample_item_id": pd.Series(["s9", "s1", "s5", "s1", "s9"], dtype="str"),
                       "datetime_utc": [t, t, t - pd.Timedelta(hours=1), t, t]})
    new, old = RT.spectrum_index(ts), _old_spectrum_index(ts)
    assert _same_index(new, old)
    assert new[0].tolist() == [2, 1, 0, 1, 2]


def test_spectrum_index_with_a_missing_id_takes_the_row_path():
    ts = _series()
    ts["sample_item_id"] = ts["sample_item_id"].astype(object)
    ts.loc[ts.index[7], "sample_item_id"] = None

    def call(f):
        try:
            return f(ts)
        except Exception as e:  # noqa: BLE001
            return type(e).__name__
    new, old = call(RT.spectrum_index), call(_old_spectrum_index)
    assert (new == old) if isinstance(old, str) else _same_index(new, old)


def test_spectrum_index_of_an_empty_series_fails_as_before():
    ts = _series().iloc[:0]
    for f in (RT.spectrum_index, _old_spectrum_index):
        with pytest.raises(AttributeError):
            f(ts)
    nt = ts.drop(columns="datetime_utc")
    assert _same_index(RT.spectrum_index(nt), _old_spectrum_index(nt))


def test_spectrum_index_makes_no_object_per_row():
    ts = _series(n=150_000, n_ids=400)
    gc.collect()
    tracemalloc.start()
    RT.spectrum_index(ts)
    _c, new_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.collect()
    tracemalloc.start()
    _old_spectrum_index(ts)
    _c, old_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert new_peak < 80 * len(ts), new_peak          # a few int / datetime arrays
    assert old_peak > 2 * new_peak and old_peak > 160 * len(ts), (old_peak, new_peak)   # a Timestamp + an id string a row


# --------------------------------------------------------------------------- _ident on rows
def _stamped(n=600, seed=2):
    rng = np.random.default_rng(seed)
    role = rng.choice(np.array(["M0", "iso_child", "reagent", "artifact", None], dtype=object), n)
    ion = rng.choice(np.array(["C2H3O2-", "NO3-", None], dtype=object), n)
    iso = rng.choice(np.array(["13C", "18O", None], dtype=object), n)
    basis = rng.choice(np.array(["side band", None, None, None], dtype=object), n)
    return pd.DataFrame({"role": pd.Series(role, dtype="str"), "ion_formula": pd.Series(ion, dtype="str"),
                         "iso_label": pd.Series(iso, dtype="str"), "origin_basis": basis})


def test_the_identities_of_some_rows_are_those_rows_of_every_identity():
    ts = _stamped()
    rows = np.array([5, 0, 599, 5, 17, 300])
    assert _same_objects(BT._ident(ts, rows), _old_ident(ts)[rows])
    assert _same_objects(BT._ident(ts), _old_ident(ts))
    assert _same_objects(BT._ident(ts, rows[:0]), _old_ident(ts)[rows[:0]])
    bare = ts[["role"]]
    assert _same_objects(BT._ident(bare, rows), _old_ident(bare)[rows])


def test_the_identities_of_some_rows_are_read_by_position_on_any_index():
    ts = _stamped()
    rows = np.array([5, 0, 599, 5, 17, 300])
    for index in (np.arange(len(ts))[::-1], np.random.default_rng(4).permutation(len(ts)) + 7):
        moved = ts.set_axis(index)
        assert _same_objects(BT._ident(moved, rows), _old_ident(ts)[rows])


def _neighbour_stamp():
    """An unknown trace at m/z 200 (three spectra) beside a stamped trace two line widths up whose three
    peaks carry three ions, the tallest the middle one by m/z; rows out of m/z order."""
    S = SimpleNamespace(coef=1 / 50000, exponent=1.0, offset=0.0)       # FWHM 0.004 at m/z 200
    rows = [  # mz, height, S/N, role, ion, spectrum
        (200.0081, 2000.0, 80.0, "M0", "C2H-", 1),       # the tallest of the stamped trace
        (200.0000, 100.0, 10.0, None, None, 0),
        (200.0079, 800.0, 40.0, "M0", "C3H-", 2),
        (200.0001, 110.0, 11.0, None, None, 1),
        (200.0080, 500.0, 30.0, "M0", "C1H-", 0),
        (199.9999, 90.0, 9.0, None, None, 2),
        (200.0300, 50.0, 6.0, "iso_child", "C9H-", 0),     # a faint stamped line out of reach of the crowd
    ]
    ts = pd.DataFrame({"mz": [r[0] for r in rows], "height": [r[1] for r in rows],
                       "signal_to_noise": [r[2] for r in rows],
                       "role": pd.Series([r[3] for r in rows], dtype="str"),
                       "ion_formula": pd.Series([r[4] for r in rows], dtype="str"),
                       "iso_label": pd.Series([None] * len(rows), dtype="str")})
    return ts, np.array([r[5] for r in rows], dtype=np.int64), S


def test_the_neighbour_identity_is_the_tallest_peak_of_the_trace():
    ts, spec, S = _neighbour_stamp()
    out, rec = BT.neighbours(ts, spec, 3, resolution=S, orbitrap=False)
    assert rec["state"] == "ran" and len(out) == 1, out
    r = out.iloc[0]
    assert r.crowded == "yes" and r.crowd_ident == "C2H-" and r.nb_ident == "C2H-", r.to_dict()
    # ... the identity of every row of the old code, read at the tallest peak (the old expression)
    old = _old_ident(ts)
    assert r.crowd_ident == old[0]
    # ... and by position on any index of the stamp
    for index in (np.arange(len(ts))[::-1] + 3, np.array([6, 4, 0, 2, 5, 1, 3])):
        o2, _ = BT.neighbours(ts.set_axis(index), spec, 3, resolution=S, orbitrap=False)
        pd.testing.assert_frame_equal(o2, out)


def test_the_withdrawn_peaks_and_the_ledger_ions_read_the_stamp_by_position_on_any_index():
    from peaky.batch import nonanalyte as NA
    from peaky.batch import unassigned_record as UR
    rng = np.random.default_rng(6)
    n = 40
    ts = pd.DataFrame({"mz": np.round(rng.uniform(100, 300, n), 4), "height": rng.uniform(10, 1000, n),
                       "sample_item_id": pd.Series(rng.choice(["s1", "s2", "s3"], n), dtype="str"),
                       "role": pd.Series(rng.choice(np.array(["M0", "iso_child", None], dtype=object), n), dtype="str"),
                       "ion_formula": pd.Series(rng.choice(["C2H3O2-", "NO3-", "C3H5O2-"], n), dtype="str")})
    ts["ion_mz"] = ts["mz"] + 1e-4
    pick = [3, 7, 7, 20, 31]
    peaks = pd.DataFrame({"sample_item_id": ts["sample_item_id"].iloc[pick].to_numpy(), "mz": ts["mz"].iloc[pick].to_numpy(),
                          "neutral_formula": ["A", "B", "B", "C", "A"], "adduct": ["[M]-"] * 5})
    st = SimpleNamespace(o=np.argsort(ts["mz"].to_numpy(), kind="mergesort"))
    want_pos = NA._peak_positions(ts, st, peaks)
    want_ions = UR._ledger_ions(ts)
    assert want_pos and len(want_ions)
    for index in (np.arange(n)[::-1], rng.permutation(n) + 1000):
        moved = ts.set_axis(index)
        got = NA._peak_positions(moved, st, peaks)
        assert got.keys() == want_pos.keys() and all(np.array_equal(got[k], want_pos[k]) for k in got)
        pd.testing.assert_frame_equal(UR._ledger_ions(moved), want_ions)


# --------------------------------------------------------------------------- the pooled series' labels
def test_the_pooled_series_holds_its_text_labels_as_categories():
    n = 50
    df = pd.DataFrame({"sample_item_id": [f"s{i % 7}" for i in range(n)], "mz": np.arange(n, dtype=float),
                       "height": 1.0, "datetime_utc": pd.Timestamp("2026-01-01", tz="UTC"), "signal_to_noise": 9.0,
                       "zone": pd.Series(["zone A", None, "nan", "", "zone é"] * 10, dtype="str"),
                       "sample_item_name": pd.Series([f"name {i % 7}" for i in range(n)], dtype="str"),
                       "num_zone": np.arange(n) % 3, "junk": 1.0})
    ts_cols = list(PL.TS_COLS)
    got = PL._slim_pool_series(df, ts_cols, "zone")
    assert isinstance(got["zone"].dtype, pd.CategoricalDtype)
    assert isinstance(got["sample_item_name"].dtype, pd.CategoricalDtype)
    for c in ts_cols:
        assert got[c].dtype == df[c].dtype                     # the TS columns keep their dtypes
    for c in ("zone", "sample_item_name"):                     # the readers: text, missing as missing
        assert _same_objects(got[c].astype(str).to_numpy(), df[c].astype(str).to_numpy())
        assert _same_objects(got[c].to_numpy(), df[c].to_numpy())
        for g in ("zone A", "nan", "", "zone é"):
            assert np.array_equal((got[c].astype(str) == g).to_numpy(), (df[c].astype(str) == g).to_numpy())
        bs_new = got.drop_duplicates("sample_item_id").set_index("sample_item_id")[c].reindex(["s3", "s0", "zz"])
        bs_old = df.drop_duplicates("sample_item_id").set_index("sample_item_id")[c].reindex(["s3", "s0", "zz"])
        assert _same_objects(bs_new.astype(str).where(bs_new.notna(), "?").to_numpy(),
                             bs_old.astype(str).where(bs_old.notna(), "?").to_numpy())
    # a group column that is a TS column, or not text, stays as it is
    assert PL._slim_pool_series(df, ts_cols, "sample_item_id")["sample_item_id"].dtype == df["sample_item_id"].dtype
    assert PL._slim_pool_series(df, ts_cols, "num_zone")["num_zone"].dtype == df["num_zone"].dtype
    na_string = df.assign(zone=df["zone"].astype("string"))
    assert PL._slim_pool_series(na_string, ts_cols, "zone")["zone"].dtype == "string"


def _old_helpers(monkeypatch):
    """Every changed reader put back to its old expression."""
    from peaky.batch import isotrace as IT  # noqa: F401 -- the modules read CC at call time
    monkeypatch.setattr(CC, "object_array", _old_object_array)
    monkeypatch.setattr(CC, "pair_keys", _old_pair_keys)
    monkeypatch.setattr(RT, "spectrum_index", _old_spectrum_index)
    monkeypatch.setattr(BT, "_ident", lambda ts, rows=None: _old_ident(ts) if rows is None else _old_ident(ts)[rows])
    monkeypatch.setattr(PL, "_compact_labels", lambda ts, cols: ts)


def test_the_pool_writes_what_the_old_readers_wrote(tmp_path, monkeypatch, _orbi):
    """End to end (selection, cover + residual files, both merges, post-merge rules, levels, per-group slices): the run
    with every reader put back to its old expression and the run as it is now write the same bytes. A
    zone with no value and a zone named 'nan' are in the table."""
    ts = _pool_table(_with_single_spectrum_lines(_orbi))
    sids = sorted(ts["sample_item_id"].unique())
    ts.loc[ts["sample_item_id"] == sids[-1], "zone"] = None
    ts.loc[ts["sample_item_id"] == sids[0], "zone"] = "nan"
    ts["zone"] = ts["zone"].astype("str")
    path = tmp_path / "pooled.parquet"
    ts.to_parquet(path)
    n = len(ts)
    del ts
    seen = {}

    def during():
        live = [f for f in gc.get_objects() if isinstance(f, pd.DataFrame) and "zone" in f.columns and len(f) == n]
        seen["zone_dtypes"] = {str(f["zone"].dtype) for f in live}

    _old_helpers(monkeypatch)
    _round_three_on(monkeypatch)
    old = _run_pool(path, tmp_path / "old", monkeypatch, slim=True)      # _run_pool undoes the patches
    _round_three_on(monkeypatch)
    # The liveness sample must not depend on when the cyclic collector last ran (that differs between Python builds
    # and machines): the garbage of the run above is collected now, and the collector stays off during the run below.
    # A str-zone table `during` then sees is one that reference counting did not free -- still referenced, or kept
    # only by a reference cycle -- on every build alike.
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        new = _run_pool(path, tmp_path / "new", monkeypatch, during=during)
    finally:
        if was_enabled:
            gc.enable()
    assert seen["zone_dtypes"] == {"category"}, seen          # the pooled series (the loader's table is freed)
    a, b = _outputs(tmp_path / "old"), _outputs(tmp_path / "new")
    assert sorted(a) == sorted(b)
    diff = [k for k in a if a[k] != b[k]]
    assert not diff, diff
    assert [p.split("_")[0] for p in map(lambda g: g.rsplit("/", 1)[-1], old["group_runs"])] == \
           [p.split("_")[0] for p in map(lambda g: g.rsplit("/", 1)[-1], new["group_runs"])]


# --------------------------------------------------------------------------- the batch end to end
def _round_three_on(monkeypatch, *, withdraw=True):
    """The post-merge rules on the small offline batch: a measured scatter (its own is not finite there) and, with
    `withdraw`, one merged reading withdrawn, so the withdrawal's per-row keys, its re-stamp and the labels of
    the withdrawn peaks are all reached."""
    from peaky.batch import isotrace as IT
    from peaky.batch import r3 as R3
    real_am, real_fin, real_me = R3.after_merge, R3.finish, IT.measure

    def sig(kw):
        s_ = kw.get("sigma_ppm")
        return dict(kw, sigma_ppm=0.25 if s_ is None or not np.isfinite(float(s_)) else s_)

    def measure(merged, ts, *a, **k):
        tab, rec = real_me(merged, ts, *a, **k)
        if not (tab["action"] == "withdraw").any():
            # the merged reading with the most M0 peaks on the stamp, as a withdrawn 13C line
            m0 = ts[(ts["role"] == "M0").to_numpy()]
            n, ad = m0.groupby(["neutral_formula", "adduct"]).size().idxmax()
            row = merged[(merged["neutral_formula"] == n) & (merged["adduct"] == ad)].iloc[0]
            mz = float(m0.loc[(m0["neutral_formula"] == n) & (m0["adduct"] == ad), "mz"].median())
            add = {c: np.nan for c in IT.COLS}
            add.update(neutral_formula=n, adduct=ad, tier=row.get("tier"), ion_formula=row.get("ion_formula"), mz=mz,
                       spacing="13C", parent_mz=mz - 1.0033548, parent_ion=None, parent_role=None, k=0.011,
                       action="withdraw", note="")
            tab = pd.concat([tab, pd.DataFrame([add], columns=IT.COLS)], ignore_index=True) if len(tab) else \
                pd.DataFrame([add], columns=IT.COLS)
        return tab, rec
    monkeypatch.setattr(R3, "after_merge", lambda *a, **k: real_am(*a, **sig(k)))
    monkeypatch.setattr(R3, "finish", lambda *a, **k: real_fin(*a, **sig(k)))
    if withdraw:
        monkeypatch.setattr(IT, "measure", measure)


def test_the_batch_writes_what_the_old_readers_wrote(tmp_path, monkeypatch, _orbi):
    ts = _with_single_spectrum_lines(_orbi)
    _old_helpers(monkeypatch)
    _round_three_on(monkeypatch)
    _offline(ts, tmp_path / "old")
    monkeypatch.undo()
    _round_three_on(monkeypatch)
    _offline(ts, tmp_path / "new")
    wd = pd.read_csv(tmp_path / "new" / "tables" / "r3_withdrawals.csv")
    assert len(wd) and (tmp_path / "new" / "tables" / "nonanalyte_ions.csv").exists()   # the rules ran
    a, b = _outputs(tmp_path / "old"), _outputs(tmp_path / "new")
    assert sorted(a) == sorted(b)
    diff = [k for k in a if a[k] != b[k]]
    assert not diff, diff


def test_round_three_reads_no_text_column_row_by_row(tmp_path, monkeypatch, _orbi):
    """In the post-merge step (after_merge, finish), no whole-stamp string column is converted to Python objects (one new
    string per row): neither `astype(object)` nor `to_numpy()` of a string column of the stamp's length."""
    from peaky.batch import r3 as R3
    ts = _with_single_spectrum_lines(_orbi)
    _round_three_on(monkeypatch)
    state = {"on": False, "n": None, "hits": [], "calls": 0}
    real_astype, real_am, real_fin = pd.Series.astype, R3.after_merge, R3.finish

    real_to_numpy = pd.Series.to_numpy

    def astype(self, dtype, *a, **k):
        if state["on"] and dtype is object and isinstance(self.dtype, pd.StringDtype) and len(self) >= state["n"]:
            state["hits"].append(("astype", self.name))
        return real_astype(self, dtype, *a, **k)

    def to_numpy(self, *a, **k):
        if state["on"] and isinstance(self.dtype, pd.StringDtype) and len(self) >= state["n"]:
            state["hits"].append(("to_numpy", self.name))
        return real_to_numpy(self, *a, **k)

    def inside(fn, n_of):
        def w(*a, **k):
            state["n"], state["on"] = n_of(a, k), True
            state["calls"] += 1
            try:
                return fn(*a, **k)
            finally:
                state["on"] = False
        return w
    from peaky.batch import timeseries as TS
    real_an = TS.annotate_peaks

    def stamp(*a, **k):                  # the re-stamp is the stamp's own code, not the post-merge readers
        was, state["on"] = state["on"], False
        try:
            return real_an(*a, **k)
        finally:
            state["on"] = was
    monkeypatch.setattr(pd.Series, "astype", astype)
    monkeypatch.setattr(pd.Series, "to_numpy", to_numpy)
    monkeypatch.setattr(TS, "annotate_peaks", stamp)
    real_pk = CC.pair_keys
    monkeypatch.setattr(CC, "pair_keys", lambda a, b: (state.__setitem__("pairs", state.get("pairs", 0) + 1),
                                                       real_pk(a, b))[1])
    monkeypatch.setattr(R3, "after_merge", inside(real_am, lambda a, k: len(a[0]["ts_annot"])))
    monkeypatch.setattr(R3, "finish", inside(real_fin, lambda a, k: len(a[1])))
    _offline(ts, tmp_path)
    assert state["calls"] == 2
    assert not state["hits"], state["hits"]
    assert state.get("pairs", 0) >= 2, state        # the withdrawal's and the trace lines' (neutral, adduct) keys


def test_the_levels_and_round_three_hold_no_dead_per_file_ledgers(tmp_path, monkeypatch, _orbi):
    """The full per-file ledgers (and the pooled tier calibration's references to them) are dropped after the
    merged-ledger gates' rewrite: in the levels only a full file's own view (`targeted.merge_view` is the ledger
    itself) is alive; in the post-merge step no per-file ledger, merge view or levels frame is."""
    from peaky.assignment import evidence as EV
    from peaky.assignment import targeted as TGT
    from peaky.batch import iso_checks as IC
    from peaky.batch import r3 as R3
    from peaky.batch import unidentified as UN
    ts = _with_single_spectrum_lines(_orbi)
    refs = {"full": [], "merge": [], "level": []}
    self_view: set = set()
    alive = {}
    real_rpf, real_un, real_lv, real_fin, real_mv = (IC.record_per_file, UN.build, EV.level_batch, R3.finish,
                                                     TGT.merge_view)

    def mv(led, *a, **k):
        out = real_mv(led, *a, **k)
        if out is led:
            self_view.add(id(led))
        return out

    def live(kind, *, views=None):
        gc.collect()
        objs = [r() for r in refs[kind]]
        return sum(1 for o in objs if o is not None and (views is None or (id(o) in self_view) == views))

    def rpf(ledgers, *a, **k):
        refs["full"] = [weakref.ref(f) for f in ledgers.values()]
        alive["gates: full, not own view"] = sum(1 for f in ledgers.values() if id(f) not in self_view)
        return real_rpf(ledgers, *a, **k)

    def lv(ledgers, *a, **k):
        alive["levels: full, not own view"] = live("full", views=False)
        refs["level"] = [weakref.ref(f) for f in ledgers.values()]
        return real_lv(ledgers, *a, **k)

    def un(ledgers, *a, **k):
        refs["merge"] = [weakref.ref(f) for f in ledgers.values()]
        alive["unidentified: level"] = live("level")
        return real_un(ledgers, *a, **k)

    def fin(*a, **k):
        alive.update({f"finish: {kk}": live(kk) for kk in refs})
        return real_fin(*a, **k)
    monkeypatch.setattr(TGT, "merge_view", mv)
    monkeypatch.setattr(IC, "record_per_file", rpf)
    monkeypatch.setattr(EV, "level_batch", lv)
    monkeypatch.setattr(UN, "build", un)
    monkeypatch.setattr(R3, "finish", fin)
    _offline(ts, tmp_path)
    assert refs["full"] and refs["merge"] and refs["level"]
    assert alive.pop("gates: full, not own view") >= 1, alive      # targeted files: their views are copies
    assert alive == {"levels: full, not own view": 0, "unidentified: level": 0, "finish: full": 0,
                     "finish: merge": 0, "finish: level": 0}, alive


def test_after_merge_holds_no_neutral_or_adduct_column_through_its_rules(tmp_path, monkeypatch, _orbi):
    """The per-row neutral / adduct arrays read for the withdrawn keys are dropped before the rules."""
    from peaky.batch import isotrace as IT
    from peaky.batch import solvent_trace as SV
    ts = _with_single_spectrum_lines(_orbi)
    _round_three_on(monkeypatch)
    real_sv = SV.measure
    seen = {}

    def sv(merged, stamp, *a, **k):
        f = sys._getframe(1)                     # after_merge's own frame, at its next rule
        seen["caller"] = f.f_code.co_name
        seen["withdrawn"] = len(f.f_locals.get("wkeys") or ())
        seen["held"] = sorted(v for v in ("_nf", "_ad", "_sub") if f.f_locals.get(v) is not None)
        seen["role"] = len(f.f_locals.get("_role")) == len(stamp)
        return real_sv(merged, stamp, *a, **k)
    monkeypatch.setattr(SV, "measure", sv)
    _offline(ts, tmp_path)
    assert seen == {"caller": "after_merge", "withdrawn": 1, "held": [], "role": True}, seen   # role: read again


def test_the_neighbour_fields_read_the_identities_of_the_tallest_peaks_only(tmp_path, monkeypatch, _orbi):
    calls = []
    real = BT._ident
    monkeypatch.setattr(BT, "_ident", lambda ts, rows=None: (calls.append(None if rows is None else len(rows)),
                                                             real(ts, rows))[1])
    _round_three_on(monkeypatch, withdraw=False)
    _offline(_with_single_spectrum_lines(_orbi), tmp_path)
    assert calls and None not in calls, calls


def test_round_three_hands_freed_memory_back_between_its_steps(tmp_path, monkeypatch, _orbi):
    from peaky.batch import r3 as R3
    _round_three_on(monkeypatch)
    n = {"in": None, "after_merge": 0, "finish": 0}
    real_rel, real_am, real_fin = AB._release_heap, R3.after_merge, R3.finish

    def rel():
        if n["in"]:
            n[n["in"]] += 1
        return real_rel()

    def inside(name, fn):
        def w(*a, **k):
            n["in"] = name
            try:
                return fn(*a, **k)
            finally:
                n["in"] = None
        return w
    monkeypatch.setattr(AB, "_release_heap", rel)
    monkeypatch.setattr(R3, "after_merge", inside("after_merge", real_am))
    monkeypatch.setattr(R3, "finish", inside("finish", real_fin))
    _offline(_with_single_spectrum_lines(_orbi), tmp_path)
    assert n["after_merge"] >= 2 and n["finish"] >= 3, n
