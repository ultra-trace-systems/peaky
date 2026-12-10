"""Memory of the level stage on a large batch time series (no level moves).

The cause on the composites: a batch writes its run record into the series parquet's pandas attrs (segments,
warnings, provenance: 2.5 MB of JSON on a 6 M-row composite) and pandas deep-copies a frame's attrs into every frame
derived from it. `routes.ts_groups` keeps one small frame per pair, each with its own copy: a 1.1 M-row series held
+0.5 GB there, a 6 M-row one ran out of memory. The levels never read the attrs, so they read the series without them
(`context.series_frame`, applied by `source_inputs_from_run_dir` and `RunInputs`). And `isoseries.StampedSeries`
builds its arrays column by column instead of copying the whole masked frame first.

Synthetic and fast: tracemalloc bounds, plus the arrays and groups equal to what the old code built."""
import tracemalloc

import numpy as np
import pandas as pd

from peaky.assignment.levels import context as CX
from peaky.assignment.levels import isoseries as IS
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels.source import RunInputs


def _record(kb: int) -> dict:
    """A run record like a batch's: nested, ~``kb`` KB of JSON."""
    return {"segments": {f"seg{i:04d}": [{"index": j, "key": f"FT{i}-{j}", "lo": 40.0 + j, "hi": 600.0}
                                         for j in range(8)] for i in range(kb // 2)},
            "warnings": [], "complete": True}


def _series(n_pairs=300, n_files=40, seed=0, junk=0) -> pd.DataFrame:
    """A stamped series: every pair's M0 in every file, plus iso_child / artifact rows; ``junk`` extra rows with no
    m/z or no height that carry their own sample ids, neutrals, adducts and ions (StampedSeries drops them)."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_files):
        for p in range(n_pairs):
            mz = 100.0 + p * 0.37 + rng.normal(0, 1e-4)
            rows.append((f"s{f:03d}", mz, float(rng.uniform(1e3, 1e5)), float(rng.uniform(5, 200)), "M0",
                         f"C{p % 30 + 3}H{p % 17 + 4}O{p % 7 + 1}", "[M+H]+" if p % 3 else "[M+NH4]+", f"I{p}"))
            rows.append((f"s{f:03d}", mz + 1.00336, float(rng.uniform(10, 1e3)), 5.0, "iso_child", None, None, f"I{p}"))
        rows.append((f"s{f:03d}", 99.5, 50.0, 3.0, "artifact", None, None, None))
    for k in range(junk):
        rows.append((f"zz{k:03d}", np.nan if k % 2 else 120.0, 10.0 if k % 2 else 0.0, 1.0, "M0",
                     f"Q{k}", f"[M+X{k}]+", f"J{k}"))
    order = rng.permutation(len(rows))
    d = pd.DataFrame([rows[i] for i in order], columns=["sample_item_id", "mz", "height", "signal_to_noise", "role",
                                                         "neutral_formula", "adduct", "ion_formula"])
    return d


def test_series_frame_drops_attrs_without_copying_the_data():
    ts = _series(n_pairs=20, n_files=5)
    ts.attrs = _record(64)
    out = CX.series_frame(ts)
    assert out.attrs == {} and ts.attrs                      # the caller's frame keeps its record
    assert out.equals(ts) and list(out.columns) == list(ts.columns) and list(out.dtypes) == list(ts.dtypes)
    assert np.shares_memory(out["mz"].to_numpy(), ts["mz"].to_numpy())   # a shallow copy: no data copied
    assert CX.series_frame(None) is None
    plain = _series(n_pairs=2, n_files=2)
    assert CX.series_frame(plain) is plain                   # nothing to drop: the frame itself


def test_run_inputs_and_the_run_dir_reader_drop_the_series_attrs(tmp_path):
    ts = _series(n_pairs=10, n_files=3)
    ts.attrs = _record(32)
    ri = RunInputs(summary={}, ts=ts)
    assert ri.ts.attrs == {} and ri.ts.equals(ts) and ts.attrs
    assert RunInputs(summary={}).ts is None
    (tmp_path / "per_file").mkdir()
    (tmp_path / "batch_summary.json").write_text("{}")
    ts.assign(peak_id=[f"p{i}" for i in range(len(ts))], iso_label="").to_parquet(
        tmp_path / "per_file" / "_batch_ts.parquet")
    assert pd.read_parquet(tmp_path / "per_file" / "_batch_ts.parquet").attrs   # the parquet keeps the record
    inp = CX.source_inputs_from_run_dir(str(tmp_path))
    assert inp.ts.attrs == {}
    # no level reader takes peak_id or iso_label: they are not read
    assert "peak_id" not in CX.TS_COLUMNS and "iso_label" not in CX.TS_COLUMNS
    want = [c for c in CX.TS_COLUMNS if c in ts.columns]
    assert list(inp.ts.columns) == want and inp.ts.equals(pd.read_parquet(tmp_path / "per_file" / "_batch_ts.parquet",
                                                                          columns=want))


def test_ts_groups_of_the_level_series_hold_no_record_copy():
    """The regression: one deep copy of the run record per pair group. 300 groups x a 0.2 MB record would trace
    ~50 MB; without the record the groups trace a few MB."""
    ts = _series(n_pairs=300, n_files=40)
    ref = RT.ts_groups(ts)                                   # no attrs: the groups as the levels read them
    ts.attrs = _record(200)
    ri = RunInputs(summary={}, ts=ts)
    tracemalloc.start()
    try:
        g = RT.ts_groups(ri.ts)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 25e6, f"ts_groups traced {peak / 1e6:.0f} MB"
    assert list(g) == list(ref) and all(x.attrs == {} for x in g.values())
    assert all(g[k].equals(ref[k]) and list(g[k].index) == list(ref[k].index) for k in ref)


def _old_stamped(d: pd.DataFrame) -> dict:
    """What StampedSeries built before the fix (the masked frame copied first), for the arrays it keeps."""
    mz_all = pd.to_numeric(d["mz"], errors="coerce").to_numpy(float)
    h_all = pd.to_numeric(d["height"], errors="coerce").to_numpy(float)
    keep = np.isfinite(mz_all) & (h_all > 0)
    k = d.loc[keep]
    F, sids = IS._codes(k["sample_item_id"].astype(str))
    MZ = mz_all[keep]
    o = np.lexsort((MZ, F))
    nfc, nfs = IS._codes(k["neutral_formula"])
    adc, ads = IS._codes(k["adduct"])
    ionc, ions = IS._codes(k["ion_formula"])
    nA = len(ads) + 1
    pk = np.where((nfc >= 0) & (adc >= 0), nfc.astype(np.int64) * nA + adc.astype(np.int64), -1)[o]
    return dict(sids=sids, F=F[o].astype(np.int64), H=h_all[keep].astype(np.float32)[o], PK=pk,
                ION=ionc.astype(np.int32)[o], nf=nfs, ad=ads, ion=ions, KEY=F[o].astype(float) * IS.MZ_STRIDE + MZ[o])


def test_stamped_series_equals_the_masked_frame_build_without_copying_it():
    d = _series(n_pairs=200, n_files=60, seed=3, junk=40)    # dropped rows carry their own ids and names
    ref = _old_stamped(d)
    S = IS.StampedSeries.from_frame(d)
    assert S.sids == ref["sids"] and not any(s.startswith("zz") for s in S.sids)
    for k in ("F", "H", "PK", "ION", "KEY"):
        a, b = getattr(S, k), ref[k]
        assert a.dtype == b.dtype and np.array_equal(a, b), k
    assert S._nf == {x: i for i, x in enumerate(ref["nf"])} and S._ad == {x: i for i, x in enumerate(ref["ad"])}
    assert S.ion_cats == {x: i for i, x in enumerate(ref["ion"])}
    assert S.code("C3H4O1|[M+NH4]+") >= 0 and S.code("Q1|[M+X1]+") == -1
    # no full-frame copy: the traced peak stays under ~3x the arrays it keeps (the masked-frame copy took ~3.9x)
    big = _series(n_pairs=400, n_files=250, seed=5, junk=10)
    for c in ("sample_item_id", "role", "neutral_formula", "adduct", "ion_formula"):
        big[c] = big[c].astype(object)
    tracemalloc.start()
    try:
        S = IS.StampedSeries.from_frame(big)
        kept, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(S.F) == 2 * 400 * 250 + 250
    assert peak < 3.2 * kept, f"StampedSeries traced peak {peak / 1e6:.0f} MB for {kept / 1e6:.0f} MB kept"


def test_codes_kept_is_codes_of_the_kept_rows():
    col = pd.Series(["b", None, "a", "zz", "c", "a", "yy", "b"], dtype=object)
    keep = np.array([True, True, True, False, True, True, False, True])
    c, cats = IS._codes_kept(col, keep)
    c0, cats0 = IS._codes(col[keep])
    assert cats == cats0 == ["a", "b", "c"] and np.array_equal(c, c0)
    c, cats = IS._codes_kept(pd.Series([None, None], dtype=object), np.array([True, False]))
    assert cats == [] and list(c) == [-1]


def test_line_memos_are_bounded_lru_and_return_the_computed_lines(monkeypatch):
    """The competitor pass memoises every candidate's lines: the memos are LRU-bounded (the old caps let a large
    composite's pass grow past 4 GB) and a recomputed entry equals the memoised one."""
    from peaky.assignment.levels import lines as LN
    monkeypatch.setattr(LN, "_LINES", {})
    monkeypatch.setattr(LN, "_FS", {})
    monkeypatch.setattr(LN, "_LINES_MAX", 3)
    monkeypatch.setattr(LN, "_FS_MAX", 2)
    counts = [{"C": c, "H": 2 * c, "O": 3} for c in range(5, 11)]
    first = [LN.cand_lines(c, 0.002, 0.0, 0.98) for c in counts]
    assert len(LN._LINES) == 3 and len(LN._FS) == 2
    keep = LN.cand_lines(counts[-1], 0.002, 0.0, 0.98)       # a hit: the same object, moved to the recent end
    assert keep is first[-1]
    LN.cand_lines(counts[0], 0.002, 0.0, 0.98)               # recomputed (evicted) ...
    assert LN.cand_lines(counts[-1], 0.002, 0.0, 0.98) is keep   # ... and the recently used entry survived
    for c, old in zip(counts, first):
        assert LN.cand_lines(c, 0.002, 0.0, 0.98) == old     # a recomputed entry equals the memoised one
    assert len(LN._LINES) <= 3 and len(LN._FS) <= 2
