"""Row terms of a large batch: the stages that held or sorted a copy of the whole series (no output moves).

A large batch's series is millions of rows, so every full-size frame a stage copies, sorts or keeps adds
hundreds of bytes per row to the run's peak. This file pins the changes that removed those copies:

- `iso_checks._Series` and `neutral_pairs._Series` build from the columns they read (codes for the text
  columns, one stable lexsort / a sort of four columns), keep no copy of the series, and return what the
  frame builds before them returned (reference copies below);
- `colcodes.text_codes` / `text_array` equal the row-wise text conversion;
- `timeseries.annotate_peaks` and `nonanalyte.label` stamp a shallow copy (Copy-on-Write: only whole
  columns are set) and leave the caller's frame as it was;
- `timeseries.collapse_peak_matches` orders on its key columns only, with the same output;
- `assign_batch.run` holds one stamp at a time and drops the selection state before the batch checks;
- a per-peak `peaks` table carrying a loader's attrs record is read without it;
- the -j worker trims its heap after the read and after each file, and hands each run the frame it read;
- `pdf_report.load_context` reads the five series columns it uses, with the same context."""
import gc
import json

import numpy as np
import pandas as pd
import pytest

from peaky.batch import assign_batch as AB
from peaky.batch import colcodes as CC
from peaky.batch import iso_checks as IC
from peaky.batch import neutral_pairs as NP
from peaky.batch import timeseries as TS


# --------------------------------------------------------------------------- #
# reference copies of the code before the change (identity tests)
# --------------------------------------------------------------------------- #
class _OldIsoSeries(IC._Series):
    def __init__(self, ts: pd.DataFrame):          # noqa: D401 -- the frame build, verbatim
        t = ts.copy()
        t.attrs = {}
        t["mz"] = pd.to_numeric(t["mz"], errors="coerce")
        t["height"] = pd.to_numeric(t["height"], errors="coerce")
        t["area"] = pd.to_numeric(t["area"], errors="coerce") if "area" in t.columns else t["height"]
        t = t[np.isfinite(t["mz"]) & (t["height"] > 0) & (t["area"] > 0)]
        for c in ("role", "neutral_formula", "adduct", "iso_label", "ion_formula"):
            t[c] = t[c].astype(object).where(t[c].notna(), "").astype(str) if c in t.columns else ""
        self.sids = np.array(sorted(t["sample_item_id"].astype(str).unique()))
        code = {s: i for i, s in enumerate(self.sids)}
        t["code"] = t["sample_item_id"].astype(str).map(code).astype(int)
        t = t.sort_values(["code", "mz"], kind="mergesort").reset_index(drop=True)
        self.t = t
        self.code = t["code"].to_numpy()
        self.mz = t["mz"].to_numpy(float)
        self.h = t["height"].to_numpy(float)
        self.a = t["area"].to_numpy(float)
        if "signal_to_noise" not in t.columns:
            t["signal_to_noise"] = np.nan
        t["signal_to_noise"] = pd.to_numeric(t["signal_to_noise"], errors="coerce")
        self.snr = t["signal_to_noise"].to_numpy(float)
        self.role = t["role"].to_numpy()
        self.artifact = self.role == "artifact"
        self.nf = t["neutral_formula"].to_numpy()
        self.ad = t["adduct"].to_numpy()
        self.label = t["iso_label"].to_numpy()
        self.key = self.code * 1e4 + self.mz
        self.n = len(self.sids)
        edge = t.groupby("code")["height"].apply(lambda h: float(np.percentile(h.to_numpy(float), 1.0)))
        self.edge = edge.reindex(range(self.n)).to_numpy(float)
        self.scan_start = float(self.mz.min()) if len(self.mz) else float("nan")
        m0 = t[(t["role"] == "M0") & (t["neutral_formula"] != "") & (t["adduct"] != "")]
        m0 = m0.sort_values("height", ascending=False, kind="mergesort").drop_duplicates(
            ["neutral_formula", "adduct", "code"])
        m0 = m0.sort_values(["neutral_formula", "adduct", "code"], kind="mergesort")
        self.m0 = {k: g for k, g in m0.groupby(["neutral_formula", "adduct"], sort=False)}
        pk = pd.Series(list(zip(self.nf, self.ad)))
        self.pair_code, self.pair_index = pd.factorize(pk)


class _OldPairSeries(NP._Series):
    def __init__(self, ts: pd.DataFrame):
        t = ts.reset_index(drop=True)
        self.role = t["role"].astype(object).where(t["role"].notna(), "").astype(str).to_numpy()
        nf = t["neutral_formula"].astype(object).where(t["neutral_formula"].notna(), "").astype(str)
        ad = t["adduct"].astype(object).where(t["adduct"].notna(), "").astype(str)
        self.reading = (nf + " " + ad).str.strip().to_numpy()
        when = pd.to_datetime(t.groupby("sample_item_id")["datetime_utc"].first(), utc=True).sort_values()
        self.order = list(when.index)
        area = t["area"] if "area" in t.columns else pd.Series(np.nan, index=t.index)
        t = t.assign(__area=pd.to_numeric(area, errors="coerce"))
        self.spectra = {}
        for sid, g in t.sort_values("mz").groupby("sample_item_id", sort=False):
            self.spectra[sid] = (g["mz"].to_numpy(float), pd.to_numeric(g["height"], errors="coerce").to_numpy(float),
                                 g["__area"].to_numpy(float), g.index.to_numpy())


def _old_collapse(peaks, *, log=None):
    """collapse_peak_matches before the change (whole-frame sort and take), verbatim."""
    if peaks is None or not hasattr(peaks, "columns") or not len(peaks):
        return peaks
    cols = peaks.columns
    if "peak_id" in cols and not peaks["peak_id"].isna().any():
        peak_key = "peak_id"
    elif "mz" in cols:
        peak_key = "mz"
    else:
        return peaks
    key = (["sample_item_id", peak_key] if "sample_item_id" in cols else [peak_key])
    d = peaks.reset_index(drop=True)
    if not d.duplicated(subset=key, keep=False).any():
        return peaks
    rank, asc = [], []
    for c in TS._MATCH_SCORE_COLS:
        if c in cols:
            rank.append(c)
            asc.append(False)
    for c in TS._MATCH_ID_COLS:
        if c in cols:
            rank.append(c)
            asc.append(True)
    if rank:
        order = d.sort_values(rank, ascending=asc, kind="mergesort", na_position="last").index.to_numpy()
    else:
        order = np.arange(len(d))
    lost = d.iloc[order].duplicated(subset=key, keep="first").to_numpy()
    return d.iloc[np.sort(order[~lost])].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# synthetic stamped series
# --------------------------------------------------------------------------- #
def _stamped(n_spectra=12, n_ions=40, seed=0, *, ties=True, holes=True, text="str", ids="str",
             extra_cols=8) -> pd.DataFrame:
    """A stamped batch series: per spectrum `n_ions` peaks, a share stamped M0 / iso_child / artifact
    with formulas and adducts; exact m/z and height ties, NaN / non-positive values and NA text
    when asked; `text` = the text columns' dtype ('str', 'object', 'category'); `ids` the sample
    id dtype ('str', 'category', 'int')."""
    rng = np.random.default_rng(seed)
    rows = []
    base = np.sort(rng.uniform(60, 600, n_ions))
    forms = [f"C{c}H{2 * c}O{o}" for c, o in zip(rng.integers(2, 12, 9), rng.integers(1, 6, 9))]
    for s in range(n_spectra):
        mz = base * (1 + rng.normal(0, 2e-6, n_ions))
        h = rng.lognormal(8, 1.2, n_ions)
        if ties:
            mz[3] = mz[4]                       # an exact m/z tie inside a spectrum
            h[5] = h[6]                         # an exact height tie
        k = rng.integers(0, 10, n_ions)
        role = np.where(k < 5, "M0", np.where(k < 7, "iso_child", np.where(k == 7, "artifact", None)))
        nf = np.where(k < 7, np.array(forms, dtype=object)[k % len(forms)], None)
        ad = np.where(k < 7, np.where(k % 2 == 0, "[M+NO3]-", "[M+HNO3NO3]-"), None)
        for i in range(n_ions):
            rows.append({"sample_item_id": f"s{s:03d}", "peak_id": f"s{s}-{i}", "mz": mz[i], "height": h[i],
                         "area": h[i] * 1e-3, "signal_to_noise": h[i] / 50.0,
                         "datetime_utc": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=7 * s),
                         "role": role[i], "neutral_formula": nf[i], "adduct": ad[i],
                         "iso_label": "13C" if role[i] == "iso_child" else None,
                         "ion_formula": nf[i]})
    ts = pd.DataFrame(rows)
    if ties:
        # the same (neutral, adduct) M0 twice in one spectrum at one height: the de-duplication's tie
        j = ts.index[ts["role"] == "M0"][:2]
        if len(j) == 2:
            ts.loc[j[1], ["sample_item_id", "neutral_formula", "adduct", "height"]] = \
                ts.loc[j[0], ["sample_item_id", "neutral_formula", "adduct", "height"]].to_numpy()
    if holes:
        idx = rng.choice(len(ts), size=max(len(ts) // 15, 1), replace=False)
        ts.loc[idx[0::4], "mz"] = np.nan
        ts.loc[idx[1::4], "height"] = 0.0
        ts.loc[idx[2::4], "area"] = np.nan
        ts.loc[idx[3::4], "signal_to_noise"] = np.nan
    for i in range(extra_cols):                 # the columns a stage must not need to copy
        ts[f"extra{i}"] = rng.normal(size=len(ts))
    ts = ts.sample(frac=1.0, random_state=seed).reset_index(drop=True)   # the server's row order
    for c in ("role", "neutral_formula", "adduct", "iso_label", "ion_formula"):
        if text == "object":
            ts[c] = pd.Series(ts[c].to_numpy(dtype=object), dtype=object)
        elif text == "category":
            ts[c] = ts[c].astype("category")
    if ids == "category":
        ts["sample_item_id"] = ts["sample_item_id"].astype("category")
    elif ids == "int":
        ts["sample_item_id"] = ts["sample_item_id"].str[1:].astype(int)
    return ts


def _cases():
    full = _stamped()
    return {
        "default": full,
        "object_text": _stamped(text="object", seed=1),
        "category_text": _stamped(text="category", seed=2),
        "category_ids": _stamped(ids="category", seed=3),
        "int_ids": _stamped(ids="int", seed=4),
        "no_holes": _stamped(holes=False, ties=False, seed=5),
        "no_area_no_snr": full.drop(columns=["area", "signal_to_noise"]),
        "no_text_cols": full[["sample_item_id", "mz", "height", "area", "datetime_utc"]],
        "four_cols": full[["sample_item_id", "mz", "height", "area"]],
        "nan_text_everywhere": full.assign(role=None, neutral_formula=None, adduct=None, iso_label=None,
                                           ion_formula=None),
        "one_row": full[full["mz"].notna() & (full["height"] > 0) & full["area"].notna()].iloc[:1],
        "empty": full.iloc[:0],
        "all_filtered": full.assign(height=0.0),
        "shuffled_index": full.set_axis(np.arange(len(full))[::-1] * 3 + 7),
    }


# --------------------------------------------------------------------------- #
# colcodes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("values", [
    pd.Series(["a", None, "", "b", "a", np.nan]),
    pd.Series(["a", None, "", "b"], dtype=object),
    pd.Series([1, 1.0, True, None, "x"], dtype=object),          # hash-equal values that print differently
    pd.Series(pd.Categorical(["b", None, "a", "b"])),
    pd.Series(pd.Categorical([1, 2, None])),
    pd.Series([], dtype=str),
    pd.Series([], dtype=object),
    pd.Series([None, None], dtype=object),
    pd.Series([1.5, np.nan, 2.0]),
])
def test_text_codes_equal_the_row_wise_conversion(values):
    want = values.astype(object).where(values.notna(), "").astype(str).to_numpy()
    codes, vals = CC.text_codes(values)
    got = CC.text_array(values)
    assert got.dtype == object and want.dtype == object
    assert list(got) == list(want) and list(vals[codes]) == list(want)
    assert len(set(vals)) == len(vals)          # one code per converted string ("" and NA share one)
    assert all(type(v) is str for v in got)


# --------------------------------------------------------------------------- #
# iso_checks._Series
# --------------------------------------------------------------------------- #
_ARRAYS = ("sids", "code", "mz", "h", "a", "snr", "role", "artifact", "nf", "ad", "label", "key", "edge",
           "pair_code")


def _same_iso(got, want):
    for a in _ARRAYS:
        x, y = getattr(got, a), getattr(want, a)
        assert x.dtype == y.dtype or (x.dtype.kind in "iu" and y.dtype.kind in "iu"), (a, x.dtype, y.dtype)
        if x.dtype.kind in "OUS":
            assert list(x) == list(y), a
        else:
            assert np.array_equal(x, y, equal_nan=True), a
    assert got.n == want.n
    assert (np.isnan(got.scan_start) and np.isnan(want.scan_start)) or got.scan_start == want.scan_start
    assert list(got.pair_index) == list(want.pair_index) and type(got.pair_index) is type(want.pair_index)
    assert got.pair_index.dtype == want.pair_index.dtype
    assert list(got.m0) == list(want.m0)
    for k in want.m0:
        assert all(type(x) is str for x in k)
        g, w = got.m0[k], want.m0[k][list(IC._Series.M0_COLS)]
        pd.testing.assert_frame_equal(g, w, check_exact=True, check_index_type="equiv")
        assert g["ion_formula"].mode().tolist() == w["ion_formula"].mode().tolist()


@pytest.mark.parametrize("name", list(_cases()))
def test_the_isotope_checks_series_is_the_frame_build(name):
    ts = _cases()[name]
    _same_iso(IC._Series(ts), _OldIsoSeries(ts))


def test_the_isotope_checks_series_lookups_agree():
    ts = _stamped(n_spectra=20, n_ions=60, seed=8)
    got, want = IC._Series(ts), _OldIsoSeries(ts)
    rng = np.random.default_rng(3)
    codes = rng.integers(0, got.n, 200)
    targets = rng.uniform(60, 600, 200)
    for f in (lambda s: s.window(codes, targets, 5.0), lambda s: s.tallest(codes, targets, 5.0),
              lambda s: s.nearest(codes, targets), lambda s: s.nearest(codes, targets, ppm=3.0)):
        for x, y in zip(np.atleast_2d(f(got)), np.atleast_2d(f(want))):
            assert np.array_equal(x, y)


def test_a_missing_sample_id_raises_as_before():
    ts = _stamped(seed=6)
    ts.loc[ts.index[ts["height"] > 0][3], "sample_item_id"] = None
    with pytest.raises(Exception) as old:
        _OldIsoSeries(ts)
    with pytest.raises(Exception) as new:
        IC._Series(ts)
    assert type(new.value) is type(old.value)


def _full_size_ops(monkeypatch, n):
    """Counts the frame copies / sorts / column conversions of >= n rows while a stage runs."""
    seen = []
    for cls, names in ((pd.DataFrame, ("copy", "sort_values", "astype", "drop_duplicates", "take")),
                       (pd.Series, ("astype", "map"))):
        for name in names:
            real = getattr(cls, name)

            def wrap(self, *a, _real=real, _name=f"{cls.__name__}.{name}", **k):
                shallow = _name.endswith(".copy") and k.get("deep", a[0] if a else True) is False
                col_take = _name.endswith(".take") and k.get("axis", a[1] if len(a) > 1 else 0) in (1, "columns")
                if len(self) >= n and not shallow and not col_take and (
                        self.ndim == 1 or self.shape[1] > 4 or "sort" in _name or "copy" in _name):
                    seen.append((_name, self.shape))
                return _real(self, *a, **k)
            monkeypatch.setattr(cls, name, wrap)
    return seen


def test_the_isotope_checks_series_copies_and_keeps_no_full_size_frame(monkeypatch):
    ts = _stamped(n_spectra=30, n_ions=80, seed=7, holes=False, extra_cols=20)
    n = len(ts)
    seen = _full_size_ops(monkeypatch, n)
    S = IC._Series(ts)
    monkeypatch.undo()
    assert not hasattr(S, "t")
    # no copy, sort or row-wise text conversion of the whole series (a sid astype on the kept rows is the one
    # full-length Series op: the sample-id strings the codes come from)
    assert [o for o in seen if o[0] != "Series.astype"] == [], seen
    assert sum(1 for o in seen if o[0] == "Series.astype") <= 1, seen
    held = [v for v in vars(S).values() if isinstance(v, (pd.DataFrame, pd.Series)) and len(v) >= n]
    assert held == []
    m0_rows = sum(len(g) for g in S.m0.values())
    assert all(list(g.columns) == list(IC._Series.M0_COLS) for g in S.m0.values()) and m0_rows < n


# --------------------------------------------------------------------------- #
# neutral_pairs._Series
# --------------------------------------------------------------------------- #
def _same_pairs(got, want):
    assert list(got.role) == list(want.role) and got.role.dtype == want.role.dtype == object
    assert list(got.reading) == list(want.reading) and got.reading.dtype == want.reading.dtype == object
    assert got.order == want.order
    assert list(got.spectra) == list(want.spectra)
    for sid in want.spectra:
        for x, y in zip(got.spectra[sid], want.spectra[sid]):
            assert x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True)


@pytest.mark.parametrize("name", [n for n in _cases() if n not in ("no_text_cols", "four_cols")])
def test_the_neutral_pair_series_is_the_frame_build(name):
    ts = _cases()[name]
    if "datetime_utc" not in ts.columns:
        pytest.skip("the pair series reads the timestamps")
    _same_pairs(NP._Series(ts), _OldPairSeries(ts))


def test_the_neutral_pair_series_ties_and_lookups_agree():
    ts = _stamped(n_spectra=16, n_ions=50, seed=9)
    ts.loc[ts.index[:40], "mz"] = 123.456          # many exact m/z ties across spectra: quicksort order
    got, want = NP._Series(ts), _OldPairSeries(ts)
    _same_pairs(got, want)
    targets = np.r_[123.456, np.random.default_rng(1).uniform(60, 600, 50)]
    for x, y in zip(got.extract(targets), want.extract(targets)):
        assert np.array_equal(x, y, equal_nan=True)


def test_the_neutral_pair_series_sorts_four_columns_not_the_series(monkeypatch):
    ts = _stamped(n_spectra=30, n_ions=80, seed=10, holes=False, extra_cols=20)
    seen = _full_size_ops(monkeypatch, len(ts))
    NP._Series(ts)
    monkeypatch.undo()
    sorts = [o for o in seen if o[0] == "DataFrame.sort_values"]
    assert sorts and all(shape[1] <= 4 for _, shape in sorts), seen
    assert not [o for o in seen if o[0] in ("DataFrame.copy", "Series.astype", "Series.map")], seen


# --------------------------------------------------------------------------- #
# the stamp: a shallow copy, the caller's frame untouched
# --------------------------------------------------------------------------- #
def _ledger(ts):
    m0 = ts[(ts["role"] == "M0") & ts["mz"].notna()].drop_duplicates(["neutral_formula", "adduct"])
    return pd.DataFrame({"mz": m0["mz"].to_numpy(), "neutral_formula": m0["neutral_formula"].to_numpy(),
                         "adduct": m0["adduct"].to_numpy(), "tier": "Assigned", "role": "M0",
                         "ion_formula": m0["ion_formula"].to_numpy(), "iso_label": None,
                         "stamp_source": "merged"})


def test_annotate_peaks_stamps_a_shallow_copy_with_the_deep_copy_result(monkeypatch):
    ts = _stamped(seed=11).drop(columns=["role", "neutral_formula", "adduct", "iso_label", "ion_formula"])
    ts.attrs = {"k": [1, 2]}
    before = ts.copy(deep=True)
    led = _ledger(_stamped(seed=11))
    got = TS.annotate_peaks(ts, led, tol_ppm=6.0)
    # the shallow copy shares the columns it does not set
    assert np.shares_memory(got["mz"].to_numpy(), ts["mz"].to_numpy())
    assert np.shares_memory(got["height"].to_numpy(), ts["height"].to_numpy())
    pd.testing.assert_frame_equal(ts, before, check_exact=True)
    assert ts.attrs == before.attrs
    # ... and is the frame the deep copy gave
    real = pd.DataFrame.copy
    monkeypatch.setattr(pd.DataFrame, "copy", lambda self, deep=True: real(self, deep=True))
    want = TS.annotate_peaks(ts, led, tol_ppm=6.0)
    monkeypatch.undo()
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    assert got.attrs == want.attrs and list(got.columns) == list(want.columns)
    # a stamp of a stamp (the re-stamp path) leaves the first stamp as it was
    first = got.copy(deep=True)
    TS.annotate_peaks(got, led.iloc[:2], tol_ppm=6.0)
    pd.testing.assert_frame_equal(got, first, check_exact=True)


def test_a_column_array_of_a_shallow_copy_is_read_only():
    """The Copy-on-Write guarantee the shallow stamps rely on: an array read off the copy cannot be written
    through, so no helper can reach the caller's frame (a write raises; it does not corrupt)."""
    ts = _stamped(seed=12)
    out = ts.copy(deep=False)
    arr = out["mz"].to_numpy()
    assert not arr.flags.writeable
    with pytest.raises(ValueError):
        arr[0] = -1.0
    out["mz"] = 0.0
    assert ts["mz"].ne(0.0).any()


def test_nonanalyte_label_leaves_the_stamp_it_reads_as_it_was(monkeypatch):
    from peaky.batch import nonanalyte as NA
    ts = _stamped(seed=13, holes=False)
    ts["role"] = ts["role"].where(ts.index % 3 != 0)
    spec = pd.factorize(ts["sample_item_id"])[0]
    before = ts.copy(deep=True)
    got, tab, rec = NA.label(ts, "NO3", spec, int(spec.max()) + 1, decoys=False)
    pd.testing.assert_frame_equal(ts, before, check_exact=True)
    assert np.shares_memory(got["mz"].to_numpy(), ts["mz"].to_numpy())      # a shallow copy
    real = pd.DataFrame.copy
    monkeypatch.setattr(pd.DataFrame, "copy", lambda self, deep=True: real(self, deep=True))
    want, wtab, wrec = NA.label(ts, "NO3", spec, int(spec.max()) + 1, decoys=False)
    monkeypatch.undo()
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    pd.testing.assert_frame_equal(tab, wtab, check_exact=True)
    assert json.dumps(rec, default=str, sort_keys=True) == json.dumps(wrec, default=str, sort_keys=True)


# --------------------------------------------------------------------------- #
# collapse_peak_matches
# --------------------------------------------------------------------------- #
def _expanded(seed=0, with_ids=True):
    rng = np.random.default_rng(seed)
    ts = _stamped(seed=seed, holes=False)[["sample_item_id", "peak_id", "mz", "height"]]
    dup = ts.sample(frac=0.3, random_state=seed)
    ts = pd.concat([ts, dup, dup.iloc[: len(dup) // 2]], ignore_index=True)
    ts["match_score_compound"] = np.where(rng.random(len(ts)) < 0.3, np.nan, rng.integers(0, 3, len(ts)) / 2)
    ts["match_score_ion"] = rng.integers(0, 2, len(ts)).astype(float)
    if with_ids:
        ts["target_ion_id"] = pd.Series(rng.integers(0, 4, len(ts))).astype(str).where(rng.random(len(ts)) > 0.2)
    for i in range(10):
        ts[f"extra{i}"] = rng.normal(size=len(ts))
    return ts.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)


@pytest.mark.parametrize("case", ["ids", "no_ids", "mz_key", "no_rank", "clean", "empty", "one"])
def test_collapse_peak_matches_is_the_whole_frame_build(case):
    ts = _expanded(seed=3, with_ids=case != "no_ids")
    if case == "mz_key":
        ts = ts.drop(columns=["peak_id"])
    elif case == "no_rank":
        ts = ts.drop(columns=["match_score_compound", "match_score_ion", "target_ion_id"])
    elif case == "clean":
        ts = ts.drop_duplicates(["sample_item_id", "peak_id"])
    elif case == "empty":
        ts = ts.iloc[:0]
    elif case == "one":
        ts = ts.iloc[:1]
    got, want = TS.collapse_peak_matches(ts), _old_collapse(ts)
    if case in ("clean", "empty", "one"):
        assert got is ts and want is ts
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_collapse_peak_matches_sorts_its_rank_columns_only(monkeypatch):
    ts = _expanded(seed=4)
    seen = _full_size_ops(monkeypatch, len(ts))
    TS.collapse_peak_matches(ts)
    monkeypatch.undo()
    sorts = [o for o in seen if o[0] == "DataFrame.sort_values"]
    assert sorts and all(shape[1] <= 3 for _, shape in sorts), seen


# --------------------------------------------------------------------------- #
# assign_batch.run: one stamp at a time, no selection state through the batch checks
# --------------------------------------------------------------------------- #
def _offline(ts, tmp_path, *, peaks=None, residual=True, **kw):
    from peaky.batch import tracefirst as TFT
    from peaky.io import io_mascope as IO
    tabs = {}
    for sid, g in ts.groupby("sample_item_id"):
        t = pd.DataFrame({"sample_item_id": sid, "peak_id": [f"{sid}-{i}" for i in range(len(g))],
                          "mz": g["mz"].to_numpy(), "sparsity": 0.0,
                          "area": g["height"].to_numpy() * 1e-3, "height": g["height"].to_numpy()})
        for c in TFT.MATCH_COLS:
            t[c] = None
        tabs[sid] = t
    for sid, t in tabs.items():
        IO.register_offline_sample(sid, t, ["[M-H]-", "[M+NO3]-"])
    real_connect = IO.connect
    IO.connect = lambda *a, **k: None
    try:
        return AB.run(peaks=ts if peaks is None else peaks, ts_peaks=ts, reagent="NO3", batch="rowterm batch",
                      out_dir=str(tmp_path), residual=residual, n_jobs=1, k_min=2, k_max=2, residual_k_max=2,
                      resolving_power=250000.0, log=lambda *a, **k: None, **kw)
    finally:
        IO.connect = real_connect
        for sid in tabs:
            IO.unregister_offline_sample(sid)


@pytest.fixture
def _orbi():
    from peaky.chem import reference_ions as RI
    from peaky.io import io_mascope as IO
    from tests.test_massqc import _orbi_batch
    IO.clear_axis_correction()
    yield _orbi_batch(np.random.default_rng(41), RI.nitrate())
    IO.clear_axis_correction()


def _alive_frames(n, *, with_col):
    gc.collect()
    out = []
    for o in gc.get_objects():
        try:
            if isinstance(o, pd.DataFrame) and len(o) == n and with_col in o.columns:
                out.append(o)
        except Exception:  # noqa: BLE001 -- a half-built object
            continue
    return out


def _with_single_spectrum_lines(ts):
    """`ts` plus two bright lines found in one spectrum each: the cover leaves some to the residual stage."""
    extra = []
    for j, s in enumerate(sorted(ts["sample_item_id"].unique())):
        g = ts[ts["sample_item_id"] == s].iloc[0]
        for m in (150.0 + 7.13 * j, 300.0 + 11.7 * j):
            r = g.copy()
            r["mz"], r["height"] = m, 5e6
            extra.append(r)
    return pd.concat([ts, pd.DataFrame(extra)], ignore_index=True).sort_values(
        ["sample_item_id", "mz"]).reset_index(drop=True)


@pytest.mark.parametrize("forced", [False, True])
def test_the_batch_checks_see_one_stamp_and_no_selection_state(tmp_path, monkeypatch, _orbi, forced):
    """`forced`: the end-of-run re-stamp fires (a per-file ledger reads as rewritten) and the post-merge step withdraws a
    reading (its re-stamp fires): every re-stamp path is reached."""
    ts = _with_single_spectrum_lines(_orbi)
    if forced:
        from peaky.batch import isotrace as IT
        real_rl, real_wd = IC.release_ringing_lines, IT.withdraw

        def rl(ledgers, *a, **k):
            _s, g = real_rl(ledgers, *a, **k)
            return set(_s) | {sorted(ledgers)[0]}, g

        def wd(merged, tab, *a, **k):
            kept, w = real_wd(merged, tab, *a, **k)
            if not len(w) and len(merged) > 1:
                w, kept = merged.iloc[:1], merged.iloc[1:].reset_index(drop=True)
            return kept, w
        monkeypatch.setattr(IC, "release_ringing_lines", rl)
        monkeypatch.setattr(IT, "withdraw", wd)
    n = len(ts)
    seen = {}
    from peaky.assignment import evidence as EV
    real_ic, real_lv = IC.measure, EV.level_batch

    def spy_ic(ts_annot, *a, **k):
        seen["ic_stamps"] = len({id(f) for f in _alive_frames(n, with_col="ion_formula")})
        seen["ic_occ"] = len(_alive_frames(n, with_col="occurrence"))
        return real_ic(ts_annot, *a, **k)

    def spy_lv(*a, **k):
        lv = getattr(k.get("run_inputs"), "ts", None)        # the levels' own copy of the stamp
        seen["lv_stamps"] = len({id(f) for f in _alive_frames(n, with_col="ion_formula") if f is not lv})
        return real_lv(*a, **k)

    from peaky.batch import r3 as R3
    real_an, real_pq, real_am = TS.annotate_peaks, pd.DataFrame.to_parquet, R3.after_merge
    seen["an_alive"], seen["an_alive_r3"] = [], []
    in_r3 = {"on": False}

    def spy_am(*a, **k):
        in_r3["on"] = True
        try:
            return real_am(*a, **k)
        finally:
            in_r3["on"] = False

    def spy_an(peaks, *a, **k):
        if len(peaks) == n:
            seen["an_alive_r3" if in_r3["on"] else "an_alive"].append(
                len({id(f) for f in _alive_frames(n, with_col="ion_formula")}))
        return real_an(peaks, *a, **k)

    def spy_pq(self, path, *a, **k):
        if str(path).endswith("_batch_ts.parquet") and "ion_formula" in self.columns:
            seen["final_alive"] = len({id(f) for f in _alive_frames(n, with_col="ion_formula") if f is not self})
        return real_pq(self, path, *a, **k)

    monkeypatch.setattr(IC, "measure", spy_ic)
    monkeypatch.setattr(EV, "level_batch", spy_lv)
    monkeypatch.setattr(TS, "annotate_peaks", spy_an)
    monkeypatch.setattr(R3, "after_merge", spy_am)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", spy_pq)
    res = _offline(ts, tmp_path)
    assert res["summary"]["selection"]["residual"]["sample_ids"]       # the residual stage ran (a second merge)
    # the stamp the checks read is the only one alive (the cover's and the merge's earlier stamps are freed)
    assert seen["ic_stamps"] == 1, seen
    assert seen["lv_stamps"] == 1, seen
    # the per-row admission table is not held through the batch checks
    assert seen["ic_occ"] == 0, seen
    # every stamp after the first is built with no other stamp alive (merge 2, the end-of-run re-stamp) ...
    assert len(seen["an_alive"]) >= (3 if forced else 2), seen
    assert max(seen["an_alive"]) == 0, seen
    # ... except the post-merge step's, which keep the stamp they replace until the new one is built (a failed re-stamp
    # leaves the run that stamp): exactly one other alive, never two. (The off-track guard's re-stamp runs on
    # every Orbitrap batch; the withdrawal re-stamp is not reached here -- the unit tests above cover it.)
    assert len(seen["an_alive_r3"]) >= 1, seen
    assert seen["an_alive_r3"] == [1] * len(seen["an_alive_r3"]), seen
    # at the final write only the finished stamp is alive -- the frame written (no record here: the stamp
    # itself) -- with no pre-finish stamp and no levels' copy
    assert not ts.attrs and seen["final_alive"] == 0, seen


# --------------------------------------------------------------------------- #
# a per-peak `peaks` table carrying the record
# --------------------------------------------------------------------------- #
def test_a_separate_per_peak_table_is_read_without_its_record(tmp_path, monkeypatch, _orbi):
    ts = _orbi
    record = {"segments": {f"i{i}": list(range(20)) for i in range(50)}, "complete": True}
    peaks = ts.assign(instrument_type="Orbitrap")       # a separate frame, as a roster adds one
    peaks.attrs = dict(record)
    seen = []
    real = AB._roster_class

    def spy(p, *a, **k):
        seen.append(dict(getattr(p, "attrs", {}) or {}))
        return real(p, *a, **k)

    monkeypatch.setattr(AB, "_roster_class", spy)
    res = _offline(ts, tmp_path / "with", peaks=peaks, residual=False)
    assert seen and all(s == {} for s in seen), seen
    assert peaks.attrs == record                         # the caller's frame is not stripped in place
    # ... and the outputs do not depend on it
    plain = ts.assign(instrument_type="Orbitrap")
    res2 = _offline(ts, tmp_path / "without", peaks=plain, residual=False)
    a = (tmp_path / "with" / "merged_ledger.csv").read_bytes()
    b = (tmp_path / "without" / "merged_ledger.csv").read_bytes()
    assert a == b
    assert len(res["merged"]) == len(res2["merged"])


# --------------------------------------------------------------------------- #
# the -j worker: trims after the read and after each file, hands each run the frame it read
# --------------------------------------------------------------------------- #
def test_the_worker_trims_its_heap_and_hands_each_run_the_frame_it_read(tmp_path, monkeypatch):
    from peaky.assignment import assign as A
    from peaky.io import replay as RP
    ts = _stamped(seed=14)
    ts.attrs = {"segments": {"a": [1, 2, 3]}}
    path = tmp_path / "_batch_ts.parquet"
    ts.to_parquet(path)
    calls, handed = [], []
    monkeypatch.setattr(AB, "_release_heap", lambda: calls.append("trim"))

    def fake_run(sid, **kw):
        handed.append(kw["ts_peaks"])
        calls.append(f"run {sid}")
        return {"ledger": pd.DataFrame({"x": [1]}), "stats": {}}

    monkeypatch.setattr(A, "run", fake_run)
    monkeypatch.setattr(AB, "_W", {"context": None, "reflists_active": None, "base_kw": {}, "ts_path": str(path),
                                   "ts": None})
    AB._assign_one("s000")
    AB._assign_one("s001")
    assert calls == ["trim", "run s000", "trim", "run s001", "trim"], calls
    ref = pd.read_parquet(path)
    assert handed[0] is handed[1]
    assert RP.frame_digest(handed[0]) == RP.frame_digest(ref)
    assert handed[0].attrs == ts.attrs


def test_release_heap_changes_no_frame():
    ts = _stamped(seed=15)
    d0 = pd.util.hash_pandas_object(ts, index=True).sum()
    AB._release_heap()
    assert pd.util.hash_pandas_object(ts, index=True).sum() == d0


# --------------------------------------------------------------------------- #
# the post-merge step: one stamp at a time across its re-stamps
# --------------------------------------------------------------------------- #
def _r3_stubs(monkeypatch, merged):
    from peaky.batch import isotrace as IT
    from peaky.batch import r3 as R3
    from peaky.batch import solvent_trace as SV
    tab = pd.DataFrame({"neutral_formula": [merged["neutral_formula"].iloc[0]], "adduct": [merged["adduct"].iloc[0]],
                        "action": ["withdraw"]})
    monkeypatch.setattr(R3, "ratio_model", lambda t, r: (None, None))
    monkeypatch.setattr(R3.RT, "common_mode", lambda *a, **k: None)
    monkeypatch.setattr(IT, "measure", lambda *a, **k: (tab.copy(), {}))
    monkeypatch.setattr(IT, "withdraw", lambda m, t: (m.iloc[1:].reset_index(drop=True), m.iloc[:1]))
    monkeypatch.setattr(SV, "measure", lambda *a, **k: (pd.DataFrame(), {}))
    monkeypatch.setattr(SV, "new_rows", lambda kept, stab: kept)
    monkeypatch.setattr(SV, "annotate", lambda kept, stab: (kept, 0))
    return R3


def test_round_three_keeps_each_stamp_until_its_re_stamp_is_built(tmp_path, monkeypatch):
    """r3.after_merge re-stamps twice (the off-track guard's start, then after a withdrawal). The stamp each
    re-stamp replaces stays in res_m until the new one is built -- a re-stamp that raises leaves the run the
    stamp it had, as before -- and is freed once the new one is in place, so at most two are alive in this
    stage (it is not the run's peak), never three (weak references; the rules themselves are stubbed)."""
    import weakref
    ts = _stamped(seed=18, holes=False)
    merged = _ledger(ts)
    R3 = _r3_stubs(monkeypatch, merged)
    refs, alive = [], []

    def stamp_series(m, aux, tol, tracks):
        gc.collect()
        alive.append([r() is not None for r in refs])
        new = TS.annotate_peaks(ts.drop(columns=["role", "neutral_formula", "adduct", "iso_label", "ion_formula"]),
                                m, tol_ppm=tol)
        refs.append(weakref.ref(new))
        return {"ts_annot": new}

    first = stamp_series(merged, None, 6.0, None)["ts_annot"]
    res_m = {"merged": merged, "ts_annot": first, "stamp_inputs": (None, None, None), "stamp_tol": 6.0}
    del first
    alive.clear()
    out = R3.after_merge(res_m, stamp_series, str(tmp_path), resolution=None, sigma_ppm=1.0, orbitrap=True,
                         log=lambda *a, **k: None)
    assert len(alive) == 2, alive                # both re-stamps ran
    # at each build: the stamp it replaces is alive, every earlier one is gone
    assert alive[0] == [True] and alive[1] == [False, True], alive
    gc.collect()
    assert [r() is not None for r in refs] == [False, False, True]
    assert refs[2]() is out["ts_annot"] and out["r3_after_merge"]["ran"]


@pytest.mark.parametrize("at", [1, 2])
def test_a_round_three_re_stamp_that_raises_leaves_the_stamp_it_had(tmp_path, monkeypatch, at):
    """The run catches a failed post-merge step and carries on with res_m (assign_batch '# ---- write the run'): a
    re-stamp that raises must leave res_m its previous stamp (the series the later stages, the levels and
    _batch_ts.parquet read), as the code before the memory change did -- not None."""
    ts = _stamped(seed=18, holes=False)
    merged = _ledger(ts)
    R3 = _r3_stubs(monkeypatch, merged)
    built = []

    def stamp_series(m, aux, tol, tracks):
        if len(built) == at:
            raise RuntimeError("stamp failed")
        new = TS.annotate_peaks(ts.drop(columns=["role", "neutral_formula", "adduct", "iso_label", "ion_formula"]),
                                m, tol_ppm=tol)
        built.append(new)
        return {"ts_annot": new}

    first = stamp_series(merged, None, 6.0, None)["ts_annot"]
    res_m = {"merged": merged, "ts_annot": first, "stamp_inputs": (None, None, None), "stamp_tol": 6.0}
    with pytest.raises(RuntimeError, match="stamp failed"):
        R3.after_merge(res_m, stamp_series, str(tmp_path), resolution=None, sigma_ppm=1.0, orbitrap=True,
                       log=lambda *a, **k: None)
    assert res_m["ts_annot"] is built[at - 1]   # 1: the stamp it was handed; 2: the off-track guard's stamp
    if at == 2:
        assert len(res_m["merged"]) == len(merged) - 1   # the withdrawal is in the ledger, as before


def test_a_failed_round_three_still_writes_the_batch_series(tmp_path, monkeypatch, _orbi):
    """End to end: a stamp build that raises inside the post-merge step is caught by the run, which still writes
    per_file/_batch_ts.parquet and hands the levels a series."""
    from peaky.assignment import evidence as EV
    from peaky.batch import r3 as R3
    ts = _with_single_spectrum_lines(_orbi)
    inside = {"on": False}
    real_am, real_an, real_lv = R3.after_merge, TS.annotate_peaks, EV.level_batch

    def am(*a, **k):
        inside["on"] = True
        try:
            return real_am(*a, **k)
        finally:
            inside["on"] = False

    def an(*a, **k):
        if inside["on"]:
            raise RuntimeError("stamp failed")
        return real_an(*a, **k)
    seen = {}

    def lv(*a, **k):
        seen["lv_ts"] = getattr(k.get("run_inputs"), "ts", None)
        return real_lv(*a, **k)
    monkeypatch.setattr(R3, "after_merge", am)
    monkeypatch.setattr(TS, "annotate_peaks", an)
    monkeypatch.setattr(EV, "level_batch", lv)
    res = _offline(ts, tmp_path)
    assert res["summary"]["selection"]["residual"]["sample_ids"]
    written = list(tmp_path.rglob("_batch_ts.parquet"))
    assert written, "no _batch_ts.parquet"
    assert "ion_formula" in pd.read_parquet(written[0]).columns
    assert seen.get("lv_ts") is not None and len(seen["lv_ts"])


# --------------------------------------------------------------------------- #
# the report's series read
# --------------------------------------------------------------------------- #
def test_load_context_reads_five_columns_with_the_same_context(tmp_path, monkeypatch):
    from peaky.reporting import pdf_report as R
    d = tmp_path
    (d / "per_file").mkdir()
    (d / "tables").mkdir()
    ts = _stamped(seed=16, holes=False)
    ts["sample_batch_name"] = "a batch"
    ts["target_isotope_id"] = None
    ts["mechanisms"] = [["a", "b"]] * len(ts)
    ts.attrs = {"segments": {"x": [1]}}
    ts.to_parquet(d / "ts.parquet")
    pd.DataFrame([dict(mz=float(ts["mz"].iloc[0]), neutral_formula="C10H16O2", adduct="[M+NO3]-",
                       tier="Assigned", ion_score=0.9, n_files=3, formula_agree=True)]).to_csv(
        d / "merged_ledger.csv", index=False)
    pd.DataFrame([dict(peak_id=1, mz=float(ts["mz"].iloc[0]), role="M0", neutral_formula="C10H16O2",
                       adduct="[M+NO3]-", height=1e4, tier="Assigned", ppm_error=0.3, parent_peak_id=None)]).to_csv(
        d / "per_file" / "s000_ledger.csv", index=False)
    reads = []
    real = pd.read_parquet

    def spy(path, *a, **k):
        reads.append(k.get("columns"))
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", spy)
    got = R.load_context(str(d), tag="NO3", label="x", ts_path=str(d / "ts.parquet"))
    assert reads and sorted(reads[0]) == sorted(["sample_batch_name", "sample_item_id", "datetime_utc", "mz",
                                                 "height"])
    monkeypatch.setattr(pd, "read_parquet", lambda path, *a, **k: real(path))
    want = R.load_context(str(d), tag="NO3", label="x", ts_path=str(d / "ts.parquet"))
    monkeypatch.undo()
    def canon(v):
        if isinstance(v, dict):
            return sorted((repr(k), canon(x)) for k, x in v.items())
        if isinstance(v, (list, tuple, np.ndarray)):
            return [canon(x) for x in np.asarray(v, dtype=object).tolist()]
        return repr(v)
    assert got.get("ts") and got.get("batch_name") == "a batch"
    for k in ("ts", "event", "batch_name", "max_h_by_channel", "max_h_scope"):
        assert canon(got.get(k)) == canon(want.get(k)), k


# --------------------------------------------------------------------------- #
# the report's trace and Van Krevelen helpers: a shallow, attrs-free view
# --------------------------------------------------------------------------- #
def test_the_trace_helpers_copy_no_series_and_return_the_deep_copy_result(monkeypatch):
    from peaky.reporting import analyte_viz as AV
    ts = _stamped(seed=17, holes=False)
    ts.attrs = {"segments": {"x": list(range(10))}}
    before = ts.copy(deep=True)
    forms = sorted(ts["neutral_formula"].dropna().unique())[:4]
    ions = {f: float(ts.loc[ts["neutral_formula"] == f, "mz"].median()) for f in forms}
    seen = _full_size_ops(monkeypatch, len(ts))
    got_t = AV.time_traces(ts, forms, ["[M+NO3]-"])
    got_i = AV.ion_traces(ts, ions)
    monkeypatch.undo()
    assert not [o for o in seen if o[0] == "DataFrame.copy"], seen
    pd.testing.assert_frame_equal(ts, before, check_exact=True)
    assert ts.attrs == before.attrs
    real = pd.DataFrame.copy
    monkeypatch.setattr(pd.DataFrame, "copy", lambda self, deep=True: real(self, deep=True))
    want_t = AV.time_traces(ts, forms, ["[M+NO3]-"])
    want_i = AV.ion_traces(ts, ions)
    monkeypatch.undo()
    for g, w in ((got_t, want_t), (got_i, want_i)):
        assert np.array_equal(g[0], w[0], equal_nan=True)
        pd.testing.assert_frame_equal(g[1], w[1], check_exact=True)


def test_the_cluster_and_van_krevelen_batches_read_a_shallow_view():
    """Source-level guard (both build figures from the whole series): the series is copied shallow, its attrs
    dropped, before the one column they replace."""
    import inspect
    from peaky.batch import clustering as CL
    from peaky.reporting import analyte_viz as AV
    for fn in (CL.cluster_batch, AV.van_krevelen_batch):
        src = inspect.getsource(fn)
        assert "ts = ts.copy(deep=False)" in src and "ts.attrs = {}" in src and "ts = ts.copy()\n" not in src


# --------------------------------------------------------------------------- #
# the record's parquet read-back check, one column at a time
# --------------------------------------------------------------------------- #
def _old_serialize(value):
    """replay.serialize's DataFrame branch before the change: the whole frame read back."""
    import io as _io
    from peaky.io import replay as RP
    buf = _io.BytesIO()
    try:
        value.to_parquet(buf)
        data = buf.getvalue()
        if RP._frames_equal(value, pd.read_parquet(_io.BytesIO(data))):
            return "parquet", data
    except Exception:  # noqa: BLE001
        pass
    return RP._pickled(value)


def _frames_for_serialize():
    base = _stamped(seed=19, holes=True, n_spectra=4, n_ions=10)
    named = base.set_index(pd.Index(np.arange(len(base)) * 2, name="row"))
    out = {
        "series": base,
        "with_attrs": base.assign().pipe(lambda d: (setattr(d, "attrs", {"segments": {"a": [1, 2]}}), d)[1]),
        "category": base.assign(role=base["role"].astype("category")),
        "named_index": named,
        "string_index": base.set_axis([f"r{i}" for i in range(len(base))]),
        "nullable": base.assign(n=pd.array([1, None] * (len(base) // 2), dtype="Int64")),
        "list_col": base.assign(mech=[["a"], []] * (len(base) // 2)),
        "mixed_object": base.assign(m=pd.Series([1, "a"] * (len(base) // 2), dtype=object)),
        "dup_cols": pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"]),
        "int_cols": pd.DataFrame([[1.0, 2.0]], columns=[0, 1]),
        "empty": base.iloc[:0],
        "no_cols": pd.DataFrame(index=range(3)),
        # attrs that do not survive the parquet metadata (a tuple comes back a list, an int key a str):
        # the record stores these pickled, and the column-at-a-time read-back must say so too
        "attrs_tuple": base.assign().pipe(lambda d: (setattr(d, "attrs", {"t": (1, 2)}), d)[1]),
        "attrs_int_key": base.assign().pipe(lambda d: (setattr(d, "attrs", {1: "a"}), d)[1]),
    }
    return out


@pytest.mark.parametrize("name", list(_frames_for_serialize()))
def test_the_record_stores_a_frame_as_the_whole_read_back_decided(name):
    from peaky.io import replay as RP
    v = _frames_for_serialize()[name]
    assert RP.serialize(v) == _old_serialize(v)
