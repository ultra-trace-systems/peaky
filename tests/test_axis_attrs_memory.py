"""Memory of the batch stages on a series that carries a large attrs record (no output moves).

A batch's time series can arrive with a large run record in `DataFrame.attrs` (per-item segments, warnings,
provenance: megabytes of nested containers on a large batch of stitched spectra), and pandas deep-copies a frame's
attrs into every frame derived from it. A stage that keeps one derived frame per spectrum keeps one copy of the
record per spectrum: the mass-axis stage's `axislock.bins_from_ts` (one sorted frame per spectrum), the brightness
(`sampling.brightness`, one frame per spectrum handed to `local_scoring.assess_snr_batch`) and the isotope checks'
stamped series (`iso_checks._Series.m0`, one frame per pair) each ran a large batch out of memory, and every
per-spectrum groupby paid a deep copy per group in CPU.

No stage reads the record. So `assign_batch.run` works on a shallow copy without it and puts it back only where it
reaches bytes (the final and the worker-transfer `_batch_ts.parquet`, the series handed to each per-file
`assign.run` -- whose replay key digests it -- and the series the run returns); `assign.run` drops it on the first
line of its body. The three stages above, the sidelobe flag and `_apply_axis` also drop or avoid it on their own,
since other callers hand them such frames.

Tests: (1) the record is not copied per spectrum (counted by wrapping pandas' deepcopy); (2) every changed function
returns what the code before it returned (reference copies of the old `bins_from_ts` and `_apply_axis` below), on
synthetic batches including stitched-like spectra and exact ties; (3) a whole offline batch keeps the record on
every frame that reaches bytes."""
import json

import numpy as np
import pandas as pd
import pandas.core.generic as _pgeneric
import pyarrow.parquet as pq
import pytest

from peaky.assignment import assign as A
from peaky.batch import assign_batch as AB
from peaky.batch import axislock as AL
from peaky.batch import iso_checks as IC
from peaky.batch import massqc as MQ
from peaky.batch import sampling as SS
from peaky.batch import timeseries as TS
from peaky.batch.wave import WaveFit
from peaky.io import io_mascope as IO
from peaky.io import local_scoring as LS
from tests.test_axislock import _batch as _lock_batch
from tests.test_axislock import _flat, _stepped

MARK = "__record_marker__"


def _record(kb: int = 64) -> dict:
    """A run record like a loader's: nested containers, ~``kb`` KB of JSON, with a marker key the counter keys on."""
    return {MARK: True,
            "segments": {f"item{i:04d}": [{"index": j, "key": f"S{i}-{j}", "lo": 40.0 + j, "hi": 600.0}
                                          for j in range(8)] for i in range(kb // 2)},
            "warnings": [], "failures": [], "complete": True}


@pytest.fixture(autouse=True)
def _no_axis_left_behind():
    IO.clear_axis_correction()
    yield
    IO.clear_axis_correction()


@pytest.fixture
def record_copies(monkeypatch):
    """Counts the deep copies pandas makes of a frame's attrs record (the marker key) while the test runs."""
    real = _pgeneric.deepcopy
    n = {"copies": 0}

    def counting(obj, *a, **k):
        if isinstance(obj, dict) and MARK in obj:
            n["copies"] += 1
        return real(obj, *a, **k)

    monkeypatch.setattr(_pgeneric, "deepcopy", counting)
    return n


def _quiet(*a, **k):
    return None


# --------------------------------------------------------------------------- #
# reference copies of the code before the change (identity tests)
# --------------------------------------------------------------------------- #
def _bins_reference(ts: pd.DataFrame, sample_col: str = "sample_item_id") -> AL.Bins:
    """axislock.bins_from_ts as it was (one sorted frame per spectrum, a groupby loop)."""
    use_area = "area" in ts.columns and pd.to_numeric(ts["area"], errors="coerce").gt(0).mean() > 0.9
    cols = [sample_col, "mz", "height"] + (["area"] if use_area else [])
    t = ts[cols].copy()
    t["mz"] = pd.to_numeric(t["mz"], errors="coerce")
    t["height"] = pd.to_numeric(t["height"], errors="coerce")
    t = t[np.isfinite(t["mz"]) & np.isfinite(t["height"]) & (t["height"] > 0)]
    inten = "area" if use_area else "height"
    if use_area:
        t["area"] = pd.to_numeric(t["area"], errors="coerce")
        t = t[t["area"] > 0]
    t = t.sort_values("mz").reset_index(drop=True)
    n = int(t[sample_col].nunique())
    edge = t.groupby(sample_col)["height"].quantile(0.01)
    floor = AL.FLOOR_X * float(edge.median()) if len(edge) else 0.0
    m = t["mz"].to_numpy()
    gap = np.diff(m) / m[1:] * 1e6 if len(m) > 1 else np.array([])
    t["bin"] = np.concatenate([[0], np.cumsum(gap > AL.BIN_PPM)]) if len(m) else []
    allpk = t
    t = t.sort_values("height", ascending=False).drop_duplicates(["bin", sample_col]).reset_index(drop=True)
    lines = {"13C": AL.D13C, **{el: d for el, (d, _) in AL.HEAVY_LINES.items()}}
    ratio = {k: np.full(len(t), np.nan) for k in lines}
    full = {sid: g.sort_values("mz") for sid, g in allpk.groupby(sample_col)}
    for sid, g in t.groupby(sample_col):
        gs = full[sid]
        gm, gi = gs["mz"].to_numpy(), gs[inten].to_numpy()
        for k, d in lines.items():
            tgt = g["mz"].to_numpy() + d
            jj, ok = AL._nearest(gm, tgt, 2.0)
            ratio[k][g.index.to_numpy()] = np.where(ok, gi[jj] / g[inten].to_numpy(), np.nan)
    for k in lines:
        t[f"r_{k}"] = ratio[k]
    for el in AL.HEAVY_LINES:
        t[f"has_{el}"] = t[f"r_{el}"].notna().astype(float)
    agg = t.groupby("bin").agg(
        mz=("mz", "median"), h=("height", "median"), area=(inten, "median"),
        n_files=(sample_col, "nunique"), r13=("r_13C", "median"),
        **{f"r_{el}": (f"r_{el}", "median") for el in AL.HEAVY_LINES},
        **{f"f_{el}": (f"has_{el}", "mean") for el in AL.HEAVY_LINES})
    agg["frac"] = agg["n_files"] / max(n, 1)
    agg = agg.reset_index().sort_values("mz").reset_index(drop=True)
    bm, bh = agg["mz"].to_numpy(), agg["h"].to_numpy()
    child = np.zeros(len(agg), dtype=bool)
    for d, x in AL.ISO_SHIFTS:
        jj, ok = AL._nearest(bm, bm - d, AL.ISO_CHILD_PPM)
        child |= ok & (bh[jj] >= x * bh) & (jj != np.arange(len(bm)))
    agg["iso_child"] = child
    return AL.Bins(table=agg, n_spectra=n, floor=floor, intensity=inten)


def _apply_reference(ts, fit, info, where, log):
    """assign_batch._apply_axis as it was (a deep copy of the whole series; the correction predicted twice)."""
    mz = ts["mz"].to_numpy(dtype=float)
    if hasattr(fit, "for_item"):
        new = mz.copy()
        shift = np.zeros(len(mz))
        inside = np.zeros(len(mz), dtype=bool)
        sids = ts["sample_item_id"].astype(str).to_numpy()
        for sid in pd.unique(sids):
            sel = np.flatnonzero(sids == sid)
            try:
                it = fit.for_item(sid)
            except KeyError:
                continue
            ins = np.asarray(MQ.in_scope(it, mz[sel]), dtype=bool)
            inside[sel] = ins
            if ins.any():
                shift[sel[ins]] = it.predict(mz[sel[ins]], extrapolate=True)
            new[sel] = MQ.apply_correction(it, mz[sel])
    else:
        inside = MQ.in_scope(fit, mz)
        shift = np.zeros(len(mz))
        if inside.any():
            shift[inside] = fit.predict(mz[inside], extrapolate=True)
        new = MQ.apply_correction(fit, mz)
    ts = ts.copy()
    ts["mz"] = new
    ts[AB.AXIS_COL] = shift
    moved = shift[inside] if inside.any() else np.array([0.0])
    info.update(applied=True, n_peaks=int(len(mz)), n_corrected=int(inside.sum()),
                frac_outside=round(float(1 - inside.mean()), 4) if len(mz) else None,
                shift_ppm={"min": round(float(np.min(moved)), 3),
                           "median": round(float(np.median(moved)), 3),
                           "max": round(float(np.max(moved)), 3)})
    log(f"[mass-axis] APPLIED {info.get('verdict')}: m/z corrected by "
        f"{info['shift_ppm']['min']:+.2f}..{info['shift_ppm']['max']:+.2f} ppm "
        f"({info['n_corrected']} of {info['n_peaks']} peaks) {where}")
    return ts


def _same_bins(a: AL.Bins, b: AL.Bins):
    pd.testing.assert_frame_equal(a.table, b.table, check_exact=True)
    assert list(a.table.columns) == list(b.table.columns)
    for c in a.table.columns:
        assert a.table[c].dtype == b.table[c].dtype, c
        assert np.ascontiguousarray(a.table[c].to_numpy()).tobytes() == \
            np.ascontiguousarray(b.table[c].to_numpy()).tobytes(), c
    assert a.n_spectra == b.n_spectra and a.intensity == b.intensity
    assert (a.floor == b.floor) or (np.isnan(a.floor) and np.isnan(b.floor))


# --------------------------------------------------------------------------- #
# synthetic series
# --------------------------------------------------------------------------- #
def _stitched(n_spectra=30, n_ions=120, seed=0, exact_repeats=False) -> pd.DataFrame:
    """Stitched-like spectra: every spectrum holds the same ions (two windows that overlap, so an ion inside the
    overlap is picked twice, a few ppm apart), their 13C lines, and noise; `exact_repeats` puts one m/z value
    in several spectra exactly (a replayed segment)."""
    rng = np.random.default_rng(seed)
    ions = np.sort(rng.uniform(60.0, 600.0, n_ions))
    base = np.exp(rng.normal(np.log(500.0), 1.0, n_ions))
    rows = []
    for s in range(n_spectra):
        sid = f"item-{s:03d}"
        f = rng.uniform(0.6, 1.4)
        for m, h in zip(ions, base):
            mz = m if exact_repeats and s % 3 == 0 else m * (1 + rng.normal(0, 0.3) * 1e-6)
            rows.append((sid, mz, h * f, h * f * 1e-3))
            if 280.0 < m < 320.0:                       # the windows' overlap: picked twice
                rows.append((sid, mz * (1 + 3e-6), h * f * 0.9, h * f * 0.9e-3))
            rows.append((sid, mz + AL.D13C, h * f * 0.08, h * f * 0.08e-3))
        for _ in range(40):
            h = rng.uniform(5.0, 20.0)
            rows.append((sid, rng.uniform(55.0, 610.0), h, h * 1e-3))
    order = rng.permutation(len(rows))
    return pd.DataFrame([rows[i] for i in order], columns=["sample_item_id", "mz", "height", "area"])


def _ties(seed=1) -> pd.DataFrame:
    """Exact ties: the same (spectrum, m/z) twice at different heights -- with a parent 1.00336 below, so the
    13C read lands on the tie -- spectra larger than a small-sort cutoff, equal heights across rows, and equal
    m/z across spectra."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(8):
        sid = f"t{s}"
        for k in range(60):
            m = 100.0 + 2.5 * k
            rows.append((sid, m, 1000.0 + 10 * k, 1.0 + k))
            rows.append((sid, m + AL.D13C, 50.0 + k, 0.05 + k * 0.01))
            rows.append((sid, m + AL.D13C, 70.0 + k, 0.07 + k * 0.01))     # the exact tie
            rows.append((sid, m + 0.4, 333.0, 0.333))                      # a height tie
    order = rng.permutation(len(rows))
    return pd.DataFrame([rows[i] for i in order], columns=["sample_item_id", "mz", "height", "area"])


def _odd(seed=2) -> pd.DataFrame:
    """Rows the build drops or keeps on purpose: missing / infinite m/z, zero and negative heights, a missing
    sample id (kept by the m/z chain, left out of the per-spectrum reads), and areas missing on some rows."""
    ts = _stitched(n_spectra=6, n_ions=40, seed=seed)
    ts.loc[ts.index[:5], "mz"] = np.nan
    ts.loc[ts.index[5:8], "mz"] = np.inf
    ts.loc[ts.index[8:12], "height"] = 0.0
    ts.loc[ts.index[12:14], "height"] = -3.0
    ts.loc[ts.index[14:20], "sample_item_id"] = None
    ts.loc[ts.index[20:25], "area"] = np.nan
    return ts


def _cases():
    st = _lock_batch(_stepped)[0]
    cases = {
        "stepped": st,
        "stitched": _stitched(),
        "stitched_exact": _stitched(exact_repeats=True, seed=4),
        "ties": _ties(),
        "odd": _odd(),
        "height_only": _stitched(n_spectra=5, seed=5).assign(area=0.0),
        "int_ids": _stitched(n_spectra=5, seed=6).assign(
            sample_item_id=lambda d: d["sample_item_id"].str[-3:].astype(int)),
        "categorical_ids": _stitched(n_spectra=5, seed=7).assign(
            sample_item_id=lambda d: d["sample_item_id"].astype("category")),
        "one_spectrum": _stitched(n_spectra=1, seed=8),
        "one_row": pd.DataFrame({"sample_item_id": ["a"], "mz": [200.0], "height": [10.0], "area": [0.1]}),
        "empty": pd.DataFrame({"sample_item_id": pd.Series([], dtype=object), "mz": pd.Series([], dtype=float),
                               "height": pd.Series([], dtype=float), "area": pd.Series([], dtype=float)}),
    }
    return cases


CASES = _cases()


# --------------------------------------------------------------------------- #
# axislock.bins_from_ts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_bins_table_is_the_reference_build_byte_for_byte(name):
    ts = CASES[name].copy()
    _same_bins(AL.bins_from_ts(ts), _bins_reference(ts))


@pytest.mark.parametrize("name", ["stitched", "ties"])
def test_the_bins_table_does_not_depend_on_the_attrs_record(name):
    ts = CASES[name].copy()
    rec = ts.copy()
    rec.attrs = _record(32)
    _same_bins(AL.bins_from_ts(rec), _bins_reference(ts))
    assert rec.attrs[MARK]                               # the caller's frame keeps its record


def test_bins_from_ts_copies_the_record_a_fixed_number_of_times_not_once_per_spectrum(record_copies):
    counts = {}
    for n in (4, 40):
        ts = _stitched(n_spectra=n, n_ions=30)
        ts.attrs = _record(16)
        record_copies["copies"] = 0
        AL.bins_from_ts(ts)
        counts[n] = record_copies["copies"]
    assert counts[4] == counts[40] and counts[40] <= 8, counts


def test_the_reference_build_does_copy_it_once_per_spectrum(record_copies):
    """The counter sees the leak the change removes (guards the test above against a counter that sees nothing)."""
    ts = _stitched(n_spectra=20, n_ions=20)
    ts.attrs = _record(16)
    _bins_reference(ts)
    assert record_copies["copies"] >= 3 * 20


def test_a_lock_fit_is_unchanged_on_a_stepped_and_a_flat_axis(monkeypatch):
    for axis in (_stepped, _flat):
        ts = _lock_batch(axis, seed=2)[0]
        ts.attrs = _record(16)
        m_new, i_new = AL.fit(ts.copy(), polarity="-", log=_quiet)
        monkeypatch.setattr(AL, "bins_from_ts", _bins_reference)
        m_old, i_old = AL.fit(ts.copy(), polarity="-", log=_quiet)
        monkeypatch.undo()
        assert json.dumps(i_new, sort_keys=True, default=str) == json.dumps(i_old, sort_keys=True, default=str)
        assert (m_new is None) == (m_old is None)
        if m_new is not None:
            assert json.dumps(m_new.as_dict(), sort_keys=True) == json.dumps(m_old.as_dict(), sort_keys=True)


# --------------------------------------------------------------------------- #
# assign_batch._apply_axis and measure_axis
# --------------------------------------------------------------------------- #
def _trend(lo=70.0, hi=500.0) -> WaveFit:
    return WaveFit(coef=[2.0, -1.0], p=-0.5, domain=(hi ** -0.5, lo ** -0.5), mz_range=(lo, hi),
                   K=1, n=10, n_clipped=0, resid_ppm=0.1, raw_ppm=1.0, loo_ppm=0.1, span_ppm=2.0, share=0.9)


def _const(ppm=1.5) -> WaveFit:
    return WaveFit(coef=[ppm], p=-0.5, domain=(500 ** -0.5, 70 ** -0.5), mz_range=(70.0, 500.0), K=0,
                   n=10, n_clipped=0, resid_ppm=0.1, raw_ppm=0.1, loo_ppm=0.1, span_ppm=0.0, share=0.0)


class _PerItem:
    """A band-step frame's interface (`for_item`): one wave per item, a KeyError for an item it does not hold."""

    def __init__(self, fits):
        self.fits = fits

    def for_item(self, sid):
        return self.fits[sid]


def _fits():
    ts = _stitched(n_spectra=6, n_ions=50, seed=11)
    ids = sorted(ts["sample_item_id"].unique())
    per = _PerItem({s: (_trend() if i % 2 else _const(0.5 + i)) for i, s in enumerate(ids[:-1])})
    lock = AL.fit(_lock_batch(_stepped)[0], polarity="-", log=_quiet)[0]
    return ts, {"trend": _trend(), "constant": _const(), "per_item": per, "locks": lock}


@pytest.mark.parametrize("kind", ["trend", "constant", "per_item", "locks"])
def test_apply_axis_returns_the_reference_series_and_info(kind):
    ts, fits = _fits()
    if kind == "locks":
        ts = _lock_batch(_stepped)[0]
    ts.attrs = _record(16)
    fit = fits[kind]
    info_new, info_old = {"verdict": "v"}, {"verdict": "v"}
    new = AB._apply_axis(ts, fit, info_new, "here", _quiet)
    old = _apply_reference(ts, fit, info_old, "here", _quiet)
    pd.testing.assert_frame_equal(new, old, check_exact=True)
    assert new["mz"].to_numpy().tobytes() == old["mz"].to_numpy().tobytes()
    assert new[AB.AXIS_COL].to_numpy().tobytes() == old[AB.AXIS_COL].to_numpy().tobytes()
    assert new.attrs == ts.attrs == old.attrs and list(new.attrs) == list(ts.attrs)
    assert json.dumps(info_new, sort_keys=True) == json.dumps(info_old, sort_keys=True)


def test_apply_axis_copies_no_column_it_does_not_change():
    ts, fits = _fits()
    ts.attrs = _record(16)
    before = ts.copy()
    out = AB._apply_axis(ts, fits["trend"], {}, "here", _quiet)
    assert np.shares_memory(out["height"].to_numpy(), ts["height"].to_numpy())     # shallow: no data copied
    pd.testing.assert_frame_equal(ts, before, check_exact=True)                     # the input is not changed
    assert AB.AXIS_COL not in ts.columns and ts.attrs == before.attrs


@pytest.mark.parametrize("axis,want", [(_stepped, "axis_steps"), (_flat, "axis_ok")])
def test_measure_axis_returns_the_reference_series_info_and_locks(monkeypatch, axis, want):
    ts = _lock_batch(axis, seed=0)[0]
    ts.attrs = _record(16)
    out_new, info_new, tab_new = AB.measure_axis(ts, "NO3", "orbitrap", log=_quiet)
    monkeypatch.setattr(AL, "bins_from_ts", _bins_reference)
    monkeypatch.setattr(AB, "_apply_axis", _apply_reference)
    out_old, info_old, tab_old = AB.measure_axis(ts, "NO3", "orbitrap", log=_quiet)
    assert info_new["verdict"] == want
    pd.testing.assert_frame_equal(info_new.pop("_locks_table"), info_old.pop("_locks_table"), check_exact=True)
    assert json.dumps(info_new, sort_keys=True) == json.dumps(info_old, sort_keys=True)
    pd.testing.assert_frame_equal(out_new, out_old, check_exact=True)
    assert out_new.attrs == out_old.attrs == ts.attrs
    assert tab_new is None and tab_old is None


# --------------------------------------------------------------------------- #
# the downstream stages that kept one frame per spectrum / per pair
# --------------------------------------------------------------------------- #
def _per_peak(n_spectra, seed=0) -> pd.DataFrame:
    ts = _stitched(n_spectra=n_spectra, n_ions=40, seed=seed)
    rng = np.random.default_rng(seed)
    ts["peak_id"] = [f"p{i}" for i in range(len(ts))]
    ts["signal_to_noise"] = ts["height"] / 3.0 * rng.uniform(0.8, 1.2, len(ts))
    return ts


def test_brightness_is_unchanged_and_copies_the_record_a_fixed_number_of_times(record_copies):
    counts = {}
    for n in (4, 24):
        ts = _per_peak(n)
        plain_sn, plain_rec = SS.brightness(ts)
        ts.attrs = _record(16)
        record_copies["copies"] = 0
        sn, rec = SS.brightness(ts)
        counts[n] = record_copies["copies"]
        pd.testing.assert_series_equal(sn, plain_sn, check_exact=True)
        assert json.dumps(rec, sort_keys=True, default=str) == json.dumps(plain_rec, sort_keys=True, default=str)
        assert ts.attrs[MARK]
    assert counts[4] == counts[24] and counts[24] <= 6, counts


def test_assess_snr_batch_on_a_frame_copies_the_record_a_fixed_number_of_times(record_copies):
    counts = {}
    for n in (4, 24):
        ts = _per_peak(n, seed=3)
        plain = LS.assess_snr_batch(ts)
        ts.attrs = _record(16)
        record_copies["copies"] = 0
        got = LS.assess_snr_batch(ts)
        counts[n] = record_copies["copies"]
        assert json.dumps(got, sort_keys=True, default=str) == json.dumps(plain, sort_keys=True, default=str)
    assert counts[4] == counts[24] and counts[24] <= 6, counts


def _stamped(n_spectra, seed=0) -> pd.DataFrame:
    ts = _stitched(n_spectra=n_spectra, n_ions=30, seed=seed)
    k = (ts["mz"] * 7).astype(int) % 9
    ts["role"] = np.where(k < 5, "M0", np.where(k < 7, "iso_child", None))
    ts["neutral_formula"] = np.where(k < 5, "C" + (k + 3).astype(str) + "H8O4", None)
    ts["adduct"] = np.where(k < 5, "[M+NO3]-", None)
    ts["iso_label"] = np.where(k == 5, "13C", "")
    ts["ion_formula"] = ts["neutral_formula"]
    return ts


def test_the_stamped_series_keeps_no_record_and_reads_the_same_arrays(record_copies):
    counts = {}
    for n in (4, 24):
        ts = _stamped(n)
        plain = IC._Series(ts)
        ts.attrs = _record(16)
        record_copies["copies"] = 0
        got = IC._Series(ts)
        counts[n] = record_copies["copies"]
        assert not hasattr(got, "t") and all(g.attrs == {} for g in got.m0.values())
        assert list(got.m0) == list(plain.m0)
        for key in plain.m0:
            pd.testing.assert_frame_equal(got.m0[key], plain.m0[key], check_exact=True)
        for a in ("code", "mz", "h", "a", "snr", "edge", "key", "pair_code"):
            assert np.array_equal(getattr(got, a), getattr(plain, a), equal_nan=True), a
    assert counts[4] == counts[24] and counts[24] <= 2, counts


def _ringing(n_rows, n_spectra=24, seed=9):
    """Bright parents with a weak line 8 mDa above each at a locked share of the parent (a side lobe), in every
    spectrum, and a merged ledger holding those lines: every merged row runs the per-row track test."""
    rng = np.random.default_rng(seed)
    parents = 150.0 + 7.3 * np.arange(n_rows)
    rows = []
    for s in range(n_spectra):
        for p in parents:
            h = 1e5 * rng.uniform(0.8, 1.2)
            rows.append((f"item-{s:03d}", p * (1 + rng.normal(0, 0.2) * 1e-6), h))
            rows.append((f"item-{s:03d}", (p + 0.008) * (1 + rng.normal(0, 0.2) * 1e-6), h * 0.007))
    ts = pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])
    merged = pd.DataFrame({"mz": parents + 0.008, "neutral_formula": [f"C{5 + i}H8O4" for i in range(n_rows)],
                           "adduct": "[M+NO3]-", "tier": "Assigned"})
    return ts, merged


def test_the_sidelobe_flag_is_unchanged_and_copies_the_record_a_fixed_number_of_times(record_copies):
    counts = {}
    for n in (3, 12):
        ts, merged = _ringing(n)
        m_plain = merged.copy()
        r_plain = TS.flag_sidelobe_channels(m_plain, ts, log=_quiet)
        assert r_plain["checked"] == n and r_plain["suspect"] == n      # every row runs the per-row test
        ts.attrs = _record(16)
        record_copies["copies"] = 0
        m_got = merged.copy()
        r_got = TS.flag_sidelobe_channels(m_got, ts, log=_quiet)
        counts[n] = record_copies["copies"]
        assert r_got == r_plain
        pd.testing.assert_frame_equal(m_got, m_plain, check_exact=True)
    assert counts[3] == counts[12] and counts[12] <= 8, counts


# --------------------------------------------------------------------------- #
# the run: strip once, put the record back where it reaches bytes
# --------------------------------------------------------------------------- #
def test_the_batch_helpers_strip_a_shallow_copy_and_put_the_record_back_in_order():
    ts = _stitched(n_spectra=3, n_ions=10)
    ts.attrs = _record(8)
    bare, rec = AB._series_without_attrs(ts)
    assert bare.attrs == {} and ts.attrs[MARK] and rec == ts.attrs
    assert np.shares_memory(bare["mz"].to_numpy(), ts["mz"].to_numpy())
    plain = ts.copy()
    plain.attrs = {}
    assert AB._series_without_attrs(plain)[0] is plain
    assert AB._series_without_attrs(None) == (None, {})
    bare.attrs["added"] = 1                         # a key a stage set on the working frame stays, after the record
    back = AB._series_with_attrs(bare, rec)
    assert list(back.attrs) == list(rec) + ["added"] and back.attrs[MARK]
    assert np.shares_memory(back["mz"].to_numpy(), ts["mz"].to_numpy()) and bare.attrs == {"added": 1}
    assert AB._series_with_attrs(bare, {}) is bare and AB._series_with_attrs(None, rec) is None


def test_assign_run_drops_the_record_first_and_keeps_the_callers_frame():
    ts = _stitched(n_spectra=2, n_ions=5)
    ts.attrs = _record(8)
    got = A._series_without_attrs(ts)
    assert got.attrs == {} and ts.attrs[MARK] and np.shares_memory(got["mz"].to_numpy(), ts["mz"].to_numpy())
    assert A._series_without_attrs(None) is None
    import inspect
    body = inspect.getsource(A.run).split('"""')[2].lstrip().splitlines()
    assert body[0].strip() == "ts_peaks = _series_without_attrs(ts_peaks)"


def test_a_whole_offline_batch_keeps_the_record_wherever_it_reaches_bytes(tmp_path, monkeypatch):
    from tests.test_massqc import _orbi_batch
    from tests.test_mass_axis import _run_offline
    from peaky.chem import reference_ions as RI
    ts = _orbi_batch(np.random.default_rng(41), RI.nitrate())
    ts.attrs = _record(16)
    want = dict(ts.attrs)
    seen = {"call": [], "body": [], "brightness": [], "axis": []}
    real_run, real_state = A.run, A._RunState
    real_b, real_m = SS.brightness, AB.measure_axis

    def spy_run(sid, *a, **k):
        seen["call"].append(dict(k["ts_peaks"].attrs))
        return real_run(sid, *a, **k)

    def spy_state(*a, **k):
        seen["body"].append(dict(k["ts_peaks"].attrs))
        return real_state(*a, **k)

    def spy_b(peaks, *a, **k):
        seen["brightness"].append(dict(peaks.attrs))
        return real_b(peaks, *a, **k)

    def spy_m(ts_, *a, **k):
        seen["axis"].append(dict(ts_.attrs))
        return real_m(ts_, *a, **k)

    monkeypatch.setattr(A, "run", spy_run)
    monkeypatch.setattr(A, "_RunState", spy_state)
    monkeypatch.setattr(SS, "brightness", spy_b)
    monkeypatch.setattr(AB, "measure_axis", spy_m)
    res, _ = _run_offline(ts, tmp_path)
    assert res["summary"]["mass_axis"]["applied"]
    # the stages read the series without it
    assert seen["axis"] == [{}] and seen["brightness"] and all(b == {} for b in seen["brightness"])
    # each per-file run is handed the series WITH it (its replay key digests it) and its body drops it
    assert seen["call"] and all(c == want for c in seen["call"])
    assert seen["body"] and all(b == {} for b in seen["body"])
    # the bytes: the final _batch_ts.parquet keeps it, as pandas writes it; the returned series keeps it
    meta = pq.read_schema(tmp_path / "per_file" / "_batch_ts.parquet").metadata
    assert json.loads(meta[b"PANDAS_ATTRS"]) == want
    assert meta[b"PANDAS_ATTRS"] == json.dumps(want).encode()
    assert res["ts_peaks"].attrs == want and list(res["ts_peaks"].attrs) == list(want)
    assert ts.attrs == want                         # the caller's frame is not stripped in place


def test_the_worker_transfer_copy_is_the_series_with_the_record():
    """The -j transfer parquet is written from the frame each per-file run is handed (the one with the record): a
    source-level guard on the two lines (no worker is spawned here)."""
    import inspect
    src = inspect.getsource(AB.run)
    assert 'assign_kw.setdefault("ts_peaks", _series_with_attrs(ts_peaks, ts_attrs))' in src
    assert '_ts = assign_kw.get("ts_peaks")' in src and "_ts.to_parquet(ts_path)" in src
