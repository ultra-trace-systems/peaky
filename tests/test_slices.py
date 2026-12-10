"""Long files cut into time slices (batch/slices.py, io_mascope's slice fetchers).

Everything here is offline: the planner and the slice-row builder are pure, and the
fetchers run against `_FakeSamples`, a stand-in for the SDK's samples resource that
behaves like the server measured on an 18-h Orbitrap file:
  * a time-ranged read lists only the peaks whose per-scan time series exists and
    warns "N peak(s) were excluded because their timeseries have not been computed yet";
  * its height / area are the window's, but its signal_to_noise is the WHOLE FILE's;
  * `compute_peak_timeseries` raises HTTP 400 (it asks /peaks with areas=heights=False);
  * `get_peak_timeseries(peak_id=...)` computes and stores one peak's series.
Each test names what it fails without.
"""
import json
import math
import types

import numpy as np
import pandas as pd
import pytest

from peaky.batch import slices as SL
from peaky.io import io_mascope as IO

T0, T1 = 12.3, 65310.6            # a synthetic 18.1-h file's first / last scan (s)


# ------------------------------------------------------------------ planner

def _samples(rows):
    return pd.DataFrame(rows, columns=["sample_item_id", "sample_item_name", "datetime_utc", "t0", "t1"])


def test_virtual_id_round_trip():
    vid = SL.virtual_id("abc", 12, 1812)
    assert vid == "abc@12-1812"
    assert SL.parse_virtual_id(vid) == ("abc", 12, 1812)
    assert SL.parse_virtual_id("abc") is None          # a plain sample id is not a slice
    assert SL.is_virtual_id(vid) and not SL.is_virtual_id("abc")


def test_long_file_cut_into_30_min_slices_tail_absorbed():
    s = _samples([("L", "long", "2024-01-01T00:00:00Z", T0, T1)])
    p = SL.plan_slices(s)
    assert p.sliced.all() and (p.parent_sample_item_id == "L").all()
    # outer edges are whole seconds that hold every scan: floor(t0), ceil(t1)
    assert p.slice_t0.iloc[0] == 12 and p.slice_t1.iloc[-1] == 65311
    # contiguous, no gap and no overlap
    assert (p.slice_t0.iloc[1:].to_numpy() == p.slice_t1.iloc[:-1].to_numpy()).all()
    width = (p.slice_t1 - p.slice_t0).to_numpy()
    # 65299 s = 36 x 1800 + 499 s: the 499-s tail is under half a slice, so the last slice absorbs it
    assert len(p) == 36 and (width[:-1] == 1800).all() and width[-1] == 1800 + 499
    assert p.sample_item_id.iloc[0] == "L@12-1812"


def test_tail_of_half_a_slice_or_more_is_its_own_slice():
    s = _samples([("M", "m", "2024-01-01T00:00:00Z", 0.0, 80 * 60.0)])
    p = SL.plan_slices(s)
    assert list(p.slice_t1 - p.slice_t0) == [1800, 1800, 1200]


def test_files_up_to_the_threshold_are_not_sliced():
    s = _samples([("A", "a", "2024-01-01T00:00:00Z", 0.0, 30 * 60.0),
                  ("B", "b", "2024-01-01T01:00:00Z", 0.0, 60 * 60.0),     # exactly 60 min: not longer
                  ("C", "c", "2024-01-01T02:00:00Z", 0.0, 67 * 60.0)])
    p = SL.plan_slices(s)
    a, b, c = (p[p.parent_sample_item_id == k] for k in "ABC")
    assert len(a) == 1 and not a.sliced.any() and a.sample_item_id.iloc[0] == "A"
    assert len(b) == 1 and not b.sliced.any()
    # 67 min = 30 + 30 + 7: the 7-min tail is absorbed -> 30 + 37
    assert c.sliced.all() and list(c.slice_t1 - c.slice_t0) == [1800, 2220]


def test_slice_datetime_is_the_file_start_plus_the_slice_start():
    s = _samples([("L", "long", "2023-03-05T06:00:00Z", T0, T1)])
    p = SL.plan_slices(s)
    start = pd.Timestamp("2023-03-05T06:00:00Z")
    assert p.datetime_utc.iloc[0] == start + pd.Timedelta(seconds=12)
    assert p.datetime_utc.iloc[2] == start + pd.Timedelta(seconds=12 + 3600)


def test_zero_disables_and_negative_refuses():
    s = _samples([("L", "long", "2024-01-01T00:00:00Z", T0, T1)])
    for kw in ({"slice_above": 0}, {"slice_min": 0}):
        p = SL.plan_slices(s, **kw)
        assert len(p) == 1 and not p.sliced.any() and p.sample_item_id.iloc[0] == "L"
    with pytest.raises(ValueError):
        SL.plan_slices(s, slice_min=-5)
    with pytest.raises(ValueError):
        SL.config_record(slice_above=-1)


def test_unknown_length_is_not_sliced():
    s = _samples([("N", "n", "2024-01-01T00:00:00Z", np.nan, np.nan)])
    p = SL.plan_slices(s)
    assert len(p) == 1 and not p.sliced.any()


def test_slice_longer_than_the_file_leaves_it_whole():
    # threshold 10 min, slices of 30 min, a 20-min file: one slice = the file -> not sliced
    s = _samples([("S", "s", "2024-01-01T00:00:00Z", 0.0, 20 * 60.0)])
    p = SL.plan_slices(s, slice_above=10, slice_min=30)
    assert len(p) == 1 and not p.sliced.any()


def test_config_record_says_the_slices_are_wired():
    rec = SL.config_record(60, 30)
    assert rec["slice_above_min"] == 60 and rec["slice_min"] == 30 and rec["enabled"]
    assert rec["wired_into_selection"] is True
    assert SL.config_record(0, 30)["enabled"] is False


# ------------------------------------------------------------------ S/N of a slice

def test_slice_sn_formula():
    # file S/N x (slice height / file height) x sqrt(slice length / file length)
    got = SL.slice_sn(20.0, 30.0, 10.0, 1800.0, 7200.0)
    assert math.isclose(got, 20 * 3 * 0.5)


def _file_frame():
    return pd.DataFrame({"sample_item_id": "L", "peak_id": ["p1", "p2", "p3"], "mz": [100.0, 200.0, 300.0],
                         "sparsity": [0.1, 0.2, 0.3], "signal_to_noise": [4.0, 50.0, np.nan],
                         "area": [1.0, 2.0, 3.0], "height": [10.0, 100.0, 1.0]})


def test_slice_rows_scale_a_file_level_sn():
    f = _file_frame()
    w = f.copy()
    w["height"] = [80.0, 100.0, 0.0]                  # p1 bright here, p3 absent from the window
    w["area"] = [8.0, 2.0, 0.0]
    sl = pd.Series({"sample_item_id": "L@0-1800", "parent_sample_item_id": "L", "slice_t0": 0, "slice_t1": 1800,
                    "datetime_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "sample_item_name": "long @0-1800s",
                    "file_t0": 0.0, "file_t1": 7200.0})
    rows = SL.slice_rows(w, f, sl)
    assert list(rows.peak_id) == ["p1", "p2"]        # zero height = not in this slice
    assert (rows.sample_item_id == "L@0-1800").all() and (rows.parent_sample_item_id == "L").all()
    assert (rows.sn_source == "file_scaled").all()
    p1 = rows.set_index("peak_id").loc["p1"]
    assert math.isclose(p1.signal_to_noise, 4.0 * 8.0 * 0.5)       # 4 x (80/10) x sqrt(1800/7200) = 16
    assert p1.signal_to_noise_file == 4.0 and p1.height_file == 10.0
    for col in ("sample_item_id", "sample_item_name", "datetime_utc", "peak_id", "mz", "height", "area",
                "signal_to_noise"):
        assert col in rows.columns


def test_slice_rows_keep_a_window_sn_as_given():
    f = _file_frame()
    w = f.copy()
    w["height"] = [80.0, 100.0, 1.0]
    w["signal_to_noise"] = [9.0, 51.0, np.nan]        # differs from the file's: the server measured the window
    sl = pd.Series({"sample_item_id": "L@0-1800", "parent_sample_item_id": "L", "slice_t0": 0, "slice_t1": 1800,
                    "datetime_utc": pd.Timestamp("2024-01-01T00:00:00Z"), "sample_item_name": "x",
                    "file_t0": 0.0, "file_t1": 7200.0})
    rows = SL.slice_rows(w, f, sl).set_index("peak_id")
    assert list(rows.sn_source) == ["window", "window", "none"]     # p3: the file's S/N is unknown
    assert rows.loc["p1"].signal_to_noise == 9.0 and np.isnan(rows.loc["p3"].signal_to_noise)


# ------------------------------------------------------------------ fake server

class _HTTP400(Exception):
    status_code = 400
    message = ("Invalid value. You need to request either peak areas, peak heights, or both.")


class _HTTP404(Exception):
    status_code = 404
    message = "peak not found"


class _HTTP500(Exception):
    status_code = 500
    message = "Unexpected error"


class _API403(Exception):
    """The API's own 403 (its JSON text): the token may not read this sample."""
    status_code = 403
    message = "You do not have permission to perform this action."


class _Dropped(Exception):
    """A dropped connection: not about one peak, so the run stops (and resumes later)."""


class _FakeSamples:
    def __init__(self, n=6, have=(), sdk_works=False, fail=(), drop_after=None, scan_s=60.0, ghost=()):
        self.ids = [f"pk{i}" for i in range(n)]
        self.ghost = list(ghost)                 # peaks a ranged read lists that the whole read does not
        self.have = set(have) | set(self.ghost)
        self.sdk_works = sdk_works
        self.fail = set(fail)
        self.fail500 = set()
        self.fail403 = set()
        self.drop_after = drop_after
        self.ts_calls = []
        self.reads = []
        self.times = np.arange(T0, T1, scan_s)
        self.rng = np.random.default_rng(3)
        self.series, self.file_h, self.file_sn, self.mz = {}, {}, {}, {}
        for i, pid in enumerate(self.ids + self.ghost):
            self._add(pid, i)

    def _add(self, pid, i):
        # pk0 is a short bright episode in the first hour, the rest are steady
        h = np.full(len(self.times), 10.0 * (i + 1)) * (1 + 0.01 * self.rng.standard_normal(len(self.times)))
        if i == 0:
            h = np.where(self.times < 3600, 400.0, 1.0)
        self.series[pid] = h
        self.file_h[pid] = float(h.mean())
        self.file_sn[pid] = 2.0 * (i + 1)
        self.mz[pid] = 100.0 + i

    def repick(self, drop=(), add=()):
        """The server re-picks the sample's peaks: `drop` vanish, `add` are new (no time series yet)."""
        self.ids = [p for p in self.ids if p not in set(drop)]
        for pid in add:
            self._add(pid, len(self.series))
            self.ids.append(pid)

    def _frame(self, ids, heights):
        return pd.DataFrame({"sample_item_id": "L", "peak_id": ids, "mz": [self.mz[p] for p in ids],
                             "sparsity": 0.0, "signal_to_noise": [self.file_sn[p] for p in ids],
                             "area": [h / 100 for h in heights], "height": heights})

    def get_peaks(self, sample_id, *, matches=True, t_min=None, t_max=None, **kw):
        self.reads.append((t_min, t_max))
        if t_min is None and t_max is None:
            df = self._frame(self.ids, [self.file_h[p] for p in self.ids])
            df.attrs["warnings"] = []
            return df
        lo = -np.inf if t_min is None else t_min
        hi = np.inf if t_max is None else t_max
        m = (self.times >= lo) & (self.times <= hi)
        ids = [p for p in self.ids + self.ghost if p in self.have]
        heights = [float(self.series[p][m].mean()) if m.any() else 0.0 for p in ids]
        df = self._frame(ids, heights)
        n_out = sum(p not in self.have for p in self.ids)
        df.attrs["warnings"] = ([f"{n_out} peak(s) were excluded because their timeseries have not been "
                                 "computed yet. A peak's timeseries is computed when it is first requested."]
                                if n_out else [])
        return df

    def get_peak_timeseries(self, sample_id, mz=None, *, peak_id=None, **kw):
        if self.drop_after is not None and len(self.ts_calls) >= self.drop_after:
            raise _Dropped("connection reset by peer")
        self.ts_calls.append(peak_id)
        if peak_id in self.fail:
            raise _HTTP404("not found")
        if peak_id in self.fail500:
            raise _HTTP500("[HTTP 500] Unexpected error")
        if peak_id in self.fail403:
            raise _API403("[HTTP 403] You do not have permission to perform this action.")
        self.have.add(peak_id)
        return pd.DataFrame({"peak_id": peak_id, "time": self.times, "height": self.series[peak_id], "mz": 100.0})

    def compute_peak_timeseries(self, sample_id, peak_ids=None, **kw):
        if not self.sdk_works:
            raise _HTTP400("[HTTP 400] Invalid value")
        n = 0
        for p in (peak_ids or self.ids):
            if p not in self.have:
                self.have.add(p)
                n += 1
        return n


def _client(**kw):
    return types.SimpleNamespace(samples=_FakeSamples(**kw))


def _plan():
    return SL.plan_slices(_samples([("L", "long", "2024-01-01T00:00:00Z", T0, T1)]))


# ------------------------------------------------------------------ time-series ensure

def test_excluded_count_reads_the_server_warning():
    f = _client(have={"pk1"}).samples.get_peaks("L", t_min=0)
    assert IO.excluded_peak_count(f) == 5
    assert IO.excluded_peak_count(pd.DataFrame()) == 0


def test_timeseries_status_lists_the_missing_peaks():
    c = _client(have={"pk1", "pk4"})
    st = IO.timeseries_status(c, "L")
    assert st["n_peaks"] == 6 and sorted(st["missing"]) == ["pk0", "pk2", "pk3", "pk5"]
    assert st["n_excluded_warned"] == 4


def test_sdk_compute_failure_falls_back_to_one_request_per_missing_peak(tmp_path):
    c = _client(have={"pk1"})
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert rec["route"] == "per_peak" and rec["sdk_error"]
    assert sorted(c.samples.ts_calls) == ["pk0", "pk2", "pk3", "pk4", "pk5"]   # never pk1: it had one
    assert rec["still_missing"] == 0 and rec["computed"] == 5
    led = [json.loads(x) for x in (tmp_path / "L" / IO.TIMESERIES_LEDGER).read_text().splitlines()]
    assert {r["peak_id"] for r in led if r["ok"]} == {"pk0", "pk2", "pk3", "pk4", "pk5"}


def test_working_sdk_route_needs_no_per_peak_requests(tmp_path):
    c = _client(have={"pk1"}, sdk_works=True)
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert rec["route"] == "sdk" and c.samples.ts_calls == [] and rec["still_missing"] == 0


def test_interrupted_run_resumes_without_asking_twice(tmp_path):
    c = _client(drop_after=3)
    with pytest.raises(_Dropped):
        IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    first = list(c.samples.ts_calls)
    assert len(first) == 3
    c.samples.drop_after = None
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    second = c.samples.ts_calls[3:]
    assert not set(first) & set(second) and len(first) + len(second) == 6
    assert rec["still_missing"] == 0


def test_a_peak_the_server_refuses_is_recorded_and_not_asked_again(tmp_path):
    c = _client(fail={"pk2"})
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert rec["failed"] == ["pk2"] and rec["still_missing"] == 1
    n = len(c.samples.ts_calls)
    rec2 = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert len(c.samples.ts_calls) == n and rec2["skipped_failed"] == 1
    IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, retry_failed=True, log=lambda *a: None)
    assert c.samples.ts_calls[-1] == "pk2"


def test_a_transient_block_is_retried_on_the_same_peak(tmp_path, monkeypatch):
    c = _client()
    real = c.samples.get_peak_timeseries
    state = {"n": 0}

    class _WAF(Exception):
        status_code = 403
        message = "<html>Attention Required | Cloudflare</html>"

    def flaky(sample_id, mz=None, *, peak_id=None, **kw):
        state["n"] += 1
        if state["n"] == 2:
            raise _WAF("[HTTP 403] Attention Required | Cloudflare")
        return real(sample_id, peak_id=peak_id)

    c.samples.get_peak_timeseries = flaky
    monkeypatch.setattr(IO.time, "sleep", lambda s: None)
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert rec["still_missing"] == 0 and rec["failed"] == []


# ------------------------------------------------------------------ slice tables

def test_slice_reads_without_compute_keep_the_exclusion_and_do_not_cache(tmp_path):
    c = _client(have={"pk1"})
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, compute=False, pause_s=0, log=lambda *a: None)
    assert set(t.peak_id) == {"pk1"}
    rec = t.attrs["slicing"]["L"]
    assert rec["n_slices"] == 36 and rec["n_slices_short"] == 36 and rec["max_excluded"] == 5
    assert not list((tmp_path / "L").glob(f"{IO.SLICE_CACHE_DIR}/*.parquet"))


def test_slice_table_after_compute_holds_every_peak_and_reads_like_a_batch_table(tmp_path):
    c = _client(have={"pk1"})
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert set(t.peak_id) == set(c.samples.ids)
    assert t.sample_item_id.str.startswith("L@").all() and t.sample_item_id.nunique() == 36
    for col in ("sample_item_id", "sample_item_name", "datetime_utc", "peak_id", "mz", "height", "area",
                "signal_to_noise", "parent_sample_item_id", "slice_t0", "slice_t1", "sn_source"):
        assert col in t.columns
    assert t.attrs["slicing"]["L"]["n_slices_short"] == 0
    # the episode peak pk0 (file S/N 2) reaches S/N >= 5 in its first-hour slices only
    pk0 = t[t.peak_id == "pk0"]
    bright = pk0[pk0.signal_to_noise >= 5]
    assert len(bright) == 2 and (bright.slice_t1 <= 3612).all()
    # every slice was cached (no exclusion) -> a second call reads only the file's peak list (the cache
    # key), no window and no time-series status
    n_reads = len(c.samples.reads)
    t2 = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert c.samples.reads[n_reads:] == [(None, None)]
    assert t2.attrs["slicing"]["L"]["cache"] == "kept"
    pd.testing.assert_frame_equal(t.reset_index(drop=True), t2.reset_index(drop=True))


def test_unsliced_samples_are_not_read(tmp_path):
    c = _client()
    plan = SL.plan_slices(_samples([("S", "short", "2024-01-01T00:00:00Z", 0.0, 1800.0)]))
    t = IO.fetch_slice_peaks(c, plan, cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert t.empty and c.samples.reads == []


# ------------------------------------------------------------------ CLI / run config

def test_cli_flags_default_and_reach_the_pipeline(monkeypatch):
    from peaky import cli
    from peaky import pipeline as PL
    seen = {}
    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_batch", lambda **kw: seen.update(kw) or
                        {"ctx": types.SimpleNamespace(out_dir="/tmp/x", run_id="r")})
    P = cli.build_parser()
    cli.cmd_batch(P.parse_args(["batch", "--batch", "B"]))
    assert seen["slice_above"] == SL.SLICE_ABOVE_MIN == 60 and seen["slice_min"] == SL.SLICE_MIN == 30
    cli.cmd_batch(P.parse_args(["batch", "--batch", "B", "--slice-above", "0", "--slice-min", "15"]))
    assert seen["slice_above"] == 0 and seen["slice_min"] == 15


def test_run_batch_records_the_slicing_config_in_the_manifest(monkeypatch, tmp_path):
    from peaky import pipeline as PL
    from peaky.batch import assign_batch as AB
    from peaky.reporting import provenance as PV

    class _Batches:
        def list(self, dataset=None):   # noqa: A001
            return pd.DataFrame({"sample_batch_id": ["B-id"], "sample_batch_name": ["B"]})

    got = {}
    ts = pd.DataFrame({"sample_item_id": ["s1", "s2"], "mz": [100.0, 100.0], "height": [5.0, 5.0],
                       "sample_batch_name": ["b1", "b2"]})
    monkeypatch.setattr(IO, "connect", lambda *a, **k: types.SimpleNamespace(batches=_Batches()))
    monkeypatch.setattr(AB, "run", lambda **kw: got.__setitem__("ab", kw) or {"summary": {}, "sample_ids": []})
    monkeypatch.setattr(PL, "generate_report", lambda ctx, ts, **kw: {})
    monkeypatch.setattr(PV, "record_run", lambda **kw: got.__setitem__("rec", kw))
    PL.run_batch(batch="B", dataset="D", reagent="Ur", base_out=str(tmp_path), ts=ts, do_report=False,
                 slice_min=20, log=lambda *a: None)
    rec = got["rec"]["extra"]["slicing"]
    assert rec["slice_above_min"] == 60 and rec["slice_min"] == 20 and rec["wired_into_selection"] is True
    # the knobs reach the selection (assign_batch.run)
    assert got["ab"]["slice_above"] == 60 and got["ab"]["slice_min"] == 20 and got["ab"]["refresh_slice_cache"] is False


def test_a_read_with_any_warning_is_not_cached(tmp_path):
    c = _client(have=set(_FakeSamples().ids))
    real = c.samples.get_peaks

    def empty_unvouched(sample_id, **kw):
        df = real(sample_id, **kw).iloc[0:0].copy()
        df.attrs["warnings"] = ["No peaks came back for this time range, and this server does not say whether ..."]
        return df

    c.samples.get_peaks = empty_unvouched
    w, n_out = IO.fetch_window_peaks(c, "L", 0, 1800, cache_root=tmp_path)
    assert w.empty and n_out == 0
    assert not (tmp_path / "L" / IO.SLICE_CACHE_DIR / "0-1800.parquet").exists()


# ------------------------------------------------------------------ planner edge, S/N per peak

def test_tail_of_exactly_half_a_slice_is_its_own_slice():
    # 75 min = 30 + 30 + 15: a tail of exactly SLICE_TAIL_MIN_FRAC of a slice is kept as its own slice
    # (fails if the comparison is strict)
    s = _samples([("H", "h", "2023-03-05T06:00:00Z", 0.0, 75 * 60.0)])
    assert list(SL.plan_slices(s).pipe(lambda p: p.slice_t1 - p.slice_t0)) == [1800, 1800, 900]


def _sl(t0=0, t1=1800, f0=0.0, f1=7200.0):
    return pd.Series({"sample_item_id": f"L@{t0}-{t1}", "parent_sample_item_id": "L", "slice_t0": t0,
                      "slice_t1": t1, "datetime_utc": pd.Timestamp("2023-03-05T06:00:00Z"),
                      "sample_item_name": "x", "file_t0": f0, "file_t1": f1})


def _file4():
    return pd.DataFrame({"peak_id": ["p1", "p2", "p3", "p4"], "mz": [100.0, 200.0, 300.0, 400.0],
                         "signal_to_noise": [4.0, 50.0, 8.0, 20.0], "area": 1.0,
                         "height": [10.0, 100.0, 20.0, 40.0]})


def test_one_peak_off_does_not_flip_the_other_rows_to_window():
    # the per-read decision kept the unscaled file S/N for EVERY row once one peak differed
    f = _file4()
    w = f.copy()
    w["height"] = [80.0, 100.0, 20.0, 40.0]
    w.loc[w.peak_id == "p4", "signal_to_noise"] = 33.0           # this one peak was measured in the window
    rows = SL.slice_rows(w, f, _sl()).set_index("peak_id")
    assert list(rows.sn_source) == ["file_scaled", "file_scaled", "file_scaled", "window"]
    assert math.isclose(rows.loc["p1"].signal_to_noise, 4.0 * 8.0 * 0.5)
    assert math.isclose(rows.loc["p2"].signal_to_noise, 50.0 * 1.0 * 0.5)      # not the raw 50
    assert rows.loc["p4"].signal_to_noise == 33.0
    assert rows.attrs["sn_source"] == {"file_scaled": 3, "window": 1, "none": 0, "unmatched": 0}


def test_empty_join_gives_unmatched_nan_never_the_raw_value():
    # no window peak is in the file read: the raw S/N (the unscaled file S/N on this server) must not pass
    f = _file4()
    w = f.copy()
    w["peak_id"] = ["q1", "q2", "q3", "q4"]
    rows = SL.slice_rows(w, f, _sl())
    assert (rows.sn_source == "unmatched").all() and rows.signal_to_noise.isna().all()
    assert rows.attrs["sn_source"]["unmatched"] == 4


def test_unmatched_rows_beside_matched_ones():
    f = _file4()
    w = pd.concat([f, f.iloc[[0]].assign(peak_id="ghost", signal_to_noise=99.0)], ignore_index=True)
    rows = SL.slice_rows(w, f, _sl()).set_index("peak_id")
    assert rows.loc["ghost"].sn_source == "unmatched" and np.isnan(rows.loc["ghost"].signal_to_noise)
    assert (rows.drop("ghost").sn_source == "file_scaled").all()


def test_a_window_sn_is_kept_only_when_the_file_sn_is_known():
    f = _file4()
    f.loc[f.peak_id == "p3", "signal_to_noise"] = np.nan
    w = _file4()
    w.loc[w.peak_id == "p3", "signal_to_noise"] = 12.0
    rows = SL.slice_rows(w, f, _sl()).set_index("peak_id")
    assert rows.loc["p3"].sn_source == "none" and np.isnan(rows.loc["p3"].signal_to_noise)


def test_sn_equality_tolerance():
    # within SN_SAME_RTOL the window's S/N IS the file's (scaled); a 1e-4 difference is a measured window
    f = _file4()
    w = f.copy()
    w["signal_to_noise"] = w["signal_to_noise"] * np.array([1 + 1e-7, 1 - 1e-7, 1 + 1e-4, 1 - 1e-4])
    rows = SL.slice_rows(w, f, _sl())
    assert list(rows.sn_source) == ["file_scaled", "file_scaled", "window", "window"]


def test_slice_length_is_clipped_to_the_file_scans():
    # a last slice that runs past the file's last scan counts only the scanned seconds
    f = _file4()
    rows = SL.slice_rows(f, f, _sl(5400, 7200, 0.0, 7000.0)).set_index("peak_id")
    assert math.isclose(rows.loc["p1"].signal_to_noise, 4.0 * math.sqrt(1600 / 7000))


# ------------------------------------------------------------------ ledger, pacing, statuses

def test_ledger_last_line_of_a_peak_wins(tmp_path):
    # a refusal later answered ok is not skipped as refused (fails if the first line won)
    c = _client(have={"pk0", "pk1", "pk3", "pk4", "pk5"})
    led = tmp_path / "L" / IO.TIMESERIES_LEDGER
    led.parent.mkdir(parents=True)
    led.write_text(json.dumps({"peak_id": "pk2", "ok": False, "status": "refused", "error": "x"}) + "\n"
                   + json.dumps({"peak_id": "pk2", "ok": True}) + "\n")
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert c.samples.ts_calls == ["pk2"] and rec["skipped_failed"] == 0


def test_per_peak_requests_are_paced(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(IO.time, "sleep", lambda s: slept.append(s))
    c = _client(have={"pk1"})
    IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0.2, log=lambda *a: None)
    assert len(c.samples.ts_calls) == 5 and slept == [0.2] * 4       # between requests, not after the last


def test_slice_reads_are_paced_and_a_cached_rerun_sleeps_not(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(IO.time, "sleep", lambda s: slept.append(s))
    c = _client(have=set(_FakeSamples().ids))                       # nothing to compute
    IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0.2, log=lambda *a: None)
    assert slept == [0.2] * 35                                      # 36 reads, a pause between each two
    slept.clear()
    IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0.2, log=lambda *a: None)
    assert slept == []


def test_api_403_stops_the_run_and_ledgers_nothing(tmp_path):
    c = _client(have={"pk0", "pk1"})
    c.samples.fail403 = {"pk3"}
    with pytest.raises(IO.SlicePermissionError, match="403"):
        IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    led = [json.loads(x) for x in (tmp_path / "L" / IO.TIMESERIES_LEDGER).read_text().splitlines()]
    assert {r["peak_id"] for r in led} == {"pk2"}                   # pk3 (and the peaks after it) not recorded
    assert c.samples.ts_calls == ["pk2", "pk3"]                     # the run stopped at the 403


def test_http_500_after_retries_is_failed_transient_and_asked_again(tmp_path, monkeypatch):
    monkeypatch.setattr(IO.time, "sleep", lambda s: None)
    c = _client(have={"pk0", "pk1", "pk3", "pk4", "pk5"})
    c.samples.fail500 = {"pk2"}
    rec = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert rec["failed_transient"] == ["pk2"] and rec["failed"] == [] and c.samples.ts_calls.count("pk2") == 4
    led = [json.loads(x) for x in (tmp_path / "L" / IO.TIMESERIES_LEDGER).read_text().splitlines()]
    assert led[-1]["status"] == "failed-transient"
    c.samples.fail500 = set()
    rec2 = IO.ensure_peak_timeseries(c, "L", cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert c.samples.ts_calls[-1] == "pk2" and rec2["still_missing"] == 0 and rec2["skipped_failed"] == 0


def test_legacy_failed_line_without_status_reads_500_as_transient(tmp_path):
    led = tmp_path / IO.TIMESERIES_LEDGER
    assert IO._ledger_refused({"peak_id": "a", "ok": False, "error": "[HTTP 404] not found"})
    assert not IO._ledger_refused({"peak_id": "a", "ok": False, "error": "[HTTP 500] Unexpected error"})
    assert not IO._ledger_refused({"peak_id": "a", "ok": False, "status": "failed-transient", "error": "x"})
    assert not led.exists()


# ------------------------------------------------------------------ cache key, refresh, atomicity, lock

def _quiet():
    lines = []
    return lines, lines.append


def test_repick_discards_the_stale_cache_and_computes_the_new_peaks(tmp_path):
    c = _client(have={"pk1"})
    IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert len(list((tmp_path / "L" / IO.SLICE_CACHE_DIR).glob("*.parquet"))) == 36
    c.samples.repick(drop=["pk3"], add=["pk6"])
    n_reads, n_ts = len(c.samples.reads), len(c.samples.ts_calls)
    lines, log = _quiet()
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=log)
    rec = t.attrs["slicing"]["L"]
    assert rec["cache"] == "changed" and rec["fingerprint"]["n_peaks"] == 6 and rec["n_vanished"] == 1
    assert sum("peak list changed" in x for x in lines) == 1                      # logged once
    assert c.samples.ts_calls[n_ts:] == ["pk6"]                                   # the new peak computed
    windows = [r for r in c.samples.reads[n_reads:] if r[1] is not None]
    assert len(windows) == 36                                                     # every slice read again
    assert "pk6" in set(t.peak_id) and "pk3" not in set(t.peak_id)
    assert rec["n_slices_short"] == 0
    # a third run keeps the new cache and logs nothing about it
    lines.clear()
    t3 = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=log)
    assert t3.attrs["slicing"]["L"]["cache"] == "kept" and not any("changed" in x for x in lines)


def test_repick_drops_the_refusal_of_a_vanished_peak_and_ends_the_rereads(tmp_path):
    # a refused peak keeps every window read warned (never cached); once it vanishes in a re-pick its
    # ledger line goes, the reads are clean and cached
    c = _client(have={"pk1"}, fail={"pk5"})
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert t.attrs["slicing"]["L"]["n_slices_short"] == 36
    assert not list((tmp_path / "L" / IO.SLICE_CACHE_DIR).glob("*.parquet"))
    c.samples.repick(drop=["pk5"])
    t2 = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    led = IO._read_ledger(tmp_path / "L" / IO.TIMESERIES_LEDGER)
    assert "pk5" not in led
    assert t2.attrs["slicing"]["L"]["n_slices_short"] == 0
    assert len(list((tmp_path / "L" / IO.SLICE_CACHE_DIR).glob("*.parquet"))) == 36


def test_refresh_discards_the_cache_and_asks_refused_peaks_again(tmp_path):
    c = _client(have={"pk1"}, fail={"pk2"})
    IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    c.samples.fail = set()
    n_ts = len(c.samples.ts_calls)
    IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert "pk2" not in c.samples.ts_calls[n_ts:]                                 # refused: not asked again
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, refresh=True, log=lambda *a: None)
    assert c.samples.ts_calls[-1] == "pk2" and t.attrs["slicing"]["L"]["cache"] == "refreshed"
    assert t.attrs["slicing"]["L"]["n_slices_short"] == 0 and "pk2" in set(t.peak_id)


def test_a_cache_from_before_the_fingerprint_is_discarded(tmp_path):
    c = _client(have=set(_FakeSamples().ids))
    sdir = tmp_path / "L" / IO.SLICE_CACHE_DIR
    sdir.mkdir(parents=True)
    pd.DataFrame({"peak_id": ["old"], "mz": [1.0], "height": [1.0]}).to_parquet(sdir / "12-1812.parquet")
    pd.DataFrame({"peak_id": ["old"]}).to_parquet(tmp_path / "L" / IO.FILE_PEAKS_CACHE)
    lines, log = _quiet()
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=log)
    assert "old" not in set(t.peak_id) and not (tmp_path / "L" / IO.FILE_PEAKS_CACHE).exists()
    assert sum("predates" in x for x in lines) == 1


def test_a_truncated_cache_file_is_read_again(tmp_path):
    c = _client(have=set(_FakeSamples().ids))
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    bad = tmp_path / "L" / IO.SLICE_CACHE_DIR / "1812-3612.parquet"
    bad.write_bytes(bad.read_bytes()[:100])                                       # cut mid-file
    n_reads = len(c.samples.reads)
    t2 = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    assert c.samples.reads[n_reads:] == [(None, None), (1812.0, 3612.0)]
    pd.testing.assert_frame_equal(t.reset_index(drop=True), t2.reset_index(drop=True))
    assert len(pd.read_parquet(bad))                                              # rewritten whole


def test_a_cache_write_cut_short_leaves_no_file_under_the_final_name(tmp_path, monkeypatch):
    c = _client(have=set(_FakeSamples().ids))

    def cut(self, path, *a, **k):
        with open(path, "wb") as fh:
            fh.write(b"PAR1 half a file")
        raise OSError("no space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", cut)
    with pytest.raises(OSError):
        IO.fetch_window_peaks(c, "L", 12, 1812, cache_root=tmp_path)
    sdir = tmp_path / "L" / IO.SLICE_CACHE_DIR
    assert not (sdir / "12-1812.parquet").exists() and not list(sdir.glob(".*tmp"))


def _hold_lock(tmp_path, pid="4242"):
    import fcntl
    path = tmp_path / "L" / IO.SLICE_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    fh.seek(0)
    fh.truncate()
    fh.write(pid + "\n")
    fh.flush()
    return fh


def test_a_second_run_on_a_locked_sample_stops_after_the_wait_without_a_request(tmp_path):
    c = _client()
    fh = _hold_lock(tmp_path)
    try:
        with pytest.raises(IO.SliceCacheBusy, match="4242"):
            IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, lock_wait_s=0, log=lambda *a: None)
        assert c.samples.reads == [] and c.samples.ts_calls == []
    finally:
        fh.close()


def test_a_second_run_waits_for_the_lock_then_reads_the_cache(tmp_path, monkeypatch):
    import threading
    c = _client(have=set(_FakeSamples().ids))
    IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    fh = _hold_lock(tmp_path)
    threading.Timer(0.3, fh.close).start()                                        # the first run finishes
    monkeypatch.setattr(IO, "SLICE_LOCK_POLL_S", 0.05)
    lines, log = _quiet()
    n_reads = len(c.samples.reads)
    t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, lock_wait_s=10, log=log)
    assert sum("4242" in x and "waiting" in x for x in lines) == 1
    assert c.samples.reads[n_reads:] == [(None, None)] and len(t) > 0


def test_the_lock_is_reentrant_within_a_run_and_exclusive_across_runs(tmp_path):
    import fcntl
    with IO.sample_cache_lock(tmp_path, "L", wait_s=0):
        with IO.sample_cache_lock(tmp_path, "L", wait_s=0):      # fetch_slice_peaks -> ensure_peak_timeseries
            pass
        with open(tmp_path / "L" / IO.SLICE_LOCK, "a+") as other:  # another run's open of the file
            with pytest.raises(BlockingIOError):
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(tmp_path / "L" / IO.SLICE_LOCK, "a+") as other:      # released on exit
        fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


# ------------------------------------------------------------------ axis correction, CLI refresh

def test_slice_rows_carry_the_file_rows_axis_correction(tmp_path):
    from peaky.batch.wave import WaveFit
    c = _client(have=set(_FakeSamples().ids))
    fit = WaveFit(coef=[5.0], p=1.0, domain=(50.0, 500.0), mz_range=(50.0, 500.0), K=0, n=20, n_clipped=0,
                  resid_ppm=0.1, raw_ppm=5.0, loo_ppm=0.1, span_ppm=0.0, share=0.9)
    IO.set_axis_correction(["L"], fit)
    try:
        file_rows = IO.fetch_peaks(c, "L", use_cache=False, cache_root=tmp_path).set_index("peak_id")
        t = IO.fetch_slice_peaks(c, _plan(), cache_root=tmp_path, pause_s=0, log=lambda *a: None)
    finally:
        IO.clear_axis_correction(["L"])
    assert t.attrs["slicing"]["L"]["axis_corrected"] is True
    for pid, g in t.groupby("peak_id"):
        assert np.allclose(g.mz, file_rows.loc[pid, "mz"], rtol=0, atol=1e-9)    # the same corrected m/z
        assert np.allclose(g.mz_server, c.samples.mz[pid])                         # the server's kept beside
    assert (np.abs(t.mz - t.mz_server) > 1e-4).all()                               # the correction did act (5 ppm)


def test_cli_refresh_slice_cache_reaches_the_manifest(monkeypatch, tmp_path):
    from peaky import cli
    from peaky import pipeline as PL
    seen = {}
    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_batch", lambda **kw: seen.update(kw) or
                        {"ctx": types.SimpleNamespace(out_dir=str(tmp_path), run_id="r")})
    P = cli.build_parser()
    cli.cmd_batch(P.parse_args(["batch", "--batch", "B"]))
    assert seen["refresh_slice_cache"] is False
    cli.cmd_batch(P.parse_args(["batch", "--batch", "B", "--refresh-slice-cache"]))
    assert seen["refresh_slice_cache"] is True
    assert SL.config_record(60, 30, refresh_cache=True)["refresh_cache"] is True
    assert SL.config_record(60, 30)["refresh_cache"] is False
