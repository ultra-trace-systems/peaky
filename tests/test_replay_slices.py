"""Record / replay of the time-slice fetchers (io_mascope: fetch_slice_peaks, fetch_window_peaks,
ensure_peak_timeseries, timeseries_status; peaky/io/replay.py).

A replay serves their recorded answers and never reads or writes the slice cache under the
global cache root (the cache guard refuses any access there). Offline: a fake server.

Run: pytest tests/test_replay_slices.py
"""
from __future__ import annotations

import pandas as pd
import pytest

from peaky.batch import slices as SL
from peaky.io import io_mascope as IO
from peaky.io import replay as RP

SID = "SAMPLExxxxxxxx01"
_T0 = pd.Timestamp("2020-01-01T00:00:00Z")


def _peaks(t_min=None, t_max=None) -> pd.DataFrame:
    k = 1.0 if t_min is None else 0.3 + 0.001 * float(t_min)
    rows = [{"peak_id": f"p{i}", "mz": 100.0 + 7.1 * i, "height": 1.0e4 * (i + 1) * k,
             "area": 1.0e2 * (i + 1) * k, "signal_to_noise": 40.0 * (i + 1) * k} for i in range(6)]
    return pd.DataFrame(rows)


class FakeServer:
    def __init__(self):
        self.calls: list = []
        srv = self

        class _Samples:
            def get_peaks(self, sample_id, *, areas=True, heights=True, average=True, matches=True,
                          t_min=None, t_max=None, mz_min=None, mz_max=None):
                srv.calls.append(("get_peaks", t_min, t_max))
                return _peaks(t_min, t_max)

            def compute_peak_timeseries(self, sample_id, peak_ids=None):
                srv.calls.append(("compute", tuple(peak_ids or ())))
                return 0

            def get_peak_timeseries(self, sample_id, peak_id=None):
                srv.calls.append(("ts", peak_id))
                return pd.DataFrame()

        self.samples = _Samples()
        self.access_token = "not-a-real-token"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for k in (RP.ENV_REPLAY, RP.ENV_RECORD, RP.ENV_LENIENT, RP.ENV_STATE):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(IO, "_find_env", lambda explicit=None: str(tmp_path / "no.env"))
    monkeypatch.setenv("MASCOPE_URL", "https://x.test")
    monkeypatch.setenv("MASCOPE_ACCESS_TOKEN", "not-a-real-token")
    cache = tmp_path / "global-cache"
    monkeypatch.setattr(IO, "CACHE_ROOT", cache)
    for fn in (IO.fetch_slice_peaks, IO.fetch_window_peaks, IO.ensure_peak_timeseries):
        monkeypatch.setitem(fn.__wrapped__.__kwdefaults__, "cache_root", cache)
    RP._reset_process_state_for_tests()
    yield cache
    RP._reset_process_state_for_tests()


@pytest.fixture
def server(monkeypatch):
    srv = FakeServer()
    import mascope_sdk
    monkeypatch.setattr(mascope_sdk, "MascopeClient", lambda **kw: srv)
    return srv


def _plan() -> pd.DataFrame:
    samples = pd.DataFrame({"sample_item_id": [SID], "sample_item_name": ["file_0"], "datetime_utc": [_T0],
                            "t0": [0.0], "t1": [3 * 3600.0]})
    plan = SL.plan_slices(samples, slice_above=60, slice_min=30)
    assert plan["sliced"].all() and len(plan) == 6
    return plan


def _to_replay(monkeypatch, rec):
    RP._reset_process_state_for_tests()          # the replay runs as a new process (one role per process)
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.delenv("MASCOPE_URL")
    monkeypatch.delenv("MASCOPE_ACCESS_TOKEN")


def test_the_slice_fetchers_are_served_from_the_record_without_the_cache(server, tmp_path, monkeypatch,
                                                                          _isolated):
    cache = _isolated
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    c = IO.connect()
    assert isinstance(c, RP.RecordingClient)
    plan = _plan()
    tab = IO.fetch_slice_peaks(c, plan, pause_s=0, log=lambda m: None)
    win = IO.fetch_window_peaks(c, SID, 0, 1800, log=lambda m: None)
    status = IO.timeseries_status(c, SID)
    ens = IO.ensure_peak_timeseries(c, SID, pause_s=0, log=lambda m: None)
    assert len(tab) and tab.attrs["slicing"][SID]["n_slices"] == 6
    assert (cache / SID / IO.SLICE_CACHE_DIR).is_dir()               # the live run cached its slices

    _to_replay(monkeypatch, rec)
    n_live = len(server.calls)
    r = IO.connect()
    assert isinstance(r, RP.ReplayClient)
    got = IO.fetch_slice_peaks(r, _plan(), pause_s=0, log=lambda m: None)
    pd.testing.assert_frame_equal(got, tab)
    assert got.attrs["slicing"] == tab.attrs["slicing"]
    w2, n2 = IO.fetch_window_peaks(r, SID, 0, 1800, log=lambda m: None)
    pd.testing.assert_frame_equal(w2, win[0])
    assert n2 == win[1]
    s2 = IO.timeseries_status(r, SID)
    assert s2["with"] == status["with"] and s2["missing"] == status["missing"]
    e2 = IO.ensure_peak_timeseries(r, SID, pause_s=0, log=lambda m: None)
    assert e2["route"] == ens["route"] and e2["still_missing"] == ens["still_missing"]
    assert len(server.calls) == n_live                               # the server was not asked again
    with pytest.raises(RP.ReplayCacheAccess):                        # and the guard is up on the cache
        IO._reconcile_slice_cache(cache, SID, _peaks(), log=lambda m: None)


def test_a_slice_plan_the_record_does_not_hold_is_a_miss(server, tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    IO.fetch_slice_peaks(IO.connect(), _plan(), pause_s=0, log=lambda m: None)
    _to_replay(monkeypatch, rec)
    r = IO.connect()
    other = _plan().iloc[:3]                                          # another plan: another key
    with pytest.raises((RP.ReplayMiss, RP.ReplayMissError)):
        IO.fetch_slice_peaks(r, other, pause_s=0, log=lambda m: None)
    with pytest.raises((RP.ReplayMiss, RP.ReplayMissError)):
        IO.fetch_slice_peaks(r, _plan(), compute=False, pause_s=0, log=lambda m: None)


def test_the_plan_key_reads_the_sliced_rows_and_compute_only():
    plan = _plan()
    k = IO._slice_plan_key(None, plan)
    unsliced = pd.concat([plan, plan.iloc[:1].assign(sliced=False, sample_item_id="OTHER")], ignore_index=True)
    assert IO._slice_plan_key(None, unsliced) == k
    assert IO._slice_plan_key(None, plan, compute=False) != k
    assert IO._slice_plan_key(None, plan, refresh=True, use_cache=False, pause_s=0) == k
    assert RP.canon(k) == RP.canon(IO._slice_plan_key(None, plan.copy()))


def test_a_slice_table_recorded_under_one_axis_correction_misses_under_another(server, tmp_path, monkeypatch):
    """fetch_slice_peaks' answer carries the parent sample's axis correction (`mz`): its key holds it, so
    a replay under another registered axis model (or none) misses instead of serving the recorded mz."""
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    monkeypatch.setattr(IO, "_axis_corrected",
                        lambda sid, df: df.assign(mz=df["mz"] + {"A": 0.01, "B": 0.02}.get(IO._AXIS.get(str(sid)), 0.0)))
    monkeypatch.setitem(IO._AXIS, SID, "A")
    tab = IO.fetch_slice_peaks(IO.connect(), _plan(), pause_s=0, log=lambda m: None)
    _to_replay(monkeypatch, rec)
    r = IO.connect()
    got = IO.fetch_slice_peaks(r, _plan(), pause_s=0, log=lambda m: None)    # the same axis: served
    pd.testing.assert_frame_equal(got, tab)
    monkeypatch.setitem(IO._AXIS, SID, "B")
    with pytest.raises((RP.ReplayMiss, RP.ReplayMissError)):
        IO.fetch_slice_peaks(r, _plan(), pause_s=0, log=lambda m: None)
    monkeypatch.delitem(IO._AXIS, SID)
    with pytest.raises((RP.ReplayMiss, RP.ReplayMissError)):
        IO.fetch_slice_peaks(r, _plan(), pause_s=0, log=lambda m: None)


def test_the_plan_key_reads_the_axis_correction_of_each_sliced_sample(monkeypatch):
    import json

    def key(*a, **k):
        return json.dumps(RP.canon(IO._slice_plan_key(*a, **k)), sort_keys=True)
    plan = _plan()
    base = key(None, plan)
    monkeypatch.setitem(IO._AXIS, SID, "A")
    a = key(None, plan)
    monkeypatch.setitem(IO._AXIS, SID, "B")
    b = key(None, plan)
    assert len({base, a, b}) == 3
    monkeypatch.setitem(IO._AXIS, "OTHERSAMPLE", "C")                 # a sample the plan does not slice
    assert key(None, plan) == b

    def broken(*a, **k):
        raise RuntimeError("cannot be read")
    monkeypatch.setattr(IO, "axis_correction", broken)                 # unreadable: no key matches it
    x, y = key(None, plan), key(None, plan)
    assert x != y and x != b
