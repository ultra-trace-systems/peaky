"""io.netwait: a dropped connection during one file's assignment waits for the server and re-runs
that file once (classification, the wait, the one retry), and assign_batch's per-file stages use it
with fresh inputs on the retry (the serial loop through run(), the pool worker _assign_one)."""
import errno
import hashlib
import os
import socket

import pandas as pd
import pytest

from peaky.io import netwait as NW
from mascope_sdk import exceptions as MX


# --------------------------------------------------------------------------- classification
def _wrapped(inner, outer=RuntimeError):
    try:
        try:
            raise inner
        except BaseException as e:
            raise outer("wrapped") from e
    except BaseException as e:   # noqa: BLE001
        return e


def _contexted(inner):
    try:
        try:
            raise inner
        except BaseException:
            raise ValueError("raised while handling")
    except ValueError as e:
        return e


def _transient_cases():
    import requests
    import urllib3.exceptions as U3
    return [
        MX.MascopeConnectionError("Could not connect", url="https://example.org"),
        MX.MascopeTimeoutError("timed out"),
        MX.ServerError("bad gateway", status_code=502),
        MX.ServerError("unavailable", status_code=503),
        MX.ServerError("gateway timeout", status_code=504),
        MX.ServerError("origin down", status_code=522),
        requests.exceptions.ConnectionError("conn"),
        requests.exceptions.Timeout("slow"),
        U3.NewConnectionError(None, "new conn failed"),
        U3.MaxRetryError(None, "/api", "too many"),
        U3.NameResolutionError("example.org", None, socket.gaierror(-3, "Temporary failure")),
        socket.gaierror(-3, "Temporary failure in name resolution"),
        socket.timeout("timed out"),
        ConnectionRefusedError(errno.ECONNREFUSED, "refused"),
        ConnectionResetError(errno.ECONNRESET, "reset"),
        OSError(errno.ENETUNREACH, "Network is unreachable"),
        OSError(errno.EHOSTUNREACH, "No route to host"),
        _wrapped(MX.MascopeConnectionError("dns")),                    # __cause__
        _wrapped(_wrapped(socket.gaierror(-2, "Name or service not known"))),
        _contexted(MX.MascopeConnectionError("dns")),                  # __context__
    ]


def _not_transient_cases():
    return [
        MX.AuthenticationError("bad token", status_code=401),
        MX.PermissionDeniedError("no role"),
        MX.NotFoundError("gone", status_code=404),
        MX.ValidationError("bad args", status_code=422),
        MX.ServerError("internal", status_code=500),
        MX.ServerError("no status"),
        ValueError("v"), KeyError("k"), RuntimeError("r"), TypeError("t"),
        OSError(errno.ENOENT, "No such file"),
        FileNotFoundError("cache"),
        _wrapped(MX.ServerError("internal", status_code=500)),
    ]


@pytest.mark.parametrize("exc", _transient_cases(), ids=lambda e: type(e).__name__)
def test_transient_errors_are_classified_transient(exc):
    assert NW.is_transient_network_error(exc) is True


@pytest.mark.parametrize("exc", _not_transient_cases(), ids=lambda e: type(e).__name__)
def test_other_errors_are_not_transient(exc):
    assert NW.is_transient_network_error(exc) is False


def test_base_exceptions_are_never_transient_even_wrapping_one():
    from peaky.io.replay import ReplayMiss
    for exc in (KeyboardInterrupt(), SystemExit(1), ReplayMiss("samples.get", "x"),
                _wrapped(MX.MascopeConnectionError("dns"), outer=KeyboardInterrupt)):
        assert NW.is_transient_network_error(exc) is False


def test_a_replayed_connection_error_is_not_retried():
    e = MX.MascopeConnectionError("recorded")
    e.replayed = True                      # what replay._rebuild_error stamps
    assert NW.is_transient_network_error(e) is False


def test_chain_walk_is_bounded_and_survives_a_cycle():
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert NW.is_transient_network_error(a) is False
    deep = MX.MascopeConnectionError("deep")
    for _ in range(NW.CHAIN_DEPTH + 2):
        deep = _wrapped(deep)
    assert NW.is_transient_network_error(deep) is False   # past the bound: not read


# --------------------------------------------------------------------------- the env switch
@pytest.mark.parametrize("raw,want", [(None, NW.DEFAULT_WAIT_S), ("", NW.DEFAULT_WAIT_S), ("0", 0.0),
                                      ("120", 120.0), ("-5", 0.0), ("junk", NW.DEFAULT_WAIT_S)])
def test_max_wait_reads_the_env(raw, want):
    env = {} if raw is None else {NW.ENV_WAIT: raw}
    assert NW.max_wait_s(env) == want
    assert NW.retry_enabled(env) is (want > 0)


def test_the_switch_is_operational_not_steering():
    from peaky.io import replay as RP
    assert NW.ENV_WAIT in RP.OPS_ENV
    assert NW.ENV_WAIT not in RP.steering_env({NW.ENV_WAIT: "60", "PEAKY_X_STEER": "1"})


# --------------------------------------------------------------------------- wait_for_server
class _Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def _no_replay(monkeypatch):
    monkeypatch.delenv("PEAKY_REPLAY_DIR", raising=False)


def test_wait_returns_true_when_the_server_comes_back_after_k_polls(_no_replay):
    clk, calls = _Clock(), []

    def probe(host, port):
        calls.append((host, port))
        return len(calls) >= 4             # down at the first check and 2 polls, up at the 3rd poll
    lines = []
    ok = NW.wait_for_server("https://example.org", 600, lines.append,
                            _sleep=clk.sleep, _clock=clk.clock, _probe=probe)
    assert ok is True and len(calls) == 4 and calls[0] == ("example.org", 443)
    assert clk.sleeps == [10.0, 15.0, 22.5]                       # the capped growth
    assert any("reachable again" in ln for ln in lines)
    assert all("example.org" in ln for ln in lines)


def test_wait_gives_up_after_max_wait(_no_replay):
    clk, calls = _Clock(), []
    ok = NW.wait_for_server("http://example.org:8080", 200, lambda m: None,
                            _sleep=clk.sleep, _clock=clk.clock, _probe=lambda h, p: calls.append(p) or False)
    assert ok is False and clk.t == pytest.approx(200.0) and set(calls) == {8080}
    assert max(clk.sleeps) <= NW.POLL_MAX_S


def test_wait_without_a_url_does_not_probe(_no_replay, monkeypatch):
    monkeypatch.delenv("MASCOPE_URL", raising=False)
    def probe(h, p):
        raise AssertionError("probed without a URL")
    assert NW.wait_for_server(None, 100, _probe=probe) is True


def test_wait_under_a_replay_does_not_probe(monkeypatch):
    monkeypatch.setenv("PEAKY_REPLAY_DIR", "/nonexistent/record")
    def probe(h, p):
        raise AssertionError("probed under a replay")
    assert NW.wait_for_server("https://example.org", 100, _probe=probe) is True


def test_wait_reads_the_url_from_the_env(_no_replay, monkeypatch):
    monkeypatch.setenv("MASCOPE_URL", "https://example.org/")
    seen = []
    assert NW.wait_for_server(None, 10, lambda m: None, _probe=lambda h, p: seen.append((h, p)) or True)
    assert seen == [("example.org", 443)]


# --------------------------------------------------------------------------- run_file_with_one_retry
class _Fn:
    def __init__(self, *outcomes):
        self.outcomes, self.n = list(outcomes), 0

    def __call__(self):
        self.n += 1
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


_ON = {NW.ENV_WAIT: "60"}


def test_success_first_time_calls_once():
    fn = _Fn("ok")
    assert NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON,
                                      _wait=lambda **k: pytest.fail("waited")) == "ok"
    assert fn.n == 1


def test_transient_then_success_returns_the_second_result():
    fn, waits, lines = _Fn(MX.MascopeConnectionError("dns"), "second"), [], []
    out = NW.run_file_with_one_retry(fn, "s1", lines.append, environ=_ON,
                                     _wait=lambda **k: waits.append(k) or True)
    assert out == "second" and fn.n == 2 and waits[0]["max_wait_s"] == 60.0
    assert lines[0].startswith("[assign_batch] network error on s1: MascopeConnectionError: dns; waiting")


def test_transient_twice_raises_the_second():
    second = MX.MascopeConnectionError("still down")
    fn = _Fn(MX.MascopeConnectionError("dns"), second)
    with pytest.raises(MX.MascopeConnectionError) as ei:
        NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON, _wait=lambda **k: True)
    assert ei.value is second and fn.n == 2


def test_non_transient_raises_at_once():
    fn = _Fn(ValueError("bug"), "never")
    with pytest.raises(ValueError):
        NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON,
                                   _wait=lambda **k: pytest.fail("waited"))
    assert fn.n == 1


def test_base_exception_is_never_caught():
    from peaky.io.replay import ReplayMiss
    for exc in (KeyboardInterrupt(), ReplayMiss("call")):
        fn = _Fn(exc, "never")
        with pytest.raises(type(exc)):
            NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON,
                                       _wait=lambda **k: pytest.fail("waited"))
        assert fn.n == 1


def test_server_never_back_reraises_the_original():
    first = MX.MascopeConnectionError("dns")
    fn = _Fn(first, "never")
    with pytest.raises(MX.MascopeConnectionError) as ei:
        NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON, _wait=lambda **k: False)
    assert ei.value is first and fn.n == 1


def test_retry_off_propagates_the_original():
    first = MX.MascopeConnectionError("dns")
    fn = _Fn(first, "never")
    with pytest.raises(MX.MascopeConnectionError) as ei:
        NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ={NW.ENV_WAIT: "0"},
                                   _wait=lambda **k: pytest.fail("waited"))
    assert ei.value is first and fn.n == 1


# --------------------------------------------------------------------------- assign_batch: serial loop
from peaky.assignment import assign as _A          # noqa: E402
from peaky.assignment import ledger as _L          # noqa: E402
from peaky.assignment import passes as _PASSES     # noqa: E402
from peaky.assignment import tiers as _T           # noqa: E402
from peaky.batch import assign_batch as AB         # noqa: E402
from peaky.chem import chemistry as _C             # noqa: E402
from peaky.io import io_mascope as IO              # noqa: E402

_F = "C10H16O5"
_T0 = pd.Timestamp("2025-10-01 21:00:00", tz="UTC")


def _batch_table():
    bg = list(range(100, 120))
    spec = {}
    for i in range(4):
        spec[f"a{i}"] = bg + list(range(200 + 20 * i, 220 + 20 * i))
        spec[f"b{i}"] = bg + list(range(200 + 20 * i, 220 + 20 * i))
    rows = []
    for i, (sid, mzs) in enumerate(spec.items()):
        t = _T0 + pd.Timedelta(minutes=10 * i)
        rows += [dict(sample_item_id=sid, sample_item_name=f"n_{sid}", datetime_utc=t, mz=float(mz), height=500.0)
                 for mz in mzs]
    return pd.DataFrame(rows)


def _ledger_for(cfg):
    """One assigned M0 whose score carries the cfg's calibration: a run handed a cfg a failed attempt
    mutated would give a different ledger."""
    led = _L.new_ledger(pd.DataFrame([("p1", _C.ion_mz(_F, "[M-H]-"), 1.0e5)], columns=["peak_id", "mz", "height"]))
    mu = getattr(cfg, "cal_mu", None)
    _L.commit_assignment(led, "p1", neutral_formula=_F, adduct="[M-H]-", ion_formula="C10H15O5-",
                         ion_score=0.9 if mu is None else 0.5, compound_score=0.9, ppm_error=0.1, pass_no=1,
                         method="cheminfo+grid", confidence="High", commentary="stub")
    _T.apply_tiers(led)
    return {"ledger": led, "stats": {"noise_edge_cps": 4.0, "height_gate_cps": 10.0,
                                     "degeneracy_cal": {"mu": 0.0, "sigma": 0.3}},
            "plausibility_audit": [], "summaries": {}, "problems": []}


class _FakeAssign:
    """assign.run stand-in: records what each call was handed; mutates its cfg (as calibrate does) and,
    for `fail_sid`, raises a dropped connection on the first call after the mutation."""

    def __init__(self, fail_sid=None, exc=None):
        self.fail_sid, self.exc, self.calls, self.cfgs = fail_sid, exc, [], []

    def __call__(self, sid, context="ambient-air", **kw):
        cfg = kw.get("cfg")
        self.calls.append((sid, getattr(cfg, "cal_mu", "no cfg"), id(cfg)))
        self.cfgs.append(cfg)                            # held, so no id is reused
        out = _ledger_for(cfg)
        cfg.cal_mu, cfg.cal_sigma = -2.45, 0.3           # what calibrate() stamps
        if sid == self.fail_sid and sum(1 for c in self.calls if c[0] == sid) == 1:
            raise self.exc or MX.MascopeConnectionError("Could not connect: NameResolutionError")
        return out


@pytest.fixture
def _stubbed_io(monkeypatch):
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["p1"], "mz": [_C.ion_mz(_F, "[M-H]-")], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setenv(NW.ENV_WAIT, "60")
    monkeypatch.delenv("PEAKY_REPLAY_DIR", raising=False)
    waits = []
    monkeypatch.setattr(NW, "wait_for_server", lambda **k: waits.append(k) or True)
    monkeypatch.setattr(NW, "probe", lambda *a, **k: pytest.fail("a test probed the network"))
    return waits


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _serial_run(d, fake, monkeypatch, lines):
    monkeypatch.setattr(_A, "run", fake)
    pk = _batch_table()
    parent = _PASSES.PassConfig()
    res = AB.run(peaks=pk, ts_peaks=pk, reagent="Br", batch="test batch", out_dir=str(d), k_min=2, k_max=3,
                 min_gain=0.0, n_jobs=1, resolving_power=100_000, cfg=parent, log=lines.append)
    return res, parent


_RESULT_FILES = ("merged_ledger.csv", "tables/selected_samples.csv", "tables/evidence_levels.csv")


def test_serial_loop_retries_one_file_with_a_fresh_cfg_and_the_same_result(tmp_path, monkeypatch, _stubbed_io):
    clean, l0 = _FakeAssign(), []
    res0, _ = _serial_run(tmp_path / "clean", clean, monkeypatch, l0)
    picked = [c[0] for c in clean.calls]
    assert len(picked) == 3
    victim = picked[1]                                     # a mid-batch file
    faulty, l1 = _FakeAssign(fail_sid=victim), []
    res1, parent = _serial_run(tmp_path / "fault", faulty, monkeypatch, l1)
    # the victim ran twice, every other file once; every call was handed an UNMUTATED, own cfg copy
    assert [c[0] for c in faulty.calls] == picked[:2] + [victim] + picked[2:]
    assert all(c[1] is None for c in faulty.calls), faulty.calls
    assert len({c[2] for c in faulty.calls}) == len(faulty.calls)
    assert parent.cal_mu is None
    assert len(_stubbed_io) == 1
    assert any(ln.startswith(f"[assign_batch] network error on {victim}: MascopeConnectionError") for ln in l1)
    # the folded result is the no-failure run's
    pd.testing.assert_frame_equal(res0["merged"], res1["merged"])
    for rel in _RESULT_FILES:
        a, b = tmp_path / "clean" / rel, tmp_path / "fault" / rel
        if a.exists():
            assert _sha(a) == _sha(b), rel


def test_serial_loop_non_transient_error_still_ends_the_batch(tmp_path, monkeypatch, _stubbed_io):
    clean = _FakeAssign()
    _serial_run(tmp_path / "clean", clean, monkeypatch, [])
    victim = clean.calls[1][0]
    faulty = _FakeAssign(fail_sid=victim, exc=ValueError("a real bug"))
    with pytest.raises(ValueError):
        _serial_run(tmp_path / "fault", faulty, monkeypatch, [])
    assert [c[0] for c in faulty.calls].count(victim) == 1 and not _stubbed_io


def test_serial_loop_retry_off_ends_the_batch(tmp_path, monkeypatch, _stubbed_io):
    monkeypatch.setenv(NW.ENV_WAIT, "0")
    clean = _FakeAssign()
    _serial_run(tmp_path / "clean", clean, monkeypatch, [])
    faulty = _FakeAssign(fail_sid=clean.calls[1][0])
    with pytest.raises(MX.MascopeConnectionError):
        _serial_run(tmp_path / "fault", faulty, monkeypatch, [])


# --------------------------------------------------------------------------- assign_batch: pool worker
def _setup_worker(monkeypatch, fake, base_cfg):
    monkeypatch.setattr(_A, "run", fake)
    monkeypatch.setattr(AB, "_W", {"context": "ambient-air", "reflists_active": None,
                                   "base_kw": {"cfg": base_cfg}, "ts_path": None, "ts": None})


def test_worker_retries_with_a_fresh_cfg_and_returns_the_clean_result(monkeypatch, _stubbed_io):
    base = _PASSES.PassConfig()
    _setup_worker(monkeypatch, _FakeAssign(), base)
    clean = AB._assign_one("a1")
    faulty = _FakeAssign(fail_sid="a1")
    _setup_worker(monkeypatch, faulty, base)
    out = AB._assign_one("a1", True, [[200.0, 201.0]])
    assert [c[0] for c in faulty.calls] == ["a1", "a1"]
    assert all(c[1] is None for c in faulty.calls) and faulty.calls[0][2] != faulty.calls[1][2]
    assert base.cal_mu is None
    pd.testing.assert_frame_equal(clean["ledger"], out["ledger"])
    assert out["stats"] == clean["stats"]
    assert out["log"][0].startswith("[assign_batch] network error on a1: MascopeConnectionError")


def test_worker_hands_the_target_windows_to_both_attempts(monkeypatch, _stubbed_io):
    seen = []

    def fake(sid, context="ambient-air", **kw):
        seen.append(kw.get("target_windows"))
        if len(seen) == 1:
            raise MX.MascopeTimeoutError("read timed out")
        return _ledger_for(kw.get("cfg"))
    _setup_worker(monkeypatch, fake, _PASSES.PassConfig())
    AB._assign_one("a1", True, [[200.0, 201.0]])
    assert seen == [[[200.0, 201.0]], [[200.0, 201.0]]]


def test_worker_drops_the_failed_attempts_lines(monkeypatch, _stubbed_io):
    n = []

    def fake(sid, context="ambient-air", log=print, **kw):
        n.append(1)
        log(f"attempt {len(n)}")
        if len(n) == 1:
            raise MX.MascopeConnectionError("dns")
        return _ledger_for(kw.get("cfg"))
    _setup_worker(monkeypatch, fake, _PASSES.PassConfig())
    out = AB._assign_one("a1")
    assert "attempt 1" not in out["log"] and out["log"][-1] == "attempt 2"
    assert sum(ln.startswith("[assign_batch]") for ln in out["log"]) == 2   # the error line + the re-run line


# --------------------------------------------------------------------------- batch_noise_edge
def test_noise_edge_rereads_a_file_after_a_dropped_connection(monkeypatch, _stubbed_io):
    calls = []

    def fetch(client, sid, use_cache=True):
        calls.append(sid)
        if len(calls) == 1:
            raise MX.MascopeConnectionError("dns")
        return pd.DataFrame({"peak_id": ["p1", "p2"], "mz": [100.0, 101.0], "height": [3.0, 5.0]})
    monkeypatch.setattr(IO, "fetch_peaks", fetch)
    want = AB.batch_noise_edge(None, ["s1"], edges=None, log=lambda m: None)
    assert calls == ["s1", "s1"] and want is not None


# --------------------------------------------------------------------------- stage guards inside a retry
def test_scope_is_set_only_while_the_retry_runs_fn():
    seen = []
    assert NW.in_retry_scope() is False
    NW.run_file_with_one_retry(lambda: seen.append(NW.in_retry_scope()), "s1", lambda m: None, environ=_ON)
    assert seen == [True] and NW.in_retry_scope() is False
    seen.clear()
    NW.run_file_with_one_retry(lambda: seen.append(NW.in_retry_scope()), "s1", lambda m: None,
                               environ={NW.ENV_WAIT: "0"})
    assert seen == [False]                                        # retry off: no scope, guards as before


def test_scope_is_restored_after_a_failing_fn():
    fn = _Fn(MX.MascopeConnectionError("dns"), MX.MascopeConnectionError("still"))
    with pytest.raises(MX.MascopeConnectionError):
        NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON, _wait=lambda **k: True)
    assert NW.in_retry_scope() is False


def _guarded_stage(exc):
    """assign._safe around a stage that raises `exc`."""
    from types import SimpleNamespace
    st = SimpleNamespace(log=lambda m: None, checkpoint_dir=None)

    def stage():
        raise exc
    return _A._safe(st, "pass1", stage)


def test_safe_lets_a_transient_error_through_only_inside_a_retry():
    # outside a retry (a single-sample run): the stage failure is logged and the run goes on, as before
    out = _guarded_stage(MX.MascopeConnectionError("dns"))
    assert out["committed"] == 0 and "dns" in out["error"]
    # inside a retry: it reaches the retry, which re-runs the file
    calls = []

    def fn():
        calls.append(1)
        if len(calls) == 1:
            return _guarded_stage(MX.MascopeConnectionError("dns"))
        return "clean"
    assert NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON, _wait=lambda **k: True) == "clean"
    assert len(calls) == 2
    # a non-network failure inside a retry is still a stage failure the run carries on from
    assert NW.run_file_with_one_retry(lambda: _guarded_stage(ValueError("bug")), "s1", lambda m: None,
                                      environ=_ON, _wait=lambda **k: pytest.fail("waited"))["error"] == "bug"


# --------------------------------------------------------------------------- a re-run starts from fresh per-sample state
class _Stop(Exception):
    pass


class _GetClient:
    """A client whose samples.get raises `exc` (a dropped connection while the file reads its record)."""

    def __init__(self, exc):
        from types import SimpleNamespace
        self.samples = SimpleNamespace(get=self._get)
        self.exc, self.n = exc, 0

    def _get(self, sid):
        self.n += 1
        raise self.exc


def _scoring_until_record(monkeypatch, client, sid="sg1"):
    """scoring_for_sample up to the point where it has read the sample's record: _Stop carries the record."""
    def stop(rec):
        raise _Stop(rec)
    monkeypatch.setattr(IO, "instrument_type_for", stop)
    IO._SCORING_CACHE.pop(sid, None)
    return IO.scoring_for_sample(client, sid, peaks=pd.DataFrame({"mz": [100.0], "height": [1.0]}))


def test_scoring_record_read_outside_a_retry_falls_back_as_before(monkeypatch):
    client = _GetClient(MX.MascopeConnectionError("dns"))
    with pytest.raises(_Stop) as ei:
        _scoring_until_record(monkeypatch, client)
    assert ei.value.args[0] is None and client.n == 1           # record None: the instrument class unknown


def test_scoring_record_read_lets_a_dropped_connection_through_inside_a_retry(monkeypatch):
    client = _GetClient(MX.MascopeConnectionError("dns"))
    seen = []

    def fn():
        seen.append(1)
        if len(seen) == 1:
            return _scoring_until_record(monkeypatch, client)
        return "clean"
    assert NW.run_file_with_one_retry(fn, "sg1", lambda m: None, environ=_ON, _wait=lambda **k: True) == "clean"
    assert len(seen) == 2 and client.n == 1
    assert "sg1" not in IO._SCORING_CACHE                       # nothing cached from the failed read


def test_scoring_record_read_keeps_swallowing_an_api_answer_inside_a_retry(monkeypatch):
    client = _GetClient(MX.NotFoundError("gone", status_code=404))
    with pytest.raises(_Stop) as ei:
        NW.run_file_with_one_retry(lambda: _scoring_until_record(monkeypatch, client), "sg1", lambda m: None,
                                   environ=_ON, _wait=lambda **k: pytest.fail("waited"))
    assert ei.value.args[0] is None


_STATE_STORES = ("_SCORING_CACHE", "_SCORING_TREND", "_ISO_SCORING", "_SELF_CENTRE", "_TOF_ERROR")


def _state_of(sid):
    return ({n: dict.get(getattr(IO, n), sid) for n in _STATE_STORES},
            sid in IO._SCORING_TREND_INHERITED, sid in IO._ISO_SCORING_INHERITED)


def _poison(sid):
    """What a failed attempt can leave behind: a scoring read while the record was unreadable, its own
    trend / isotope scoring / self-centre / TOF error model, and a dropped inherited flag."""
    IO._SCORING_CACHE[sid] = ("poisoned scoring", {"mz_tolerance_ppm": 15.0, "instrument_type": None})
    IO._SCORING_TREND[sid] = "poisoned trend"
    IO._ISO_SCORING[sid] = {"col": "poisoned", "resp": None}
    IO._SELF_CENTRE[sid] = {"mu_ppm": 9.9}
    IO._TOF_ERROR[sid] = {"k": 9.9}
    IO._ISO_SCORING_INHERITED.discard(sid)
    IO._SCORING_TREND_INHERITED.add(sid)


@pytest.fixture
def _clean_state():
    sids = ("a1", "s_inh")
    yield
    for sid in sids:
        for n in _STATE_STORES:
            dict.pop(getattr(IO, n), sid, None)
        IO._SCORING_TREND_INHERITED.discard(sid)
        IO._ISO_SCORING_INHERITED.discard(sid)


def test_sample_state_restores_entries_and_absences(_clean_state):
    sid = "s_inh"
    IO._ISO_SCORING[sid] = {"col": "area", "resp": None}            # inherited with a stand-in's snapshot
    IO._ISO_SCORING_INHERITED.add(sid)
    before = _state_of(sid)
    restore = IO.sample_state_restorer(sid)
    _poison(sid)
    assert _state_of(sid) != before
    restore()
    assert _state_of(sid) == before


def test_worker_retry_starts_from_the_samples_state_before_the_first_attempt(monkeypatch, _stubbed_io, _clean_state):
    seen = []

    def fake(sid, context="ambient-air", **kw):
        seen.append(_state_of(sid))
        if len(seen) == 1:
            _poison(sid)
            raise MX.MascopeConnectionError("dns")
        return _ledger_for(kw.get("cfg"))
    _setup_worker(monkeypatch, fake, _PASSES.PassConfig())
    AB._assign_one("a1")
    assert len(seen) == 2 and seen[1] == seen[0]


def test_worker_without_a_network_error_leaves_the_state_as_the_run_set_it(monkeypatch, _stubbed_io, _clean_state):
    def fake(sid, context="ambient-air", **kw):
        _poison(sid)
        return _ledger_for(kw.get("cfg"))
    _setup_worker(monkeypatch, fake, _PASSES.PassConfig())
    AB._assign_one("a1")
    assert IO._SCORING_CACHE["a1"][0] == "poisoned scoring"       # a clean run's state is untouched


def test_serial_retry_starts_from_the_samples_state_before_the_first_attempt(tmp_path, monkeypatch, _stubbed_io):
    clean = _FakeAssign()
    _serial_run(tmp_path / "clean", clean, monkeypatch, [])
    victim = clean.calls[1][0]
    seen = []
    inner = _FakeAssign(fail_sid=victim)

    def fake(sid, context="ambient-air", **kw):
        if sid == victim:
            seen.append(_state_of(sid))
            if len(seen) == 1:
                _poison(sid)
        return inner(sid, context=context, **kw)
    try:
        _serial_run(tmp_path / "fault", fake, monkeypatch, [])
        assert len(seen) == 2 and seen[1] == seen[0]
    finally:
        for n in _STATE_STORES:
            dict.pop(getattr(IO, n), victim, None)
        IO._SCORING_TREND_INHERITED.discard(victim)


def test_retry_calls_the_reset_after_the_wait_and_only_on_a_retry():
    order = []
    fn = _Fn(MX.MascopeConnectionError("dns"), "second")
    NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON,
                               _wait=lambda **k: order.append("wait") or True, reset=lambda: order.append("reset"))
    assert order == ["wait", "reset"]
    order.clear()
    NW.run_file_with_one_retry(_Fn("ok"), "s1", lambda m: None, environ=_ON, reset=lambda: order.append("reset"))
    assert order == []


def test_the_second_attempt_runs_outside_the_scope_so_the_stage_guards_behave_as_before():
    seen = []

    def fn():
        seen.append(NW.in_retry_scope())
        if len(seen) == 1:
            return _guarded_stage(MX.MascopeConnectionError("dns"))
        # the second attempt: a stage that fails on the network again is skipped, as a run without the retry does
        return _guarded_stage(MX.MascopeTimeoutError("still slow"))
    out = NW.run_file_with_one_retry(fn, "s1", lambda m: None, environ=_ON, _wait=lambda **k: True)
    assert seen == [True, False] and "still slow" in out["error"]


# --------------------------------------------------------------------------- the chain walk
def _suppressed(inner):
    try:
        try:
            raise inner
        except BaseException:
            raise ValueError("a clean message") from None
    except ValueError as e:
        return e


def test_a_suppressed_context_is_not_read():
    assert NW.is_transient_network_error(_suppressed(MX.MascopeConnectionError("dns"))) is False


def test_the_walk_stops_at_an_api_answer():
    e = _contexted(MX.MascopeConnectionError("dns"))
    try:
        try:
            raise MX.MascopeConnectionError("dns")
        except MX.MascopeConnectionError:
            raise MX.AuthenticationError("bad token", status_code=401)
    except MX.AuthenticationError as a:
        e = a
    assert NW.is_transient_network_error(e) is False
    # a gateway answer is not a definite one: still transient, and a link past it is not needed
    assert NW.is_transient_network_error(_wrapped(MX.ServerError("bad gateway", status_code=502))) is True


# --------------------------------------------------------------------------- the probe through a proxy
def test_probe_target_is_the_proxy_when_one_is_configured(monkeypatch):
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy",
              "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    assert NW._probe_target("https://server.example.org/api") == ("server.example.org", 443)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.org:3128")
    assert NW._probe_target("https://server.example.org/api") == ("proxy.example.org", 3128)
    monkeypatch.setenv("NO_PROXY", "server.example.org")
    assert NW._probe_target("https://server.example.org/api") == ("server.example.org", 443)
