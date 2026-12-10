"""Record / replay of a run's server traffic (peaky/io/replay.py).

Offline throughout: a fake server shaped like the SDK client (the surfaces a batch
run reads: the batch listing, the roster, the time series, each sample's record,
peak table and profile windows, its axis fingerprint, the ionization table) is
wrapped by the RecordingClient through the real io_mascope.connect; the replay
then runs with no server at all -- in a fresh process for the end-to-end checks,
so nothing of the recording run's process state can stand in for the record.

Run: pytest tests/test_replay.py
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mascope_tools.composition.heuristic_filter import anchor_on_monoisotopic, predict_isotopes

from peaky.io import io_mascope as IO
from peaky.io import replay as RP

ROOT = Path(__file__).resolve().parents[1]
DATASET = "Test dataset"
BATCH = "Test batch NO3"
BATCH_ID = "BATCHxxxxxxxxxx1"
SIDS = ["SAMPLExxxxxxxx01", "SAMPLExxxxxxxx02", "SAMPLExxxxxxxx03", "SAMPLExxxxxxxx04"]
#: nitrate-cluster ions of plain CHO / CHON neutrals and the reagent's own
IONS = (("C10H16NO7", 6.0e4), ("C10H14NO8", 4.0e4), ("C6H8NO7", 5.0e4), ("C5H10N3O11", 2.0e4),
        ("C8H12NO8", 3.0e4), ("C7H10NO7", 2.5e4), ("NO3", 4.0e5), ("HN2O6", 1.5e5))
R_PROFILE = 60000.0
_T0 = pd.Timestamp("2020-01-01T00:00:00Z")


def _file_table(sid: str) -> pd.DataFrame:
    k = SIDS.index(sid)
    rng = np.random.default_rng(11 + k)
    rows = []
    for tag, (ion, h) in enumerate(IONS):
        mzs, ints, _ = anchor_on_monoisotopic(*predict_isotopes(ion, -1))
        for i, (m, r) in enumerate(zip(mzs, ints / ints[0])):
            if r >= 0.01:
                rows.append({"peak_id": f"{sid[-2:]}-{tag}-{i}", "mz": float(m),
                             "height": h * (1.0 + 0.15 * k) * float(r)})
    for j, m in enumerate(np.sort(rng.uniform(70.0, 440.0, 36))):   # sparse unexplained lines
        rows.append({"peak_id": f"{sid[-2:]}-f{j}", "mz": float(np.round(m, 4)),
                     "height": float(rng.uniform(300.0, 3000.0))})
    t = pd.DataFrame(rows).sort_values("mz", ignore_index=True)
    t["area"] = t["height"] * 0.01
    t["signal_to_noise"] = t["height"] / 25.0
    return t


def _series() -> pd.DataFrame:
    return pd.concat([_file_table(s).assign(sample_item_id=s, sample_item_name=f"file_{i}",
                                            sample_batch_name=BATCH,
                                            datetime_utc=_T0 + pd.Timedelta(minutes=10 * i))
                      for i, s in enumerate(SIDS)], ignore_index=True)


class FakeServer:
    """The SDK surfaces a batch run reads, every call counted in `calls`."""

    def __init__(self):
        self.calls: list = []
        srv = self

        class _Batches:
            def list(self, dataset=None):            # noqa: A003
                srv.calls.append("batches.list")
                return pd.DataFrame({"sample_batch_id": [BATCH_ID], "sample_batch_name": [BATCH],
                                     "dataset_id": ["DSxxxxxxxxxxxxx1"]})

        class _Samples:
            def list(self, batch=None, *, batches=None, dataset=None, drop_columns=None):   # noqa: A003
                srv.calls.append("samples.list")
                return pd.DataFrame({"sample_item_id": SIDS,
                                     "sample_item_name": [f"file_{i}" for i in range(len(SIDS))],
                                     "datetime_utc": [_T0 + pd.Timedelta(minutes=10 * i)
                                                      for i in range(len(SIDS))],
                                     "instrument_type": ["orbitrap"] * len(SIDS),
                                     "polarity": ["negative"] * len(SIDS)})

            def get(self, sample_id):
                srv.calls.append("samples.get")
                return {"sample_item_id": sample_id, "instrument_type": "orbitrap"}

            def get_peaks(self, sample_id, *, areas=True, heights=True, average=True, matches=True,
                          t_min=None, t_max=None, mz_min=None, mz_max=None):
                srv.calls.append("samples.get_peaks")
                return _file_table(sample_id)

            def get_spectrum(self, sample_id, *, t_min=None, t_max=None, mz_min=None, mz_max=None):
                srv.calls.append("samples.get_spectrum")
                t = _file_table(sample_id)
                x = np.linspace(mz_min, mz_max, 600)
                y = np.zeros_like(x)
                for m, h in zip(t["mz"], t["height"]):
                    sd = m / R_PROFILE / 2.3548
                    y += h * np.exp(-0.5 * ((x - m) / sd) ** 2)
                return pd.DataFrame({"mz": x, "intensity": y})

            def get_axis_fingerprint(self, sample_id):
                srv.calls.append("samples.get_axis_fingerprint")
                raise RuntimeError("404 Not Found: no fingerprint for this sample")

        class _Ion:
            def list(self):                          # noqa: A003
                srv.calls.append("ionization.list")
                mechs = sorted(set(IO.ADDUCT_TO_MECH.values()))
                return pd.DataFrame({"ionization_mechanism": mechs, "ionization_mechanism_id": mechs,
                                     "ionization_mechanism_polarity":
                                         ["positive" if m.rstrip(".").endswith("+") else "negative"
                                          for m in mechs]})

        self.batches, self.samples, self.ionization = _Batches(), _Samples(), _Ion()
        self.access_token = "not-a-real-token"

    def load_peaks(self, dataset, batches=None, *, samples=None, exact=False, matches=True, areas=True,
                   heights=True, average=True, confirm_above=100, max_workers=8):
        self.calls.append("load_peaks")
        return _series()


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No .env is read, no real cache is touched, no replay / record state leaks."""
    for k in (RP.ENV_REPLAY, RP.ENV_RECORD, RP.ENV_LENIENT, RP.ENV_STATE):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(IO, "_find_env", lambda explicit=None: str(tmp_path / "no.env"))
    monkeypatch.setenv("MASCOPE_URL", "https://x.test")
    monkeypatch.setenv("MASCOPE_ACCESS_TOKEN", "not-a-real-token")
    cache = tmp_path / "cache"
    monkeypatch.setitem(IO.fetch_peaks.__kwdefaults__, "cache_root", cache)
    monkeypatch.setitem(IO.fetch_axis_fingerprint.__wrapped__.__kwdefaults__, "cache_root", cache)
    RP._reset_process_state_for_tests()
    yield
    RP._reset_process_state_for_tests()


@pytest.fixture
def server(monkeypatch):
    srv = FakeServer()
    import mascope_sdk
    monkeypatch.setattr(mascope_sdk, "MascopeClient", lambda **kw: srv)
    return srv


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #
def test_recording_is_off_by_default(server, tmp_path):
    c = IO.connect()
    assert c is server and not isinstance(c, RP.RecordingClient)
    assert not RP.recording_requested()
    assert RP.bind_run_dir(str(tmp_path / "run")) is None
    assert not (tmp_path / "run").exists()


def test_key_normalisation():
    params = RP.signature_of(FakeServer().samples.get_peaks)
    a = RP.normalize(params, ("S1",), {})
    assert a == RP.normalize(params, (), {"sample_id": "S1"})
    assert a == RP.normalize(params, ("S1",), {"matches": True})          # a default is no argument
    assert a != RP.normalize(params, ("S1",), {"matches": False})
    assert RP.normalize(params, ("S1",), {"mz_min": 100.0}) == RP.normalize(params, ("S1",), {"mz_min": 100})
    assert RP.normalize(params, ("S1",), {"mz_min": np.float64(100.5)})["mz_min"] == 100.5
    lp = RP.signature_of(FakeServer().load_peaks)
    # the transport knobs (worker count, the confirmation prompt) are not the answer's
    assert RP.normalize(lp, ("D",), {"batches": "B", "max_workers": 3, "confirm_above": None}) \
        == RP.normalize(lp, ("D",), {"batches": "B"})
    import re
    assert RP.canon(re.compile("^a$", re.I)) == {"re": "^a$", "flags": int(re.compile("^a$", re.I).flags)}
    assert RP.canon({"b": (1, 2), "a": {3, 1}}) == {"a": [1, 3], "b": [1, 2]}
    assert RP.key_of("x", a) == RP.key_of("x", dict(reversed(list(a.items()))))


def test_record_then_replay_round_trip(server, tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    c = IO.connect()
    assert isinstance(c, RP.RecordingClient)
    peaks = IO.fetch_peaks(c, SIDS[0])
    spec = IO.fetch_spectrum(c, SIDS[0], 100.0, 101.0)
    roster = IO.fetch_batch_samples(c, BATCH, dataset=DATASET)
    ions = c.ionization.list()
    assert c.samples.get(SIDS[1])["instrument_type"] == "orbitrap"
    assert IO.fetch_axis_fingerprint(c, SIDS[0], log=lambda m: None) is None   # the server's 404
    assert (rec / "RECORD.json").is_file() and json.loads((rec / "RECORD.json").read_text())["format"] == RP.FORMAT
    # the token is never written
    assert not any("not-a-real-token" in p.read_text(errors="ignore") for p in rec.rglob("*.json"))

    RP._reset_process_state_for_tests()          # the replay runs as a new process (one role per process)
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.delenv("MASCOPE_URL")
    monkeypatch.delenv("MASCOPE_ACCESS_TOKEN")
    n_live = len(server.calls)
    r = IO.connect()
    assert isinstance(r, RP.ReplayClient)
    pd.testing.assert_frame_equal(IO.fetch_peaks(r, SIDS[0]), peaks)
    pd.testing.assert_frame_equal(IO.fetch_spectrum(r, SIDS[0], 100.0, 101.0), spec)
    pd.testing.assert_frame_equal(IO.fetch_batch_samples(r, BATCH, dataset=DATASET), roster)
    pd.testing.assert_frame_equal(r.ionization.list(), ions)
    assert r.samples.get(sample_id=SIDS[1])["instrument_type"] == "orbitrap"
    assert IO.fetch_axis_fingerprint(r, SIDS[0], log=lambda m: None) is None
    assert len(server.calls) == n_live                   # the server was not asked again
    # a served frame is a copy: mutating it does not change the next answer
    got = IO.fetch_peaks(r, SIDS[0])
    got["mz"] = 0.0
    assert IO.fetch_peaks(r, SIDS[0])["mz"].iloc[0] != 0.0
    # the recorded fetch_peaks answer is the server's table, not a cached file read on replay
    assert not (tmp_path / "cache" / SIDS[1]).exists()


def test_replay_serves_the_record_not_the_global_cache(server, tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    IO.fetch_peaks(IO.connect(), SIDS[0])                # fetched and cached
    cached = tmp_path / "cache" / SIDS[0] / "peaks.v2.parquet"
    assert cached.is_file()
    pd.DataFrame({"peak_id": ["X"], "mz": [1.0], "height": [1.0]}).to_parquet(cached)   # the cache moves on
    RP._reset_process_state_for_tests()          # the replay runs as a new process
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    assert len(IO.fetch_peaks(IO.connect(), SIDS[0])) > 1


def _record_one(server, tmp_path, monkeypatch, fn):
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    fn(IO.connect())
    RP._reset_process_state_for_tests()          # the replay runs as a new process (one role per process)
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    return rec


def test_a_miss_raises_replaymiss_and_the_handlers_do_not_swallow_it(server, tmp_path, monkeypatch):
    from peaky.batch import assign_batch as AB
    from peaky.batch import tracefirst as TFT
    rec = _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    r = IO.connect()
    assert issubclass(RP.ReplayMiss, BaseException) and not issubclass(RP.ReplayMiss, Exception)
    with pytest.raises(RP.ReplayMiss) as e:
        r.samples.get(SIDS[0])
    assert "samples.get" in str(e.value) and str(rec) in str(e.value)
    # scoring_for_sample reads the sample record under `except Exception`: a miss passes through
    IO._SCORING_CACHE.pop(SIDS[0], None)
    with pytest.raises(RP.ReplayMiss):
        IO.scoring_for_sample(r, SIDS[0], IO.fetch_peaks(r, SIDS[0]))
    # batch_noise_edge reads every file's table under `except Exception` (a miss there would
    # silently move the TOF tier floor): it passes through
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss):
        AB.batch_noise_edge(IO.connect(), [SIDS[1]])
    RP._reset_process_state_for_tests()
    assert AB.batch_noise_edge(IO.connect(), [SIDS[0]]) is not None      # recorded: served
    # the profile windows and the fingerprint read: same
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss):
        TFT.measure_resolution(IO.connect(), SIDS[0], log=lambda m: None)
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss):
        IO.fetch_axis_fingerprint(IO.connect(), SIDS[2], log=lambda m: None)
    # and query_candidates (its broad handler answers [] for a failed query)
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss):
        IO.query_candidates(IO.connect(), 200.0, ["[M-H]-"], formula_ranges="C1-20H1-40O0-10")


def test_a_miss_pickles_across_a_process_boundary():
    m = pickle.loads(pickle.dumps(RP.ReplayMiss("samples.get", '{"sample_id": "S"}', "/rec")))
    assert isinstance(m, RP.ReplayMiss) and m.call == "samples.get" and "/rec" in str(m)
    e = pickle.loads(pickle.dumps(RP.ReplayedError("404 gone", "x.NotFound", 404)))
    assert e.status_code == 404 and e.response.status_code == 404


def test_a_tampered_answer_fails_loudly(server, tmp_path, monkeypatch):
    rec = _record_one(server, tmp_path, monkeypatch, lambda c: c.samples.get(SIDS[0]))
    meta = next((rec / "calls" / "samples.get").glob("*.meta.json"))
    ans = rec / "calls" / "samples.get" / json.loads(meta.read_text())["file"]
    ans.write_text(ans.read_text().replace("orbitrap", "tof"))
    with pytest.raises(RP.ReplayCorrupt, match="content hash"):
        IO.connect().samples.get(SIDS[0])
    monkeypatch.setenv(RP.ENV_LENIENT, "1")            # never tolerated, lenient or not
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayCorrupt):
        IO.connect().samples.get(SIDS[0])


def test_a_recorded_failure_is_replayed_as_a_failure(server, tmp_path, monkeypatch):
    def bad(c):
        with pytest.raises(RuntimeError):
            c.samples.get_axis_fingerprint(SIDS[0])
    _record_one(server, tmp_path, monkeypatch, bad)
    with pytest.raises(RP.ReplayedError, match="404 Not Found"):
        IO.connect().samples.get_axis_fingerprint(SIDS[0])


def test_lenient_mode_counts_misses_and_lets_the_handlers_act(server, tmp_path, monkeypatch):
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    state = tmp_path / "state"
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    monkeypatch.setenv(RP.ENV_STATE, str(state))
    r = IO.connect()
    with pytest.raises(RP.ReplayMissError):            # an ordinary error now
        r.samples.get(SIDS[0])
    IO._SCORING_CACHE.pop(SIDS[0], None)
    IO.scoring_for_sample(r, SIDS[0], IO.fetch_peaks(r, SIDS[0]))      # its handler takes the miss
    assert r.stats()["n_miss"] == 2 and r.stats()["n_served"] >= 1
    RP.flush_all()
    got = RP.collect_stats(state)
    assert got["n_miss"] == 2 and [m["call"] for m in got["misses"]] == ["samples.get", "samples.get"]
    assert not (state / "STOP").exists()


def _worker_probe(sid):
    """In a spawned worker: whatever io_mascope.connect() builds from the env."""
    c = IO.connect()
    out = {"type": type(c).__name__}
    try:
        out["n"] = len(IO.fetch_peaks(c, sid))
    except BaseException as e:   # noqa: BLE001 -- the probe reports what it got
        out["error"] = type(e).__name__
    return out


def test_spawned_workers_inherit_the_env_var_client(server, tmp_path, monkeypatch):
    rec = _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    state = tmp_path / "state"
    monkeypatch.setenv(RP.ENV_STATE, str(state))
    monkeypatch.delenv("MASCOPE_URL")
    monkeypatch.delenv("MASCOPE_ACCESS_TOKEN")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        a = ex.submit(_worker_probe, SIDS[0]).result()
        b = ex.submit(_worker_probe, SIDS[3]).result()
    assert a == {"type": "ReplayClient", "n": len(_file_table(SIDS[0]))}
    assert b == {"type": "ReplayClient", "error": "ReplayMiss"}
    got = RP.collect_stats(state)                        # written by the workers themselves
    assert got["n_served"] >= 1 and got["n_miss"] == 1 and (state / "STOP").exists()
    assert str(rec)


def test_a_strict_miss_in_one_process_stops_the_others(server, tmp_path, monkeypatch):
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    state = tmp_path / "state"
    state.mkdir()
    (state / "STOP").write_text("samples.get({})")
    monkeypatch.setenv(RP.ENV_STATE, str(state))
    with pytest.raises(RP.ReplayMiss, match="another process"):
        IO.fetch_peaks(IO.connect(), SIDS[0])


# --------------------------------------------------------------------------- #
# end to end: a recorded fake-server batch, replayed offline in a fresh process
# --------------------------------------------------------------------------- #
def _record_batch(base: Path, monkeypatch):
    from peaky import pipeline as PL
    from peaky.assignment.passes import PassConfig
    monkeypatch.setenv(RP.ENV_RECORD, RP.RECORD_AUTO)
    # a cfg off the defaults (as the CLI's --sidelobe-* flags hand one in): the replay must use it
    res = PL.run_batch(batch=BATCH, dataset=DATASET, reagent="NO3", base_out=str(base),
                       do_report=False, n_jobs=1, residual=False, cfg=PassConfig(sidelobe_ratio=40.0),
                       log=lambda *a, **k: None)
    return Path(res["ctx"].out_dir)


def _offline_env(out: Path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MASCOPE_", "PEAKY_"))}       # no credentials at all
    env["PYTHONPATH"] = str(ROOT)
    env["HOME"] = str(out / "home")                          # no user files either
    env["TMPDIR"] = str(out / "tmp")                         # where a replay's state dir goes
    (out / "home").mkdir(parents=True, exist_ok=True)
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    env.update(extra)
    return env


def _replay_cli(run_dir: Path, out: Path, *extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "peaky", "replay", str(run_dir), "--out-dir", str(out),
                           *extra], capture_output=True, text=True, env=_offline_env(out), cwd=str(out),
                          timeout=900)


def _sha(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def _new_run(out: Path) -> Path:
    runs = [d for d in out.iterdir() if d.is_dir() and (d / "batch_summary.json").is_file()
            and (d / "run_manifest.json").is_file()]
    assert len(runs) == 1, runs
    return runs[0]


@pytest.fixture(scope="module")
def recorded_batch(tmp_path_factory):
    """One recorded batch run (module scope: the end-to-end tests share it)."""
    mpatch = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("recorded")
    try:
        for k in (RP.ENV_REPLAY, RP.ENV_RECORD, RP.ENV_LENIENT, RP.ENV_STATE):
            mpatch.delenv(k, raising=False)
        mpatch.setattr(IO, "_find_env", lambda explicit=None: str(tmp / "no.env"))
        mpatch.setenv("MASCOPE_URL", "https://x.test")
        mpatch.setenv("MASCOPE_ACCESS_TOKEN", "not-a-real-token")
        mpatch.setitem(IO.fetch_peaks.__kwdefaults__, "cache_root", tmp / "cache")
        mpatch.setitem(IO.fetch_axis_fingerprint.__wrapped__.__kwdefaults__, "cache_root", tmp / "cache")
        srv = FakeServer()
        import mascope_sdk
        mpatch.setattr(mascope_sdk, "MascopeClient", lambda **kw: srv)
        RP._reset_process_state_for_tests()
        run_dir = _record_batch(tmp / "runs", mpatch)
        return SimpleNamespace(run_dir=run_dir, calls=list(srv.calls), tmp=tmp)
    finally:
        mpatch.undo()
        RP._reset_process_state_for_tests()


def test_the_recorded_batch_holds_every_answer_it_read(recorded_batch):
    rec = recorded_batch.run_dir / "replay"
    calls = {p.name for p in (rec / "calls").iterdir()}
    for c in ("batches.list", "samples.list", "load_peaks", "fetch_peaks", "samples.get",
              "ionization.list", "samples.get_spectrum", "fetch_axis_fingerprint", "input.run_args"):
        assert c in calls, (c, calls)
    assert "samples.get_peaks" not in calls             # recorded once, as fetch_peaks
    assert (rec / "run_args.json").is_file()
    args = RP.load_run_args(rec)
    assert args["fn"] == "peaky.pipeline.run_batch" and args["kwargs"]["batch"] == BATCH
    assert "log" not in args["kwargs"] and args["kwargs"]["n_jobs"] == 1
    assert set(recorded_batch.calls) >= {"load_peaks", "samples.get_spectrum", "samples.get_axis_fingerprint"}


@pytest.mark.parametrize("jobs", [1, 2])
def test_an_offline_replay_reproduces_the_ledgers(recorded_batch, tmp_path, jobs):
    orig = recorded_batch.run_dir
    out = tmp_path / f"replay{jobs}"
    (out / "home").mkdir(parents=True)
    p = _replay_cli(orig, out, "--jobs", str(jobs))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    new = _new_run(out)
    assert _sha(new / "merged_ledger.csv") == _sha(orig / "merged_ledger.csv")
    per = sorted(f.name for f in (orig / "per_file").glob("*_ledger.csv"))
    assert per and per == sorted(f.name for f in (new / "per_file").glob("*_ledger.csv"))
    for name in per:
        assert _sha(new / "per_file" / name) == _sha(orig / "per_file" / name), name
    summ = json.loads((new / "batch_summary.json").read_text())
    assert summ["replay"]["mode"] == "strict" and summ["replay"]["n_miss"] == 0
    assert summ["replay"]["n_served"] > 0
    assert "REPLAY MISS" not in p.stderr
    # the run's configuration came back with its arguments
    man_o = json.loads((orig / "run_manifest.json").read_text())
    man_n = json.loads((new / "run_manifest.json").read_text())
    assert man_n["config"] == man_o["config"] and man_o["config"]["sidelobe_ratio"] == 40.0
    assert man_n["input"]["batch_id"] == man_o["input"]["batch_id"]
    assert man_n["output"]["merged_ledger_sha1"] == man_o["output"]["merged_ledger_sha1"]
    # the replay says it is one: the manifest and the registry row carry the marker; the source
    # run's manifest says its answers were recorded
    assert man_n["replay"]["role"] == "replay" and man_n["replay"]["source_run"] == str(orig)
    assert man_n["replay"]["merge_only"] is False and man_n["replay"]["n_miss"] == 0
    rows = [json.loads(x) for x in (out / "index.jsonl").read_text().splitlines()]
    assert rows[-1]["replay"]["role"] == "replay"
    assert man_o["replay"] == {"role": "record", "record_dir": str(orig / "replay")}
    assert summ["replay"]["lists_match"] is True
    # no state dir is left behind (an exit-time flush does not create it again)
    assert not list((out / "tmp").glob("peaky-replay-state-*"))


def test_a_record_made_through_a_network_retry_replays_to_the_clean_run(recorded_batch, tmp_path):
    """io.netwait: a batch recorded while one file's assignment lost the connection once (the file waited
    and was re-run) leaves a record a strict replay serves in full, and both the recorded run and its
    replay hold the ledgers of the run that never lost the connection."""
    import inspect
    from mascope_sdk.exceptions import MascopeConnectionError
    from peaky.io import netwait as NW
    mpatch = pytest.MonkeyPatch()
    tmp = tmp_path / "rec"
    victim = SIDS[1]
    fired = []
    try:
        for k in (RP.ENV_REPLAY, RP.ENV_RECORD, RP.ENV_LENIENT, RP.ENV_STATE):
            mpatch.delenv(k, raising=False)
        mpatch.setattr(IO, "_find_env", lambda explicit=None: str(tmp / "no.env"))
        mpatch.setenv("MASCOPE_URL", "https://x.test")
        mpatch.setenv("MASCOPE_ACCESS_TOKEN", "not-a-real-token")
        mpatch.setenv(NW.ENV_WAIT, "60")
        mpatch.setattr(NW, "probe", lambda *a, **k: True)           # never a real connect
        mpatch.setitem(IO.fetch_peaks.__kwdefaults__, "cache_root", tmp / "cache")
        mpatch.setitem(IO.fetch_axis_fingerprint.__wrapped__.__kwdefaults__, "cache_root", tmp / "cache")
        srv = FakeServer()

        def client_factory(**kw):
            # the incident's failure: connect() inside one file's assign.run cannot reach the server (the
            # client's first request, the workspace list, fails) -- once, for the victim
            for f in inspect.stack():
                if (f.function == "run" and f.filename.endswith(os.path.join("assignment", "assign.py"))
                        and f.frame.f_locals.get("sample_id") == victim and not fired):
                    fired.append("connect")
                    raise MascopeConnectionError("Could not connect: NameResolutionError (injected)")
            return srv
        import mascope_sdk
        mpatch.setattr(mascope_sdk, "MascopeClient", client_factory)
        RP._reset_process_state_for_tests()
        run_dir = _record_batch(tmp / "runs", mpatch)
    finally:
        mpatch.undo()
        RP._reset_process_state_for_tests()
    assert fired, "the injected connection error never fired"
    clean = recorded_batch.run_dir
    assert _sha(run_dir / "merged_ledger.csv") == _sha(clean / "merged_ledger.csv")
    assert _sha(run_dir / "per_file" / f"{victim}_ledger.csv") == _sha(clean / "per_file" / f"{victim}_ledger.csv")
    out = tmp_path / "replay"
    (out / "home").mkdir(parents=True)
    p = _replay_cli(run_dir, out, "--jobs", "1")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    new = _new_run(out)
    summ = json.loads((new / "batch_summary.json").read_text())
    assert summ["replay"]["mode"] == "strict" and summ["replay"]["n_miss"] == 0
    assert _sha(new / "merged_ledger.csv") == _sha(clean / "merged_ledger.csv")
    for f in sorted((clean / "per_file").glob("*_ledger.csv")):
        assert _sha(new / "per_file" / f.name) == _sha(f), f.name


def test_a_replay_with_a_removed_answer_stops_loudly(recorded_batch, tmp_path):
    import shutil
    orig = tmp_path / "copy"
    shutil.copytree(recorded_batch.run_dir, orig)
    for f in (orig / "replay" / "calls" / "samples.get").glob("*"):
        f.unlink()                                       # every sample record gone
    out = tmp_path / "out"
    (out / "home").mkdir(parents=True)
    p = _replay_cli(orig, out, "--jobs", "2")      # the miss happens in a spawned worker
    assert p.returncode != 0 and "REPLAY MISS" in p.stderr and "samples.get" in p.stderr
    partial = [d for d in out.iterdir() if d.is_dir() and d.name.startswith("Test-batch")]
    assert len(partial) == 1 and (partial[0] / RP.STOPPED_MARKER).is_file()   # the stop is marked
    p = _replay_cli(orig, out, "--lenient")
    assert p.returncode == 0, p.stderr[-3000:]
    summ = json.loads((_new_run(out) / "batch_summary.json").read_text())
    assert summ["replay"]["mode"] == "lenient" and summ["replay"]["n_miss"] >= 1
    assert {m["call"] for m in summ["replay"]["misses"]} == {"samples.get"}


def test_a_subset_replay_presets_the_batch_edge_and_turns_residual_off(recorded_batch, tmp_path):
    orig = recorded_batch.run_dir
    out = tmp_path / "sub"
    (out / "home").mkdir(parents=True)
    sid = json.loads((orig / "batch_summary.json").read_text())["sample_ids"][0]
    p = _replay_cli(orig, out, "--samples", sid)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "noise edge preset" in p.stdout and "residual stage off" in p.stdout
    new = _new_run(out)
    # this file's own ledger comes back byte-identical (the batch-level inputs it reads -- the edge,
    # the width model, the axis, the occurrence table -- are the full run's)
    assert _sha(new / "per_file" / f"{sid}_ledger.csv") == _sha(orig / "per_file" / f"{sid}_ledger.csv")
    summ = json.loads((new / "batch_summary.json").read_text())
    assert summ["sample_ids"] == [sid] and summ["replay"]["samples"] == [sid]
    osumm = json.loads((orig / "batch_summary.json").read_text())
    assert summ["noise_edge_batch_cps"] == osumm["noise_edge_batch_cps"]


@pytest.mark.parametrize("jobs", [1, 2])
def test_a_merge_only_replay_reruns_the_batch_stages_on_the_recorded_file_results(recorded_batch, tmp_path, jobs):
    import shutil
    orig = tmp_path / "copy"
    shutil.copytree(recorded_batch.run_dir, orig)
    rec = orig / "replay"
    assert len(list((rec / "calls" / "assign.run").glob("*.pkl.gz"))) == len(SIDS)
    # the sample records are read only inside each file's assignment: without them a merge-only
    # replay still runs (the files are not assigned again) -- a full replay could not
    for f in (rec / "calls" / "samples.get").glob("*"):
        f.unlink()
    out = tmp_path / "out"
    (out / "home").mkdir(parents=True)
    p = _replay_cli(orig, out, "--merge-only", "--jobs", str(jobs))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    new = _new_run(out)
    assert _sha(new / "merged_ledger.csv") == _sha(orig / "merged_ledger.csv")
    for f in (orig / "per_file").glob("*_ledger.csv"):        # the post-merge rewrite included
        assert _sha(new / "per_file" / f.name) == _sha(f), f.name
    summ = json.loads((new / "batch_summary.json").read_text())
    assert summ["replay"]["merge_only"] is True and summ["replay"]["n_miss"] == 0


def test_a_frame_parquet_cannot_carry_exactly_is_pickled_gzipped_and_comes_back_whole(tmp_path):
    # list-valued cells (the batch series' collection columns) read back from parquet as arrays
    n = 60000
    df = pd.DataFrame({"mz": np.linspace(100.0, 500.0, n), "ids": [["a", f"c{i}"] for i in range(n)]})
    df.attrs = {"complete": True, "failures": []}
    st = RP.Store(tmp_path / "rec")
    st.put("load_peaks", {"batches": "B"}, value=df)
    meta = json.loads(next((tmp_path / "rec" / "calls" / "load_peaks").glob("*.meta.json")).read_text())
    assert meta["kind"] == "pickle.gz" and meta["file"].endswith(".pkl.gz")
    _, kind, back = RP.Store(tmp_path / "rec").get("load_peaks", {"batches": "B"})
    assert kind == "pickle.gz" and back.equals(df) and back.attrs == df.attrs
    assert isinstance(back["ids"].iloc[0], list)
    mode = (tmp_path / "rec" / "calls" / "load_peaks" / meta["file"]).stat().st_mode & 0o777
    assert mode == 0o644


# --------------------------------------------------------------------------- #
# a second set of cases
# --------------------------------------------------------------------------- #
def test_peaky_batch_under_replay_reads_no_dotenv_and_needs_no_credentials(tmp_path, monkeypatch):
    from peaky import cli
    from peaky import pipeline as PL
    for k in ("MASCOPE_URL", "MASCOPE_ACCESS_TOKEN", "PEAKY_OUTPUT_DIR"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / "fake.env"
    env.write_text("MASCOPE_URL=https://x.test\nMASCOPE_ACCESS_TOKEN=FAKE-TOKEN-FROM-DOTENV\n"
                   f"PEAKY_OUTPUT_DIR={tmp_path / 'from-dotenv'}\n")
    monkeypatch.setattr(IO, "_find_env", lambda explicit=None: str(env))     # a .env IS findable
    rec = tmp_path / "rec"
    RP.Store(rec)._header()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    seen = {}

    def fake_run_batch(**kw):
        seen.update(base_out=kw["base_out"], token=os.environ.get("MASCOPE_ACCESS_TOKEN"))
        raise SystemExit(0)
    monkeypatch.setattr(PL, "run_batch", fake_run_batch)
    with pytest.raises(SystemExit):
        cli.main(["batch", "--batch", BATCH, "--dataset", DATASET, "--reagent", "NO3", "--no-progress"])
    assert seen["token"] is None                                  # no token entered the process
    assert "from-dotenv" not in seen["base_out"]
    monkeypatch.setattr(IO, "_find_env", lambda explicit=None: str(tmp_path / "none.env"))
    cli._require_creds()                                          # no creds, no .env: no exit under replay


def _bind_record(monkeypatch, tmp_path, server, fn, **env):
    """Record `fn(client)` into an explicit dir the way a run does (bind_run_dir writes the run's
    environment and user list dir), then switch to replaying it."""
    rec = tmp_path / "rec"
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    fn(IO.connect())
    RP.bind_run_dir(str(tmp_path / "run"), log=lambda *a: None)
    monkeypatch.delenv(RP.ENV_RECORD)
    for k in env:
        monkeypatch.delenv(k, raising=False)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    return rec


def test_a_steering_switch_the_run_read_is_recorded_and_a_difference_misses(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]),
                       PEAKY_LOCAL_SCORING="0")
    env = RP.Store(rec).get("input.env", {})[2]
    # the switch and the test session's no-universe dir (tests/conftest.py sets $PEAKY_UNIVERSE_DIR for every test)
    assert env["steering"] == {"PEAKY_LOCAL_SCORING": "0", "PEAKY_UNIVERSE_DIR": os.environ["PEAKY_UNIVERSE_DIR"]}
    with pytest.raises(RP.ReplayMiss, match="PEAKY_LOCAL_SCORING"):
        IO.connect()                                              # replayed without the switch: strict
    RP._reset_process_state_for_tests()
    monkeypatch.setenv("PEAKY_LOCAL_SCORING", "0")
    assert isinstance(IO.connect(), RP.ReplayClient)              # the same switch: served
    RP._reset_process_state_for_tests()
    monkeypatch.delenv("PEAKY_LOCAL_SCORING")
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    assert IO.connect().stats()["n_miss"] == 1                    # lenient: counted, the run goes on
    # `peaky replay` applies the recorded switches before the run
    monkeypatch.delenv(RP.ENV_LENIENT)
    notes: list = []
    RP._apply_environment(RP.Store(rec), str(tmp_path / "state"), notes)
    assert os.environ["PEAKY_LOCAL_SCORING"] == "0" and not notes


def test_a_worker_count_switch_is_not_steering(server, tmp_path, monkeypatch):
    # $PEAKY_LEVEL_JOBS (like $PEAKY_JOBS) sets how many processes do the work, not what they find: a record made
    # with it replays without it and the other way round (the suite runner sets it; the full suite on an
    # integration tip failed 6 replay tests on exactly this)
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]),
                       PEAKY_LEVEL_JOBS="1")
    env = RP.Store(rec).get("input.env", {})[2]
    assert "PEAKY_LEVEL_JOBS" not in env["steering"]
    monkeypatch.delenv("PEAKY_LEVEL_JOBS", raising=False)
    assert isinstance(IO.connect(), RP.ReplayClient)              # replayed without it: served
    RP._reset_process_state_for_tests()
    monkeypatch.setenv("PEAKY_LEVEL_JOBS", "4")
    assert isinstance(IO.connect(), RP.ReplayClient)              # another count: served
    assert {"PEAKY_JOBS", "PEAKY_MATCH_WORKERS", "PEAKY_LOAD_WORKERS", "PEAKY_LEVEL_JOBS"} <= RP.OPS_ENV


def test_the_user_reference_lists_are_recorded_and_served_from_the_record(server, tmp_path, monkeypatch):
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "mylist.json").write_text('{"id": "mylist"}')
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(lists))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    assert (rec / RP.LISTS_SUBDIR / "mylist.json").read_text() == '{"id": "mylist"}'
    # the env route compares this machine's list dir with the record's
    (lists / "shadow.json").write_text('{"id": "shadow"}')
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(lists))
    with pytest.raises(RP.ReplayMiss, match="reference lists"):
        IO.connect()
    RP._reset_process_state_for_tests()
    # `peaky replay` points the run at the record's copy: this machine's dir is not read
    notes: list = []
    RP._apply_environment(RP.Store(rec), str(tmp_path / "state"), notes)
    assert os.environ["PEAKY_LISTS_DIR"] == str(rec / RP.LISTS_SUBDIR)
    assert isinstance(IO.connect(), RP.ReplayClient)
    # a damaged copy is refused
    RP._reset_process_state_for_tests()
    (rec / RP.LISTS_SUBDIR / "mylist.json").write_text('{"id": "changed"}')
    with pytest.raises(RP.ReplayCorrupt):
        RP._apply_environment(RP.Store(rec), str(tmp_path / "state"), [])


def test_finish_run_compares_the_activated_lists_with_the_source_runs(tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    RP.Store(rec)._header()
    run = tmp_path / "run"
    run.mkdir()
    (run / "batch_summary.json").write_text(json.dumps(
        {"lists": [{"id": "a", "version": "1", "sha256": "x"}, {"id": "shadow", "version": "1", "sha256": "y"}]}))
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    RP._SESSION.update(source_run="src", source_lists=[{"id": "a", "version": "1", "sha256": "x"}])
    marker = RP.finish_run(str(run), log=lambda *a: None)
    block = json.loads((run / "batch_summary.json").read_text())["replay"]
    assert block["lists_match"] is False and block["lists_differ"]["replay"][1][0] == "shadow"
    assert marker["role"] == "replay" and marker["source_run"] == "src"


def test_an_env_var_lenient_replay_reports_its_misses_on_stderr_and_in_the_summary(
        server, tmp_path, monkeypatch, capsys):
    from peaky.batch import assign_batch as AB
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    run = tmp_path / "run"
    run.mkdir()
    (run / "batch_summary.json").write_text("{}")
    RP.bind_run_dir(str(run), log=lambda *a: None)      # pipeline.run_batch: makes the state dir
    state = os.environ[RP.ENV_STATE]
    assert AB.batch_noise_edge(IO.connect(), [SIDS[2]]) is None       # the handler took the miss
    assert "MISS (lenient) fetch_peaks" in capsys.readouterr().err
    RP.finish_run(str(run), log=lambda *a: None)
    block = json.loads((run / "batch_summary.json").read_text())["replay"]
    assert block["mode"] == "lenient" and block["n_miss"] == 1 and block["misses"][0]["call"] == "fetch_peaks"
    assert not os.path.exists(state)                    # the state dir the run made is removed


def test_the_replay_marker_reaches_the_manifest_and_the_registry_row(tmp_path):
    from peaky.reporting import provenance as PV
    man = {"run_id": "r", "run_dir": "d", "created_utc": "t", "replay": {"role": "replay", "n_miss": 0},
           "input": {"batch_name": "b", "dataset": "x", "reagent": "NO3", "sample_ids": [], "ts_sha1": None},
           "code": {"package_version": "0", "git": {}}, "output": {"merged_ledger_sha1": None, "counts": {}}}
    idx = PV.append_registry(str(tmp_path / "index.jsonl"), man)
    assert json.loads(open(idx).read().splitlines()[-1])["replay"] == {"role": "replay", "n_miss": 0}


def test_a_lenient_fingerprint_miss_reads_as_no_document_and_its_reason_survives(server, tmp_path, monkeypatch):
    said = []
    _record_one(server, tmp_path, monkeypatch,
                lambda c: IO.fetch_axis_fingerprint(c, SIDS[0], log=said.append))
    assert any("404 Not Found" in m for m in said)
    again = []
    assert IO.fetch_axis_fingerprint(IO.connect(), SIDS[0], log=again.append) is None
    assert again == said                                          # the reason is said again on replay
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    RP._reset_process_state_for_tests()
    assert IO.fetch_axis_fingerprint(IO.connect(), SIDS[1], log=lambda m: None) is None   # not recorded


def test_an_attribute_the_recorded_run_never_read_is_a_miss(server, tmp_path, monkeypatch):
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    r = IO.connect()
    with pytest.raises(RP.ReplayMiss, match="never read"):
        getattr(r, "_verify_ssl", None)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    r = IO.connect()
    assert getattr(r, "an_attribute_nobody_read", None) is None   # lenient: the default, counted
    assert not hasattr(r, "another_one") and r.stats()["n_miss"] == 2


def test_a_recorded_sdk_error_keeps_no_address_and_comes_back_as_its_own_type(server, tmp_path, monkeypatch):
    from mascope_sdk.exceptions import MascopeAPIError, MascopeConnectionError
    bad = {SIDS[0]: MascopeAPIError("You do not have permission to perform this action.", 403,
                                    url="https://private-host.example/api/samples/x?access_token=abc"),
           SIDS[1]: MascopeConnectionError("HTTPSConnectionPool(host='private-host.example', port=443): "
                                           "Max retries exceeded with url: /api/samples/y?access_token=abc",
                                           url="https://private-host.example/api/samples/y")}

    def get(sample_id):
        raise bad[sample_id]
    monkeypatch.setattr(server.samples, "get", get)

    def rec(c):
        for sid in bad:
            with pytest.raises(Exception):
                c.samples.get(sid)
    root = _record_one(server, tmp_path, monkeypatch, rec)
    text = "".join(p.read_text() for p in (root / "calls" / "samples.get").glob("*.json"))
    assert "private-host" not in text and "abc" not in text
    r = IO.connect()
    with pytest.raises(MascopeAPIError) as e403:
        r.samples.get(SIDS[0])
    assert IO.is_api_403(e403.value)                              # final, as on the live run
    with pytest.raises(MascopeConnectionError) as econn:
        r.samples.get(SIDS[1])
    assert not IO.is_sample_error(econn.value)


def test_a_damaged_signature_or_attribute_file_is_a_damaged_record(server, tmp_path, monkeypatch):
    rec = _record_one(server, tmp_path, monkeypatch, lambda c: c.samples.get(SIDS[0]))
    sig = rec / "signatures" / "samples.get.json"
    sig.write_text(sig.read_text().replace('"sample_id"', '"sample"'))
    with pytest.raises(RP.ReplayCorrupt, match="content hash"):
        IO.connect().samples.get(SIDS[0])
    RP._reset_process_state_for_tests()
    (rec / "attrs" / "samples.json").write_text("{not json")
    with pytest.raises(RP.ReplayCorrupt, match="unreadable"):
        IO.connect().samples


def test_an_unknown_record_format_and_a_record_without_run_arguments_are_refused(server, tmp_path, monkeypatch):
    rec = _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    with pytest.raises(RP.ReplayMiss, match="input.run_args"):
        RP.replay_run(str(tmp_path), record_dir=str(rec), log=lambda *a: None)
    (rec / "RECORD.json").write_text(json.dumps({"format": "peaky-replay/999"}))
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayCorrupt, match="format"):
        IO.connect()


def test_an_auto_record_keeps_the_answer_that_replaced_a_transient_failure(server, tmp_path, monkeypatch):
    real = server.batches.list
    n = {"i": 0}

    def flaky(dataset=None):
        n["i"] += 1
        if n["i"] == 1:
            raise RuntimeError("[HTTP 503] Service temporarily unavailable")
        return real(dataset=dataset)
    monkeypatch.setattr(server.batches, "list", flaky)
    monkeypatch.setattr(IO.time, "sleep", lambda s: None)
    monkeypatch.setenv(RP.ENV_RECORD, RP.RECORD_AUTO)
    IO.resolve_batch(IO.connect(), BATCH, dataset=DATASET)        # fails once, then answers
    rec = RP.bind_run_dir(str(tmp_path / "run"), log=lambda *a: None)
    monkeypatch.delenv(RP.ENV_RECORD)
    RP._reset_process_state_for_tests()
    assert not list(Path(rec, "calls", "batches.list").glob("*.error.json"))
    monkeypatch.setenv(RP.ENV_REPLAY, rec)
    assert IO.resolve_batch(IO.connect(), BATCH, dataset=DATASET).id == BATCH_ID


def test_a_lenient_miss_is_not_read_as_a_transient_server_error(server, tmp_path, monkeypatch):
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    slept = []
    monkeypatch.setattr(IO.time, "sleep", slept.append)
    r = IO.connect()
    with pytest.raises(RP.ReplayMissError):
        IO._all_batches(r, "HR-CIMS 100-500 403")                 # status-like digits in the arguments
    assert r.stats()["n_miss"] == 1 and slept == []


def test_a_merge_only_result_is_keyed_by_the_calls_arguments(tmp_path, monkeypatch):
    from peaky.assignment.passes import PassConfig
    assert "search_windows" in RP.RESULT_KEYS
    calls = []

    @RP.recorded_result("probe.run")
    def run(sample_id, context="ambient-air", *, cfg=None, log=None, ts_peaks=None):
        calls.append(sample_id)
        return {"ledger": pd.DataFrame({"x": [1]}), "stats": {"ctx": context}, "search_windows": [(1, 2)]}
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    run("S1", "clean-chamber", cfg=PassConfig(ppm=1.0), log=print, ts_peaks=pd.DataFrame({"a": [1]}))
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
    RP._reset_process_state_for_tests()
    # the same content in another frame object (a worker's parquet re-read): served
    got = run("S1", "clean-chamber", cfg=PassConfig(ppm=1.0), log=None, ts_peaks=pd.DataFrame({"a": [1]}))
    assert calls == ["S1"] and got["stats"] == {"ctx": "clean-chamber"} and got["search_windows"] == [(1, 2)]
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S1", "clean-chamber", cfg=PassConfig(ppm=1.0), ts_peaks=pd.DataFrame({"a": [2]}))   # another table
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S1", "clean-chamber", cfg=PassConfig(ppm=2.0))       # another cfg: a miss, not the old result
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss):
        run("S1", "ambient-air", cfg=PassConfig(ppm=1.0))         # another context


def test_a_replay_may_not_touch_the_global_disk_cache(server, tmp_path, monkeypatch):
    cache = tmp_path / "global-cache"
    (cache / "S1").mkdir(parents=True)
    pd.DataFrame({"a": [1]}).to_parquet(cache / "S1" / "slice.parquet")
    monkeypatch.setattr(IO, "CACHE_ROOT", cache)
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    r = IO.connect()                                              # the guard goes up with the replay
    with pytest.raises(RP.ReplayCacheAccess):
        pd.read_parquet(cache / "S1" / "slice.parquet")
    with pytest.raises(RP.ReplayCacheAccess):
        pd.DataFrame({"a": [2]}).to_parquet(cache / "S1" / "new.parquet")
    with pytest.raises(RP.ReplayCacheAccess):
        os.listdir(cache / "S1")
    with pytest.raises(RP.ReplayCacheAccess):
        os.remove(cache / "S1" / "slice.parquet")
    assert len(IO.fetch_peaks(r, SIDS[0])) > 1                    # recorded answers are still served
    RP._reset_process_state_for_tests()                                                    # lifted with the replay
    assert pd.read_parquet(cache / "S1" / "slice.parquet")["a"].tolist() == [1]


def test_an_env_route_replay_of_peaky_batch_runs_offline_and_reports(recorded_batch, tmp_path):
    import shutil
    orig = tmp_path / "copy"
    shutil.copytree(recorded_batch.run_dir, orig)
    one = sorted((orig / "replay" / "calls" / "samples.get_spectrum").glob("*.meta.json"))[0]
    (one.parent / json.loads(one.read_text())["file"]).unlink()
    one.unlink()                                                  # one profile window gone
    out = tmp_path / "out"
    # the recording's own steering switches (the test session's no-universe dir); no --list-roles: the record,
    # made before the CLI's names-only default, recorded none and none is applied
    env = _offline_env(out, PEAKY_REPLAY_DIR=str(orig / "replay"), PEAKY_REPLAY_LENIENT="1",
                       MASCOPE_ENV=str(tmp_path / "absent.env"), PEAKY_UNIVERSE_DIR=os.environ["PEAKY_UNIVERSE_DIR"])
    p = subprocess.run([sys.executable, "-m", "peaky", "batch", "--batch", BATCH, "--dataset", DATASET,
                        "--reagent", "NO3", "--jobs", "1", "--no-report", "--no-residual", "--no-progress",
                        "--out-dir", str(out)], capture_output=True, text=True, env=env, cwd=str(out),
                       timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "MISS (lenient) samples.get_spectrum" in p.stderr
    new = _new_run(out)
    block = json.loads((new / "batch_summary.json").read_text())["replay"]
    # the CLI call is not the recorded one (the recording handed run_batch a cfg off the defaults):
    # this route compares the call's arguments with the record's, and says so
    assert block["mode"] == "lenient" and block["n_miss"] == 2 and block["source_run"] is None
    assert [m["call"] for m in block["misses"]].count("run arguments") == 1
    assert "cfg" in next(m["args"] for m in block["misses"] if m["call"] == "run arguments")
    assert json.loads((new / "run_manifest.json").read_text())["replay"]["n_miss"] == 2
    assert json.loads((out / "index.jsonl").read_text().splitlines()[-1])["replay"]["role"] == "replay"
    assert not list((out / "tmp").glob("peaky-replay-state-*"))


def test_an_env_route_replay_takes_the_records_list_roles_not_the_cli_default(recorded_batch, monkeypatch):
    """`PEAKY_REPLAY_DIR=<record> peaky batch ...` without --list-roles: the record's own $PEAKY_LIST_ROLES applies
    (a record made before the names-only default holds none, so none is set and the environment matches); an
    explicit --list-roles still applies and is compared."""
    from peaky import cli
    from peaky.assignment import reflists as RL
    rec = recorded_batch.run_dir / "replay"
    assert RL.LIST_ROLES_ENV not in RP.recorded_steering(str(rec))        # made before the default
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RL.LIST_ROLES_ENV, "on")                           # a stale inherited switch
    cli._apply_universe_flags(cli.build_parser().parse_args(["batch", "--batch", BATCH]))
    assert RL.LIST_ROLES_ENV not in os.environ
    assert not [d for d in RP.environment_differences(RP.Store(rec)) if RL.LIST_ROLES_ENV in d]
    cli._apply_universe_flags(cli.build_parser().parse_args(["batch", "--batch", BATCH, "--list-roles", "off"]))
    assert os.environ[RL.LIST_ROLES_ENV] == "off"
    assert [d for d in RP.environment_differences(RP.Store(rec)) if RL.LIST_ROLES_ENV in d]
    # a record made under the default holds its preset: that is applied
    monkeypatch.setattr(RP, "recorded_steering", lambda d: {RL.LIST_ROLES_ENV: "off"})
    monkeypatch.delenv(RL.LIST_ROLES_ENV)
    cli._apply_universe_flags(cli.build_parser().parse_args(["batch", "--batch", BATCH]))
    assert os.environ[RL.LIST_ROLES_ENV] == "off"


def test_a_format_1_record_is_served_merge_only_by_sample_id(tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    st = RP.Store(rec)
    st.put("assign.run", {"key": "S1"}, value={"ledger": pd.DataFrame({"x": [1]}), "stats": {}}, compress=True)
    _stamp_format(rec, "peaky-replay/1")

    @RP.recorded_result("assign.run")
    def run(sample_id, **kw):
        raise AssertionError("not served")
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
    monkeypatch.setenv(RP.ENV_LENIENT, "1")                  # strict refuses an older record
    assert run("S1", cfg=None)["ledger"]["x"].tolist() == [1]


# --------------------------------------------------------------------------- #
# a third set of cases
# --------------------------------------------------------------------------- #
def test_the_merge_only_key_holds_no_path(tmp_path):
    import dataclasses as dc
    from peaky.assignment import reflists as RF
    from peaky.assignment.passes import PassConfig
    lists = list(RF.load_catalog().values())[:3]
    moved = [dc.replace(L, directory="/elsewhere/peaky/data/peaklists") for L in lists]
    a = RP._call_digest("S1", (), {"reflists_active": lists, "cfg": PassConfig(), "context": "ambient-air"})
    b = RP._call_digest("S1", (), {"reflists_active": moved, "cfg": PassConfig(), "context": "ambient-air"})
    assert a == b                                                 # another checkout: the same key
    changed = [dc.replace(lists[0], data_version="other")] + lists[1:]
    assert RP._call_digest("S1", (), {"reflists_active": changed, "cfg": PassConfig(),
                                      "context": "ambient-air"}) != a     # another list: another key
    assert RP._call_digest("S1", (), {"checkpoint_dir": "/home/a/x"}) == \
        RP._call_digest("S1", (), {"checkpoint_dir": "/srv/b"})


def test_the_merge_only_key_sees_the_tables_and_the_batch_state_the_result_depends_on(tmp_path, monkeypatch):
    from peaky.assignment.passes import PassConfig
    calls = []

    @RP.recorded_result("probe.run")
    def run(sample_id, context="ambient-air", *, cfg=None, occurrence=None):
        calls.append(sample_id)
        return {"ledger": pd.DataFrame({"x": [1]}), "stats": {}}
    occ = pd.DataFrame({"occurrence": [0.9, 0.8, 0.1], "ids": [["a"], ["b"], ["c"]]})
    occ.attrs = {"n_samples": 4}
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    monkeypatch.setitem(IO._AXIS, "S1", "axis-model-A")
    run("S1", cfg=PassConfig(), occurrence=occ)
    monkeypatch.delenv(RP.ENV_RECORD)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
    import io as _io
    buf = _io.BytesIO()
    occ.to_parquet(buf)
    again = pd.read_parquet(_io.BytesIO(buf.getvalue()))         # a worker's parquet re-read of it
    run("S1", cfg=PassConfig(), occurrence=again)
    assert calls == ["S1"]                                        # served: the same content
    for change in ({"occurrence": pd.DataFrame({"occurrence": [0.2]})},):
        with pytest.raises(RP.ReplayMiss, match="call changed"):
            run("S1", cfg=PassConfig(), **change)                 # another table: a miss
        RP._reset_process_state_for_tests()
    monkeypatch.setitem(IO._AXIS, "S1", "axis-model-B")
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S1", cfg=PassConfig(), occurrence=occ)               # another batch axis model: a miss


def test_an_older_records_merge_only_fallback_is_said_in_the_summary_and_the_marker(tmp_path, monkeypatch):
    for fmt, key in (("peaky-replay/1", {"key": "S1"}), ("peaky-replay/2", {"key": "S1", "args": "old-digest"})):
        RP._reset_process_state_for_tests()
        rec = tmp_path / fmt.replace("/", "_")
        RP.Store(rec).put("assign.run", key, value={"ledger": pd.DataFrame({"x": [1]}), "stats": {}},
                          compress=True)
        _stamp_format(rec, fmt)

        @RP.recorded_result("assign.run")
        def run(sample_id, **kw):
            raise AssertionError("not served")
        monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
        monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
        monkeypatch.setenv(RP.ENV_LENIENT, "1")              # an older record: strict refuses it
        run_dir = tmp_path / ("run-" + fmt[-1])
        run_dir.mkdir()
        (run_dir / "batch_summary.json").write_text("{}")
        RP.bind_run_dir(str(run_dir), log=lambda *a: None)
        assert run("S1", context="clean-chamber")["ledger"]["x"].tolist() == [1]
        marker = RP.finish_run(str(run_dir), log=lambda *a: None)
        block = json.loads((run_dir / "batch_summary.json").read_text())["replay"]
        assert any("arguments unchecked" in n for n in block["notes"]), block["notes"]
        assert any("arguments unchecked" in n for n in marker["notes"])
    # a format-2 run's record (arguments, environment, lists; no input files then) binds and replays
    RP._reset_process_state_for_tests()
    rec = tmp_path / "f2run"
    st = RP.Store(rec)
    st.put("input.run_args", {}, value={"fn": "x", "kwargs": {}})
    st.put("input.env", {}, value={"steering": {}, "lists_dir_env": None})
    st.put("input.lists", {}, value={"existed": False, "files": {}, "bytes": 0, "copied": False})
    _stamp_format(rec, "peaky-replay/2")
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    run_dir = tmp_path / "run-f2run"
    run_dir.mkdir()
    assert RP.bind_run_dir(str(run_dir), log=lambda *a: None) == str(rec)
    monkeypatch.delenv("PEAKY_LISTS_DIR")
    # a format-2 record holding two results of one file cannot be served by sample id
    RP._reset_process_state_for_tests()
    rec = tmp_path / "two"
    st = RP.Store(rec)
    for d in ("a", "b"):
        st.put("assign.run", {"key": "S1", "args": d}, value={"ledger": pd.DataFrame({"x": [1]})}, compress=True)
    _stamp_format(rec, "peaky-replay/2")
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    with pytest.raises((RP.ReplayMiss, RP.ReplayMissError)) as e:
        run("S1")
    assert "2 recorded results" in e.value.detail


def test_a_runs_record_without_its_environment_is_damaged(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    assert json.loads((rec / "RECORD.json").read_text())["run"] is True
    shutil.rmtree(rec / "calls" / "input.env")
    with pytest.raises(RP.ReplayCorrupt, match="without its recorded"):
        IO.connect()
    with pytest.raises(RP.ReplayCorrupt):
        RP._apply_environment(RP.Store(rec), str(tmp_path / "state"), [])
    # a format-2 run's record (it holds the run's arguments) likewise
    RP._reset_process_state_for_tests()
    RP.Store(rec).put("input.run_args", {}, value={"fn": "x", "kwargs": {}})
    _stamp_format(rec, "peaky-replay/2")
    with pytest.raises(RP.ReplayCorrupt):
        IO.connect()


def test_everything_written_into_a_record_is_scrubbed(server, tmp_path, monkeypatch):
    import requests
    monkeypatch.setenv("MASCOPE_URL", "https://private-host.example")
    try:
        requests.Request("GET", "https://private-host.example/api",
                         headers={"Authorization": "Bearer eyJFAKE.TOKEN.SIG\n"}).prepare()
    except requests.exceptions.InvalidHeader as e:
        header_err = e
    errs = {SIDS[0]: header_err,
            SIDS[1]: RuntimeError("login redirect failed: next=https%3A%2F%2Fprivate-host.example%2Fapi"),
            SIDS[2]: RuntimeError('upstream answered {"access_token": "SECRET-JSON-TOKEN"}'),
            SIDS[3]: RuntimeError("Invalid URL 'backend.internal.example/api/samples': No scheme supplied")}

    def get(sample_id):
        raise errs[sample_id]
    monkeypatch.setattr(server.samples, "get", get)

    def gaf(sample_id):
        raise RuntimeError("refused: access_token=SECRET-IN-LOG at backend.internal.example:8443")
    monkeypatch.setattr(server.samples, "get_axis_fingerprint", gaf)

    def rec(c):
        for sid in errs:
            with pytest.raises(Exception):
                c.samples.get(sid)
        IO.fetch_axis_fingerprint(c, SIDS[0], log=lambda m: None)
    monkeypatch.setenv("PEAKY_SERVICE_TOKEN", "tok-SECRET-123")
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    root = _bind_record(monkeypatch, tmp_path, server, rec)
    blob = "".join(p.read_text(errors="ignore") for p in root.rglob("*.json"))
    for leak in ("eyJFAKE.TOKEN.SIG", "private-host.example", "SECRET-JSON-TOKEN", "backend.internal.example",
                 "SECRET-IN-LOG", "tok-SECRET-123"):
        assert leak not in blob, leak
    assert "Bearer <redacted>" in blob and "peaks.v2.parquet" == RP.scrub("peaks.v2.parquet")


def test_a_file_the_run_reads_by_path_is_hashed_and_a_change_misses(server, tmp_path, monkeypatch):
    cal = tmp_path / "cal.json"
    cal.write_text('{"sigma": 0.3}')
    other = tmp_path / "other-run"
    other.mkdir()
    (other / "merged_ledger.csv").write_text("mz\n1\n")
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    RP._PENDING["args"] = {"fn": "x", "kwargs": {"tier_calibration": str(cal), "corroborate": [str(other)]}}
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    files = RP.Store(rec).get("input.files", {})[2]
    assert set(files) == {"tier_calibration", "corroborate"} and len(files["tier_calibration"][0]) == 64
    run = tmp_path / "replayed"
    run.mkdir()
    RP._PENDING["args"] = {"fn": "x", "kwargs": {"tier_calibration": str(cal), "corroborate": [str(other)]}}
    RP.bind_run_dir(str(run), log=lambda *a: None)                 # unchanged: no miss
    RP._reset_process_state_for_tests()
    cal.write_text('{"sigma": 0.9}')
    RP._PENDING["args"] = {"fn": "x", "kwargs": {"tier_calibration": str(cal), "corroborate": [str(other)]}}
    with pytest.raises(RP.ReplayMiss, match="tier_calibration"):
        RP.bind_run_dir(str(run), log=lambda *a: None)


def test_the_cache_guard_sees_through_links_and_guards_a_child_from_its_first_import(tmp_path, monkeypatch):
    import sqlite3
    cache = tmp_path / "global-cache"
    (cache / "S1").mkdir(parents=True)
    (cache / "S1" / "doc.json").write_text("{}")
    link = tmp_path / "alias"
    os.symlink(cache, link)
    monkeypatch.setattr(IO, "CACHE_ROOT", cache)
    RP.guard_cache()
    with pytest.raises(RP.ReplayCacheAccess):
        open(link / "S1" / "doc.json")                            # through the alias
    with pytest.raises(RP.ReplayCacheAccess):
        sqlite3.connect(str(link / "S1" / "x.db"))
    RP._reset_process_state_for_tests()
    # a Python child that inherits $PEAKY_REPLAY_DIR is guarded from its first import of the module
    home = tmp_path / "home"
    (home / ".mascope-assign-cache" / "S1").mkdir(parents=True)
    (home / ".mascope-assign-cache" / "S1" / "peaks.v2.parquet").write_text("x")
    env = {**os.environ, "HOME": str(home), "PEAKY_REPLAY_DIR": str(tmp_path / "rec"), "PYTHONPATH": str(ROOT)}
    p = subprocess.run([sys.executable, "-c", "import peaky.io.replay, os; "
                        "open(os.path.expanduser('~/.mascope-assign-cache/S1/peaks.v2.parquet'))"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode != 0 and "ReplayCacheAccess" in p.stderr


def test_an_aborted_env_route_replay_marks_its_folder_and_removes_its_state(server, tmp_path, monkeypatch):
    _record_one(server, tmp_path, monkeypatch, lambda c: IO.fetch_peaks(c, SIDS[0]))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    run = tmp_path / "run"
    run.mkdir()
    RP.bind_run_dir(str(run), log=lambda *a: None)
    state = os.environ[RP.ENV_STATE]
    assert os.path.isdir(state)
    RP._abort_cleanup(str(run))                                    # what runs at exit when the run died
    assert (run / RP.STOPPED_MARKER).is_file() and not os.path.exists(state)


def test_merge_only_replays_from_another_checkout(recorded_batch, tmp_path):
    """A record made in one checkout replays merge-only from another with the same code: the
    result keys hold no path (the bundled reference lists are read from the other checkout)."""
    other = tmp_path / "checkout-b"
    shutil.copytree(ROOT / "peaky", other / "peaky", ignore=shutil.ignore_patterns("__pycache__"))
    out = tmp_path / "out"
    env = _offline_env(out)
    env["PYTHONPATH"] = str(other)
    where = subprocess.run([sys.executable, "-c", "import peaky.assignment.reflists as R; print(R._DIR)"],
                           capture_output=True, text=True, env=env, cwd=str(out)).stdout.strip()
    assert where.startswith(str(other))                            # the replay reads the other checkout
    p = subprocess.run([sys.executable, "-m", "peaky", "replay", str(recorded_batch.run_dir), "--out-dir",
                        str(out), "--merge-only"], capture_output=True, text=True, env=env, cwd=str(out),
                       timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    new = _new_run(out)
    assert _sha(new / "merged_ledger.csv") == _sha(recorded_batch.run_dir / "merged_ledger.csv")
    assert json.loads((new / "batch_summary.json").read_text())["replay"]["n_miss"] == 0


@pytest.fixture(scope="module")
def recorded_with_a_user_list(tmp_path_factory):
    from peaky.assignment import reflists as RL
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("ulrec")
    try:
        for k in (RP.ENV_REPLAY, RP.ENV_RECORD, RP.ENV_LENIENT, RP.ENV_STATE):
            mp.delenv(k, raising=False)
        mp.setattr(IO, "_find_env", lambda explicit=None: str(tmp / "no.env"))
        mp.setenv("MASCOPE_URL", "https://x.test")
        mp.setenv("MASCOPE_ACCESS_TOKEN", "not-a-real-token")
        mp.setitem(IO.fetch_peaks.__kwdefaults__, "cache_root", tmp / "cache")
        mp.setitem(IO.fetch_axis_fingerprint.__wrapped__.__kwdefaults__, "cache_root", tmp / "cache")
        lists = tmp / "user-lists"
        lists.mkdir()
        src = json.load(open(os.path.join(RL._DIR, "contaminants_keller2008.json")))
        src["id"] = "my_contaminants"
        (lists / "my_contaminants.json").write_text(json.dumps(src))
        mp.setenv("PEAKY_LISTS_DIR", str(lists))
        # a user-imported list is declared in a --universe-roles file (docs/LISTS.md), set as the CLI sets it:
        # the variable (recorded, applied by the replay) and the process's universe roles
        from peaky.assignment.levels import universe as UV
        from peaky.lists.universe import schema as SCH
        roles = tmp / "my-roles.toml"
        roles.write_text('[source.my_contaminants]\nrole = "none"\nassign = "may"\n'
                         'inputs = [{ snapshot = "my_contaminants" }]\n')
        mp.setenv(UV.ENV_ROLES, str(roles))
        mp.setitem(UV.CONFIG, "roles", SCH.load(str(roles)))
        RL.clear_catalog_cache()
        srv = FakeServer()
        import mascope_sdk
        mp.setattr(mascope_sdk, "MascopeClient", lambda **kw: srv)
        RP._reset_process_state_for_tests()
        return _record_batch(tmp / "runs", mp)
    finally:
        mp.undo()
        RP._reset_process_state_for_tests()
        RL.clear_catalog_cache()


def test_a_run_with_a_user_list_replays_merge_only_from_the_records_copy(recorded_with_a_user_list, tmp_path):
    orig = recorded_with_a_user_list
    assert "my_contaminants" in [x["id"] for x in json.loads((orig / "batch_summary.json").read_text())["lists"]]
    assert (orig / "replay" / RP.LISTS_SUBDIR / "my_contaminants.json").is_file()
    p = _replay_cli(orig, tmp_path / "merge", "--merge-only")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    new = _new_run(tmp_path / "merge")
    block = json.loads((new / "batch_summary.json").read_text())["replay"]
    assert block["n_miss"] == 0 and block["lists_match"] is True
    assert _sha(new / "merged_ledger.csv") == _sha(orig / "merged_ledger.csv")


def test_a_lenient_merge_only_replay_that_aborts_marks_its_folder(recorded_batch, tmp_path):
    orig = tmp_path / "copy"
    shutil.copytree(recorded_batch.run_dir, orig)
    one = sorted((orig / "replay" / "calls" / "assign.run").glob("*.meta.json"))[0]
    (one.parent / json.loads(one.read_text())["file"]).unlink()
    one.unlink()
    out = tmp_path / "out"
    p = _replay_cli(orig, out, "--merge-only", "--lenient")
    assert p.returncode != 0
    partial = [d for d in out.iterdir() if d.is_dir() and d.name.startswith("Test-batch")]
    assert len(partial) == 1 and (partial[0] / RP.STOPPED_MARKER).is_file()
    assert not list((out / "tmp").glob("peaky-replay-state-*"))


# --------------------------------------------------------------------------- #
# a fourth set of cases
# --------------------------------------------------------------------------- #
def test_a_frame_changed_in_place_gets_a_new_digest():
    df = pd.DataFrame({"occurrence": [0.9, 0.8, 0.1]})
    d1 = RP.frame_digest(df)
    df.loc[0, "occurrence"] = 0.0
    assert RP.frame_digest(df) != d1
    assert RP.frame_digest(df) == RP.frame_digest(df.copy())


def test_merge_only_does_not_serve_a_stale_result_for_a_table_changed_in_place(tmp_path, monkeypatch):
    calls = []

    @RP.recorded_result("probe.run")
    def run(sample_id, *, occurrence=None):
        calls.append(sample_id)
        return {"ledger": pd.DataFrame({"n": [int((occurrence["occurrence"] >= 0.5).sum())]}), "stats": {}}
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    occ = pd.DataFrame({"occurrence": [0.9, 0.8, 0.1]})
    run("S1", occurrence=occ)
    run("S2", occurrence=occ)                     # the batch hands every file the same object
    monkeypatch.delenv(RP.ENV_RECORD)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
    occ = pd.DataFrame({"occurrence": [0.9, 0.8, 0.1]})
    run("S1", occurrence=occ)
    occ["occurrence"] = [0.1, 0.1, 0.1]           # the same object, another table
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S2", occurrence=occ)
    occ.loc[0, "occurrence"] = 0.9                # an in-place cell edit too
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S2", occurrence=occ)
    assert calls == ["S1", "S2"]


def test_the_merge_only_key_holds_the_whole_reference_list():
    import dataclasses as dc
    from peaky.assignment import reflists as RF
    from peaky.assignment.passes import PassConfig
    L = list(RF.load_catalog().values())[0]
    base = RP._call_digest("S1", (), {"reflists_active": [L], "cfg": PassConfig()})
    for f, v in (("polarity", "positive" if L.polarity != "positive" else "negative"),
                 ("family_scope", "family" if L.family_scope != "family" else "compound"),
                 ("always_active", not L.always_active), ("applies_to_contexts", ("nothing",)),
                 ("radicals", frozenset({"C2H5"})), ("conditions_of", {"X": ("y",)}),
                 ("formulas", frozenset({"CH4"})), ("meta_of", {"CH4": {"name": "methane"}})):
        changed = RP._call_digest("S1", (), {"reflists_active": [dc.replace(L, **{f: v})], "cfg": PassConfig()})
        assert changed != base, f
    moved = dc.replace(L, directory="/x/y", source_file="/x/y/a.json")
    assert RP._call_digest("S1", (), {"reflists_active": [moved], "cfg": PassConfig()}) == base


def test_the_lists_record_and_lists_match_compare_the_whole_list(tmp_path, monkeypatch):
    import dataclasses as dc
    from peaky.assignment import reflists as RF
    L = list(RF.load_catalog().values())[0]
    a = RF.lists_record([L])[0]
    b = RF.lists_record([dc.replace(L, polarity="other")])[0]
    assert (a["id"], a["version"], a["sha256"]) == (b["id"], b["version"], b["sha256"])
    assert a["content_sha256"] != b["content_sha256"]
    moved = RF.lists_record([dc.replace(L, directory="/x", source_file="/x/a.json")])[0]
    assert moved["content_sha256"] == a["content_sha256"]
    rec = tmp_path / "rec"
    RP.Store(rec)._header()
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    (run / "batch_summary.json").write_text(json.dumps({"lists": [b]}))
    RP._SESSION.update(source_run="src", source_lists=[a])
    assert RP.finish_run(str(run), log=lambda *a: None)["lists_match"] is False
    # a source run whose record of its lists holds no full content hash cannot be checked: not a match, said
    (run / "batch_summary.json").write_text(json.dumps({"lists": [a]}))
    RP._SESSION.update(source_run="src", source_lists=[{k: v for k, v in a.items() if k != "content_sha256"}])
    RP.finish_run(str(run), log=lambda *a: None)
    block = json.loads((run / "batch_summary.json").read_text())["replay"]
    assert block["lists_match"] is False and any("content hash" in n for n in block["notes"])
    (run / "batch_summary.json").write_text(json.dumps({"lists": [a]}))
    RP._SESSION.update(source_run="src", source_lists=[a])
    assert "lists_match" not in RP.finish_run(str(run), log=lambda *a: None)


def _dtype_frames() -> dict:
    """Frames of every column type a batch hands assign.run (each goes through a parquet round trip)."""
    t = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:10", None])
    return {
        "int64": pd.DataFrame({"a": np.array([1, 2, 2 ** 62 + 1], dtype="int64")}),
        "int32": pd.DataFrame({"a": np.array([1, -2, 3], dtype="int32")}),
        "uint8": pd.DataFrame({"a": np.array([1, 2, 255], dtype="uint8")}),
        "float64": pd.DataFrame({"a": [1.5, np.nan, -0.0]}),
        "float32": pd.DataFrame({"a": np.array([1.5, np.nan, 3.0], dtype="float32")}),
        "bool": pd.DataFrame({"a": [True, False, True]}),
        "Int64": pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")}),
        "boolean": pd.DataFrame({"a": pd.array([True, None, False], dtype="boolean")}),
        "naive time": pd.DataFrame({"t": t}),
        "utc time": pd.DataFrame({"t": t.tz_localize("UTC")}),
        "category": pd.DataFrame({"c": pd.Categorical(["a", "b", "a"], categories=["b", "a"], ordered=True)}),
        "strings": pd.DataFrame({"s": ["x", None, "z"]}),
        "string dtype": pd.DataFrame({"s": pd.array(["x", None, "z"], dtype="string")}),
        "lists": pd.DataFrame({"l": [[1.0, 2.0], [3.0], []]}),
        "str lists": pd.DataFrame({"l": [["a"], ["b", "c"], []]}),
        "filtered index": pd.DataFrame({"a": [1.0, 2.0, 3.0]}).iloc[[2, 0]],
        "named index": pd.DataFrame({"a": [1.0, 2.0]}, index=pd.Index([5, 9], name="row")),
        "attrs": pd.DataFrame({"a": [1.0]}).pipe(lambda d: d.attrs.update(n_samples=4) or d),
        "Float64": pd.DataFrame({"a": pd.array([1.5, None, 3.0], dtype="Float64")}),
        "int64[pyarrow]": pd.DataFrame({"a": pd.array([1, None, 3], dtype="int64[pyarrow]")}),
        "dicts": pd.DataFrame({"d": [{"k": 1}, {"j": 2.5}, None]}),
        "json attrs": pd.DataFrame({"a": [1.0]}).pipe(
            lambda d: d.attrs.update(t=(1, 2), m={1: "x"}, f=np.float64(1.5)) or d),
        "object ints with None": pd.DataFrame({"a": pd.Series([1, None, 3], dtype=object)}),
        "series": _series(),
    }


@pytest.mark.parametrize("name", sorted(_dtype_frames()))
def test_a_frame_digest_survives_the_parquet_round_trip_a_worker_reads(name):
    import io as _io
    df = _dtype_frames()[name]
    buf = _io.BytesIO()
    df.to_parquet(buf)
    again = pd.read_parquet(_io.BytesIO(buf.getvalue()))
    assert RP.frame_digest(again) == RP.frame_digest(df)


def test_a_frame_digest_tells_apart_what_parquet_keeps_apart():
    d = RP.frame_digest
    big = 1_700_000_000_000_000_001
    assert d(pd.DataFrame({"a": [1, 2]})) != d(pd.DataFrame({"a": [1.0, 2.0]}))
    assert d(pd.DataFrame({"a": [True, False]})) != d(pd.DataFrame({"a": [1.0, 0.0]}))
    assert d(pd.DataFrame({"a": [1.0, 2.0]}, index=[0, 1])) != d(pd.DataFrame({"a": [1.0, 2.0]}, index=[7, 9]))
    assert d(pd.DataFrame({"t": np.array([big], dtype="int64")})) != \
        d(pd.DataFrame({"t": np.array([big + 100], dtype="int64")}))
    assert d(pd.DataFrame({1: [1.0]})) != d(pd.DataFrame({"1": [1.0]}))
    naive = pd.to_datetime(["2026-01-01 00:00"])
    assert d(pd.DataFrame({"t": naive})) != d(pd.DataFrame({"t": naive.tz_localize("UTC")}))
    assert d(pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True)})) != \
        d(pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["b", "a"], ordered=True)}))
    assert d(pd.DataFrame({"s": pd.Series(["1", "x"], dtype=object)})) != \
        d(pd.DataFrame({"s": pd.Series([1, "x"], dtype=object)}))
    with_attrs = pd.DataFrame({"a": [1.0, 2.0]})
    with_attrs.attrs["x"] = 1
    assert d(pd.DataFrame({"a": [1.0, 2.0]})) != d(with_attrs)
    assert d(pd.Series([1.0], name="a")) != d(pd.Series([1.0], name="b"))
    assert d(np.array([1, 2])) != d(np.array([1.0, 2.0]))
    # None and NaN in a column of strings: parquet stores both as null and reads both back as None, so
    # a worker cannot tell them apart and the digest must not either
    import io as _io
    nan_col, none_col = pd.DataFrame({"s": ["x", float("nan")]}), pd.DataFrame({"s": ["x", None]})
    back = []
    for f in (nan_col, none_col):
        buf = _io.BytesIO()
        f.to_parquet(buf)
        back.append(pd.read_parquet(_io.BytesIO(buf.getvalue())))
    pd.testing.assert_frame_equal(back[0], back[1])
    assert d(nan_col) == d(none_col)


def _parquet_round_trip(df: pd.DataFrame) -> pd.DataFrame:
    import io as _io
    buf = _io.BytesIO()
    df.to_parquet(buf)
    return pd.read_parquet(_io.BytesIO(buf.getvalue()))


def test_a_frame_digest_tells_apart_the_nullable_dtypes_parquet_keeps():
    d = RP.frame_digest
    pairs = {"Int64": (pd.array([1, 2], dtype="Int64"), np.array([1, 2])),
             "Float64": (pd.array([1.5, 2.0], dtype="Float64"), np.array([1.5, 2.0])),
             "boolean": (pd.array([True, False], dtype="boolean"), np.array([True, False])),
             "string": (pd.array(["a", "b"], dtype="string"), pd.array(["a", "b"], dtype="str"))}
    for name, (a, b) in pairs.items():
        fa, fb = pd.DataFrame({"a": a}), pd.DataFrame({"a": b})
        ra, rb = _parquet_round_trip(fa), _parquet_round_trip(fb)
        assert ra["a"].dtype != rb["a"].dtype, name             # parquet keeps them apart ...
        assert d(fa) != d(fb), name                             # ... so the digest does
        assert d(ra) == d(fa) and d(rb) == d(fb), name          # and each survives the round trip
    # string[python] and string[pyarrow] read back as one dtype: one digest
    assert d(pd.DataFrame({"a": pd.array(["a"], dtype="string[python]")})) == \
        d(pd.DataFrame({"a": pd.array(["a"], dtype="string[pyarrow]")}))


def test_a_frame_digest_reads_attrs_as_parquet_keeps_them():
    d = RP.frame_digest

    def with_attrs(**attrs):
        f = pd.DataFrame({"a": [1.0]})
        f.attrs.update(attrs)
        return f
    assert d(with_attrs(n=2)) != d(with_attrs(n=2.0))           # JSON keeps 2 and 2.0 apart
    assert d(with_attrs(z=-0.0)) != d(with_attrs(z=0))
    assert d(with_attrs(t=pd.DataFrame({"p": [1.0, 2.0]}))) != d(with_attrs(t=pd.DataFrame({"q": [1.0, 2.0]})))
    js = with_attrs(t=(1, 2), m={1: "x"}, f=np.float64(1.5), s="v")
    assert d(_parquet_round_trip(js)) == d(js)                  # tuples / int keys come back as JSON has them


def test_a_frame_digest_sees_a_categorys_values_not_only_its_codes():
    d = RP.frame_digest
    a = pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["a", "b"])})
    b = pd.DataFrame({"c": pd.Categorical(["a", "c"], categories=["a", "c"])})
    assert (a["c"].cat.codes == b["c"].cat.codes).all() and d(a) != d(b)


def test_a_merge_only_key_keeps_number_and_key_types():
    k = RP._call_digest
    assert k("S", (), {"adducts": {1: "a"}}) != k("S", (), {"adducts": {"1": "a"}})
    assert k("S", (), {"label_max": 2}) != k("S", (), {"label_max": 2.0})
    assert k("S", (), {"x": -0.0}) != k("S", (), {"x": 0.0})
    assert k("S", (), {"x": True}) != k("S", (), {"x": 1})
    assert k("S", (), {"x": np.float64(2.5)}) == k("S", (), {"x": 2.5})

    def f1(x):
        return x + 1

    def f2(x):
        return x + 2
    assert k("S", (), {"fn": f1}) != k("S", (), {"fn": f2})
    import dataclasses as dc

    @dc.dataclass
    class Opt:
        path: str
    assert k("S", (), {"scoring": Opt("a")}) != k("S", (), {"scoring": Opt("b")})   # only a list's path is left out


_SCRUB_CASES = {
    "kwarg_repr": "Client(token='abc123SECRET')",
    "kwarg_unquoted": "login(password=abc123SECRET)",
    "header_x_api_key": "X-Api-Key: abc123SECRET",
    "cookie_header": "Cookie: sid=abc123SECRET",
    "yaml_item": "token: abc123SECRET",
    "ipv4_host": "connect to 203.0.113.40:8443 failed",
    "single_label_host": "HTTPConnectionPool(host=mascope-server, port=8000)",
    "userinfo_noscheme": "user:abc123SECRET@db.internal",
    "jwt": "bad jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc123SECRET",
    "encoded_query": "next%3Faccess_token%3Dabc123SECRET",
    "basic_quoted": "Authorization: 'Bearer abc123SECRET'",
    "json_dashed_key": '{"access-token": "abc123SECRET"}',
    "x_access_token": '{"x_access_token": "abc123SECRET"}',
}


@pytest.mark.parametrize("name", sorted(_SCRUB_CASES))
def test_the_scrub_removes_every_credential_and_address_form(name):
    out = RP.scrub(_SCRUB_CASES[name])
    for leak in ("abc123SECRET", "203.0.113.40", "mascope-server", "db.internal"):
        assert leak not in out, out


#: forms the scrub missed before: (text, what must not survive)
_SCRUB_MORE = {
    "token_spaced_eq": ("token = abc123SECRET", "abc123SECRET"),
    "token_spaced_colon": ("token : abc123SECRET", "abc123SECRET"),
    "token_tabs": ("token\t=\tabc123SECRET", "abc123SECRET"),
    "bearer_eq": ("bearer = abc123SECRET", "abc123SECRET"),
    "basic_eq": ("Basic = abc123SECRET", "abc123SECRET"),
    "bearer_encoded_space": ("Authorization=Bearer%20abc123SECRET", "abc123SECRET"),
    "label_port": ("connect to myserver:8443 failed", "myserver"),
    "label_before_port": ("connect to myserver port 443", "myserver"),
    "server_kw": ("server=myserver", "myserver"),
    "netloc_kw": ("netloc=myserver:443", "myserver"),
    "ipv6_short": ("addr fe80::1 down", "fe80::1"),
    "ipv6_full": ("dial 2001:db8:0:0:0:0:0:1", "2001:db8"),
    "upper_host": ("MYSERVER.LOCAL refused", "MYSERVER"),
    "private_key": ("private_key=abc123SECRET", "abc123SECRET"),
    "access_key_id": ("access_key_id=abc123SECRET", "abc123SECRET"),
    "key_kw": ("key=abc123SECRET", "abc123SECRET"),
    "pass_kw": ("pass=abc123SECRET", "abc123SECRET"),
    "pw_kw": ("pw=abc123SECRET", "abc123SECRET"),
    "jwt_kw": ("jwt=abc123SECRET", "abc123SECRET"),
    "signature_kw": ("signature=abc123SECRET", "abc123SECRET"),
    "pem": ("-----BEGIN RSA PRIVATE KEY-----\nMII abc123SECRET\n-----END RSA PRIVATE KEY-----", "abc123SECRET"),
    "github_token": ("ghp_abc123SECRETabc123SECRETxx", "abc123SECRET"),
    "sk_token": ("sk-ant-abc123SECRETabc123SECRET", "abc123SECRET"),
    "slack_token": ("xoxb-abc123SECRET-1", "abc123SECRET"),
    "aws_key_id": ("AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
    "html_eq": ("token&#61;abc123SECRET", "abc123SECRET"),
    "json_escaped_eq": ("token\\u003dabc123SECRET", "abc123SECRET"),
    "email": ("mail someone@example.org now", "someone"),
}


@pytest.mark.parametrize("name", sorted(_SCRUB_MORE))
def test_the_scrub_removes_the_value_after_any_separator_and_more_forms(name):
    text, leak = _SCRUB_MORE[name]
    assert leak not in RP.scrub(text), RP.scrub(text)
    rec = RP._error_record(RuntimeError(text))                 # what an error record keeps
    assert leak not in rec["message"] and leak not in rec["text"], rec


def test_the_scrub_keeps_what_is_not_a_credential():
    for text in ("peaks.v2.parquet", "C10H16NO7- at m/z 262.0920 (3.2 ppm)", "ratio 1:2 at 12:30:45",
                 "file_0 failed: 404 Not Found", "n_samples: 4", "KeyError: 'mz'", "monkey=3",
                 "NO3.HNO3 cluster", "x:1"):
        assert RP.scrub(text) == text


def test_a_secret_named_switch_is_recorded_by_its_presence_only(server, tmp_path, monkeypatch):
    env = {"PEAKY_PASSPHRASE": "pp-SECRET", "PEAKY_DB_DSN": "postgres://u:dsn-SECRET@h/db",
           "PEAKY_PAT": "pat-SECRET", "PEAKY_BEARER": "bearer-SECRET", "PEAKY_API_TOKEN": "tok-SECRET",
           "PEAKY_MIRROR": "https://u:mirror-SECRET@h/x"}
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]), **env)
    blob = "".join(p.read_text(errors="replace") for p in rec.rglob("*") if p.is_file()
                   and not p.name.endswith((".gz", ".parquet")))
    for v in env.values():
        assert v not in blob and hashlib.sha256(v.encode()).hexdigest() not in blob
    steering = RP.Store(rec).get("input.env", {})[2]["steering"]
    assert {k: steering.get(k) for k in env} == {k: RP.PRESENT for k in env}
    for k in env:                                 # compared by presence: another value is no miss
        monkeypatch.setenv(k, "another")
    assert isinstance(IO.connect(), RP.ReplayClient)
    RP._reset_process_state_for_tests()
    monkeypatch.delenv("PEAKY_PAT")               # absence is
    with pytest.raises(RP.ReplayMiss, match="PEAKY_PAT"):
        IO.connect()
    RP._reset_process_state_for_tests()
    monkeypatch.setenv("PEAKY_PAT", "mine")       # `peaky replay` keeps this machine's value, never the stand-in
    RP._apply_environment(RP.Store(rec), str(tmp_path / "state"), [])
    assert os.environ["PEAKY_PAT"] == "mine"
    for name in ("PEAKY_PATTERN_X", "PEAKY_MATCH_PPM", "PEAKY_LOCAL_SCORING", "PEAKY_LISTS"):
        assert not RP.secret_env_name(name), name
    for name in env:
        assert RP.secret_env_name(name) or name == "PEAKY_MIRROR", name


def test_record_refuses_a_dir_that_already_holds_a_record(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    monkeypatch.delenv(RP.ENV_REPLAY)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    with pytest.raises(RP.RecordExists, match="already holds a record"):
        IO.fetch_peaks(IO.connect(), SIDS[1])
    monkeypatch.delenv(RP.ENV_RECORD)
    out = tmp_path / "cli"
    p = subprocess.run([sys.executable, "-m", "peaky", "batch", "--batch", "b", "--dataset", "d",
                        "--record", str(rec)], capture_output=True, text=True, env=_offline_env(out),
                       cwd=str(tmp_path), timeout=300)
    assert p.returncode != 0 and "already holds a record" in p.stderr, p.stderr[-2000:]


_KILL_CHILD = r"""
import os, sys, time
from peaky.io import replay as RP
from peaky.io import io_mascope as IO
run = sys.argv[1]
os.makedirs(run, exist_ok=True)
RP.bind_run_dir(run, log=lambda *a: None)
print("STATE", os.environ.get(RP.ENV_STATE), flush=True)
IO.connect()
time.sleep(60)
"""


def test_a_replay_stopped_by_a_signal_marks_its_folder(server, tmp_path, monkeypatch):
    import signal
    import time
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    got = {}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        out = tmp_path / f"o-{sig.name}"
        # the recording's own steering switches: the test session's no-universe dir
        env = _offline_env(out, PEAKY_REPLAY_DIR=str(rec), PEAKY_LISTS_DIR=str(tmp_path / "no-lists"),
                           PEAKY_UNIVERSE_DIR=os.environ["PEAKY_UNIVERSE_DIR"])
        run = tmp_path / f"run-{sig.name}"
        p = subprocess.Popen([sys.executable, "-c", _KILL_CHILD, str(run)], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        line = p.stdout.readline()
        assert line.startswith("STATE"), line + p.stderr.read()
        state = line.split(" ", 1)[1].strip()
        time.sleep(1.0)
        p.send_signal(sig)
        p.communicate(timeout=60)
        got[sig.name] = (p.returncode, (run / RP.STOPPED_MARKER).is_file(), os.path.exists(state))
        if sig == signal.SIGKILL:
            # a SIGKILL cannot be caught: the next replay to start finds what the dead one left
            assert got["SIGKILL"][1:] == (False, True)
            reaped = RP.reap_dead_replays(str(out / "tmp"))
            assert reaped == [str(run)]
            assert (run / RP.STOPPED_MARKER).is_file() and not os.path.exists(state)
            assert "killed" in (run / RP.STOPPED_MARKER).read_text()
    assert got["SIGTERM"] == (-signal.SIGTERM, True, False)


def test_a_record_header_is_covered_by_its_hash(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]),
                       PEAKY_LOCAL_SCORING="1")
    d = json.loads((rec / "RECORD.json").read_text())
    assert d["run"] is True and d["sha256"]
    d.pop("run")
    (rec / "RECORD.json").write_text(json.dumps(d))
    with pytest.raises(RP.ReplayCorrupt, match="RECORD.json"):
        IO.connect()
    RP._reset_process_state_for_tests()
    d = json.loads((rec / "RECORD.json").read_text())
    d.pop("sha256")
    (rec / "RECORD.json").write_text(json.dumps(d))
    with pytest.raises(RP.ReplayCorrupt, match="RECORD.json"):
        IO.connect()


def test_a_format_2_record_without_its_environment_is_refused_unless_lenient(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = tmp_path / "rec"
    st = RP.Store(rec)
    st.put("fetch_peaks", {"key": SIDS[0]}, value=pd.DataFrame({"mz": [1.0]}))
    _stamp_format(rec, "peaky-replay/2")
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    with pytest.raises(RP.ReplayCorrupt, match="--lenient"):
        IO.connect()
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    assert isinstance(IO.connect(), RP.ReplayClient)


def _legacy_record(rec: Path, fmt: str, key: dict, **extra) -> Path:
    st = RP.Store(rec)
    st.put("assign.run", key, value={"ledger": pd.DataFrame({"x": [1]}), "stats": {}}, compress=True)
    for call, value in extra.items():
        st.put(call, {}, value=value)
    _stamp_format(rec, fmt)
    return rec


def _stamp_format(rec: Path, fmt: str, **header) -> None:
    """Make `rec` a record of an older format: RECORD.json (hashed from format 4 on) and every
    answer's meta say `fmt`, as that code wrote them."""
    head = {"format": fmt, **header}
    (rec / "RECORD.json").write_bytes(RP._checked_json(head) if fmt in RP._HASHED_HEADER
                                      else json.dumps(head).encode())
    for m in rec.glob("calls/*/*.meta.json"):
        meta = json.loads(m.read_text())
        meta["format"] = fmt
        m.write_text(json.dumps(meta))


def test_strict_merge_only_refuses_an_older_record_and_lenient_serves_it(tmp_path, monkeypatch):
    @RP.recorded_result("assign.run")
    def run(sample_id, **kw):
        raise AssertionError("not served")
    for fmt, key in (("peaky-replay/1", {"key": "S1"}), ("peaky-replay/2", {"key": "S1", "args": "a"}),
                     ("peaky-replay/3", {"key": "S1", "args": "a"}), ("peaky-replay/4", {"key": "S1", "args": "a"})):
        RP._reset_process_state_for_tests()
        # recorded as a run in this test session records it: the session's no-universe dir (tests/conftest.py)
        env = {"steering": {"PEAKY_UNIVERSE_DIR": os.environ["PEAKY_UNIVERSE_DIR"]}, "lists_dir_env": None}
        lists = {"existed": False, "files": {}, "bytes": 0, "copied": False}
        rec = _legacy_record(tmp_path / fmt[-1], fmt, key,
                             **({} if fmt.endswith("1") else {"input.env": env, "input.lists": lists}))
        monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
        monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
        monkeypatch.delenv(RP.ENV_LENIENT, raising=False)
        with pytest.raises(RP.ReplayRefused, match="--lenient"):
            run("S1", context="x")
        RP._reset_process_state_for_tests()
        monkeypatch.setenv(RP.ENV_LENIENT, "1")
        assert run("S1", context="x")["ledger"]["x"].tolist() == [1]


def test_peaky_replay_strict_refuses_an_older_merge_only_record_and_dropped_arguments(tmp_path, monkeypatch):
    from peaky import pipeline as PL
    run_dir = tmp_path / "src"
    run_dir.mkdir()
    _legacy_record(run_dir / "replay", "peaky-replay/1", {"key": "S1"},
                   **{"input.run_args": {"fn": "x", "kwargs": {"batch": "b", "no_such_argument": 1}}})
    with pytest.raises(RP.ReplayRefused, match="--lenient"):
        RP.replay_run(str(run_dir), merge_only=True, log=lambda *a: None)

    class Ran(Exception):
        pass
    seen = {}

    def fake(**kw):
        seen.update(kw)
        raise Ran()
    monkeypatch.setattr(PL, "run_batch", fake)
    with pytest.raises(RP.ReplayRefused, match="no_such_argument"):
        RP.replay_run(str(run_dir), log=lambda *a: None)        # strict, not merge-only: the dropped argument
    said = []
    with pytest.raises(Ran):
        RP.replay_run(str(run_dir), merge_only=True, lenient=True, log=said.append)
    assert "no_such_argument" not in seen and any("no_such_argument" in s for s in said)
    assert any("arguments unchecked" in s for s in said)


def test_only_the_values_of_path_arguments_are_blanked_in_the_key():
    a = RP._call_digest("S1", (), {"adducts": ["/a"], "context": "~one"})
    b = RP._call_digest("S1", (), {"adducts": ["/b"], "context": "~two"})
    assert a != b
    assert RP._call_digest("S1", (), {"checkpoint_dir": "/home/a/ck"}) == \
        RP._call_digest("S1", (), {"checkpoint_dir": "/srv/b/ck"})


def test_a_corroborate_directory_is_hashed_by_every_file_but_a_records(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    (d / "merged_ledger.csv").write_text("mz\n1\n")
    (d / "ledger.xlsx").write_bytes(b"one")
    a = RP.input_files({"corroborate": [str(d)]})
    (d / "ledger.xlsx").write_bytes(b"two")
    b = RP.input_files({"corroborate": [str(d)]})
    assert a != b
    (d / "replay").mkdir()                        # a folder named replay/ that is not a record counts
    (d / "replay" / "x.csv").write_text("x")
    c = RP.input_files({"corroborate": [str(d)]})
    assert c != b
    (d / "replay" / "RECORD.json").write_text("{}")   # a record inside it does not (it is the run's own)
    shutil.rmtree(d / "replay")
    (d / "rec").mkdir()
    (d / "rec" / "RECORD.json").write_text("{}")
    (d / "rec" / "calls").mkdir()
    (d / "rec" / "calls" / "a.json").write_text("1")
    assert RP.input_files({"corroborate": [str(d)]}) == b


def test_the_record_ignore_patterns_ignore_no_source_path():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")

    def ignored(p):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", p], cwd=str(ROOT)).returncode == 0
    for p in ("peaky/stats/x.py", "peaky/calls/x.py", "tests/attrs/a.py", "peaky/replay/x.py",
              "docs/signatures/a.md", "peaky/user_lists/x.py", "peaky/io/replay.py"):
        assert not ignored(p), p
    for p in ("replay/RECORD.json", "calls/x/y.meta.json", "output/run/replay/calls/x/y.json"):
        assert ignored(p), p
    # no tracked file is ignored by a record pattern (tracked fixtures under *.parquet were force-added)
    tracked = subprocess.run(["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True).stdout
    hit = subprocess.run(["git", "check-ignore", "-v", "--no-index", "--stdin"], cwd=str(ROOT), input=tracked,
                         capture_output=True, text=True).stdout.splitlines()
    record_patterns = {"/replay/", "/calls/", "/signatures/", "/attrs/", "/user_lists/", "/stats/", "*.pkl",
                       "*.pkl.gz", "*.meta.json", "*.error.json", "*.resource.json", "RECORD.json", "run_args.json"}
    hit = [h for h in hit if h.split("\t")[0].split(":", 2)[-1] in record_patterns]
    assert not hit, hit[:10]


def test_a_replay_whose_provenance_fails_does_not_finish_quietly(tmp_path, monkeypatch):
    from peaky.reporting import provenance as PV

    def boom(run_dir, log=print):
        raise RuntimeError("summary unwritable")
    monkeypatch.setattr(RP, "finish_run", boom)
    kw = dict(run_dir=str(tmp_path), base_out=str(tmp_path), batch_name="b", dataset="d", sample_ids=[],
              reagent="NO3", cfg=None, log=lambda *a: None)
    assert PV.record_run(**kw) == {}                              # not a replay: best effort, as before
    monkeypatch.setenv(RP.ENV_REPLAY, str(tmp_path / "rec"))
    with pytest.raises(RuntimeError, match="replay"):
        PV.record_run(**kw)
    # and `peaky replay` never reports a replay without its record as done
    from peaky import cli
    monkeypatch.delenv(RP.ENV_REPLAY)
    monkeypatch.setattr(RP, "replay_run", lambda *a, **k: {"run_dir": str(tmp_path), "replay": {}})
    args = SimpleNamespace(samples=None, jobs=None, lenient=False, out_dir=None, record_dir=None,
                           no_report=True, merge_only=False, run_dir=str(tmp_path))
    with pytest.raises(SystemExit) as e:
        cli.cmd_replay(args)
    assert e.value.code not in (0, None)


def test_a_replay_says_when_the_code_is_not_the_code_that_made_the_record(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    head = RP.Store(rec).header()
    assert head["code"] == RP.code_identity() and len(head["code"]["source_sha256"]) == 64
    run = tmp_path / "out"
    run.mkdir()
    (run / "batch_summary.json").write_text("{}")
    monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
    marker = RP.finish_run(str(run), log=lambda *a: None)
    assert not any("code" in n for n in marker.get("notes", [])), marker
    with pytest.MonkeyPatch.context() as mp2:
        mp2.setattr(RP, "code_identity", lambda: {"peaky_version": "9.9", "source_sha256": "f" * 64})
        marker = RP.finish_run(str(run), log=lambda *a: None)
    said = [n for n in marker.get("notes", []) if "not the code that made the record" in n]
    assert said and "recorded code's" in said[0], marker
    summary = json.loads((run / "batch_summary.json").read_text())
    assert said[0] in summary["replay"]["notes"]
    # a change to the per-file code changes the identity (every package file is in it)
    import peaky.assignment.assign as A
    src = Path(A.__file__).resolve()
    RP._code_identity.cache_clear()
    a = RP._code_identity()
    try:
        with pytest.MonkeyPatch.context() as mp2:
            orig = Path.read_bytes
            mp2.setattr(Path, "read_bytes", lambda self: orig(self) + (b"#x" if self == src else b""))
            RP._code_identity.cache_clear()
            assert RP._code_identity() != a
    finally:
        RP._code_identity.cache_clear()


def test_a_corroborate_directory_is_read_through_a_linked_subdir(tmp_path):
    real = tmp_path / "real" / "run1"
    real.mkdir(parents=True)
    (real / "merged_ledger.csv").write_text("mz\n1\n")
    src = tmp_path / "src"
    src.mkdir()
    (src / "run1").symlink_to(real, target_is_directory=True)
    (src / "loop").symlink_to(src, target_is_directory=True)      # a link back up is read once, not forever
    a = RP.input_files({"corroborate": [str(src)]})
    (real / "merged_ledger.csv").write_text("mz\n2\n")
    assert RP.input_files({"corroborate": [str(src)]}) != a


def test_a_switch_whose_name_holds_a_secret_word_anywhere_is_recorded_by_its_presence_only():
    for name in ("PEAKY_DBPASSWORD", "PEAKY_MYPASSWD", "PEAKY_ACCESSTOKENS", "PEAKY_APIKEYS", "PEAKY_GHPAT",
                 "PEAKY_JWT", "PEAKY_PASSPHRASE", "PEAKY_DB_DSN", "PEAKY_PAT", "PEAKY_AUTHORIZATION"):
        assert RP.secret_env_name(name), name
        assert RP.steering_env({name: "SECRETzz"}) == {name: RP.PRESENT}, name
    # names that only look like one are compared by value, as is every switch the code reads
    for name in ("PEAKY_PASSES", "PEAKY_AUTHOR", "PEAKY_KEYWORDS", "PEAKY_PATTERN_X", "PEAKY_COMPAT",
                 "PEAKY_LOCAL_SCORING", "PEAKY_MATCH_PPM", "PEAKY_LISTS"):
        assert not RP.secret_env_name(name), name
        assert RP.steering_env({name: "1"}) == {name: "1"}, name


def test_a_switch_whose_value_the_scrub_would_change_is_recorded_by_its_presence_only():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.SECRETzz"
    env = {"PEAKY_CONN": "host=db user=u password=SECRETzz",
           "PEAKY_MASCOPE_URL": "https://myserver.example/?token=SECRETzz",
           "PEAKY_X": "--dsn u:SECRETzz@db", "PEAKY_Y": "Bearer SECRETzz", "PEAKY_Z": jwt}
    got = RP.steering_env(env)
    assert got == {k: RP.PRESENT for k in env}, got
    plain = {"PEAKY_LOCAL_SCORING": "0", "PEAKY_MATCH_PPM": "2.5", "PEAKY_LISTS": "/srv/lists/x.toml",
             "PEAKY_MODE": "NO3"}
    assert RP.steering_env(plain) == plain


def test_a_record_made_inside_a_git_checkout_is_ignored_whole(server, tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("no git")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "lists"))
    (tmp_path / "lists").mkdir()
    (tmp_path / "lists" / "mine.json").write_text("{}")
    rec = repo / "myrec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    IO.fetch_peaks(IO.connect(), SIDS[0])
    RP.bind_run_dir(str(tmp_path / "run"), log=lambda *a: None)
    RP.Store(rec).write_stats()
    files = [str(p.relative_to(repo)) for p in rec.rglob("*") if p.is_file()]
    assert any(f.endswith(".json") and "/calls/" in f for f in files) and any("user_lists" in f for f in files)
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=str(repo),
                        capture_output=True, text=True).stdout
    assert st.strip() == "", st


def test_a_header_rewritten_as_an_older_format_is_refused(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]),
                       PEAKY_LOCAL_SCORING="0")
    for old in ("peaky-replay/1", "peaky-replay/3"):
        (rec / "RECORD.json").write_text(json.dumps({"format": old}))
        RP._reset_process_state_for_tests()
        with pytest.raises(RP.ReplayCorrupt, match="rewritten"):
            IO.connect()


def test_a_replay_whose_registry_row_cannot_be_written_is_marked_and_says_so(tmp_path, monkeypatch):
    from peaky.reporting import provenance as PV
    run, base = tmp_path / "run", tmp_path / "out"
    run.mkdir()
    (base / "index.jsonl").mkdir(parents=True)                 # the registry row cannot be appended
    (run / "batch_summary.json").write_text("{}")
    monkeypatch.setenv(RP.ENV_REPLAY, str(tmp_path / "rec"))
    kw = dict(run_dir=str(run), base_out=str(base), batch_name="b", dataset="d", sample_ids=[],
              reagent="NO3", cfg=None, log=lambda *a: None)
    with pytest.raises(RuntimeError, match="replay record could not be written"):
        PV.record_run(**kw)
    assert (run / RP.STOPPED_MARKER).is_file()
    block = json.loads((run / "batch_summary.json").read_text())["replay"]
    assert "could not be written" in block["stopped"]
    assert str(run) not in RP._FINISHED


def test_a_second_run_of_the_same_process_never_adds_to_the_first_runs_record(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = tmp_path / "rec"
    # the verifier's sequence, without run_batch: connect, fetch, bind; then again into the same DIR
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    monkeypatch.setenv("PEAKY_LOCAL_SCORING", "0")
    IO.fetch_peaks(IO.connect(), SIDS[0])
    (tmp_path / "run1").mkdir()
    RP.bind_run_dir(str(tmp_path / "run1"), log=lambda *a: None)
    monkeypatch.setenv("PEAKY_LOCAL_SCORING", "1")
    IO.fetch_peaks(IO.connect(), SIDS[1])
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        RP.bind_run_dir(str(tmp_path / "run2"), log=lambda *a: None)
    # a child inheriting the session (a new process) does not start a second run in the DIR either
    sess = os.environ[RP.ENV_RECORD_SESSION]
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_RECORD_SESSION, sess)
    with pytest.raises(RP.RecordExists, match="already holds a run's record"):
        RP.bind_run_dir(str(tmp_path / "run2"), log=lambda *a: None)
    monkeypatch.delenv(RP.ENV_RECORD_SESSION)
    RP._reset_process_state_for_tests()

    @RP.capture_args
    def fake_run(*, sid, name):
        IO.fetch_peaks(IO.connect(), sid)
        rd = tmp_path / name
        rd.mkdir()
        root = RP.bind_run_dir(str(rd), log=lambda *a: None)
        RP.finish_run(str(rd), log=lambda *a: None)
        return root
    # a run_batch-like entry refuses the DIR before it fetches anything
    rec2 = tmp_path / "rec2"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec2))
    fake_run(sid=SIDS[0], name="a1")
    n = len(server.calls)
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        fake_run(sid=SIDS[1], name="a2")
    assert len(server.calls) == n
    # `auto`: the first run records into its own run folder's replay/, a second is refused
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_RECORD, RP.RECORD_AUTO)
    r1 = fake_run(sid=SIDS[0], name="b1")
    assert Path(r1).parent.name == "b1"
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        fake_run(sid=SIDS[1], name="b2")
    assert not (tmp_path / "b2").exists()
    keys1 = {json.loads(m.read_text())["args"].get("key") for m in Path(r1).glob("calls/fetch_peaks/*.meta.json")}
    assert SIDS[0] in keys1 and SIDS[1] not in keys1


def test_an_env_route_replay_checks_the_calls_arguments_against_the_recorded_run(recorded_batch, tmp_path,
                                                                                  monkeypatch):
    from peaky import pipeline as PL
    rec = recorded_batch.run_dir / "replay"
    st = RP.Store(rec)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    RP._apply_environment(st, str(tmp_path), [])
    kw = dict(RP.load_run_args(rec)["kwargs"])
    kw.update(base_out=str(tmp_path / "out"), n_jobs=2, log=lambda *a, **k: None)   # not compared
    RP.check_run_arguments(PL.run_batch, (), kw)                  # the recorded call: no miss
    rt = RP.replay_client_from_env()._rt
    assert rt.n_miss == 0
    with pytest.raises(RP.ReplayMiss, match="k_max"):
        RP.check_run_arguments(PL.run_batch, (), {**kw, "k_max": 1})
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss, match="run arguments"):    # wired into run_batch: before any work
        PL.run_batch(**{**kw, "k_max": 1})
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    RP.check_run_arguments(PL.run_batch, (), {**kw, "k_max": 1})
    rt = RP.replay_client_from_env()._rt
    assert rt.n_miss == 1 and "k_max" in rt.misses[0]["args"]


def test_a_strict_full_replay_of_a_record_without_its_environment_is_refused(tmp_path, monkeypatch):
    from peaky import pipeline as PL
    run_dir = tmp_path / "src"
    run_dir.mkdir()
    _legacy_record(run_dir / "replay", "peaky-replay/1", {"key": "S1"},
                   **{"input.run_args": {"fn": "x", "kwargs": {"batch": "b"}}})

    class Ran(Exception):
        pass

    import functools

    @functools.wraps(PL.run_batch)                 # the real signature: no argument is dropped
    def fake(**kw):
        raise Ran(os.environ.get("PEAKY_LOCAL_SCORING"))
    monkeypatch.setattr(PL, "run_batch", fake)
    monkeypatch.setenv("PEAKY_LOCAL_SCORING", "1")
    with pytest.raises(RP.ReplayRefused, match="recorded environment.*--lenient"):
        RP.replay_run(str(run_dir), log=lambda *a: None)
    said = []
    with pytest.raises(Ran):
        RP.replay_run(str(run_dir), lenient=True, log=said.append)
    assert any("this machine's were used" in s for s in said)
    # the env route too (a new process: this one replayed): strict refuses, lenient runs and says so
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(run_dir / "replay"))
    with pytest.raises(RP.ReplayRefused, match="--lenient"):
        RP.check_run_arguments(lambda **kw: None, (), {"batch": "b"})


_POOL_CHILD = r"""
import multiprocessing as mp, os, sys, time
from peaky.io import replay as RP
from peaky.io import io_mascope as IO
if __name__ == "__main__":
    run = sys.argv[1]
    os.makedirs(run, exist_ok=True)
    RP.bind_run_dir(run, log=lambda *a: None)
    IO.connect()
    kids = [mp.get_context("spawn").Process(target=time.sleep, args=(120,)) for _ in range(2)]
    for k in kids:
        k.start()
    print("KIDS", " ".join(str(k.pid) for k in kids), flush=True)
    time.sleep(120)
"""


def _gone(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def test_sigterm_to_a_replays_parent_alone_stops_its_pool_workers(server, tmp_path, monkeypatch):
    import signal
    import time
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    out = tmp_path / "o"
    script = tmp_path / "child.py"
    script.write_text(_POOL_CHILD)
    # the recording's own steering switches: the test session's no-universe dir
    env = _offline_env(out, PEAKY_REPLAY_DIR=str(rec), PEAKY_LISTS_DIR=str(tmp_path / "no-lists"),
                       PEAKY_UNIVERSE_DIR=os.environ["PEAKY_UNIVERSE_DIR"])
    p = subprocess.Popen([sys.executable, str(script), str(tmp_path / "run")], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    kids = []
    try:
        line = p.stdout.readline()
        assert line.startswith("KIDS"), line + p.stderr.read()
        kids = [int(x) for x in line.split()[1:]]
        p.send_signal(signal.SIGTERM)                 # the parent only, as `kill -TERM <pid>`
        p.communicate(timeout=60)
        assert p.returncode == -signal.SIGTERM
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not all(_gone(k) for k in kids):
            time.sleep(0.2)
        assert all(_gone(k) for k in kids), [k for k in kids if not _gone(k)]
        assert (tmp_path / "run" / RP.STOPPED_MARKER).is_file()
    finally:
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
            except OSError:
                pass
        if p.poll() is None:
            p.kill()


def test_a_sigterm_before_the_run_folder_exists_removes_the_state_dir_peaky_replay_made(tmp_path, monkeypatch):
    import signal
    import time
    run_dir = tmp_path / "src"
    run_dir.mkdir()
    _legacy_record(run_dir / "replay", "peaky-replay/1", {"key": "S1"},
                   **{"input.run_args": {"fn": "x", "kwargs": {"batch": "b"}}})
    out = tmp_path / "o"
    code = ("import sys, time\nfrom peaky.io import replay as RP\nfrom peaky import pipeline as PL\n"
            "def slow(**kw):\n    print('RUNNING', flush=True)\n    time.sleep(60)\n"
            "PL.run_batch = slow\nRP._accepted = lambda kw: (kw, [])\n"
            "RP.replay_run(sys.argv[1], lenient=True, log=lambda *a: None)\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(run_dir)], env=_offline_env(out),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    assert line.startswith("RUNNING"), line + p.stderr.read()
    assert list((out / "tmp").glob("peaky-replay-state-*"))
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=60)
    assert p.returncode == -signal.SIGTERM
    assert not list((out / "tmp").glob("peaky-replay-state-*"))


def test_reaping_leaves_a_state_dir_of_another_pid_namespace_alone(tmp_path):
    d = tmp_path / (RP._STATE_PREFIX + "x")
    d.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    (d / RP._OWNER_FILE).write_text(json.dumps({"pid": 2 ** 22 - 3, "start": None, "pidns": "pid:[1]",
                                                "run_dir": str(run)}))
    assert RP.reap_dead_replays(str(tmp_path)) == [] and d.is_dir()
    (d / RP._OWNER_FILE).write_text(json.dumps({"pid": 2 ** 22 - 3, "start": None, "pidns": RP._pid_namespace(),
                                                "run_dir": str(run)}))
    assert RP.reap_dead_replays(str(tmp_path)) == [str(run)] and not d.exists()


class _Boom(Exception):
    pass


def _fake_run_maker(tmp_path):
    @RP.capture_args
    def fake_run(*, sid, name, fail=False, client=None, also=None):
        c = IO.connect()
        IO.fetch_peaks(c, sid)
        if also is not None:
            IO.fetch_peaks(client, also)          # a client an earlier run made
        if fail:
            raise _Boom(sid)
        rd = tmp_path / name
        rd.mkdir()
        root = RP.bind_run_dir(str(rd), log=lambda *a: None)
        RP.finish_run(str(rd), log=lambda *a: None)
        return root, c
    return fake_run


def _recorded_keys(root) -> set:
    return {json.loads(m.read_text())["args"].get("key")
            for m in Path(root).glob("calls/fetch_peaks/*.meta.json")}


def test_a_run_that_fails_before_its_folder_exists_leaves_no_answers_to_an_explicit_dirs_next_run(
        server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    fake_run = _fake_run_maker(tmp_path)
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    with pytest.raises(_Boom):
        fake_run(sid=SIDS[0], name="a1", fail=True)
    assert SIDS[0] in _recorded_keys(rec)
    # the next run of this process never records (next to the failed run's answers or anywhere)
    n = len(server.calls)
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        fake_run(sid=SIDS[1], name="a2")
    assert len(server.calls) == n and SIDS[1] not in _recorded_keys(rec)
    # a child inheriting the session (a new process) is refused by the DIR's `failed` mark
    sess = os.environ[RP.ENV_RECORD_SESSION]
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_RECORD_SESSION, sess)
    with pytest.raises(RP.RecordExists, match="failed"):
        fake_run(sid=SIDS[1], name="a3")
    monkeypatch.delenv(RP.ENV_RECORD_SESSION)
    # and a replay of it is refused, lenient too: no answer of a failed run is served
    monkeypatch.delenv(RP.ENV_RECORD)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    with pytest.raises(RP.ReplayRefused, match="failed"):
        IO.connect()


def test_a_run_that_fails_before_its_folder_exists_leaves_no_answers_to_an_auto_runs_record(
        server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    fake_run = _fake_run_maker(tmp_path)
    monkeypatch.setenv(RP.ENV_RECORD, RP.RECORD_AUTO)
    old = IO.connect()                            # a client made before the failed run, kept by the caller
    with pytest.raises(_Boom):
        fake_run(sid=SIDS[0], name="b1", fail=True, client=old, also=SIDS[3])
    assert "args" not in RP._PENDING
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        fake_run(sid=SIDS[1], name="b2", client=old, also=SIDS[2])
    IO.fetch_peaks(old, SIDS[2])                  # the kept client reads, and writes nowhere
    assert not list(tmp_path.rglob("RECORD.json"))        # the failed run's buffer was never written


def _record_with_run_args(src: Path, dst: Path, **kwargs) -> Path:
    shutil.copytree(src, dst)
    rec = dict(RP.load_run_args(dst))
    shutil.rmtree(dst / "calls" / "input.run_args")
    # (the copy's run has ended, and a store writes nothing into an ended run's record: the header is
    # put back as it was while the run was open, to make the test record)
    head = RP.Store(dst).header()
    head.pop("ended", None)
    (dst / "RECORD.json").write_bytes(RP._checked_json(head))
    RP.Store(dst).put("input.run_args", {}, value={**rec, "kwargs": {**rec["kwargs"], **kwargs}})
    return dst


def test_a_corroborate_source_is_compared_by_its_formulas_or_its_files_content(recorded_batch, tmp_path,
                                                                                monkeypatch):
    from peaky import pipeline as PL
    mine = {"C10H16O4", "C9H14O4"}
    rec = _record_with_run_args(recorded_batch.run_dir / "replay", tmp_path / "r", corroborate=mine)
    st = RP.Store(rec)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    RP._apply_environment(st, str(tmp_path), [])
    kw = dict(RP.load_run_args(rec)["kwargs"])
    kw.update(base_out=str(tmp_path / "out"), n_jobs=2, log=lambda *a, **k: None)
    RP.check_run_arguments(PL.run_batch, (), {**kw, "corroborate": set(mine)})        # the same set: no miss
    assert RP.replay_client_from_env()._rt.n_miss == 0
    with pytest.raises(RP.ReplayMiss, match=r"corroborate: recorded .*C10H16O4") as miss:
        RP.check_run_arguments(PL.run_batch, (), {**kw, "corroborate": {"C5H8O3", "C7H10O5"}})
    assert "assign_kw" not in str(miss.value)                     # named for what changed
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.ReplayMiss, match="corroborate: recorded"):              # a path in place of the set
        RP.check_run_arguments(PL.run_batch, (), {**kw, "corroborate": [str(tmp_path)]})
    # a set is no file: its formulas are not read as paths in the input-file digest
    assert RP.input_files({"corroborate": mine}) == {}
    # source paths are compared by content (calls/input.files, bind_run_dir), not by where they are: a
    # source dir that moved is the same source
    RP._reset_process_state_for_tests()
    a, b = tmp_path / "src-a", tmp_path / "moved" / "src-a"
    rec2 = _record_with_run_args(recorded_batch.run_dir / "replay", tmp_path / "r2", corroborate=[str(a)])
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec2))
    RP._apply_environment(RP.Store(rec2), str(tmp_path), [])
    RP.check_run_arguments(PL.run_batch, (), {**kw, "corroborate": [str(b)]})
    assert RP.replay_client_from_env()._rt.n_miss == 0
    with pytest.raises(RP.ReplayMiss, match="corroborate: recorded"):              # one source more
        RP.check_run_arguments(PL.run_batch, (), {**kw, "corroborate": [str(a), str(b)]})


def test_every_batch_state_input_enters_the_merge_only_key(monkeypatch):
    from peaky.chem import profiles as P
    base = RP._call_digest("S1", (), {})
    monkeypatch.setitem(IO._AXIS, "S1", SimpleNamespace(edge_carry={"lo": 1.0}))
    with_carry = RP._call_digest("S1", (), {})
    assert with_carry != base
    monkeypatch.setitem(IO._AXIS, "S1", SimpleNamespace(edge_carry={"lo": 2.0}))
    assert RP._call_digest("S1", (), {}) != with_carry
    monkeypatch.delitem(IO._AXIS, "S1")
    # the profiles a --reagent-config added
    import dataclasses as dc
    extra = dc.replace(P.PROFILES[sorted(P.PROFILES)[0]], name="zz-test-reagent", aliases=())
    monkeypatch.setitem(P.PROFILES, "zz-test-reagent", extra)
    assert RP._call_digest("S1", (), {}) != base
    monkeypatch.delitem(P.PROFILES, "zz-test-reagent")
    assert RP._call_digest("S1", (), {}) == base
    # an inherited scoring trend / isotope scoring
    monkeypatch.setattr(IO, "_SCORING_TREND_INHERITED", {"S1"})
    monkeypatch.setitem(IO._SCORING_TREND, "S1", {"slope": 0.1})
    assert RP._call_digest("S1", (), {}) != base
    monkeypatch.setattr(IO, "_SCORING_TREND_INHERITED", set())
    monkeypatch.setattr(IO, "_ISO_SCORING_INHERITED", {"S1"})
    monkeypatch.setitem(IO._ISO_SCORING, "S1", {"x": 1})
    assert RP._call_digest("S1", (), {}) != base


def test_the_batch_snr_verdict_enters_the_merge_only_key(tmp_path, monkeypatch):
    """assign.run reads the batch's banded S/N verdict registered for the sample (admission brightness,
    the scoring snapshot's S/N path) and, for a stand-in, the one its measured sample's snapshot carries:
    the same file under another verdict is a miss."""
    base = RP._call_digest("S1", (), {})
    poisson = {"source": "poisson_fallback", "spearman": 0.1, "n_samples": 4}
    server_v = {"source": "server", "spearman": 0.9, "n_samples": 4}
    monkeypatch.setitem(IO._BATCH_SNR, "S1", dict(poisson))
    a = RP._call_digest("S1", (), {})
    assert a != base
    monkeypatch.setitem(IO._BATCH_SNR, "S1", dict(server_v))
    assert RP._call_digest("S1", (), {}) not in (a, base)
    monkeypatch.delitem(IO._BATCH_SNR, "S1")
    assert RP._call_digest("S1", (), {}) == base                 # no verdict: the key as before
    # a stand-in: the verdict its measured sample was judged by (its snapshot's snr_decided_by 'batch')
    monkeypatch.setitem(IO._OFFLINE, "S1", (pd.DataFrame({"mz": [1.0]}), frozenset()))
    monkeypatch.setitem(IO._OFFLINE_SCORING, "S1", {"snr_decided_by": "batch", "snr_source": "server",
                                                    "snr_spearman": 0.9})
    inh = RP._call_digest("S1", (), {})
    monkeypatch.setitem(IO._OFFLINE_SCORING, "S1", {"snr_decided_by": "batch", "snr_source": "poisson_fallback",
                                                    "snr_spearman": 0.1})
    assert RP._call_digest("S1", (), {}) not in (inh, base)
    monkeypatch.delitem(IO._OFFLINE, "S1")
    monkeypatch.delitem(IO._OFFLINE_SCORING, "S1")
    # an unreadable verdict: never served
    def broken(*a, **k):
        raise RuntimeError("cannot be read")
    with monkeypatch.context() as m:
        m.setattr(IO, "batch_snr_verdict", broken)
        x, y = RP._call_digest("S1", (), {}), RP._call_digest("S1", (), {})
        assert x != base and x != y
    # end to end: recorded under one verdict, the same file replayed under another misses
    calls = []

    @RP.recorded_result("probe.run")
    def run(sample_id, context="ambient-air"):
        calls.append(sample_id)
        return {"ledger": pd.DataFrame({"x": [1]}), "stats": {}}
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    monkeypatch.setitem(IO._BATCH_SNR, "S1", dict(poisson))
    run("S1")
    monkeypatch.delenv(RP.ENV_RECORD)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_MERGE_ONLY, "1")
    run("S1")
    assert calls == ["S1"]                                        # served: the same verdict
    monkeypatch.setitem(IO._BATCH_SNR, "S1", dict(server_v))
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S1")                                                 # another verdict: a miss
    RP._reset_process_state_for_tests()
    monkeypatch.delitem(IO._BATCH_SNR, "S1")
    with pytest.raises(RP.ReplayMiss, match="call changed"):
        run("S1")                                                 # no verdict at all: a miss


def test_an_input_the_merge_only_key_cannot_read_makes_the_call_a_miss(monkeypatch):
    from peaky.chem import profiles as P
    base = RP._call_digest("S1", (), {})

    def broken(*a, **k):
        raise RuntimeError("cannot be read")
    for mod, name in ((IO, "axis_edge_carry"), (P, "registry_extras")):
        with monkeypatch.context() as m:
            m.setattr(mod, name, broken)
            a, b = RP._call_digest("S1", (), {}), RP._call_digest("S1", (), {})
            assert a != base and a != b, name         # never served: no recorded key can match it


_ORPHAN_CHILD = r"""
import multiprocessing as mp, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from peaky.io import replay as RP

def pid():
    time.sleep(0.3)
    return os.getpid()

if __name__ == "__main__":
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=RP.pool_worker_init) as ex:
        pids = sorted({f.result() for f in [ex.submit(pid) for _ in range(4)]})
        print("KIDS", " ".join(map(str, pids)), flush=True)
        time.sleep(120)
"""


def test_pool_workers_die_with_their_sigkilled_parent(tmp_path):
    import signal
    import time
    script = tmp_path / "child.py"
    script.write_text(_ORPHAN_CHILD)
    p = subprocess.Popen([sys.executable, str(script)], env=_offline_env(tmp_path / "o"), stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    kids = []
    try:
        line = p.stdout.readline()
        assert line.startswith("KIDS"), line + p.stderr.read()
        kids = [int(x) for x in line.split()[1:]]
        p.send_signal(signal.SIGKILL)
        p.communicate(timeout=60)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not all(_gone(k) for k in kids):
            time.sleep(0.2)
        assert all(_gone(k) for k in kids), [k for k in kids if not _gone(k)]
    finally:
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
            except OSError:
                pass
        if p.poll() is None:
            p.kill()


def test_the_batch_pool_initializer_ties_its_workers_to_the_parent(monkeypatch):
    from peaky.batch import assign_batch as AB
    seen = []
    monkeypatch.setattr(RP, "pool_worker_init", lambda: seen.append(True))
    monkeypatch.setattr(AB, "_W", None, raising=False)
    monkeypatch.setattr(IO, "clear_axis_correction", lambda: None)
    AB._worker_init(None, None, {}, None)
    assert seen == [True]


def test_reaping_ends_the_orphaned_workers_a_dead_replay_names(tmp_path):
    import signal
    d = tmp_path / (RP._STATE_PREFIX + "y")
    (d / "workers").mkdir(parents=True)
    run = tmp_path / "run"
    run.mkdir()
    (d / RP._OWNER_FILE).write_text(json.dumps({"pid": 2 ** 22 - 3, "start": None, "pidns": RP._pid_namespace(),
                                                "run_dir": str(run)}))
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        (d / "workers" / f"{orphan.pid}.json").write_text(json.dumps(
            {"pid": orphan.pid, "start": RP._proc_start(orphan.pid), "parent": 2 ** 22 - 3}))
        # a pid reused by another process (its start time is not the worker's): left alone
        (d / "workers" / f"{bystander.pid}.json").write_text(json.dumps(
            {"pid": bystander.pid, "start": (RP._proc_start(bystander.pid) or 0) + 7, "parent": 2 ** 22 - 3}))
        assert RP.reap_dead_replays(str(tmp_path)) == [str(run)] and not d.exists()
        assert orphan.wait(timeout=20) == -signal.SIGKILL
        assert bystander.poll() is None
    finally:
        for q in (orphan, bystander):
            if q.poll() is None:
                q.kill()
                q.wait()


def test_a_replay_stopped_by_sighup_marks_its_folder(server, tmp_path, monkeypatch):
    import signal
    import time
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = _bind_record(monkeypatch, tmp_path, server, lambda c: IO.fetch_peaks(c, SIDS[0]))
    out = tmp_path / "o"
    # the recording's own steering switches: the test session's no-universe dir
    env = _offline_env(out, PEAKY_REPLAY_DIR=str(rec), PEAKY_LISTS_DIR=str(tmp_path / "no-lists"),
                       PEAKY_UNIVERSE_DIR=os.environ["PEAKY_UNIVERSE_DIR"])
    run = tmp_path / "run-hup"
    p = subprocess.Popen([sys.executable, "-c", _KILL_CHILD, str(run)], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    assert line.startswith("STATE"), line + p.stderr.read()
    state = line.split(" ", 1)[1].strip()
    time.sleep(1.0)
    p.send_signal(signal.SIGHUP)
    p.communicate(timeout=60)
    assert p.returncode == -signal.SIGHUP
    assert (run / RP.STOPPED_MARKER).is_file() and "SIGHUP" in (run / RP.STOPPED_MARKER).read_text()
    assert not os.path.exists(state)


# --------------------------------------------------------------------------- #
# a process records one run (and replays one)
# --------------------------------------------------------------------------- #
def _outcome_run(tmp_path, outcome: str, name: str, kept: dict | None = None):
    """A run_batch-like entry: connect, read one answer, then end as `outcome` (finished: binds its
    run folder and finishes; failed: an ordinary error; stopped: KeyboardInterrupt), both before the
    run folder exists. `kept` gets the client the run made."""
    @RP.capture_args
    def fake_run(*, sid):
        c = IO.connect()
        if kept is not None:
            kept["client"] = c
        IO.fetch_peaks(c, sid)
        if outcome == "failed":
            raise _Boom(sid)
        if outcome == "stopped":
            raise KeyboardInterrupt(sid)
        rd = tmp_path / name
        rd.mkdir()
        root = RP.bind_run_dir(str(rd), log=lambda *a: None)
        RP.finish_run(str(rd), log=lambda *a: None)
        return root
    return fake_run


def _end_first_run(tmp_path, outcome: str, kept: dict | None = None):
    run = _outcome_run(tmp_path, outcome, "run1", kept)
    if outcome == "finished":
        return run(sid=SIDS[0])
    with pytest.raises((_Boom, KeyboardInterrupt)):
        run(sid=SIDS[0])
    return None


def _files_under(base: Path) -> dict:
    """Every file under `base` but the disk cache, with its bytes."""
    return {str(p.relative_to(base)): p.read_bytes() for p in sorted(base.rglob("*"))
            if p.is_file() and "cache" not in p.relative_to(base).parts}


@pytest.mark.parametrize("spec", ["dir", "auto"])
@pytest.mark.parametrize("outcome", ["finished", "failed", "stopped"])
def test_a_process_records_one_run_whatever_became_of_the_first(server, tmp_path, monkeypatch, outcome, spec):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    monkeypatch.setenv(RP.ENV_RECORD, str(tmp_path / "rec1") if spec == "dir" else RP.RECORD_AUTO)
    _end_first_run(tmp_path, outcome)
    n = len(server.calls)
    # a later run is refused before it reads anything: into a fresh DIR, into auto, or by a bare connect()
    for later in (str(tmp_path / "rec2"), RP.RECORD_AUTO):
        monkeypatch.setenv(RP.ENV_RECORD, later)
        with pytest.raises(RP.RecordExists, match="a process records one run; start a new process"):
            _outcome_run(tmp_path, "finished", "run2")(sid=SIDS[1])
        with pytest.raises(RP.RecordExists, match="a process records one run"):
            IO.connect()
    assert len(server.calls) == n
    assert not (tmp_path / "rec2").exists() and not (tmp_path / "run2").exists()


@pytest.mark.parametrize("spec", ["dir", "auto"])
@pytest.mark.parametrize("outcome", ["finished", "failed", "stopped"])
def test_a_kept_client_of_an_ended_run_writes_into_no_record(server, tmp_path, monkeypatch, outcome, spec):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    monkeypatch.setenv(RP.ENV_RECORD, str(tmp_path / "rec1") if spec == "dir" else RP.RECORD_AUTO)
    kept: dict = {}
    _end_first_run(tmp_path, outcome, kept)
    c = kept["client"]
    before = _files_under(tmp_path)
    # the kept client still reads the server, and nothing it reads lands in any record
    assert len(IO.fetch_peaks(c, SIDS[1])) > 1
    assert c.samples.get(SIDS[2])["instrument_type"] == "orbitrap"
    c.ionization.list()
    IO.fetch_spectrum(c, SIDS[3], 100.0, 101.0)
    assert _files_under(tmp_path) == before


def test_a_client_kept_from_a_finished_run_records_nothing_more_and_is_refused_in_a_later_replay(
        server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    kept: dict = {}
    _end_first_run(tmp_path, "finished", kept)
    c = kept["client"]
    keys = _recorded_keys(rec)
    IO.fetch_peaks(c, SIDS[1])
    c.samples.get(SIDS[2])
    assert _recorded_keys(rec) == keys and not list(rec.glob("calls/samples.get/*"))
    # a later replay (of that very record) in this process is refused: a process that recorded does not
    # replay, and a read through the kept client says so; the server is not asked
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    n = len(server.calls)
    with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
        IO.fetch_peaks(c, SIDS[0])
    with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
        c.samples.get(SIDS[0])
    with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
        c.ionization
    with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
        IO.connect()
    assert len(server.calls) == n


def test_a_run_stopped_before_its_first_answer_leaves_nothing_a_later_run_records_into(
        server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))

    def stopped(sample_id):
        raise KeyboardInterrupt(sample_id)
    monkeypatch.setattr(server.samples, "get", stopped)

    @RP.capture_args
    def fake_run(*, sid):
        c = IO.connect()
        c.access_token                            # an attribute noted
        return c.samples.get(sid)                 # a signature noted, then stopped: no answer stored
    with pytest.raises(KeyboardInterrupt):
        fake_run(sid=SIDS[0])
    assert list(rec.glob("signatures/*.json")) and list(rec.glob("attrs/*.json"))
    assert not list(rec.glob("calls/*/*.meta.json"))
    monkeypatch.undo()
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    # the next run of this process is refused
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        _outcome_run(tmp_path, "finished", "run2")(sid=SIDS[1])
    # so is a new process recording into the DIR: the stopped run's files are not a place to add to
    RP._reset_process_state_for_tests()
    with pytest.raises(RP.RecordExists):
        _outcome_run(tmp_path, "finished", "run3")(sid=SIDS[1])
    assert not (tmp_path / "run3").exists()
    # and a strict replay of it is refused: its attrs / signatures are never served
    monkeypatch.delenv(RP.ENV_RECORD)
    RP._reset_process_state_for_tests()
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    with pytest.raises(RP.ReplayRefused, match="failed"):
        IO.connect()


def test_a_dir_holding_record_files_without_a_header_is_refused(server, tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    (rec / "attrs").mkdir(parents=True)
    (rec / "attrs" / "samples.json").write_text("{}")
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    with pytest.raises(RP.RecordExists, match="no RECORD.json"):
        IO.connect()


def test_a_process_replays_one_run(recorded_batch, tmp_path, monkeypatch):
    rec = recorded_batch.run_dir / "replay"
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")               # the fake entry's arguments are not the record's

    @RP.capture_args
    def fake_run(**kw):
        return IO.connect()
    c = fake_run(batch=BATCH)
    with pytest.raises(RP.ReplayRefused, match="a process replays one run"):
        fake_run(batch=BATCH)
    # the ended replay's client is spent: it serves nothing more, lenient or not
    with pytest.raises(RP.ReplayMiss, match="ended"):
        IO.fetch_peaks(c, SIDS[0])


def test_peaky_replay_runs_once_per_process(tmp_path, monkeypatch):
    from peaky import pipeline as PL
    run_dir = tmp_path / "src"
    run_dir.mkdir()
    _legacy_record(run_dir / "replay", "peaky-replay/1", {"key": "S1"},
                   **{"input.run_args": {"fn": "x", "kwargs": {"batch": "b"}}})

    class Ran(Exception):
        pass

    import functools

    @functools.wraps(PL.run_batch)
    def fake(**kw):
        raise Ran()
    monkeypatch.setattr(PL, "run_batch", fake)
    with pytest.raises(RP.ReplayRefused, match="recorded environment"):     # refused before it ran: not spent
        RP.replay_run(str(run_dir), log=lambda *a: None)
    with pytest.raises(Ran):
        RP.replay_run(str(run_dir), lenient=True, log=lambda *a: None)
    with pytest.raises(RP.ReplayRefused, match="a process replays one run"):
        RP.replay_run(str(run_dir), lenient=True, log=lambda *a: None)


def test_no_corroborate_source_is_one_form_to_the_argument_check(recorded_batch, tmp_path, monkeypatch):
    from peaky import pipeline as PL
    for i, recorded in enumerate((None, [], set())):
        RP._reset_process_state_for_tests()
        rec = _record_with_run_args(recorded_batch.run_dir / "replay", tmp_path / f"r{i}", corroborate=recorded)
        monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
        RP._apply_environment(RP.Store(rec), str(tmp_path), [])
        kw = dict(RP.load_run_args(rec)["kwargs"])
        kw.update(base_out=str(tmp_path / "out"), n_jobs=2, log=lambda *a, **k: None)
        for now in (None, [], set(), (), frozenset()):
            RP.check_run_arguments(PL.run_batch, (), {**kw, "corroborate": now})
        kw.pop("corroborate", None)
        RP.check_run_arguments(PL.run_batch, (), kw)                  # not given at all
        assert RP.replay_client_from_env()._rt.n_miss == 0, recorded


# --------------------------------------------------------------------------- #
# an ended run's record takes no more writes, from any process; one role per process
# --------------------------------------------------------------------------- #
_LATE_CHILD = r"""
from peaky.io import replay as RP


class Late:
    marker = "late-attr"

    def ping(self, x):
        return {"late": x}


c = RP.maybe_record(Late())
print(type(c).__name__, flush=True)
print(c.ping("late-answer"), c.marker, c.ping("late-again"), flush=True)
"""


def _ended_bound_run(tmp_path, monkeypatch, spec: str, outcome: str) -> Path:
    """A run that binds its run folder, reads one answer, then ends as `outcome`. Its record dir."""
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    monkeypatch.setenv(RP.ENV_RECORD, str(tmp_path / "rec1") if spec == "dir" else RP.RECORD_AUTO)
    out: dict = {}

    @RP.capture_args
    def fake_run(*, sid):
        c = IO.connect()
        IO.fetch_peaks(c, sid)
        rd = tmp_path / "run1"
        rd.mkdir()
        out["root"] = RP.bind_run_dir(str(rd), log=lambda *a: None)
        if outcome == "failed":
            raise _Boom(sid)
        if outcome == "stopped":
            raise KeyboardInterrupt(sid)
        RP.finish_run(str(rd), log=lambda *a: None)
    if outcome == "finished":
        fake_run(sid=SIDS[0])
    else:
        with pytest.raises((_Boom, KeyboardInterrupt)):
            fake_run(sid=SIDS[0])
    return Path(out["root"])


@pytest.mark.parametrize("spec", ["dir", "auto"])
@pytest.mark.parametrize("outcome", ["finished", "failed", "stopped"])
def test_a_child_started_after_the_run_ended_writes_nothing_into_its_record(server, tmp_path, monkeypatch,
                                                                            spec, outcome):
    root = _ended_bound_run(tmp_path, monkeypatch, spec, outcome)
    before = _files_under(root)
    # a real child of the run's process, started after the run ended: it inherits the record dir and
    # the session, so its connect() records -- into nothing
    env = {k: v for k, v in os.environ.items() if not k.startswith("MASCOPE_")}
    env.update({"PYTHONPATH": str(ROOT), RP.ENV_RECORD: str(root),
                RP.ENV_RECORD_SESSION: os.environ[RP.ENV_RECORD_SESSION]})
    p = subprocess.run([sys.executable, "-c", _LATE_CHILD], env=env, capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("RecordingClient") and "late-answer" in p.stdout and "late-again" in p.stdout
    assert _files_under(root) == before
    said = [ln for ln in p.stderr.splitlines() if "not written" in ln]
    assert len(said) == 1 and "ended" in said[0], p.stderr
    head = json.loads((root / "RECORD.json").read_text())   # the run's end, in its header (under its hash)
    assert str(head.get("ended", "")).startswith(outcome), head


def test_a_call_in_flight_when_the_run_ends_writes_nothing_into_its_record(server, tmp_path, monkeypatch):
    import threading
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    release = threading.Event()
    entered = {"get": threading.Event(), "get_peaks": threading.Event()}
    real_get, real_peaks = server.samples.get, server.samples.get_peaks

    def slow_get(sample_id):
        entered["get"].set()
        release.wait(60)
        return real_get(sample_id)

    def slow_peaks(sample_id, **kw):
        entered["get_peaks"].set()
        release.wait(60)
        return real_peaks(sample_id, **kw)
    got: list = []

    @RP.capture_args
    def fake_run(*, sid):
        c = IO.connect()
        IO.fetch_peaks(c, sid)
        rd = tmp_path / "run1"
        rd.mkdir()
        RP.bind_run_dir(str(rd), log=lambda *a: None)
        monkeypatch.setattr(server.samples, "get", slow_get)
        monkeypatch.setattr(server.samples, "get_peaks", slow_peaks)
        # two reads in flight on threads of the run: a plain client call and a recorded io function
        ts = [threading.Thread(target=lambda: got.append(c.samples.get(SIDS[1]))),
              threading.Thread(target=lambda: got.append(IO.fetch_peaks(c, SIDS[2])))]
        for t in ts:
            t.start()
        assert all(e.wait(60) for e in entered.values())
        RP.finish_run(str(rd), log=lambda *a: None)
        return ts
    threads = fake_run(sid=SIDS[0])
    before = _files_under(rec)
    release.set()
    for t in threads:
        t.join(60)
    assert len(got) == 2                                  # the reads were answered by the server
    assert _files_under(rec) == before                    # and nothing of them landed in the record
    assert not list(rec.glob("calls/samples.get/*")) and SIDS[2] not in _recorded_keys(rec)


def test_a_process_that_recorded_does_not_replay_and_one_that_replayed_does_not_record(
        server, recorded_batch, tmp_path, monkeypatch):
    from peaky import pipeline as PL
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    IO.fetch_peaks(IO.connect(), SIDS[0])
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    n = len(server.calls)

    @RP.capture_args
    def fake_run(**kw):
        return IO.connect()

    class Ran(Exception):
        pass

    import functools

    @functools.wraps(PL.run_batch)
    def never(**kw):
        raise Ran()
    monkeypatch.setattr(PL, "run_batch", never)
    for attempt in (IO.connect, lambda: fake_run(batch=BATCH),
                    lambda: RP.replay_run(str(recorded_batch.run_dir), lenient=True, log=lambda *a: None)):
        with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
            attempt()
    assert len(server.calls) == n
    # the other way round: a process that replayed does not record
    RP._reset_process_state_for_tests()
    IO.fetch_peaks(IO.connect(), SIDS[0])                 # a replay (connect route)
    monkeypatch.delenv(RP.ENV_REPLAY)
    monkeypatch.setenv(RP.ENV_RECORD, str(tmp_path / "rec2"))
    for attempt in (IO.connect, lambda: fake_run(batch=BATCH)):
        with pytest.raises(RP.RecordExists, match="a process that replayed does not record"):
            attempt()
    assert len(server.calls) == n and not (tmp_path / "rec2").exists()


def test_a_connect_route_replay_is_the_processs_one_replay(recorded_batch, tmp_path, monkeypatch):
    from peaky import pipeline as PL
    rec = recorded_batch.run_dir / "replay"
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    monkeypatch.setenv(RP.ENV_LENIENT, "1")               # the fake entry's arguments are not the record's
    c = IO.connect()
    IO.fetch_peaks(c, SIDS[0])
    served = c._rt.n_served

    @RP.capture_args
    def fake_run(**kw):
        return IO.connect()

    class Ran(Exception):
        pass

    import functools

    @functools.wraps(PL.run_batch)
    def never(**kw):
        raise Ran()
    monkeypatch.setattr(PL, "run_batch", never)
    # a run replay after a connect() replay would count the connect()'s answers as its own: refused
    with pytest.raises(RP.ReplayRefused, match="a process replays one run"):
        fake_run(batch=BATCH)
    with pytest.raises(RP.ReplayRefused, match="a process replays one run"):
        RP.replay_run(str(recorded_batch.run_dir), lenient=True, log=lambda *a: None)
    # so is another record or mode through connect()
    monkeypatch.setenv(RP.ENV_LENIENT, "0")
    with pytest.raises(RP.ReplayRefused, match="a process replays one run"):
        IO.connect()
    monkeypatch.setenv(RP.ENV_LENIENT, "1")
    assert IO.connect()._rt is c._rt and c._rt.n_served == served
    # and after a run replay has ended, a connect() is not a fresh replay either
    RP._reset_process_state_for_tests()
    fake_run(batch=BATCH)
    with pytest.raises(RP.ReplayRefused, match="a process replays one run"):
        IO.connect()


def test_a_replay_starts_with_empty_module_caches_and_refuses_an_entry_from_before_it(
        server, tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_LOCAL_SCORING", "1")
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    c = IO.connect()
    IO.scoring_for_sample(c, SIDS[0], IO.fetch_peaks(c, SIDS[0]))
    assert SIDS[0] in IO._SCORING_CACHE                   # the recording run's server data, held in memory
    IO._SCORING_TREND[SIDS[0]] = "the recording run's trend"
    RP._reset_process_state_for_tests()                   # (tests: as a new process, whose module caches
    monkeypatch.delenv(RP.ENV_RECORD)                     # here still hold that data)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    # read under the replay before the replay began: refused, not served
    with pytest.raises(RP.ReplayCacheAccess):
        IO.scoring_for_sample(None, SIDS[0])
    with pytest.raises(RP.ReplayCacheAccess):
        IO.scoring_trend(SIDS[0])
    # the replay begins: the caches are emptied, and what it scores comes from its record
    r = IO.connect()
    assert SIDS[0] not in IO._SCORING_CACHE and IO.scoring_trend(SIDS[0]) is None
    sc = IO.scoring_for_sample(r, SIDS[0], IO.fetch_peaks(r, SIDS[0]))
    assert IO._SCORING_CACHE[SIDS[0]][0] is sc
    IO._SCORING_CACHE.pop(SIDS[0], None)


def test_a_kept_call_of_a_recording_client_is_refused_under_a_replay(server, tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    monkeypatch.setenv(RP.ENV_RECORD, str(rec))
    c = IO.connect()
    get = c.samples.get                                   # a bound call kept from the recording run
    assert isinstance(get, RP._RecCall)
    get(SIDS[0])
    before = _files_under(rec)
    monkeypatch.delenv(RP.ENV_RECORD)
    monkeypatch.setenv(RP.ENV_REPLAY, str(rec))
    n = len(server.calls)
    with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
        get(SIDS[0])
    with pytest.raises(RP.ReplayRefused, match="a process that recorded does not replay"):
        get(SIDS[1])
    assert len(server.calls) == n and _files_under(rec) == before


def test_a_recording_client_made_before_run_batch_is_adopted_into_its_record(server, tmp_path, monkeypatch):
    # as docs/REPLAY.md says: a connect() before the run begins the process's recording run, run_batch
    # enters it, and what the client read before the run is in the run's record
    monkeypatch.setenv("PEAKY_LISTS_DIR", str(tmp_path / "no-lists"))
    monkeypatch.setenv(RP.ENV_RECORD, RP.RECORD_AUTO)
    c = IO.connect()
    c.samples.get(SIDS[3])                                # an SDK read before the run

    @RP.capture_args
    def fake_run(*, sid):
        IO.fetch_peaks(IO.connect(), sid)
        rd = tmp_path / "run1"
        rd.mkdir()
        root = RP.bind_run_dir(str(rd), log=lambda *a: None)
        RP.finish_run(str(rd), log=lambda *a: None)
        return Path(root)
    root = fake_run(sid=SIDS[0])
    assert root.parent.name == "run1"
    got = [json.loads(m.read_text())["args"] for m in root.glob("calls/samples.get/*.meta.json")]
    assert any(SIDS[3] in json.dumps(a) for a in got), got
    assert SIDS[0] in _recorded_keys(root)
    with pytest.raises(RP.RecordExists, match="a process records one run"):
        IO.connect()                                      # after the run ended: a later recording


# --------------------------------------------------------------------------- the batch's HC0 worker state
def _hc0_dispatch(targets=(), associated=(), held=()):
    from peaky.batch import halclusters as HC
    tg = tuple(dict(mz=float(m), n_cl=2, n_br=2, set="Br2Cl2", score=0.62, n20=8) for m in targets)
    return HC.Dispatch(targets=tg, parents={}, res={"coef": 1.2e-7, "exponent": 1.65}, charge=1,
                       switches=HC.switches(), held=tuple(held), associated=tuple(associated))


def test_the_hc0_state_enters_the_key_only_with_a_target_before_the_associated_line_test(monkeypatch):
    """No entry (and the key it was) without a target before R4; an entry when the only target is associated
    or held; the dispatched target, the associated one and the switches each move the key."""
    from peaky.batch import halclusters as HC
    monkeypatch.delitem(sys.modules, "peaky.batch.halclusters")
    before = RP._call_digest("S1", (), {})                       # halclusters not imported: the key before HC0
    monkeypatch.setitem(sys.modules, "peaky.batch.halclusters", HC)
    try:
        HC.clear_table()
        assert "halclusters" not in RP._state_inputs("S1") and RP._call_digest("S1", (), {}) == before
        HC.set_table(_hc0_dispatch())                             # a dispatch list with nothing in it
        assert "halclusters" not in RP._state_inputs("S1") and RP._call_digest("S1", (), {}) == before
        HC.set_table(_hc0_dispatch(associated=(358.8961,)))       # the only target is associated (R4 on)
        assert "halclusters" in RP._state_inputs("S1")
        st = HC.replay_state()
        assert st["targets_before_R4"] == [358.8961] and st["associated"] == [358.8961] and st["held"] == []
        k_assoc = RP._call_digest("S1", (), {})
        assert k_assoc != before
        HC.set_table(_hc0_dispatch(held=(358.8961,)))             # held (R4 off): another state, another key
        assert RP._call_digest("S1", (), {}) not in (before, k_assoc)
        HC.set_table(_hc0_dispatch(targets=(438.822,), associated=(358.8961,)))
        k_both = RP._call_digest("S1", (), {})
        assert k_both not in (before, k_assoc)
        monkeypatch.setenv("PEAKY_HC0_TIER", "1")                 # the recorded switch state is part of it
        HC.set_table(_hc0_dispatch(targets=(438.822,), associated=(358.8961,)))
        assert RP._call_digest("S1", (), {}) != k_both
    finally:
        HC.clear_table()


def test_the_hc0_reference_path_changes_no_key(monkeypatch, tmp_path):
    from peaky.batch import halclusters as HC
    HC.set_table(_hc0_dispatch(targets=(438.822,)))
    try:
        k = RP._call_digest("S1", (), {})
        monkeypatch.setenv("PEAKY_HC0_REFERENCE", str(tmp_path / "reference.json"))
        assert RP._call_digest("S1", (), {}) == k
        HC.clear_table()
        k0 = RP._call_digest("S1", (), {})
        monkeypatch.delenv("PEAKY_HC0_REFERENCE")
        assert RP._call_digest("S1", (), {}) == k0
    finally:
        HC.clear_table()


def test_the_hc0_family_registered_but_not_inserted_changes_no_key():
    """A batch with no (b) target hands the worker no state: the key of a call is the key it had before the
    whole-cluster family existed, whatever the registry holds (a registered family is no argument of assign.run
    and no process state until a target is dispatched)."""
    from peaky.batch import halclusters as HC
    from peaky.chem import contexts as X
    HC.clear_table()
    k = RP._call_digest("S1", (), {"context": "ambient-air"})
    fam = dict(getattr(X, "CONTAMINANT_FAMILIES", {}) or {})
    assert "halclusters" not in RP._state_inputs("S1")
    assert RP._call_digest("S1", (), {"context": "ambient-air"}) == k
    assert dict(getattr(X, "CONTAMINANT_FAMILIES", {}) or {}) == fam
