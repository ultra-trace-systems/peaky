"""The HC0 stages in the batch pipeline (spec stage order S1, S2, S3b, S4, S6): the read over the coverage rule's
bright units, the (b) dispatch list handed to every worker, the interface and records written before the levels,
the envelope record, the run-key stamp after record_run, the batch_summary key; nothing on a TOF batch.

All data synthetic (naled-like / urea-like tags; invented ids and heights).

Run: pytest tests/test_hc0_pipeline.py -q
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys

import pytest

from peaky.batch import halclusters as HC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "topup"))
sys.path.insert(0, HERE)

import test_halclusters as T  # noqa: E402  (the synthetic HC0 series)
import topup_harness as H  # noqa: E402


def quiet(*a, **k):
    pass


def _naled_like_series():
    s = T.series([(T.NALED_LIKE, 200, ()), ("C11H18Cl2NOS", 150, ())])
    s["sample_item_id"] = [f"s{int(x):02d}" for x in s["sample_item_id"]]
    return s


def _units(s):
    from peaky.batch import sampling as SS
    from peaky.chem.resolution import Resolution
    rp = Resolution.from_dict(T.R)
    return SS.unit_ids(s, tol_ppm=6.0, resolution=rp), rp


def test_s1_reads_the_bright_units_and_installs_the_dispatch_list():
    from peaky.batch import assign_batch as AB
    from peaky.chem import profiles as P
    s = _naled_like_series()
    units, rp = _units(s)
    HC.clear_table()
    try:
        tab, rec = AB._hc0_read(s, units, s["signal_to_noise"].to_numpy(float), rp, P.resolve("Ur"), "orbitrap",
                                5.0, per_peak=True, trace_first=False, log=quiet)
        assert rec["ran"] and rec["lines"] == len(tab.lines) >= 2 and rec["switches"] == HC.switches()
        nmz = T.ion_mz(T.NALED_LIKE)
        assert any(abs(x - nmz) <= nmz * 1e-6 for x in rec["dispatched"])          # the target dispatched
        assert (tab.lines["unit"] != "").all()
        lines = HC.unit_lines(units, s["mz"], s["height"], s["signal_to_noise"], 5.0)
        assert set(tab.lines["mz"]) <= set(lines["unit_mz"])                        # every line is a unit centre
        st = HC.state()
        assert st is not None and [round(t["mz"], 4) for t in st.targets] == rec["dispatched"]
        # S2: the state crosses to a spawned worker (pickled initarg) and the initializer installs it
        st2 = pickle.loads(pickle.dumps(st))
        assert st2.targets == st.targets and set(st2.parents) == set(st.parents)
        HC.clear_table()
        AB._worker_init("ambient-air", [], {}, None, halc=st2)
        assert HC.state() is st2 and HC.target_at(nmz) is not None
        AB._worker_init("ambient-air", [], {}, None)                               # no target: no state
        assert HC.state() is None
    finally:
        HC.clear_table()


def test_s1_never_runs_on_a_tof_or_a_trace_first_batch_and_says_why_it_skipped():
    from peaky.batch import assign_batch as AB
    from peaky.chem import profiles as P
    s = _naled_like_series()
    units, rp = _units(s)
    sn = s["signal_to_noise"].to_numpy(float)
    assert AB._hc0_read(s, units, sn, rp, P.resolve("Ur"), "tof", 5.0, per_peak=True, trace_first=False,
                        log=quiet) == (None, None)
    assert AB._hc0_read(s, units, sn, rp, P.resolve("Ur"), "orbitrap", 5.0, per_peak=True, trace_first=True,
                        log=quiet) == (None, None)
    tab, rec = AB._hc0_read(s, None, sn, rp, P.resolve("Ur"), "orbitrap", 5.0, per_peak=False, trace_first=False,
                            log=quiet)
    assert tab is None and rec["ran"] is False and rec["skipped"] == "no per-peak series"
    tab, rec = AB._hc0_read(s.drop(columns="signal_to_noise"), units, sn, rp, P.resolve("Ur"), "orbitrap", 5.0,
                            per_peak=True, trace_first=False, log=quiet)
    assert tab is None and "signal_to_noise" in rec["skipped"]
    assert HC.state() is None


def test_reagent_lines_are_the_profiles_cluster_library():
    from peaky.chem import profiles as P
    from peaky.chem import reagents as RG
    ur = HC.reagent_line_mz(P.resolve("Ur"))
    assert ur and ur == sorted(m for _l, m, _f in RG.build_library("urea"))


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        t = H.build_pool()
        H.patch(t, mp.setattr)
        return H.run_pool(str(tmp_path_factory.mktemp("hc0_pool")), t, evidence_topup=False)
    finally:
        mp.undo()


def test_s3b_s4_s6_the_pool_writes_the_interface_records_and_its_run_key(pool):
    out = pool["out_dir"]
    hc = pool["summary"]["halclusters"]
    assert hc["ran"] and hc["version"] == HC.__version__ and hc["interface"]["written"]
    tdir = os.path.join(out, "tables")
    for f in ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv", "hc0_detail.csv",
              "hc0_row_detail.csv", "hc0_null_detail.csv", "envelope_record.csv"):
        assert os.path.isfile(os.path.join(tdir, f)), f
    side = json.load(open(os.path.join(tdir, "hc0_verdicts.json")))
    assert side["interface"] == HC.INTERFACE and side["builder"] == "in-run"
    assert side["run_token"] == HC.run_token(out) and side["switches"] == hc["switches"]
    assert side["g6"] == "not run"                                   # G6_PASSED holds no entry at this version
    man = os.path.join(out, "run_manifest.json")
    assert os.path.isfile(man)
    assert side["run_key"] == HC.legacy_key(json.load(open(man)))     # S6 after record_run


def test_nothing_of_hc0_runs_or_is_written_on_a_tof_pool(tmp_path, monkeypatch):
    t = H.build_pool()
    H.patch(t, monkeypatch.setattr)
    r = H.run_pool(str(tmp_path), t, evidence_topup=False, resolving_power=8_000)
    assert "halclusters" not in r["summary"]
    assert not [f for f in os.listdir(os.path.join(r["out_dir"], "tables"))
                if f.startswith("hc0_") or f == "envelope_record.csv"]
    assert HC.state() is None


def test_a_batch_that_raises_after_s1_leaves_no_hc0_worker_state(tmp_path, monkeypatch):
    """The worker HC0 state S1 installs is cleared when the run exits by ANY route, so a failed batch never
    leaves its targets to a later single-file run in the same process."""
    import numpy as np

    from peaky.batch import assign_batch as AB
    from peaky.batch import sampling as SS
    from peaky.chem import reference_ions as RIONS
    from tests.test_mass_axis import _run_offline
    from tests.test_massqc import _orbi_batch
    seen = {}

    def s1(*a, **k):                     # S1 installs a dispatch list with a target, as on a halogen batch
        HC.set_table(HC.build_table(T.series([(T.NALED_LIKE, 60, ())]), [T.ion_mz(T.NALED_LIKE)], resolution=T.R))
        seen["targets"] = HC.targets()
        return None, None

    def boom(*a, **k):
        raise RuntimeError("a stage after S1 failed")

    monkeypatch.setattr(AB, "_hc0_read", s1)
    monkeypatch.setattr(SS, "select_cover_samples", boom)
    HC.clear_table()
    try:
        with pytest.raises(RuntimeError, match="after S1"):
            _run_offline(_orbi_batch(np.random.default_rng(41), RIONS.nitrate()), tmp_path)
        assert seen["targets"]
        assert HC.targets() == () and HC.state() is None
    finally:
        HC.clear_table()


BAD_SWITCH = {"PEAKY_POOL_GATE_AREA": "yes"}


def test_a_switch_value_other_than_0_or_1_is_refused_once_at_run_start(tmp_path, monkeypatch):
    """An env switch set to anything but '0' / '1' is refused at the start of every batch entry point, before
    any work, with one message naming the variable and the allowed values."""
    from peaky import pipeline as PL
    from peaky.batch import assign_batch as AB
    with pytest.raises(ValueError, match=r"PEAKY_HC0_TIER='on'.*'0'.*'1'.*run start"):
        HC.check_switches({"PEAKY_HC0_TIER": "on"})
    assert HC.check_switches({}) == HC.switches({})
    for k, v in BAD_SWITCH.items():
        monkeypatch.setenv(k, v)
    called = []
    from peaky.io import io_mascope as IO
    monkeypatch.setattr(IO, "connect", lambda *a, **k: called.append("server") or None)
    monkeypatch.setattr(AB.SS, "select_cover_samples", lambda *a, **k: called.append("select"))
    msg = r"PEAKY_POOL_GATE_AREA='yes'.*run start"
    with pytest.raises(ValueError, match=msg):
        AB.run(peaks=None, batch="b", out_dir=str(tmp_path), log=quiet)
    with pytest.raises(ValueError, match=msg):
        PL.run_batch(batch="b", reagent="NO3", base_out=str(tmp_path), do_report=False, log=quiet)
    with pytest.raises(ValueError, match=msg):
        PL.run_pooled_batches(batches="b", reagent="NO3", base_out=str(tmp_path), do_report=False, log=quiet)
    assert called == [] and not any(tmp_path.iterdir())


def _stale_reference(tmp_path):
    """An invented reference stamped by another model generation (its nulls not comparable with this writer's)."""
    p = tmp_path / "stale_reference.json"
    p.write_text(json.dumps({"schema": HC.REFERENCE_SCHEMA, "builder_version": "9.9.9",
                             "model_generation": "hc0-model/1", "declared_switches": None,
                             "sets": [{"name": "A", "sample_ids": ["a"], "lines": {"mz": [100.5], "n_null": [4]},
                                       "pairs": {}}]}))
    return p


def test_a_stale_hc0_reference_is_refused_once_at_run_start(tmp_path, monkeypatch):
    """A PEAKY_HC0_REFERENCE built by another model generation stops every batch entry point at its start, before
    any work, with an HC0Error naming both generations -- not at S3b, where the finished batch would only log that
    the interface was not written. An unset or empty reference changes nothing; a current one passes."""
    from peaky import pipeline as PL
    from peaky.batch import assign_batch as AB
    (tmp_path / "ref").mkdir(exist_ok=True)
    stale = _stale_reference(tmp_path / "ref")
    gens = rf"hc0-model/1.*{re.escape(HC.MODEL_GENERATION)}"
    with pytest.raises(HC.HC0Error, match=gens):
        HC.check_switches({"PEAKY_HC0_REFERENCE": str(stale)})
    assert HC.check_switches({"PEAKY_HC0_REFERENCE": ""}) == HC.switches({})
    assert HC.check_switches({"PEAKY_HC0_REFERENCE": "  "}) == HC.switches({})
    with pytest.raises(HC.HC0Error, match="cannot be read as an HC0 reference"):
        HC.check_switches({"PEAKY_HC0_REFERENCE": str(tmp_path / "ref" / "missing.json")})
    cur = HC.Reference(sets=[HC.RefSet.from_json({"name": "A", "sample_ids": ["a"],
                                                  "lines": {"mz": [100.5], "n_null": [4]}, "pairs": {}})])
    cur.write(str(tmp_path / "ref" / "current.json"))
    assert HC.check_switches({"PEAKY_HC0_REFERENCE": str(tmp_path / "ref" / "current.json"),
                              "PEAKY_HC0_TIER": "1"}) == HC.switches({"PEAKY_HC0_TIER": "1"})
    monkeypatch.setenv("PEAKY_HC0_REFERENCE", str(stale))
    called = []
    from peaky.io import io_mascope as IO
    monkeypatch.setattr(IO, "connect", lambda *a, **k: called.append("server") or None)
    monkeypatch.setattr(AB.SS, "select_cover_samples", lambda *a, **k: called.append("select"))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(HC.HC0Error, match=gens):
        AB.run(peaks=None, batch="b", out_dir=str(out), log=quiet)
    with pytest.raises(HC.HC0Error, match=gens):
        PL.run_batch(batch="b", reagent="NO3", base_out=str(out), do_report=False, log=quiet)
    with pytest.raises(HC.HC0Error, match=gens):
        PL.run_pooled_batches(batches="b", reagent="NO3", base_out=str(out), do_report=False, log=quiet)
    assert called == [] and not any(out.iterdir())


def _garbled_references() -> dict:
    """Invented reference files the run-start check refuses with HC0Error: Reference.load refuses the file itself (not
    JSON, bytes that are not UTF-8 included; not an object; `sets` not a list of objects); check_reference turns the
    set read errors it catches into HC0Error too (KeyError: a set without a name; ValueError: columns of unequal
    length; TypeError: sample ids that are not iterable). Other malformed set content (sample ids as text or an
    object, a name that is not text, lines of another shape, switches as text) is not validated and is not here."""
    def cur(**over):
        b = {"schema": HC.REFERENCE_SCHEMA, "builder_version": HC.__version__, "model_generation": HC.MODEL_GENERATION,
             "declared_switches": None,
             "sets": [{"name": "A", "sample_ids": ["a"], "lines": {"mz": [100.5], "n_null": [4]}, "pairs": {}}]}
        b.update(over)
        return json.dumps(b).encode()
    good = {"name": "A", "sample_ids": ["a"], "lines": {"mz": [100.5], "n_null": [4]}, "pairs": {}}
    return {"not-json": b"{\"schema\": ", "not-utf8": b"{\"schema\": \"\xff\"}",
            "utf16-bom-then-not-json": b"\xff\xfe\x00{", "top-list": b"[1, 2]", "top-null": b"null",
            "top-number": b"5", "top-string": b"\"text\"", "sets-int": cur(sets=5), "sets-int-entry": cur(sets=[5]),
            "sets-null-entry": cur(sets=[None]), "sets-good-then-int": cur(sets=[good, 5]),
            "sets-empty-object": cur(sets={}),
            "set-no-name": cur(sets=[{"sample_ids": ["a"], "lines": {"mz": [100.5]}, "pairs": {}}]),
            "set-ragged-lines": cur(sets=[{"name": "A", "lines": {"mz": [100.5], "n_null": [4, 5]}, "pairs": {}}]),
            "set-ids-int": cur(sets=[{"name": "A", "sample_ids": 5, "lines": {}, "pairs": {}}])}


@pytest.mark.parametrize("name", list(_garbled_references()))
def test_h1b_fix3_a_garbled_hc0_reference_stops_the_run_at_its_start_with_hc0error(tmp_path, monkeypatch, name):
    """Each of these garbled PEAKY_HC0_REFERENCE files raises HC0Error at run start (check_reference, through
    check_switches and AB.run), before any work -- never a JSONDecodeError, UnicodeDecodeError, AttributeError,
    TypeError or KeyError."""
    from peaky.batch import assign_batch as AB
    (tmp_path / "ref").mkdir()
    p = tmp_path / "ref" / "garbled.json"
    p.write_bytes(_garbled_references()[name])
    with pytest.raises(HC.HC0Error, match="garbled.json"):
        HC.check_reference({"PEAKY_HC0_REFERENCE": str(p)})
    with pytest.raises(HC.HC0Error, match="garbled.json"):
        HC.check_switches({"PEAKY_HC0_REFERENCE": str(p)})
    monkeypatch.setenv("PEAKY_HC0_REFERENCE", str(p))
    called = []
    from peaky.io import io_mascope as IO
    monkeypatch.setattr(IO, "connect", lambda *a, **k: called.append("server") or None)
    monkeypatch.setattr(AB.SS, "select_cover_samples", lambda *a, **k: called.append("select"))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(HC.HC0Error, match="garbled.json"):
        AB.run(peaks=None, batch="b", out_dir=str(out), log=quiet)
    assert called == [] and not any(out.iterdir())


def test_s1_skip_and_error_branches_never_raise_on_a_bad_switch(monkeypatch):
    """S1 never fails a batch, even when a switch value is bad (its record names the value instead)."""
    from peaky.batch import assign_batch as AB
    from peaky.chem import profiles as P
    for k, v in BAD_SWITCH.items():
        monkeypatch.setenv(k, v)
    s = _naled_like_series()
    units, rp = _units(s)
    sn = s["signal_to_noise"].to_numpy(float)
    tab, rec = AB._hc0_read(s, None, sn, rp, P.resolve("Ur"), "orbitrap", 5.0, per_peak=False, trace_first=False,
                            log=quiet)
    assert tab is None and rec["skipped"] == "no per-peak series"
    assert rec["switches"]["gate_area"] == "invalid 'yes'" and rec["switches"]["vk"] == "0"
    tab, rec = AB._hc0_read(s, units, sn, rp, P.resolve("Ur"), "orbitrap", 5.0, per_peak=True, trace_first=False,
                            log=quiet)                     # build_table reads the switches: the error branch
    assert tab is None and "error" in rec and rec["switches"]["gate_area"] == "invalid 'yes'"
    assert HC.state() is None
