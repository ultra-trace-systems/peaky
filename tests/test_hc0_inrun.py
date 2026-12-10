"""The in-run levels read the run's own HC0 table (§4.5): load_in_run's token rule on the writer's own output,
level_batch(hc0=) -> source_from_frames' hc0_table -> hc0_of, the batch hands S3b's table to its levels (S5),
g6 'passed' only for an exact (version, switches) entry of G6_PASSED, the run-key stamp hands the table to the
relevel's keyed load, and the relevel records the sha256 of a run-dir table as well as of --hc0-table. Synthetic
series (biocide-like Cl2), the top-up harness pool."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import hc0 as HC0L
from peaky.assignment.levels import source as SRC
from peaky.batch import halclusters as HC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "topup"))
sys.path.insert(0, HERE)

import test_halclusters as T  # noqa: E402
import topup_harness as H  # noqa: E402


def quiet(*a, **k):
    pass


def _written(tmp_path, monkeypatch, env=None, reference=None):
    monkeypatch.delenv("PEAKY_HC0_REFERENCE", raising=False)
    t = T._biocide_cl2_table()
    merged = pd.DataFrame([T._row(T.ion_mz(T.BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")])
    live = HC.switches(env or {})
    HC.write_in_run(str(tmp_path), t, merged, sample_ids=["s1"], live=live, reference=reference, log=quiet)
    return os.path.join(str(tmp_path), "tables"), live


def test_load_in_run_reads_the_writers_own_table_by_its_token(tmp_path, monkeypatch):
    tdir, _ = _written(tmp_path, monkeypatch)
    Tb = HC0L.load_in_run(tdir, HC.run_token(str(tmp_path)))
    assert Tb.v3 and Tb.side["builder"] == "in-run" and Tb.side["run_key"] is None
    with pytest.raises(HC0L.HC0Error, match="token"):
        HC0L.load_in_run(tdir, HC.run_token(str(tmp_path / "elsewhere")))
    Tu = HC0L.load(str(tmp_path), None)                     # unstamped, no identity: refused, never keyed
    assert Tu.refusal("ignore").startswith("run has no identity")


def test_after_the_run_key_stamp_the_relevel_load_works(tmp_path, monkeypatch):
    tdir, _ = _written(tmp_path, monkeypatch)
    (tmp_path / "run_manifest.json").write_text(json.dumps({"input": {"batch_name": "b"}, "outputs": {}}))
    key = HC.stamp_run_key(str(tmp_path), log=quiet)
    assert key
    assert HC0L.load(str(tmp_path), key) is not None
    with pytest.raises(HC0L.HC0Error, match="stamped"):
        HC0L.load_in_run(tdir, HC.run_token(str(tmp_path)))


def test_g6_passed_only_for_an_exact_version_and_switch_entry(tmp_path, monkeypatch):
    live = HC.switches({})
    monkeypatch.setitem(HC.G6_PASSED, HC.__version__, dict(live))
    ref = HC.Reference(sets=[HC.set_from_table("ref1", ["r1"], T._biocide_cl2_table(), None, switches_=live)],
                       declared_switches=dict(live))       # a carried reference set
    tdir, _ = _written(tmp_path / "a", monkeypatch, reference=ref)
    assert json.load(open(os.path.join(tdir, "hc0_verdicts.json")))["g6"] == "passed"
    tdir, _ = _written(tmp_path / "b", monkeypatch, env={"PEAKY_HC0_TIER": "1"})
    side = json.load(open(os.path.join(tdir, "hc0_verdicts.json")))
    assert side["g6"] == "not run" and side["switches"]["tier"] == "1"
    Tb = HC0L.load_in_run(tdir, HC.run_token(str(tmp_path / "b")))
    assert Tb.refusal("require") == "g6" and Tb.refusal("ignore") == ""


def test_level_batch_hands_its_table_to_the_source(monkeypatch):
    seen = {}

    def fake(src, **kw):
        seen["src"] = src
        return pd.DataFrame()

    monkeypatch.setattr(SRC, "level_source", fake)
    marker = SimpleNamespace(name="an HC0 table")
    EV.level_batch({}, run_inputs=SRC.RunInputs(summary={}, merged=None, ts=None), hc0=marker)
    assert seen["src"].hc0_table is marker and SRC.hc0_of(seen["src"]) is marker
    EV.level_batch({}, run_inputs=SRC.RunInputs(summary={}, merged=None, ts=None))
    assert seen["src"].hc0_table is None and SRC.hc0_of(seen["src"]) is None


def test_the_relevel_records_the_sha_of_a_run_dir_table(tmp_path, monkeypatch):
    from peaky.assignment import calfile as CF
    run = tmp_path / "run"
    tdir, _ = _written(run, monkeypatch)
    out = tmp_path / "out"
    (out / "tables").mkdir(parents=True)
    rec = CF._relevel_tables(str(run), str(out), pd.DataFrame(columns=["neutral_formula"]), None, None,
                             hc0=HC0L.load(str(run), None), log=quiet)
    sp = os.path.join(tdir, "hc0_verdicts.json")
    assert rec["hc0"] == {"path": os.path.abspath(tdir), "builder": "in-run", "from": "run dir",
                          "sha256": hashlib.sha256(open(sp, "rb").read()).hexdigest(),
                          "refused": "run has no identity: the in-run HC0 table cannot be keyed to it"}
    assert "tables/hc0_verdicts.json" in rec["copied"]


def test_the_relevel_records_the_handed_tables_own_builder_and_a_null_refusal(tmp_path, monkeypatch):
    """--hc0-table: the record carries the sidecar's own builder (not 'retro' for any handed table), says it came
    from --hc0-table, and reads refused null for a table that loads (stamped with the run's key)."""
    import shutil

    from peaky.assignment import calfile as CF
    run = tmp_path / "run"
    tdir, _ = _written(run, monkeypatch)
    (run / "run_manifest.json").write_text(json.dumps({"input": {"batch_name": "b"}, "outputs": {}}))
    assert HC.stamp_run_key(str(run), log=quiet)
    handed = tmp_path / "handed"
    shutil.copytree(tdir, handed)
    out = tmp_path / "out"
    (out / "tables").mkdir(parents=True)
    from peaky.reporting import run_identity as RID
    key = RID.run_key(str(run))                      # the key levels.source.hc0_of loads the table with
    rec = CF._relevel_tables(str(run), str(out), pd.DataFrame(columns=["neutral_formula"]), None, str(handed),
                             hc0=HC0L.load(str(run), key, table_dir=str(handed)), log=quiet)
    sp = os.path.join(str(handed), "hc0_verdicts.json")
    assert rec["hc0"] == {"path": os.path.abspath(str(handed)), "builder": "in-run", "from": "--hc0-table",
                          "sha256": hashlib.sha256(open(sp, "rb").read()).hexdigest(), "refused": None}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    seen = {}
    real = EV.level_batch

    def spy(*a, **kw):
        seen["hc0"] = kw.get("hc0")
        return real(*a, **kw)

    try:
        t = H.build_pool()
        H.patch(t, mp.setattr)
        mp.setattr(EV, "level_batch", spy)
        r = H.run_pool(str(tmp_path_factory.mktemp("hc0_inrun")), t, evidence_topup=False)
    finally:
        mp.undo()
    r["seen"] = seen
    return r


def test_s5_the_batch_levels_read_the_in_run_table(pool):
    Tb = pool["seen"]["hc0"]
    assert isinstance(Tb, HC0L.Table) and Tb.v3 and Tb.side["builder"] == "in-run"
    assert Tb.side["run_token"] == HC.run_token(pool["out_dir"])
    assert Tb.refusal("require") == "g6"                       # not in G6_PASSED: nothing opens in-run


def _relevel(run, out):
    from peaky.assignment import calfile as CF
    return CF.relevel_run(str(run), None, out_dir=str(out), log=quiet)


def _levels(d):
    return open(os.path.join(str(d), "tables", "evidence_levels.csv"), "rb").read()


def _hc0_rec(d):
    """The relevel's written record of the HC0 table it read (batch_summary.json relevel.hc0)."""
    with open(os.path.join(str(d), "batch_summary.json")) as fh:
        return json.load(fh)["relevel"]["hc0"]


def test_k1_an_unkeyable_or_unstamped_in_run_table_is_refused_not_an_error(pool, tmp_path):
    """A relevel of a run dir without identity (no run_manifest.json, no run_identity.json) or with an unstamped
    in-run sidecar reads its in-run table as refused (the reason recorded, nothing opens), not as an error; its
    evidence levels equal the relevel of the keyed run and of the same run without any HC0 table. A key mismatch
    still raises."""
    import shutil
    keyed = tmp_path / "keyed"
    shutil.copytree(pool["out_dir"], keyed)
    base = _levels(tmp_path / "rl_keyed") if _relevel(keyed, tmp_path / "rl_keyed") is not None else None
    notab = tmp_path / "notab"
    shutil.copytree(pool["out_dir"], notab)
    for f in ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv"):
        (notab / "tables" / f).unlink()
    _relevel(notab, tmp_path / "rl_notab")
    assert _levels(tmp_path / "rl_notab") == base
    # (a) no identity: the S6-stamped sidecar cannot be keyed to the run
    noid = tmp_path / "noid"
    shutil.copytree(pool["out_dir"], noid)
    (noid / "run_manifest.json").unlink()
    assert not (noid / "run_identity.json").exists()
    _relevel(noid, tmp_path / "rl_noid")
    assert _levels(tmp_path / "rl_noid") == base
    assert _hc0_rec(tmp_path / "rl_noid")["refused"] == "run has no identity: the in-run HC0 table cannot be keyed to it"
    assert _hc0_rec(tmp_path / "rl_keyed")["refused"] is None
    Tb = HC0L.load(str(noid), None)
    assert Tb is not None and Tb.refusal("ignore").startswith("run has no identity")
    assert Tb.record["refused"] == Tb.refusal("require")
    # (b) unstamped: the run has a key but its in-run sidecar was never stamped
    uns = tmp_path / "unstamped"
    shutil.copytree(pool["out_dir"], uns)
    sp = uns / "tables" / "hc0_verdicts.json"
    side = json.loads(sp.read_text())
    assert side["builder"] == "in-run" and side["run_key"]
    side["run_key"] = None
    sp.write_text(json.dumps(side))
    _relevel(uns, tmp_path / "rl_unstamped")
    assert _levels(tmp_path / "rl_unstamped") == base
    assert _hc0_rec(tmp_path / "rl_unstamped")["refused"] == "in-run HC0 table not stamped with the run key"
    from peaky.reporting import run_identity as RID
    assert HC0L.load(str(uns), RID.run_key(str(uns))).refusal("ignore").startswith("in-run HC0 table not stamped")
    # a real key mismatch keeps raising
    side["run_key"] = "L1:" + "0" * 64
    sp.write_text(json.dumps(side))
    with pytest.raises(HC0L.HC0Error, match="another run"):
        HC0L.load(str(uns), RID.run_key(str(uns)))


def _hc0_files(src_dir, dst_dir, **side_kw):
    """A copy of the three HC0 files of ``src_dir`` in ``dst_dir``, the sidecar updated by ``side_kw``."""
    import shutil
    os.makedirs(dst_dir, exist_ok=True)
    for f in ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv"):
        if os.path.isfile(os.path.join(src_dir, f)):
            shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    sp = os.path.join(dst_dir, "hc0_verdicts.json")
    side = json.load(open(sp))
    side.update(side_kw)
    with open(sp, "w") as fh:
        json.dump(side, fh)


def test_the_relevel_record_is_the_table_the_levels_loaded(pool, tmp_path, monkeypatch):
    """The full relevel loads the HC0 table once (levels.source.hc0_of) and its record's ``refused`` is that table's
    load refusal: a table handed by --hc0-table, keyed to the run and loading refused ``untestable_as_pass`` beside the
    run's own table that loads clean, is recorded refused; the run's own table recorded null; a handed keyed table on
    a run with no own table recorded null, from --hc0-table. The written record equals the returned one."""
    import shutil
    seen, loads = [], []
    real_load, real_of = HC0L.load, SRC.hc0_of

    def load(*a, **kw):
        loads.append(real_load(*a, **kw))
        return loads[-1]

    def of(src):
        seen.append(real_of(src))
        return seen[-1]

    monkeypatch.setattr(HC0L, "load", load)
    monkeypatch.setattr(SRC, "hc0_of", of)
    keyed = tmp_path / "keyed"
    shutil.copytree(pool["out_dir"], keyed)
    own = json.load(open(keyed / "tables" / "hc0_verdicts.json"))
    assert own["run_key"] and own.get("untestable_as_pass")
    handed = tmp_path / "handed"
    _hc0_files(str(keyed / "tables"), str(handed), untestable_as_pass=False)
    cases = [("rl_handed", keyed, str(handed), "--hc0-table", "untestable_as_pass"),
             ("rl_own", keyed, None, "run dir", None)]
    notab = tmp_path / "notab"
    shutil.copytree(pool["out_dir"], notab)
    for f in ("hc0_verdicts.csv", "hc0_verdicts.json", "hc0_row_evidence.csv"):
        (notab / "tables" / f).unlink()
    cases.append(("rl_notab_handed", notab, str(tmp_path / "handed_keyed"), "--hc0-table", None))
    _hc0_files(str(keyed / "tables"), str(tmp_path / "handed_keyed"))
    from peaky.assignment import calfile as CF
    for name, run, table, frm, refused in cases:
        seen.clear()
        loads.clear()
        rec = CF.relevel_run(str(run), None, out_dir=str(tmp_path / name), log=quiet, hc0_table=table)
        assert len(seen) == 1 and len(loads) == 1 and seen[0] is loads[0], name      # one load, by the levels
        used = seen[0]
        assert isinstance(used, HC0L.Table) and (used.refused or None) == refused, name
        assert rec["hc0"]["refused"] == refused and rec["hc0"]["from"] == frm, name
        assert rec["hc0"]["path"] == os.path.abspath(used.dir), name
        assert _hc0_rec(tmp_path / name) == rec["hc0"], name


def test_a_relevel_whose_levels_never_reach_the_hc0_step_records_not_read(tmp_path, monkeypatch):
    """A source the levels left before the HC0 step (no `hc0_read`) records ``refused`` as not read, never null
    (null: the table loaded)."""
    from peaky.assignment import calfile as CF
    assert CF._levels_hc0(SimpleNamespace()) == CF.HC0_NOT_READ_LEVELS
    marker = SimpleNamespace(refused="")
    assert CF._levels_hc0(SimpleNamespace(hc0_read=marker)) is marker
    assert CF._levels_hc0(SimpleNamespace(hc0_read=None)) is None
    run = tmp_path / "run"
    tdir, _ = _written(run, monkeypatch)
    out = tmp_path / "out"
    (out / "tables").mkdir(parents=True)
    rec = CF._relevel_tables(str(run), str(out), pd.DataFrame(columns=["neutral_formula"]), None, None,
                             hc0=CF.HC0_NOT_READ_LEVELS, log=quiet)
    assert rec["hc0"]["refused"] == "not read (the levels stopped before the HC0 step)"
    rec = CF._relevel_tables(str(run), str(out), pd.DataFrame(columns=["neutral_formula"]), None, None,
                             hc0=marker, log=quiet)
    assert rec["hc0"]["refused"] is None


def test_k6_g6_passes_only_on_a_route_basis_that_holds_a_reference_set(tmp_path, monkeypatch):
    """With an exact G6_PASSED entry, a run whose SP2 / V4 / A-class nulls stand on its own trials only (no
    PEAKY_HC0_REFERENCE: basis 'own') reads g6 'refused: no reference set' and opens nothing; a run that carries a
    reference set reads 'passed'. The basis is recorded in the sidecar (target_null / route_null)."""
    live = HC.switches({})
    monkeypatch.setitem(HC.G6_PASSED, HC.__version__, dict(live))
    assert HC.g6_status(live, basis="own") == "refused: no reference set"
    assert HC.g6_status(live, basis="none") == HC.g6_status(live) == "refused: no reference set"
    assert HC.g6_status(live, basis="carried") == HC.g6_status(live, basis="carried+own") == "passed"
    assert HC.g6_status(dict(live, tier="1"), basis="carried") == "not run"      # no entry: G6 has not run
    tdir, _ = _written(tmp_path / "own", monkeypatch)
    side = json.load(open(os.path.join(tdir, "hc0_verdicts.json")))
    assert side["g6"] == "refused: no reference set"
    assert side["target_null"]["basis"] == "own" and side["route_null"]["SP2_Cl"]["basis"] == "own"
    Tb = HC0L.load_in_run(tdir, HC.run_token(str(tmp_path / "own")))
    assert Tb.refusal("require") == "g6"
    ref = HC.Reference(sets=[HC.set_from_table("ref1", ["r1"], T._biocide_cl2_table(), None, switches_=live)],
                       declared_switches=dict(live))
    t = T._biocide_cl2_table()
    merged = pd.DataFrame([T._row(T.ion_mz(T.BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")])
    side = HC.write_in_run(str(tmp_path / "ref"), t, merged, sample_ids=["s1"], reference=ref, live=live,
                           log=quiet)["sidecar"]
    assert side["g6"] == "passed" and side["target_null"]["basis"] == "carried+own"
