"""Relevel with the name universe and ``relevel --names-only``. A
synthetic finished run dir; a tiny local bundle built from invented entries; nothing reads the user's install."""
import hashlib
import json
import os

import pandas as pd
import pytest

from peaky.assignment import calfile as CF
from peaky.assignment.levels import universe as UV
from peaky.lists.universe import build as B
from peaky.lists.universe import schema as SCH
from peaky.reporting import run_identity as RID

ROLES_TOML = """
[rule]
show_source_names = true
"""


def _bundle(tmp_path, version="t.1"):
    base = SCH.load()
    roles = SCH.Roles({"rule": dict(base.rule, show_source_names=True),
                       "source": {"mascope_atmos_organics": base.sources["mascope_atmos_organics"]}})
    p = tmp_path / "entries.csv"
    p.write_text("source,library,formula,name,key,inchikey,acronym,role,radical,idx\n"
                 "mascope:atmospheric-organics,mascope,C17H5O11,test acid,,,,compound,False,0\n"
                 "mascope:atmospheric-organics,mascope,C17H7O11,isomer a,,,,compound,False,1\n"
                 "mascope:atmospheric-organics,mascope,C17H7O11,isomer b,,,,compound,False,2\n")
    ov = {"inputs": {"mascope_entries": {"path": str(p), "md5": B.md5_file(str(p))}}}
    out = tmp_path / "bundles" / version
    B.build(str(out), version=version, roles=roles, overlay=ov, log=lambda *a: None)
    rp = tmp_path / "roles.toml"
    rp.write_text("[meta]\nmerge = false\n\n" + roles.toml)      # a complete roles set, not merged
    return str(out), str(rp), roles


LEVEL_COLS = ["neutral_formula", "adduct", "evidence_level", "evidence", "would_lift", "competitors_left", "tags",
              "context", "context_source", "test_set", "claim", "split_pinned", "positive_fact", "rung_facts",
              "tag_kinds", "fact_kind", "fact_family", "formula_structures", "mz", "ion"]


def _run(tmp_path, name="run", summary=None):
    d = tmp_path / name
    (d / "tables").mkdir(parents=True)
    rows = [dict(neutral_formula="C17H5O11", adduct="[M-H]-", evidence_level="4b",
                 evidence="4b (split pinned, no positive fact) · ion: unique", would_lift="w4b", competitors_left="",
                 tags="", context="", context_source="", test_set="orbitrap", claim="neutral", split_pinned="True",
                 positive_fact="", rung_facts="", tag_kinds="", fact_kind="", fact_family="", formula_structures="",
                 mz="199.09758", ion="C17H4O11-"),
            dict(neutral_formula="C17H7O11", adduct="[M-H]-", evidence_level="4a",
                 evidence="4a (split measured) · ion: unique", would_lift="w4a", competitors_left="", tags="t",
                 context="", context_source="", test_set="orbitrap", claim="neutral", split_pinned="True",
                 positive_fact="split: 15N label", rung_facts="4a: 15N label", tag_kinds="", fact_kind="split: 15N label",
                 fact_family="split", formula_structures="", mz="185.08193", ion="C17H6O11-"),
            dict(neutral_formula="C17H9O11", adduct="[M-H]-", evidence_level="5a", evidence="5a · x", would_lift="w5a",
                 competitors_left="c", tags="", context="", context_source="", test_set="orbitrap", claim="tentative",
                 split_pinned="False", positive_fact="", rung_facts="", tag_kinds="", fact_kind="", fact_family="",
                 formula_structures="", mz="171.06628", ion="C17H8O11-")]
    pd.DataFrame(rows, columns=LEVEL_COLS).to_csv(d / "tables" / "evidence_levels.csv", index=False)
    pd.DataFrame([dict(mz=r["mz"], neutral_formula=r["neutral_formula"], adduct=r["adduct"], tier="Assigned",
                       evidence_level=r["evidence_level"]) for r in rows]).to_csv(d / "merged_ledger.csv", index=False)
    (d / "batch_summary.json").write_text(json.dumps(summary or {"evidence_levels": {}}))
    (d / "run_manifest.json").write_text(json.dumps({"created_utc": "2026-01-01T00:00:00", "code": {
        "package_version": "x", "git": {"commit": "abc"}}, "input": {"dataset": "d", "sample_ids": ["s1"]},
        "config": {"ppm": 1}}))
    return str(d)


def _hashes(d):
    out = {}
    for root, _dirs, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            out[os.path.relpath(p, d)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


@pytest.fixture(autouse=True)
def _reset_config():
    yield
    UV.configure()


def test_names_only_lifts_a_pinned_single_and_leaves_the_rest_byte_identical(tmp_path):
    bundle, rp, _roles = _bundle(tmp_path)
    run = _run(tmp_path)
    before = _hashes(run)
    out = str(tmp_path / "out")
    rec = CF.rename_run(run, out_dir=out, universe=bundle, universe_roles=rp, log=lambda *a: None)
    assert _hashes(run) == before                                 # the run dir is never written
    lv = pd.read_csv(os.path.join(out, "tables", "evidence_levels.csv"), dtype=str, keep_default_na=False)
    a = lv.set_index("neutral_formula")
    assert a.at["C17H5O11", "evidence_level"] == "3c" and a.at["C17H5O11", "rung_base"] == "4b"
    assert a.at["C17H7O11", "evidence_level"] == "4a" and a.at["C17H7O11", "universe_n"] == "2"
    old = pd.read_csv(os.path.join(run, "tables", "evidence_levels.csv"), dtype=str, keep_default_na=False)
    for nn in ("C17H7O11", "C17H9O11"):                             # rows the rule leaves alone: every old byte kept
        assert a.loc[nn, LEVEL_COLS[1:]].tolist() == old.set_index("neutral_formula").loc[nn, LEVEL_COLS[1:]].tolist()
    mt = pd.read_csv(os.path.join(out, "tables", "list_membership.csv"))
    assert list(mt.columns)[-2:] == ["mascope_atmos_organics", "universe_version"]
    summ = json.load(open(os.path.join(out, "batch_summary.json")))
    assert summ["universe"]["version"] == "t.1" and summ["relevel"]["mode"] == "names-only"
    assert rec["n_level_changed"] == 1 and rec["run_key"].startswith("L1:")


def test_t_i3_legacy_key_shared_by_the_copy_and_derived_from_written_in_the_out_dir_only(tmp_path):
    bundle, rp, _ = _bundle(tmp_path)
    run = _run(tmp_path)
    k0 = RID.run_key(run)
    out = str(tmp_path / "out")
    CF.rename_run(run, out_dir=out, universe=bundle, universe_roles=rp, log=lambda *a: None)
    assert RID.run_key_how(out) == (k0, "file") and not os.path.exists(os.path.join(run, RID.IDENTITY_FILE))
    assert json.load(open(os.path.join(out, RID.IDENTITY_FILE)))["derived_from"] == "legacy-manifest"
    # a relevel adding input.run_key to a manifest does not change the legacy key
    m = json.load(open(os.path.join(run, "run_manifest.json")))
    m["input"]["run_key"] = "anything"
    assert RID.legacy_key(m) == k0
    empty = tmp_path / "bare"
    empty.mkdir()
    with pytest.raises(RID.NoIdentity):
        RID.run_key(str(empty))


def test_t_i2_a_relevel_of_the_copy_keeps_the_key_and_chains_the_records(tmp_path):
    bundle, rp, _ = _bundle(tmp_path)
    run = _run(tmp_path)
    o1, o2 = str(tmp_path / "o1"), str(tmp_path / "o2")
    CF.rename_run(run, out_dir=o1, universe=bundle, universe_roles=rp, log=lambda *a: None)
    CF.rename_run(o1, out_dir=o2, universe=bundle, log=lambda *a: None)
    assert RID.run_key(o2) == RID.run_key(run)
    man = json.load(open(os.path.join(o2, "run_manifest.json")))
    assert len(man["relevel_chain"]) == 1 and man["root_run_key"] == RID.run_key(run)


def test_t_i5_recorded_roles_are_reapplied_and_damage_or_a_missing_version_refuses(tmp_path):
    bundle, rp, roles = _bundle(tmp_path)
    run = _run(tmp_path)
    o1 = str(tmp_path / "o1")
    CF.rename_run(run, out_dir=o1, universe=bundle, universe_roles=rp, log=lambda *a: None)
    s1 = json.load(open(os.path.join(o1, "batch_summary.json")))
    assert s1["universe"]["roles_sha256"] == roles.sha256
    # the recorded roles (show_source_names on) are reapplied without --universe-roles: the same levels
    o2 = str(tmp_path / "o2")
    CF.rename_run(o1, out_dir=o2, universe=bundle, log=lambda *a: None)
    a = pd.read_csv(os.path.join(o2, "tables", "evidence_levels.csv"), dtype=str, keep_default_na=False)
    assert a.set_index("neutral_formula").at["C17H5O11", "evidence_level"] == "3c"
    assert json.load(open(os.path.join(o2, "batch_summary.json")))["relevel"]["roles_how"] == "recorded"
    # damaged content
    bad = dict(s1, universe=dict(s1["universe"], roles_toml=s1["universe"]["roles_toml"] + "# x\n"))
    with pytest.raises(CF.CalibrationError, match="damaged"):
        CF.universe_for_relevel(bad, spec=bundle)
    # a sha without content
    sha_only = dict(s1, universe={k: v for k, v in s1["universe"].items() if k != "roles_toml"})
    with pytest.raises(CF.CalibrationError, match="without its content"):
        CF.universe_for_relevel(sha_only, spec=bundle)
    CF.universe_for_relevel(sha_only, spec=bundle, roles_path=rp)          # ... unless roles are given
    # the recorded version is not installed: refused unless --universe is given
    with pytest.raises(CF.CalibrationError, match="not installed"):
        CF.universe_for_relevel(s1)
    # recorded level options are reapplied, an override is recorded beside the recorded value
    s2 = dict(s1, level_options=dict(s1["level_options"], tof_3c_base="4b"))
    r = CF.universe_for_relevel(s2, spec=bundle, options={"tof_3c_base": "4a"})
    assert r["level_options"]["tof_3c_base"] == "4a"
    assert r["level_option_overrides"] == {"tof_3c_base": {"recorded": "4b", "now": "4a"}}


def test_a_relevel_refuses_universe_roles_that_break_the_licence_rule(tmp_path, monkeypatch):
    """`peaky relevel --universe-roles FILE` (calfile.universe_for_relevel -> levels.universe.configure): roles that
    would let a source's names out without its licence and evidence are refused before anything is levelled."""
    monkeypatch.setattr(UV, "CONFIG", dict(UV.CONFIG))
    bundle, _rp, _roles = _bundle(tmp_path)
    bad = tmp_path / "bad-roles.toml"
    bad.write_text('[source.mascope_atmos_organics]\nredistribute = "names"\n')
    with pytest.raises(CF.CalibrationError, match="mascope_atmos_organics.*licence"):
        CF.universe_for_relevel({"universe": None}, spec="none", roles_path=str(bad))
    with pytest.raises(CF.CalibrationError, match="mascope_atmos_organics.*licence"):
        CF.universe_for_relevel({"universe": None}, spec=bundle, roles_path=str(bad))


def test_a_run_with_no_universe_is_relevelled_on_the_roles_it_assigned_with(tmp_path, monkeypatch):
    """Nit: a run assigned with --universe-roles but no installed universe (universe null) recorded its roles only
    in list_roles.universe_roles: the relevel takes them from there (a sha alone refuses), not the defaults."""
    monkeypatch.setattr(UV, "CONFIG", dict(UV.CONFIG))
    bundle, rp, roles = _bundle(tmp_path)
    assert roles.sha256 != SCH.load().sha256
    summ = {"universe": None, "list_roles": {"preset": "on", "universe_roles": roles.as_record()}}
    r = CF.universe_for_relevel(summ, spec=bundle)
    assert r["roles_sha256"] == roles.sha256 and r["roles_how"] == "recorded"
    sha_only = {"universe": None, "list_roles": {"preset": "on", "universe_roles": {"roles_sha256": roles.sha256}}}
    with pytest.raises(CF.CalibrationError, match="without its content"):
        CF.universe_for_relevel(sha_only, spec=bundle)
    assert CF.universe_for_relevel({"universe": None}, spec=bundle)["roles_sha256"] == SCH.load().sha256


def test_a_full_relevel_levels_with_the_flagged_universe_roles_options_and_hc0_table(tmp_path, monkeypatch):
    """`peaky relevel RUN --universe --universe-roles --level-options --hc0-table` (a FULL relevel, relevel_run):
    every flag is in force when the levels are made -- not only recorded after them -- and a run's recorded roles
    and options are reapplied when no flag overrides them. The levels read the flagged bundle (universe_version)."""
    from peaky import cli
    from peaky.assignment import evidence as EV
    from tests.test_tier_calibration_input import _json as calibration_json
    from tests.test_tier_calibration_input import _run as finished_batch
    run = tmp_path / "run"
    finished_batch(run, monkeypatch)                    # no file calibrated: a lent window gives the pairs levels
    calibration_json(tmp_path, "cal.json")
    cal = str(tmp_path / "cal.json")
    bundle, rp, roles = _bundle(tmp_path)
    hc0 = tmp_path / "hc0"
    hc0.mkdir()
    seen = []
    level_source = EV.level_source

    def spy(src, *a, **k):
        seen.append({"spec": UV.CONFIG["spec"], "roles": getattr(UV.CONFIG["roles"], "sha256", None),
                     "options": dict(UV.CONFIG["options"] or {}), "hc0": getattr(src, "hc0_dir", None)})
        return level_source(src, *a, **k)

    monkeypatch.setattr(EV, "level_source", spy)
    UV.configure()                                                  # nothing in force before the relevel
    cli.main(["relevel", str(run), "--out", str(tmp_path / "rl"), "--tier-calibration", cal, "--universe", bundle,
              "--universe-roles", rp, "--level-options", "tof_3c_base=4b", "--hc0-table", str(hc0)])
    assert len(seen) == 1
    assert seen[0]["spec"] == bundle and seen[0]["roles"] == roles.sha256 and seen[0]["hc0"] == str(hc0)
    assert seen[0]["options"]["tof_3c_base"] == "4b"
    lv = pd.read_csv(tmp_path / "rl" / "tables" / "evidence_levels.csv", dtype=str, keep_default_na=False)
    assert len(lv) and set(lv["universe_version"]) == {"t.1"}
    summ = json.load(open(tmp_path / "rl" / "batch_summary.json"))
    assert summ["universe"]["version"] == "t.1" and summ["level_options"]["tof_3c_base"] == "4b"
    # a run that recorded its roles and options: reapplied as recorded (only the universe given)
    sp = run / "batch_summary.json"
    s0 = json.load(open(sp))
    json.dump(dict(s0, list_roles={"universe_roles": roles.as_record()}, level_options={"tof_3c_base": "4b"}),
              open(sp, "w"))
    seen.clear()
    UV.configure()
    cli.main(["relevel", str(run), "--out", str(tmp_path / "rl2"), "--tier-calibration", cal, "--universe", bundle])
    assert len(seen) == 1 and seen[0]["roles"] == roles.sha256 and seen[0]["options"]["tof_3c_base"] == "4b"
    assert seen[0]["spec"] == bundle and seen[0]["hc0"] is None


def test_names_only_reads_no_hc0_table_and_records_it_not_read(tmp_path, monkeypatch):
    """``relevel --names-only`` computes no levels and loads no HC0 table: a run whose own in-run table is keyed to
    another run (a full relevel raises on it) re-names, finishes, copies the table and records ``refused`` as
    "not read (names-only)" -- never a load refusal or an error from a load it did not do."""
    from peaky.assignment.levels import hc0 as HC0
    bundle, rp, _ = _bundle(tmp_path)
    run = _run(tmp_path)
    side = {"interface": "hc0-level/3", "builder": "in-run", "run_key": "L1:" + "0" * 64,
            "run_token": "0123abcd0123abcd", "untestable_as_pass": True, "g6": "not run"}
    with open(os.path.join(run, "tables", "hc0_verdicts.json"), "w") as fh:
        json.dump(side, fh)
    pd.DataFrame({"line_mz": ["301.98765"]}).to_csv(os.path.join(run, "tables", "hc0_verdicts.csv"), index=False)
    with pytest.raises(HC0.HC0Error, match="HC0 table of another run"):      # unloadable for this run
        HC0.load(run, RID.run_key(run))

    def no_load(*a, **kw):
        raise AssertionError("names-only loaded the HC0 table")

    monkeypatch.setattr(HC0, "load", no_load)
    monkeypatch.setattr(HC0, "Table", no_load)
    out = str(tmp_path / "out")
    rec = CF.rename_run(run, out_dir=out, universe=bundle, universe_roles=rp, log=lambda *a: None)
    sp = os.path.join(run, "tables", "hc0_verdicts.json")
    want = {"path": os.path.abspath(os.path.join(run, "tables")), "builder": "in-run", "from": "run dir",
            "sha256": hashlib.sha256(open(sp, "rb").read()).hexdigest(), "refused": "not read (names-only)"}
    assert rec["hc0"] == want and CF.HC0_NOT_READ_NAMES_ONLY == want["refused"]
    assert json.load(open(os.path.join(out, "batch_summary.json")))["relevel"]["hc0"] == want
    assert json.load(open(os.path.join(out, "run_manifest.json")))["relevel"]["hc0"] == want
    assert os.path.isfile(os.path.join(out, "tables", "hc0_verdicts.json"))


def test_a_relevel_lists_every_level_option_the_run_did_not_record_and_its_default(tmp_path):
    """A run recorded before a level option existed (its batch_summary level_options lack own_line_open and
    series_name_hold, say) is relevelled on today's defaults: the relevel record (batch_summary relevel, the
    manifest's relevel block) lists every such option with the default it took (level_options_defaulted), and the
    relevel logs it. An option the run recorded or the relevel was given is not listed."""
    from peaky.assignment.levels import naming as NM
    bundle, rp, _roles = _bundle(tmp_path)
    old = {k: v for k, v in NM.LEVEL_OPTIONS_DEFAULT.items() if k not in ("own_line_open", "series_name_hold")}
    run = _run(tmp_path, summary={"evidence_levels": {}, "level_options": old})
    logs = []
    out = str(tmp_path / "out")
    rec = CF.rename_run(run, out_dir=out, universe=bundle, universe_roles=rp, log=logs.append)
    want = {"own_line_open": "on", "series_name_hold": "on"}
    assert rec["level_options_defaulted"] == want
    summ = json.load(open(os.path.join(out, "batch_summary.json")))
    assert summ["relevel"]["level_options_defaulted"] == want
    assert summ["level_options"]["own_line_open"] == "on" and summ["level_options"]["series_name_hold"] == "on"
    man = json.load(open(os.path.join(out, "run_manifest.json")))
    assert man["relevel"]["level_options_defaulted"] == want
    assert "[relevel] level option(s) the run did not record, read at the default: own_line_open=on, " \
           "series_name_hold=on" in logs
    # given on the command line: not defaulted
    r = CF.universe_for_relevel({"level_options": old}, spec=bundle, options={"series_name_hold": "off"})
    assert r["level_options_defaulted"] == {"own_line_open": "on"}
    # a run that recorded every option: nothing listed, no log line
    r = CF.universe_for_relevel({"level_options": dict(NM.LEVEL_OPTIONS_DEFAULT)}, spec=bundle)
    assert r["level_options_defaulted"] == {}
    logs2 = []
    CF._log_defaulted(r, logs2.append)
    assert logs2 == []
    # a run with no level_options record at all: every option is listed
    assert CF.universe_for_relevel({}, spec=bundle)["level_options_defaulted"] == dict(
        sorted(NM.LEVEL_OPTIONS_DEFAULT.items()))
