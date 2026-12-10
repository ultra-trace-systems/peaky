"""Lists at assignment time: one switch. The five real
catalog ids; synthetic ledgers; no list content beyond the bundled catalog."""
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from peaky.assignment import reflists as RL
from peaky.assignment.passes import directors as D
from peaky.batch import episode_evidence as EE
from peaky.lists.universe import schema as SCH

CATALOG_IDS = ("contaminants_keller2008", "isoprene_ox_wennberg2018", "monoterpene_hom_kang2024",
               "norman_sle_s22_epacons", "norman_sle_s28_eubiocides")


def _cat():
    return RL.load_catalog(user_dir=None)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    # an empty value reads as unset; monkeypatch restores the environment (the CLI test sets these)
    for k in (RL.LIST_ROLES_ENV, "PEAKY_UNIVERSE", "PEAKY_UNIVERSE_ROLES", "PEAKY_LEVEL_OPTIONS"):
        monkeypatch.setenv(k, "")


# --------------------------------------------------------------------------- presets and parsing
def test_presets_and_the_getattr_default():
    assert RL.list_roles_of(SimpleNamespace(reflist_formulas=frozenset())) is RL.ROLES_ON
    off = RL.parse_list_roles("off")
    assert not (off.prior or off.exempt or off.rescue or off.rearbitrate) and off.registry_exempt and off.honour_never
    none = RL.parse_list_roles("none")
    assert not (none.registry_exempt or none.registry_commit) and none.honour_never
    parts = RL.parse_list_roles("prior=0,rescue=1")
    assert not parts.prior and parts.rescue and parts.honour_never and parts.preset == "parts:prior=0,rescue=1"


def test_the_process_switch_reaches_a_cfg_without_the_attribute(monkeypatch):
    monkeypatch.setenv(RL.LIST_ROLES_ENV, "off")
    assert RL.list_roles_of(SimpleNamespace()).preset == "off"


# --------------------------------------------------------------------------- off / none
def test_t_c1_off_the_exempt_set_is_the_registry_alone():
    lists = [_cat()["contaminants_keller2008"]]
    reg = D.known_formulas("negative", "ambient-air")
    on = EE.curated_exempt("ambient-air", lists, roles=RL.ROLES_ON)
    off = EE.curated_exempt("ambient-air", lists, roles=RL.parse_list_roles("off"))
    assert off == reg and on == reg | RL.prior_formulas(lists) and on != off


def test_t_c1_off_the_prior_and_the_rearbitration_set_are_off():
    from peaky.assignment.passes import core
    import inspect
    assert "list_roles_of(cfg).prior" in inspect.getsource(core)
    from peaky.assignment.passes import postprocess
    assert "list_roles_of(cfg).rearbitrate" in inspect.getsource(postprocess)


def test_t_c2_none_the_curated_set_is_empty_and_pass0_is_gated():
    cfg = SimpleNamespace(reflist_formulas=frozenset({"C10H16O4"}), list_roles=RL.parse_list_roles("none"))
    prof = SimpleNamespace(polarity="negative", label="ambient-air")
    assert D._run_curated(prof, cfg) == frozenset()
    from peaky.assignment import assign as A
    stage = next(s for s in A._STAGES if s.name == "pass0")
    assert stage.when(SimpleNamespace(cfg=cfg)) is False
    assert stage.when(SimpleNamespace(cfg=SimpleNamespace())) is True
    rescue = next(s for s in A._STAGES if s.name == "reflist_rescue")
    st = SimpleNamespace(cfg=cfg, reflists_active=[object()], reflists_acting=[object()])
    assert rescue.when(st) is False


# --------------------------------------------------------------------------- fail closed
def test_t_c3a_each_real_catalog_id_maps_to_exactly_one_source():
    roles = SCH.load()
    assert set(_cat()) >= set(CATALOG_IDS)
    for lid in CATALOG_IDS:
        assert RL.source_of_snapshot(lid, roles)


def test_t_c3b_kang_never_acts_and_an_unmapped_or_doubly_mapped_list_refuses():
    cat = _cat()
    lists = [cat[i] for i in CATALOG_IDS]
    for preset in ("on", "off", "none"):
        acting, rec = RL.acting(lists, None, RL.parse_list_roles(preset).honour_never)
        assert "monoterpene_hom_kang2024" not in [L.id for L in acting]
        assert {r["id"]: r["acts"] for r in rec}["monoterpene_hom_kang2024"] is False
    stray = SimpleNamespace(id="not_declared_anywhere")
    with pytest.raises(RL.ListRolesError, match="no source in sources.toml"):
        RL.acting([stray], None, True)
    two = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"s_dup": {"role": "none",
                                                                      "inputs": [{"snapshot": CATALOG_IDS[0]}]}}}))
    with pytest.raises(RL.ListRolesError, match="several sources"):
        RL.acting([cat[CATALOG_IDS[0]]], two, True)


def test_t_c3b_an_imported_list_declared_assign_only_acts():
    roles = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"s_mine": {"role": "none", "assign": "may",
                                                                         "inputs": [{"snapshot": "mine"}]}}}))
    acting, rec = RL.acting([SimpleNamespace(id="mine")], roles, True)
    assert len(acting) == 1 and rec == [{"id": "mine", "source": "s_mine", "acts": True}]


# --------------------------------------------------------------------------- offline re-judge
def test_t_c4_a_summary_without_list_roles_is_rejudged_as_legacy():
    cat = _cat()
    summ = {"context": "ambient-air", "reflists_context": {"active": [
        ["monoterpene_hom_kang2024", cat["monoterpene_hom_kang2024"].data_version, "x"]]}}
    legacy = EE.curated_exempt_from_summary(summ, cat)
    assert legacy >= RL.prior_formulas([cat["monoterpene_hom_kang2024"]])
    on = EE.curated_exempt_from_summary(dict(summ, list_roles=RL.ROLES_ON.record()), cat)
    assert on == D.known_formulas("negative", "ambient-air") and legacy != on


# --------------------------------------------------------------------------- count role, assign may
def test_t_c5_a_count_role_list_with_assign_may_acts_and_an_override_stops_it():
    cat = _cat()
    s22 = cat["norman_sle_s22_epacons"]
    assert [L.id for L in RL.acting([s22], None, True)[0]] == ["norman_sle_s22_epacons"]
    never = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"s22_epacons": {"assign": "never"}}}))
    assert RL.acting([s22], never, True)[0] == []


# --------------------------------------------------------------------------- legacy needs --reproduce
def test_t_c6_legacy_is_refused_on_a_new_run_and_parts_cannot_clear_honour_never():
    with pytest.raises(RL.ListRolesError, match="--reproduce"):
        RL.parse_list_roles("legacy")
    leg = RL.parse_list_roles("legacy", reproduce="L1:abc")
    assert leg.honour_never is False and leg.record()["reproduce"] == "L1:abc"
    for spec in ("honour_never=0", "rescue=1,honour_never=0", "honour_never=1"):
        with pytest.raises(RL.ListRolesError, match="cannot change honour_never"):
            RL.parse_list_roles(spec)


def test_t_c6_the_cli_refuses_legacy_without_reproduce_and_a_reproduce_of_a_v4_run(tmp_path, monkeypatch):
    from peaky import cli
    args = SimpleNamespace(list_roles="legacy", reproduce=None, universe=None, universe_roles=None,
                           level_options=None)
    with pytest.raises(SystemExit, match="--reproduce"):
        cli._apply_universe_flags(args)
    run = tmp_path / "run"
    run.mkdir()
    (run / "batch_summary.json").write_text('{"list_roles": {"preset": "on"}}')
    with pytest.raises(SystemExit, match="already records its list roles"):
        cli._apply_universe_flags(SimpleNamespace(list_roles="legacy", reproduce=str(run), universe=None,
                                                  universe_roles=None, level_options=None))
    old = tmp_path / "old"
    old.mkdir()
    (old / "batch_summary.json").write_text("{}")
    (old / "run_manifest.json").write_text('{"created_utc": "x", "input": {}, "config": {}}')
    cli._apply_universe_flags(SimpleNamespace(list_roles="legacy", reproduce=str(old), universe=None,
                                              universe_roles=None, level_options=None))
    assert os.environ[RL.LIST_ROLES_ENV].startswith("legacy|L1:")
    assert RL.list_roles_of(None).reproduce.startswith("L1:")


@pytest.mark.parametrize("spec", [None, "on", "off", "none", "prior=0"])
def test_reproduce_is_refused_without_list_roles_legacy(tmp_path, spec):
    """--reproduce names a pre-switch run, which only --list-roles legacy reproduces: without it (the default would
    run names only) or with any other preset the command stops, before it sets anything."""
    from peaky import cli
    old = tmp_path / "old"
    old.mkdir()
    (old / "batch_summary.json").write_text("{}")
    (old / "run_manifest.json").write_text('{"created_utc": "x", "input": {}, "config": {}}')
    os.environ.pop(RL.LIST_ROLES_ENV, None)
    with pytest.raises(SystemExit, match="--reproduce.*--list-roles legacy"):
        cli._apply_universe_flags(SimpleNamespace(list_roles=spec, reproduce=str(old), universe=None,
                                                  universe_roles=None, level_options=None))
    assert RL.LIST_ROLES_ENV not in os.environ


# --------------------------------------------------------------------------- roles as data: one source per run
def _never_s22():
    return SCH.Roles(SCH.merge(SCH.load().data, {"source": {"s22_epacons": {"assign": "never"}}}), how="flag")


@pytest.fixture
def _override(monkeypatch):
    """--universe-roles flipping S22 to assign = never, set as the CLI sets it (levels.universe.CONFIG)."""
    from peaky.assignment.levels import universe as UV
    monkeypatch.setitem(UV.CONFIG, "roles", _never_s22())
    return UV.CONFIG["roles"]


def test_an_override_reaches_the_per_file_and_the_batch_lists_alike(_override):
    """A --universe-roles reclassification acts per file (assign.run) AND in the batch's curated
    exempt set and its summary record -- one roles source, so the record says what acted."""
    from peaky.assignment import assign as A
    from peaky.batch import assign_batch as AB
    cat = _cat()
    s22 = cat["norman_sle_s22_epacons"]
    f22 = RL.prior_formulas([s22]) - D.known_formulas("negative", "ambient-air")
    assert f22
    assert RL.acting([s22], A._universe_roles(), True)[0] == []
    cfg = SimpleNamespace(list_roles=RL.ROLES_ON)
    assert not (AB._batch_curated("ambient-air", [s22], cfg) & f22)
    assert not (EE.curated_exempt("ambient-air", [s22], roles=RL.ROLES_ON) & f22)   # the default follows too
    rec = AB._list_roles_record([s22], cfg)
    assert rec["acting"] == [{"id": s22.id, "source": "s22_epacons", "acts": False}]
    assert rec["universe_roles"]["roles_sha256"] == _override.sha256


def test_the_batch_exempt_set_follows_the_switch(monkeypatch):
    """The batch anchor: --list-roles off keeps the registry alone, none keeps nothing."""
    from peaky.batch import assign_batch as AB
    lists = [_cat()["contaminants_keller2008"]]
    reg = D.known_formulas("negative", "ambient-air")
    on = AB._batch_curated("ambient-air", lists, SimpleNamespace(list_roles=RL.ROLES_ON))
    assert on == reg | RL.prior_formulas(lists)
    assert AB._batch_curated("ambient-air", lists, SimpleNamespace(list_roles=RL.parse_list_roles("off"))) == reg
    assert AB._batch_curated("ambient-air", lists, SimpleNamespace(list_roles=RL.parse_list_roles("none"))) == \
        frozenset()
    monkeypatch.setenv(RL.LIST_ROLES_ENV, "off")                  # what a batch worker inherits
    assert AB._batch_curated("ambient-air", lists, SimpleNamespace()) == reg


def test_the_batch_known_lock_runs_only_while_the_registry_commits(monkeypatch):
    from peaky.batch import assign_batch as AB
    calls = []
    monkeypatch.setattr(AB, "lock_known_species", lambda merged, pool, **kw: calls.append(kw) or {"locked": 0})
    for preset, ran in (("on", True), ("off", True), ("none", False)):
        calls.clear()
        out = AB._lock_known(None, [], SimpleNamespace(list_roles=RL.parse_list_roles(preset)), tol_ppm=2.0)
        assert bool(calls) is ran and (out == {"locked": 0} if ran else "skipped" in out), preset


def test_an_offline_rejudge_reads_the_runs_recorded_roles_not_todays():
    """curated_exempt_from_summary rebuilds the universe roles the run recorded (list_roles.universe_roles, else
    universe.roles_toml): a list the run's roles marked never stays out though the committed defaults let it act,
    and a damaged record refuses."""
    cat = _cat()
    s22 = cat["norman_sle_s22_epacons"]
    f22 = RL.prior_formulas([s22]) - D.known_formulas("negative", "ambient-air")
    base = {"context": "ambient-air", "reflists_context": {"active": [[s22.id, s22.data_version, "x"]]}}
    today = EE.curated_exempt_from_summary(dict(base, list_roles=RL.ROLES_ON.record()), cat)
    assert f22 <= today                                            # committed defaults: S22 acts
    never = _never_s22().as_record()
    lr = dict(RL.ROLES_ON.record(), universe_roles=never)
    assert not (EE.curated_exempt_from_summary(dict(base, list_roles=lr), cat) & f22)
    via_universe = dict(base, list_roles=RL.ROLES_ON.record(), universe={"version": "t", **never})
    assert not (EE.curated_exempt_from_summary(via_universe, cat) & f22)
    bad = dict(base, list_roles=dict(lr, universe_roles=dict(never, roles_sha256="0" * 64)))
    with pytest.raises(ValueError, match="damaged"):
        EE.curated_exempt_from_summary(bad, cat)


# --------------------------------------------------------------------------- further cases
_WORKER = """
import json
from peaky.assignment import reflists as RL
from peaky.assignment.levels import universe as UV
print(json.dumps([RL.roles_in_force().sha256, UV.CONFIG["spec"], UV.CONFIG["options"]]))
"""


def _worker_view():
    """What a spawned batch worker reads: a fresh interpreter importing levels.universe with this environment."""
    import json
    import subprocess
    import sys

    import peaky
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(peaky.__file__))))
    out = subprocess.run([sys.executable, "-c", _WORKER], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_universe_env_without_a_flag_the_parent_and_a_spawned_worker_agree(tmp_path, monkeypatch):
    """$PEAKY_UNIVERSE_ROLES / $PEAKY_UNIVERSE / $PEAKY_LEVEL_OPTIONS in the caller's environment and
    no flag: the CLI process and the batch workers it spawns (which re-read the environment at import) must run on
    the same roles, universe and options -- or -j1 and -jN would act on different lists."""
    from peaky import cli
    from peaky.assignment.levels import universe as UV
    toml = tmp_path / "roles_never.toml"
    toml.write_text(_never_s22().as_record()["roles_toml"])
    monkeypatch.setattr(UV, "CONFIG", dict(UV.CONFIG))
    no_flags = SimpleNamespace(list_roles=None, reproduce=None, universe=None, universe_roles=None,
                               level_options=None)
    for first in (None, SimpleNamespace(**dict(vars(no_flags), universe_roles=str(toml), universe="none",
                                                level_options="tof_3c_base=4b"))):
        monkeypatch.setenv(UV.ENV_ROLES, str(toml))
        monkeypatch.setenv(UV.ENV_SPEC, "none")
        monkeypatch.setenv(UV.ENV_OPTIONS, "tof_3c_base=4b")
        UV._from_env()                                       # as at import of a CLI process
        if first is not None:
            cli._apply_universe_flags(first)                 # an in-process driver's earlier run with the flags
        cli._apply_universe_flags(no_flags)
        parent = [RL.roles_in_force().sha256, UV.CONFIG["spec"], UV.CONFIG["options"]]
        assert _worker_view() == parent
        assert parent[0] == SCH.load().sha256                # the run with no flag is a run on the defaults
    # with the flag, both read it
    cli._apply_universe_flags(SimpleNamespace(**dict(vars(no_flags), universe_roles=str(toml))))
    assert _worker_view()[0] == RL.roles_in_force().sha256 == _never_s22().sha256


def test_an_env_driven_batch_records_the_override_with_no_cfg_list_roles(_override):
    """A batch whose roles come from the process (CONFIG read from the environment) and whose cfg carries no
    list_roles records the override and its acting lists, not the committed defaults."""
    from peaky.batch import assign_batch as AB
    s22 = _cat()["norman_sle_s22_epacons"]
    rec = AB._list_roles_record([s22], SimpleNamespace())
    assert rec["universe_roles"]["roles_sha256"] == _override.sha256
    assert rec["acting"] == [{"id": s22.id, "source": "s22_epacons", "acts": False}]


def test_the_summary_acting_record_follows_honour_never(_override):
    """Under --list-roles legacy (honour_never off) a never list acted, and the record says so."""
    from peaky.batch import assign_batch as AB
    s22 = _cat()["norman_sle_s22_epacons"]
    legacy = SimpleNamespace(list_roles=RL.parse_list_roles("legacy", reproduce="L1:x", new_run=False))
    assert AB._list_roles_record([s22], legacy)["acting"] == [{"id": s22.id, "source": "s22_epacons", "acts": True}]


def test_the_rejudge_prefers_the_assignment_record_over_the_universe_record():
    """On a relevelled copy ``universe.roles_toml`` holds the relevel's roles; the re-judge reads the roles the
    run assigned with (list_roles.universe_roles) when the summary carries both."""
    cat = _cat()
    s22 = cat["norman_sle_s22_epacons"]
    f22 = RL.prior_formulas([s22]) - D.known_formulas("negative", "ambient-air")
    base = {"context": "ambient-air", "reflists_context": {"active": [[s22.id, s22.data_version, "x"]]}}
    both = dict(base, list_roles=dict(RL.ROLES_ON.record(), universe_roles=_never_s22().as_record()),
                universe={"version": "t", **SCH.load().as_record()})
    assert not (EE.curated_exempt_from_summary(both, cat) & f22)
    flipped = dict(base, list_roles=dict(RL.ROLES_ON.record(), universe_roles=SCH.load().as_record()),
                   universe={"version": "t", **_never_s22().as_record()})
    assert f22 <= EE.curated_exempt_from_summary(flipped, cat)


def test_the_rejudge_refuses_a_roles_sha_without_its_content():
    """Nit: a summary that recorded only the roles' sha256 is refused (as relevel refuses), never silently re-judged
    on the roles in force."""
    cat = _cat()
    s22 = cat["norman_sle_s22_epacons"]
    base = {"context": "ambient-air", "reflists_context": {"active": [[s22.id, s22.data_version, "x"]]}}
    sha = {"roles_sha256": _never_s22().sha256}
    for summ in (dict(base, list_roles=dict(RL.ROLES_ON.record(), universe_roles=sha)),
                 dict(base, list_roles=RL.ROLES_ON.record(), universe={"version": "t", **sha})):
        with pytest.raises(ValueError, match="without its content"):
            EE.curated_exempt_from_summary(summ, cat)



# --------------------------------------------------------------------------- the CLI default: names only
def _no_flags(**kw):
    return SimpleNamespace(**{**dict(list_roles=None, reproduce=None, universe=None, universe_roles=None,
                                     level_options=None), **kw})


def test_a_new_cli_run_without_list_roles_is_names_only():
    """The default ("names only"): `peaky assign | batch | pool` without --list-roles runs with the
    `off` preset -- no list prior, exemption, rescue or re-arbitration; the pass-0 registry keeps its roles -- set
    in the environment the spawned workers inherit (each command's call: the test below)."""
    from peaky import cli
    cli._apply_universe_flags(_no_flags())
    assert os.environ[RL.LIST_ROLES_ENV] == RL.CLI_DEFAULT_LIST_ROLES == "off"
    r = RL.list_roles_of(None)
    assert r.preset == "off" and r.record()["parts"] == dict(prior=False, exempt=False, rescue=False,
                                                            rearbitrate=False, registry_exempt=True,
                                                            registry_commit=True)
    cli._apply_universe_flags(_no_flags(list_roles="on"))     # the switch stays for list-on runs
    assert RL.list_roles_of(None).preset == "on"


def test_a_command_without_the_switch_leaves_the_roles_alone():
    """`peaky relevel` (no --list-roles: it reads the run's recorded roles) never sets the assignment default."""
    from peaky import cli
    os.environ.pop(RL.LIST_ROLES_ENV, None)
    cli._apply_universe_flags(SimpleNamespace(universe=None, universe_roles=None, level_options=None))
    assert RL.LIST_ROLES_ENV not in os.environ and RL.list_roles_of(None) is RL.ROLES_ON


def test_a_library_caller_without_the_switch_reads_on_as_before():
    os.environ.pop(RL.LIST_ROLES_ENV, None)
    assert RL.list_roles_of(SimpleNamespace()) is RL.ROLES_ON


def test_peaky_pool_takes_the_universe_and_list_role_flags(monkeypatch):
    """The campaign rerun runs `peaky pool`: it takes --list-roles / --universe / --universe-roles /
    --level-options like `peaky batch`, and applies them (default names only) before any work."""
    from peaky import cli
    a = cli.build_parser().parse_args(["pool", "--batches", "x.*"])
    assert a.list_roles is None and a.universe is None and a.universe_roles is None and a.level_options is None
    a = cli.build_parser().parse_args(["pool", "--batches", "x.*", "--list-roles", "on", "--level-options",
                                       "tof_3c_base=4b"])
    assert (a.list_roles, a.level_options) == ("on", "tof_3c_base=4b")
    seen = []
    monkeypatch.setattr(cli, "_apply_universe_flags", lambda args: seen.append(args.list_roles))
    monkeypatch.setattr(cli, "_require_creds", lambda: (_ for _ in ()).throw(SystemExit("stop here")))
    with pytest.raises(SystemExit, match="stop here"):
        cli.cmd_pool(cli.build_parser().parse_args(["pool", "--batches", "x.*"]))
    assert seen == [None]


@pytest.mark.parametrize("argv, cmd", [(["batch", "--batch", "x"], "cmd_batch"),
                                       (["assign", "--sample-id", "s"], "cmd_assign"),
                                       (["pool", "--batches", "x.*"], "cmd_pool")])
def test_every_assignment_command_applies_the_flags_before_any_work(monkeypatch, argv, cmd):
    """`peaky batch | assign | pool` hand --list-roles (default names only) / --universe* / --level-options to the
    process before anything else runs (a command that dropped the call would run the library default 'on')."""
    from peaky import cli
    seen = []
    monkeypatch.setattr(cli, "_apply_universe_flags", lambda args: seen.append(("flags", args.list_roles)))
    monkeypatch.setattr(cli, "_require_creds", lambda: (seen.append(("creds",)),
                                                        (_ for _ in ()).throw(SystemExit("stop here"))))
    with pytest.raises(SystemExit, match="stop here"):
        getattr(cli, cmd)(cli.build_parser().parse_args(argv))
    assert seen == [("flags", None), ("creds",)]


def test_peaky_mcp_starts_its_runs_names_only_and_records_it(monkeypatch):
    """`peaky mcp`'s assign_sample / run_batch start NEW runs and the MCP tools take no --list-roles: they run the
    CLI default, names only, set in the server's environment (as `peaky assign | batch | pool` set it) -- every run
    and spawned worker reads it and records preset 'off'; an inherited switch does not reach them."""
    from peaky import cli, mcp_server
    from peaky.assignment import passes
    monkeypatch.setenv(RL.LIST_ROLES_ENV, "on")
    seen = {}
    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(mcp_server, "serve", lambda **kw: seen.update(
        env=os.environ.get(RL.LIST_ROLES_ENV), roles=RL.list_roles_of(passes.PassConfig())))
    cli.cmd_mcp(cli.build_parser().parse_args(["mcp", "--transport", "stdio"]))
    assert seen["env"] == RL.CLI_DEFAULT_LIST_ROLES == "off"
    assert seen["roles"].record()["preset"] == "off" and not (seen["roles"].prior or seen["roles"].rescue)
