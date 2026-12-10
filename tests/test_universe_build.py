"""The name universe's build, roles and repo hygiene. Synthetic or bundled inputs
only (the bundled catalog snapshots are part of the repo); invented source ids
(``s_lift`` ...) for anything not in the catalog. Nothing here reads the user's installed universe."""
import gzip
import json
import os
import re
import tomllib

import pytest

from peaky.assignment.levels import universe as UV
from peaky.lists.universe import build as B
from peaky.lists.universe import schema as SCH

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "peaky", "data", "universe")


def _only(sids, extra=None):
    """The committed roles restricted to ``sids`` (their tables as committed), plus ``extra`` tables."""
    base = tomllib.load(open(SCH.default_path(), "rb"))
    data = {"rule": base["rule"], "source": {s: base["source"][s] for s in sids}}
    for sid, tab in (extra or {}).items():
        data["source"][sid] = tab
    return SCH.Roles(data)


def _members(d):
    with gzip.open(os.path.join(d, "members.csv.gz"), "rt") as fh:
        import csv
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- Kang is kept
def test_kang_is_formula_only_in_the_committed_roles():
    r = SCH.load()
    k = r.sources["kang2024"]
    assert k["role"] == "record" and k["r2_extra"] is True and k["assign"] == "never"
    assert k["scope"] == "formula_only"


def test_kang_imported_through_peaky_snapshot_keeps_all_830_formulas(tmp_path):
    """Every Kang species carries only formula / conditions / radical: no name, no key. The no-name-no-key drop must
    not take them (scope formula_only), or the Kang membership column is all 0 and R2 via Kang is inert."""
    snap = json.load(open(os.path.join(REPO, "peaky", "data", "peaklists", "monoterpene_hom_kang2024.json")))
    want = {B.hill(s["formula"]) for s in snap["species"]}
    lock = B.build(str(tmp_path / "u"), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *a: None)
    ms = _members(tmp_path / "u")
    got = {m["formula"] for m in ms if m["source_id"] == "kang2024"}
    assert len(snap["species"]) == 830 and got == want and len(got) == len(want)
    assert all(m["scope"] == "formula_only" and m["cid"] == f"{m['formula']}|formula-only:kang2024" for m in ms)
    sj = json.load(open(tmp_path / "u" / "sources.json"))
    assert sj["sources"]["kang2024"]["refused"] == {} and sj["sources"]["kang2024"]["kept"] == 830
    assert lock["size"]["formulas"] == len(want)
    # membership and R2 read the kept members
    uv = UV.Universe.load(str(tmp_path / "u"), _only(["kang2024"]))
    f = sorted(want)[0]
    assert uv.hit(f).lists == ("kang2024",)


def test_a_formula_on_kang_adds_one_unnamed_compound_r2():
    """ATBC-type case on invented data: one lifting compound + the formula on Kang -> n = 2, no lift, r2 = kang."""
    roles = _only(["kang2024"], {"s_lift": {"role": "lift"}})
    uv = UV.Universe.from_members([("s_lift", "C20H34O8", "C20H34O8|AAAA", "test citrate", "compound"),
                                   ("kang2024", "C20H34O8", "C20H34O8|formula-only:kang2024", "", "formula_only")],
                                  roles)
    h = uv.hit("C20H34O8")
    assert h.evaluable and h.n == 2 and not h.lift and h.r2_from == "kang2024"
    assert "R2: on kang2024" in h.why()


# --------------------------------------------------------------------------- determinism, digests
def _overlay(tmp_path, rows):
    p = tmp_path / "entries.csv"
    p.write_text("source,library,formula,name,key,inchikey,acronym,role,radical,idx\n" + "\n".join(rows) + "\n")
    return {"inputs": {"mascope_entries": {"path": str(p), "md5": B.md5_file(str(p))}}}


def test_t_u1_same_inputs_same_bytes_and_a_digest_mismatch_refuses(tmp_path):
    roles = _only(["mascope_pfca", "kang2024"])
    ov = _overlay(tmp_path, ["mascope:perfluorocarboxylic-acids,mascope,C7H7F7O7,test acid A,,,,compound,False,0",
                             "mascope:perfluorocarboxylic-acids,mascope,C8H7F9O7,test acid B,,,,compound,False,1"])
    a = B.build(str(tmp_path / "a"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    b = B.build(str(tmp_path / "b"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    assert a["files"] == b["files"] and B.verify(str(tmp_path / "a")) == []
    ov["inputs"]["mascope_entries"]["md5"] = "0" * 32
    with pytest.raises(B.BuildError, match="md5"):
        B.build(str(tmp_path / "c"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)


# --------------------------------------------------------------------------- completeness, at load
def test_t_u2_a_missing_required_source_means_nothing_is_evaluated(tmp_path):
    roles = _only(["mascope_pfca", "s22_epacons"])
    ov = _overlay(tmp_path, ["mascope:perfluorocarboxylic-acids,mascope,C7H7F7O7,test acid,,,,compound,False,0"])
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    uv = UV.Universe.load(str(tmp_path / "u"), roles)
    assert uv.complete        # both present (s22 is the bundled snapshot)
    ov2 = {"inputs": {}}
    B.build(str(tmp_path / "v"), version="t.2", roles=roles, overlay=ov2, log=lambda *x: None)
    uv2 = UV.Universe.load(str(tmp_path / "v"), roles)
    assert not uv2.complete and uv2.absent == ["mascope_pfca"]
    h = uv2.hit("C7H7F7O7")
    assert not h.evaluable and "lacks mascope_pfca" in h.why_not_evaluated


def test_t_u2_a_missing_reserved_source_keeps_the_universe_complete(tmp_path):
    roles = _only(["kang2024"], {"s_res": {"role": "count", "status": "reserved", "importer": "dtxsid_list",
                                           "inputs": [{"file": "nope"}]}})
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay={}, log=lambda *x: None)
    assert UV.Universe.load(str(tmp_path / "u"), roles).complete


def test_should2_an_override_activating_a_reserved_absent_source_makes_it_incomplete(tmp_path):
    """Completeness is recomputed at load from the roles in force x sources.json: activating a source the build
    does not hold can never read as 'present but empty'."""
    roles = _only(["kang2024"], {"s_res": {"role": "count", "status": "reserved", "importer": "dtxsid_list",
                                           "inputs": [{"file": "nope"}]}})
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay={}, log=lambda *x: None)
    over = SCH.Roles(SCH.merge(roles.data, {"source": {"s_res": {"status": "active"}}}))
    uv = UV.Universe.load(str(tmp_path / "u"), over)
    assert not uv.complete and uv.absent == ["s_res"]


def test_should2_a_new_count_source_declared_by_override_is_absent_not_empty(tmp_path):
    roles = _only(["kang2024"])
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay={}, log=lambda *x: None)
    over = SCH.Roles(SCH.merge(roles.data, {"source": {"s_new": {"role": "count"}}}))
    uv = UV.Universe.load(str(tmp_path / "u"), over)
    assert not uv.complete and uv.absent == ["s_new"]


def test_should2_an_assign_only_declaration_never_breaks_completeness(tmp_path):
    roles = _only(["kang2024"])
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay={}, log=lambda *x: None)
    over = SCH.Roles(SCH.merge(roles.data, {"source": {"s_mine": {"role": "none", "inputs": [{"snapshot": "x"}]}}}))
    assert UV.Universe.load(str(tmp_path / "u"), over).complete


def test_should2_members_of_a_source_the_roles_do_not_know_fail_closed(tmp_path):
    roles = _only(["kang2024", "mascope_pfca"])
    ov = _overlay(tmp_path, ["mascope:perfluorocarboxylic-acids,mascope,C7H7F7O7,test acid,,,,compound,False,0"])
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    old = _only(["kang2024"])                 # an old run's recorded roles that never heard of mascope_pfca
    uv = UV.Universe.load(str(tmp_path / "u"), old)
    assert not uv.complete and uv.unknown == ["mascope_pfca"]
    assert "do not know: mascope_pfca" in uv.hit("C7H7F7O7").why_not_evaluated


# --------------------------------------------------------------------------- member drops under tag
def test_t_u2b_dropped_members_of_a_partial_source_gain_only_with_a_gap_tag():
    full = [("s_lift", "C9H10O2", "C9H10O2|A", "compound a", "compound"),
            ("s_count", "C9H10O2", "C9H10O2|B", "compound b", "compound"),
            ("s_lift", "C7H6O2", "C7H6O2|C", "compound c", "compound"),
            ("s_count", "C7H6O2", "C7H6O2|D", "compound d", "compound")]
    uv_full = UV.Universe.from_members(full)
    assert not uv_full.hit("C9H10O2").lift and not uv_full.hit("C7H6O2").lift
    # the counting source's member of C9H10O2 is missing, and the source says it was not queried for that formula
    part = [m for m in full if m[2] != "C9H10O2|B"]
    for policy in ("tag", "not_evaluated"):
        roles = SCH.Roles({"source": {"s_lift": {"role": "lift"}, "s_count": {"role": "count"}},
                           "rule": {"gap_policy": policy}})
        uv = UV.Universe.from_members(part, roles, coverage={"s_count": {"C7H6O2"}})
        gains = [f for f in ("C9H10O2", "C7H6O2") if uv.hit(f).evaluable and uv.hit(f).lift
                 and not uv_full.hit(f).lift]
        if policy == "tag":
            assert gains == ["C9H10O2"] and uv.hit("C9H10O2").coverage_gap == ("s_count",)
        else:
            assert gains == [] and not uv.hit("C9H10O2").evaluable


# --------------------------------------------------------------------------- grouper
def test_t_u3_grouper_keys_never_join_keyless_joins_by_exact_name_slash_is_two():
    N = B.Names()

    def it(name, ik=""):
        prim = B.split_compounds(name)[0]
        return dict(ik14=ik, display=prim[0], toks=N.tokens(prim[0], prim[1], "", bool(ik)))
    g = B.group_formula([it("x one", "AAAAAAAAAAAAAA"), it("x one", "BBBBBBBBBBBBBB"), it("x one")], N)
    assert len(g) == 2                          # two keys never join; the keyless name joins the first only
    g = B.group_formula([it("compound a"), it("Compound-A"), it("compound b")], N)
    assert len(g) == 2
    assert [p for p, _ in B.split_compounds("alpha one / beta two")] == ["alpha one", "beta two"]
    assert len(B.split_compounds("tris(a / b) thing")) == 1


# --------------------------------------------------------------------------- hygiene
def test_t_u4_hygiene_drops_are_counted(tmp_path):
    roles = _only(["mascope_atmos_organics"])
    ov = _overlay(tmp_path, ["mascope:atmospheric-organics,mascope,C9H3O7,a radical,,,,compound,True,0",
                             "mascope:atmospheric-organics,mascope,C3H6O+,charged,,,,compound,False,1",
                             "mascope:atmospheric-organics,mascope,C9H5O7,,,,,compound,False,2",
                             "mascope:atmospheric-organics,mascope,C9H7O7,named one,,,,compound,False,3"])
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    ref = json.load(open(tmp_path / "u" / "sources.json"))["sources"]["mascope_atmos_organics"]["refused"]
    assert ref == {"radical": 1, "not a neutral formula": 1, "no name and no key": 1}
    assert not B._ik_ok("AAAAAAAAAAAAAA-BBBBBBBBSA-M") and B._ik_ok("AAAAAAAAAAAAAA-BBBBBBBBSA-N")


def test_should3_mascope_d8_reads_only_the_overlay_filtered_entry(tmp_path):
    """mascope_d8's input is the D8 entry of the cyclic-siloxanes export (an overlay filter)."""
    roles = _only(["mascope_d8"])
    ov = _overlay(tmp_path, ["mascope:cyclic-siloxanes,mascope,C5H5O5Si5,ring eight,,,,compound,False,0",
                             "mascope:cyclic-siloxanes,mascope,C6H6O6Si6,ring five,,,,compound,False,1"])
    ov["filters"] = {"d8": {"formula": ["C5H5O5Si5"]}}
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    assert [m["formula"] for m in _members(tmp_path / "u")] == ["C5H5O5Si5"]
    assert SCH.load().sources["mascope_d8"]["inputs"] == [{"mascope_list": "cyclic-siloxanes", "entry_filter": "d8"}]


def test_a_bundle_carries_a_gitignore_of_everything(tmp_path):
    """A bundle holds list-derived data (names, identifiers, memberships): git ignores all of it wherever it is
    built (an --out DIR inside a checkout too), as a replay record does; verify and install are unaffected."""
    B.build(str(tmp_path / "u"), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    gi = (tmp_path / "u" / ".gitignore").read_text()
    assert gi.splitlines()[-1] == "*" and gi.startswith("#")
    assert B.verify(str(tmp_path / "u")) == []
    assert os.path.isfile(os.path.join(B.install(str(tmp_path / "u"), dest=str(tmp_path / "home")), ".gitignore"))


def test_a_build_keeps_an_existing_gitignore_in_its_out_dir(tmp_path):
    """`peaky universe build --out DIR` writes the bundle's .gitignore only when DIR has none (as a replay record
    does): a project's own .gitignore is never overwritten."""
    out = tmp_path / "proj"
    out.mkdir()
    (out / ".gitignore").write_text("mine\n")
    B.build(str(out), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    assert (out / ".gitignore").read_text() == "mine\n"
    assert B.verify(str(out)) == []


def test_a_kept_gitignore_that_misses_the_list_derived_files_is_warned_about(tmp_path, capsys):
    """A kept .gitignore that does not ignore the bundle's list-derived files gets a warning on stderr naming
    the patterns to add; it is never overwritten. One that ignores them (or a fresh dir) gets no warning."""
    out = tmp_path / "proj"
    out.mkdir()
    (out / ".gitignore").write_text("mine\n!members.csv.gz\n")
    B.build(str(out), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    err = capsys.readouterr().err
    assert "does not ignore" in err and ".gitignore" in err
    for fn in B.LIST_DERIVED_FILES:
        assert fn in err, fn
    assert (out / ".gitignore").read_text() == "mine\n!members.csv.gz\n"
    for k, (kept, warned) in enumerate((("*\n", ()), ("*.csv.gz\n", ()), ("*\n!members.csv.gz\n", ("members.csv.gz",)),
                                         ("/compounds.csv.gz\nmembers.csv.gz\n", ("coverage.csv.gz",)))):
        d = tmp_path / f"p{k}"
        d.mkdir()
        (d / ".gitignore").write_text(kept)
        B.build(str(d), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
        err = capsys.readouterr().err
        assert [fn for fn in B.LIST_DERIVED_FILES if fn in err] == list(warned), kept
        assert (d / ".gitignore").read_text() == kept
    B.build(str(tmp_path / "fresh"), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    assert "does not ignore" not in capsys.readouterr().err


def test_a_leading_double_star_slash_matches_in_the_gitignore_s_own_dir(tmp_path):
    """Git reads '**/<pattern>' as <pattern> in any dir, the .gitignore's own included; a '!**/' re-includes
    the same way. unignored must read both (a reader that skips them as nested patterns would warn on every file)."""
    gi = tmp_path / ".gitignore"
    for kept, missed in (("**/*.csv.gz\n", []), ("**/members.csv.gz\n", ["compounds.csv.gz", "coverage.csv.gz"]),
                         ("*.csv.gz\n!**/coverage.csv.gz\n", ["coverage.csv.gz"])):
        gi.write_text(kept)
        assert B.unignored(str(gi), ("members.csv.gz", "compounds.csv.gz", "coverage.csv.gz")) == missed, kept


def test_t_u5_the_size_is_recorded(tmp_path):
    lock = B.build(str(tmp_path / "u"), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    assert set(lock["size"]) == {"members", "compounds", "formulas"}


# --------------------------------------------------------------------------- repo hygiene
def test_t_u6_the_repo_holds_no_universe_data_and_every_source_has_licence_fields():
    assert sorted(os.listdir(DATA)) == ["README.md", "review.schema.json", "sources.toml"]
    raw = open(os.path.join(DATA, "sources.toml")).read()
    assert not re.search(r"(/home/|/Users/|~/|[A-Za-z]:\\\\)", raw)
    roles = SCH.load()
    for sid, s in roles.sources.items():
        for k in ("licence", "licence_evidence", "redistribute"):
            assert k in tomllib.loads(raw)["source"][sid], (sid, k)
        for inp in s["inputs"]:
            assert set(inp) <= {"snapshot", "comptox_list", "registry", "mascope_list", "entry_filter", "file",
                                "norman_csv"}, (sid, inp)
            assert not any("/" in str(v) for v in inp.values()), (sid, inp)
    SCH.check_redistribution(roles)      # the committed roles pass the build's licence guard
    for root, _dirs, files in os.walk(os.path.join(REPO, "peaky")):
        for f in files:
            assert not re.match(r"^(members|compounds|formulas|registry_keys)\.csv(\.gz)?$", f), f


def test_t_u6_a_non_omit_source_without_licence_evidence_is_caught(tmp_path):
    """The runtime guard: a source that redistributes (names | counts) without its licence AND licence evidence is
    refused by the build and by the install, before anything is written or copied."""
    roles = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"keller2008": {"redistribute": "names"}}}))
    assert SCH.redistribution_problems(roles) == ["keller2008"]
    with pytest.raises(SCH.RolesError, match="keller2008.*licence"):
        SCH.check_redistribution(roles)
    with pytest.raises(SCH.RolesError, match="keller2008"):
        B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay={}, log=lambda *x: None)
    assert not (tmp_path / "u").exists()
    half = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"keller2008": {"redistribute": "counts",
                                                                            "licence": "CC-BY-4.0"}}}))
    assert SCH.redistribution_problems(half) == ["keller2008"]
    ok = SCH.Roles(SCH.merge(SCH.load().data, {"source": {"keller2008": {
        "redistribute": "names", "licence": "CC-BY-4.0", "licence_evidence": "publisher record"}}}))
    assert SCH.redistribution_problems(ok) == []
    # a bundle whose recorded roles break the rule is not installed
    B.build(str(tmp_path / "b"), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    bad_roles = SCH.Roles(SCH.merge(_only(["kang2024"]).data, {"source": {"kang2024": {"redistribute": "names"}}}))
    (tmp_path / "b" / "roles.toml").write_text(bad_roles.toml)
    lock = json.loads((tmp_path / "b" / "lock.json").read_text())
    lock["files"]["roles.toml"] = B.sha256_file(str(tmp_path / "b" / "roles.toml"))
    (tmp_path / "b" / "lock.json").write_text(json.dumps(lock))
    with pytest.raises(SCH.RolesError, match="kang2024"):
        B.install(str(tmp_path / "b"), dest=str(tmp_path / "home"))
    assert not (tmp_path / "home").exists()


# --------------------------------------------------------------------------- the licence guard at use
def _bad_roles_file(tmp_path):
    """A --universe-roles file that lets a source redistribute names without its licence or evidence."""
    p = tmp_path / "bad-roles.toml"
    p.write_text('[source.keller2008]\nredistribute = "names"\n')
    return str(p)


def _bundle_with_roles(tmp_path, roles):
    """A built bundle (never installed) whose recorded roles.toml is ``roles`` (lock re-hashed: it verifies)."""
    d = tmp_path / "b"
    B.build(str(d), version="t.1", roles=_only(["kang2024"]), overlay={}, log=lambda *x: None)
    (d / "roles.toml").write_text(roles.toml)
    lock = json.loads((d / "lock.json").read_text())
    lock["files"]["roles.toml"] = B.sha256_file(str(d / "roles.toml"))
    (d / "lock.json").write_text(json.dumps(lock))
    return str(d)


@pytest.mark.parametrize("argv", [["batch", "--batch", "x"], ["assign", "--sample-id", "s"],
                                  ["pool", "--batches", "x.*"]])
def test_a_universe_roles_override_that_breaks_the_licence_rule_refuses_the_run(tmp_path, monkeypatch, argv):
    """`peaky batch | assign | pool --universe-roles FILE` (cli._apply_universe_flags -> levels.universe.configure):
    roles that would let a source's names out without its licence and evidence refuse the run before any work."""
    from peaky import cli
    monkeypatch.setattr(UV, "CONFIG", dict(UV.CONFIG))
    with pytest.raises(SystemExit, match="keller2008.*licence"):
        cli._apply_universe_flags(cli.build_parser().parse_args(argv + ["--universe-roles", _bad_roles_file(tmp_path)]))
    with pytest.raises(SCH.RolesError, match="keller2008"):
        UV.configure(roles=SCH.load(_bad_roles_file(tmp_path)))


def test_roles_that_reach_a_loaded_universe_by_any_route_are_checked(tmp_path, monkeypatch):
    """The roles a universe is loaded with (the --universe-roles a batch worker reads from its environment, a
    library caller's): Universe.load refuses roles that break the licence rule."""
    bundle = _bundle_with_roles(tmp_path, _only(["kang2024"]))
    bad = SCH.load(_bad_roles_file(tmp_path))
    assert UV.Universe.load(bundle, _only(["kang2024"])).version == "t.1"
    with pytest.raises(SCH.RolesError, match="keller2008"):
        UV.Universe.load(bundle, bad)
    monkeypatch.setattr(UV, "CONFIG", dict(UV.CONFIG, spec=bundle, roles=bad))     # as _from_env sets it
    monkeypatch.setattr(UV, "_CACHE", {})
    with pytest.raises(SCH.RolesError, match="keller2008"):
        UV.configured(["C10H16O4"])


def test_a_bundle_given_by_path_and_never_installed_is_checked_as_an_install_would(tmp_path):
    """`--universe PATH` to a bundle that never went through `peaky universe install`: its recorded roles are held to
    the licence rule at use, as install holds them."""
    bad = SCH.Roles(SCH.merge(_only(["kang2024"]).data, {"source": {"kang2024": {"redistribute": "names"}}}))
    bundle = _bundle_with_roles(tmp_path, bad)
    with pytest.raises(SCH.RolesError, match="kang2024"):
        UV.resolve(bundle, _only(["kang2024"]))
    with pytest.raises(SCH.RolesError, match="kang2024"):
        B.install(bundle, dest=str(tmp_path / "home"))


def test_universe_verify_refuses_a_bundle_whose_roles_break_the_licence_rule(tmp_path, capsys):
    from types import SimpleNamespace

    from peaky.lists.universe import cli as UCLI
    ok = _bundle_with_roles(tmp_path / "ok", _only(["kang2024"]))
    UCLI.cmd_universe(SimpleNamespace(verb="verify", bundle=ok, universe_roles=None))
    assert capsys.readouterr().out.strip() == "intact"
    bad = SCH.Roles(SCH.merge(_only(["kang2024"]).data, {"source": {"kang2024": {"redistribute": "names"}}}))
    with pytest.raises(SystemExit, match="kang2024.*licence"):
        UCLI.cmd_universe(SimpleNamespace(verb="verify", bundle=_bundle_with_roles(tmp_path / "bad", bad),
                                          universe_roles=None))
    assert "intact" not in capsys.readouterr().out


def test_the_five_catalog_snapshots_each_map_to_exactly_one_source():
    """A catalog id maps to a source only through inputs.snapshot."""
    import peaky.assignment.reflists as RL
    roles = SCH.load()
    ids = json.load(open(os.path.join(os.path.dirname(RL.__file__), "..", "data", "peaklists", "catalog.lock")))
    for lid in ids["lists"]:
        owners = [sid for sid, s in roles.sources.items() for inp in s["inputs"] if inp.get("snapshot") == lid]
        assert len(owners) == 1, (lid, owners)
