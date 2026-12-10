"""The 3c-by-name rule on the universe. Invented
source ids and compound names; no list content."""
import os

from peaky.assignment.levels import universe as UV
from peaky.lists.universe import build as B
from peaky.lists.universe import schema as SCH


def R(sources, **rule):
    return SCH.Roles({"source": sources, "rule": rule})


LIFT, COUNT = {"role": "lift"}, {"role": "count"}


# --------------------------------------------------------------------------- the rule, R2
def test_t_r1_one_lifting_compound_lifts_two_do_not():
    roles = R({"a": LIFT, "b": COUNT})
    uv = UV.Universe.from_members([("a", "C8H8O3", "C8H8O3|X", "compound x", "compound"),
                                   ("b", "C8H8O3", "C8H8O3|X", "compound x", "compound"),
                                   ("a", "C7H8O", "C7H8O|Y", "compound y", "compound"),
                                   ("b", "C7H8O", "C7H8O|Z", "compound z", "compound")], roles)
    h = uv.hit("C8H8O3")
    assert h.evaluable and h.n == 1 and h.lift and h.name == "compound x" and h.lift_sources == ("a",)
    h2 = uv.hit("C7H8O")
    assert h2.n == 2 and not h2.lift and h2.why() == "2 compounds for this formula"
    assert h2.candidates_text() == "compound y (a) | compound z (b)"


def test_t_r1_count_only_single_never_lifts():
    uv = UV.Universe.from_members([("b", "C3H6O3", "C3H6O3|X", "compound q", "compound")], R({"b": COUNT}))
    h = uv.hit("C3H6O3")
    assert h.n == 1 and not h.lift and h.why().startswith("single compound named only by counting sources")


def test_t_r1_r2_kang_always_adds_one_mcm_unless_it_is_the_single_compound():
    roles = R({"a": LIFT, "kang": {"role": "record", "r2_extra": True},
               "mcm": {"role": "count", "r2_extra": True}})
    uv = UV.Universe.from_members([
        ("a", "C5H8O4", "C5H8O4|X", "compound x", "compound"),
        ("kang", "C5H8O4", "C5H8O4|formula-only:kang", "", "formula_only"),
        ("a", "C4H6O4", "C4H6O4|Y", "compound y", "compound"),
        ("mcm", "C4H6O4", "C4H6O4|Y", "compound y", "compound"),            # MCM holds the single compound
        ("a", "C6H10O4", "C6H10O4|Z", "compound z", "compound"),
        ("mcm", "C6H10O4", "C6H10O4|W", "compound w", "compound"),          # a different MCM species
        ("a", "C7H12O4", "C7H12O4|V", "compound v", "compound"),
        ("kang", "C7H12O4", "C7H12O4|formula-only:kang", "", "formula_only"),
        ("mcm", "C7H12O4", "C7H12O4|V", "compound v", "compound"),          # two R2 sources: still ONE extra
    ], roles)
    k = uv.hit("C5H8O4")
    assert k.n == 2 and not k.lift and k.r2_from == "kang"
    m = uv.hit("C4H6O4")
    assert m.n == 1 and m.lift and m.r2_from == ""
    w = uv.hit("C6H10O4")
    assert w.n == 3 and not w.lift                                      # 2 counted + the R2 extra
    two = uv.hit("C7H12O4")
    assert two.n == 2 and two.r2_from == "kang;mcm"


# --------------------------------------------------------------------------- roles override, no rebuild
def test_t_r2_a_roles_override_changes_lift_without_a_rebuild():
    members = [("b", "C3H6O3", "C3H6O3|X", "compound q", "compound")]
    assert not UV.Universe.from_members(members, R({"b": COUNT})).hit("C3H6O3").lift
    assert UV.Universe.from_members(members, R({"b": LIFT})).hit("C3H6O3").lift


# --------------------------------------------------------------------------- scopes
def test_t_r3_scopes_generic_formula_level_class_tag_expert():
    roles = R({"a": LIFT, "w": {"role": "count", "scope": "formula_level"}})
    uv = UV.Universe.from_members([
        ("a", "C6H5NO3", "C6H5NO3|n:x", "family label", "generic"),
        ("a", "C9H14O4", "C9H14O4|n:y", "pending name", "expert"),
        ("a", "C2HF3O2", "C2HF3O2|n:t", "class tag", "class_tag"),
        ("a", "C5HF9O2", "C5HF9O2|K", "a single acid", "compound"),
        ("w", "C5H10O3", "C5H10O3|n:z", "isoprene product", "compound"),
    ], roles)
    assert uv.hit("C6H5NO3").n == 1 and not uv.hit("C6H5NO3").lift          # generic counts, never lifts
    assert uv.hit("C9H14O4").n == 1 and not uv.hit("C9H14O4").lift          # expert: no lift by default
    assert uv.hit("C2HF3O2").n == 0                                          # class tag: membership only
    assert uv.hit("C2HF3O2").lists == ("a",)
    assert uv.hit("C5HF9O2").lift                                            # a single-acid compound entry lifts
    assert uv.hit("C5H10O3").n == 1 and not uv.hit("C5H10O3").lift          # formula_level counts, never lifts
    ex = R({"a": LIFT}, expert_lifts=True)
    assert UV.Universe.from_members([("a", "C9H14O4", "C9H14O4|n:y", "pending name", "expert")], ex).hit(
        "C9H14O4").lift


# --------------------------------------------------------------------------- showable names
def test_t_r4_a_lifting_member_needs_a_showable_name():
    roles = R({"a": LIFT})
    # (source, formula, cid, show name, scope, dtxsid, show_from)
    uv = UV.Universe.from_members([("a", "C4H8O2", "C4H8O2|K", "", "compound", "", "")], roles)
    h = uv.hit("C4H8O2")
    assert h.n == 1 and not h.lift and h.no_show_single
    uv2 = UV.Universe.from_members([("a", "C4H8O2", "C4H8O2|K", "dsstox name", "compound", "DTXSID0", "dsstox")],
                                   roles)
    assert uv2.hit("C4H8O2").lift and uv2.hit("C4H8O2").name_from == "dsstox"


# --------------------------------------------------------------------------- coverage
def _ov(tmp_path, rows, cover):
    p = tmp_path / "entries.csv"
    p.write_text("source,library,formula,name,key,inchikey,acronym,role,radical,idx\n" + "\n".join(rows) + "\n")
    q = tmp_path / "query_set.csv"
    q.write_text("formula\n" + "\n".join(cover) + "\n")
    return {"inputs": {"mascope_entries": {"path": str(p), "md5": B.md5_file(str(p))}},
            "coverage": {"mascope_pfca": str(q)}}


def test_t_r5_a_queried_zero_hit_formula_is_evaluated_not_gapped(tmp_path):
    """p1 coverage is the QUERY set, not the formulas with a hit: INO3-type formulas (queried, no hit in the partial
    source) are evaluated; a formula outside the query set is not evaluated (not_evaluated) or tagged (tag)."""
    base = SCH.load()
    data = {"rule": dict(base.rule, show_source_names=True),
            "source": {s: base.sources[s] for s in ("mascope_pfca", "mascope_atmos_organics")}}
    roles = SCH.Roles(data)
    ov = _ov(tmp_path, ["mascope:perfluorocarboxylic-acids,mascope,C7H7F7O7,acid one,,,,compound,False,0",
                        "mascope:atmospheric-organics,mascope,C11H3N3O9,test nitrate,,,,compound,False,1",
                        "mascope:atmospheric-organics,mascope,C11H5N3O9,test acid two,,,,compound,False,2"],
             ["C7H7F7O7", "C11H3N3O9"])
    B.build(str(tmp_path / "u"), version="t.1", roles=roles, overlay=ov, log=lambda *x: None)
    uv = UV.Universe.load(str(tmp_path / "u"), roles)
    assert uv.coverage["mascope_pfca"] == "partial"
    h = uv.hit("C11H3N3O9")
    assert h.evaluable and h.lift and h.coverage_gap == ()                  # queried, no hit: evaluated
    g = uv.hit("C11H5N3O9")
    assert not g.evaluable and g.coverage_gap == ("mascope_pfca",)          # never queried: not evaluated
    tag = SCH.Roles(dict(data, rule=dict(data["rule"], gap_policy="tag")))
    t = UV.Universe.load(str(tmp_path / "u"), tag).hit("C11H5N3O9")
    assert t.evaluable and t.lift and t.coverage_gap == ("mascope_pfca",)


def test_labelled_neutrals_are_not_looked_up():
    uv = UV.Universe.from_members([("a", "C5H8O4", "C5H8O4|X", "x", "compound")], R({"a": LIFT}))
    assert uv.hit("C5H8^NO4") is None and uv.hit(None) is None


def test_resolve_none_installed_and_flag_none(tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKY_UNIVERSE_DIR", str(tmp_path / "empty"))
    assert UV.resolve(None) == (None, "none-installed")
    assert UV.resolve("none") == (None, "flag-none")
    assert os.path.basename(B.data_home()) == "empty"


def test_t_r1_reserved_record_and_none_sources_never_count():
    """Only active lift / count sources count toward n: a second compound held by a reserved count source, a record
    source or a none source leaves the lifting single compound at n = 1; made active, the reserved source counts and
    the formula no longer lifts."""
    members = [("a", "C9H10O2", "C9H10O2|X", "compound x", "compound"),
               ("res", "C9H10O2", "C9H10O2|Y", "compound y", "compound"),
               ("rec", "C9H10O2", "C9H10O2|Z", "compound z", "compound"),
               ("nn", "C9H10O2", "C9H10O2|W", "compound w", "compound")]
    src = {"a": LIFT, "res": {"role": "count", "status": "reserved"}, "rec": {"role": "record"},
           "nn": {"role": "none"}}
    h = UV.Universe.from_members(members, R(src)).hit("C9H10O2")
    assert h.evaluable and h.n == 1 and h.n_counted == 1 and h.lift and h.name == "compound x"
    act = UV.Universe.from_members(members, R(dict(src, res={"role": "count"}))).hit("C9H10O2")
    assert act.n == 2 and not act.lift


def test_the_committed_roles_make_susdat_count_never_lift_and_never_act():
    """NORMAN SusDat counts in the name universe. The committed roles hold it active with
    role count (counts against a single name, never supplies one), no R2 extra, assign = never, redistribute = omit,
    and its licence, licence evidence and citation filled; being active and counting, a build must hold it."""
    roles = SCH.load()
    s = roles.sources["susdat"]
    assert s["status"] == "active" and s["role"] == "count" and roles.counting("susdat")
    assert s["r2_extra"] is False and not roles.r2("susdat")
    assert s["assign"] == "never" and s["redistribute"] == "omit"
    assert s["licence"] == "CC-BY-4.0" and s["licence_evidence"] and s["citation"]
    assert "susdat" in roles.required()
    assert SCH.redistribution_problems(roles) == []
    SCH.check_redistribution(roles)


def test_under_the_committed_roles_a_second_susdat_compound_blocks_the_name_and_susdat_never_lifts():
    """The committed roles, synthetic members (invented names): a SusDat compound beside a lifting source's single
    compound makes the formula two compounds (no 3c by name); SusDat holding the same compound changes nothing; a
    compound SusDat alone holds is counted but never lifts."""
    roles = SCH.load()
    uv = UV.Universe.from_members([("keller2008", "C9H10O2", "C9H10O2|X", "compound x", "compound"),
                                   ("susdat", "C9H10O2", "C9H10O2|Y", "compound y", "compound"),
                                   ("keller2008", "C8H8O3", "C8H8O3|V", "compound v", "compound"),
                                   ("susdat", "C8H8O3", "C8H8O3|V", "compound v", "compound"),
                                   ("susdat", "C7H6O4", "C7H6O4|U", "compound u", "compound")], roles)
    assert uv.complete
    two = uv.hit("C9H10O2")
    assert two.evaluable and two.n == 2 and not two.lift and two.why() == "2 compounds for this formula"
    same = uv.hit("C8H8O3")
    assert same.n == 1 and same.lift and same.name == "compound v" and same.lift_sources == ("keller2008",)
    alone = uv.hit("C7H6O4")
    assert alone.n == 1 and not alone.lift and alone.why().startswith("single compound named only by counting sources")
