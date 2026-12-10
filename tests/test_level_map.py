"""The level map (peaky.assignment.levels.levelmap) and the evidence kinds a review may cite
(data/levels/evidence_kinds.toml; docs/EVIDENCE_LEVELS.md section 1.0.1)."""
import json
import re
from pathlib import Path

import pytest

from peaky.assignment.levels import levelmap as LM
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import scale as SC

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "EVIDENCE_LEVELS.md"
BEGIN, END = "<!-- level-map:begin -->", "<!-- level-map:end -->"

SHIPPED_KINDS = {"authentic_standard", "single_structure_formula", "introduced_compound", "orthogonal_property",
                 "reference_spectrum_own", "reference_spectrum_public", "ms2_diagnostic", "ms2_class_loss",
                 "exchange_count", "list_name", "homologue_series", "other"}
SHIPPED_SETS = {"1": [("authentic_standard", "introduced_compound"), ("authentic_standard", "orthogonal_property"),
                      ("authentic_standard", "single_structure_formula")],
                "2a": [("reference_spectrum_own",), ("reference_spectrum_public",)],
                "2b": [("ms2_diagnostic",)],
                "3a": [("exchange_count", "list_name"), ("list_name", "ms2_class_loss")],
                "3d": [("homologue_series",)]}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(LM.ENV_OVERRIDE, raising=False)


def _over(tmp_path, text, name="over.toml"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


# --------------------------------------------------------------------------- the shipped table
def test_the_shipped_table_has_the_kinds_and_the_sets():
    k = LM.load()
    assert set(k.kinds) == SHIPPED_KINDS
    assert k.levels == SHIPPED_SETS
    assert k.kinds["orthogonal_property"]["needs"] == ["ref", "property"]
    assert k.kinds["homologue_series"]["needs"] == ["ref", "anchor"]
    assert all("ref" in t["needs"] and t["label"] and t["shows"] for t in k.kinds.values())
    assert set(k.levels) == set(LM.REVIEW_ONLY) == {"1", "2a", "2b", "3a", "3d"}
    assert k.how == "default" and k.override_path is None and len(k.sha256) == 64


def test_the_sha_is_stable_and_moves_with_any_content_change(tmp_path):
    a, b = LM.load(), LM.load()
    assert a.sha256 == b.sha256 and a.toml == b.toml
    assert LM.from_toml_text(a.toml).sha256 == a.sha256              # the canonical text reads back to itself
    for text in ('[kinds.x_new]\nlabel = "x"\nshows = "x shows."\nneeds = ["ref"]\n',
                 '[levels."2b"]\nadd_any_of = [["reference_spectrum_own"]]\n',
                 '[kinds.homologue_series]\nneeds = ["ref", "anchor", "unit"]\n',
                 '[levels."2a"]\nany_of = [["reference_spectrum_own"]]\n'):
        assert LM.load(override=_over(tmp_path, text)).sha256 != a.sha256, text


# --------------------------------------------------------------------------- the override
def test_an_override_adds_kinds_and_sets_and_replaces_a_levels_sets(tmp_path):
    p = _over(tmp_path, """
[kinds.retention_index]
label = "retention index"
shows = "A retention index matches the standard's."
needs = ["ref", "column"]

[kinds.homologue_series]
needs = ["ref", "anchor", "unit"]

[levels."1"]
add_any_of = [["authentic_standard", "retention_index"]]

[levels."3d"]
any_of = [["homologue_series", "list_name"]]
""")
    k = LM.load(override=p)
    assert k.how == "flag" and k.override_path == p
    assert ("authentic_standard", "retention_index") in k.sets("1") and len(k.sets("1")) == 4
    assert k.sets("3d") == [("homologue_series", "list_name")]
    assert k.kinds["homologue_series"]["needs"] == ["ref", "anchor", "unit"]
    assert k.kinds["homologue_series"]["label"] == LM.load().kinds["homologue_series"]["label"]


def test_the_environment_names_an_override_and_the_flag_wins(tmp_path, monkeypatch):
    env = _over(tmp_path, '[levels."2b"]\nadd_any_of = [["reference_spectrum_own"]]\n', "env.toml")
    flag = _over(tmp_path, '[levels."2b"]\nadd_any_of = [["exchange_count"]]\n', "flag.toml")
    monkeypatch.setenv(LM.ENV_OVERRIDE, env)
    k = LM.load()
    assert k.how == "env" and ("reference_spectrum_own",) in k.sets("2b")
    k = LM.load(override=flag)
    assert k.how == "flag" and ("exchange_count",) in k.sets("2b") and ("reference_spectrum_own",) not in k.sets("2b")


def test_one_refusal_names_every_problem(tmp_path):
    p = _over(tmp_path, """
[kinds.authentic_standard]
label = "a different label"
shows = "a different meaning."

[kinds.bare]
needs = []

[kinds.noref]
label = "no ref"
shows = "No ref."
needs = ["where"]

[levels."9z"]
any_of = [["authentic_standard"]]

[levels."3c"]
any_of = [["list_name"]]

[levels."2b"]
any_of = [["no_such_kind"]]

[levels."3d"]
any_of = [["other"]]
""")
    with pytest.raises(LM.EvidenceKindsError) as e:
        LM.load(override=p)
    msg = str(e.value)
    for want in ("'authentic_standard' is shipped; its label cannot change",
                 "'authentic_standard' is shipped; its shows cannot change",
                 "kind 'bare' has no label", "kind 'bare' has no shows", "kind 'bare' has no needs",
                 "kind 'noref': needs lacks 'ref'",
                 "level '9z' is not a code of the scale",
                 "level '3c' is assigned by an automatic rule",
                 "level '2b' set 1 names an unknown kind 'no_such_kind'",
                 "level '3d' set 1 names 'other'"):
        assert want in msg, (want, msg)
    assert msg.count("evidence kinds refused") == 1


def test_a_shipped_kind_given_with_its_own_texts_is_no_change(tmp_path):
    k0 = LM.load()
    t = k0.kinds["list_name"]
    p = _over(tmp_path, f'[kinds.list_name]\nlabel = {json.dumps(t["label"])}\nshows = {json.dumps(t["shows"])}\n')
    assert LM.load(override=p).sha256 == k0.sha256


def test_a_table_missing_a_review_only_code_or_other_is_refused(tmp_path):
    base = tmp_path / "base.toml"
    base.write_text('[kinds.a]\nlabel = "a"\nshows = "a."\nneeds = ["ref"]\n[levels."1"]\nany_of = [["a"]]\n')
    with pytest.raises(LM.EvidenceKindsError) as e:
        LM.load(path=str(base))
    msg = str(e.value)
    assert "kind 'other' is missing" in msg
    for c in ("2a", "2b", "3a", "3d"):
        assert f"level '{c}' (no automatic rule assigns it) has no evidence set" in msg


def test_an_unreadable_override_is_refused(tmp_path):
    with pytest.raises(LM.EvidenceKindsError, match="cannot be read"):
        LM.load(override=str(tmp_path / "missing.toml"))


# --------------------------------------------------------------------------- citations
def test_review_problems_for_each_code():
    k = LM.load()
    for code, sets in SHIPPED_SETS.items():
        for s in sets:
            ev = [{"kind": kid, "ref": "doi:10.0/x", **({"property": "p"} if kid == "orthogonal_property" else {}),
                   **({"anchor": "C10H16O4"} if kid == "homologue_series" else {})} for kid in s]
            assert k.review_problems(code, ev) == [], (code, s)
            assert k.review_problems(code, ev[:-1]) if len(ev) > 1 else k.review_problems(code, []), (code, s)
        assert k.review_problems(code, None)
        assert k.review_problems(code, [{"kind": "other", "ref": "x"}])
    for code in SC.LEVELS:
        assert k.review_problems(code, None) == []
        assert k.review_problems(code, [{"kind": "list_name", "ref": "x"}]) == []
        assert k.review_problems(code, [{"kind": "nope", "ref": "x"}])


# --------------------------------------------------------------------------- the map
def test_the_map_has_thirteen_codes_then_the_two_buckets():
    m = LM.level_map(LM.load())
    assert [e["code"] for e in m] == SC.LEVEL_ORDER + SC.BUCKETS
    st = {e["code"]: e["status"] for e in m}
    assert all(st[c] == "rule+review" for c in SC.LEVELS)
    assert all(st[c] == "review" for c in ("1", "2a", "2b", "3a", "3d"))
    assert st["reagent"] == st["NA"] == "rule"
    for e in m:
        assert e["claim"] == SC.claim_class(e["code"]) == SC.CLAIM_OF[e["code"]]
        assert e["meaning"] == SC.LEVEL_MEANING[e["code"]]
        assert e["off_why"] == SC.OFF_CODES.get(e["code"], "")
        if e["status"] == "review":
            assert e["review_sets"] and not e["automatic"]
        else:
            assert e["automatic"] and not e["review_sets"]
    by = {e["code"]: e for e in m}
    assert by["3a"]["off_why"] and by["3d"]["off_why"]                # off for the rules, reachable by review


def _heading(sec, text):
    """The docs heading numbered `sec` whose text holds `text` (None when there is none)."""
    for h in (ln for ln in DOCS.read_text().splitlines() if re.match(r"^#{2,4} ", ln)):
        if re.match(r"^#{2,4} " + re.escape(sec) + r"\.?\s", h) and text in h:
            return h
    return None


def test_every_automatic_entry_is_sourced():
    """Every code the rules assign (and each bucket) has an AUTOMATIC entry; every option named exists; every
    section named is a heading of docs/EVIDENCE_LEVELS.md by number AND by a distinctive piece of its text (a wrong
    but existing section fails)."""
    assert set(LM.AUTOMATIC) == set(SC.LEVELS) | set(SC.BUCKETS)
    for code, a in LM.AUTOMATIC.items():
        assert a["rules"], code
        assert all(o in NM.LEVEL_OPTION_VALUES for o in a["options"]), (code, a["options"])
        for rule, secs in a["rules"]:
            assert rule and secs, code
            for sec, text in secs:
                assert _heading(sec, text), (code, sec, text)
    assert all(o in NM.LEVEL_OPTION_VALUES for o in LM.PINNING_OPTIONS)
    for sec, text in LM.PINNING_SECTIONS:
        assert _heading(sec, text), (sec, text)
    assert _heading("5", "the ion formula") and not _heading("4", "the ion formula")   # the check is not by number alone


def test_markdown_render_is_stable_and_json_round_trips():
    m = LM.level_map(LM.load())
    md = LM.render_markdown(m)
    assert md == LM.render_markdown(LM.level_map(LM.load()))
    assert len(md.strip().splitlines()) == 2 + len(SC.LEVEL_ORDER) + len(SC.BUCKETS) + 2
    assert "authentic_standard + introduced_compound or authentic_standard + orthogonal_property" in md
    body = json.loads(LM.render_json(m, LM.load()))
    assert body["levels"] == m and len(body["evidence_kinds"]["sha256"]) == 64


def test_the_docs_carry_the_rendered_map():
    text = DOCS.read_text()
    assert text.count(BEGIN) == 1 and text.count(END) == 1
    between = text.split(BEGIN, 1)[1].split(END, 1)[0]
    assert between.strip("\n") + "\n" == LM.render_markdown(LM.level_map(LM.load()))


def test_the_levels_map_command(capsys, tmp_path):
    from peaky import cli
    args = cli.build_parser().parse_args(["levels", "map"])
    args.func(args)
    out = capsys.readouterr().out
    assert out.startswith(LM.render_markdown(LM.level_map(LM.load()))) and LM.load().sha256 in out
    p = _over(tmp_path, '[levels."2b"]\nadd_any_of = [["exchange_count"]]\n')
    args = cli.build_parser().parse_args(["levels", "map", "--format", "json", "--evidence-kinds", p])
    args.func(args)
    body = json.loads(capsys.readouterr().out)
    assert ["exchange_count"] in next(e for e in body["levels"] if e["code"] == "2b")["review_sets"]
    assert body["evidence_kinds"]["override"] == p



# --------------------------------------------------------------------------- the fix round: refusals, never a crash
@pytest.mark.parametrize("text", [
    "kinds = 5\n", "levels = 5\n", "levels = [1]\n", "kinds = []\n", "kinds = 5\nlevels = [1]\n",
    '[kinds.x_new]\nlabel = 1\nshows = []\nneeds = "ref"\n',
    '[kinds.authentic_standard]\nneeds = 5\n',
    '[levels."1"]\nany_of = "authentic_standard"\n',
    '[levels."1"]\nadd_any_of = 5\n',
    '[levels."1"]\nadd_any_of = [5]\n',
    '[levels."2b"]\nany_of = [5, ["x"]]\n',
    '[levels]\n"2b" = 5\n',
    '[kinds]\nx_new = 5\n',
    'meta = 1\n',
])
def test_every_wrong_type_is_one_clean_refusal(tmp_path, text):
    with pytest.raises(LM.EvidenceKindsError) as e:
        LM.load(override=_over(tmp_path, text))
    assert str(e.value).count("evidence kinds refused") == 1


def test_several_wrong_types_are_named_in_one_message(tmp_path):
    with pytest.raises(LM.EvidenceKindsError) as e:
        LM.load(override=_over(tmp_path, 'kinds = 5\nlevels = [1]\n'))
    assert "kinds must be a table" in str(e.value) and "levels must be a table" in str(e.value)


def test_an_unreadable_file_is_one_clean_refusal(tmp_path):
    bad = tmp_path / "latin1.toml"
    bad.write_bytes(b'[kinds.x_new]\nlabel = "caf\xe9"\n')
    for p in (str(bad), str(tmp_path), str(tmp_path / "missing.toml")):
        with pytest.raises(LM.EvidenceKindsError, match="cannot be read"):
            LM.load(override=p)


@pytest.mark.parametrize("cmd", [["levels", "map"], ["levels", "map", "--format", "json"]])
def test_the_levels_command_exits_with_the_message_never_a_traceback(tmp_path, cmd):
    from peaky import cli
    for text in ("kinds = 5\n", "levels = [1]\n"):
        p = _over(tmp_path, text)
        args = cli.build_parser().parse_args(cmd + ["--evidence-kinds", p])
        with pytest.raises(SystemExit) as e:
            args.func(args)
        assert isinstance(e.value.code, str) and "evidence kinds refused" in e.value.code
    bad = tmp_path / "latin1.toml"
    bad.write_bytes(b'\xff\xfe')
    args = cli.build_parser().parse_args(cmd + ["--evidence-kinds", str(bad)])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert "cannot be read" in e.value.code


def test_a_study_cannot_reduce_a_shipped_kinds_needs_or_repeat_a_set(tmp_path):
    for text, want in (('[kinds.homologue_series]\nneeds = ["ref"]\n', "cannot drop ['anchor']"),
                       ('[kinds.homologue_series]\nneeds = ["unit"]\n', "cannot drop"),
                       ('[levels."2a"]\nadd_any_of = [["reference_spectrum_own"]]\n', "is already a set of the level"),
                       ('[levels."1"]\nadd_any_of = [["introduced_compound", "authentic_standard"]]\n',
                        "is already a set of the level"),
                       ('[levels."2b"]\nany_of = [["ms2_diagnostic"], ["ms2_diagnostic"]]\n', "are the same set")):
        with pytest.raises(LM.EvidenceKindsError, match=re.escape(want)):
            LM.load(override=_over(tmp_path, text))


@pytest.mark.parametrize("text,want", [('[levels."2b"]\nany_of = []\n', "has no evidence set"),
                                       ('[levels."2b"]\nany_of = [[]]\n', "set 1 is not a non-empty list"),
                                       ('[levels."1"]\nadd_any_of = [[]]\n', "is not a non-empty list")])
def test_an_empty_any_of_or_an_empty_set_is_refused(tmp_path, text, want):
    with pytest.raises(LM.EvidenceKindsError, match=re.escape(want)):
        LM.load(override=_over(tmp_path, text))


def test_the_canonical_text_does_not_depend_on_order(tmp_path):
    a = LM.load(override=_over(tmp_path, '[kinds.x_new]\nlabel = "x"\nshows = "x shows."\nneeds = ["ref", "unit"]\n'
                                         '[levels."1"]\nany_of = [["authentic_standard", "x_new"], '
                                         '["introduced_compound", "authentic_standard"]]\n', "a.toml"))
    b = LM.load(override=_over(tmp_path, '[levels."1"]\nany_of = [["authentic_standard", "introduced_compound"], '
                                         '["x_new", "authentic_standard"]]\n'
                                         '[kinds.x_new]\nneeds = ["unit", "ref"]\nshows = "x shows."\nlabel = "x"\n',
                               "b.toml"))
    assert a.sha256 == b.sha256 and a.toml == b.toml
    c = LM.load(override=_over(tmp_path, '[kinds.x_new]\nlabel = "x"\nshows = "x shows!"\nneeds = ["ref", "unit"]\n'
                                         '[levels."1"]\nany_of = [["authentic_standard", "x_new"], '
                                         '["introduced_compound", "authentic_standard"]]\n', "c.toml"))
    assert c.sha256 != a.sha256


def test_a_label_or_shows_with_a_control_character_is_refused(tmp_path):
    for text in ('[kinds.x_new]\nlabel = "x\\ny"\nshows = "x."\nneeds = ["ref"]\n',
                 '[kinds.x_new]\nlabel = "x"\nshows = "x\\u0007."\nneeds = ["ref"]\n'):
        with pytest.raises(LM.EvidenceKindsError, match="control characters"):
            LM.load(override=_over(tmp_path, text))


def test_a_blank_environment_override_is_ignored(monkeypatch):
    monkeypatch.setenv(LM.ENV_OVERRIDE, "   ")
    k = LM.load()
    assert k.how == "default" and k.override_path is None


# --------------------------------------------------------------------------- the automatic column, completed
def test_the_automatic_column_follows_the_rules_owners_list():
    A = LM.AUTOMATIC
    cpt = {"cluster_partner", "cluster_partner_r", "cluster_partner_min_r", "cluster_partner_min_points"}
    assert {"label_alone_4b"} | cpt <= set(A["2c"]["options"])
    assert {"rule", "series_name_hold", "label_alone_4b"} == set(A["3b"]["options"])
    assert {"rule", "tof_3c_base", "series_name_hold", "label_alone_4b"} | cpt == set(A["3c"]["options"])
    assert {"rule", "series_name_hold", "label_alone_4b"} | cpt == set(A["4a"]["options"])
    assert {"rule", "series_name_hold", "label_alone_4b", "tof_3c_base"} | cpt == set(A["4b"]["options"])
    assert cpt == set(A["4c"]["options"]) and "leaves 4c" in A["4c"]["note"]
    assert set(A["5a"]["options"]) == {"hc0_step1"}
    for code in ("2c", "3c", "4a", "4b"):
        assert "enter" in A[code]["note"], code
    # the pinning options are named once, never per code; inpass_listed is no level option of any code
    for code, a in A.items():
        assert not (set(a["options"]) & (set(LM.PINNING_OPTIONS) - {"hc0_step1"})), code
        assert "inpass_listed" not in a["options"]
    secs = {code: {s for _r, ss in a["rules"] for s, _t in ss} for code, a in A.items()}
    assert {"7", "7.0", "7.1"} <= secs["3c"] and {"7.2", "7.4"} <= secs["2c"] and {"7", "7.4"} <= secs["3b"]
    assert {"8", "6.5", "10.2", "7.4"} <= secs["4c"] and {"5", "4", "2.7", "10.2"} <= secs["5a"]
    assert "7.4" in secs["4b"]
    assert len(A["3c"]["rules"]) == 2 and "legacy" in A["3c"]["rules"][1][0]
    md = LM.render_markdown(LM.level_map(LM.load()))
    assert md.count("row_open") == 1 and "Shared by every code from 2c to 4c and 5a" in md
