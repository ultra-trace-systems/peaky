"""The level option label_alone_4b: a pinned reading whose ONLY 4a fact is the 15N label (the ion carries the
labelled reagent's ^N on the labelled channel) reads 4b with the option on; the label still pins the split, and the
record says why. A reading with any other 4a fact (an own in-band isotope line of the neutral's elements, a route
fact, ...) is unchanged, and so is every reading without the label. Off (the default) is byte-identical to no option.
The engine (levels.decide) and the executable reference (scripts/level_ledger.py) must agree. Synthetic sources, and
the level fixtures of the repo for the off == default check."""
import json

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import ms2 as MS
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import scale as SC
from tests import test_level_ledger as TL
from tests import test_levels_ms2 as TM
from tests import test_levels_fixtures as TF

LL = TL.LL
ON, OFF = {"label_alone_4b": "on"}, {"label_alone_4b": "off"}
LAB = dict(neutral_formula="C10H16O4", adduct="[M+^NO3]-")
LAB_13C = dict(LAB, committed_matched="C", committed_matched_lines="13C")
LAB_ROUTE = dict(LAB, route_fact="two routes co-vary: [M+^NO3]- and [M-H]- (r = 0.9, 5 files)")
ACID = dict(neutral_formula="C10H16O4", adduct="[M-H]-", committed_matched="C", committed_matched_lines="13C")


def _ctx(labelled=True):
    return TL._Ctx(reagent="NO3_15N", decomp=["[M+^NO3]-", "[M-H]-"], labelled=labelled)


def _src(rows, opts, labelled=True, ctx=None, **kw):
    S = TL._prepared(rows, ctx=ctx or (_ctx() if labelled else None), **kw)
    S.level_options = opts
    return S


def _engine(rows, opts, labelled=True, **kw):
    """The engine's record of each row (indexed by pair), after asserting the script agrees with it."""
    S = _src(rows, opts, labelled, **kw)
    TL.both(S)
    return TL._engine(S).set_index(["neutral_formula", "adduct"])


def _script(rows, opts, labelled=True, **kw):
    return TL.both(_src(rows, opts, labelled, **kw)).set_index(["neutral_formula", "adduct"])


def _key(row):
    return (row["neutral_formula"], row["adduct"])


def test_the_default_is_off_and_recorded_with_the_level_options():
    assert NM.LEVEL_OPTIONS_DEFAULT["label_alone_4b"] == "off"
    assert NM.options()["label_alone_4b"] == "off" and NM.options(ON)["label_alone_4b"] == "on"
    assert NM.label_alone_4b(None) is False and NM.label_alone_4b(ON) is True


def test_label_alone_reads_4b_with_the_option_on_and_the_split_stays_pinned():
    off = _engine([LAB], OFF).loc[_key(LAB)]
    assert off.evidence_level == "4a" and off.split_pinned and "15N label" in off.positive_fact
    on = _engine([LAB], ON).loc[_key(LAB)]
    assert on.evidence_level == "4b"
    assert on.split_pinned and on.split_how == off.split_how       # the label keeps pinning the neutral/adduct split
    assert on.positive_fact == "" and on.fact_kind == "" and on.rung_facts == ""
    # the record says why
    assert f"positive fact: {DC.LABEL_ALONE_FACT}" in on.evidence
    assert "15N label alone: the label pins the split; no other positive fact" in on.evidence
    assert DC.LABEL_ALONE_TAG in on.tags.split(" | ") and DC.LABEL_ALONE_KIND in on.tag_kinds.split("|")
    sc = _script([LAB], ON).loc[_key(LAB)]
    assert sc.evidence_level == "4b" and sc.split_rule == "label" and bool(sc.split_pinned) and sc.positive_fact == ""


def test_label_and_an_own_13c_line_stays_4a():
    off = _engine([LAB_13C], OFF).loc[_key(LAB_13C)]
    on = _engine([LAB_13C], ON).loc[_key(LAB_13C)]
    assert on.evidence_level == off.evidence_level == "4a"
    assert on.to_dict() == off.to_dict()
    assert "15N label" in on.positive_fact and "own in-band isotope line" in on.positive_fact
    assert DC.LABEL_ALONE_TAG not in on.tags


def test_label_and_a_route_fact_stays_4a():
    off = _engine([LAB_ROUTE], OFF).loc[_key(LAB_ROUTE)]
    on = _engine([LAB_ROUTE], ON).loc[_key(LAB_ROUTE)]
    assert on.evidence_level == off.evidence_level == "4a"
    assert on.to_dict() == off.to_dict()
    assert "15N label" in on.positive_fact and "two routes co-vary" in on.positive_fact


def test_a_4a_without_the_label_is_unchanged():
    off = _engine([ACID], OFF, labelled=False).loc[_key(ACID)]
    on = _engine([ACID], ON, labelled=False).loc[_key(ACID)]
    assert on.evidence_level == "4a" and on.to_dict() == off.to_dict()


def test_on_moves_only_the_label_alone_row_of_a_mixed_source():
    rows = [LAB, dict(LAB_13C, neutral_formula="C9H14O4"), dict(ACID, neutral_formula="C8H12O5")]
    off, on = _engine(rows, OFF), _engine(rows, ON)
    moved = [k for k in off.index if off.loc[k].to_dict() != on.loc[k].to_dict()]
    assert moved == [_key(LAB)]
    assert (off.loc[_key(LAB), "evidence_level"], on.loc[_key(LAB), "evidence_level"]) == ("4a", "4b")


def test_off_is_byte_identical_to_no_option():
    rows = [LAB, LAB_13C | dict(neutral_formula="C9H14O4"), LAB_ROUTE | dict(neutral_formula="C7H10O4")]
    pd.testing.assert_frame_equal(TL._engine(_src(rows, OFF)), TL._engine(_src(rows, {})))
    pd.testing.assert_frame_equal(LL.decide(_src(rows, OFF)), LL.decide(_src(rows, {})))


@pytest.mark.parametrize("bad", ["yes", "1", "true", "4b", ""])
def test_bad_option_values_are_refused(bad):
    with pytest.raises(ValueError, match="label_alone_4b"):
        NM.options({"label_alone_4b": bad})
    with pytest.raises(ValueError, match="label_alone_4b"):
        DC.inpass(_src([LAB], {"label_alone_4b": bad}))
    with pytest.raises(ValueError, match="label_alone_4b"):
        LL.decide(_src([LAB], {"label_alone_4b": bad}))


def test_case_and_space_are_read_as_the_other_level_options_read_them():
    assert NM.label_alone_4b({"label_alone_4b": " On "}) is True
    assert NM.label_alone_4b({"label_alone_4b": "OFF"}) is False


# --------------------------------------------------------------------------- a labelled adduct whose label does not pin
_NOPIN = {
    # an unlabelled channel: the ^N adduct is read, the ion's label pins nothing (such rows read 4b by exclusion)
    "unlabelled channel": dict(rows=[LAB, dict(LAB, neutral_formula="C8H12O4"), dict(LAB, neutral_formula="C9H14O5")],
                               ctx=lambda: _ctx(labelled=False), kw={}, at_4b=True),
    # the 14N twin argues (rule K): the label pins nothing on the labelled channel
    "14N twin argues": dict(rows=[LAB, dict(LAB, neutral_formula="C8H12O4")], ctx=_ctx,
                            kw=dict(alien={_key(LAB), ("C8H12O4", "[M+^NO3]-")}), at_4b=False),
    # the label twin vetoes the pair (a rejection, never 4b)
    "label vetoed": dict(rows=[dict(LAB, label_veto=True), dict(LAB, neutral_formula="C8H12O4", label_veto=True)],
                         ctx=_ctx, kw={}, at_4b=False),
}


@pytest.mark.parametrize("case", sorted(_NOPIN))
def test_a_labelled_adduct_whose_label_does_not_pin_reads_alike_with_the_option_on(case):
    """The rule reads the ion's label pin, not the adduct's text: a [M+^NO3]- row whose label pins nothing is no
    label-alone row, so on reads it exactly as off (level, evidence, tags, would-lift: every column)."""
    c = _NOPIN[case]
    rows, ctx = c["rows"], c["ctx"]
    off, on = _engine(rows, OFF, ctx=ctx(), **c["kw"]), _engine(rows, ON, ctx=ctx(), **c["kw"])
    sc = _script(rows, OFF, ctx=ctx(), **c["kw"])
    assert not any(sc["split_rule"].astype(str) == "label")           # the label pins no row here
    if c["at_4b"]:
        assert set(off["evidence_level"]) == {"4b"}                    # a 4b is where a misread label would show
    for k in off.index:
        assert on.loc[k].to_dict() == off.loc[k].to_dict(), (case, k)
        assert DC.LABEL_ALONE_KIND not in on.loc[k, "tag_kinds"] and DC.LABEL_ALONE_TAG not in on.loc[k, "tags"]


# --------------------------------------------------------------------------- the label alone above 4a (2c, 3c)
SMALL = dict(LAB, neutral_formula="CH2O2")          # one structure: 2c on a 4a


def test_a_single_structure_label_alone_row_reads_2c_off_and_4b_on():
    from peaky.assignment.levels import structures as ST
    assert ST.single_structure("CH2O2")
    off = _engine([SMALL], OFF).loc[_key(SMALL)]
    on = _engine([SMALL], ON).loc[_key(SMALL)]       # _engine asserts the script agrees (TL.both)
    assert off.evidence_level == "2c" and off.positive_fact == "split: 15N label"
    assert on.evidence_level == "4b" and on.positive_fact == "" and DC.LABEL_ALONE_TAG in on.tags.split(" | ")
    assert on.split_pinned and on.split_how == off.split_how
    assert _script([SMALL], ON).loc[_key(SMALL), "evidence_level"] == "4b"


def test_a_cited_label_alone_row_reads_3c_off_and_4b_on_under_the_legacy_rule():
    """decide's own 3c (a citable named entry on a 4a, rule = legacy) builds on 4a: the label alone does not hold it."""
    row = dict(LAB, neutral_formula="C6H5NO3")       # the registry's test citation (tests/test_level_ledger.py)
    off = _engine([row], {**OFF, "rule": "legacy"}, lists=TL.REGISTRY).loc[_key(row)]
    on = _engine([row], {**ON, "rule": "legacy"}, lists=TL.REGISTRY).loc[_key(row)]
    assert off.evidence_level == "3c" and off.positive_fact == "split: 15N label"
    assert on.evidence_level == "4b" and on.positive_fact == "" and DC.LABEL_ALONE_TAG in on.tags.split(" | ")


# --------------------------------------------------------------------------- what would lift a label-alone row
def test_the_would_lift_of_a_label_alone_row_does_not_offer_the_label():
    off = _engine([LAB], OFF).loc[_key(LAB)]
    on = _engine([LAB], ON).loc[_key(LAB)]           # the script's would-lift is the engine's (TL.both)
    assert DC.ORBI_4A_LIFT.startswith("4a needs a positive fact") and "split fact (the 15N label" in DC.ORBI_4A_LIFT
    assert on.would_lift.startswith(DC.ORBI_4A_LIFT_LABEL_ALONE + "; ")
    assert "split fact (the 15N label" not in on.would_lift and "15N label, " not in on.would_lift
    assert "its two routes co-varying" in on.would_lift                 # the other 4a facts are still offered
    # off, and on a 4b the option does not hold (no label), the text is the general one
    nolab = dict(neutral_formula="C10H16O4", adduct="[M-H]-")
    assert _engine([nolab], ON, labelled=False).loc[_key(nolab), "would_lift"].startswith(DC.ORBI_4A_LIFT + "; ")
    assert off.evidence_level == "4a" and DC.ORBI_4A_LIFT_LABEL_ALONE not in off.would_lift


def test_a_label_alone_row_named_to_3c_on_its_4b_base_says_no_level_in_its_tag(monkeypatch):
    """On an Orbitrap the universe lifts a pinned 4b to 3c by name (rung_base 4b): a label-alone row may get there,
    and its tag and evidence then say why it has no 4a fact without naming a level."""
    from tests.universe_fixtures import uv_one, with_universe
    with_universe(monkeypatch, uv_one("C10H16O4"))
    off = _engine([LAB], OFF).loc[_key(LAB)]
    on = _engine([LAB], ON).loc[_key(LAB)]
    assert off.evidence_level == "3c" and off.rung_base == "4a"
    assert on.evidence_level == "3c" and on.rung_base == "4b" and on.positive_fact == ""
    assert DC.LABEL_ALONE_TAG in on.tags.split(" | ") and DC.LABEL_ALONE_KIND in on.tag_kinds.split("|")
    assert "4b" not in DC.LABEL_ALONE_TAG and "4b" not in DC.LABEL_ALONE_FACT
    assert f"positive fact: {DC.LABEL_ALONE_FACT}" in on.evidence
    assert on.would_lift == NM.lift_3c_on_4b(DC.ORBI_4A_LIFT_LABEL_ALONE)


# --------------------------------------------------------------------------- relevel --names-only
@pytest.mark.parametrize("recorded,asked", [({}, ON), ({"label_alone_4b": "on"}, OFF)])
def test_names_only_refuses_a_label_alone_value_other_than_the_runs(tmp_path, recorded, asked):
    """A re-name moves names, not levels: it cannot apply label_alone_4b, so it never records a value the run's
    levels were not read with."""
    from peaky.assignment import calfile as CF
    from tests.test_relevel_universe import _run
    run = _run(tmp_path, summary={"evidence_levels": {}, "level_options": recorded})
    out = tmp_path / "out"
    with pytest.raises(CF.CalibrationError, match="label_alone_4b moves levels, not names"):
        CF.rename_run(run, out_dir=str(out), level_options=asked, log=lambda *a: None)
    assert not out.exists()


# --------------------------------------------------------------------------- the level fixtures
def _level(rd, opts):
    src = EV.source_from_run_dir(str(rd))
    src.level_options = opts
    return EV.level_source(src)


@pytest.fixture(scope="module")
def run_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("label_alone_fixtures")
    return {s: TF.materialize(s, base) for s in TF.SETS}


@pytest.mark.parametrize("name", TF.SETS)
def test_the_fixtures_with_the_option_off_equal_the_default(name, run_dirs):
    pd.testing.assert_frame_equal(_level(run_dirs[name], OFF), _level(run_dirs[name], {}))


@pytest.mark.parametrize("name", TF.SETS)
def test_the_fixtures_with_the_option_on_move_only_label_alone_rows_and_the_script_agrees(name, run_dirs):
    off = _level(run_dirs[name], {}).set_index(["neutral_formula", "adduct"])
    on = _level(run_dirs[name], ON).set_index(["neutral_formula", "adduct"])
    assert list(off.index) == list(on.index)
    moved = [k for k in off.index if off.loc[k, "evidence_level"] != on.loc[k, "evidence_level"]]
    if name == "v1_nitrate":       # the 15N-labelled fixture holds label-alone 4a rows: on must move some
        assert moved and all(off.loc[k, "positive_fact"] == "split: 15N label" for k in moved)
    for k in moved:
        a, b = off.loc[k], on.loc[k]
        assert b["evidence_level"] == "4b" and a["evidence_level"] in ("4a", "3c", "2c"), k
        assert a["positive_fact"] == "split: 15N label", (k, a["positive_fact"])
        assert b["positive_fact"] == "" and DC.LABEL_ALONE_TAG in b["tags"] and b["split_how"] == a["split_how"]
    # a row the option leaves keeps every column
    same = [k for k in off.index if k not in moved]
    pd.testing.assert_frame_equal(off.loc[same], on.loc[same])
    # the script levels the fixture alike with the option on
    src = EV.source_from_run_dir(str(run_dirs[name]))
    src.level_options = ON
    ref = LL.decide_source(src).set_index(["neutral_formula", "adduct"])
    for c in ("evidence_level", "would_lift", "claim"):
        assert ref.loc[on.index, c].astype(str).tolist() == on[c].astype(str).tolist(), c


# --------------------------------------------------------------------------- a label-alone row the option leaves
# (5a: a competitor left, or the lowconf ceiling): its record keeps the label among its facts, as off, in every column
_UNMOVED = {
    "competitor left": dict(rows=[LAB], comps=[("C10H16O4", "[M+^NO3]-", "C9H12O5", "[M+^NO3]-", "left")]),
    "lowconf ceiling": dict(rows=[dict(LAB, lowconf=True)], comps=[]),
}


@pytest.mark.parametrize("case", sorted(_UNMOVED))
def test_a_label_alone_row_at_5a_reads_alike_with_the_option_on_in_every_column(case):
    c = _UNMOVED[case]
    off = TL._engine(_src(c["rows"], OFF, comps=c["comps"])).set_index(["neutral_formula", "adduct"]).loc[_key(LAB)]
    on = TL._engine(_src(c["rows"], ON, comps=c["comps"])).set_index(["neutral_formula", "adduct"]).loc[_key(LAB)]
    assert off.evidence_level == "5a" and "15N label" in off.positive_fact
    assert on.to_dict() == off.to_dict()


# --------------------------------------------------------------------------- an O line the labelled reagent brings
LAB_18O = dict(LAB, committed_matched="O", committed_matched_lines="18O")


def test_label_and_an_18o_line_of_the_labelled_nitrate_reads_as_the_label_alone():
    """[M+^NO3]- brings three O: with the option on its 18O line is no other 4a fact (off: unchanged, 4a)."""
    assert DC.reagent_brings_o("C10H16O4", "[M+^NO3]-") and not DC.reagent_brings_o("C10H16O4", "[M-H]-")
    off = _engine([LAB_18O], OFF).loc[_key(LAB)]            # _engine asserts the script agrees (TL.both)
    on = _engine([LAB_18O], ON).loc[_key(LAB)]
    assert off.evidence_level == "4a" and "own in-band isotope line(s) 18O" in off.positive_fact
    assert on.evidence_level == "4b" and on.positive_fact == "" and on.split_how == off.split_how
    tags, kinds = on.tags.split(" | "), on.tag_kinds.split("|")
    assert DC.LABEL_ALONE_TAG in tags and DC.LABEL_ALONE_O_TAG in tags
    assert DC.LABEL_ALONE_KIND in kinds and DC.LABEL_ALONE_O_KIND in kinds
    assert f"positive fact: {DC.LABEL_ALONE_FACT_O.format(lines='18O')}" in on.evidence
    # the plain label-alone row carries no O kind: the two are counted apart
    plain = _engine([LAB], ON).loc[_key(LAB)]
    assert DC.LABEL_ALONE_O_KIND not in plain.tag_kinds.split("|") and DC.LABEL_ALONE_FACT in plain.evidence


@pytest.mark.parametrize("row", [dict(LAB_18O, committed_matched="C,O", committed_matched_lines="13C|18O"),
                                 dict(neutral_formula="C10H16O4", adduct="[M-H]-", committed_matched="O",
                                      committed_matched_lines="18O")],
                         ids=["label + 13C + 18O", "18O without the label"])
def test_an_o_line_beside_another_fact_or_without_the_label_is_unchanged(row):
    lab = row["adduct"] == "[M+^NO3]-"
    off = _engine([row], OFF, labelled=lab).loc[_key(row)]
    on = _engine([row], ON, labelled=lab).loc[_key(row)]
    assert off.evidence_level == "4a" and on.to_dict() == off.to_dict()


def test_the_would_lift_of_a_row_whose_reagent_o_line_was_not_counted_does_not_offer_that_line():
    """The O line was no fact of the neutral: its would-lift names the own-line fact with that exception, in the
    engine and the script alike (TL.both), and on its 3c-on-4b by name; a plain label-alone row keeps the plain text."""
    on = _engine([LAB_18O], ON).loc[_key(LAB)]               # the script's would-lift is the engine's (TL.both)
    assert DC.LABEL_ALONE_O_KIND in on.tag_kinds.split("|")
    assert on.would_lift.startswith(DC.ORBI_4A_LIFT_LABEL_ALONE_O + "; ")
    assert ("an own in-band isotope line of the neutral's elements " + DC.LABEL_ALONE_O_EXCEPT) in on.would_lift
    assert ("an own in-band isotope line of the neutral's elements (" not in on.would_lift
            and "split fact (the 15N label" not in on.would_lift)
    sc = _script([LAB_18O], ON).loc[_key(LAB)]
    assert sc.would_lift == on.would_lift
    assert DC.orbi_4a_lift(True, True) == DC.ORBI_4A_LIFT_LABEL_ALONE_O
    assert DC.orbi_4a_lift(False, True) == DC.ORBI_4A_LIFT                # no label-alone row: no exception
    plain = _engine([LAB], ON).loc[_key(LAB)]
    assert plain.would_lift.startswith(DC.ORBI_4A_LIFT_LABEL_ALONE + "; ")
    assert DC.LABEL_ALONE_O_EXCEPT not in plain.would_lift


def test_a_reagent_o_line_row_named_to_3c_on_its_4b_base_does_not_offer_that_line(monkeypatch):
    from tests.universe_fixtures import uv_one, with_universe
    with_universe(monkeypatch, uv_one("C10H16O4"))
    on = _engine([LAB_18O], ON).loc[_key(LAB)]               # levels.naming's text, the script's alike (TL.both)
    assert on.evidence_level == "3c" and on.rung_base == "4b"
    assert on.would_lift == NM.lift_3c_on_4b(DC.ORBI_4A_LIFT_LABEL_ALONE_O)


# --------------------------------------------------------------------------- one level definition per run
def test_the_internal_pass_reads_the_label_alone_as_the_level_does():
    off = _engine([LAB], OFF).loc[_key(LAB)]
    on = _engine([LAB], ON).loc[_key(LAB)]                   # the script's in-pass agrees (TL.both)
    assert (off.inpass_level, off.inpass_why) == ("4a", "split pinned + positive fact")
    assert (on.inpass_level, on.inpass_why) == ("4b", "split pinned, no positive fact")
    route = _engine([LAB_ROUTE], ON).loc[_key(LAB_ROUTE)]
    assert route.inpass_level == _engine([LAB_ROUTE], OFF).loc[_key(LAB_ROUTE), "inpass_level"]


def _tof_ctx():
    ctx = _ctx()
    ctx.tof_axis = object()
    return ctx


def test_a_label_alone_reading_is_no_tof_listed_anchor_nor_partner_token_with_the_option_on():
    """On a TOF the in-pass listed anchor needs a positive fact: on, the label alone gives none, so the pair is no
    listed anchor and makes no listed partner token for other sources (a route or ladder anchor reads no positive
    fact and is unchanged); off (and a pair with another fact) as before."""
    row = dict(LAB, neutral_formula="C6H5NO3")       # the registry's test citation: listed
    out = {}
    for nm, o in (("off", OFF), ("on", ON)):
        S = _src([row], o, ctx=_tof_ctx(), lists=TL.REGISTRY)
        TL.both(S)
        out[nm] = TL._engine(S).set_index(["neutral_formula", "adduct"]).loc[_key(row)]
    assert (out["off"].inpass_level, out["off"].anchor_kind) == (SC.INPASS_LISTED, "listed")
    assert out["on"].inpass_level == "4b" and out["on"].anchor_kind == "none"
    for nm, part in (("off", True), ("on", False)):
        lev = pd.DataFrame([dict(neutral_formula=row["neutral_formula"], adduct=row["adduct"],
                                 inpass_level=out[nm].inpass_level, inpass_why=out[nm].inpass_why,
                                 ion_only_reading=False)])
        assert (row["neutral_formula"] in EV.partners_from(lev, "src", locked=False)) is part, nm
    r13 = dict(row, committed_matched="C", committed_matched_lines="13C")
    S = _src([r13], ON, ctx=_tof_ctx(), lists=TL.REGISTRY)
    assert TL.both(S).iloc[0].anchor_kind == "listed"


# --------------------------------------------------------------------------- the MS2 step (engine only: the
# reference script has no MS2 step)
COMP = [("C10H16O4", "[M+^NO3]-", "C9H12O5", "[M+^NO3]-", "left")]
EST = dict(ion="C10H16^NO7-", adduct="[M+^NO3]-", est=True, beaten="C9H12^NO8-")
REL = dict(ion="C10H16^NO7-", adduct="[M+^NO3]-", release=True)


def _with_ms2(rows, opts, facts, *, via_source=True, **kw):
    """The record with the MS2 facts applied as source.level_source applies them: the decision reads the release
    first (S.ms2_release), MS2 reads the label-alone pairs. ``via_source=False``: a record levelled without them."""
    S = _src(rows, opts, **kw)
    if via_source:
        S.ms2_release = MS.release_pairs(facts)
    res = DC.inpass(S)
    rec = DC.records(S, res, DC.inpass_texts(S, res), DC.relevel(S, res))
    rec["claim"] = rec["evidence_level"].map(SC.claim_class)
    out = MS.apply(rec, facts, opts=opts, uv=DC.universe_of_prepared(S),
                   label_alone=DC.label_alone_pairs(S, res) if via_source else None)
    return out.set_index(["neutral_formula", "adduct"])


@pytest.mark.parametrize("via_source", [True, False])
def test_ms2_precedence_over_a_label_alone_5a_does_not_count_the_label(via_source):
    f = TM._facts(TM._fact(**EST))
    off = _with_ms2([LAB], OFF, f, comps=COMP, via_source=via_source).loc[_key(LAB)]
    on = _with_ms2([LAB], ON, f, comps=COMP, via_source=via_source).loc[_key(LAB)]
    assert off.evidence_level == "4a" and off.rung_facts == "4a: 15N label"
    assert on.evidence_level == "4b" and on.rung_facts == "" and on.positive_fact == ""
    assert DC.LABEL_ALONE_TAG in on.tags.split(" | ") and DC.LABEL_ALONE_KIND in on.tag_kinds.split("|")
    assert on.evidence.startswith(SC.level_text("4b", "", "") + f" · positive fact: {DC.LABEL_ALONE_FACT} · MS2: ")
    assert on.would_lift == MS.LIFT_4B_MS2_LABEL_ALONE and "the 15N label, " not in on.would_lift
    assert "split fact (the 15N label" in MS.LIFT_4B_MS2           # the general text still offers it
    assert on.split_pinned and on.ms2_precedence == off.ms2_precedence


def test_ms2_precedence_over_a_single_structure_label_alone_5a_reads_4b_not_2c():
    row = dict(LAB, neutral_formula="CH2O2")
    comp = [("CH2O2", "[M+^NO3]-", "CH2O3", "[M+^NO3]-", "left")]
    f = TM._facts(TM._fact(ion="CH2^NO5-", adduct="[M+^NO3]-", est=True, beaten="CH2^NO6-"))
    off = _with_ms2([row], OFF, f, comps=comp).loc[_key(row)]
    on = _with_ms2([row], ON, f, comps=comp).loc[_key(row)]
    assert off.evidence_level == "2c" and off.rung_facts == "4a: 15N label | 2c: enumeration"
    assert on.evidence_level == "4b" and on.rung_facts == "" and DC.LABEL_ALONE_KIND in on.tag_kinds.split("|")


def test_ms2_precedence_over_a_label_alone_5a_with_an_18o_line_does_not_count_either():
    f = TM._facts(TM._fact(**EST))
    on = _with_ms2([LAB_18O], ON, f, comps=COMP).loc[_key(LAB)]
    assert _with_ms2([LAB_18O], OFF, f, comps=COMP).loc[_key(LAB), "evidence_level"] == "4a"
    assert on.evidence_level == "4b" and DC.LABEL_ALONE_O_KIND in on.tag_kinds.split("|")
    assert DC.LABEL_ALONE_FACT_O.format(lines="18O") in on.evidence
    # its would-lift offers neither the label nor that O line
    assert on.would_lift == MS.LIFT_4B_MS2_LABEL_ALONE_O and DC.LABEL_ALONE_O_EXCEPT in on.would_lift
    assert "the 15N label, " not in on.would_lift


_RELEASE_CASES = {
    "release": dict(rows=[LAB], facts=[REL], kw={}),
    "precedence + release": dict(rows=[LAB], facts=[dict(EST, release=True)], kw=dict(comps=COMP)),
    "18O + release": dict(rows=[LAB_18O], facts=[REL], kw={}),
    "cited, legacy rule": dict(rows=[dict(LAB, neutral_formula="C6H5NO3")],
                               facts=[dict(REL, ion="C6H5N^NO6-")], kw=dict(lists=TL.REGISTRY), rule="legacy"),
}


@pytest.mark.parametrize("case", sorted(_RELEASE_CASES))
def test_a_label_and_an_ms2_release_read_alike_with_the_option_on_in_every_column(case):
    """The release is another 4a fact: such a reading is unchanged by the option, in every record column."""
    c = _RELEASE_CASES[case]
    extra = {"rule": c["rule"]} if "rule" in c else {}
    f = TM._facts(*[TM._fact(**x) for x in c["facts"]])
    k = _key(c["rows"][0])
    off = _with_ms2(c["rows"], {**OFF, **extra}, f, **c["kw"]).loc[k]
    on = _with_ms2(c["rows"], {**ON, **extra}, f, **c["kw"]).loc[k]
    assert off.evidence_level in ("4a", "3c") and "15N label" in off.rung_facts and MS.RELEASE_KIND in off.rung_facts
    assert on.to_dict() == off.to_dict()


def test_a_release_on_a_record_the_option_held_puts_the_label_back():
    """A record levelled without the MS2 facts (the option held the row at 4b): the release lifts it to 4a with the
    label among its facts again, the label-alone tag gone."""
    f = TM._facts(TM._fact(**REL))
    off = _with_ms2([LAB], OFF, f, via_source=False).loc[_key(LAB)]
    on = _with_ms2([LAB], ON, f, via_source=False).loc[_key(LAB)]
    for c in ("evidence_level", "positive_fact", "rung_facts", "fact_kind", "fact_family", "split_pinned"):
        assert on[c] == off[c], c
    assert DC.LABEL_ALONE_KIND not in on.tag_kinds.split("|") and DC.LABEL_ALONE_TAG not in on.tags
    assert "15N label alone" not in on.evidence and "positive fact: split: 15N label · " in on.evidence


# --------------------------------------------------------------------------- the MS2 wiring of source.level_source
def _via_level_source(monkeypatch, rows, opts, facts, **kw):
    """The record through the real source.level_source (its preparation replaced by the synthetic prepared set), so
    the decision reads the release first and MS2 reads the label-alone pairs as a run does."""
    import types
    from peaky.assignment.levels import source as SRC
    S = _src(rows, opts, **kw)
    monkeypatch.setattr(SRC, "prepared", lambda src: S)
    monkeypatch.setattr(SRC, "committed_pairs", lambda pf: True)
    monkeypatch.setattr(SRC, "no_run_window", lambda src: False)
    monkeypatch.setattr(SRC.AX, "level_columns", lambda src, S_, out: out)
    src = types.SimpleNamespace(inputs=types.SimpleNamespace(ms2_facts=facts), one_file_minima=False,
                                instrument=lambda: ("orbitrap", None), per_file={})
    return SRC.level_source(src).set_index(["neutral_formula", "adduct"])


@pytest.mark.parametrize("case", sorted(_RELEASE_CASES))
def test_a_label_and_an_ms2_release_read_alike_through_level_source(monkeypatch, case):
    c = _RELEASE_CASES[case]
    extra = {"rule": c["rule"]} if "rule" in c else {}
    f = TM._facts(*[TM._fact(**x) for x in c["facts"]])
    k = _key(c["rows"][0])
    off = _via_level_source(monkeypatch, c["rows"], {**OFF, **extra}, f, **c["kw"]).loc[k]
    on = _via_level_source(monkeypatch, c["rows"], {**ON, **extra}, f, **c["kw"]).loc[k]
    assert off.evidence_level in ("4a", "3c") and MS.RELEASE_KIND in off.rung_facts
    assert on.to_dict() == off.to_dict()


def test_ms2_precedence_over_a_label_and_18o_5a_reads_4b_through_level_source(monkeypatch):
    f = TM._facts(TM._fact(**EST))
    off = _via_level_source(monkeypatch, [LAB_18O], OFF, f, comps=COMP).loc[_key(LAB)]
    on = _via_level_source(monkeypatch, [LAB_18O], ON, f, comps=COMP).loc[_key(LAB)]
    assert off.evidence_level == "4a"
    assert on.evidence_level == "4b", (on.evidence_level, on.rung_facts)
    assert DC.LABEL_ALONE_O_KIND in on.tag_kinds.split("|") and on.would_lift == MS.LIFT_4B_MS2_LABEL_ALONE_O


def test_off_equals_no_option_through_level_source_with_ms2(monkeypatch):
    for c in _RELEASE_CASES.values():
        extra = {"rule": c["rule"]} if "rule" in c else {}
        f = TM._facts(*[TM._fact(**x) for x in c["facts"]])
        a = _via_level_source(monkeypatch, c["rows"], {**OFF, **extra}, f, **c["kw"])
        b = _via_level_source(monkeypatch, c["rows"], dict(extra), f, **c["kw"])
        pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------- follow-up: fallback, O-line text, options
LAB_18O_CL = dict(LAB, committed_matched="O,Cl", committed_matched_lines="18O|37Cl")     # a chlorine-free neutral


@pytest.mark.parametrize("row", [LAB, LAB_18O, LAB_18O_CL, LAB_13C], ids=["label", "18O", "18O+37Cl", "13C"])
def test_ms2_apply_without_the_label_alone_argument_reads_the_o_line_rule_as_the_wired_path(row):
    """ms2.apply called without ``label_alone`` (a record levelled without it) applies the decision's rule: the
    label beside only an O line the labelled reagent brings is the label alone; equal to the wired path in every
    column."""
    f = TM._facts(TM._fact(**EST))
    wired = _with_ms2([row], ON, f, comps=COMP).loc[_key(row)]
    rec = _with_ms2([row], ON, f, comps=COMP, via_source=False).loc[_key(row)]
    pd.testing.assert_series_equal(rec, wired)
    assert rec.evidence_level == ("4a" if row is LAB_13C else "4b")


def test_the_not_counted_text_names_only_the_o_line():
    """A 37Cl line on a chlorine-free neutral is no O line: the evidence names the 18O line alone (engine and MS2)."""
    on = _engine([LAB_18O_CL], ON).loc[_key(LAB)]
    assert on.evidence_level == "4b" and DC.LABEL_ALONE_O_KIND in on.tag_kinds.split("|")
    assert f"positive fact: {DC.LABEL_ALONE_FACT_O.format(lines='18O')}" in on.evidence
    assert "37Cl not counted" not in on.evidence and "37Cl" not in DC.reagent_o_lines("18O|37Cl")
    assert DC.reagent_o_lines("13C|18O|17O|37Cl") == "18O|17O"
    m = _with_ms2([LAB_18O_CL], ON, TM._facts(TM._fact(**EST)), comps=COMP).loc[_key(LAB)]
    assert m.evidence_level == "4b" and DC.LABEL_ALONE_FACT_O.format(lines="18O") in m.evidence
    assert "37Cl not counted" not in m.evidence


def test_names_only_with_a_bad_value_is_refused_by_the_command_without_a_traceback(tmp_path):
    from peaky import cli
    from peaky.assignment import calfile as CF
    from tests.test_relevel_universe import _run
    run = _run(tmp_path, summary={"evidence_levels": {}, "level_options": {}})
    out = tmp_path / "out"
    with pytest.raises(CF.CalibrationError, match="label_alone_4b"):
        CF.rename_run(run, out_dir=str(out), level_options={"label_alone_4b": "maybe"}, log=lambda *a: None)
    with pytest.raises(CF.CalibrationError, match="label_alone_4b"):
        CF.universe_for_relevel({}, options={"label_alone_4b": "maybe"})
    with pytest.raises(SystemExit) as ex:
        cli.main(["relevel", run, "--out", str(out), "--names-only", "--level-options", "label_alone_4b=maybe"])
    # refused by the one table of level option values (naming.LEVEL_OPTION_VALUES), its message printed
    assert "level option label_alone_4b='maybe' refused: it takes on or off" in str(ex.value.code)
    assert not out.exists()


def test_the_option_value_is_recorded_normalised(tmp_path):
    from peaky.assignment import calfile as CF
    from peaky.assignment.levels import universe as UV
    from tests.test_relevel_universe import _bundle, _run
    for raw, want in (("ON", "on"), (" on ", "on"), ("Off", "off"), (" OFF", "off")):
        assert NM.options({"label_alone_4b": raw})["label_alone_4b"] == want
    bundle, rp, _roles = _bundle(tmp_path)
    run = _run(tmp_path, summary={"evidence_levels": {}, "level_options": {"label_alone_4b": "on"}})
    try:
        CF.rename_run(run, out_dir=str(tmp_path / "out"), universe=bundle, universe_roles=rp,
                      level_options={"label_alone_4b": " ON "}, log=lambda *a: None)
    finally:
        UV.configure()
    summ = json.load(open(tmp_path / "out" / "batch_summary.json"))
    assert summ["level_options"]["label_alone_4b"] == "on"
