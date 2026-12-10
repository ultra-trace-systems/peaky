"""The CH2 series hold: an ion on a CH2 series gets no name lift from 'one named compound for the formula'
(levels.naming); it stays at its rule level (4a / 4b) and the record keeps the name as a candidate.

The series is the record's own homologue fact, the column ch2_series that decide writes on every row whatever the
options and names in force ('CH2 chain k'; k = the other members of the contiguous same-adduct CH2 run through the
ion over the non-rejected pairs, routes.homologue_facts, whichever unit is best). Every naming step -- decide's, a
names-only re-name, the MS2 routes -- decides the hold from that column and the options in force at that step. A
series is >= naming.SERIES_HOLD_MIN_MEMBERS = 4 members, the ion included: not the count the code's other series
rules use (fluorine.LADDER_MIN_COMMITTED = 3), so a 3-member CH2 chain lifts to 3c. Level option
``series_name_hold`` (default on; off = no hold). Synthetic formulas and names, offline."""
import io

import pandas as pd
import pytest

from peaky.assignment import fluorine as FL
from peaky.assignment.levels import ms2 as MS2
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import routes as RT
from tests.test_levels_decide import _level, _prepared
from tests.universe_fixtures import uv_named, with_universe

MID = "C11H18O4"
NAME = "test acid b"


def _row(n, a="[M-H]-"):
    return dict(neutral_formula=n, adduct=a, committed_matched="C", committed_matched_lines="13C")


SERIES3 = [_row("C10H16O4"), _row(MID), _row("C12H20O4")]          # 3 members: below the hold
SERIES = [_row("C9H14O4"), *SERIES3]                                   # 4 members: held


def _rec(rows, monkeypatch, opts=None, **kw):
    uv = with_universe(monkeypatch, uv_named({MID: NAME}))
    S = _prepared(rows, **kw)
    S.level_options = opts
    return _level(S).set_index("neutral_formula"), uv


def _read_back(rec: pd.DataFrame) -> pd.DataFrame:
    """A record as `relevel --names-only` reads it back (calfile.rename_run: tables/evidence_levels.csv, every cell a
    string, the universe columns dropped)."""
    buf = io.StringIO()
    rec.to_csv(buf, index=False)
    back = pd.read_csv(io.StringIO(buf.getvalue()), low_memory=False, keep_default_na=False, dtype=str)
    return back.drop(columns=[c for c in NM.UNIVERSE_COLUMNS if c in back.columns])


def _as_written(rec: pd.DataFrame) -> pd.DataFrame:
    """A record as the table prints it (every cell its CSV text)."""
    buf = io.StringIO()
    rec.to_csv(buf, index=False)
    return pd.read_csv(io.StringIO(buf.getvalue()), low_memory=False, keep_default_na=False, dtype=str)


# --------------------------------------------------------------------------- the rule's constants
def test_the_threshold_is_four_members():
    """4 (the ion included); not the code's other series count (a 3-member ladder / two anchors beside the row)."""
    assert NM.SERIES_HOLD_MIN_MEMBERS == 4
    assert FL.LADDER_MIN_COMMITTED == RT.HOMO_MIN_ANCHORS + 1 == 3 < NM.SERIES_HOLD_MIN_MEMBERS
    assert NM.LEVEL_OPTIONS_DEFAULT["series_name_hold"] == "on"


def test_a_record_without_the_chain_column_is_read_off_its_ladder_or_chain_tag():
    assert NM.series_members("chain: CH2 chain 2, 0 route-tagged anchor(s) (not anchored)") == 3
    assert NM.series_members("lead: x | ladder: CH2 chain 4, 2 route-tagged anchor(s): C9H14O4 -2CH2 -- tag") == 5
    assert NM.series_members("chain: CH2 chain 1, 0 route-tagged anchor(s) (not anchored)") == 2
    assert NM.series_members("chain: CF2 chain 3, 0 route-tagged anchor(s) (not anchored)") == 0
    assert NM.series_members("") == 0
    assert NM.ch2_series_members(dict(tags="chain: CH2 chain 3, 0 route-tagged anchor(s) (not anchored)")) == 4


def test_the_chain_column_is_read_before_the_tags():
    tag = "chain: CH2 chain 3, 0 route-tagged anchor(s) (not anchored)"
    assert NM.ch2_series_members(dict(ch2_series="CH2 chain 3", tags="")) == 4
    assert NM.ch2_series_members(dict(ch2_series="CH2 chain 3, beside the CF2 ladder", tags="")) == 4
    assert NM.ch2_series_members(dict(ch2_series="", tags=tag)) == 0          # the column says: no CH2 chain
    assert NM.ch2_series_members(dict(ch2_series=float("nan"), tags=tag)) == 0
    assert NM.ch2_series_members(pd.Series(dict(ch2_series="CH2 chain 2", tags=tag))) == 3


# --------------------------------------------------------------------------- no lift on a CH2 series
def test_a_four_member_ch2_series_gets_no_name_lift(monkeypatch):
    rec, _uv = _rec(SERIES, monkeypatch)
    r = rec.loc[MID]
    assert r.split_pinned and r.evidence_level == "4a"                  # its rule level, not 3c
    assert "chain: CH2 chain 3," in r.tags and r.ch2_series == "CH2 chain 3"
    assert r.rule_3c_why.startswith("CH2 series member (4 members, the ion included)")
    # the name stays in the record as a candidate
    assert r.universe_lift and r.universe_name == NAME and NAME in r.universe_candidates
    assert any(t.startswith(NM.SERIES_HOLD_TAG + NAME) for t in r.tags.split(" | "))
    assert NM.SERIES_HOLD_KIND in r.tag_kinds.split("|")
    assert NM.SERIES_HOLD_SEG in r.would_lift and NAME in r.would_lift
    assert "3c needs exactly one compound" not in r.would_lift


def test_the_end_member_is_held_too(monkeypatch):
    uv = with_universe(monkeypatch, uv_named({"C9H14O4": NAME}))
    r = _level(_prepared(SERIES)).set_index("neutral_formula").loc["C9H14O4"]
    assert uv is not None and r.evidence_level == "4a" and "chain: CH2 chain 3," in r.tags


def test_a_pinned_row_without_a_positive_fact_is_held_at_4b(monkeypatch):
    """The hold keeps a pinned row at its rule level whichever it is: 4b here (no own line), never 3c on 4b."""
    rows = [_row("C9H14O4"), _row("C10H16O4"), dict(_row(MID), committed_matched="", committed_matched_lines=""),
            _row("C12H20O4")]
    rec, _uv = _rec(rows, monkeypatch)
    r = rec.loc[MID]
    assert r.split_pinned and r.positive_fact == "" and r.evidence_level == "4b"
    assert r.rule_3c_why.startswith("CH2 series member (4 members") and NM.SERIES_HOLD_SEG in r.would_lift
    off, _uv = _rec(rows, monkeypatch, opts={"series_name_hold": "off"})
    assert off.loc[MID, "evidence_level"] == "3c" and off.loc[MID, "rung_base"] == "4b"


def test_a_lead_a_list_rescued_reads_the_withholding_not_the_series_hold(monkeypatch):
    """A row whose lead a reference list rescued is withheld from 3c by that rule; the series hold adds nothing to it
    (its why and would-lift say the withholding)."""
    rec, _uv = _rec(SERIES, monkeypatch, lead_by={(MID, "[M-H]-"): NM.LEAD_RESCUE_SETTER})
    r = rec.loc[MID]
    assert r.evidence_level == "4a" and r.rule_3c_why == NM.WITHHELD_WHY
    assert NM.SERIES_HOLD_SEG not in r.would_lift and NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")


def test_a_split_open_row_on_a_series_is_left_to_the_rule(monkeypatch):
    """The hold decides pinned rows only: a split-open row on a 4-member series (its chain fact written) gets the
    rule's unpinned why and no hold text, the option on or off (levelled with no names, named afterwards)."""
    with_universe(monkeypatch, uv_named({"C30H50O": "unrelated"}))
    rec = _read_back(_level(_prepared(SERIES)))
    i = rec.index[rec["neutral_formula"] == MID][0]
    rec.loc[i, ["split_pinned", "evidence_level"]] = ["False", "4c"]
    for opts in (None, {"series_name_hold": "off"}):
        r = NM.apply(rec, uv_named({MID: NAME}), opts=opts).loc[i]
        assert r.evidence_level == "4c" and r.rule_3c_why == NM.why_unpinned("4c")
        assert NM.SERIES_HOLD_SEG not in r.would_lift and NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")


def test_the_legacy_rule_writes_the_chain_fact_and_no_hold(monkeypatch):
    rec, _uv = _rec(SERIES, monkeypatch, opts={"rule": "legacy"})
    r = rec.loc[MID]
    assert r.ch2_series == "CH2 chain 3" and r.rule_3c_why == "pre-universe rule (reproduction)"
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")


# --------------------------------------------------------------------------- the lift stands
def test_a_three_member_chain_lifts_to_3c(monkeypatch):
    """A 3-member CH2 chain is no series for the hold: the record is the one the option off gives, on every
    column."""
    rec, _uv = _rec(SERIES3, monkeypatch)
    r = rec.loc[MID]
    assert "chain: CH2 chain 2," in r.tags and r.evidence_level == "3c" and r.universe_name == NAME
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")
    assert not any(t.startswith(NM.SERIES_HOLD_TAG) for t in r.tags.split(" | "))
    assert NM.SERIES_HOLD_SEG not in r.would_lift and not r.rule_3c_why.startswith("CH2 series member")
    off, _uv = _rec(SERIES3, monkeypatch, opts={"series_name_hold": "off"})
    for c in rec.columns:
        assert list(rec[c].astype(str)) == list(off[c].astype(str)), c


def test_two_members_are_no_series(monkeypatch):
    rec, _uv = _rec(SERIES3[:2], monkeypatch)
    r = rec.loc[MID]
    assert "chain: CH2 chain 1," in r.tags and r.evidence_level == "3c" and r.universe_name == NAME
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")


def test_the_option_off_restores_the_lift(monkeypatch):
    rec, _uv = _rec(SERIES, monkeypatch, opts={"series_name_hold": "off"})
    assert rec.loc[MID, "evidence_level"] == "3c" and rec.loc[MID, "ch2_series"] == "CH2 chain 3"


def test_another_unit_is_no_ch2_series(monkeypatch):
    """An +O run is no homologue series of the scale (routes.LADDER_UNITS: CH2, CF2)."""
    rec, _uv = _rec([_row("C11H18O3"), _row(MID), _row("C11H18O5")], monkeypatch)
    assert rec.loc[MID, "evidence_level"] == "3c" and rec.loc[MID, "ch2_series"] == ""


def test_members_on_another_adduct_do_not_count(monkeypatch):
    rec, _uv = _rec([_row("C10H16O4", "[M+NO3]-"), _row(MID), _row("C12H20O4", "[M+NO3]-")], monkeypatch)
    assert rec.loc[MID, "evidence_level"] == "3c"


# --------------------------------------------------------------------------- re-names and the MS2 route
def test_a_re_name_is_idempotent(monkeypatch):
    rec, uv = _rec(SERIES, monkeypatch)
    out = rec.reset_index()
    again = NM.apply(out.drop(columns=list(NM.UNIVERSE_COLUMNS)), uv)
    for c in ("evidence_level", "tags", "tag_kinds", "would_lift", "rule_3c_why", "evidence"):
        assert list(again[c]) == list(out[c]), c


def test_a_re_name_moves_an_earlier_3c_down(monkeypatch):
    """relevel --names-only of a run levelled with the hold off (its 3c on the series) reads 4a, the name a
    candidate."""
    rec, uv = _rec(SERIES, monkeypatch, opts={"series_name_hold": "off"})
    out = rec.reset_index()
    assert out.set_index("neutral_formula").loc[MID, "evidence_level"] == "3c"
    r = NM.apply(out.drop(columns=list(NM.UNIVERSE_COLUMNS)), uv).set_index("neutral_formula").loc[MID]
    assert r.evidence_level == "4a" and r.universe_name == NAME
    assert any(t.startswith(NM.SERIES_HOLD_TAG + NAME) for t in r.tags.split(" | "))
    assert not any(t.startswith("universe: single compound") for t in r.tags.split(" | "))


def test_a_re_name_lifts_a_3_member_chain_held_at_a_lower_threshold(monkeypatch):
    """relevel --names-only of a run levelled when 3 members held: the 3-member chain reads 3c again, the hold's
    texts gone, as a fresh level writes them."""
    with monkeypatch.context() as m:
        m.setattr(NM, "SERIES_HOLD_MIN_MEMBERS", 3)
        old, uv = _rec(SERIES3, monkeypatch)
    assert old.loc[MID, "evidence_level"] == "4a" and NM.SERIES_HOLD_KIND in old.loc[MID, "tag_kinds"].split("|")
    fresh, _uv = _rec(SERIES3, monkeypatch)
    again = NM.apply(old.reset_index().drop(columns=list(NM.UNIVERSE_COLUMNS)), uv).set_index("neutral_formula")
    r = again.loc[MID]
    assert r.evidence_level == "3c" and r.universe_name == NAME
    assert not any(t.startswith(NM.SERIES_HOLD_TAG) for t in r.tags.split(" | "))
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")
    for c in ("evidence_level", "tags", "tag_kinds", "would_lift", "rule_3c_why", "evidence"):
        assert list(again[c]) == list(fresh[c]), c


def test_the_ms2_route_reads_the_same_hold():
    tag = "chain: CH2 chain {}, 0 route-tagged anchor(s) (not anchored)"
    row = pd.Series(dict(universe_lift=True, universe_evaluable=True, tag_kinds="", neutral_formula=MID,
                         tags=tag.format(3)))
    assert not MS2._names_3c(row)
    assert MS2._names_3c(row, {"series_name_hold": "off"})
    assert MS2._names_3c(row.copy().replace({tag.format(3): tag.format(2)}))      # 3 members: no hold
    assert MS2._names_3c(row.copy().replace({tag.format(3): tag.format(1)}))


# --------------------------------------------------------------------------- the CH2 series beside a best CF2 unit
# the ladder / chain tag names the best unit only (routes.homologue_facts: most ok anchors first); a CH2 series must
# hold the lift whichever unit wins, so the chain fact (ch2_series) carries the CH2 chain beside the CF2 one
F_ION = "C10H10F4O2"
F_CH2 = ("C9H8F4O2", "C11H12F4O2")              # the ion +- CH2: a 3-member CH2 chain, below the hold
F_CH2_4 = "C12H14F4O2"                          # the ion + 2 CH2: with F_CH2 a 4-member CH2 series, held
F_CF2 = ("C9H10F2O2", "C11H10F6O2")             # the ion +- CF2, route-anchored below
F_CF2_3 = "C12H10F8O2"                          # the ion + 2 CF2: a 3-long CF2 chain beside the 2-long CH2 chain
F_CF2_4 = "C13H10F10O2"                         # the ion + 3 CF2: a 4-long CF2 chain beside the 3-long CH2 chain


def _anchored(monkeypatch, formulas):
    """decide's homologue facts with ``formulas`` route-anchored (the anchor mask; everything else as built)."""
    orig = RT.homologue_facts

    def homo(D, member, anchor, **kw):
        anchor = anchor | D["neutral_formula"].astype(str).isin(formulas).to_numpy()
        return orig(D, member, anchor, **kw)
    monkeypatch.setattr(RT, "homologue_facts", homo)


def _f_rec(formulas, monkeypatch):
    """[M+H]+ rows on the uronium profile with the fluorinated family open (F in the space), the CF2 members
    route-anchored, the ion named by one compound."""
    from peaky.assignment.levels import space as SP
    from tests.test_levels_own_line_open import _Ctx, _level as _ur_level, _prepared as _ur_prepared
    _anchored(monkeypatch, F_CF2)
    uv = with_universe(monkeypatch, uv_named({F_ION: NAME}))
    ctx = _Ctx()
    ctx.space = SP.Space("Ur", "uronium", [], ("fluorinated",))
    rows = [dict(_row(f, "[M+H]+"), committed_plausible=True) for f in formulas]
    return _ur_level(_ur_prepared(rows, ctx=ctx)).set_index("neutral_formula").loc[F_ION], uv


def test_the_chain_fact_text():
    h = dict(unit="CF2", chain=[(1, 3), (-1, 4)],
             units=[dict(unit="CH2", chain=[(1, 1), (-1, 2)]), dict(unit="CF2", chain=[(1, 3), (-1, 4)])])
    assert RT.ch2_series_text(h, True) == "CH2 chain 2, beside the CF2 ladder"
    assert RT.ch2_series_text(h, False) == "CH2 chain 2, beside the CF2 chain"
    assert RT.ch2_series_text(dict(unit="CH2", chain=[(1, 1)], units=[dict(unit="CH2", chain=[(1, 1)])])) == \
        "CH2 chain 1"
    assert RT.ch2_series_text(None) == "" and RT.ch2_series_text(dict(unit="CF2", chain=[(1, 3)], units=[])) == ""


def test_a_ch2_series_member_whose_best_unit_is_cf2_is_held(monkeypatch):
    """C10H10F4O2 [M+H]+ with CH2 neighbours C9H8F4O2 / C11H12F4O2 / C12H14F4O2 (a 4-member CH2 series) and anchored
    CF2 neighbours C9H10F2O2 / C11H10F6O2 (best unit CF2): held."""
    r, uv = _f_rec((F_ION, *F_CH2, F_CH2_4, *F_CF2), monkeypatch)
    tags = r.tags.split(" | ")
    assert any(t.startswith("ladder: CF2 chain 2, 2 route-tagged anchor(s)") for t in tags), r.tags
    assert r.ch2_series == "CH2 chain 3, beside the CF2 ladder"
    assert uv is not None and r.split_pinned and r.evidence_level == "4a"
    assert r.rule_3c_why.startswith("CH2 series member (4 members, the ion included)")
    assert r.universe_name == NAME and any(t.startswith(NM.SERIES_HOLD_TAG + NAME) for t in tags)
    assert NM.SERIES_HOLD_KIND in r.tag_kinds.split("|")


def test_a_three_member_ch2_chain_beside_the_cf2_ladder_is_no_series(monkeypatch):
    """The CH2 chain one member short (C9H8F4O2 / C11H12F4O2: 3 members, the ion included) beside the best CF2 unit:
    no hold; the name lifts to 3c, the chain fact written as it is."""
    r, _uv = _f_rec((F_ION, *F_CH2, *F_CF2), monkeypatch)
    tags = r.tags.split(" | ")
    assert any(t.startswith("ladder: CF2 chain 2, 2 route-tagged anchor(s)") for t in tags), r.tags
    assert r.ch2_series == "CH2 chain 2, beside the CF2 ladder"
    assert r.split_pinned and r.evidence_level == "3c" and r.universe_name == NAME
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")


def test_a_cf2_chain_alone_is_no_ch2_series(monkeypatch):
    r, _uv = _f_rec((F_ION, *F_CF2), monkeypatch)
    assert r.ch2_series == ""
    assert r.split_pinned and r.evidence_level == "3c" and r.universe_name == NAME


def test_one_ch2_neighbour_beside_the_cf2_ladder_is_no_series(monkeypatch):
    r, _uv = _f_rec((F_ION, F_CH2[0], *F_CF2), monkeypatch)
    assert r.ch2_series == "CH2 chain 1, beside the CF2 ladder" and r.evidence_level == "3c"


def _f_rec_unanchored(formulas, monkeypatch):
    """As _f_rec with no anchor: the best unit is the longer chain (CH2 on a tie, routes.homologue_facts)."""
    from peaky.assignment.levels import space as SP
    from tests.test_levels_own_line_open import _Ctx, _level as _ur_level, _prepared as _ur_prepared
    uv = with_universe(monkeypatch, uv_named({F_ION: NAME}))
    ctx = _Ctx()
    ctx.space = SP.Space("Ur", "uronium", [], ("fluorinated",))
    rows = [dict(_row(f, "[M+H]+"), committed_plausible=True) for f in formulas]
    return _ur_level(_ur_prepared(rows, ctx=ctx)).set_index("neutral_formula").loc[F_ION], uv


def test_an_unanchored_cf2_best_chain_still_holds(monkeypatch):
    """No anchors: CF2 wins on chain length (4 vs 3); the 4-member CH2 series still holds the name lift (a rule that
    read the CH2 chain only beside an anchored ladder would lift it)."""
    r, uv = _f_rec_unanchored((F_ION, *F_CH2, F_CH2_4, *F_CF2, F_CF2_3, F_CF2_4), monkeypatch)
    tags = r.tags.split(" | ")
    assert any(t.startswith("chain: CF2 chain 4,") for t in tags), r.tags
    assert r.ch2_series == "CH2 chain 3, beside the CF2 chain"
    assert uv is not None and r.evidence_level != "3c" and r.universe_name == NAME, (r.evidence_level, r.tags)


def test_an_unanchored_cf2_best_chain_beside_3_ch2_members_lifts(monkeypatch):
    """No anchors, CF2 best on length (3 vs 2), the CH2 chain 3 members: no hold, 3c."""
    r, _uv = _f_rec_unanchored((F_ION, *F_CH2, *F_CF2, F_CF2_3), monkeypatch)
    tags = r.tags.split(" | ")
    assert any(t.startswith("chain: CF2 chain 3,") for t in tags), r.tags
    assert r.ch2_series == "CH2 chain 2, beside the CF2 chain"
    assert r.evidence_level == "3c" and r.universe_name == NAME, (r.evidence_level, r.tags)


@pytest.mark.parametrize("anchored", [True, False])
@pytest.mark.parametrize("held", [True, False])
def test_engine_and_script_agree_on_the_cf2_best_probe(monkeypatch, anchored, held):
    """scripts/level_ledger.py reads the CH2 chain whichever unit is best, as the engine does (test_level_ledger.both:
    every compared column equal); anchored (CF2 best by anchors) and unanchored (CF2 best by chain length); a
    4-member CH2 series (held) and a 3-member CH2 chain (not held: 3c)."""
    from peaky.assignment.levels import space as SP
    from tests.test_level_ledger import both
    from tests.test_levels_own_line_open import _Ctx, _prepared as _ur_prepared
    if anchored:
        _anchored(monkeypatch, F_CF2)
    with_universe(monkeypatch, uv_named({F_ION: NAME}))
    ctx = _Ctx()
    ctx.space = SP.Space("Ur", "uronium", [], ("fluorinated",))
    ch2 = (*F_CH2, F_CH2_4) if held else F_CH2
    cf2 = F_CF2 if anchored else (*F_CF2, F_CF2_3, F_CF2_4) if held else (*F_CF2, F_CF2_3)
    fs = (F_ION, *ch2, *cf2)
    out = both(_ur_prepared([dict(_row(f, "[M+H]+"), committed_plausible=True) for f in fs], ctx=ctx))
    r = out.set_index("neutral_formula").loc[F_ION]
    if held:
        assert r.evidence_level == "4a" and r.would_lift.startswith(NM.SERIES_HOLD_SEG)
    else:
        assert r.evidence_level == "3c" and NM.SERIES_HOLD_SEG not in r.would_lift


def test_a_best_ch2_unit_writes_its_chain_fact_without_a_unit_note(monkeypatch):
    rec, _uv = _rec(SERIES, monkeypatch)
    assert rec.loc[MID, "ch2_series"] == "CH2 chain 3"
    assert not any(t.startswith("series:") for t in rec.loc[MID, "tags"].split(" | "))


def test_the_ch2_chain_is_read_whichever_unit_is_best():
    h = dict(unit="CF2", chain=[(1, 3), (-1, 4)],
             units=[dict(unit="CH2", chain=[(1, 1), (-1, 2)]), dict(unit="CF2", chain=[(1, 3), (-1, 4)])])
    assert RT.unit_chain_len(h, "CH2") == 2 and RT.unit_chain_len(h, "CF2") == 2
    assert RT.unit_chain_len(None) == 0 and RT.unit_chain_len(dict(unit="CF2", units=[])) == 0


def test_the_ms2_route_reads_the_ch2_series_beside_a_cf2_unit():
    row = pd.Series(dict(universe_lift=True, universe_evaluable=True, tag_kinds="", neutral_formula=F_ION,
                         tags="ladder: CF2 chain 2, 2 route-tagged anchor(s): x -- tag",
                         ch2_series="CH2 chain 3, beside the CF2 ladder"))
    assert not MS2._names_3c(row)
    assert MS2._names_3c(row, {"series_name_hold": "off"})
    assert MS2._names_3c(row.copy().replace({row.ch2_series: "CH2 chain 2, beside the CF2 ladder"}))
    assert MS2._names_3c(row.copy().replace({row.ch2_series: ""}))


# --------------------------------------------------------------------------- option off == no hold, on every column
# [M-H]- rows on a nitrate source with the fluorinated family open, C10H10F4O2 named by one compound, its CH2
# neighbours C9H8F4O2 / C11H12F4O2 / C12H14F4O2 (4 members, held) and its CF2 chain C9H10F2O2 / C11H10F6O2 /
# C12H10F8O2 / C13H10F10O2 (best unit CF2: 4-long unanchored, or route-anchored). PROBE3: the CH2 chain 3 members (no
# hold) beside a 3-long CF2 chain.
PROBE = (F_ION, *F_CH2, F_CH2_4, *F_CF2, F_CF2_3, F_CF2_4)
PROBE3 = (F_ION, *F_CH2, *F_CF2, F_CF2_3)


def _probe(monkeypatch, *, anchored, opts=None, named=True, formulas=PROBE):
    from peaky.assignment.levels import space as SP
    from tests import test_levels_decide as TD
    with monkeypatch.context() as m:
        if anchored:
            _anchored(m, F_CF2)
        with_universe(m, uv_named({F_ION: NAME} if named else {"C30H50O": "unrelated"}))
        S = TD._prepared([dict(_row(f), committed_plausible=True) for f in formulas])
        S.ctx.space = SP.Space("NO3", "ambient-air", [], ("fluorinated",))
        S.level_options = opts
        return TD._level(S)


def _no_hold(monkeypatch, **kw):
    """The record with the hold taken out (series_held -> 0, no chain fact): the rule without it."""
    with monkeypatch.context() as m:
        m.setattr(RT, "unit_chain_len", lambda h, unit="CH2": 0)
        m.setattr(NM, "series_held", lambda row, opts=None: 0)
        return _probe(monkeypatch, **kw)


@pytest.mark.parametrize("anchored", [True, False])
def test_option_off_is_the_record_without_the_hold_on_every_base_column(monkeypatch, anchored):
    """The option off changes no base column; the chain fact column is written whatever the option."""
    off = _probe(monkeypatch, anchored=anchored, opts={"series_name_hold": "off"})
    base = _no_hold(monkeypatch, anchored=anchored)
    assert list(off.columns) == list(base.columns)
    for c in off.columns:
        if c == NM.CH2_SERIES_COLUMN:
            continue
        assert list(off[c].astype(str)) == list(base[c].astype(str)), c
    r = off.set_index("neutral_formula").loc[F_ION]
    assert r.evidence_level == "3c" and r.universe_name == NAME
    assert r.ch2_series == f"CH2 chain 3, beside the CF2 {'ladder' if anchored else 'chain'}"
    assert set(base[NM.CH2_SERIES_COLUMN]) == {""}


@pytest.mark.parametrize("anchored", [True, False])
def test_the_chain_fact_is_the_same_whatever_the_option_and_the_names(monkeypatch, anchored):
    on = _probe(monkeypatch, anchored=anchored)
    for kw in (dict(opts={"series_name_hold": "off"}), dict(named=False),
               dict(named=False, opts={"series_name_hold": "off"})):
        other = _probe(monkeypatch, anchored=anchored, **kw)
        assert list(other[NM.CH2_SERIES_COLUMN]) == list(on[NM.CH2_SERIES_COLUMN]), kw


@pytest.mark.parametrize("anchored", [True, False])
def test_option_on_holds_the_named_probe_row_only(monkeypatch, anchored):
    on = _probe(monkeypatch, anchored=anchored).set_index("neutral_formula")
    r = on.loc[F_ION]
    assert r.split_pinned and r.evidence_level == "4a" and r.universe_name == NAME
    assert r.ch2_series == f"CH2 chain 3, beside the CF2 {'ladder' if anchored else 'chain'}"
    for f in PROBE[1:]:          # pinned rows nobody names: nothing to hold
        assert NM.SERIES_HOLD_KIND not in on.loc[f, "tag_kinds"].split("|"), f


@pytest.mark.parametrize("anchored", [True, False])
def test_option_on_equals_off_where_the_ch2_chain_is_3_members(monkeypatch, anchored):
    """PROBE3: a 3-member CH2 chain beside the CF2 chain holds nothing, so the option decides nothing: on == off on
    every column, the named row at 3c."""
    on = _probe(monkeypatch, anchored=anchored, formulas=PROBE3)
    off = _probe(monkeypatch, anchored=anchored, formulas=PROBE3, opts={"series_name_hold": "off"})
    assert list(on.columns) == list(off.columns)
    for c in on.columns:
        assert list(on[c].astype(str)) == list(off[c].astype(str)), c
    r = on.set_index("neutral_formula").loc[F_ION]
    assert r.split_pinned and r.evidence_level == "3c" and r.universe_name == NAME


def test_a_pinned_row_nobody_names_is_the_same_on_and_off(monkeypatch):
    on = _probe(monkeypatch, anchored=False, named=False)
    off = _probe(monkeypatch, anchored=False, named=False, opts={"series_name_hold": "off"})
    assert on.set_index("neutral_formula").loc[F_ION, "split_pinned"]
    for c in on.columns:
        assert list(on[c].astype(str)) == list(off[c].astype(str)), c


# --------------------------------------------------------------------------- the hold decided at naming time
# a names-only re-name (calfile.rename_run: levels.naming on the record read back from its table) and the MS2 routes
# decide the hold from the record's chain fact and the options in force then, never from what the level-time naming
# wrote: a run levelled without names, or with the hold off, and named afterwards keeps a series member where a full
# run keeps it
def _rename(rec, *, opts=None, named=True):
    uv = uv_named({F_ION: NAME} if named else {"C30H50O": "unrelated"})
    return NM.apply(_read_back(rec), uv, opts=opts)


def _same_record(a: pd.DataFrame, b: pd.DataFrame):
    a, b = _as_written(a), _as_written(b)
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        assert list(a[c]) == list(b[c]), (c, [(x, y) for x, y in zip(a[c], b[c]) if x != y][:2])


@pytest.mark.parametrize("anchored", [True, False])
def test_levelled_without_names_then_named_keeps_the_member_at_4a_as_a_full_run(monkeypatch, anchored):
    full = _probe(monkeypatch, anchored=anchored)
    bare = _probe(monkeypatch, anchored=anchored, named=False)
    assert bare.set_index("neutral_formula").loc[F_ION, "universe_name"] == ""
    named = _rename(bare)
    r = named.set_index("neutral_formula").loc[F_ION]
    assert r.evidence_level == "4a" and r.universe_name == NAME
    assert r.rule_3c_why.startswith("CH2 series member (4 members, the ion included)")
    assert any(t.startswith(NM.SERIES_HOLD_TAG + NAME) for t in r.tags.split(" | "))
    _same_record(named, _rename(full))
    assert list(named["evidence_level"]) == list(full["evidence_level"])


@pytest.mark.parametrize("anchored", [True, False])
def test_levelled_with_the_hold_off_then_renamed_with_it_on_is_held(monkeypatch, anchored):
    full = _probe(monkeypatch, anchored=anchored)
    off = _probe(monkeypatch, anchored=anchored, opts={"series_name_hold": "off"})
    assert off.set_index("neutral_formula").loc[F_ION, "evidence_level"] == "3c"
    on = _rename(off, opts={"series_name_hold": "on"})
    r = on.set_index("neutral_formula").loc[F_ION]
    assert r.evidence_level == "4a" and NM.SERIES_HOLD_KIND in r.tag_kinds.split("|")
    assert not any(t.startswith("universe: single compound") for t in r.tags.split(" | "))
    assert list(on["evidence_level"]) == list(full["evidence_level"])
    # the level is the full run's, the texts are not: the re-name moves the row off 3c through naming's rewrite of
    # any moved row, which keeps the name's universe texts (a 'universe: single named compound: <name>' tag, its
    # 'universe name' kind, an evidence segment); the full run never lifted the row and carries none of them
    f = full.set_index("neutral_formula").loc[F_ION]
    assert any(t.startswith("universe: single named compound: " + NAME) for t in r.tags.split(" | "))
    assert not any(t.startswith("universe: single named compound: ") for t in str(f.tags).split(" | "))
    assert "universe name" in r.tag_kinds.split("|") and "universe name" not in str(f.tag_kinds).split("|")
    assert " · universe: " in r.evidence and " · universe: " not in str(f.evidence)


@pytest.mark.parametrize("anchored", [True, False])
def test_levelled_with_the_hold_on_then_renamed_with_it_off_is_lifted(monkeypatch, anchored):
    on = _probe(monkeypatch, anchored=anchored)
    assert on.set_index("neutral_formula").loc[F_ION, "evidence_level"] == "4a"
    off = _rename(on, opts={"series_name_hold": "off"})
    r = off.set_index("neutral_formula").loc[F_ION]
    assert r.evidence_level == "3c" and r.universe_name == NAME
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|")
    assert not any(t.startswith(NM.SERIES_HOLD_TAG) for t in r.tags.split(" | "))
    assert NM.SERIES_HOLD_SEG not in r.would_lift
    full_off = _probe(monkeypatch, anchored=anchored, opts={"series_name_hold": "off"})
    assert list(off["evidence_level"]) == list(full_off["evidence_level"])


def test_a_re_name_with_no_names_leaves_no_hold_text(monkeypatch):
    on = _probe(monkeypatch, anchored=False)
    r = _rename(on, named=False).set_index("neutral_formula").loc[F_ION]
    assert r.evidence_level == "4a" and r.universe_name == ""
    assert NM.SERIES_HOLD_KIND not in r.tag_kinds.split("|") and NM.SERIES_HOLD_SEG not in r.would_lift


def _ms2_precedence(row, opts=None):
    """levels.ms2's precedence route on one 5a record row whose competitor MS2 beat (Orbitrap)."""
    from tests.test_levels_ms2 import _facts
    f = _facts(dict(parent_mz=float(row["mz"]), ion=row["ion"], ion_mz=float(row["mz"]), adduct=row["adduct"],
                    role="target", ion_established=True, beaten_rivals="C9H11O5-",
                    ion_how="MS2 arbitration: supported", release=False, release_share=float("nan"), release_how="",
                    loss="", loss_text="", loss_products="", loss_how=""))
    return MS2.apply(pd.DataFrame([row]), f, tof=False, opts=opts, uv=uv_named({row["neutral_formula"]: NAME})).iloc[0]


def _ms2_row(**kw):
    from peaky.assignment.levels import scale as SC
    n, a = "C10H16O4", "[M-H]-"
    row = dict(neutral_formula=n, adduct=a, ion="C10H15O4-", mz="199.09758", evidence_level="5a", rung_facts="",
               split_pinned=True, tag_kinds="", tags="", ceilings="", competitors_left="C9H12O5 [M-H]-",
               positive_fact="", universe_lift=True, universe_evaluable=True, would_lift="", evidence="",
               rejected_by="", rejected_note="", untested="", untested_why="", split_how="pinned", fact_family="",
               rung_base="", test_set=SC.TEST_SET_ORBITRAP, ion_only_reading=False, rule_3c_why="", ch2_series="")
    row.update(kw)
    return row


def test_the_ms2_precedence_reads_the_hold_from_the_chain_fact():
    """A 5a whose competitor MS2 beat, split pinned, its formula named by one compound: 3c on 4b -- unless the row's
    chain fact puts it on a CH2 series of >= 4 members (no tag of the level-time naming needed); the option off
    lifts it again."""
    assert _ms2_precedence(_ms2_row()).evidence_level == "3c"
    held = _ms2_precedence(_ms2_row(ch2_series="CH2 chain 3"))
    assert held.evidence_level == "4b"
    assert _ms2_precedence(_ms2_row(ch2_series="CH2 chain 3, beside the CF2 chain")).evidence_level == "4b"
    assert _ms2_precedence(_ms2_row(ch2_series="CH2 chain 2")).evidence_level == "3c"
    assert _ms2_precedence(_ms2_row(ch2_series="CH2 chain 3"), {"series_name_hold": "off"}).evidence_level == "3c"


def test_the_ms2_texts_of_a_held_row_say_the_hold():
    """An MS2-made 4a (the release fact) on a CH2 series: its would-lift's 3c segment and rule_3c_why say the hold,
    read from the chain fact."""
    out = pd.DataFrame([_ms2_row(evidence_level="4b", competitors_left="", ch2_series="CH2 chain 3")])
    r = out.iloc[0]
    uv = uv_named({r["neutral_formula"]: NAME})
    MS2._naming_texts(out, 0, r, "4a", True, uv)
    assert out.at[0, "would_lift"].startswith(NM.SERIES_HOLD_SEG)
    assert out.at[0, "rule_3c_why"].startswith("CH2 series member (4 members")
    out2 = pd.DataFrame([_ms2_row(evidence_level="4b", competitors_left="", ch2_series="CH2 chain 3")])
    MS2._naming_texts(out2, 0, out2.iloc[0], "4a", True, uv, {"series_name_hold": "off"})
    assert not out2.at[0, "would_lift"].startswith(NM.SERIES_HOLD_SEG)


# --------------------------------------------------------------------------- relevel --names-only end to end
def _names_only_run(tmp_path, summary_opts=None):
    """A levelled run directory whose record says the 4b row C17H5O11 is a CH2 chain member (4 members), its batch
    summary recording ``summary_opts`` as the run's level options."""
    import os
    from tests.test_relevel_universe import _run
    summ = {"evidence_levels": {}, **({"level_options": summary_opts} if summary_opts else {})}
    run = _run(tmp_path, name="run", summary=summ)
    p = os.path.join(run, "tables", "evidence_levels.csv")
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df["ch2_series"] = ["CH2 chain 3", "", ""]
    df.to_csv(p, index=False)
    return run


@pytest.mark.parametrize("recorded,given,want", [
    (None, None, "4b"),
    (None, {"series_name_hold": "off"}, "3c"),
    ({"series_name_hold": "off"}, None, "3c"),
    ({"series_name_hold": "off"}, {"series_name_hold": "on"}, "4b"),
])
def test_relevel_names_only_decides_the_hold_from_the_column_and_the_options_in_force(tmp_path, recorded, given,
                                                                                        want):
    """calfile.rename_run reads ch2_series from the record and decides the hold with the options in force: the ones
    given on the command line, else the ones the run recorded, else the defaults (on)."""
    import os
    from peaky.assignment import calfile as CF
    from peaky.assignment.levels import universe as UV
    from tests.test_relevel_universe import _bundle
    bundle, roles, _ = _bundle(tmp_path)
    run = _names_only_run(tmp_path, recorded)
    out = str(tmp_path / "out")
    try:
        CF.rename_run(run, out_dir=out, universe=bundle, universe_roles=roles, level_options=given,
                      log=lambda *a: None)
    finally:
        UV.configure()
    lv = pd.read_csv(os.path.join(out, "tables", "evidence_levels.csv"), dtype=str, keep_default_na=False)
    r = lv.set_index("neutral_formula").loc["C17H5O11"]
    assert r.evidence_level == want
    assert r.ch2_series == "CH2 chain 3"
    assert (NM.SERIES_HOLD_KIND in r.tag_kinds.split("|")) == (want == "4b")


# --------------------------------------------------------------------------- a member the MS2 release pins
REL_ION = "C10H16O4"
REL_SERIES = ("C8H12O4", "C9H14O4", REL_ION, "C11H18O4")


def _release_rows(series=True):
    rows = [dict(neutral_formula=f, adduct="[M+NO3]-", committed_matched="C", committed_matched_lines="13C",
                 committed_plausible=True) for f in (REL_SERIES if series else ()) if f != REL_ION]
    rows.append(dict(neutral_formula=REL_ION, adduct="[M+NO3]-", committed_matched="", committed_matched_lines="",
                     committed_plausible=True))
    return rows


@pytest.mark.parametrize("level_opts", [None, {"series_name_hold": "off"}])
def test_a_member_unpinned_at_level_time_and_pinned_by_the_ms2_release_stays_held(monkeypatch, level_opts):
    """A CH2 series member (4 members, [M+NO3]-) whose split is open at level time carries its chain fact all the
    same (ch2_series is written on every row, pinned or not); the MS2 release pins it to 4a, and the naming at that
    step holds it there (no 3c from one named compound), with the hold on or off at level time; with the hold off at
    the MS2 step it lifts to 3c."""
    from tests.test_levels_ms2 import _fact, _facts
    f = _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True))
    uv = with_universe(monkeypatch, uv_named({REL_ION: NAME}))
    S = _prepared(_release_rows())
    S.level_options = level_opts
    rec = _level(S)
    r0 = rec.set_index("neutral_formula").loc[REL_ION]
    assert not r0.split_pinned and r0.evidence_level not in ("4a", "4b", "3c")
    assert r0.ch2_series == "CH2 chain 3"
    held = MS2.apply(rec, f, tof=False, opts=None, uv=uv).set_index("neutral_formula").loc[REL_ION]
    assert held.evidence_level == "4a" and held.rule_3c_why.startswith("CH2 series member (4 members")
    lifted = MS2.apply(rec, f, tof=False, opts={"series_name_hold": "off"}, uv=uv).set_index("neutral_formula")
    assert lifted.loc[REL_ION, "evidence_level"] == "3c"


def test_the_same_release_off_a_series_lifts_to_3c(monkeypatch):
    from tests.test_levels_ms2 import _fact, _facts
    f = _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True))
    uv = with_universe(monkeypatch, uv_named({REL_ION: NAME}))
    rec = _level(_prepared(_release_rows(series=False)))
    assert rec.set_index("neutral_formula").loc[REL_ION, "ch2_series"] == ""
    r = MS2.apply(rec, f, tof=False, opts=None, uv=uv).set_index("neutral_formula").loc[REL_ION]
    assert r.evidence_level == "3c"


# --------------------------------------------------------------------------- the series hold before the TOF hold
def test_on_a_tof_row_without_a_positive_fact_the_series_hold_comes_before_the_tof_hold(monkeypatch):
    """A pinned 4b row (no positive fact) on a 4-member CH2 series, named on a TOF run with tof_3c_base = 4a: both
    holds keep it at 4b; the series hold is checked first, so the why, the would-lift and the tags say the series
    hold and not the TOF rule. With the series hold off the TOF hold says why."""
    rows = [_row("C9H14O4"), _row("C10H16O4"), dict(_row(MID), committed_matched="", committed_matched_lines=""),
            _row("C12H20O4")]
    rec, uv = _rec(rows, monkeypatch)
    base = rec.reset_index()
    r = NM.apply(base, uv, tof=True, opts={"tof_3c_base": "4a"}).set_index("neutral_formula").loc[MID]
    assert r.evidence_level == "4b" and r.positive_fact == ""
    assert r.rule_3c_why.startswith("CH2 series member (4 members")
    assert NM.SERIES_HOLD_SEG in r.would_lift and NM.TOF_3C_NEEDS_FACT_TAG not in r.would_lift
    assert NM.TOF_3C_NEEDS_FACT_TAG not in r.tags.split(" | ")
    assert any(t.startswith(NM.SERIES_HOLD_TAG) for t in r.tags.split(" | "))
    t = NM.apply(base, uv, tof=True, opts={"tof_3c_base": "4a", "series_name_hold": "off"})
    t = t.set_index("neutral_formula").loc[MID]
    assert t.evidence_level == "4b" and t.rule_3c_why == NM.TOF_3C_NEEDS_FACT_TAG
    assert NM.SERIES_HOLD_SEG not in t.would_lift and NM.TOF_3C_NEEDS_FACT_TAG in t.tags.split(" | ")
