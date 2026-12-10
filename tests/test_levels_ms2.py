"""MS2 on the evidence scale (peaky.assignment.levels.ms2; docs/EVIDENCE_LEVELS.md §7.4).

A loss: a neutral loss gives 3b only on a 4a, and only for a loss the MS2 facts carry (a pair above its own mass decoys);
the row names the loss. Ion and split: MS2 may establish the ion and the split, with precedence over MS1 5a / 5b; levels 1-3
build on 4a. No 3a. One fact lifts one rung (the release is a 4a fact, the loss the 3b fact). Synthetic,
offline: the pair rows come from the decision's own hand-built sources (tests.test_levels_decide)."""
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import ms2 as MS
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import source as SRC
from peaky.ms2 import levelfacts as LF
from tests.test_levels_decide import ACID, ORBI, _file, _level, _prepared, _summary

ACID_ION = "C10H15O4-"
RIVAL = "C9H11O5-"


def _fact(ion=ACID_ION, adduct="[M-H]-", *, est=False, beaten="", release=False, loss=""):
    return dict(parent_mz=199.0976, ion=ion, ion_mz=199.0976, adduct=adduct, role="target", ion_established=est,
                beaten_rivals=beaten, ion_how=("MS2 arbitration: supported over " + beaten) if est else "",
                release=release, release_share=0.8 if release else float("nan"),
                release_how="reagent release 80 % of its own products" if release else "",
                loss=loss, loss_text=f"-{loss} from {adduct}" if loss else "", loss_products="C9H15O2-" if loss else "",
                loss_how=f"-{loss} from {adduct}: product(s) C9H15O2- attributed to it alone" if loss else "")


def _facts(*rows):
    return pd.DataFrame(list(rows), columns=list(LF.LEVEL_FACT_COLUMNS))


def _rows(rows, **kw):
    return _level(_prepared(rows, **kw))


def _ms2(rows, facts, **kw):
    return MS.apply(_rows(rows, **kw), facts)


# --------------------------------------------------------------------------- the vocabulary
def test_3b_is_emitted_and_3a_2a_2b_are_not():
    assert "3b" in SC.LEVELS and SC.LEVELS == ["2c", "3b", "3c", "4a", "4b", "4c", "5a", "5b"]
    assert not {"3a", "2a", "2b"} & set(SC.LEVELS)
    assert SC.LEVEL_TEXT["3b"] == "3b (4a + an MS2 neutral loss above its own mass decoys)"
    assert SC.claim_class("3b") == "neutral"


def test_the_ms2_fact_kinds_sit_on_their_rungs():
    assert MS.RELEASE_KIND in DC.RUNG_KINDS["4a"] and DC.RUNG_KINDS["3b"] == frozenset({MS.LOSS_KIND})
    assert DC.used_once([("4a", {MS.RELEASE_KIND}), ("3b", {MS.LOSS_KIND})])
    assert not DC.used_once([("4a", {MS.LOSS_KIND})])         # a loss is never a 4a fact
    assert not DC.used_once([("3b", {MS.RELEASE_KIND})])      # nor the release a 3b fact


# --------------------------------------------------------------------------- 3b (a class loss)
def test_3b_a_4a_with_a_qualifying_loss():
    r = _ms2([ACID], _facts(_fact(loss="CO2"))).iloc[0]
    assert r.evidence_level == "3b" and r.claim == "neutral"
    assert r.ms2_loss == "-CO2 from [M-H]-"
    assert r.rung_facts == "4a: own isotope line | 3b: MS2 neutral loss"
    assert r.evidence.startswith(SC.LEVEL_TEXT["3b"] + " · MS2: ")
    assert " · MS1 4a: 4a (ion confirmed by a measured line, split by exclusion)" in r.evidence
    assert r.fact_family == "ion"
    assert "MS2 neutral loss" in r.tag_kinds.split("|")
    assert r.would_lift == MS.LIFT_3B


def test_3b_mutant_no_loss_stays_4a():
    r = _ms2([ACID], _facts(_fact())).iloc[0]
    assert r.evidence_level == "4a" and r.ms2_loss == ""


def test_3b_mutant_a_4b_with_a_loss_stays_4b():
    """Level 3 builds on 4a: a loss on a pair with no positive fact lifts nothing, and the row says so."""
    row = dict(ACID, committed_matched="", committed_matched_lines="")
    r0 = _rows([row]).iloc[0]
    assert r0.evidence_level == "4b"
    r = _ms2([row], _facts(_fact(loss="CO2"))).iloc[0]
    assert r.evidence_level == "4b" and r.ms2_loss == "-CO2 from [M-H]-"
    assert MS.LOSS_WAITS in r.would_lift and r.rung_facts == ""


def test_a_fact_of_another_adduct_does_not_apply():
    r = _ms2([ACID], _facts(_fact(adduct="[M+NO3]-", ion="C10H16NO7-", loss="CO2"))).iloc[0]
    assert r.evidence_level == "4a" and r.ms2_facts == ""


def test_no_facts_change_nothing():
    base = _rows([ACID])
    for facts in (None, _facts()):
        out = MS.apply(base, facts)
        assert out.drop(columns=list(MS.MS2_COLUMNS)).equals(base)
        assert (out[list(MS.MS2_COLUMNS)] == "").all().all()


# --------------------------------------------------------------------------- precedence over 5a / 5b
def _left(r):
    return r.competitors_left


COMP = [("C10H16O4", "[M-H]-", "C9H12O5", "[M-H]-", "left")]


NOFACT = dict(ACID, committed_matched="", committed_matched_lines="")


def test_5a_then_ms2_arbitration_beats_the_competitor():
    r0 = _rows([NOFACT], comps=COMP).iloc[0]
    assert r0.evidence_level == "5a" and _left(r0) == "C9H12O5 [M-H]-"
    r = _ms2([NOFACT], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP).iloc[0]
    assert r.evidence_level == "4b" and r.claim == "neutral"      # pinned, no fact: the neutral by exclusion (the level gradient)
    assert r.ms2_precedence.startswith("MS2 over MS1 5a: MS2 arbitration: supported over C9H11O5-")
    assert r.would_lift.startswith("4a needs a positive fact")


def test_5a_with_its_competitor_beaten_keeps_its_ms1_pin_and_fact():
    """Over a 5a only the competitor held the pair: once MS2 beats it the MS1 split and own 13C line stand (4a)."""
    r = _ms2([ACID], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP).iloc[0]
    assert r.evidence_level == "4a" and r.rung_facts == "4a: own isotope line"
    # no universe installed: the rule's own 3c text, then the MS2 3b, then the split stays by exclusion (words only)
    assert r.would_lift == NM.would_lift_3c(None, False) + "; " + MS.LIFT_3B_MS2 + "; " + DC.LIFT_SPLIT_FACT
    assert r.evidence.startswith("4a (ion confirmed by a measured line, split by exclusion) · MS2: ")


def test_5a_with_its_competitor_beaten_and_a_cited_name_is_3c(monkeypatch):
    from tests.test_levels_decide import NITROPHENOL, _cited
    lists = _cited(monkeypatch)
    comps = [("C6H5NO3", "[M-H]-", "C5H5N3O2", "[M-H]-", "left")]
    assert _rows([NITROPHENOL], comps=comps, lists=lists).iloc[0].evidence_level == "5a"
    f = _facts(_fact(ion="C6H4NO3-", est=True, beaten="C5H4N3O2-"))
    r = _ms2([NITROPHENOL], f, comps=comps, lists=lists).iloc[0]
    assert r.evidence_level == "3c" and r.rung_facts == "4a: own isotope line | 3c: single named compound"


def test_5a_mutant_the_competitor_is_not_among_the_beaten_rivals():
    r = _ms2([ACID], _facts(_fact(est=True, beaten="C8H7O6-")), comps=COMP).iloc[0]
    assert r.evidence_level == "5a"
    assert "not tested by the arbitration: C9H12O5 [M-H]-" in r.ms2_precedence


def test_5a_mutant_no_arbitration_no_precedence():
    r = _ms2([ACID], _facts(_fact(loss="CO2")), comps=COMP).iloc[0]
    assert r.evidence_level == "5a" and r.ms2_precedence == ""


def test_5b_then_ms2_clears_the_rejection_and_records_it():
    row = dict(ACID, iso_veto=True, committed_reasons="carbon count")
    r0 = _rows([row]).iloc[0]
    assert r0.evidence_level == "5b"
    r = _ms2([row], _facts(_fact(est=True, beaten=RIVAL))).iloc[0]
    assert r.evidence_level == "4c" and r.claim == "ion"          # over a 5b the MS1 split does not count (the level gradient: 4c)
    assert r.ion_only_why == "split open: the MS1 split does not count over an MS1 5b (MS2 precedence)"
    assert r.ms2_precedence.startswith("MS2 over MS1 5b: ")
    assert r.rejected_by == "" and r.rejected_note == "" and r.untested == "" and r.untested_why == ""
    assert "MS1 5b: 5b" in r.evidence


# --------------------------------------------------------------------------- ceilings
def test_5a_held_by_a_ceiling_is_not_lifted():
    """MS2 lifts a 5a only where a competitor was all that held it: a 5a ceiling (here low engine confidence) is no
    competitor the arbitration can beat."""
    row = dict(ACID, lowconf=True)
    r0 = _rows([row]).iloc[0]
    assert r0.evidence_level == "5a" and r0.ceilings == "low_confidence" and r0.competitors_left == ""
    r = _ms2([row], _facts(_fact(est=True, beaten=RIVAL))).iloc[0]
    assert r.evidence_level == "5a" and r.ceilings == "low_confidence"
    assert r.ms2_precedence.startswith("MS1 5a held by a ceiling (low_confidence)")


def test_mutant_a_5a_held_by_a_competitor_and_a_ceiling_is_not_lifted_either():
    row = dict(ACID, lowconf=True)
    r0 = _rows([row], comps=COMP).iloc[0]
    assert r0.evidence_level == "5a" and r0.ceilings == "low_confidence"
    r = _ms2([row], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP).iloc[0]
    assert r.evidence_level == "5a" and "held by a ceiling" in r.ms2_precedence


def test_a_5b_with_a_ceiling_beneath_its_rejection_is_not_lifted():
    """The ceiling would hold once the rejection is gone: the 5b stands, and says so."""
    row = dict(ACID, lowconf=True, iso_veto=True, iso_note="REQ: x")
    r0 = _rows([row]).iloc[0]
    assert r0.evidence_level == "5b" and r0.ceilings == "" and "ceiling under 5b: low_confidence" in r0.tag_kinds
    r = _ms2([row], _facts(_fact(est=True, beaten=RIVAL))).iloc[0]
    assert r.evidence_level == "5b" and r.rejected_by == "contradicted_required_line_absent"
    assert r.ms2_precedence.startswith("MS1 5b held by a ceiling beneath its rejection (low_confidence)")


def test_a_lifted_row_carries_no_ceiling():
    row = dict(ACID, iso_veto=True, iso_note="REQ: x")
    out = _ms2([row], _facts(_fact(est=True, beaten=RIVAL)))
    out.loc[0, "ceilings"] = "low_confidence"           # a stale ceiling on the 5b row (a legacy frame)
    r = MS.apply(out.drop(columns=list(MS.MS2_COLUMNS)).assign(evidence_level="5b"),
                 _facts(_fact(est=True, beaten=RIVAL))).iloc[0]
    assert r.evidence_level == "4c" and r.ceilings == ""


# --------------------------------------------------------------------------- the list-rescue withholding under MS2
def test_an_ms2_made_4a_takes_no_3c_from_a_list_that_rescued_the_lead_on_a_split_open_row(monkeypatch):
    from tests.test_levels_decide import _cited
    lists = _cited(monkeypatch)
    row = dict(neutral_formula="C6H5NO3", adduct="[M+NO3]-")
    lead = {("C6H5NO3", "[M+NO3]-"): "reflist_dim"}
    r0 = _rows([row], lists=lists, lead_by=lead).iloc[0]
    assert r0.evidence_level == "4c" and not r0.split_pinned
    assert "3c withheld (list rescued the lead)" in r0.tag_kinds.split("|")
    r = _ms2([row], _facts(_fact(ion="C6H5N2O6-", adduct="[M+NO3]-", release=True)), lists=lists,
             lead_by=lead).iloc[0]
    assert r.evidence_level == "4a" and r.split_pinned and r.ion_only_why == "" and r.fact_kind == "split: MS2 release"
    assert r.fact_family == "split" and r.evidence.startswith("4a (split measured) · MS2: ")


def test_mutant_without_the_rescue_the_ms2_made_4a_takes_its_3c(monkeypatch):
    from tests.test_levels_decide import _cited
    lists = _cited(monkeypatch)
    row = dict(neutral_formula="C6H5NO3", adduct="[M+NO3]-")
    r0 = _rows([row], lists=lists).iloc[0]
    assert r0.evidence_level == "4c" and "3c withheld (list rescued the lead)" not in r0.tag_kinds.split("|")
    r = _ms2([row], _facts(_fact(ion="C6H5N2O6-", adduct="[M+NO3]-", release=True)), lists=lists).iloc[0]
    assert r.evidence_level == "3c"


def test_an_ms2_lift_takes_no_3c_from_a_reading_an_uncited_list_rescued(monkeypatch):
    """The list-rescue withholding on every 3c route: an uncited list rescued the reading (lead_by reflist_dim). decide writes the
    withheld tag kind on every lead_reflist row below 3c, levels.naming withholds the universe lift (it reads
    the lead) and holds the pinned row at 4b; the MS2 release that makes it 4a gives no 3c either,
    nor MS2 precedence over a 5a."""
    from peaky.assignment.levels import lists as LS
    from tests.test_levels_citable import _Snap
    from tests.universe_fixtures import uv_named, with_universe
    with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
    cat = {"expert_names": _Snap("C10H16O4", "test acid", version="", doi="")}
    lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]], catalog=cat)
    row = dict(ACID, adduct="[M+NO3]-", committed_matched="", committed_matched_lines="", lead_fact=True)
    lead = {("C10H16O4", "[M+NO3]-"): "reflist_dim"}                 # the tentative lead a list rescued
    kw = dict(lists=lists, lead_by=lead, decomp=["[M+NO3]-"])
    r0 = _rows([row], **kw).iloc[0]
    assert r0.evidence_level == "4b" and r0.rule_3c_why == NM.WITHHELD_WHY
    assert DC.WITHHELD_KIND in r0.tag_kinds.split("|")
    r = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True)), **kw).iloc[0]
    assert r.evidence_level == "4a" and r.rule_3c_why == NM.WITHHELD_WHY
    lead = {("C10H16O4", "[M-H]-"): "reflist_dim"}
    held = dict(NOFACT, lead_fact=True)
    r0 = _rows([held], comps=COMP, lists=lists, lead_by=lead).iloc[0]
    assert r0.evidence_level == "5a" and DC.WITHHELD_KIND in r0.tag_kinds.split("|")      # decide writes it
    r = _ms2([held], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP, lists=lists, lead_by=lead).iloc[0]
    assert r.evidence_level == "4b" and r.rule_3c_why == NM.WITHHELD_WHY


def test_an_ms2_lift_takes_no_3c_from_an_unpinned_row_whose_lifted_lead_an_uncited_list_rescued(monkeypatch):
    """The list-rescue withholding on every 3c route: a reflist_dim lead that left no 'lead:' tag (lead_fact False) on a row below
    3c that naming skips (unpinned 5a, split-open 4c) and an uncited list (no cited-hit C47 tag). decide writes the
    withheld tag kind on every lead_reflist row below 3c, so MS2 precedence over the 5a and the reagent release that
    makes the 4c a 4a give no 3c."""
    from peaky.assignment.levels import lists as LS
    from tests.test_levels_citable import _Snap
    from tests.universe_fixtures import uv_named, with_universe
    with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
    cat = {"expert_names": _Snap("C10H16O4", "test acid", version="", doi="")}
    lists = LS.ContextLists("negative", "ambient-air", [["expert_names", ""]], catalog=cat)
    lead = {("C10H16O4", "[M-H]-"): "reflist_dim"}
    held = dict(NOFACT, lead_fact=False)
    r0 = _rows([held], comps=COMP, lists=lists, lead_by=lead).iloc[0]
    assert r0.evidence_level == "5a" and DC.WITHHELD_KIND in r0.tag_kinds.split("|")
    r = _ms2([held], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP, lists=lists, lead_by=lead).iloc[0]
    assert r.evidence_level == "4b" and r.rule_3c_why == NM.WITHHELD_WHY
    row = dict(ACID, adduct="[M+NO3]-", committed_matched="", committed_matched_lines="", lead_fact=False)
    lead = {("C10H16O4", "[M+NO3]-"): "reflist_dim"}
    r0 = _rows([row], lists=lists, lead_by=lead).iloc[0]
    assert r0.evidence_level == "4c" and DC.WITHHELD_KIND in r0.tag_kinds.split("|")
    r = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True)), lists=lists,
             lead_by=lead).iloc[0]
    assert r.evidence_level == "4a" and r.rule_3c_why == NM.WITHHELD_WHY


# --------------------------------------------------------------------------- the reagent release (the split)
NH4_ROW = dict(neutral_formula="C10H16O4", adduct="[M+NH4]+")


def test_release_is_the_4a_fact_and_a_loss_then_the_3b_fact():
    """5a -> 4b (the ion, by arbitration: no rung) -> 4a (the release) -> 3b (the loss): two facts, two rungs."""
    ion = "C10H20NO4+"
    comps = [("C10H16O4", "[M-H]-", "C9H12O5", "[M-H]-", "left")]
    f = _facts(_fact(est=True, beaten=RIVAL, release=True, loss="CO2"))
    r = _ms2([NOFACT], f, comps=comps).iloc[0]
    # [M-H]- adds no group: no release there -- the 4b stays, and the loss waits
    assert r.evidence_level == "4b" and MS.LOSS_WAITS in r.would_lift and r.rung_facts == ""
    f2 = _facts(_fact(ion=ion, adduct="[M+NH4]+", est=True, beaten="C9H16NO5+", release=True, loss="H2O2"))
    comps2 = [("C10H16O4", "[M+NH4]+", "C9H12O5", "[M+NH4]+", "left")]
    r2 = MS.apply(_level(_prepared([NH4_ROW], comps=comps2, decomp=["[M+NH4]+"])), f2).iloc[0]
    assert r2.evidence_level == "3b", (r2.evidence_level, r2.ms2_precedence, r2.evidence)
    assert r2.rung_facts == f"4a: {MS.RELEASE_KIND} | 3b: {MS.LOSS_KIND}"
    assert "reagent release 80 %" in r2.positive_fact and r2.split_pinned
    assert r2.ms2_loss == "-H2O2 from [M+NH4]+"


def test_release_lifts_a_split_open_4c_to_4a():
    row = dict(ACID, adduct="[M+NO3]-", committed_matched="", committed_matched_lines="")
    r0 = _rows([row]).iloc[0]
    assert r0.evidence_level == "4c"                              # the old 4b with its split open (the level gradient)
    r = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True))).iloc[0]
    assert r.evidence_level == "4a" and r.rung_facts == f"4a: {MS.RELEASE_KIND}"
    assert r.would_lift == NM.would_lift_3c(None, False) + "; " + MS.LIFT_3B_MS2


def test_release_on_a_split_open_4b_with_an_own_line_names_both_facts():
    row = dict(ACID, adduct="[M+NO3]-")
    assert _rows([row]).iloc[0].evidence_level == "4c"           # the C10H17NO7 [M-H]- decomposition keeps it open
    r = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True))).iloc[0]
    assert r.evidence_level == "4a" and r.split_pinned
    assert r.rung_facts == f"4a: {MS.RELEASE_KIND}, own isotope line"
    assert r.fact_kind == "ion: 13C | split: MS2 release" and r.ion_only_why == "" and r.fact_family == "ion|split"


def test_release_on_a_4a_adds_a_fact_and_no_rung():
    row = dict(ACID, adduct="[M+NO3]-")
    assert _rows([row], decomp=["[M+NO3]-"]).iloc[0].evidence_level == "4a"
    r = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True)), decomp=["[M+NO3]-"]).iloc[0]
    assert r.evidence_level == "4a"
    assert r.rung_facts == f"4a: {MS.RELEASE_KIND}, own isotope line"


def test_an_ms2_4a_whose_formula_permits_one_structure_is_2c():
    row = dict(neutral_formula="H2SO4", adduct="[M+NO3]-")
    assert _rows([row]).iloc[0].evidence_level == "4c"          # split open: the ion only (the level gradient)
    r = _ms2([row], _facts(_fact(ion="H2NO7S-", adduct="[M+NO3]-", release=True, loss=""))).iloc[0]
    assert r.evidence_level == "2c" and r.rung_facts == f"4a: {MS.RELEASE_KIND} | 2c: enumeration"


# --------------------------------------------------------------------------- naming's texts on a row MS2 moves
NITRO_COMPS = [("C6H5NO3", "[M-H]-", "C5H5N3O2", "[M-H]-", "left")]
NITRO_ARB = dict(ion="C6H4NO3-", est=True, beaten="C5H4N3O2-")


def _named_why(n):
    """(rule_3c_why, universe tag) the universe in force gives a lifting formula on a 3c (levels.naming)."""
    from peaky.assignment.levels import universe as UV
    uv = UV.configured()
    return uv.hit(n).why(), NM._universe_tag(uv.hit(n), "3c", NM.version_of(uv))


def test_an_ms2_made_4a_reads_the_universe_rules_3c_text(monkeypatch):
    """levels.naming ran on the MS1 5a: the 4a MS2 makes says the universe rule's 3c text (two compounds here), not
    the pre-universe 'a NAMED context-list entry', and its rule_3c_why reads the formula, not 'ion not established'."""
    from tests.universe_fixtures import uv_many, with_universe
    uv = with_universe(monkeypatch, uv_many("C10H16O4", 2))
    r = _ms2([ACID], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP).iloc[0]
    assert r.evidence_level == "4a"
    assert r.would_lift == (NM.would_lift_3c(uv.hit("C10H16O4"), True) + "; " + MS.LIFT_3B_MS2 + "; "
                            + DC.LIFT_SPLIT_FACT)
    assert r.rule_3c_why == "2 compounds for this formula"


def test_an_ms2_precedence_3c_carries_the_universe_rules_texts(monkeypatch):
    """A 5a MS2 lifts to 3c (precedence), on 4a with its own 13C line and on 4b without: rule_3c_why, the universe
    tag and the ' · universe: ' segment read the rule (naming ran on the 5a), the named-list line the 5a carried goes,
    and on 4b the would-lift names the 4a facts first."""
    from tests.test_levels_decide import NITROPHENOL, _cited
    lists = _cited(monkeypatch)
    nofact = dict(NITROPHENOL, committed_matched="", committed_matched_lines="")
    why, tag = _named_why("C6H5NO3")
    for row, base in ((NITROPHENOL, "4a"), (nofact, "4b")):
        r0 = _rows([row], comps=NITRO_COMPS, lists=lists).iloc[0]
        assert r0.evidence_level == "5a" and r0.rule_3c_why == "ion not established"
        assert "named list, not 3c" in r0.tag_kinds.split("|")
        r = _ms2([row], _facts(_fact(**NITRO_ARB)), comps=NITRO_COMPS, lists=lists).iloc[0]
        assert r.evidence_level == "3c" and r.rung_base == base
        assert r.rule_3c_why == why and r.evidence.endswith(" · universe: " + why)
        tags = NM._split_tags(r.tags)
        assert [t for t in tags if t.startswith("universe: ")] == [tag]
        assert NM.UNIVERSE_TAG_KIND in r.tag_kinds.split("|") and "named list, not 3c" not in r.tag_kinds.split("|")
        assert not [t for t in tags if t.startswith(NM._LEGACY_TAG_PREFIXES)]
        if base == "4b":
            assert r.would_lift == NM.lift_3c_on_4b(MS.LIFT_4B_MS2)
        else:
            assert r.would_lift == "level 2 (MS2 / standards) is not automatic; " + DC.LIFT_SPLIT_FACT


def test_an_ms2_release_3c_carries_the_universe_rules_texts(monkeypatch):
    from tests.test_levels_decide import _cited
    lists = _cited(monkeypatch)
    row = dict(neutral_formula="C6H5NO3", adduct="[M+NO3]-")
    assert _rows([row], lists=lists).iloc[0].rule_3c_why == "not pinned: the split is open"
    r = _ms2([row], _facts(_fact(ion="C6H5N2O6-", adduct="[M+NO3]-", release=True)), lists=lists).iloc[0]
    why, tag = _named_why("C6H5NO3")
    assert r.evidence_level == "3c" and r.rung_base == "4a" and r.rule_3c_why == why
    assert r.evidence.endswith(" · universe: " + why) and tag in NM._split_tags(r.tags)


def test_a_3c_on_4b_the_release_moves_onto_4a_drops_the_4a_facts_from_its_would_lift(monkeypatch):
    from tests.universe_fixtures import uv_named, with_universe
    with_universe(monkeypatch, uv_named({"C10H16O4": "test acid"}))
    row = dict(ACID, adduct="[M+NO3]-", committed_matched="", committed_matched_lines="")
    r0 = _rows([row], decomp=["[M+NO3]-"]).iloc[0]
    assert r0.evidence_level == "3c" and r0.rung_base == "4b" and r0.would_lift.startswith(DC.ORBI_4A_LIFT)
    r = _ms2([row], _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True)), decomp=["[M+NO3]-"]).iloc[0]
    assert r.evidence_level == "3c" and r.rung_base == "4a"
    assert r.would_lift == "level 2 (MS2 / standards) is not automatic"


def test_every_row_ms2_moves_says_its_rule_3c_why_for_the_new_level():
    r = _ms2([NOFACT], _facts(_fact(est=True, beaten=RIVAL)), comps=COMP).iloc[0]          # 5a -> 4b, pinned
    assert r.evidence_level == "4b" and r.rule_3c_why == "not evaluated: no universe installed"
    row = dict(ACID, iso_veto=True, committed_reasons="carbon count")
    r = _ms2([row], _facts(_fact(est=True, beaten=RIVAL))).iloc[0]                          # 5b -> 4c
    assert r.evidence_level == "4c" and r.rule_3c_why == "not pinned: the split is open"
    r = _ms2([dict(neutral_formula="H2SO4", adduct="[M+NO3]-")],
             _facts(_fact(ion="H2NO7S-", adduct="[M+NO3]-", release=True))).iloc[0]          # 4c -> 2c
    assert r.evidence_level == "2c" and r.rule_3c_why == "2c: one structure (above 3c)"
    r = _ms2([ACID], _facts(_fact(loss="CO2"))).iloc[0]                                     # 4a -> 3b
    assert r.evidence_level == "3b" and r.rule_3c_why == "3b: a class from the data"


# --------------------------------------------------------------------------- the source carries the facts
def test_level_source_applies_the_run_inputs_ms2_facts():
    led = _file([("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-")])
    plain = EV.level_source(EV.source_from_frames({"f1": led}, run_inputs=SRC.RunInputs(summary=_summary(ORBI)),
                                                  mode="adapted"))
    ri = SRC.RunInputs(summary=_summary(ORBI), ms2_facts=_facts(_fact(loss="CO2")))
    out = EV.level_source(EV.source_from_frames({"f1": led}, run_inputs=ri, mode="adapted"))
    assert set(MS.MS2_COLUMNS) <= set(out.columns)
    r = out.set_index("neutral_formula").loc["C10H16O4"]
    assert r.ms2_loss == "-CO2 from [M-H]-"
    p = plain.set_index("neutral_formula").loc["C10H16O4"]
    assert r.evidence_level == ("3b" if p.evidence_level == "4a" else p.evidence_level)
    assert out.set_index("neutral_formula").loc["C9H14O4"].ms2_facts == ""


def test_read_facts_reads_one_or_more_analyze_folders(tmp_path):
    for k, f in enumerate(("a", "b")):
        (tmp_path / f).mkdir()
        _facts(_fact(ion=ACID_ION if k == 0 else RIVAL)).to_csv(tmp_path / f / LF.LEVEL_FACTS_FILE, index=False)
    got = MS.read_facts([tmp_path / "a", tmp_path / "b" / LF.LEVEL_FACTS_FILE])
    assert list(got["ion"]) == [ACID_ION, RIVAL] and got["ion_established"].dtype == bool


def test_ms2_precedence_on_a_tof_row_obeys_tof_3c_base_like_naming():
    """A 5a whose competitor MS2 beat, split pinned, no positive fact, formula lifting by name: 3c on 4b on an
    Orbitrap, but on a TOF under tof_3c_base = 4a (the default) it stays 4b -- the rule levels.naming applies, so a
    names-only re-apply of the same row gives the same level."""
    from peaky.assignment.levels import naming as NM
    from tests.universe_fixtures import uv_one
    n, a = "C10H16O4", "[M-H]-"
    row = dict(neutral_formula=n, adduct=a, ion="C10H15O4-", mz="199.09758", evidence_level="5a", rung_facts="",
               split_pinned=True, tag_kinds="", tags="", ceilings="", competitors_left="C9H12O5 [M-H]-",
               positive_fact="", universe_lift=True, universe_evaluable=True, would_lift="", evidence="",
               rejected_by="", rejected_note="", untested="", untested_why="", split_how="pinned", fact_family="",
               rung_base="", test_set=SC.TEST_SET_TOF, ion_only_reading=False, rule_3c_why="")
    f = _facts(dict(parent_mz=199.0976, ion="C10H15O4-", ion_mz=199.0976, adduct=a, role="target",
                    ion_established=True, beaten_rivals="C9H11O5-", ion_how="MS2 arbitration: supported",
                    release=False, release_share=float("nan"), release_how="", loss="", loss_text="",
                    loss_products="", loss_how=""))
    lv = pd.DataFrame([row])
    for tof, opts, want in ((None, None, "4b"), (True, {"tof_3c_base": "4a"}, "4b"), (True, {"tof_3c_base": "4b"}, "3c"),
                            (False, None, "3c")):
        r = MS.apply(lv, f, tof=tof, opts=opts).iloc[0]
        assert r.evidence_level == want, (tof, opts, r.evidence_level)
        if tof is not False:
            again = NM.apply(r.to_frame().T.drop(columns=list(NM.UNIVERSE_COLUMNS), errors="ignore"), uv_one(n),
                             tof=True, opts=opts).iloc[0]
            assert again.evidence_level == want
    orbi = MS.apply(lv.assign(test_set=SC.TEST_SET_ORBITRAP), f).iloc[0]
    assert orbi.evidence_level == "3c" and orbi.rung_base == "4b"


def test_level_source_hands_the_level_options_to_the_ms2_precedence(monkeypatch):
    """S-E wiring: level_source passes the source's level options to MS2.apply, so a TOF MS2-precedence row reads
    the same tof_3c_base as a names-only re-apply (a dropped ``opts`` would fall back to the default 4a)."""
    led = _file([("C10H16O4", "[M-H]-")])
    ri = SRC.RunInputs(summary=_summary(ORBI), ms2_facts=_facts(_fact(loss="CO2")))
    src = EV.source_from_frames({"f1": led}, run_inputs=ri, mode="adapted")
    src.level_options = {"tof_3c_base": "4b"}
    seen = []
    real = MS.apply

    def spy(levels, facts, **kw):
        seen.append(kw)
        return real(levels, facts, **kw)
    monkeypatch.setattr(MS, "apply", spy)
    EV.level_source(src)
    assert len(seen) == 1 and (seen[0].get("opts") or {}).get("tof_3c_base") == "4b"
    assert "uv" in seen[0]          # the universe the rows were named with: an MS2-moved row takes its texts


# --------------------------------------------------------------------------- the counted competitors MS2 must beat
# a row with no counted competitor writes its not-counted readings alone
# ('not counted (element family not open on evidence): A; B', no ' || ' before them). MS2 precedence read that
# segment as competitors (A under a garbled name 'not counted (...): A', B as itself) and refused precedence, even with
# one reading alone; the default output changes:
# such a 5a / 5b row with an MS2 arbitration fact now takes MS2 precedence (5b -> 4c below).
NC = "not counted (element family not open on evidence): "
UNC2 = [("C10H16O4", "[M-H]-", "C9H12O5", "[M-H]-", "uncounted"),
        ("C10H16O4", "[M-H]-", "C8H9FO4", "[M-H]-", "uncounted")]


@pytest.mark.parametrize("left, want", [
    ("", []),
    (None, []),
    (NC + "C11H20O3 [M-H]-", []),
    (NC + "C8H9FO4 [M-H]-; C9H12O5 [M-H]-", []),
    ("C9H12O5 [M-H]- || " + NC + "C11H20O3 [M-H]-; C8H8O6 [M-H]-", ["C9H12O5 [M-H]-"]),
    ("C9H12O5 [M-H]-; C8H8O6 [M-H]- || " + NC + "C8H9FO4 [M-H]-", ["C9H12O5 [M-H]-", "C8H8O6 [M-H]-"]),
])
def test_a_not_counted_segment_names_no_competitor(left, want):
    """No reading of a not-counted segment is a competitor, and no empty key stands in for one."""
    got = MS._competitor_keys(left)
    assert [nm for nm, _k in got] == want and all(k for _nm, k in got)
    assert DC.counted_competitors_text(left) == "; ".join(want)


@pytest.mark.parametrize("comps", [UNC2, UNC2[:1]], ids=["two_not_counted", "one_not_counted"])
def test_5b_with_only_not_counted_readings_takes_ms2_precedence(comps):
    """Not-counted readings only and no counted competitor: MS2 has nothing left to beat, so its precedence applies
    (5b -> 4c; earlier the row stayed 5b). The no-MS2 level is unchanged."""
    row = dict(ACID, iso_veto=True, committed_reasons="carbon count")
    r0 = _rows([row], comps=comps).iloc[0]
    assert r0.evidence_level == "5b"
    assert r0.competitors_left == NC + "; ".join(c[2] + " " + c[3] for c in comps)
    r = _ms2([row], _facts(_fact(est=True, beaten=RIVAL)), comps=comps).iloc[0]
    assert r.evidence_level == "4c" and r.ms2_precedence.startswith("MS2 over MS1 5b: ")
