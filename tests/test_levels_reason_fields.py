"""The 5b reason fields on the level row.

One 5b, and the row records why. Five fields, each a '|'-joined list of why_code tokens from
the closed list (levels/vocab.py) with the notes beside them:

- rejected_by / rejected_note: what argued against the reading (groups 1-2; a 5b row only);
- untested / untested_why: what could not be run (groups 3, 4, 6; a 5b row only);
- ceilings: the 5a ceilings in force (group 5; a 5a row only; never in rejected_by).

Today's free-text reasons map to the tokens: the isotope checks C / REQ / HIGH (and the isotopologue gate's
SAT), rule K's label twin, the committed reading's own-line tests a / b / c, the below-assignability setters
(chemistry_rule; a below flag no setter names is setter_not_found), the enumeration's three causes, and the
ceilings (lowconf, fluorine, the TOF ones). The tokens state what happened, never a level. No level moves.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import vocab as VB
from peaky.batch import iso_checks as IC

FIELDS = ("rejected_by", "rejected_note", "untested", "untested_why", "ceilings")


def row(**kw):
    base = dict(iso_veto=False, iso_note="", label_veto=False, label_note="", below=False, lowconf=False,
                f_ladder_lift=False, committed_contradicted=False, committed_tests="", committed_test_notes="",
                tof_extrapolated=False, tof_silicon=False, tof_off_window=False, no_comp_why="", outside_space="",
                space_note="")
    base.update(kw)
    return SimpleNamespace(**base)


def fields(r, level="5b", below=None):
    return DC.reason_fields(DC.why_codes_of(r, below or {}), level)


# --------------------------------------------------------------------------- the columns
def test_the_reason_columns_sit_in_the_scale_columns_before_the_claim():
    assert SC.REASON_COLUMNS == FIELDS
    assert SC.COLUMNS[-1] == "claim"
    g = len(SC.GRADIENT_COLUMNS)                 # the level gradient's two columns sit between them and the claim
    assert SC.COLUMNS[-1 - g - len(FIELDS):-1 - g] == FIELDS and SC.COLUMNS[-1 - g:-1] == SC.GRADIENT_COLUMNS
    assert not set(FIELDS) & set(SC.RESERVED_OLD_COLUMNS)
    # the columns a ledger levelled on the scale carried before the reason fields (a reader keys on these)
    assert SC.SCALE_MARK_COLUMNS == ("evidence_level", "evidence", "would_lift", "competitors_left", "tags",
                                     "context", "context_source", "claim")
    assert set(FIELDS) <= set(DC.RECORD_COLUMNS)
    assert {"no_comp_why", "committed_tests", "committed_test_notes"} <= set(CP.PASS_B_COLUMNS)


def test_the_field_groups_match_the_vocabulary():
    assert VB.FIELD_GROUPS == {"rejected_by": (1, 2), "untested": (3, 4, 6), "ceilings": (5,)}
    every = set(DC.ISO_CHECK_TOKEN.values()) | set(DC.OWN_LINE_TOKEN.values()) | set(DC.CEILING_TOKEN.values()) \
        | set(DC.NO_COMP_TOKEN.values()) | {DC.CHEMISTRY_RULE_TOKEN, DC.LABEL_TWIN_TOKEN, DC.SETTER_NOT_FOUND_TOKEN}
    assert every <= VB.WHY_CODES
    assert {VB.group(t) for t in DC.CEILING_TOKEN.values()} == {5}
    assert {VB.group(t) for t in DC.NO_COMP_TOKEN.values()} == {4}


# --------------------------------------------------------------------------- the isotope checks
def test_the_iso_check_note_splits_into_its_checks():
    note = "rule C: n_C 9.1 vs 12 (8 spectra); REQ: 34S absent in 7/7; HIGH; isotopologue: 13C line of X"
    assert IC.veto_checks(note) == [("C", "n_C 9.1 vs 12 (8 spectra)"), ("REQ", "34S absent in 7/7"),
                                    ("HIGH", ""), ("SAT", "13C line of X")]
    assert IC.veto_checks("") == [] and IC.veto_checks(None) == []
    # the producer and the parser agree on every check name
    t = pd.DataFrame({"neutral_formula": ["A"] * 3, "adduct": ["[M-H]-"] * 3, "check": ["HIGH", "C", "REQ"],
                      "veto": [True] * 3, "note": ["h", "c; with a semicolon", "r"]})
    assert IC.veto_checks(IC.veto(t)[("A", "[M-H]-")]) == [("C", "c; with a semicolon"), ("REQ", "r"),
                                                         ("HIGH", "h")]


def test_an_iso_veto_names_each_check_that_refuted():
    f = fields(row(iso_veto=True, iso_note="rule C: carbon 9 vs 12; REQ: 81Br absent"))
    assert f["rejected_by"] == "contradicted_carbon_count|contradicted_required_line_absent"
    assert f["rejected_note"] == "carbon 9 vs 12 || 81Br absent"
    assert f["untested"] == "" and f["ceilings"] == ""
    assert fields(row(iso_veto=True, iso_note="HIGH: 37Cl 3x"))["rejected_by"] == "contradicted_line_too_high"
    assert fields(row(iso_veto=True, iso_note="isotopologue: line of P"))["rejected_by"] == \
        "contradicted_isotopologue_of_other"


def test_rule_k_and_the_own_line_tests():
    f = fields(row(label_veto=True, label_note="14N twin absent"))
    assert (f["rejected_by"], f["rejected_note"]) == ("contradicted_label_twin", "14N twin absent")
    f = fields(row(committed_contradicted=True, committed_tests="a|c",
                   committed_test_notes="13C (0.11x) absent in 5/6 files || carbon count 7 vs 10"))
    assert f["rejected_by"] == "contradicted_own_line_a|contradicted_own_line_c"
    assert f["rejected_note"] == "13C (0.11x) absent in 5/6 files || carbon count 7 vs 10"


# --------------------------------------------------------------------------- the setters
def test_a_below_setter_is_a_chemistry_rule_never_contradicted():
    f = fields(row(below=True), below={"setters": ["carbon cluster"]})
    assert (f["rejected_by"], f["rejected_note"]) == ("chemistry_rule", "carbon cluster")
    assert VB.group("chemistry_rule") == 2
    f = fields(row(below=True), below={"setters": ["O-monster", "carbon cluster"]})
    assert (f["rejected_by"], f["rejected_note"]) == ("chemistry_rule", "O-monster & carbon cluster")
    # every setter name is a closed-list name (decide.BELOW_SETTERS)
    assert {s for s, _p, _k in DC.BELOW_SETTERS} >= {"carbon cluster", "O-monster"}


def test_a_below_flag_no_setter_names_is_setter_not_found_and_o11_alone_is_no_reason():
    f = fields(row(below=True), below={"setters": []})
    assert f["rejected_by"] == "" and f["untested"] == "setter_not_found"
    f = fields(row(below=True), below={"setters": [DC.O11_SETTER]})
    assert all(f[k] == "" for k in FIELDS)


def test_unconfirmed_fluorine_is_a_ceiling_even_beside_a_rejection():
    f = fields(row(below=True), level="5a", below={"setters": ["unconfirmed fluorine"]})
    assert f["ceilings"] == "fluorine_ladder_incomplete" and f["rejected_by"] == ""
    f = fields(row(below=True, lowconf=True), below={"setters": ["carbon cluster", "unconfirmed fluorine"]})
    assert (f["rejected_by"], f["rejected_note"]) == ("chemistry_rule", "carbon cluster")
    assert f["ceilings"] == ""                       # no ceiling is in force on a 5b
    f = fields(row(below=True, lowconf=True), level="5a", below={"setters": ["unconfirmed fluorine"]})
    assert f["ceilings"] == "low_confidence|fluorine_ladder_incomplete"
    # the CF2-ladder ceiling is the same token, once
    f = fields(row(below=True, f_ladder_lift=True), level="5a", below={"setters": ["unconfirmed fluorine"]})
    assert f["ceilings"] == "fluorine_ladder_incomplete"


# --------------------------------------------------------------------------- the ceilings and the level
def test_ceilings_never_go_in_rejected_by_and_print_only_where_a_5a_ceiling_is_in_force():
    f = fields(row(lowconf=True, tof_extrapolated=True, tof_silicon=True, tof_off_window=True), level="5a")
    assert f["ceilings"] == "low_confidence|axis_extrapolated|silicon_unresolved|off_axis_window"
    assert f["rejected_by"] == "" and f["untested"] == ""
    # a 5b is no 5a ceiling in force -- its ceiling tokens are not written there
    f = fields(row(lowconf=True, iso_veto=True, iso_note="REQ: x"), level="5b")
    assert f["rejected_by"] == "contradicted_required_line_absent" and f["ceilings"] == ""
    # a 4b keeps no rejection, untested or ceiling token; the reagent bucket and NA carry nothing
    f = fields(row(iso_veto=True, iso_note="REQ: x", lowconf=True), level="4b")
    assert f["rejected_by"] == "" and f["untested"] == "" and f["ceilings"] == ""
    for lv in ("reagent", "NA", ""):
        assert all(v == "" for v in fields(row(lowconf=True, iso_veto=True, iso_note="REQ: x"), level=lv).values())


def test_the_enumeration_causes_are_untested_tokens_with_their_note():
    f = fields(row(no_comp_why="outside_enumerable_space", outside_space="S without a sulfur family",
                   space_note=CP.NO_ENUM_NOTE))
    assert f["untested"] == "outside_enumerable_space" and f["untested_why"] == CP.NO_ENUM_NOTE
    f = fields(row(no_comp_why="nothing_enumerable", outside_space=CP.NO_ION_OUTSIDE))
    assert f["untested"] == "nothing_enumerable" and f["untested_why"] == CP.NO_ION_OUTSIDE
    assert fields(row(no_comp_why="no_counts"))["untested"] == "no_counts"


def test_a_token_outside_its_field_group_is_an_error():
    with pytest.raises(ValueError):
        DC.reason_fields({"rejected": [("low_confidence", "")], "untested": [], "ceilings": []}, "5b")
    with pytest.raises(ValueError):
        DC.reason_fields({"rejected": [("not_a_token", "")], "untested": [], "ceilings": []}, "5b")


def test_tokens_state_what_happened_never_a_level():
    import re
    for t in VB.WHY_CODES:
        assert not re.search(r"(^|_)[1-5][a-d]?($|_)", t), t
