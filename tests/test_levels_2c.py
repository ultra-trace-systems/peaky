"""Level 2c: "structure follows from the formula" -- the formula permits a single
structure, shown by enumeration (levels.structures), on a pair at 4a; never by judgement. Synthetic, offline."""
import pytest

from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import structures as ST
from tests.test_levels_decide import ACID, _one


# --------------------------------------------------------------------------- the enumeration
@pytest.mark.parametrize("formula", ["H2SO4", "HIO3", "HNO3", "HIO2", "HOI", "CH2O2", "H3N", "H2O2"])
def test_these_formulas_permit_one_structure(formula):
    assert ST.single_structure(formula)


@pytest.mark.parametrize("formula,n", [("HNO2", 2), ("C2H4O2", 7), ("INO3", 3), ("C2HF3O2", 15), ("CH4O3S", 41)])
def test_these_permit_more_and_are_counted(formula, n):
    assert ST.count_structures(formula)["n"] == n and not ST.single_structure(formula)


def test_tfa_is_not_one_structure():
    """TFA is checked before it is called 2c: C2HF3O2 permits 15 structures under the rules
    (CF3COOH, trifluoromethyl formate, difluoromethyl fluoroformate, ...): TFA is not 2c."""
    r = ST.count_structures("C2HF3O2")
    assert r["n"] == 15 and not r["peroxide"]
    assert ST.structures_text("C2HF3O2") == ">= 2 structures (enumeration)"


def test_the_peroxide_rule_counts_o_o_only_when_nothing_else_exists():
    assert ST.count_structures("H2O2") == dict(n=1, capped=False, peroxide=True, why="")
    assert ST.structures_text("H2O2") == "1 structure (enumeration, a peroxide: none without O-O)"
    assert ST.count_structures("HNO4")["peroxide"] and ST.count_structures("HNO4")["n"] > 1


def test_radicals_large_and_unknown_formulas_are_never_single():
    assert ST.count_structures("HO2")["n"] == 0 and ST.structures_text("HO2").startswith("no closed-shell")
    assert ST.count_structures("C10H16O4")["n"] is None and "not enumerated" in ST.structures_text("C10H16O4")
    assert ST.count_structures("HgCl2")["n"] is None
    assert not ST.single_structure("C10H16O4")


def test_a_15n_label_changes_no_structure():
    assert ST.single_structure("H^NO3")


def test_a_hypervalent_halogen_bonds_o_and_f_only():
    # HIO3 permits H-I(=O)3 by valence alone; rule 3 removes it (the halogen carries H)
    assert ST.count_structures("HIO3")["n"] == 1


# --------------------------------------------------------------------------- the decision
def test_2c_is_a_4a_whose_formula_permits_one_structure():
    r = _one(dict(neutral_formula="H2SO4", adduct="[M-H]-", committed_matched="S", committed_matched_lines="34S"))
    assert r.evidence_level == "2c" and r.claim == "identified"
    assert r.formula_structures == "1 structure (enumeration)"
    assert r.evidence.startswith(SC.level_text("2c", "ion") + " · ion: ")
    assert r.evidence.startswith("2c (4a: ion confirmed by a measured line, split by exclusion + the formula permits "
                                 "one structure, by enumeration) · ion: ")
    assert r.would_lift == SC.LIFT_LEVEL_1 + "; " + DC.LIFT_SPLIT_FACT


def test_2c_mutant_no_positive_fact_stays_4b():
    r = _one(dict(neutral_formula="H2SO4", adduct="[M-H]-"))
    assert r.evidence_level == "4b" and r.formula_structures == ""


def test_2c_mutant_a_formula_with_more_structures_stays_4a():
    r = _one(ACID)                                       # C10H16O4: not enumerated (too large) -> 4a
    assert r.evidence_level == "4a" and r.formula_structures.endswith("not enumerated")


def test_2c_is_an_emitted_code_and_3a_never_is():
    assert "2c" in SC.LEVELS and "3a" not in SC.LEVELS and SC.claim_class("2c") == "identified"


def test_d1_no_3a_is_ever_written(monkeypatch):
    """No grade 3a for now. relevel emits only scale.LEVELS; a code outside them (3a, or any letter a reader
    does not know) stops the record before it is written."""
    from peaky.assignment.levels import decide as DC
    from tests.test_levels_decide import _prepared
    assert "3a" in SC.OFF_CODES and all("3a" not in v for v in SC.SOURCE_CODES.values())
    S = _prepared([ACID])
    res = DC.inpass(S)
    with pytest.raises(AssertionError, match="'3a'"):
        DC.records(S, res, DC.inpass_texts(S, res), ["3a"])


# --------------------------------------------------------------------------- one fact, one rung
def test_used_once_the_overlap_branch_has_its_own_test(monkeypatch):
    """The rung kind sets are disjoint, so the subset test alone already refuses a kind on a foreign rung; the
    overlap branch is what refuses one kind spent on two rungs whose sets share it (a shared kind added later), or
    on the same rung twice."""
    assert not DC.used_once([("4a", {"15N label"}), ("4a", {"15N label"})])
    shared = dict(DC.RUNG_KINDS, **{"2c": frozenset({"enumeration", "citable list"})})
    monkeypatch.setattr(DC, "RUNG_KINDS", shared)
    assert DC.used_once([("3c", {"citable list"})]) and DC.used_once([("2c", {"citable list"})])
    assert not DC.used_once([("3c", {"citable list"}), ("2c", {"citable list"})])
    assert DC.used_once([("3c", {"citable list"}), ("2c", {"enumeration"})])


def test_used_once_one_fact_lifts_one_rung():
    from peaky.assignment.levels import decide as DC
    assert DC.used_once([("4a", {"own isotope line"}), ("3c", {"citable list"})])
    assert DC.used_once([("4a", {"15N label", "own isotope line"}), ("2c", {"enumeration"})])
    assert not DC.used_once([("4a", {"route fact"}), ("3c", {"route fact"})])     # a fact spent on 4a lifts no more
    assert not DC.used_once([("4a", set())])                                        # a rung needs its fact
    assert not DC.used_once([("2c", {"citable list"})])                             # each rung has its own kinds


def test_each_row_names_the_fact_of_each_rung():
    r = _one(dict(neutral_formula="H2SO4", adduct="[M-H]-", committed_matched="S", committed_matched_lines="34S"))
    assert r.rung_facts == "4a: own isotope line | 2c: enumeration"
    assert _one(ACID).rung_facts == "4a: own isotope line"
    assert _one(dict(ACID, committed_matched="", committed_matched_lines="")).rung_facts == ""
