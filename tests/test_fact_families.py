"""The fact families and the honest 4a words (the levels kept, the words fixed).

An isotope line belongs to the ION: it confirms the ion formula and cannot tell the neutral / adduct split. So a 4a /
3c / 2c row whose facts are all ion facts reads "ion confirmed by a measured line, split by exclusion"; one with a
split fact reads "split measured". The weak 13C label reads "13C line in band (count not resolved)", and 'resolved'
is replaced by the carbon range the reading admits (`c13_c_range`). No level and no claim moves.

Synthetic, offline."""
from __future__ import annotations

import types

import numpy as np
import pytest

from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import isoseries as IS
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import source as SRC


# --------------------------------------------------------------------------- the families
def test_every_fact_kind_has_one_family_ion_facts_are_isotope_lines():
    assert set(SC.FACT_FAMILY) == set(SC.FACT_KINDS)
    ion = {k for k, f in SC.FACT_FAMILY.items() if f == SC.FAMILY_ION}
    split = {k for k, f in SC.FACT_FAMILY.items() if f == SC.FAMILY_SPLIT}
    assert ion == {"13C", SC.FACT_C13_OPEN, "34S", "37Cl", "81Br", "Si", "18O", "15N line", "2H", SC.FACT_OTHER_LINE}
    assert split == {"15N label", "tracking", "route", "same-air", "other adduct", "MS2 release"}
    # NH4 tracking stays a defined kind (an older ledger's cell reads) and is never emitted (a tag since scale 0.12.1)
    assert SC.FACT_KINDS_RETIRED == {"tracking"} and SC.FACT_KINDS_RETIRED <= set(SC.FACT_KINDS)
    # every own-line kind an element can give is an ion fact
    assert all(SC.FACT_FAMILY[k] == SC.FAMILY_ION for k in SC.FACT_LINE_OF_ELEMENT.values())


def test_fact_kind_prints_each_family_beside_its_kinds_and_reads_back():
    assert SC.fact_kind_text({"13C", "15N label"}) == "ion: 13C | split: 15N label"
    assert SC.fact_kind_text({"34S", "13C", "route", "15N label"}) == "ion: 13C, 34S | split: 15N label, route"
    assert SC.fact_kind_text({"tracking"}) == "split: tracking"
    assert SC.fact_kind_text({SC.FACT_C13_OPEN}) == "ion: 13C line in band (count not resolved)"
    assert SC.fact_kind_text(set()) == ""
    for ks in ({"13C"}, {"13C", "34S", "15N label", "route"}, {SC.FACT_C13_OPEN, "same-air"}, set()):
        assert SC.fact_kinds_of(SC.fact_kind_text(ks)) == ks
    # the family-free cell of scale 0.9 (and its old 13C label) still reads
    assert SC.fact_kinds_of("13C (+-2 C not excluded)|34S|15N label") == {SC.FACT_C13_OPEN, "34S", "15N label"}
    assert SC.fact_kinds_of(None) == set() and SC.fact_kinds_of(float("nan")) == set()
    with pytest.raises(ValueError):
        SC.fact_kind_text({"neutral measured"})


def test_fact_family_cell():
    assert SC.fact_family_text({"13C", "34S"}) == "ion"
    assert SC.fact_family_text({"15N label"}) == "split"
    assert SC.fact_family_text({"13C", "tracking"}) == "ion|split"
    assert SC.fact_family_text(set()) == ""


# --------------------------------------------------------------------------- the words
def test_an_isotope_only_row_never_says_neutral_measured():
    ion, split = SC.FAMILY_SAY[SC.FAMILY_ION], SC.FAMILY_SAY[SC.FAMILY_SPLIT]
    assert ion == "ion confirmed by a measured line, split by exclusion" and split == "split measured"
    assert SC.level_text("4a", "ion") == "4a (ion confirmed by a measured line, split by exclusion)"
    assert SC.level_text("4a", "split") == "4a (split measured)"
    assert SC.level_text("4a", "ion|split") == "4a (split measured)"            # a split fact is there
    assert SC.level_text("3c", "ion") == ("3c (ion confirmed by a measured line, split by exclusion + "
                                           "one compound for the formula in the universe, named by a lifting source)")
    assert SC.level_text("3c", "split") == "3c (split measured + one compound for the formula in the universe, named by a lifting source)"
    assert SC.level_text("3c", "", "4b") == SC.LEVEL_TEXT_3C_ON_4B                # 3c on 4b
    assert SC.level_text("2c", "ion").startswith("2c (4a: ion confirmed by a measured line, split by exclusion")
    assert SC.level_text("4a", "") == SC.LEVEL_TEXT["4a"]                        # no family: the fallback
    assert SC.level_text("4b", "ion") == SC.LEVEL_TEXT["4b"]                     # the family speaks at 4a/3c/2c only
    for txt in (*SC.LEVEL_TEXT.values(), SC.LEVEL_MEANING["4a"], SC.LEVEL_SAY["4a"], SC.LEVEL_MEANING["3c"],
                SC.CLAIM_MEANING["neutral"], DC.ORBI_4A_LIFT, DC.TOF_4A_LIFT, DC.LIFT_SPLIT_FACT):
        assert "neutral measured" not in txt and "neutral formula measured" not in txt, txt
    m = SC.LEVEL_MEANING["4a"]
    assert "split is measured" in m and "split stands by exclusion" in m and "fact_family" in m
    # words only: the claim does not read the family
    assert SC.claim_class("4a") == "neutral" and SC.claim_class("4b") == "neutral"


def test_the_4b_would_lift_names_both_families():
    t = DC.ORBI_4A_LIFT
    assert t.startswith("4a needs a positive fact: an ion fact (an own in-band isotope line")
    assert "it confirms the ion, the split stays by exclusion) or a split fact (the 15N label" in t
    assert t.endswith("; the split measured)")
    assert "split stands by exclusion" in DC.LIFT_SPLIT_FACT


def test_the_positive_fact_prints_each_family_and_the_parsers_read_past_it():
    assert DC.with_family("split", "15N label") == "split: 15N label"
    assert DC.with_family("split", "two routes co-vary a; two routes co-vary b") == \
        "split: two routes co-vary a; split: two routes co-vary b"
    assert DC.with_family("ion", "") == ""
    pf = ("split: 15N label; ion: own in-band isotope line(s) 13C line in band (count not resolved)|34S (C,S of the "
          "neutral); split: NH4 adduct tracks its parent")
    # an older ledger's tracking text (scale 0.12.0) reads as no fact kind: NH4 tracking is a tag since 0.12.1
    assert DC.fact_kinds(pf) == {"15N label", SC.FACT_C13_OPEN, "34S"}
    assert DC.fact_kind_cell("4a", pf, {"15N label", "own isotope line"}) == \
        "ion: 13C line in band (count not resolved), 34S | split: 15N label"
    assert "NH4 tracking" not in DC.RUNG_4A_KINDS
    assert DC.fact_family_cell("4a", pf, {"own isotope line"}) == "ion"
    assert DC.fact_family_cell("4b", pf, None) == ""
    from peaky.assignment.levels import ms2 as M2
    assert M2._pf_kinds(pf) == {"15N label", "own isotope line"}
    # an old, family-free positive fact still parses
    assert DC.fact_kinds("15N label; own in-band isotope line(s) 13C (+-2 C not excluded) (C of the neutral)") == \
        {"15N label", SC.FACT_C13_OPEN}


# --------------------------------------------------------------------------- the label
def test_the_weak_13c_label():
    assert SC.FACT_C13_OPEN == "13C line in band (count not resolved)"
    assert SC.FACT_C13_OPEN_OLD == "13C (+-2 C not excluded)"
    from peaky.assignment.levels import lines as LN
    assert LN.C13_OPEN_KIND == SC.FACT_C13_OPEN
    assert DC.c13_open_lines("13C|34S", False) == "13C line in band (count not resolved)|34S"


# --------------------------------------------------------------------------- the carbon range (M10)
def _band_series(bands):
    return types.SimpleNamespace(bands=bands)


_L13 = dict(label="13C", elements=("C",))
_CTX = types.SimpleNamespace(eff={"C": 1.0})


def _read(R, s_max, Rm=None):
    return dict(testable=True, R=R, R_main=R if Rm is None else Rm, s_max=s_max)


def test_the_range_is_read_off_the_observed_reading_not_the_band_centre():
    # a band 0.84-1.03 in every bin: a reading of 0.94 as 12 C admits 0.94 x 12/13 = 0.868 (13 C) and 0.94 x 12/11
    # = 1.025 (11 C), not 0.806 (14 C) or 1.128 (10 C): 11-13, not resolved -- though the band-centre +-2 C check of
    # scale 0.9.1 (isoseries.c13_resolved) calls this band resolved for 12 C
    lo, hi = np.log(0.84), np.log(1.03)
    S = _band_series({("13C", b): (lo, hi, 20) for b in (0, 1, 2)})
    ks = IS.c13_c_range(_CTX, S, _read(0.94, 20.0), _L13, 12)
    assert ks == [11, 12, 13] and IS.c_range_text(ks) == "11-13" and not IS.c_range_resolved(ks, 12)
    assert IS.c13_resolved(lo, hi, 12)
    # a narrow band read near its centre admits the formula's count alone: the one place 'resolved' is said
    S = _band_series({("13C", b): (np.log(0.90), np.log(0.98), 20) for b in (0, 1, 2)})
    ks = IS.c13_c_range(_CTX, S, _read(0.94, 20.0), _L13, 12)
    assert ks == [12] and IS.c_range_resolved(ks, 12)


def test_a_count_whose_line_falls_in_another_bin_is_judged_by_that_band_too():
    # nC = 12 at s_max 16 is judged by the narrow [15, 30) band; nC' = 10 predicts s_max 13.3, the wide [10, 15) band
    narrow, wide = (np.log(0.88), np.log(0.96), 20), (np.log(0.58), np.log(1.36), 20)
    S = _band_series({("13C", 0): wide, ("13C", 1): narrow})
    ks = IS.c13_c_range(_CTX, S, _read(0.92, 16.0), _L13, 12)
    assert 12 in ks and 10 in ks and 9 in ks          # 0.92 x 12/9 = 1.23 in the wide band (s 12)
    assert 13 not in ks                               # 0.92 x 12/13 = 0.85: below the narrow band (s 17.3)
    assert 8 not in ks                                # its line would be predicted at S/N 10.7: the wide band, 1.38 out
    # a count predicted below S/N 10 has no band of its own: only the judging band reads it
    assert 7 not in ks


def test_the_range_admits_r_main_as_judge_does():
    band = (np.log(0.9), np.log(1.0), 20)
    S = _band_series({("13C", 1): band})
    ks = IS.c13_c_range(_CTX, S, _read(2.0, 20.0, Rm=0.95), _L13, 10)
    assert 10 in ks


def test_range_text_and_resolved():
    assert IS.c_range_text([8, 9, 10, 12]) == "8-10,12" and IS.c_range_text([13]) == "13" and IS.c_range_text([]) == ""
    assert IS.c_range_resolved([13], 13) and not IS.c_range_resolved([12, 13], 13) and not IS.c_range_resolved([], 13)
    assert IS.c13_c_range(_CTX, _band_series({}), _read(0.9, 20.0), _L13, 0) == []
    assert IS.c13_c_range(_CTX, _band_series({}), dict(testable=False), _L13, 10) == []


# --------------------------------------------------------------------------- the carbon range (rule C)
def test_rule_c_range_is_every_count_the_two_readings_admit():
    # |c - n'| <= max(1, 0.10 n') for both readings
    assert SRC.batch_c13_range(dict(c_area=5.3, c_height=4.8)) == [5]
    assert SRC.batch_c13_range(dict(c_area=13.0, c_height=13.0)) == [12, 13, 14]
    assert SRC.batch_c13_range(dict(c_area=20.3, c_height=19.8)) == [19, 20, 21, 22]
    assert SRC.batch_c13_range(dict(c_area=None, c_height=4.0)) == []
    r = dict(check="C", verdict="agree", n_used=12, n_carbon=5, c_area=5.3, c_height=4.8, ion="")
    assert SRC.batch_c13_text(r) == "13C (batch rule C, 12 spectra at predicted S/N >= 10)"
    r = dict(r, n_carbon=13, c_area=13.0, c_height=13.0)
    assert SRC.batch_c13_text(r) == ("13C line in band (count not resolved) (batch rule C, 12 spectra at predicted "
                                     "S/N >= 10)")


def test_the_range_cell():
    pf = "ion: own in-band isotope line(s) 13C (C of the neutral)"
    assert DC.c13_c_range_cell(pf, True, "11-13", "", "") == "11-13"
    assert DC.c13_c_range_cell(pf, True, "", "", "") == ""                       # the per-file gate's 13C
    assert DC.c13_c_range_cell(pf, False, "11-13", "", "") == ""                 # no 13C fact of the neutral
    assert DC.c13_c_range_cell(pf, False, "", "13C (batch rule C, 8 spectra)", "5") == "5"
    assert DC.c13_c_range_cell("", True, "11-13", "", "") == ""


# --------------------------------------------------------------------------- MS2: the release is a split fact
def test_an_ms2_release_on_an_isotope_only_4a_turns_its_words_to_split_measured():
    """A pinned 4a whose only fact is an own 13C line gains the MS2 reagent release (a split fact): the level stays
    4a, its opening text and fact_family read the split measured, and the isotope-only tail leaves would_lift."""
    from peaky.assignment.levels import ms2 as MS
    from tests.test_levels_ms2 import ACID, _fact, _facts, _rows
    row = dict(ACID, adduct="[M+NO3]-")
    lv = _rows([row])
    i = lv.index[0]
    lv.at[i, "evidence_level"], lv.at[i, "split_pinned"] = "4a", True          # an isotope-only 4a, as decide writes it
    lv.at[i, "rung_facts"] = "4a: own isotope line"
    lv.at[i, "positive_fact"] = "ion: own in-band isotope line(s) 13C (C of the neutral)"
    lv.at[i, "fact_kind"], lv.at[i, "fact_family"] = "ion: 13C", "ion"
    lv.at[i, "evidence"] = SC.level_text("4a", "ion") + " · ion: unique"
    lv.at[i, "would_lift"] = "3c needs a NAMED context-list entry naming the neutral; " + DC.LIFT_SPLIT_FACT
    r = MS.apply(lv, _facts(_fact(ion="C10H16NO7-", adduct="[M+NO3]-", release=True))).iloc[0]
    assert r.evidence_level == "4a" and r.fact_family == "ion|split"
    assert r.fact_kind == "ion: 13C | split: MS2 release"
    assert r.positive_fact.endswith("; split: MS2 reagent release 80 % of its own products")
    assert r.evidence.startswith("4a (split measured) · ion: unique · MS2: ")
    assert r.would_lift == "3c needs a NAMED context-list entry naming the neutral"
