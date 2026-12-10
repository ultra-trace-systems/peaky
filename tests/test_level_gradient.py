"""The level gradient, step 1: a relabel of the old 4b.

4a = a positive fact (ion unique, split pinned, >= 1 fact: the ion confirmed by a measured line with the split by
exclusion, or the split measured; `fact_family`); 4b = the neutral formula by exclusion (ion unique, split pinned, no
fact testable; a citable name is a "listed candidate", not 3c); 4c = the ion formula only (split open, or an ion-only
channel; the reason in `ion_only_why`). `fact_kind` prints the kinds of the facts behind a 4a / 3c / 2c / 3b. No evidence rule moves: the old 4b reads 4b or 4c by `split_pinned` and the
ion-only flag, every other level keeps its code, and the merge vote's private classes do not move.
"""
from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import scale as SC

FIX = Path(__file__).resolve().parent / "fixtures" / "levels"


# --------------------------------------------------------------------------- the decision
def _relevel(rows):
    """DC.relevel over hand-made internal-pass results: rows = [(inpass level, why, pinned, posfact, track)]."""
    n = len(rows)
    S = types.SimpleNamespace(P=pd.DataFrame({"neutral_formula": ["C10H16O4"] * n}))
    res = dict(level=[r[0] for r in rows], why=[r[1] for r in rows], pinned=np.array([r[2] for r in rows]),
               posfact=np.array([r[3] for r in rows]), sp=[dict(gi=dict(track=r[4])) for r in rows],
               hits=[[] for _ in rows], lead_reflist=np.zeros(n, bool))
    return DC.relevel(S, res)


def test_the_old_4b_splits_by_the_pinned_split_and_the_ion_only_flag():
    got = _relevel([
        ("4b", "ion formula only", False, False, False),            # an ion-only channel -> 4c
        ("4b", "split open", False, False, False),                  # split open -> 4c
        ("4b", "split open", False, True, False),                   # a fact on an open split lifts nothing -> 4c
        ("4b", "split pinned, no positive fact", True, False, False),   # pinned, no fact -> 4b
        ("4a", "split pinned + positive fact", True, True, False),  # 4a unchanged
        ("4b", "split pinned, no positive fact", True, False, True),    # NH4 tracking is a tag, no fact -> 4b
        (SC.INPASS_ROUTES, "routes", False, False, False),          # a route anchor on an open split -> 4c
        ("5a", "competitors left (1)", True, True, False),          # 5a / 5b / reagent pass through
        ("5b", "untestable", False, False, False),
        ("reagent", "reagent identity (HNO3)", False, False, False),
    ])
    assert got == ["4c", "4c", "4c", "4b", "4a", "4b", "4c", "5a", "5b", "reagent"]


def test_the_reference_script_restates_the_split():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_lg_ll", Path(__file__).resolve().parents[1] / "scripts"
                                                  / "level_ledger.py")
    LL = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LL)
    base = dict(reagent="", rejected=[], untestable=False, left=[], ion_only=False, pinned=True, posfact=False,
                track=False, named=False, split_text="2 decompositions: X; Y", class_entry=False)
    assert LL.level_of(dict(base, ion_only=True, pinned=False)) == "4c"
    assert LL.level_of(dict(base, pinned=False)) == "4c"
    assert LL.level_of(base) == "4b"
    assert LL.level_of(dict(base, posfact=True)) == "4a"
    assert LL.would_lift("4c", dict(base, pinned=False)) == "split not pinned: 2 decompositions: X; Y"
    assert LL.would_lift("4c", dict(base, ion_only=True, pinned=False)) == LL.LIFT["ion-only"]
    assert LL.would_lift("4b", base).startswith(DC.ORBI_4A_LIFT)


# --------------------------------------------------------------------------- the two columns
def test_ion_only_why_names_the_kind_and_the_detail():
    assert DC.ion_only_why("4b", ion_only=False, adduct="[M-H]-", ion_only_reading=False, split_how="x") == ""
    assert DC.ion_only_why("4c", ion_only=False, adduct="[M-H]-", ion_only_reading=False,
                           split_how="2 decompositions: A; B") == "split open: 2 decompositions: A; B"
    assert DC.ion_only_why("4c", ion_only=True, adduct="[M]-.", ion_only_reading=True,
                           split_how="ion-only channel (process open)").startswith("ion-only channel: [M]-.: ")
    acid = next(iter(EV.ACID_CLUSTER_ADDUCTS))
    assert DC.ion_only_why("4c", ion_only=True, adduct=acid, ion_only_reading=True,
                           split_how="").startswith(f"acid cluster: {acid}: ")
    assert DC.ion_only_why("4c", ion_only=True, adduct="[M-H]-", ion_only_reading=True,
                           split_how="").startswith("record-made row: [M-H]-: ")
    with pytest.raises(ValueError):
        SC.ion_only_why_text("no such kind")


def test_fact_kind_reads_the_kinds_of_the_rung_facts():
    pf = ("15N label; own in-band isotope line(s) 13C|34S (C,S of the neutral); NH4 adduct tracks its parent; "
          "two routes co-vary beyond the run's common trend: x; MS2 release of NO3")
    # NH4 tracking is a tag since scale 0.12.1: an older ledger's tracking text reads as no fact kind
    assert DC.fact_kinds(pf) == {"15N label", "13C", "34S", "route", "MS2 release"}
    # only the kinds that lifted the 4a rung (`rung_facts`) are printed
    assert DC.fact_kinds(pf, {"own isotope line"}) == {"13C", "34S"}
    assert DC.fact_kind_cell("4a", pf, {"own isotope line", "15N label"}) == "ion: 13C, 34S | split: 15N label"
    assert DC.fact_family_cell("4a", pf, {"own isotope line", "15N label"}) == "ion|split"
    for below in ("4b", "4c", "5a", "5b", "reagent", ""):
        assert DC.fact_kind_cell(below, pf, {"own isotope line"}) == ""
    assert SC.FACT_LINE_OF_ELEMENT["C"] == "13C"           # a 13C carbon count is a fact like a heteroatom line
    with pytest.raises(ValueError):
        SC.fact_kind_text({"no such kind"})


# --------------------------------------------------------------------------- on the level fixtures (pinned table)
@pytest.fixture(scope="module")
def pinned():
    return pd.read_csv(FIX / "expected_levels_v1.csv.gz", dtype=str, keep_default_na=False)


def test_every_4c_is_open_or_ion_only_and_says_why(pinned):
    t = pinned
    c4 = t["evidence_level"] == "4c"
    kinds = t["ion_only_why"].str.split(":").str[0]
    assert c4.any()
    assert (t.loc[c4, "ion_only_why"] != "").all() and (t.loc[~c4, "ion_only_why"] == "").all()
    assert set(kinds[c4]) <= set(SC.ION_ONLY_WHY)
    open_ = c4 & (kinds == SC.ION_ONLY_SPLIT_OPEN)
    assert (t.loc[open_, "split_pinned"] == "False").all()
    assert (t.loc[c4 & ~open_, "split_how"] == "ion-only channel (process open)").all()
    assert (t.loc[c4, "claim"] == "ion").all()


def test_every_4b_is_pinned_without_a_fact_and_reads_neutral(pinned):
    t = pinned
    b4 = t["evidence_level"] == "4b"
    assert b4.any()
    assert (t.loc[b4, "split_pinned"] == "True").all() and (t.loc[b4, "positive_fact"] == "").all()
    assert (t.loc[b4, "claim"] == "neutral").all()
    # the pre-universe 'listed candidate (not 3c: no positive fact ...)' tag is untrue under the universe rule (a
    # fact gives 4a, not 3c): no row carries it, in its tags or in the tags its evidence quotes; the universe columns
    # say what the rule read
    listed = t["tag_kinds"].str.split("|").map(lambda ks: DC.NAMED_NO_FACT_KIND in ks)
    assert not listed.any() and not t["tags"].str.contains("listed candidate (not 3c", regex=False).any()
    assert not t["evidence"].str.contains("listed candidate (not 3c", regex=False).any()


def test_every_rung_carries_its_fact_kinds(pinned):
    t = pinned
    rung = t["evidence_level"].isin(["4a", "3c", "2c", "3b"])
    assert (t.loc[rung, "positive_fact"] != "").all()                 # 4a = pinned + >= 1 positive fact
    assert (t.loc[rung, "fact_kind"] != "").all() and (t.loc[~rung, "fact_kind"] == "").all()
    for pf, fk, fam in zip(t.loc[rung, "positive_fact"], t.loc[rung, "fact_kind"], t.loc[rung, "fact_family"]):
        assert SC.fact_kinds_of(fk) <= DC.fact_kinds(pf), (pf, fk)
        assert fam == SC.fact_family_text(SC.fact_kinds_of(fk)) and fk == SC.fact_kind_text(SC.fact_kinds_of(fk))
    assert (t.loc[~rung, "fact_family"] == "").all()


# --------------------------------------------------------------------------- the merge vote (the held 4b stays)
def test_the_vote_classes_never_read_the_public_level():
    """The vote's class comes from its private decision: overwriting a ledger's public levels with the new 4c changes
    no class, and a stored trunk 4c still reads as the held 4b it became (class 1, not offered at 4b)."""
    # the classes the code before the gradient gave on these golden ledgers, measured on that code
    before = {"tv_nitrate": {0: 469, 1: 53, 2: 65}, "tv_bromide": {0: 590, 1: 120, 2: 76}}
    for name, counts in before.items():
        led = pd.read_csv(FIX / f"{name}_ledger.csv.gz", low_memory=False)
        base = EV.vote_classes(EV.trim(led))
        assert base.value_counts().sort_index().to_dict() == counts, name
        m0 = led["role"].astype(str) == "M0"
        relabelled = led.assign(evidence_level=np.where(m0, "4c", ""), ion_only_why=np.where(m0, "split open: x", ""))
        assert EV.vote_classes(EV.trim(relabelled)).equals(base), name
    assert EV._vote_class_of("4c", "") == 1 and SC.legacy_trunk("4c") == ("4b", SC.VOTE_CROSS_HOLD_EXACT_MASS)
    assert not EV._cross_offered("4c", "", "4b")
    assert "4c" not in SC.TRUNK_ORDER and SC.TRUNK_VOTE_MID == frozenset({"4b"})
