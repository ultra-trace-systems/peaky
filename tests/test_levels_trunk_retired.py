"""The trunk codes 4c / 4d retire.

The merge vote's private decision no longer emits 4c or 4d. A reading that read 4c (a unique formula on a
resolved peak, no axis) or 4d (an ion-only channel with its own 13C line, or the reagent's satellite alone)
now reads 4b, with the private hold `vote_cross_hold` ('exact_mass_only' / 'ion_pinned_only') beside it.
What the two codes decided is kept exactly:

- the vote class: 4c / 4d were class 1 like 4b, and the retired readings stay class 1 (on a TOF too);
- the --corroborate gate: 4c / 4d were not offered (rank below 4b), and a held 4b is not offered either;
- a pre-0.10 merged ledger that stored 4c / 4d is read by a legacy reader: class 1, never corroborating.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import scale as SC
from tests.test_evidence import _iso, _pooled, _read, _ur_pairs, child, ledger, m0

REPO = Path(__file__).resolve().parents[1]
RETIRED = {"4c", "4d"}


def _ll():
    spec = importlib.util.spec_from_file_location("level_ledger", REPO / "scripts" / "level_ledger.py")
    LL = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LL)
    return LL


def _facts(rows, **kw):
    out = EV._level_pairs({"": ledger(rows)}, per_file=True, **kw)
    return {(r.neutral_formula, r.adduct): r for r in out.itertuples(index=False)}


# --------------------------------------------------------------------------- the vocabulary
def test_the_trunk_order_has_no_4c_or_4d_and_they_live_on_as_legacy_codes():
    assert not RETIRED & set(SC.TRUNK_ORDER)
    assert SC.TRUNK_ORDER == ["1", "2a", "2b", "3a", "3b", "4a", "4b", "5a", "5b"]
    assert set(SC.TRUNK_LEGACY_CODES) == RETIRED
    assert SC.TRUNK_VOTE_MID == frozenset({"4b"})
    assert SC.TRUNK_VOTE_TOF_GOOD == frozenset({"1", "2a", "2b", "3a"})       # unchanged
    assert SC.TRUNK_VOTE_GOOD == frozenset({"1", "2a", "2b", "3a", "3b", "4a"})  # unchanged
    assert set(SC.VOTE_CROSS_HOLDS) == {"exact_mass_only", "ion_pinned_only"}
    # the scorecard's pre-0.10 board vector is a legacy reader: read from the scale, values as they were
    assert SC.LEGACY_BOARD_LEVELS == ("2b", "3a", "3b", "4a", "4b", "4c", "4d", "5a", "5b")


def test_the_scorecard_reads_its_old_vector_from_the_scale():
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import scorecard as S
    assert list(S.OLD_LEVELS) == list(SC.LEGACY_BOARD_LEVELS)


# --------------------------------------------------------------------------- the emitters
def test_a_unique_reading_with_no_axis_reads_4b_held_exact_mass_only():
    f = _facts([m0("c", "C7H12O4")])[("C7H12O4", "[M-H]-")]
    assert f.evidence_level == "4b" and f.vote_cross_hold == "exact_mass_only"
    assert not f.level_reason.startswith("4c")
    assert EV._vote_class_of(f.evidence_level, f.evidence_axes) == 1


def test_an_ion_only_reading_with_its_own_13c_reads_4b_held_ion_pinned_only():
    rows = [m0("p", "C9H14O4", ion="C9H13O4-", height=1000.0),
            m0("e", "C9H14O4", adduct="[M]-.", method="ion_only:electron_attachment", ion="C9H14O4-", height=1000.0),
            child("e1", "e", "13C", 107.0)]
    f = _facts(rows)[("C9H14O4", "[M]-.")]
    assert bool(f.ion_only) and bool(f.iso)
    assert f.evidence_level == "4b" and f.vote_cross_hold == "ion_pinned_only"
    assert EV._vote_class_of(f.evidence_level, f.evidence_axes) == 1


def test_an_unheld_reading_carries_an_empty_hold():
    rows = [m0("a", "C10H16O4", ion="C10H15O4", height=1000.0), child("a1", "a", "13C+1", 107.0)]
    f = _facts(rows)[("C10H16O4", "[M-H]-")]
    assert f.evidence_level == "4b" and f.vote_cross_hold == ""


def test_no_private_decision_on_the_golden_sets_emits_a_retired_code():
    tof, orbi = _pooled("tof"), _pooled("orbi")
    no3, br = _read("tv_nitrate"), _read("tv_bromide")
    frames = [EV._series_pooled(tof, cross=EV._source_neutrals(orbi)),
              EV._series_pooled(orbi, cross=EV._source_neutrals(tof), iso=_iso("orbi")),
              EV._series_pooled(_pooled("ur"), upair=_ur_pairs(), iso=_iso("ur")),
              EV._series_pooled({"tv_nitrate": no3}), EV._series_pooled({"tv_bromide": br})]
    got = pd.concat(frames)
    assert not RETIRED & set(got["evidence_level"].astype(str))
    held = got["vote_cross_hold"].astype(str)
    assert set(held) <= {"", "exact_mass_only", "ion_pinned_only"}
    # a hold sits only on a 4b
    assert (got.loc[held != "", "evidence_level"] == "4b").all()
    # the retired readings were 4c 531 / 4d 93 in the reference file (tests/fixtures/levels/expected_levels.csv)
    exp = pd.read_csv(REPO / "tests" / "fixtures" / "levels" / "expected_levels.csv")
    assert int((exp["level"] == "4c").sum()) == 531 and int((exp["level"] == "4d").sum()) == 93


def test_the_reference_script_retires_them_alike():
    LL = _ll()
    assert not RETIRED & set(LL.SERIES_LEVEL_ORDER)
    rows = ledger([m0("c", "C7H12O4")])
    ref = LL.assign_levels(LL.measure_source("s1", rows.assign(__file="s1"), None), set())
    r = ref.set_index(["neutral", "adduct"]).loc[("C7H12O4", "[M-H]-")]
    assert r["level"] == "4b" and r["cross_hold"] == "exact_mass_only"
    assert LL.own_good_neutrals(LL.measure_source("s1", rows.assign(__file="s1"), None)) == set()


# --------------------------------------------------------------------------- the gate and the legacy reader
def test_a_held_4b_is_not_offered_to_the_corroborate_gate():
    src = ledger([m0("a", "C10H16O4", ion="C10H15O4", height=1000.0), child("a1", "a", "13C+1", 107.0),
                  m0("c", "C7H12O4")])
    assert EV._source_neutrals({"s": src}) == {"C10H16O4"}
    # a looser gate (5a) admits the held 4b, as max_level '4c' did
    assert EV._source_neutrals({"s": src}, max_level="5a") == {"C10H16O4", "C7H12O4"}
    assert EV._cross_offered("4b", "", "4b") and not EV._cross_offered("4b", "exact_mass_only", "4b")
    assert not EV._cross_offered("4b", "ion_pinned_only", "4b") and EV._cross_offered("4b", "ion_pinned_only", "5a")
    with pytest.raises(ValueError, match="max_level"):
        EV._cross_offered("4b", "", "4c")


def test_a_legacy_4c_or_4d_reads_class_1_and_never_corroborates():
    for code in sorted(RETIRED):
        assert EV._vote_class_of(code, "") == 1
        assert EV._vote_class_of(code, "corroborated") == 2
        assert EV._tof_vote_class_of(code, "iso|reagent_only_iso", "Br") == 1
        assert EV._tof_vote_class_of(code, "", "") == 0
    merged = pd.DataFrame([
        dict(neutral_formula="A1", adduct="[M-H]-", evidence_level="4b", evidence_axes="iso|files:3"),
        dict(neutral_formula="C1", adduct="[M-H]-", evidence_level="4c", evidence_axes="files:3"),
        dict(neutral_formula="D1", adduct="[M+Br]-", evidence_level="4d", evidence_axes="iso|reagent_only_iso|files:2"),
    ])
    assert EV._source_neutrals({"m": merged}) == {"A1"}
    # read as the held 4b it maps to: a looser gate admits it, exactly as its old rank did
    assert EV._source_neutrals({"m": merged}, max_level="5b") == {"A1", "C1", "D1"}
