"""One vocabulary. scale.py defines every level code; levels/vocab.py the why_code list; every
other site imports them, and no level moves."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import scale as SC

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"_l1_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- the codes
def test_the_scale_has_every_code_of_the_one_scale():
    assert SC.LEVEL_ORDER == ["1", "2a", "2b", "2c", "3a", "3b", "3c", "3d", "4a", "4b", "4c", "5a", "5b"]
    assert "2" not in SC.LEVEL_ORDER                        # level 2 has grades only
    # what the pipeline emits: 2c and 3b (MS2) in the one scale, 4c since the level gradient; 3a / 3d defined, never emitted
    assert SC.LEVELS == ["2c", "3b", "3c", "4a", "4b", "4c", "5a", "5b"]
    assert not {"3a", "3d"} & set(SC.LEVELS) and {"3a", "3d"} <= set(SC.LEVEL_ORDER)
    assert SC.BUCKETS == ["reagent", "NA"]


def test_every_code_has_its_texts_role_and_colour():
    for c in SC.LEVEL_ORDER:
        assert SC.LEVEL_MEANING[c] and SC.LEVEL_SAY[c], c
        assert SC.LEVEL_ROLE[c] in ("none", "kind", "rank"), c
        assert SC.LEVEL_COLOUR[c].startswith("#"), c
    for b in SC.BUCKETS:
        assert SC.LEVEL_MEANING[b] and SC.LEVEL_SAY[b] and SC.LEVEL_COLOUR[b]
    assert {c for c, r in SC.LEVEL_ROLE.items() if r == "rank"} == {"4a", "4b", "4c", "5a", "5b"}
    # the open claim words are marked placeholders; the emitted codes' texts are not
    assert SC.PLACEHOLDER_CODES == {"2a", "2b", "2c", "3a", "3b", "3d"}
    for c in SC.LEVEL_ORDER:
        assert (SC.PLACEHOLDER in SC.LEVEL_MEANING[c]) == (c in SC.PLACEHOLDER_CODES), c
        assert (SC.PLACEHOLDER in SC.LEVEL_SAY[c]) == (c in SC.PLACEHOLDER_CODES), c


def test_the_emitted_codes_keep_their_texts_and_colours():
    assert SC.LEVEL_MEANING["3c"].startswith("ion established, neutral / adduct split pinned")
    assert SC.LEVEL_TEXT == {"2c": "2c (4a + the formula permits one structure, by enumeration)",
                             "3b": "3b (4a + an MS2 neutral loss above its own mass decoys)",
                             "3c": "3c (split pinned + one compound for the formula in the universe, named by a lifting source)",
                             "4a": "4a (split pinned + positive fact)", "4b": "4b (split pinned, no positive fact)",
                             "4c": "4c (ion formula only)", "5a": "5a", "5b": "5b", "reagent": "reagent bucket"}
    assert DC.LEVEL_TEXT is SC.LEVEL_TEXT
    # the claim colours: 4b reads 'neutral' (the level gradient's reading) and takes 4a's colour; 4c takes the ion blue
    old = {"1": "#1D9E75", "3c": "#1D9E75", "4a": "#5FB89A", "4b": "#5FB89A", "4c": "#378ADD", "5a": "#E0A93B",
           "5b": "#C0504D", "reagent": "#8E7CC3", "NA": "#7F8C99"}
    assert {k: SC.LEVEL_COLOUR[k] for k in old} == old


def test_the_gradient_words_g1_g2():
    """The level gradient: 4a a positive fact, 4b by exclusion, 4c the ion only; 3c 'named
    candidate'. The fact families: 4a never says 'neutral measured' -- a split fact measures the split,
    an ion fact confirms the ion and leaves the split by exclusion (tests/test_fact_families.py)."""
    assert SC.LEVEL_SAY["3c"] == "named candidate"
    assert SC.LEVEL_SAY["4a"] == ("neutral formula with a positive fact (the split measured, or the ion confirmed "
                                  "with the split by exclusion)")
    assert SC.LEVEL_SAY["4b"] == "neutral formula by exclusion"
    assert SC.LEVEL_SAY["4c"] == "ion formula only"
    # since 0.13.0: a 4b's names are candidates unless the formula has one lifting-named compound
    assert "every name is a candidate" in SC.LEVEL_MEANING["4b"] and "ion_only_why" in SC.LEVEL_MEANING["4c"]
    assert SC.LEVEL_TEXT_3C_ON_4B.startswith("3c (split pinned by exclusion, no positive fact")
    assert DC.NAMED_NO_FACT_TAG.startswith("listed candidate") and DC.NAMED_NO_FACT_KIND == "listed candidate"


def test_which_source_may_emit_which_code():
    allowed = {c for cs in SC.SOURCE_CODES.values() for c in cs}
    # every emitted code has a source; 3b is MS2's alone (an MS2 neutral loss on a 4a)
    assert set(SC.LEVELS) <= set(SC.SOURCE_CODES["ms1"]) | {"3b"} and "3b" not in SC.SOURCE_CODES["ms1"]
    assert "3a" not in allowed and "3d" not in allowed      # no grade 3a; 3d off
    assert set(SC.OFF_CODES) == {"3a", "3d"}
    assert allowed | set(SC.OFF_CODES) == set(SC.LEVEL_ORDER)
    assert set(SC.SOURCE_CODES["ms2"]) == {"2a", "2b", "3b"} and "2c" in SC.SOURCE_CODES["ms1"]


# --------------------------------------------------------------------------- the claims
@pytest.mark.parametrize("level, claim", [
    ("1", "identified"), ("2a", "identified"), ("2b", "identified"), ("2c", "identified"),
    ("3a", "identified"), ("3c", "identified"), ("3b", "neutral"), ("3d", "neutral"),
    ("4a", "neutral"), ("4b", "neutral"), ("4c", "ion"), ("5a", "tentative"), ("5b", "tentative"),
    ("reagent", "reagent"), ("NA", "not assessed"),
    ("2", "tentative"), ("4d", "tentative"), (None, "tentative"), ("", "tentative"),
])
def test_every_code_has_a_claim_entry(level, claim):
    assert SC.claim_class(level) == claim


def test_no_code_falls_through_to_tentative():
    sets = (SC.CLAIM_IDENTIFIED, SC.CLAIM_NEUTRAL, SC.CLAIM_ION, SC.CLAIM_TENTATIVE)
    assert not any(a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    assert set().union(*sets) == set(SC.LEVEL_ORDER)
    assert set(SC.CLAIM_OF) == set(SC.LEVEL_ORDER) | set(SC.BUCKETS)


# --------------------------------------------------------------------------- test sets, legacy
def test_the_test_sets():
    assert SC.TEST_SETS == ("orbitrap", "tof-provisional")
    assert SC.test_set_of("tof") == "tof-provisional" and SC.test_set_of("orbitrap") == "orbitrap"
    assert SC.test_set_of(None) == "" and SC.test_set_of("unknown") == ""


def test_the_legacy_maps_hold_only_the_rule_mappings():
    # the level gradient: the legacy codes read the ion formula only -- this scale's 4c, the 'ion' claim they mapped to before
    assert SC.LEGACY_TRUNK == {"4c": "4c", "4d": "4c"}
    assert SC.LEGACY_MS2_TABLE == {"4c": "4c"}
    assert SC.legacy_level("4c") == "4c" and SC.legacy_level("4d", "trunk") == "4c"
    assert SC.legacy_level("4d", "ms2_table") is None and SC.legacy_level("4c", "ms2_table") == "4c"
    assert all(SC.claim_class(v) == "ion" for m in SC.LEGACY_MAPS.values() for v in m.values())
    for code in ("2b", "3a", "4a", None, float("nan")):     # a different rule: re-level, never relabel
        assert SC.legacy_level(code) is None
    assert all(v in SC.LEVEL_ORDER for m in SC.LEGACY_MAPS.values() for v in m.values())


def test_the_trunk_vote_classes_are_unchanged_and_imported():
    # 4c / 4d retired (tests/test_levels_trunk_retired.py): their readings are a held 4b, class 1 as before
    assert SC.TRUNK_ORDER == ["1", "2a", "2b", "3a", "3b", "4a", "4b", "5a", "5b"]
    assert SC.TRUNK_VOTE_GOOD == frozenset({"1", "2a", "2b", "3a", "3b", "4a"})
    assert SC.TRUNK_VOTE_MID == frozenset({"4b"})
    assert SC.TRUNK_VOTE_TOF_GOOD == frozenset({"1", "2a", "2b", "3a"})
    assert SC.TRUNK_VOTE_CROSS_MAX_LEVEL == "4b"
    assert EV._SERIES_ORDER == SC.TRUNK_ORDER and EV._VOTE_GOOD is SC.TRUNK_VOTE_GOOD
    assert EV._VOTE_MID is SC.TRUNK_VOTE_MID and EV._VOTE_TOF_GOOD is SC.TRUNK_VOTE_TOF_GOOD
    assert EV._VOTE_CROSS_MAX_LEVEL == "4b"


# --------------------------------------------------------------------------- reserved names
def test_no_column_takes_a_reserved_old_scale_name():
    assert SC.RESERVED_OLD_COLUMNS == ("evidence_axes", "level_reason", "n_plausible_structures")
    for cols in (SC.COLUMNS, DC.RECORD_COLUMNS, SC.INTERNAL_COLUMNS):
        assert not set(cols) & set(SC.RESERVED_OLD_COLUMNS), cols


# --------------------------------------------------------------------------- the import sites
def test_the_copies_are_imports():
    from peaky.batch import iso_checks as IC
    from peaky.reporting import pdf_report as PR
    from peaky.reporting import report as R
    assert IC._READING_COLUMNS[:len(SC.COLUMNS)] == SC.COLUMNS
    assert PR._LEVEL_COLOUR is SC.LEVEL_COLOUR and PR._CLAIM_COLOUR is SC.CLAIM_COLOUR
    assert R.OLD_LEVEL_COLUMNS == SC.RESERVED_OLD_COLUMNS and R.KNOWN_LEVELS == set(SC.LEVEL_ORDER) | set(SC.BUCKETS)
    assert EV.LEVEL_ORDER == SC.LEVEL_ORDER and EV.CLAIM_IDENTIFIED is SC.CLAIM_IDENTIFIED


def test_ab_compare_imports_the_scale_and_its_fallback_copy_matches():
    AB = _script("ab_compare")
    for k, v in AB._FALLBACK_VOCAB.items():
        assert v == getattr(SC, k), k
    # the reused-code rule reads alike in the script and the scale
    led = pd.DataFrame(dict(evidence_level=["4c", "4a"]))
    assert AB.before_scale(led) and SC.levelled_before_scale(led)
    led = led.assign(ion_only_why=["split open", ""])
    assert not AB.before_scale(led) and not SC.levelled_before_scale(led)
    assert AB.LEVEL_ORDER == SC.LEVEL_ORDER and AB.CLAIM_NEUTRAL == SC.CLAIM_NEUTRAL
    assert AB.OLD_LEVEL_COLUMNS == SC.RESERVED_OLD_COLUMNS


def test_level_ledger_reads_the_trunk_codes_from_the_scale():
    LL = _script("level_ledger")
    assert LL.SERIES_LEVEL_ORDER == SC.TRUNK_ORDER and LL.CORROBORATING_LEVELS == set(SC.TRUNK_CORROBORATING)


# --------------------------------------------------------------------------- the forced order
def test_a_ledger_with_a_new_code_and_no_old_columns_is_read_on_this_scale():
    """The vocabulary lands before any emitter: a 2c / 3b row must not blank the run."""
    from peaky.io import publish as PB
    from peaky.reporting import report as R
    led = pd.DataFrame(dict(evidence_level=["2c", "3b", "4a", "5b", None], claim=None))
    assert PB.levelled_before_scale(led) is None
    view, info = R.scale_view(led.drop(columns=["claim"]))
    assert not info["old_scale"] and list(view["evidence_level"].iloc[:4]) == ["2c", "3b", "4a", "5b"]
    # the trunk letter 4c without the release's column still marks an older scale, and so does an old column
    assert PB.levelled_before_scale(led.assign(evidence_level=["4c", "3b", "4a", "5b", None])) is not None
    assert PB.levelled_before_scale(led.assign(evidence_axes="iso")) is not None
    # ... while this scale's own 4c (a 0.12.0 ledger always carries `ion_only_why`) is never blanked
    new = led.assign(evidence_level=["4c", "4b", "4a", "5b", None], ion_only_why=["split open: x", "", "", "", ""])
    assert PB.levelled_before_scale(new) is None
    view, info = R.scale_view(new.drop(columns=["claim"]))
    assert not info["old_scale"] and list(view["evidence_level"].iloc[:4]) == ["4c", "4b", "4a", "5b"]


# --------------------------------------------------------------------------- the claim texts
def test_the_identified_claim_text_matches_its_codes():
    """'identified' is 1, 2a, 2b, 2c, 3a, 3c -- not 'level <= 3' (3b and 3d read 'neutral') -- and 2c may name no
    compound: the structure follows from the formula."""
    t = SC.CLAIM_MEANING["identified"]
    assert "level <= 3" not in t
    assert "2c" in t and "3c" in t and "3b" in t and "neutral" in t
    assert SC.CLAIM_OF["3b"] == "neutral" and SC.CLAIM_OF["2c"] == "identified"
