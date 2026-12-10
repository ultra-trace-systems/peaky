"""The 5b reason fields end to end on the two real Orbitrap level fixtures (tests/fixtures/levels/v1_*).

Every 5b row says why (a rejected_by or an untested token); no ceiling token is a rejection; every token is in
the closed list and in its field's groups; off 5b the rejection / untested fields are empty. The levels
themselves are pinned by tests/test_levels_fixtures.py (expected_levels_v1.csv.gz): the fields are new columns.
"""
from __future__ import annotations

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import vocab as VB
from tests.test_levels_fixtures import EXPECTED, SETS, materialize


@pytest.fixture(scope="module")
def levels(tmp_path_factory):
    base = tmp_path_factory.mktemp("reason_fixtures")
    return {s: EV.level_source(EV.source_from_run_dir(str(materialize(s, base)))) for s in SETS}


def _tokens(v) -> list[str]:
    s = "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)
    return [t for t in s.split("|") if t]


@pytest.mark.parametrize("name", SETS)
def test_every_5b_row_says_why_and_the_tokens_sit_in_their_fields(name, levels):
    lv = levels[name]
    assert set(SC.REASON_COLUMNS) <= set(lv.columns)
    is5b = lv["evidence_level"].astype(str) == "5b"
    said = lv["rejected_by"].map(_tokens).map(bool) | lv["untested"].map(_tokens).map(bool)
    assert said[is5b].all(), lv.loc[is5b & ~said, ["neutral_formula", "adduct", "evidence"]].head(5).to_dict("records")
    for field, groups in VB.FIELD_GROUPS.items():
        for v in lv[field]:
            for t in _tokens(v):
                assert VB.group(t) in groups, (field, t)
    for field in ("rejected_by", "rejected_note", "untested", "untested_why"):
        off = lv.loc[~is5b, field].map(lambda v: "" if pd.isna(v) else str(v))
        assert (off == "").all(), (field, lv.loc[~is5b & (off != ""), ["neutral_formula", "adduct", field]].head(3))
    # one note per token: the notes split into as many parts as the tokens
    for tok, note in (("rejected_by", "rejected_note"), ("untested", "untested_why")):
        for a, b in zip(lv[tok], lv[note]):
            n = len(_tokens(a))
            if n:
                assert len(str(b).split(" || ")) == n, (a, b)
    # a ceiling row: a 5a ceiling the pass applied always names its token
    ceil = lv["tag_kinds"].astype(str).str.contains("5a ceiling")
    assert lv.loc[ceil, "ceilings"].map(_tokens).map(bool).all()


@pytest.mark.parametrize("name", SETS)
def test_the_fields_move_no_level(name, levels):
    exp = pd.read_csv(EXPECTED, dtype=str, keep_default_na=False)
    exp = exp[exp["set"] == name].set_index(["neutral_formula", "adduct"])["evidence_level"]
    got = levels[name].set_index(["neutral_formula", "adduct"])["evidence_level"].astype(str)
    assert (got.reindex(exp.index) == exp).all()
