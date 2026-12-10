"""The internal pass's route / ladder tokens are renamed before any public 3a / 3b / 3d exists."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import scale as SC

ROOT = Path(__file__).resolve().parents[1]


def test_the_internal_pass_tokens_are_no_level_of_the_scale():
    toks = {SC.INPASS_ROUTES, SC.INPASS_ROUTES_LISTED, SC.INPASS_LADDER, SC.INPASS_LADDER_LISTED}
    assert len(toks) == 4 and not toks & (set(SC.LEVEL_ORDER) | set(SC.BUCKETS) | set(SC.TRUNK_ORDER))
    assert SC.INPASS_ANCHORS == toks | {"3c"} and RT.PARTNER_LEVELS is SC.INPASS_ANCHORS
    for tok, why, kind, text in [(SC.INPASS_ROUTES, "routes", "two routes", "two routes"),
                                 (SC.INPASS_ROUTES_LISTED, "routes", "two routes", "two routes + listed"),
                                 (SC.INPASS_LADDER, "ladder", "ladder", "ladder"),
                                 (SC.INPASS_LADDER_LISTED, "ladder", "ladder", "ladder + listed")]:
        assert RT.anchor_kind(tok, why) == kind and RT.anchor_why(tok, why) == text
    for old in ("3a", "3b", "3d"):                          # the old tokens anchor nothing any more
        assert RT.anchor_kind(old, "routes") == RT.ANCHOR_NONE


def test_level_ledger_reads_the_tokens_from_the_scale():
    spec = importlib.util.spec_from_file_location("_l1_tok_level_ledger", ROOT / "scripts" / "level_ledger.py")
    LL = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = LL
    spec.loader.exec_module(LL)
    assert LL.anchor_of(SC.INPASS_ROUTES_LISTED, "routes") == ("two routes", "two routes + listed")
    assert LL.anchor_of(SC.INPASS_LADDER, "ladder") == ("ladder", "ladder")
    assert LL.anchor_of("3a", "routes") == ("none", "routes")
