"""Synthetic name universes for tests. Compound names here are invented or common chemical names;
source ids are invented (``s_lift``, ``s_count``, ``s_r2``, ``s_record``) -- no list content.

``with_universe(monkeypatch, uv)`` makes every level computation in the test read ``uv`` (levels.universe.configured
is replaced); without it the tests see no universe installed (tests/conftest.py)."""
from peaky.assignment.levels import universe as UV


def uv_one(formula, name="test compound", source="s_lift", **kw):
    """One compound for ``formula``, named by a lifting source: the formula lifts."""
    return UV.Universe.from_members([(source, formula, f"{formula}|K1", name, "compound")], **kw)


def uv_named(names: dict, source="s_lift", **kw):
    """{formula: name}: each formula one compound named by a lifting source."""
    return UV.Universe.from_members([(source, f, f"{f}|K1", nm, "compound") for f, nm in names.items()], **kw)


def uv_many(formula, k=2, **kw):
    return UV.Universe.from_members([("s_lift", formula, f"{formula}|K{i}", f"isomer {i}", "compound")
                                     for i in range(k)], **kw)


def uv_count_only(formula, name="test compound", **kw):
    return UV.Universe.from_members([("s_count", formula, f"{formula}|K1", name, "compound")], **kw)


def uv_r2(formula, name="test compound", **kw):
    return UV.Universe.from_members([("s_lift", formula, f"{formula}|K1", name, "compound"),
                                     ("s_r2", formula, f"{formula}|formula-only:s_r2", "", "formula_only")], **kw)


def uv_incomplete(formula, name="test compound"):
    return UV.Universe.from_members([("s_lift", formula, f"{formula}|K1", name, "compound"),
                                     ("s_count", "C1H4", "C1H4|K9", "other", "compound")], complete=False)


def with_universe(monkeypatch, uv):
    monkeypatch.setattr(UV, "configured", lambda formulas=None, roles=None: uv)
    return uv


def uv_from_lists(lists, formulas):
    """A universe in which every formula a run's ContextLists names (a named hit) is ONE compound named by a
    lifting source (its first named entry): the pre-universe 'a named entry makes 3c' cases, restated on the
    universe rule."""
    members = []
    for f in dict.fromkeys(str(x) for x in formulas):
        named = [h for h in lists.hits(f) if h.get("named")]
        if named:
            members.append(("s_lift", f, f"{f}|K1", named[0]["name"], "compound"))
    return UV.Universe.from_members(members) if members else UV.Universe.from_members(
        [("s_lift", "C1H4", "C1H4|K1", "placeholder", "compound")])


def same_as_golden(path, golden) -> bool:
    """A file equals its pre-universe golden: byte for byte, or -- a merged ledger -- every byte of every column
    but the appended name-universe columns (levels.naming.UNIVERSE_COLUMNS)."""
    import filecmp

    import pandas as pd

    from peaky.assignment.levels import naming as NM
    if filecmp.cmp(path, golden, shallow=False):
        return True
    got = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(NM.UNIVERSE_COLUMNS) <= set(got.columns):
        return False
    want = pd.read_csv(golden, dtype=str, keep_default_na=False)
    return got.drop(columns=list(NM.UNIVERSE_COLUMNS)).to_csv(index=False) == want.to_csv(index=False)
