"""Element opening for one row by its own isotope pattern. Synthetic HC0
tables in the hc0-level/2 interface (levels.hc0); invented lines; the real uronium enumeration space."""
import json

import pandas as pd
import pytest

from peaky.assignment.levels import hc0 as HC0
from peaky.assignment.levels import space as SP
from peaky.chem import chemistry as C

KEY = "L1:test"


def _table(tmp_path, lines, rows, **side):
    d = tmp_path / "hc0"
    d.mkdir(exist_ok=True)
    sc = {"interface": HC0.INTERFACE, "hc0_version": "t", "run_key": KEY, "builder": "retro",
          "untestable_as_pass": True, "g6": "passed", "row_level_ub95": {"Cl": 7e-3, "Br": 8.8e-2, "S": 1e-3, "Si": 1e-2},
          "target_null": {"trials": 44288, "hits": 0, "ub95": 6.8e-5}, "lines_carrying": {"Cl": 9}}
    sc.update(side)
    (d / "hc0_verdicts.json").write_text(json.dumps(sc))
    pd.DataFrame(lines).to_csv(d / "hc0_verdicts.csv", index=False)
    pd.DataFrame(rows).to_csv(d / "hc0_row_evidence.csv", index=False)
    return str(d)


CL2 = dict(neutral="C11H17Cl2NOS", adduct="[M+H]+")


def _line(mz, **kw):
    base = dict(line_mz=mz, n20=8, req_Cl=True, n_Cl=2, req_Br=False, n_Br="", req_S=False, n_S="", req_Si=False,
                n_Si="", child_of="", lighter_sibling=False, testable6=False, p6=0, gate_verdict="pass",
                null_req_Cl=0, null_req_Br=0, null_req_S=0, null_req_Si=0, is_target_b=False, hal_separable=True)
    base.update(kw)
    return base


def _row(mz, n, a, **kw):
    base = dict(line_mz=mz, neutral_formula=n, adduct=a, own_pass=True, own_m2_testable=True, c_v=True, c_vi=True,
                usable="Cl")
    base.update(kw)
    return base


def _open(tmp_path, lines, rows, neutral, adduct, mz=None, **side):
    T = HC0.load(None, KEY, table_dir=_table(tmp_path, lines, rows, **side))
    ion = SP.ion_counts_of(neutral, adduct, None)
    mz = C.ion_mz(neutral, adduct) if mz is None else mz
    return HC0.open_row(T, mz=mz, neutral=neutral, adduct=adduct, ion_counts=ion,
                        neutral_counts=C.parse_formula(neutral))


def _mz(n=CL2["neutral"], a=CL2["adduct"]):
    return round(C.ion_mz(n, a), 5)


def test_t_h_opens_cl2_on_its_own_line(tmp_path):
    op, tag = _open(tmp_path, [_line(_mz())], [_row(_mz(), CL2["neutral"], CL2["adduct"])],
                    CL2["neutral"], CL2["adduct"])
    assert op is not None and op.els == (("Cl", 2),) and op.min_c == 11 and op.set_text == "Cl2" and tag == ""
    assert "element opened by its own pattern: Cl2" in op.text


def test_t_h2_no_table_and_a_foreign_key(tmp_path):
    assert HC0.open_row(None, mz=1.0, neutral="C", adduct="[M+H]+", ion_counts={}, neutral_counts={}) == \
        (None, "no HC0 record")
    d = _table(tmp_path, [_line(_mz())], [_row(_mz(), CL2["neutral"], CL2["adduct"])])
    with pytest.raises(HC0.HC0Error, match="another run"):
        HC0.load(None, "L1:other", table_dir=d)
    with pytest.raises(HC0.HC0Error, match="no identity"):
        HC0.load(None, None, table_dir=d)
    assert HC0.load(str(tmp_path / "nowhere"), KEY) is None


def test_t_h3_untestable_flag_and_g6(tmp_path):
    L, R = [_line(_mz())], [_row(_mz(), CL2["neutral"], CL2["adduct"])]
    op, tag = _open(tmp_path, L, R, CL2["neutral"], CL2["adduct"], untestable_as_pass=False)
    assert op is None and "untestable_as_pass" in tag
    op, tag = _open(tmp_path, L, R, CL2["neutral"], CL2["adduct"], g6="not run")
    assert op is None and "(g6)" in tag
    T = HC0.load(None, KEY, table_dir=_table(tmp_path, L, R, g6="not run"))
    ion = SP.ion_counts_of(CL2["neutral"], CL2["adduct"], None)
    op, _ = HC0.open_row(T, mz=_mz(), neutral=CL2["neutral"], adduct=CL2["adduct"], ion_counts=ion,
                         neutral_counts=C.parse_formula(CL2["neutral"]), g6_mode="ignore")
    assert op is not None


@pytest.mark.parametrize("lines,rows,want", [
    ([_line(282.048), _line(282.0482)], None, "two or more HC0 lines"),
    ([_line(None, n20=3)], None, "below 5 spectra"),
    ([_line(None, n_Cl=1)], None, "own pattern reads Cl1, row commits Cl2"),
    ([_line(None, child_of="281.0")], None, "child"),
    ([_line(None, lighter_sibling=True)], None, "lighter sibling"),
    ([_line(None)], [dict(own_pass=False)], "own ion fails"),
    ([_line(None)], [], "own-ion test absent"),
    ([_line(None)], [dict(c_v=False)], "partner position occupied"),
    ([_line(None)], [dict(c_vi=False)], "gate fallback"),
    ([_line(None)], [dict(usable="S")], "inconsistent"),
    ([_line(None, null_req_Cl=1)], None, "null hit"),
])
def test_t_h4_each_rule_refuses(tmp_path, lines, rows, want):
    mz = _mz()
    lines = [dict(x, line_mz=mz if x["line_mz"] is None else x["line_mz"]) for x in lines]
    if lines[0]["line_mz"] == 282.048:          # two lines inside max(1 ppm) of the ion
        lines = [dict(lines[0], line_mz=mz), dict(lines[1], line_mz=mz + mz * 0.5e-6)]
    if rows is None:
        rows = [_row(mz, CL2["neutral"], CL2["adduct"])]
    else:
        rows = [_row(mz, CL2["neutral"], CL2["adduct"], **r) for r in rows]
    op, tag = _open(tmp_path, lines, rows, CL2["neutral"], CL2["adduct"])
    assert op is None and want in tag, tag


def test_t_h4_reagent_supplied_chlorine_opens_nothing(tmp_path):
    n, a = "C6H10O4", "[M+Cl]-"
    mz = _mz(n, a)
    op, tag = _open(tmp_path, [_line(mz, n_Cl=1)], [_row(mz, n, a)], n, a)
    assert op is None and ("no openable element" in tag or "reagent supplies" in tag)


def test_t_h4_p_n_f_i_never_open(tmp_path):
    n, a = "C3H9O3P", "[M+H]+"
    mz = _mz(n, a)
    op, tag = _open(tmp_path, [_line(mz, req_Cl=False, n_Cl="")], [_row(mz, n, a, usable="")], n, a)
    assert op is None and "never open" in tag


# --------------------------------------------------------------------------- whole-cluster bromine
BR = dict(neutral="C4H7Br2Cl2O4P", adduct="[M+(CH4N2O)H]+")


def _brline(mz, **kw):
    base = dict(req_Br=True, n_Br=2, req_Cl=True, n_Cl=2, is_target_b=True, testable6=True, p6=12)
    base.update(kw)
    return _line(mz, **base)


def test_t_h8_br_opens_on_a_whole_cluster_target_and_is_held_elsewhere(tmp_path):
    mz = _mz(BR["neutral"], BR["adduct"])
    rows = [_row(mz, BR["neutral"], BR["adduct"], usable="Br;Cl")]
    op, tag = _open(tmp_path, [_brline(mz)], rows, BR["neutral"], BR["adduct"])
    assert op is not None and op.set_text == "Br2Cl2" and "target null 0/44288" in op.text
    op, tag = _open(tmp_path, [_brline(mz, is_target_b=False)], rows, BR["neutral"], BR["adduct"])
    assert op is None and tag.startswith("Br opening held: row-level null ub95 0.088")
    op, tag = _open(tmp_path, [_brline(mz)], rows, BR["neutral"], BR["adduct"],
                    target_null={"trials": 100, "hits": 1, "ub95": 0.05})
    assert op is None and "target null not clean" in tag
    op, tag = _open(tmp_path, [_brline(mz, testable6=False)], rows, BR["neutral"], BR["adduct"])
    assert op is not None                              # 4 halogens but m/z < 450: M+6 not required (rule 12)
    hi = 470.0                                         # the same cluster read above m/z 450 needs a testable M+6
    rows_hi = [_row(hi, BR["neutral"], BR["adduct"], usable="Br;Cl")]
    op, tag = _open(tmp_path, [_brline(hi, testable6=False)], rows_hi, BR["neutral"], BR["adduct"], mz=hi)
    assert op is None and "M+6" in tag


# --------------------------------------------------------------------------- the space
def test_t_h1_opening_leaves_the_base_space_alone_and_never_lowers_a_cap():
    sp = SP.Space("Ur", "uronium", [], ("amine",))
    caps = [(p.max_Cl, dict(p.min_C_for)) for p in sp.profiles]
    o = sp.opened((("Cl", 2),), 11)
    assert [(p.max_Cl, dict(p.min_C_for)) for p in sp.profiles] == caps          # unchanged
    assert all(p.max_Cl >= 2 for p in o.profiles)
    o1 = sp.opened((("Cl", 1),), 11)
    assert all(p.max_Cl == max(1, c) for p, (c, _m) in zip(o1.profiles, caps))


def test_t_h7_the_memo_key_holds_elements_and_carbon():
    sp = SP.Space("Ur", "uronium", [], ("amine",))
    a, b = sp.opened((("Cl", 2),), 11), sp.opened((("Cl", 2),), 4)
    assert a is not b and sp.opened((("Cl", 2),), 11) is a and len(sp._opened) == 2
    b2 = SP.Space("Ur", "uronium", [], ("amine",))
    x, y = b2.opened((("Cl", 2),), 4), b2.opened((("Cl", 2),), 11)
    assert [p.min_C_for for p in x.profiles] == [p.min_C_for for p in b.profiles]
    assert [p.min_C_for for p in y.profiles] == [p.min_C_for for p in a.profiles]


def test_should9_the_opened_space_admits_the_nh4_reading_of_the_same_atoms_too():
    """Opening Cl2 for C11H17Cl2NOS [M+H]+ also admits C11H14Cl2OS [M+NH4]+ (same ion, same Cl2), so
    whether the split pins is decided by the existing rules (the amine gate), not by the opening."""
    sp = SP.Space("Ur", "uronium", [], ("amine",))
    n, a = "C11H17Cl2NOS", "[M+H]+"
    counts = SP.ion_counts_of(n, a, None)
    base = SP.decompositions(sp, counts, n, a, ["[M+H]+", "[M+NH4]+", "[M+(CH4N2O)H]+"])
    assert not any(d["ok"] and d["adduct"] == a for d in base)                    # closed: Cl off the space
    op = sp.opened((("Cl", 2),), 11)
    decs = SP.decompositions(op, counts, n, a, ["[M+H]+", "[M+NH4]+", "[M+(CH4N2O)H]+"])
    ok = {(d["neutral"], d["adduct"]) for d in decs if d["ok"] and d["neutral"]}
    assert (n, a) in ok and ("C11H14Cl2OS", "[M+NH4]+") in ok


# --------------------------------------------------------------------------- the opening's invariants
def test_t_h1_an_opened_cap_is_max_of_current_and_the_row_count():
    """A profile whose cap already exceeds the row's count keeps it (a lowered cap would remove competitors and
    falsely pin a split); one below it is raised to the count."""
    import dataclasses
    sp = SP.Space("Ur", "uronium", [], ("amine",))
    sp.profiles = [dataclasses.replace(p, max_Cl=4) for p in sp.profiles[:1]] + list(sp.profiles[1:])
    o = sp.opened((("Cl", 2),), 11)
    assert o.profiles[0].max_Cl == 4
    assert all(p.max_Cl == max(2, getattr(q, "max_Cl", 0) or 0) for p, q in zip(o.profiles, sp.profiles))


def test_t_h4_a_line_whose_chlorine_is_all_the_reagents_opens_nothing(tmp_path):
    """The opened count is the neutral's own (the line's count less the reagent's supply): a [M+Cl]- line whose
    pattern reads only the reagent's Cl opens nothing, even where the row's neutral writes a Cl."""
    n, a = "C6H9ClO4", "[M+Cl]-"
    mz = _mz(n, a)
    T = HC0.load(None, KEY, table_dir=_table(tmp_path, [_line(mz, n_Cl=1)], [_row(mz, n, a)]))
    op, tag = HC0.open_row(T, mz=mz, neutral=n, adduct=a, ion_counts={"C": 6, "H": 9, "Cl": 1, "O": 4},
                           neutral_counts=C.parse_formula(n))
    assert op is None and "reagent supplies" in tag
    op2, _ = _open(tmp_path, [_line(mz, n_Cl=2)], [_row(mz, n, a)], n, a)       # its own Cl and the reagent's
    assert op2 is not None and op2.els == (("Cl", 1),)


def test_t_h10_row_open_off_is_the_ab_arm_switch(tmp_path):
    """level option row_open=off opens nothing even with a table that would open the row (the switch of a with/without comparison)."""
    from types import SimpleNamespace
    from peaky.assignment.levels import split as SPL
    mz = _mz()
    T = HC0.load(None, KEY, table_dir=_table(tmp_path, [_line(mz)], [_row(mz, CL2["neutral"], CL2["adduct"])]))
    counts = SP.ion_counts_of(CL2["neutral"], CL2["adduct"], None)
    r = SimpleNamespace(mz=mz, mz_trace=None)
    for opt, want in (("on", True), ("off", False)):
        S = SimpleNamespace(hc0=T, level_options={"row_open": opt}, ctx=SimpleNamespace(tof_axis=None))
        op = SPL.row_open(S, r, CL2["neutral"], CL2["adduct"], counts)
        assert (op is not None) is want, opt


def _opened_split(monkeypatch, opened_keys):
    """SPL.split as built, the rows in ``opened_keys`` marked as decided in their own opened space."""
    from types import SimpleNamespace
    from peaky.assignment.levels import split as SPL
    orig = SPL.split

    def fake(S, r):
        x = orig(S, r)
        if (str(r.neutral_formula), str(r.adduct)) in opened_keys:
            x["gi"]["opened"] = SimpleNamespace(set_text="Cl2")
        return x
    monkeypatch.setattr(SPL, "split", fake)


def test_t_h5_an_opened_row_neither_anchors_nor_receives_routes(monkeypatch):
    """A pinned row whose split was decided in its own opened space reads 4a/4b by OPENED_WHY, never a
    routes / listed in-pass level, and is not eligible for the cross-source base rate."""
    from tests.test_levels_decide import ACID, NITROPHENOL, _prepared
    from peaky.assignment.levels import decide as DC
    from peaky.assignment.levels import routes as RT
    _opened_split(monkeypatch, {(ACID["neutral_formula"], ACID["adduct"])})
    seen = {}
    monkeypatch.setattr(RT, "base_rate_cross", lambda pol, rc, partners, keys, elig: seen.setdefault(
        "elig", dict(zip(keys, map(bool, elig)))) and None)
    S = _prepared([ACID, NITROPHENOL])
    partners = {ACID["neutral_formula"]: {"protonation": ["src a"]},
                NITROPHENOL["neutral_formula"]: {"protonation": ["src b"]}}
    res = DC.inpass(S, partners)
    i_acid = 0
    assert res["pinned"][i_acid]
    assert res["why"][i_acid] == DC.OPENED_WHY and res["level"][i_acid] == "4a"
    assert res["why"][1] != DC.OPENED_WHY
    assert seen["elig"] == {(ACID["neutral_formula"], ACID["adduct"]): False,
                            (NITROPHENOL["neutral_formula"], NITROPHENOL["adduct"]): True}
