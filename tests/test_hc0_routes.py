"""The consumer side: the routes of hc0-level/3 in levels.hc0 -- SP2, V4 (Cl only), the weak route under its three
readings (a_class / r_class / r_tw), Br never on the weak route, the null_req refusal on every route, the /2 logic
under hc0_routes=off, the switch-mismatch guard of the R-readings, the associated refusal, element_opened's text,
and load_in_run. Synthetic tables; tags 'naled-like', 'urea-like'; the null values are vendored constants."""
import json
import os

import pytest

from peaky.assignment.levels import hc0 as HC0
from peaky.assignment.levels import space as SP
from peaky.chem import chemistry as C

KEY = "L1:test"

#: route nulls (12 reference sets): SP2_Cl / SP2_Br 0 / 71,648; V4 N-same 0 / 9,014
SP2_NULL = {"trials": 71648, "hits": 0, "ub95": 4.18e-5, "bar": 1e-3}
V4_NULL = {"trials": 9014, "hits": 0, "ub95": 3.32e-4, "bar": 1e-3}
#: A-class, Cl, all lines by offset class (class -> trials, hits, ub95)
A_CL = {"4": (352, 0, 8.47e-3), "6": (2334, 4, 3.92e-3), "8": (7856, 9, 2.00e-3), "12": (27600, 18, 9.67e-4),
        "22": (33506, 7, 3.92e-4)}
A_SI = {"4": (352, 0, 8.47e-3), "6": (2334, 0, 2.69e-3), "8": (7856, 0, 3.81e-4), "12": (27600, 9, 5.69e-4),
        "22": (33506, 1, 1.42e-4)}
#: R-class, Cl, predicted REF2 (class -> trials, hits, ub95); R-tw REF2 Cl 0 / 382 -> 7.81e-3
R_CL = {"6": (48, 0, 6.05e-2), "8": (48, 0, 6.05e-2), "12": (132, 0, 2.24e-2), "22": (154, 0, 1.93e-2)}
R_TW_CL = {"trials": 382, "hits": 0, "ub95": 7.81e-3}

NALED_LIKE = dict(neutral="C4H7Br2Cl2O4P", adduct="[M+(CH4N2O)H]+")      # naled-like Br2Cl2, urea-like channel
DC_H = dict(neutral="C11H17Cl2NOS", adduct="[M+H]+")
DC_U = dict(neutral="C11H17Cl2NOS", adduct="[M+(CH4N2O)H]+")
CL1 = dict(neutral="C4H4ClNOS", adduct="[M+H]+")
SI4 = dict(neutral="C8H24O4Si4", adduct="[M+H]+")
BRCL = dict(neutral="C6H5BrClNO2", adduct="[M+H]+")


def _cls(d):
    return {c: {"lines": t // int(c), "trials": t, "hits": h, "ub95": u} for c, (t, h, u) in d.items()}


def _row_null(a_cl=A_CL, r_cl=R_CL, tw_cl=R_TW_CL, a_br=None):
    return {"Cl": {"a_class": _cls(a_cl), "r_class": _cls(r_cl), "r_tw": dict(tw_cl)},
            "S": {"a_class": _cls(A_SI), "r_class": {}, "r_tw": {"trials": 0, "hits": 0, "ub95": None}},
            "Si": {"a_class": _cls(A_SI), "r_class": {}, "r_tw": {"trials": 290, "hits": 0, "ub95": 1.028e-2}},
            "Br": {"a_class": _cls(a_br or {"22": (33506, 0, 1e-4)}), "r_class": {},
                   "r_tw": {"trials": 74, "hits": 0, "ub95": 3.97e-2}}}


def _side(**kw):
    sc = {"interface": "hc0-level/3", "hc0_version": "t", "run_key": KEY, "builder": "retro",
          "untestable_as_pass": True, "g6": "passed",
          "row_level_ub95": {"Cl": 7.81e-3, "Br": 3.97e-2, "S": 1.2e-3, "Si": 1.028e-2},
          "target_null": {"trials": 44288, "hits": 0, "ub95": 6.8e-5}, "lines_carrying": {"Cl": 9},
          "route_null": {"SP2_Cl": dict(SP2_NULL), "SP2_Br": dict(SP2_NULL), "V4": dict(V4_NULL)},
          "row_null": _row_null(), "row_null_reading": "a_class",
          "row_null_basis": {"set": "own"}, "reference": {"sha256_12": None, "rows_tree": [], "switches": {}},
          "switches": {"gate_area": "1", "vk": "0", "tier": "0", "assoc": "0"}, "run_token": None}
    sc.update(kw)
    return sc


def _mz(row):
    return round(C.ion_mz(row["neutral"], row["adduct"]), 5)


def _line(row, **kw):
    ion = SP.ion_counts_of(row["neutral"], row["adduct"], None)
    base = dict(line_mz=_mz(row), n20=8, child_of="", lighter_sibling=False, testable6=False, p6=0,
                gate_verdict="pass", is_target_b=False, hal_separable=True, n_null=22, sp2=False, v4_partner="",
                associated_with="")
    for el in ("Cl", "Br", "S", "Si"):
        base[f"req_{el}"] = False
        base[f"n_{el}"] = ""
        base[f"null_req_{el}"] = 0
    for el in ("Cl", "Br", "Si"):
        if ion.get(el):
            base[f"req_{el}"] = True
            base[f"n_{el}"] = ion[el]
    base.update(kw)
    return base


def _row(row, usable, **kw):
    base = dict(line_mz=_mz(row), neutral_formula=row["neutral"], adduct=row["adduct"], own_pass=True,
                own_m2_testable=True, c_v=True, c_vi=True, usable=usable, routes="")
    base.update(kw)
    return base


def _table(tmp_path, lines, rows, side):
    import pandas as pd
    d = tmp_path / "hc0"
    d.mkdir(exist_ok=True)
    (d / "hc0_verdicts.json").write_text(json.dumps(side))
    pd.DataFrame(lines).to_csv(d / "hc0_verdicts.csv", index=False)
    pd.DataFrame(rows).to_csv(d / "hc0_row_evidence.csv", index=False)
    return str(d)


def _open(T, row, **opts):
    ion = SP.ion_counts_of(row["neutral"], row["adduct"], None)
    return HC0.open_row(T, mz=_mz(row), neutral=row["neutral"], adduct=row["adduct"], ion_counts=ion,
                        neutral_counts=C.parse_formula(row["neutral"]), **opts)


def _T(tmp_path, lines, rows, **side):
    return HC0.load(None, KEY, table_dir=_table(tmp_path, lines, rows, _side(**side)))


ON = dict(routes="on")


# ------------------------------------------------------------------------------------------------ interface
def test_both_interfaces_load_and_an_unknown_one_is_refused(tmp_path):
    assert HC0.INTERFACES == ("hc0-level/2", "hc0-level/3")
    assert HC0.__version__ == "2.0.2"
    T = _T(tmp_path, [_line(CL1)], [_row(CL1, "Cl")])
    assert T.v3
    with pytest.raises(HC0.HC0Error, match="interface"):
        _T(tmp_path, [_line(CL1)], [_row(CL1, "Cl")], interface="hc0-level/9")


def test_the_default_reading_is_a_class_and_an_unknown_reading_is_an_error(tmp_path):
    assert HC0.ROW_NULL_READING_DEFAULT == "a_class"
    assert HC0.ROW_NULL_READINGS == ("a_class", "r_class", "r_tw")
    T = _T(tmp_path, [_line(CL1)], [_row(CL1, "Cl")])
    with pytest.raises(ValueError, match="hc0_rownull"):
        _open(T, CL1, routes="on", rownull="n_eff")


# ------------------------------------------------------------------------------------------------ (a) SP2
def test_t16a_sp2_opens_br2cl2_while_every_cl_class_bound_is_above_the_bar(tmp_path):
    closed = {c: (t, 50, 0.02) for c, (t, _h, _u) in A_CL.items()}
    T = _T(tmp_path, [_line(NALED_LIKE, sp2=True, is_target_b=True, n_null=12)], [_row(NALED_LIKE, "Br;Cl")],
           row_null=_row_null(a_cl=closed, tw_cl={"trials": 382, "hits": 1, "ub95": None}),
           row_level_ub95={"Cl": None, "Br": 3.97e-2, "S": 1.2e-3, "Si": 1.028e-2})
    for reading in HC0.ROW_NULL_READINGS:
        op, tag = _open(T, NALED_LIKE, routes="on", rownull=reading)
        assert tag == "" and op.els == (("Br", 2), ("Cl", 2))
        assert op.route == "Br:SP2;Cl:SP2" and op.via_text == "Br2Cl2 via SP2"
        assert op.ion_hal == (2, 2)
        assert "SP2" in op.text and "4.18e-05" in op.text


def test_t16a_sp2_bar_above_1e3_closes_the_row(tmp_path):
    T = _T(tmp_path, [_line(NALED_LIKE, sp2=True, is_target_b=True)], [_row(NALED_LIKE, "Br;Cl")],
           route_null={"SP2_Cl": dict(SP2_NULL, ub95=2e-3), "SP2_Br": dict(SP2_NULL), "V4": dict(V4_NULL)})
    op, tag = _open(T, NALED_LIKE, **ON)
    assert op is None and tag == "Cl SP2 route null ub95 0.002 > 0.001"


# ------------------------------------------------------------------------------------------------ (b) V4
def test_t16b_v4_opens_cl2_on_both_rows_of_a_pair(tmp_path):
    lh, lu = _line(DC_H, n_null=8), _line(DC_U, n_null=8)
    lh["v4_partner"], lu["v4_partner"] = f"{lu['line_mz']:.4f}", f"{lh['line_mz']:.4f}"
    closed = {c: (t, 50, 0.02) for c, (t, _h, _u) in A_CL.items()}
    T = _T(tmp_path, [lh, lu], [_row(DC_H, "Cl"), _row(DC_U, "Cl")], row_null=_row_null(a_cl=closed))
    for row in (DC_H, DC_U):
        op, tag = _open(T, row, **ON)
        assert tag == "" and op.els == (("Cl", 2),) and op.route == "Cl:V4" and op.via_text == "Cl2 via V4"
        assert "3.32e-04" in op.text and op.ion_hal == (0, 2)


def test_t16b_v4_partner_must_pin_the_same_cl_count(tmp_path):
    lh, lu = _line(DC_H, n_null=8), _line(DC_U, n_null=8, n_Cl=3)
    lh["v4_partner"], lu["v4_partner"] = f"{lu['line_mz']:.4f}", f"{lh['line_mz']:.4f}"
    closed = {c: (t, 50, 0.02) for c, (t, _h, _u) in A_CL.items()}
    T = _T(tmp_path, [lh, lu], [_row(DC_H, "Cl")], row_null=_row_null(a_cl=closed))
    op, tag = _open(T, DC_H, **ON)
    assert op is None and tag.startswith("Cl weak route (a_class)")


def test_t16b_v4_opens_cl_only_never_br(tmp_path):
    """In a planted Br1Cl1 pair Cl stands on V4 but Br has no route: the row needs both, so it stays closed."""
    other = dict(neutral=BRCL["neutral"], adduct="[M+(CH4N2O)H]+")
    l1, l2 = _line(BRCL, n_null=22), _line(other, n_null=22)
    l1["v4_partner"], l2["v4_partner"] = f"{l2['line_mz']:.4f}", f"{l1['line_mz']:.4f}"
    T = _T(tmp_path, [l1, l2], [_row(BRCL, "Br;Cl")])
    op, tag = _open(T, BRCL, **ON)
    assert op is None and tag == "Br opening held: Br opens on SP2 only (no weak route for Br)"


# ------------------------------------------------------------------------------------------------ (c) A-class
def test_t16c_a_class_opens_a_class22_cl1_line(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="a_class")
    assert tag == "" and op.els == (("Cl", 1),) and op.route == "Cl:weak/a_class"
    assert op.via_text == "Cl1 via weak/a_class" and "class 22" in op.text and "3.92e-04" in op.text


def test_t16c_class4_opens_at_8_47e3_and_closes_with_one_hit(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=4)], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="a_class")
    assert tag == "" and op is not None
    hit = dict(A_CL, **{"4": (352, 1, 1.34e-2)})
    T = _T(tmp_path, [_line(CL1, n_null=4)], [_row(CL1, "Cl")], row_null=_row_null(a_cl=hit))
    op, tag = _open(T, CL1, routes="on", rownull="a_class")
    assert op is None and tag == "Cl weak route (a_class): class 4 ub95 0.0134 > 0.01"


def test_t16c_a_class_without_its_class_closes(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=10)], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="a_class")
    assert op is None and tag == "Cl weak route (a_class): no trials in offset class 10"
    T = _T(tmp_path, [_line(CL1, n_null="")], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="a_class")
    assert op is None and tag == "Cl weak route (a_class): the line has no offset class"


def test_t16c_si_opens_on_a_planted_si_row(tmp_path):
    T = _T(tmp_path, [_line(SI4, n_null=8)], [_row(SI4, "Si")])
    op, tag = _open(T, SI4, routes="on", rownull="a_class")
    assert tag == "" and op.els == (("Si", 4),) and op.via_text == "Si4 via weak/a_class" and op.ion_hal == ()


# ------------------------------------------------------------------------------------------------ (d) R-class
def test_t16d_r_class_closes_the_class22_line_and_opens_with_a_planted_bound(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="r_class")
    assert op is None and tag == "Cl weak route (r_class): class 22 ub95 0.0193 > 0.01"
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")],
           row_null=_row_null(r_cl=dict(R_CL, **{"22": (299, 0, 9e-3)})))
    op, tag = _open(T, CL1, routes="on", rownull="r_class")
    assert tag == "" and op.via_text == "Cl1 via weak/r_class"
    T = _T(tmp_path, [_line(CL1, n_null=4)], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="r_class")
    assert op is None and tag == "Cl weak route (r_class): no trials in offset class 4"


# ------------------------------------------------------------------------------------------------ (e) R-tw
def test_t16e_r_tw_opens_and_is_undefined_with_a_hit(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")])
    op, tag = _open(T, CL1, routes="on", rownull="r_tw")
    assert tag == "" and op.via_text == "Cl1 via weak/r_tw" and "7.81e-03" in op.text
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")],
           row_null=_row_null(tw_cl={"trials": 382, "hits": 1, "ub95": None,
                                     "note": "R-tw undefined at k > 0 (as defined)"}))
    op, tag = _open(T, CL1, routes="on", rownull="r_tw")
    assert op is None and tag == "Cl weak route (r_tw): R-tw undefined at k > 0 (as defined)"


# ------------------------------------------------------------------------------------------------ (f) Br weak
def test_t16f_br_never_opens_on_the_weak_route(tmp_path):
    br1 = dict(neutral="C6H6BrNO2", adduct="[M+H]+")
    T = _T(tmp_path, [_line(br1, n_null=22)], [_row(br1, "Br")])
    for reading in HC0.ROW_NULL_READINGS:
        op, tag = _open(T, br1, routes="on", rownull=reading)
        assert op is None and tag == "Br opening held: Br opens on SP2 only (no weak route for Br)"


# ------------------------------------------------------------------------------------------------ (g) null_req
@pytest.mark.parametrize("reading", HC0.ROW_NULL_READINGS)
def test_t16g_a_null_req_hit_refuses_on_every_route(tmp_path, reading):
    lh, lu = _line(DC_H, n_null=8, null_req_Cl=1), _line(DC_U, n_null=8)
    lh["v4_partner"], lu["v4_partner"] = f"{lu['line_mz']:.4f}", f"{lh['line_mz']:.4f}"
    cases = [([_line(NALED_LIKE, sp2=True, is_target_b=True, null_req_Cl=1)], [_row(NALED_LIKE, "Br;Cl")], NALED_LIKE),
             ([lh, lu], [_row(DC_H, "Cl")], DC_H),
             ([_line(CL1, n_null=22, null_req_Cl=1)], [_row(CL1, "Cl")], CL1)]
    for lines, rows, row in cases:
        T = _T(tmp_path, lines, rows)
        op, tag = _open(T, row, routes="on", rownull=reading)
        assert op is None and tag == "HC0 null hit for Cl"


# ------------------------------------------------------------------------------------------------ (h) routes off
def test_t16h_routes_off_reads_a_v3_table_by_the_v2_logic(tmp_path):
    lines = [_line(CL1, n_null=22), _line(NALED_LIKE, sp2=True, is_target_b=True), _line(SI4, n_null=8)]
    rows = [_row(CL1, "Cl"), _row(NALED_LIKE, "Br;Cl"), _row(SI4, "Si")]
    (tmp_path / "a").mkdir()
    T3 = _T(tmp_path / "a", lines, rows)
    v2 = {k: v for k, v in _side().items() if k in ("interface", "hc0_version", "run_key", "builder",
                                                    "untestable_as_pass", "g6", "row_level_ub95", "target_null",
                                                    "lines_carrying")}
    v2["interface"] = "hc0-level/2"
    (tmp_path / "b").mkdir()
    T2 = HC0.load(None, KEY, table_dir=_table(tmp_path / "b", [{k: v for k, v in x.items() if k not in
                                                                ("n_null", "sp2", "v4_partner", "associated_with")}
                                                               for x in lines],
                                              [{k: v for k, v in x.items() if k != "routes"} for x in rows], v2))
    for row in (CL1, NALED_LIKE, SI4):
        assert _open(T3, row, routes="off") == _open(T2, row)
        assert _open(T3, row) == _open(T2, row)                      # the default is off
    op, _ = _open(T3, CL1)
    assert op.route == "" and op.via_text == ""


def test_t16h_routes_off_with_an_undefined_r_tw_closes(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")],
           row_level_ub95={"Cl": None, "Br": 3.97e-2, "S": 1.2e-3, "Si": 1.028e-2})
    op, tag = _open(T, CL1)
    assert op is None and tag == "Cl row-level null ub95 None > 0.01"


# ------------------------------------------------------------------------------------------------ (j) guard
def test_t16j_switch_mismatch_closes_the_r_readings_only(tmp_path):
    lh, lu = _line(DC_H, n_null=8), _line(DC_U, n_null=8)
    lh["v4_partner"], lu["v4_partner"] = f"{lu['line_mz']:.4f}", f"{lh['line_mz']:.4f}"
    lines = [_line(CL1, n_null=22), _line(NALED_LIKE, sp2=True, is_target_b=True), lh, lu]
    rows = [_row(CL1, "Cl"), _row(NALED_LIKE, "Br;Cl"), _row(DC_H, "Cl")]
    T = _T(tmp_path, lines, rows, row_null_basis={"set": "refused: switch mismatch (assoc)"},
           row_null=_row_null(r_cl=dict(R_CL, **{"22": (299, 0, 9e-3)})))
    for reading in ("r_class", "r_tw"):
        op, tag = _open(T, CL1, routes="on", rownull=reading)
        assert op is None and tag == "row null refused: switch mismatch (assoc)"
        assert _open(T, NALED_LIKE, routes="on", rownull=reading)[0].route == "Br:SP2;Cl:SP2"
        assert _open(T, DC_H, routes="on", rownull=reading)[0].route == "Cl:V4"
    op, tag = _open(T, CL1, routes="on", rownull="a_class")
    assert tag == "" and op.route == "Cl:weak/a_class"


# ------------------------------------------------------------------------------------------------ associated
def test_an_associated_line_opens_nothing(tmp_path):
    T = _T(tmp_path, [_line(NALED_LIKE, sp2=True, is_target_b=True, associated_with="438.8220-HBr")],
           [_row(NALED_LIKE, "Br;Cl")])
    for routes in ("on", "off"):
        op, tag = _open(T, NALED_LIKE, routes=routes)
        assert op is None and tag == "HC0 line is an associated line (438.8220-HBr): it opens nothing"


# ------------------------------------------------------------------------------------------------ (k) records
def test_t16k_via_text_and_the_opened_record(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=22)], [_row(CL1, "Cl")])
    op, _ = _open(T, CL1, routes="on", rownull="a_class")
    assert op.via_text == "Cl1 via weak/a_class" and T.record["opened"] == {"Cl1 via weak/a_class": 1}
    assert T.record["reading"] == "a_class" and T.record["routes"] == "on"


def test_vk_sets_follow_the_option_and_carry_halogens_only(tmp_path):
    T = _T(tmp_path, [_line(NALED_LIKE, sp2=True, is_target_b=True), _line(SI4, n_null=8)],
           [_row(NALED_LIKE, "Br;Cl"), _row(SI4, "Si")])
    assert _open(T, NALED_LIKE, routes="on", vk="on")[0].vk_sets == frozenset({(2, 2)})
    assert _open(T, NALED_LIKE, routes="on")[0].vk_sets == frozenset()
    assert _open(T, SI4, routes="on", vk="on")[0].vk_sets == frozenset()


def test_ion_hal_needs_a_separable_line(tmp_path):
    T = _T(tmp_path, [_line(CL1, n_null=22, hal_separable=False)], [_row(CL1, "Cl")])
    op, _ = _open(T, CL1, routes="on")
    assert op is not None and op.ion_hal == ()


# ------------------------------------------------------------------------------------------------ load_in_run
def test_load_in_run_reads_the_runs_own_unstamped_table_only(tmp_path):
    side = _side(builder="in-run", run_key=None, run_token="abcd1234abcd1234")
    d = _table(tmp_path, [_line(CL1)], [_row(CL1, "Cl")], side)
    T = HC0.load_in_run(d, "abcd1234abcd1234")
    assert T is not None and T.side["builder"] == "in-run"
    for bad, match in ((dict(side, run_token="ffff"), "token"), (dict(side, builder="retro"), "in-run"),
                       (dict(side, run_key=KEY), "stamped")):
        (tmp_path / "hc0" / "hc0_verdicts.json").write_text(json.dumps(bad))
        with pytest.raises(HC0.HC0Error, match=match):
            HC0.load_in_run(d, "abcd1234abcd1234")
    assert HC0.load_in_run(str(tmp_path / "nowhere"), "abcd") is None
    assert HC0.load_in_run(None, "abcd") is None


# ------------------------------------------------------------------------------------------------ the options
def test_t16k_the_four_hc0_level_options_and_their_commit_defaults():
    """§13.1: hc0_routes / hc0_vk / hc0_step1 off, hc0_rownull = ROW_NULL_READING_DEFAULT (the writer records the
    same default); naming.options() records them (batch_summary.level_options, relevel records)."""
    from peaky.assignment.levels import naming as NM
    from peaky.batch import halclusters as HC
    d = NM.LEVEL_OPTIONS_DEFAULT
    assert (d["hc0_routes"], d["hc0_vk"], d["hc0_step1"], d["hc0_rownull"]) == ("off", "off", "off", "a_class")
    assert d["hc0_rownull"] == HC0.ROW_NULL_READING_DEFAULT == HC.ROW_NULL_READING_DEFAULT
    assert d["rule"] == "universe" and d["row_open"] == "on" and d["hc0_g6"] == "require"
    o = NM.options({"hc0_rownull": "r_tw", "hc0_routes": "on"})
    assert (o["hc0_rownull"], o["hc0_routes"], o["hc0_vk"]) == ("r_tw", "on", "off")


# ------------------------------------------------------------------------------------------------ the ladder helper
def test_a1_the_ladder_helper_lists_s_and_si_rows_that_changed():
    import pandas as pd
    base = pd.DataFrame(dict(neutral_formula=["C4H4ClNOS", "C8H24O4Si4", "C4H7Br2Cl2O4P", "C10H16O4"],
                             adduct=["[M+H]+"] * 4, evidence_level=["5a", "4b", "5a", "4a"],
                             element_opened=["", "", "", ""]))
    assert HC0.ladder_s_si_changes(base, base.copy()).empty
    l1 = base.copy()
    l1.loc[2, ["evidence_level", "element_opened"]] = ["4a", "Br2Cl2 via SP2"]     # no S / Si: not listed
    l1.loc[3, "evidence_level"] = "4b"                                            # no S / Si: not listed
    assert HC0.ladder_s_si_changes(base, l1).empty
    l1.loc[0, "element_opened"] = "Cl1 via weak/a_class"                           # carries S: listed
    l1.loc[1, "evidence_level"] = "4a"
    ch = HC0.ladder_s_si_changes(base, l1)
    assert ch[["neutral_formula", "adduct"]].values.tolist() == [["C4H4ClNOS", "[M+H]+"], ["C8H24O4Si4", "[M+H]+"]]
    assert ch["columns"].tolist() == ["element_opened", "evidence_level"]
    assert HC0.ladder_s_si_changes(base, l1.drop(index=1)).iloc[-1]["columns"] == "row missing"


def test_a1_the_ladder_helper_reads_element_opened_as_opened_or_not():
    import pandas as pd
    a = pd.DataFrame(dict(neutral_formula=["C10H22ClOPS3"], adduct=["[M-H]-"], evidence_level=["4b"],
                          competitors_left=[""], element_opened=["S3"]))
    b = a.assign(element_opened=["S3 via weak/a_class"])
    assert HC0.ladder_s_si_changes(a, b).empty
    assert HC0.ladder_s_si_changes(a, b.assign(element_opened=[""]))["columns"].tolist() == ["element_opened"]


# ------------------------------------------------------------------------------------------------ the in-run refusal's scope
def _run_with_table(tmp_path, name, side):
    """A run dir whose own tables/ holds the HC0 tables with sidecar ``side``."""
    import pandas as pd
    run = tmp_path / name
    (run / "tables").mkdir(parents=True)
    (run / "tables" / "hc0_verdicts.json").write_text(json.dumps(side))
    pd.DataFrame([_line(CL1)]).to_csv(run / "tables" / "hc0_verdicts.csv", index=False)
    pd.DataFrame([_row(CL1, "Cl")]).to_csv(run / "tables" / "hc0_row_evidence.csv", index=False)
    return run


def test_k1_the_unstamped_refusal_covers_the_runs_own_table_only(tmp_path, monkeypatch):
    """Scope: an unstamped in-run sidecar (run_key null) in the run's OWN tables/ loads refused with its reason
    (no identity, or not stamped), also when --hc0-table names that same directory -- by its plain path, with a
    trailing slash, relative to the working directory or through a symlink (the same directory on disk, not the same
    string); the same sidecar handed by --hc0-table from another directory is another run's table: an error, as a key
    mismatch is."""
    side = _side(builder="in-run", run_key=None, run_token="abcd1234abcd1234")
    run = _run_with_table(tmp_path, "run", side)
    T = HC0.load(str(run), None)
    assert T.refused.startswith("run has no identity") and T.record["refused"] == T.refused
    T = HC0.load(str(run), KEY)
    assert T.refused == "in-run HC0 table not stamped with the run key"
    T = HC0.load(str(run), KEY, table_dir=str(run / "tables"))     # --hc0-table naming the run's own tables/
    assert T.refused == "in-run HC0 table not stamped with the run key"
    (tmp_path / "own_link").symlink_to(run / "tables", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    for named in (str(run / "tables") + "/", os.path.join("run", "tables"), os.path.join("run", "tables") + "/",
                  str(tmp_path / "own_link"), "own_link"):
        T = HC0.load(str(run), KEY, table_dir=named)              # the same directory by another spelling: own
        assert T.refused == "in-run HC0 table not stamped with the run key", named
        T = HC0.load(str(run), None, table_dir=named)
        assert T.refused.startswith("run has no identity"), named
    other = _run_with_table(tmp_path, "other", side)                # another run's unstamped in-run table
    with pytest.raises(HC0.HC0Error, match="HC0 table of another run"):
        HC0.load(str(run), KEY, table_dir=str(other / "tables"))
    with pytest.raises(HC0.HC0Error, match="run has no identity"):
        HC0.load(str(run), None, table_dir=str(other / "tables"))
    with pytest.raises(HC0.HC0Error, match="HC0 table of another run"):  # a real key mismatch on the own table
        HC0.load(str(_run_with_table(tmp_path, "mism", dict(side, run_key="L1:other"))), KEY)
    assert HC0.load(str(_run_with_table(tmp_path, "keyed", dict(side, run_key=KEY))), KEY).refused == ""


def test_k1_a_foreign_unstamped_table_on_a_run_without_tables_is_another_runs(tmp_path):
    """Scope, no own tables/: a run dir that has no tables/ directory cannot be compared with the handed one (the
    comparison of a missing directory fails); an unstamped in-run sidecar handed by --hc0-table from another run is
    then not the run's own and raises as another run's table, never loads refused as if it were own."""
    side = _side(builder="in-run", run_key=None, run_token="feed5678feed5678")
    bare = tmp_path / "bare"
    bare.mkdir()
    assert not (bare / "tables").exists()
    other = _run_with_table(tmp_path, "other", side)
    with pytest.raises(HC0.HC0Error, match="HC0 table of another run"):
        HC0.load(str(bare), KEY, table_dir=str(other / "tables"))
    with pytest.raises(HC0.HC0Error, match="run has no identity: an HC0 table cannot be keyed"):
        HC0.load(str(bare), None, table_dir=str(other / "tables"))


def test_k1e_a_retro_table_on_a_run_without_identity_raises(tmp_path):
    """The refusal is for in-run tables only; a retro-built sidecar (stamped 'L1:k') read on a run that has no
    identity is an error, also in the run's own tables/."""
    run = _run_with_table(tmp_path, "run", _side(builder="retro", run_key="L1:k"))
    with pytest.raises(HC0.HC0Error, match=r"run has no identity"):
        HC0.load(str(run), None)
    with pytest.raises(HC0.HC0Error, match=r"run has no identity"):
        HC0.load(None, None, table_dir=str(run / "tables"))
