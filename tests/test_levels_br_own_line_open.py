"""Bromine opens for ONE row on the ion's own measured 81Br line on the urea (uronium) and EasyIC (easyic) runs, in
the frame of the chlorine own-line opening (levels.split.own_line_open; tests/test_levels_own_line_open.py).

The rule (Orbitrap-class runs; level option ``br_own_line_open``, default on, acting inside own_line_open and
row_open): the committed neutral is not plausible only because it carries Br (and maybe Cl) over the budget of its
space; the run is in the own-line scope (split.own_line_in_scope: the urea profile on uronium, the EasyIC profile on
easyic) and its context declares Br's level-only isotope-gated family (contexts.LEVEL_OWN_LINE_FAMILIES:
organobromine, Br <= 2 -- never a pass-3 family, the grid and every pass stay closed); the HC0 table gave nothing for
a batch-level reason; the ion's own lines do not contradict it. Br and Cl are tested TOGETHER: 81Br and 37Cl are 0.9
mDa apart, one peak on an Orbitrap, so the ion's M+2, M+4 and M+6 lines are the merged lines levels.lines builds from
the full formula, each judged in band against its MERGED predicted height (pass A: lines.halo_joint, the in-memory
pass-B column committed_halo_lines), not each label alone. M+2 must be in band; M+4 (>= 2 halogen atoms) and M+6 (>=
3) are the count lines, read by the chlorine count rule: testable and out of band keeps the row closed, the count is
read up to the unbroken run in band and the next line, not testable, is noted. A pair committed on a non-mono line is
closed by the anchor-shift guard chlorine has (split.anchor_shift_closed), with its reason. No
level is lowered; F stays closed. Option off = chlorine only. Synthetic formulas on the uronium profile; offline."""
from types import SimpleNamespace

import pytest

from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import hc0 as HC0
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from tests.test_levels_own_line_open import CL1, CL2, _assert_closed, _Ctx, _easy, _level, _one, _prepared, _split_ns

BR1 = dict(neutral_formula="C8H9BrO2", adduct="[M+H]+", committed_matched="C,Br",
           committed_matched_lines="13C|81Br", committed_tested_lines="13C|81Br",
           committed_halo_lines="M+2:81Br:0.9728:3:3:in")
BR2 = dict(neutral_formula="C8H8Br2O2", adduct="[M+H]+", committed_matched="C,Br",
           committed_matched_lines="13C|81Br|2x81Br", committed_tested_lines="13C|81Br|2x81Br",
           committed_halo_lines="M+2:81Br:1.946:3:3:in|M+4:2x81Br:0.9463:3:3:in")
BR2CL2 = dict(neutral_formula="C8H6Br2Cl2O2", adduct="[M+H]+", committed_matched="C,Br,Cl",
              committed_matched_lines="13C|81Br|37Cl+81Br|37Cl+2x81Br",
              committed_tested_lines="13C|81Br|37Cl+81Br|37Cl+2x81Br",
              committed_halo_lines="M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:3:3:in|M+6:37Cl+2x81Br:0.8047:3:3:in")
OFF = {"br_own_line_open": "off"}


# --------------------------------------------------------------------------- the declaration; the grid stays closed
def test_the_grid_keeps_bromine_closed_and_the_route_is_level_only():
    for name in ("uronium", "easyic"):
        prof = X.get_context(name)
        assert prof.max_Br == 0 and prof.max_Cl == 0 and prof.max_F == 0
        assert "organobromine" not in prof.pass3_families            # no pass ever enumerates it
        assert X.level_own_line_families(prof) == ("organobromine",)
        assert SP.Space("Ur", name, [], ()).space_reason("C8H9BrO2") == f"Br1 over the {name} element budget (Br<=0)"
    fam = X.CONTAMINANT_FAMILIES["organobromine"]
    assert fam["add"] == {"Br": (1, 2)} and fam["level_only"] is True and X.family_iso_gate("organobromine") == "Br"


def test_no_other_context_declares_a_level_only_route():
    for name, prof in X.CONTEXTS.items():
        if prof.label not in ("uronium", "easyic"):
            assert X.level_own_line_families(prof) == (), name


def test_the_option_defaults_on_and_takes_exactly_on_or_off():
    assert NM.LEVEL_OPTIONS_DEFAULT["br_own_line_open"] == "on"
    assert NM.LEVEL_OPTION_VALUES["br_own_line_open"] == ("on", "off") and "br_own_line_open" in NM.ON_OFF_OPTIONS
    assert NM.options({"br_own_line_open": " OFF "})["br_own_line_open"] == "off"
    for bad in ("0", "no", "false", ""):
        with pytest.raises(ValueError, match=r"level option br_own_line_open=.* refused: it takes on or off"):
            NM.options({"br_own_line_open": bad})


def test_the_cli_refuses_a_bad_value_before_the_run():
    from peaky import cli
    with pytest.raises(SystemExit, match=r"\[level-options\] level option br_own_line_open='maybe' refused"):
        cli._level_options_arg(SimpleNamespace(level_options="br_own_line_open=maybe"))


# --------------------------------------------------------------------------- Br1, Br2, Br2Cl2 open
def test_a_br1_neutral_opens_on_its_own_81br_line():
    r = _one(BR1)
    assert r.split_pinned and r.evidence_level == "4a"
    assert r.element_opened == "Br1 via own line"
    assert r.split_how == "only decomposition [element opened by its own line: Br1 (own 81Br line in band: M+2)]"


def test_a_br2_neutral_opens_with_its_count_checked_on_m4():
    r = _one(BR2)
    assert r.split_pinned and r.element_opened == "Br2 via own line"
    assert r.split_how == "only decomposition [element opened by its own line: Br2 (own 81Br lines in band: M+2, M+4)]"


def test_a_br2cl2_ion_opens_on_its_merged_lines():
    r = _one(BR2CL2)
    assert r.split_pinned and r.evidence_level == "4a"
    assert r.element_opened == "Br2Cl2 via own line"
    assert r.split_how == ("only decomposition [element opened by its own line: Br2Cl2 (own 81Br + 37Cl merged lines "
                           "in band: M+2, M+4, M+6)]")
    pinned, _how, _p, _l, gi = _split_ns(BR2CL2)
    assert pinned and gi["opened"].els == (("Br", 2), ("Cl", 2)) and gi["opened"].route == "Br:own line;Cl:own line"


def test_the_easyic_profile_opens_too():
    """The EasyIC profile on its easyic context opens as the urea profile on uronium; a profile on the other's
    context is outside the own-line scope: no opening and no note."""
    assert _one(BR1, ctx=_easy()).element_opened == "Br1 via own line"
    for ctx in (_Ctx(context="easyic"), _easy(context="uronium")):
        r = _one(BR1, ctx=ctx)
        _assert_closed(r)
        assert "[own line" not in r.split_how


# --------------------------------------------------------------------------- the count check
def test_count_an_untestable_m4_writes_count_not_verified():
    r = _one(dict(BR2, committed_halo_lines="M+2:81Br:1.946:3:3:in|M+4:2x81Br:0.9463:1:1:untestable"))
    assert r.split_pinned and r.element_opened == "Br2 via own line; Br count not verified (M+4 not testable)"
    assert r.split_how.endswith("(own 81Br line in band: M+2); Br count not verified (M+4 not testable)]")


def test_count_an_untestable_m6_of_a_br2cl2_ion_writes_count_not_verified():
    halo = "M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:3:3:in|M+6:37Cl+2x81Br:0.8047:0:0:untestable"
    r = _one(dict(BR2CL2, committed_halo_lines=halo))
    assert r.split_pinned and r.element_opened == ("Br2Cl2 via own line; Br2Cl2 count verified to 2 halogen atoms only "
                                                  "(M+4 seen, M+6 not testable)")


def test_count_a_missing_count_line_is_not_verified_either():
    r = _one(dict(BR2CL2, committed_halo_lines="M+2:81Br:2.586:3:3:in"))
    assert r.element_opened == "Br2Cl2 via own line; Br/Cl count not verified (M+4 not testable)"


def test_count_a_gap_in_the_run_reads_the_count_to_its_first_untestable_line():
    """The chlorine count rule: the count is read up to the unbroken run in band; an M+6 in band above an untestable
    M+4 does not verify the count. A testable M+6 out of band closes the row even with M+4 untestable."""
    halo = "M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:0:0:untestable|M+6:37Cl+2x81Br:0.8047:3:3:in"
    r = _one(dict(BR2CL2, committed_halo_lines=halo))
    assert r.element_opened == "Br2Cl2 via own line; Br/Cl count not verified (M+4 not testable)"
    assert "(own 81Br + 37Cl merged lines in band: M+2, M+6)" in r.split_how
    halo = "M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:0:0:untestable|M+6:37Cl+2x81Br:0.3:0:3:out"
    r = _one(dict(BR2CL2, committed_halo_lines=halo))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br2Cl2: own M+6 line testable but not in band (37Cl+2x81Br 0.3x, in band "
                                "in 0/3 files)]")


def test_count_a_br1cl1_ion_checks_m4_only():
    row = dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
               committed_halo_lines="M+2:81Br:1.293:3:3:in|M+4:37Cl+81Br:0.3112:3:3:in")
    r = _one(row)
    assert r.element_opened == "Br1Cl1 via own line"
    assert "(own 81Br + 37Cl merged lines in band: M+2, M+4)" in r.split_how


# --------------------------------------------------------------------------- wrong heights / labels stay closed
def test_wrong_height_an_out_of_band_m2_keeps_a_br1_row_closed():
    r = _one(dict(BR1, committed_halo_lines="M+2:81Br:0.9728:1:3:out"))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br1: own M+2 line not in band (81Br 0.973x, in band in 1/3 files)]")


def test_wrong_height_an_untestable_m2_keeps_the_row_closed():
    r = _one(dict(BR1, committed_halo_lines="M+2:81Br:0.9728:1:1:untestable"))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br1: own M+2 line not in band (81Br 0.973x, not testable)]")


def test_wrong_height_a_testable_m4_out_of_band_keeps_a_br2cl2_row_closed():
    halo = "M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:0:3:out|M+6:37Cl+2x81Br:0.8047:3:3:in"
    r = _one(dict(BR2CL2, committed_halo_lines=halo))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br2Cl2: own M+4 line testable but not in band (37Cl+81Br 2.29x, in band "
                                "in 0/3 files)]")


def test_wrong_height_a_testable_m6_out_of_band_keeps_the_row_closed():
    halo = "M+2:81Br:2.586:3:3:in|M+4:37Cl+81Br:2.294:3:3:in|M+6:37Cl+2x81Br:0.8047:1:4:out"
    _assert_closed(_one(dict(BR2CL2, committed_halo_lines=halo)))


def test_not_each_label_alone_matched_labels_without_the_merged_test_open_nothing():
    """The vote's own matched labels (each label against its main component's height) do not open a Br row: only the
    merged-height test (committed_halo_lines) does."""
    r = _one({k: v for k, v in BR2CL2.items() if k != "committed_halo_lines"})
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br2Cl2: own M+2 line not in band (no line record)]")


def test_halo_joint_judges_the_merged_height_not_the_main_component():
    """Pass A (lines.halo_joint): the Br2Cl2 ion's M+4 line is 37Cl+81Br (1.245x) merged with 2x81Br and 2x37Cl
    (2.294x in all). An observed M+4 at 0.8x the anchor is in the vote's band (its lower edge reads the main
    component alone: 0.5 x 1.245) but out of the merged band (0.5 x 2.294): halo_joint marks it out; at 2.0x it is in."""
    n, a = BR2CL2["neutral_formula"], BR2CL2["adduct"]
    cnt = SP.ion_counts_of(n, a)
    mz = C.ion_mz(n, a)
    lines = LN.cand_lines(cnt, mz / 120000.0, 0.0, 0.98)
    m4 = next(L for L in lines if L["nominal"] == 4 and LN.is_halo_label(L["label"]))
    assert m4["label"] == "37Cl+81Br" and m4["ratio"] > 1.7 * m4["ratio_main"]
    obs = [dict(sid=f"f{i}", mz=mz, h=1e5, pid=0) for i in range(3)]
    ctx = SimpleNamespace(gates={o["sid"]: 1.0 for o in obs}, files={o["sid"]: SimpleNamespace(role=["M0", "iso_child"])
                                                                    for o in obs})

    def recs(h4):
        out = []
        for L in lines:
            if not L["testable"]:
                continue
            hobs = h4 if L is m4 else 1e5 * L["ratio"]
            out.append(dict(L=L, per=[("free", hobs, 1e5 * L["ratio"], True, True, 1) for _o in obs]))
        return out

    low = 0.8e5
    assert LN.BAND[0] * 1e5 * m4["ratio_main"] <= low < LN.BAND[0] * 1e5 * m4["ratio"]
    got = {e["nominal"]: e for e in LN.parse_halo_joint(LN.halo_joint(ctx, dict(lines=lines, recs=recs(low)), obs, 2))}
    assert set(got) == {2, 4, 6} and got[4]["verdict"] == LN.HALO_OUT and got[4]["n_ok"] == 0 and got[4]["n_test"] == 3
    assert got[2]["verdict"] == got[6]["verdict"] == LN.HALO_IN and got[2]["label"] == "81Br"
    got = {e["nominal"]: e for e in LN.parse_halo_joint(LN.halo_joint(ctx, dict(lines=lines, recs=recs(2.0e5)), obs, 2))}
    assert got[4]["verdict"] == LN.HALO_IN
    got = {e["nominal"]: e for e in LN.parse_halo_joint(LN.halo_joint(ctx, dict(lines=lines, recs=recs(2.0e5)), obs, 4))}
    assert got[4]["verdict"] == LN.HALO_UNTESTABLE                     # 3 files < nmin 4


def test_halo_joint_lists_only_the_pure_halogen_lines():
    for n, want in (("C8H9BrO2", {2: "81Br"}), ("C8H8Br2O2", {2: "81Br", 4: "2x81Br"}),
                    ("C8H6Br2Cl2O2", {2: "81Br", 4: "37Cl+81Br", 6: "37Cl+2x81Br"})):
        cnt = SP.ion_counts_of(n, "[M+H]+")
        lines = LN.cand_lines(cnt, C.ion_mz(n, "[M+H]+") / 120000.0, 0.0, 0.98)
        got = LN.parse_halo_joint(LN.halo_joint(SimpleNamespace(gates={}, files={}), dict(lines=lines, recs=[]), [], 2))
        assert {e["nominal"]: e["label"] for e in got} == want, n
        assert all(e["verdict"] == LN.HALO_UNTESTABLE for e in got)
    assert LN.is_halo_label("37Cl+2x81Br") and not LN.is_halo_label("13C+81Br") and not LN.is_halo_label("18O+81Br")


def test_halo_joint_is_wanted_on_the_declared_orbitrap_contexts_only():
    br = dict(counts={"C": 8, "H": 10, "Br": 1, "O": 2}, neutral="C8H9BrO2")
    ur = SimpleNamespace(space=SP.Space("Ur", "uronium", [], ()), tof_axis=None)
    assert LN.halo_joint_wanted(ur, br)
    assert not LN.halo_joint_wanted(SimpleNamespace(space=ur.space, tof_axis=object()), br)      # TOF
    assert not LN.halo_joint_wanted(ur, dict(counts={"C": 8, "H": 10, "Cl": 1, "O": 2}))      # no Br
    amb = SimpleNamespace(space=SP.Space("Ur", "ambient-air", [], ()), tof_axis=None)
    assert not LN.halo_joint_wanted(amb, br)                                                   # no declared route


def test_pass_b_keeps_the_merged_line_facts_in_memory_only():
    assert "committed_halo_lines" in CP.PASS_B_INTERNAL and "committed_halo_lines" not in CP.PASS_B_COLUMNS


# --------------------------------------------------------------------------- the frame of the chlorine opening
def test_f_stays_closed_beside_br():
    row = dict(neutral_formula="C8H8BrFO2", adduct="[M+H]+", committed_matched="C,Br",
               committed_halo_lines="M+2:81Br:0.9728:3:3:in")
    r = _one(row)
    _assert_closed(r)
    assert r.split_how.endswith("[own line: F: no own-line route (chlorine and bromine only)]")


def test_a_br3_count_is_over_the_family_ceiling():
    row = dict(neutral_formula="C8H5Br3O2", adduct="[M+H]+", committed_matched="C,Br",
               committed_halo_lines="M+2:81Br:2.9:3:3:in|M+4:2x81Br:2.8:3:3:in|M+6:3x81Br:0.9:3:3:in")
    r = _one(row)
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br3 over the gated family's ceiling (Br<=2)]")


def test_a_br_cl_ion_needs_the_cl_route_too():
    import dataclasses
    prof = X.get_context("uronium")
    plain = dataclasses.replace(prof, pass3_families=tuple(f for f in prof.pass3_families if f != "organochlorine"))
    r = _one(BR2CL2, ctx=_Ctx(context=plain))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Cl: no own-line route (bromine only)]")
    assert _one(BR2, ctx=_Ctx(context=plain)).element_opened == "Br2 via own line"


def test_a_contradicted_reading_opens_nothing():
    r = _one(dict(BR1, committed_contradicted=True, committed_reasons="81Br line 0.2x its prediction"))
    assert r.evidence_level == "5b" and r.element_opened == ""


def test_a_row_level_hc0_refusal_keeps_a_br_row_closed(monkeypatch):
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, "HC0 null hit for Br"))
    S = _prepared([BR2CL2])
    S.hc0 = object()
    r = _level(S).iloc[0]
    _assert_closed(r)
    assert r.split_how.endswith("[own line: the HC0 table refused this row (HC0 null hit for Br)]")


def test_a_batch_level_refusal_falls_back_to_the_own_lines(monkeypatch):
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, "HC0 table refused (g6): nothing opens"))
    S = _prepared([BR2CL2])
    S.hc0 = object()
    assert _level(S).iloc[0].element_opened == "Br2Cl2 via own line"


def test_an_hc0_opening_is_kept(monkeypatch):
    op = HC0.Opened(els=(("Br", 2), ("Cl", 2)), min_c=8, text="element opened by its own pattern: Br2Cl2 (test)",
                    set_text="Br2Cl2", route="Br:SP2;Cl:SP2", via_text="Br2Cl2 via SP2")
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (op, ""))
    S = _prepared([BR2CL2])
    S.hc0 = object()
    assert _level(S).iloc[0].element_opened == "Br2Cl2 via SP2"


@pytest.mark.parametrize("opts", [{"own_line_open": "off"}, {"row_open": "off"}])
def test_the_own_line_switches_turn_the_br_opening_off_too(opts):
    for row in (BR1, BR2CL2):
        r = _one(row, opts=opts)
        _assert_closed(r)
        assert "[own line:" not in r.split_how


# --------------------------------------------------------------------------- off == base; TOF unchanged
ROWS = [BR1, BR2, BR2CL2, CL1, CL2,
        dict(BR1, neutral_formula="C9H11BrO2", committed_halo_lines="M+2:81Br:0.97:0:3:out"),
        dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
             committed_matched_lines="13C|37Cl|81Br"),
        dict(neutral_formula="C8H8BrFO2", adduct="[M+H]+", committed_matched="C,Br"),
        dict(neutral_formula="C8H10O2", adduct="[M+H]+", committed_matched="C", committed_matched_lines="13C")]


def test_off_is_the_chlorine_only_rule_on_every_column(monkeypatch):
    """br_own_line_open=off gives the record the chlorine-only rule gives: the same frame with the level-only
    declaration removed (no Br route anywhere), on every column."""
    off = _level(_prepared(ROWS, opts=OFF))
    on = _level(_prepared(ROWS)).set_index("neutral_formula")
    monkeypatch.setattr(X, "LEVEL_OWN_LINE_FAMILIES", {})
    base = _level(_prepared(ROWS))
    assert list(off.columns) == list(base.columns)
    for col in base.columns:
        assert off[col].astype(str).tolist() == base[col].astype(str).tolist(), col
    assert on.loc["C8H9BrO2", "element_opened"] == "Br1 via own line"           # the declaration is what opens
    assert base.set_index("neutral_formula").loc["C8H9BrO2", "element_opened"] == ""


def test_off_a_br_cl_row_keeps_the_chlorine_only_note():
    r = _one(dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                  committed_matched_lines="13C|37Cl|81Br"), opts=OFF)
    assert r.split_how.endswith("[own line: Br: no own-line route (chlorine only)]")
    r = _one(BR1, opts=OFF)                       # a Br-only row: the chlorine rule says nothing
    _assert_closed(r)
    assert "[own line:" not in r.split_how


def test_tof_unchanged():
    """A TOF run opens nothing and writes no note, option on or off, on every column."""
    on = _level(_prepared(ROWS, ctx=_Ctx(tof=True)))
    off = _level(_prepared(ROWS, ctx=_Ctx(tof=True), opts=OFF))
    for col in on.columns:
        assert on[col].astype(str).tolist() == off[col].astype(str).tolist(), col
    assert (on["element_opened"] == "").all() and not on["split_how"].str.contains(r"\[own line:").any()
    for row in (BR1, BR2CL2):
        pinned, how, _p, _l, gi = _split_ns(row, tof=True)
        assert not pinned and gi.get("opened") is None and "own_line_closed" not in gi


# --------------------------------------------------------------------------- pass A + B end to end
def test_end_to_end_pass_a_writes_the_merged_line_facts_and_pass_b_keeps_them():
    """A synthetic uronium source (three files) holding a Br2Cl2 ion and its merged lines at their predicted heights:
    q1_pass writes the merged-line facts (every line in band), pass B carries them in committed_halo_lines; with the
    M+4 peak at 0.4x its merged height (still in the vote's band, which reads the main component from below) the
    vote matches the 37Cl+81Br label but the merged test reads M+4 out, and the row stays closed."""
    import pandas as pd
    from peaky.assignment.levels import context as CX
    from tests.test_levels_lines import ORBI, SIDS, _edges, _t

    n, a = BR2CL2["neutral_formula"], BR2CL2["adduct"]
    m0 = C.ion_mz(n, a)

    def source(m4_x):
        rows = [("p1", m0, 1e6, "M0", None, n, a, None)]
        for L in LN.cand_lines(SP.ion_counts_of(n, a), 0.001, 0.0, 0.98):
            if L["testable"] and 1e6 * L["ratio"] >= L["det_x"] * 100.0:
                x = m4_x if L["nominal"] == 4 and LN.is_halo_label(L["label"]) else 1.0
                rows.append((f"k{L['label']}", m0 + L["d"], x * 1e6 * L["ratio"], "iso_child", "p1", None, None,
                             L["label"]))
        pf = {s: _t(rows + _edges(50.0, 500.0)) for s in SIDS}
        summary = dict(reagent="Ur", context="uronium", reflists_active=[], resolution=ORBI,
                       per_file=[dict(sample_id=s, height_gate_cps=100.0) for s in pf])
        ctx = CX.build_run_context(summary, pf, {s: dict(fams=(), fit=(0.0, 0.3)) for s in pf})
        ctx.sig_fit = None
        ctx.c13_band = LN.c13_band([0.0] * 20)
        CX.prepare_indexes(ctx, pf)
        facts = pd.DataFrame([dict(neutral_formula=n, adduct=a, mz=m0, ion="", ppm=0.0, ion_only=False, lead=False)])
        pairs = CP.pairs_from_files(pf, facts)
        q1 = CP.q1_pass(ctx, pairs, 3)
        rows_b, _comps = CP.pass_b(ctx, facts, pairs, q1)
        return q1[(n, a)]["cands"][0], rows_b.iloc[0]

    com, row = source(1.0)
    got = {e["nominal"]: e for e in LN.parse_halo_joint(row["committed_halo_lines"])}
    assert row["committed_halo_lines"] == com["halo_joint"]
    assert {k: (e["label"], e["verdict"]) for k, e in got.items()} == {
        2: ("81Br", LN.HALO_IN), 4: ("37Cl+81Br", LN.HALO_IN), 6: ("37Cl+2x81Br", LN.HALO_IN)}
    assert all(e["n_test"] == 3 and e["n_ok"] == 3 for e in got.values())
    r = _one(dict(BR2CL2, committed_halo_lines=row["committed_halo_lines"]))
    assert r.element_opened == "Br2Cl2 via own line"

    com, row = source(0.4)
    got = {e["nominal"]: e for e in LN.parse_halo_joint(row["committed_halo_lines"])}
    assert "37Cl+81Br" in row["committed_matched_lines"].split("|")       # the vote: the label alone is in band
    assert got[4]["verdict"] == LN.HALO_OUT and got[2]["verdict"] == LN.HALO_IN
    r = _one(dict(BR2CL2, committed_halo_lines=row["committed_halo_lines"]))
    _assert_closed(r)
    assert "own M+4 line testable but not in band (37Cl+81Br" in r.split_how


def test_end_to_end_a_tof_or_cl_only_source_writes_no_merged_line_facts():
    cl = dict(counts=SP.ion_counts_of("C9H10Cl2O", "[M+H]+"), neutral="C9H10Cl2O")
    ur = SimpleNamespace(space=SP.Space("Ur", "uronium", [], ()), tof_axis=None)
    assert not LN.halo_joint_wanted(ur, cl)


def _pool(n, a, *, shift=0.0):
    """A synthetic uronium source (three files) holding the ion of ``n`` ``a`` with every testable line at its
    predicted height, the pair's M0 peak (and its committed m/z) ``shift`` Da from the mono ion: (pass A's committed
    candidate, pass B's row)."""
    import pandas as pd
    from peaky.assignment.levels import context as CX
    from tests.test_levels_lines import ORBI, SIDS, _edges, _t

    m0 = C.ion_mz(n, a)
    lines = LN.cand_lines(SP.ion_counts_of(n, a), 0.001, 0.0, 0.98)
    if shift:
        anchor = min(lines, key=lambda L: abs(L["d"] - shift))
        top = 1e6
        rows = [("p1", m0 + anchor["d"], top, "M0", None, n, a, None),
                ("kmono", m0, top / anchor["ratio"], "iso_child", "p1", None, None, "mono")]
        rows += [(f"k{L['label']}", m0 + L["d"], top * L["ratio"] / anchor["ratio"], "iso_child", "p1", None, None,
                  L["label"]) for L in lines if L is not anchor and L["testable"]]
        mz = m0 + anchor["d"]
    else:
        rows = [("p1", m0, 1e6, "M0", None, n, a, None)]
        rows += [(f"k{L['label']}", m0 + L["d"], 1e6 * L["ratio"], "iso_child", "p1", None, None, L["label"])
                 for L in lines if L["testable"] and 1e6 * L["ratio"] >= L["det_x"] * 100.0]
        mz = m0
    pf = {s: _t(rows + _edges(50.0, 500.0)) for s in SIDS}
    summary = dict(reagent="Ur", context="uronium", reflists_active=[], resolution=ORBI,
                   per_file=[dict(sample_id=s, height_gate_cps=100.0) for s in pf])
    ctx = CX.build_run_context(summary, pf, {s: dict(fams=(), fit=(0.0, 0.3)) for s in pf})
    ctx.sig_fit = None
    ctx.c13_band = LN.c13_band([0.0] * 20)
    CX.prepare_indexes(ctx, pf)
    facts = pd.DataFrame([dict(neutral_formula=n, adduct=a, mz=mz, ion="", ppm=0.0, ion_only=False, lead=False)])
    pairs = CP.pairs_from_files(pf, facts)
    q1 = CP.q1_pass(ctx, pairs, 3)
    rows_b, _comps = CP.pass_b(ctx, facts, pairs, q1)
    return q1[(n, a)]["cands"][0], rows_b.iloc[0]


# --------------------------------------------------------------------------- a pair committed on a non-mono line
SHIFT_NOTE = "committed peak is not the mono line (+2.00 Da from it; its own lines are read off the shifted anchor)"


def _shifted_mz(n, a, shift=2.0):
    """The m/z of the ion's line nearest m0 + ``shift`` (its 79Br81Br / 81Br line for shift 2)."""
    lines = LN.cand_lines(SP.ion_counts_of(n, a), 0.001, 0.0, 0.98)
    return C.ion_mz(n, a) + min(lines, key=lambda L: abs(L["d"] - shift))["d"]


def test_a_pair_committed_on_a_non_mono_line_is_closed_by_the_shared_anchor_guard():
    """A Br2 ion whose committed peak is its 79Br81Br line (+2 Da, the tallest): the lines cand_lines gives are read
    from that anchor, so its true M+4 reads as 'M+2' and its M0 never. Pass A still writes its merged-line facts (they
    are read off the shifted anchor), and the row stays closed by the guard chlorine has (split.anchor_shift_closed)
    with the shared reason, not with an M+2 note; the same ion committed on its mono line opens."""
    n, a = BR2["neutral_formula"], BR2["adduct"]
    _com, row = _pool(n, a)
    assert _one(dict(BR2, committed_halo_lines=row["committed_halo_lines"])).element_opened.startswith("Br2 via own")
    _com, row = _pool(n, a, shift=2.0)
    r = _one(dict(BR2, committed_halo_lines=row["committed_halo_lines"], mz=_shifted_mz(n, a)))
    _assert_closed(r)
    assert r.split_how.endswith(f"[own line: {SHIFT_NOTE}]") and "M+2 line" not in r.split_how


@pytest.mark.parametrize("row", [BR1, BR2, BR2CL2], ids=["Br1", "Br2", "Br2Cl2"])
def test_every_bromine_row_committed_off_its_mono_line_gets_the_shared_reason(row):
    """Every merged line recorded in band, the committed m/z +2 Da off the mono ion: closed with the shared reason (the
    same note as chlorine's); on the mono line the same row opens."""
    mz = C.ion_mz(row["neutral_formula"], row["adduct"]) + 1.997
    r = _one(dict(row, mz=mz))
    _assert_closed(r)
    assert r.split_how.endswith(f"[own line: {SHIFT_NOTE}]")
    assert SPL.anchor_shift_closed(mz, row["neutral_formula"], row["adduct"]) == SHIFT_NOTE
    assert _one(row).element_opened.startswith("Br")


def test_the_shared_anchor_guard_sits_after_the_hc0_row_class_and_before_the_contradiction_check(monkeypatch):
    """The guard's place, as for chlorine: a contradicted bromine row committed off its mono line gets the shift
    reason (the guard comes first); a row the HC0 table refused on its own evidence keeps that refusal's note (the
    HC0 row-class check comes first)."""
    mz = C.ion_mz(BR1["neutral_formula"], BR1["adduct"]) + 1.997
    r = _one(dict(BR1, mz=mz, committed_contradicted=True, committed_reasons="81Br line 0.2x its prediction"))
    assert r.element_opened == "" and r.split_how.endswith(f"[own line: {SHIFT_NOTE}]")
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, "HC0 null hit for Br"))
    S = _prepared([dict(BR2CL2, mz=C.ion_mz(BR2CL2["neutral_formula"], BR2CL2["adduct"]) + 1.997)])
    S.hc0 = object()
    r = _level(S).iloc[0]
    _assert_closed(r)
    assert r.split_how.endswith("[own line: the HC0 table refused this row (HC0 null hit for Br)]")


def test_halo_joint_wanted_does_not_read_the_anchor_shift():
    """Pass A has no guard of its own: the shifted anchor is judged once, by the shared guard at the decision."""
    br = dict(counts={"C": 8, "H": 10, "Br": 1, "O": 2}, neutral="C8H9BrO2")
    ur = SimpleNamespace(space=SP.Space("Ur", "uronium", [], ()), tof_axis=None)
    assert LN.halo_joint_wanted(ur, br) and LN.halo_joint_wanted(ur, dict(br, anchor_shift=1.998))


# --------------------------------------------------------------------------- bromine opens where chlorine opens
def _spaces():
    """(space, in scope?) over the shipped profiles: the own-line scope (the urea profile on uronium, the EasyIC
    profile on easyic, urea + NH4 on uronium) and every run outside it (a profile on another's context, NH4 alone,
    nitrate, 15N nitrate, bromide, iodide)."""
    from peaky.chem import profiles as PR
    inside = [SP.Space("Ur", "uronium", [], ()), SP.Space("EasyIC", "easyic", [], ()),
              SP.Space("Ur+NH4_14N", "uronium", [], ())]
    outside = [SP.Space("Ur", "easyic", [], ()), SP.Space("EasyIC", "uronium", [], ()),
               SP.Space("NH4_14N", "uronium", [], ()), SP.Space("EasyIC+Ur", PR.resolve("EasyIC+Ur").context, [], ())]
    for name in ("NO3", "NO3_15N", "Br", "I"):
        outside.append(SP.Space(name, PR.resolve(name).context, [], ()))
    outside += [SP.Space("NO3", "uronium", [], ()), SP.Space("Br", "uronium", [], ()), SP.Space("Br", "easyic", [], ())]
    return [(sp, True) for sp in inside] + [(sp, False) for sp in outside]


def test_bromine_has_a_route_on_exactly_the_spaces_where_chlorine_has_one():
    for sp, inside in _spaces():
        tag = (sp.prof.name, sp.ctx.label)
        assert SPL.own_line_in_scope(sp) == inside, tag
        assert SPL.own_line_elements(sp, br=True) == ({"Cl": 3, "Br": 2} if inside else {}), tag
        assert SPL.own_line_elements(sp, br=False) == ({"Cl": 3} if inside else {}), tag
        assert ("Br" in SPL.own_line_elements(sp, br=True)) == ("Cl" in SPL.own_line_elements(sp)), tag


def test_pass_a_writes_merged_line_facts_on_exactly_the_scope():
    br = dict(counts={"C": 8, "H": 10, "Br": 1, "O": 2}, neutral="C8H9BrO2", anchor_shift=0.0)
    for sp, inside in _spaces():
        assert LN.halo_joint_wanted(SimpleNamespace(space=sp, tof_axis=None), br) == inside, (sp.prof.name,
                                                                                              sp.ctx.label)


@pytest.mark.parametrize("reagent,context", [("Ur", "easyic"), ("EasyIC", "uronium"), ("NH4_14N", "uronium"),
                                             ("NO3", "uronium"), ("Br", "uronium"), ("Br", "easyic")])
def test_a_bromine_row_outside_the_scope_opens_nothing_and_writes_no_note(reagent, context):
    """A run outside the own-line scope (a nitrate or bromide reagent profile, NH4 alone, a profile on another
    profile's context): a Br1 / Br2Cl2 row with every merged line in band neither opens nor gets a note."""
    for row in (BR1, BR2CL2):
        r = _one(row, ctx=_Ctx(context=context, reagent=reagent))
        _assert_closed(r)
        assert "[own line" not in r.split_how, (reagent, context, row["neutral_formula"])


def test_a_bromine_row_on_a_negative_nitrate_or_bromide_run_opens_nothing():
    """The negative sources (nitrate, bromide reagent) declare no Br own-line route and are out of scope: a Br1 row
    with its merged M+2 line in band neither opens nor gets a note."""
    from peaky.chem import profiles as PR
    from tests import test_levels_decide as TD
    for name in ("NO3", "Br"):
        S = TD._prepared([dict(BR1, adduct="[M-H]-")])
        S.ctx.space = SP.Space(name, PR.resolve(name).context, [], ())
        r = TD._level(S).iloc[0]
        assert r.element_opened == "" and "[own line" not in r.split_how, name


def test_composed_urea_profile_on_uronium_opens_bromine_too():
    r = _one(BR1, ctx=_Ctx(reagent="Ur+NH4_14N"))
    assert r.element_opened == "Br1 via own line"


# --------------------------------------------------------------------------- attribution: Br sets are this option's
def test_own_line_option_attributes_an_opened_set():
    assert SPL.own_line_option((("Br", 1),)) == "br_own_line_open"
    assert SPL.own_line_option((("Br", 2), ("Cl", 2))) == "br_own_line_open"
    assert SPL.own_line_option((("Cl", 2),)) == "own_line_open"
    assert SPL.own_line_option(["Cl"]) == "own_line_open" and SPL.own_line_option(["Br", "Cl"]) == "br_own_line_open"


def test_every_row_the_option_moves_carries_br_and_every_cl_only_opening_is_the_base_option_s():
    """Over a mixed row set, br_own_line_open on vs off: a row whose record moves has Br in its opened set (on), and
    every Cl-only opening is the same row, text and level with the option off (the base option opens it)."""
    on = _level(_prepared(ROWS)).set_index("neutral_formula")
    off = _level(_prepared(ROWS, opts=OFF)).set_index("neutral_formula")
    moved = [n for n in on.index if str(on.loc[n, "element_opened"]) != str(off.loc[n, "element_opened"])]
    assert moved
    for n in moved:
        els = C.parse_formula(n)
        assert "Br" in els and on.loc[n, "element_opened"].startswith("Br"), n
        opened = on.loc[n, "element_opened"].split(" via ", 1)[0]
        assert SPL.own_line_option([el for el in ("Br", "Cl") if el in opened]) == "br_own_line_open", n
    for n in on.index:
        if on.loc[n, "element_opened"] and "Br" not in on.loc[n, "element_opened"].split(" via ", 1)[0]:
            assert SPL.own_line_option(["Cl"]) == "own_line_open"
            for c in ("element_opened", "evidence_level", "split_how", "split_pinned"):
                assert str(on.loc[n, c]) == str(off.loc[n, c]), (n, c)
