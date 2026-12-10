"""HC0 batch side (batch/halclusters.py): the model, the three hypothesis states, line verdicts, row clauses, nulls,
targets, SP2 / V4, the associated-line test, the weak-route readings and the reference logic.

Every spectrum here is synthetic: a planted ion's peaks are the local maxima of its own blended fine structure at a
fixed Orbitrap-like width model; nothing is read from outside the repository."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from peaky.batch import halclusters as HC
from peaky.batch import iso_checks as IC
from peaky.chem import chemistry as C

R = {"coef": 4.0e-07, "exponent": 1.5}             # an invented, round width model (FWHM = coef x m^exponent)


def _peaks(counts, floor=2e-3):
    fs = IC.fine_structure(counts)
    d, a = fs["shift"].to_numpy(), fs["rel"].to_numpy()
    mz0 = HC._mono(counts) - HC.ME
    out = []
    for k in range(1, 8):
        sel = np.abs(d - k * 0.9985) < 0.45
        if not sel.any():
            continue
        Ld, La = d[sel], a[sel]
        fw = HC.fwhm(mz0 + k, R)
        sg = fw / 2.35482
        x = np.arange(Ld.min() - 2 * fw, Ld.max() + 2 * fw, fw / 60)
        prof = (La[None, :] * np.exp(-0.5 * ((x[:, None] - Ld[None, :]) / sg) ** 2)).sum(1)
        lm = np.flatnonzero((prof[1:-1] >= prof[:-2]) & (prof[1:-1] > prof[2:])) + 1
        out += [(float(x[j]), float(prof[j])) for j in lm if prof[j] >= floor]
    return mz0, out


def series(ions, n=20, noise=1.0, seed=0, jit=0.0, spectra=None, scale=None):
    """ions: [(formula | counts, S/N of M0, extra [(offset, ratio)])] -> a per-peak frame. `scale`: a per-spectrum
    factor common to every ion (co-varying lines); `jit`: independent relative jitter per ion and spectrum."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in (range(n) if spectra is None else spectra):
        for f, sn0, extra in ions:
            counts = C.parse_formula(f) if isinstance(f, str) else f
            mz0, pk = _peaks(counts)
            h0 = sn0 * noise * (1 + jit * rng.standard_normal()) * (1.0 if scale is None else scale[s])
            rows.append((s, mz0, h0, h0 / noise))
            for dd, r in list(pk) + list(extra):
                if r * h0 / noise >= 3:
                    rows.append((s, mz0 + dd, r * h0, r * h0 / noise))
    return pd.DataFrame(rows, columns=["sample_item_id", "mz", "height", "signal_to_noise"])


def ion_mz(f):
    return HC._mono(C.parse_formula(f)) - HC.ME


def read(f, sn, extra=(), n=20, **kw):
    S = series([(f, sn, extra)], n=n, **kw)
    mz = ion_mz(f)
    P = HC.extract(S, [mz])
    return HC.read_line(P[0], mz, R) if 0 in P else None


# ------------------------------------------------------------------------------------------------ the blended model
@pytest.mark.parametrize("formula, expected", [
    # apexR at k = 2, 4, 6 from the reference implementation of the blended model (same width model)
    ("C4H5ClNOS", (0.31996, 0.01432, 0.00003)),
    ("C11H18Cl2NOS", (0.65374, 0.11229, 0.00458)),
    ("C9H19Cl3O4P", (0.95984, 0.30711, 0.03275)),
    ("C14H24Cl6", (1.91967, 1.53553, 0.65507)),
    ("C5H12Br2Cl2N2O5P", (2.50964, 2.18099, 0.78184)),
])
def test_t1_model_apex_ratios(formula, expected):
    c = C.parse_formula(formula)
    for k, e in zip((2, 4, 6), expected):
        assert HC.blend(c, R, k)["apexR"] == pytest.approx(e, abs=0.005)


def test_t1_band_constants_and_testability_edge():
    assert HC.BAND_C == -4.787
    assert HC.c_bias(100.0) == pytest.approx(-4.787 * 100 ** -1.5)
    assert HC.w_tol(10.0) == pytest.approx(0.12 + 0.15)
    assert HC.c_tol(5e-4) == 1e-4 and HC.c_tol(3e-3) == pytest.approx(3e-4)
    b = {"apexR": 0.5}
    assert not HC._testable(19.8, b, {"med": 0.0})          # 9.9
    assert HC._testable(20.0, b, {"med": 0.0})              # 10.0
    assert HC._testable(10.0, {"apexR": 0.01}, {"med": 1.0})  # measured S/N 10 makes it testable
    assert HC.S_TEST == 10.0 and HC.SN_KEEP == 20.0 and HC.N20_MIN == 5


def test_t1_hypothesis_space_and_inadmissible_excluded():
    # the enumerated sets: none, Cl1-4, Br1-3, Br1-3Cl1-4 with <= 5 halogens (9), Br4Cl1 = 18 halogen parts x 9
    # backbones (the pre-registered writer's construction; the prose count "171" counts 19 halogen parts)
    assert len(HC.HAL) == 18 and len(HC.EXTRAS) == 9 and len(HC.HYPS) == 162
    assert HC.hyp_counts("", "Si12", 150) is None            # Si > C / 2
    assert HC.hyp_counts("Br3", "", 240) is None             # backbone mass < 12
    c = HC.hyp_counts("Cl2", "S1", 282)
    assert c["Cl"] == 2 and c["S"] == 1 and c["N"] == 1


def test_t1_kept_nulls_spacing():
    nl = HC.kept_nulls(300.0, R)
    gap = 2 * HC.fwhm(302.0, R)
    assert 4 <= len(nl) <= 22
    assert all(abs(d) >= gap for d in nl)
    assert all(abs(b - a) >= gap - 1e-12 for a, b in zip(nl, nl[1:]) if (a < 0) == (b < 0))


# ------------------------------------------------------------------------------------------------ the three states
def test_t2_three_states_and_tested_pass_rule():
    r = read("C10H16NO4", 100)                               # CHNO only: no tested pass, untestables pass
    assert r["n_tested_pass"] == 0 and r["n_untestable"] > 0
    assert not any(r[f"req_{x}"] for x in HC.ELEMENTS) and not r["hal_separable"]
    assert HC.verdict([]) == HC.verdict([]) and HC.verdict([])["hal_sets"] == ""


def test_t2_region_rule_refutes_an_untestable_hypothesis():
    f = "C7H6NS"                                              # a thiazole-like [M+H]+ with its 34S line at S/N ~27
    S = series([(f, 600, ())])
    mz = ion_mz(f)
    p = HC.extract(S, [mz])[0]
    pr = HC.predict("", "", int(round(mz)), R)               # 'none' predicts M+2 below detection
    m = HC.measure(p, pr, 0.0, {})
    assert HC.test3(pr, m, p.sn_med, region_rule=True)[0] == "F"
    assert HC.test3(pr, m, p.sn_med, region_rule=False)[0] == "U"
    r = HC.read_line(p, mz, R)
    assert r["req_S"] and r["n_S"] == "1"


def test_t2_verdict_logic_pinning_and_separability():
    v = HC.verdict([("Cl1", "", 0.3), ("", "Si8", 0.5)])     # Cl1 vs Si8: Cl not required
    assert not v["req_Cl"] and not v["hal_separable"] and v["hal_sets"] == "none|Cl1"
    v = HC.verdict([("Br1Cl1", "", float("inf")), ("Br1", "", 0.4)])  # Br1Cl1 untestable beside Br1
    assert v["req_Br"] and v["n_Br"] == "1" and not v["req_Cl"] and not v["hal_separable"]
    v = HC.verdict([("Cl2", "", 0.2), ("Cl2", "S1", 0.4)])
    assert v["req_Cl"] and v["n_Cl"] == "2" and v["hal_separable"] and not v["req_S"]
    v = HC.verdict([("Cl2", "S1", 0.2), ("Cl2", "S2", 0.4)])
    assert v["req_S"] and v["n_S"] == ""                      # required, not pinned


@pytest.mark.parametrize("formula, sn, el, n", [
    ("C11H18Cl2NOS", 200, "Cl", "2"),                         # biocide-like Cl2 [M+H]+
    ("C10H20O6PS2", 300, "S", "2"),                           # organophosphate-like S2
    ("C9H19Cl3O4P", 100, "Cl", "3"),                          # chloroalkyl-phosphate-like Cl3
])
def test_t2_line_verdicts(formula, sn, el, n):
    r = read(formula, sn)
    assert r[f"req_{el}"] and r[f"n_{el}"] == n
    assert r["n_tested_pass"] >= 1 and r["best_score"] <= 1


def test_t2_two_spectra_line_is_not_a_line():
    S = series([("C11H18Cl2NOS", 200, ())], n=2)
    assert HC.extract(S, [ion_mz("C11H18Cl2NOS")]) == {}


def test_t2_own_peak_below_sn20_is_not_counted():
    S = series([("C11H18Cl2NOS", 15, ())], n=30)
    assert HC.extract(S, [ion_mz("C11H18Cl2NOS")]) == {}


# ------------------------------------------------------------------------------------------------ nulls
def test_t4_a_planted_line_at_a_decoy_offset_increments_the_null():
    f = "C11H18Cl2NOS"
    mz = ion_mz(f)
    base = HC.read_line(HC.extract(series([(f, 200, ())]), [mz])[0], mz, R)
    nl = HC.kept_nulls(mz, R)
    d = min(nl, key=lambda x: abs(x - 0.020))
    # a second Cl2 ion whose M0 sits exactly at the decoy offset d (its own cluster, read at the shifted windows)
    _, pk = _peaks(C.parse_formula(f))
    S = series([(f, 200, ())])
    extra = series([(f, 200, ())])
    extra["mz"] = extra["mz"] + d
    extra = extra[(extra["mz"] - (mz + d)).abs() > 1e-3]          # its M+k peaks only; M0 stays single
    r = HC.read_line(HC.extract(pd.concat([S, extra], ignore_index=True), [mz])[0], mz, R)
    assert base["null_req_Cl"] == 0 and r["null_req_Cl"] >= 1
    assert r["n_null"] == len(nl)


# ------------------------------------------------------------------------------------------------ targets
NALED_LIKE = "C5H12Br2Cl2N2O5P"          # naled-like urea cluster
NALED_LIKE_HBR = "C5H11BrCl2N2O5P"       # its -HBr line


@pytest.mark.parametrize("f, sn", [(NALED_LIKE, 20), (NALED_LIKE, 60), (NALED_LIKE, 200), (NALED_LIKE_HBR, 20), (NALED_LIKE_HBR, 60),
                                   (NALED_LIKE_HBR, 200)])
def test_t5_targets(f, sn):
    r = read(f, sn)
    assert r["is_target_b"] and r["sp2"] and r["hal_separable"]
    assert r["best_nbr"] >= 1 and r["best_ncl"] >= 1 and r["best_score"] <= 1


@pytest.mark.parametrize("f, sn", [("C11H18Cl2NOS", 200), ("C9H19Cl3O4P", 100), ("C10H20O6PS2", 300)])
def test_t5_no_target_without_br_and_cl(f, sn):
    assert not read(f, sn)["is_target_b"]


def test_t5_a_child_line_is_no_target():
    t = HC.build_table(series([(NALED_LIKE, 200, ())]), [ion_mz(NALED_LIKE)], resolution=R)
    assert t.lines["is_target_b"].tolist() == [True]
    # a common per-spectrum scale: r(log h) is computed on co-varying heights, not on constant ones (whose log std is
    # 0 or a few ulp, so r would be +-1 or NaN by rounding alone)
    f = "C5H12Br2Cl2N2O5P"                                       # the parent ion above
    t2 = HC.build_table(series([(f, 200, ())], scale=np.linspace(0.8, 1.2, 20)), [ion_mz(f), ion_mz(f) + 1.99774],
                        resolution=R)
    L = t2.lines.sort_values("mz")
    assert L["child_of"].iloc[1].endswith("+2") and not L["is_target_b"].iloc[1]


def test_t5_reagent_lines_are_excluded():
    t = HC.build_table(series([(NALED_LIKE, 200, ())]), [ion_mz(NALED_LIKE)], resolution=R, reagent_mz=[ion_mz(NALED_LIKE) + 1e-4])
    assert not len(t.lines)


# ------------------------------------------------------------------------------------------------ SP2 / V4
def test_t17_sp2_planted_cases():
    assert read(NALED_LIKE, 60)["sp2"]                                 # naled-like: in
    dc = read("C11H18Cl2NOS", 20)                                 # biocide-like Cl2 with p4 ~2.5-3: M+4 untestable, out
    assert dc["p4"] < 3.5 and not dc["testable4"] and not dc["sp2"] and dc["req_Cl"]
    cm = read("C4H5ClNOS", 300)                                   # Cl1: out (< 2 halogens)
    assert cm["req_Cl"] and not cm["sp2"]


def test_t17_target_implies_sp2_by_construction():
    for f, sn in [(NALED_LIKE, 60), (NALED_LIKE_HBR, 200), ("C9H19Cl3O4P", 100)]:
        r = read(f, sn)
        assert (not r["is_target_b"]) or r["sp2"]


def test_t17_uronium_spacing_from_the_profile():
    from peaky.chem import profiles as PR
    assert HC.v4_spacing(PR.UR) == pytest.approx(60.032363, abs=1e-6)
    assert HC.v4_spacing(type("P", (), {"neutral_pair": ()})()) is None


def _calls_line(mz, call, H, offs=(-0.03, -0.02, 0.02, 0.03), hits=()):
    return dict(mz=mz, clcall=call, H=H, null_calls=[(d, d in hits, H if d in hits else "") for d in offs])


def test_t17_v4_pairs_tolerance_set_and_nulls():
    s = 60.032363
    m1 = 282.0481
    for ppm, inside in ((1.0 * 0.999, True), (1.1, False)):
        m2 = m1 + s + ppm * 1e-6 * (m1 + s)
        L = pd.DataFrame([_calls_line(m1, True, "Cl2"), _calls_line(m2, True, "Cl2")])
        P = HC.v4_pairs(L, s)
        assert (len(P) == 1) is inside
        if inside:
            assert bool(P["real"].iloc[0]) and P["same_trials"].iloc[0] == 4 and P["indep_trials"].iloc[0] == 16
    L = pd.DataFrame([_calls_line(m1, True, "Cl2"), _calls_line(m1 + s, True, "Br1Cl1")])
    assert not bool(HC.v4_pairs(L, s)["real"].iloc[0])           # different halogen set: not real
    L = pd.DataFrame([_calls_line(m1, True, "Cl2", hits=(0.02,)), _calls_line(m1 + s, True, "Cl2", hits=(0.02,))])
    P = HC.v4_pairs(L, s)
    assert P["same_hits"].iloc[0] == 1 and P["indep_hits"].iloc[0] == 1
    assert HC.v4_pairs(L, None).empty                             # a profile without neutral_pair: no pairs


# ------------------------------------------------------------------------------------------------ R4
def _r4_table(jit=0.0, assoc="1", seed=1, ratio_spread=0.0, parent=True):
    rng = np.random.default_rng(seed)
    n = 24
    sc = np.exp(rng.normal(0.0, 0.8, n))
    ions = [(NALED_LIKE_HBR, 120, ())] + ([(NALED_LIKE, 110, ())] if parent else [])
    S = series(ions, n=n, scale=sc, jit=jit, seed=seed)
    if ratio_spread:
        t = (S["mz"] - ion_mz(NALED_LIKE_HBR)).abs() < 0.5
        f = 1 + ratio_spread * np.sin(np.arange(n))
        S.loc[t, "height"] *= f[S.loc[t, "sample_item_id"].to_numpy()]
        S.loc[t, "signal_to_noise"] = S.loc[t, "height"]
    sw = dict(HC.switches({}), assoc=assoc)
    return HC.build_table(S, [ion_mz(NALED_LIKE_HBR), ion_mz(NALED_LIKE)], resolution=R, sw=sw)


def test_r4_associated_target_is_not_dispatched():
    t = _r4_table()
    A = t.assoc
    assert len(A) == 1 and bool(A["associated"].iloc[0]) and A["loss"].iloc[0] == "HBr"
    assert A["record"].iloc[0] == "a fragment or co-emitted product of the parent (an associated line)"
    assert A["associated_with"].iloc[0] == f"{ion_mz(NALED_LIKE):.4f}-HBr"
    assert list(t.dispatch["mz"].round(4)) == [round(ion_mz(NALED_LIKE), 4)]
    d = HC.dispatch_state(t)
    assert d.associated and not d.held


def test_r4_off_holds_any_target_with_a_co_present_parent():
    t = _r4_table(assoc="0", jit=0.6)                              # would fail the thresholds; held anyway
    A = t.assoc
    assert bool(A["held"].iloc[0]) and not bool(A["associated"].iloc[0]) and A["associated_with"].iloc[0] == ""
    assert A["record"].iloc[0] == "held: a possible fragment or co-emitted product of the parent (R4 off)"
    assert round(ion_mz(NALED_LIKE_HBR), 4) not in set(t.dispatch["mz"].round(4))


@pytest.mark.parametrize("kw", [dict(jit=0.6), dict(ratio_spread=0.6), dict(parent=False)])
def test_r4_on_dispatches_when_the_test_fails(kw):
    t = _r4_table(**kw)
    assert round(ion_mz(NALED_LIKE_HBR), 4) in set(t.dispatch["mz"].round(4))
    assert not t.assoc["associated"].any() if len(t.assoc) else True


def test_r4_wording_never_claims_proof():
    import inspect
    assert "proven" not in inspect.getsource(HC)


def test_worker_state_target_pass_and_replay_entry():
    t = _r4_table()
    HC.set_table(t)
    try:
        tp = HC.target_pass(ion_mz(NALED_LIKE), 2, 2)
        assert tp["kind"] == "supported" and "whole-cluster HC0 read Br2Cl2" in tp["why"]
        assert HC.target_pass(ion_mz(NALED_LIKE), 1, 2)["kind"] == "refuted"
        assert HC.target_pass(ion_mz(NALED_LIKE_HBR), 1, 2) is None    # associated: not a dispatched target
        it = HC.ion_test(ion_mz(NALED_LIKE), C.parse_formula(NALED_LIKE))
        assert it["state"] == "P" and it["m2_testable"]
        st = HC.replay_state()
        assert len(st["targets_before_R4"]) == 2 and len(st["associated"]) == 1 and st["switches"]["assoc"] == "1"
    finally:
        HC.clear_table()
    assert HC.target_pass(ion_mz(NALED_LIKE), 2, 2) is None and HC.replay_state() is None
    t = _r4_table(parent=False)
    HC.set_table(HC.HCTable(lines=t.lines.iloc[0:0], res=R))
    assert HC.replay_state() is None                              # no target before R4: no entry
    HC.clear_table()


# ------------------------------------------------------------------------------------------------ the weak-route readings
#: vendored from the A-class reference reading (12 sets, convention 'all'): class -> (lines, {el: (hits, ub95)})
A_CLASS_12 = {
    4: (88, {"Cl": (0, 0.00847), "S": (0, 0.00847), "Si": (0, 0.00847), "Br": (0, 0.00847)}),
    6: (389, {"Cl": (4, 0.00392), "S": (2, 0.00269), "Si": (2, 0.00269), "Br": (10, 0.00726)}),
    8: (982, {"Cl": (9, 0.002), "S": (0, 0.000381), "Si": (0, 0.000381), "Br": (1, 0.000604)}),
    12: (2300, {"Cl": (18, 0.000967), "S": (9, 0.000569), "Si": (9, 0.000569), "Br": (4, 0.000332)}),
    22: (1523, {"Cl": (7, 0.000392), "S": (7, 0.000392), "Si": (1, 0.000142), "Br": (3, 0.000231)}),
}
#: vendored from the three-way reading: (variant, element) -> (carrying trials, ub95_strat_trialw)
R_TW = {("v7", "Cl"): (420, 0.007107317768008184), ("v7", "Br"): (68, 0.04309856592600277),
        ("v7", "S"): (2518, 0.0011890139284753596), ("v7", "Si"): (318, 0.009376293182907827),
        ("ref2", "Cl"): (382, 0.0078115613177476145), ("ref2", "Br"): (74, 0.03967438465090947),
        ("ref2", "S"): (2494, 0.0012004476917538223), ("ref2", "Si"): (290, 0.01027690608913963)}
#: vendored R-class v7 Cl carrying classes: class -> (lines, ub95_class)
R_CLASS_V7_CL = {6: (11, 4.44e-2), 8: (7, 5.21e-2), 12: (12, 2.06e-2), 22: (7, 1.93e-2)}


def _planted_lines(classes, carry=None, sp2=0):
    rows = []
    for c, (nl, hits) in classes.items():
        for i in range(nl):
            r = dict(mz=100.0 + c + i * 1e-3, n_null=c, null_sp2=0, null_sp2_cl=0, null_sp2_br=0, null_target=0)
            for el in HC.ELEMENTS:
                r[f"null_req_{el}"] = int(i < hits.get(el, (0,))[0]) if isinstance(hits.get(el), tuple) else \
                    int(i < hits.get(el, 0))
                if carry is not None:
                    r[f"carry_{el}"] = bool(carry.get(el, False))
            if carry is not None:
                r["carry_hal2"] = False
            rows.append(r)
    return pd.DataFrame(rows)


def _set(name, lines, sids, sw=None, pairs=None):
    return HC.RefSet(name=name, sample_ids=tuple(sids), lines=lines,
                     pairs=pairs if pairs is not None else pd.DataFrame(columns=HC.REF_PAIR_COLS),
                     switches=sw if sw is not None else HC.switches({}))


def test_t16c_writer_a_class_map_reproduces_the_reference_reading():
    L = _planted_lines(A_CLASS_12)
    assert len(L) == 5282 and int(L["n_null"].sum()) == 71648
    for el in HC.ELEMENTS:
        m = HC.a_class_map(L, el)
        for c, (nl, by) in A_CLASS_12.items():
            v = m[str(c)]
            assert v["lines"] == nl and v["trials"] == nl * c and v["hits"] == by[el][0]
            assert float(f"{v['ub95']:.3g}") == by[el][1]


def test_t16c_one_class4_hit_closes_class4():
    L = _planted_lines({4: (88, {"Cl": 1})})
    assert HC.a_class_map(L, "Cl")["4"]["ub95"] == pytest.approx(1.34e-2, abs=5e-5)
    assert HC.a_class_map(_planted_lines({4: (0, {})}), "Cl") == {}


def test_t16d_r_class_map_matches_the_three_way_reading():
    L = _planted_lines({c: (nl, {}) for c, (nl, _) in R_CLASS_V7_CL.items()}, carry={"Cl": True})
    m = HC.r_class_map(L, "Cl")
    for c, (nl, ub) in R_CLASS_V7_CL.items():
        assert m[str(c)]["lines"] == nl and float(f"{m[str(c)]['ub95']:.3g}") == ub
    assert HC.ub95_r_class(0, 0) == 1.0
    assert HC.r_class_map(L, "S") == {}                          # no carrying line: no class (closed)


@pytest.mark.parametrize("key", sorted(R_TW))
def test_t16e_r_tw_closed_form(key):
    n, ub = R_TW[key]
    assert HC.ub95_r_tw(n, 0) == pytest.approx(ub, rel=1e-5)
    assert HC.ub95_r_tw(n, 0) == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-12)


def test_t16e_r_tw_undefined_with_a_hit():
    L = _planted_lines({22: (7, {"Cl": 1})}, carry={"Cl": True})
    tw = HC.r_tw_value(L, "Cl")
    assert tw["ub95"] is None and tw["note"] == "R-tw undefined at k > 0 (as defined)"


def _pairs(n_pairs=954, same=9014, indep=161388):
    a, b = divmod(same, n_pairs)
    c, d = divmod(indep, n_pairs)
    return pd.DataFrame(dict(mz1=np.arange(n_pairs) + 100.0, mz2=np.arange(n_pairs) + 160.032363,
                             same_trials=[a + (i < b) for i in range(n_pairs)], same_hits=0,
                             indep_trials=[c + (i < d) for i in range(n_pairs)], indep_hits=0))


def test_route_nulls_reproduce_the_pre_registered_values():
    ref = HC.Reference(sets=[_set("ref", _planted_lines(A_CLASS_12), ["s1"], pairs=_pairs())])
    N = HC.nulls(HC.combine(ref, None, HC.switches({})))
    for el in ("Cl", "Br"):
        v = N["route_null"][f"SP2_{el}"]
        assert (v["trials"], v["hits"]) == (71648, 0) and v["ub95"] == pytest.approx(4.18e-5, abs=5e-8)
        assert v["per_line"] == dict(lines=5282, hits=0, ub95=pytest.approx(5.67e-4, abs=5e-7))
        assert v["prereg_sha256"].startswith("37c0ae12") and v["bar"] == 1e-3
    v = N["route_null"]["V4"]
    assert (v["trials"], v["hits"]) == (9014, 0) and v["ub95"] == pytest.approx(3.32e-4, abs=5e-7)
    assert v["n_indep"]["trials"] == 161388 and v["n_indep"]["ub95"] == pytest.approx(1.86e-5, abs=5e-8)
    assert v["per_pair"]["pairs"] == 954 and v["per_pair"]["ub95"] == pytest.approx(3.14e-3, abs=5e-6)
    assert v["prereg_sha256"].startswith("090dd2d1")


def test_t16j_switch_mismatch_refuses_the_r_readings_only():
    lines = _planted_lines({22: (7, {}), 12: (12, {})}, carry={"Cl": True})
    live = HC.switches({})
    ok = HC.nulls(HC.combine(HC.Reference(sets=[_set("A", lines, ["a"], sw=dict(live))]), None, live))
    bad = HC.nulls(HC.combine(HC.Reference(sets=[_set("A", lines, ["a"], sw=dict(live, assoc="1"))]), None, live))
    assert bad["row_null_basis"]["set"] == "refused: switch mismatch (assoc)"
    assert all(v is None for v in bad["row_level_ub95"].values())
    assert ok["row_null_basis"]["set"] == "carried" and ok["row_level_ub95"]["Cl"] is not None
    assert bad["route_null"] == ok["route_null"] and bad["target_null"] == ok["target_null"]
    assert {e: bad["row_null"][e]["a_class"] for e in HC.ELEMENTS} == {e: ok["row_null"][e]["a_class"]
                                                                        for e in HC.ELEMENTS}


def test_t17_own_set_recount_carry_and_disjoint_add():
    live = HC.switches({})
    A = _set("A", _planted_lines({22: (3, {})}, carry={"Cl": False}), ["a1", "a2"])
    B = _set("B", _planted_lines({12: (2, {})}, carry={"Cl": True}), ["b1"])
    ref = HC.Reference(sets=[A, B])
    own = _set("own", _planted_lines({22: (3, {})}, carry={"Cl": True}), ["a1", "a2"])
    b = HC.combine(ref, own, live)                                # equal to A: recount A from the run's own ledger
    assert b.rows == "own" and [s.name for s in b.row_sets] == ["own", "B"] and b.pattern == "carried"
    assert [s.name for s in b.pattern_sets] == ["A", "B"]
    assert HC.nulls(b)["row_null"]["Cl"]["r_class"]["22"]["lines"] == 3
    sub = dataclasses_replace(own, sample_ids=("a1",))            # a subset: carried
    b = HC.combine(ref, sub, live)
    assert b.rows == "carried" and [s.name for s in b.row_sets] == ["A", "B"]
    dis = dataclasses_replace(own, sample_ids=("z9",))            # disjoint: added as a set
    b = HC.combine(ref, dis, live)
    assert b.pattern == "carried+own" and [s.name for s in b.row_sets] == ["A", "B", "own"]
    b = HC.combine(None, own, live)
    assert b.rows == "own" and b.pattern == "own"


def dataclasses_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


def _merged(rows):
    return pd.DataFrame(rows, columns=["mz", "mz_trace", "neutral_formula", "adduct", "tier"])


def test_t17_row_trials_carry_rule_and_tier_changes_within_assigned_candidate():
    lines = pd.DataFrame(dict(mz=[282.0481, 149.9775, 400.0], n_null=[12, 22, 8], null_req_Cl=[0, 0, 1],
                              null_req_Br=0, null_req_S=0, null_req_Si=0))
    M = _merged([(282.0481, np.nan, "C11H17Cl2NOS", "[M+H]+", "Assigned"),
                 (149.9800, 149.97750, "C4H4ClNOS", "[M+H]+", "Candidate"),   # mz_trace wins
                 (400.0001, np.nan, "C10H10Cl2O4", "[M+H]+", "Rejected")])    # not A/C
    t = HC.row_trials(lines, M)
    assert t["carry_Cl"].tolist() == [True, True, False] and t["carry_S"].tolist() == [True, True, False]
    assert t["carry_hal2"].tolist() == [True, False, False]
    M2 = M.copy()
    M2.loc[0, "tier"] = "Candidate"                               # the isotope guard / episode judge: within A/C
    pd.testing.assert_frame_equal(HC.row_trials(lines, M2), t)


def test_t17_reference_carries_equal_row_trials_on_a_planted_two_set_fixture():
    live = HC.switches({})
    L1 = pd.DataFrame(dict(mz=[282.0481, 342.0805], n_null=[12, 12], null_req_Cl=0, null_req_Br=0, null_req_S=0,
                           null_req_Si=0, null_sp2=0, null_sp2_cl=0, null_sp2_br=0, null_target=0))
    L2 = L1.assign(mz=[149.9775, 210.0098], n_null=[22, 22])
    ref = HC.Reference(sets=[_set("U", L1, ["u1"], sw=None), _set("Z", L2, ["z1"], sw=None)])
    M1 = _merged([(282.0481, np.nan, "C11H17Cl2NOS", "[M+H]+", "Assigned")])
    M2 = _merged([(149.9775, np.nan, "C4H4ClNOS", "[M+H]+", "Assigned")])
    rows = {"U": dict(merged=M1, switches=live, rows_tree="t"), "Z": dict(merged=M2, switches=live, rows_tree="t")}
    ref2 = HC.add_carries(ref, rows, live)
    for s, M in zip(ref2.sets, (M1, M2)):
        exp = HC.row_trials(s.lines, M)
        pd.testing.assert_frame_equal(s.lines[exp.columns].reset_index(drop=True), exp)
        assert s.switches == live and s.has_carries
    with pytest.raises(HC.HC0Error, match="switch state differs"):
        HC.add_carries(ref, {**rows, "Z": dict(merged=M2, switches=dict(live, tier="1"))}, live)


def test_reference_round_trip_and_digest(tmp_path):
    ref = HC.Reference(sets=[_set("A", _planted_lines({22: (2, {"Cl": 1})}, carry={"Cl": True}), ["a"])])
    sha = ref.write(str(tmp_path / "ref.json"))
    back = HC.Reference.load(str(tmp_path / "ref.json"))
    assert back.sha256 == sha and back.sets[0].has_carries and back.sets[0].lines["null_req_Cl"].tolist() == [1, 0]


# ------------------------------------------------------------------------------------------------ row clauses
BIOCIDE_CL2_LIKE = "C11H18Cl2NOS"


def _biocide_cl2_table(extra_ions=(), lines_extra=(), charge=1, f=BIOCIDE_CL2_LIKE, sn=200):
    S = series([(f, sn, ())] + list(extra_ions))
    return HC.build_table(S, [ion_mz(f)] + list(lines_extra), resolution=R, charge=charge)


def _row(mz, nf, ad, tier="Assigned"):
    return dict(mz=mz, mz_trace=np.nan, neutral_formula=nf, adduct=ad, tier=tier)


def test_t3_usable_cl2_on_its_own_line():
    t = _biocide_cl2_table()
    ev, det = HC.row_evidence(t, pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")]))
    assert len(ev) == 1 and ev["usable"].iloc[0] == "Cl" and bool(ev["own_pass"].iloc[0])
    assert ev["routes"].iloc[0] == "Cl:SP2" and det["refused_by"].iloc[0] == ""


def test_t3_wrong_count_two_lines_and_partner_rules():
    t = _biocide_cl2_table()
    ev, det = HC.row_evidence(t, pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H18ClNOS", "[M]+")]))
    assert ev["usable"].iloc[0] == "" and "(ii)" in det["refused_by"].iloc[0]
    t2 = _biocide_cl2_table(lines_extra=[ion_mz(BIOCIDE_CL2_LIKE) + 1e-4])            # a second line inside 1 ppm
    ev, det = HC.row_evidence(t2, pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")]))
    assert (ev["usable"] == "").all() and det["refused_by"].str.contains(r"\(i\)").all()
    m2 = ion_mz(BIOCIDE_CL2_LIKE) + 1.99750                                     # an assigned partner at the M+2 apex
    rows = [_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+"), _row(m2, "C10H20NO5", "[M]+")]
    ev, det = HC.row_evidence(t, pd.DataFrame(rows))
    assert not bool(ev["c_v"].iloc[0]) and ev["usable"].iloc[0] == ""
    t3 = _biocide_cl2_table(lines_extra=[m2])                  # a partner LINE with no merged row passes (v)
    ev, _ = HC.row_evidence(t3, pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")]))
    assert bool(ev["c_v"].iloc[0])


def test_t3_gate_isotopologue_refuses_and_mixed_does_not():
    t = _biocide_cl2_table()
    M = pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")])
    for v, ok in (("isotopologue", False), ("parent removed", False), ("mixed", True), ("exempt", True)):
        g = pd.DataFrame([dict(mz=ion_mz(BIOCIDE_CL2_LIKE), neutral_formula="C11H17Cl2NOS", adduct="[M+H]+",
                               verdict=v)])
        ev, _ = HC.row_evidence(t, M, g)
        assert bool(ev["c_vi"].iloc[0]) is ok and (ev["usable"].iloc[0] == "Cl") is ok
        assert HC.gate_verdicts(t.lines, g)[0] == v.replace(" ", "_")


def test_t3_anion_chloride_cluster_ion_counts():
    f = "C2H2Cl2O2"                                                  # [M+Cl]- of a Cl1 neutral: the ion is Cl2
    S = series([(f, 200, ())])
    mz = HC._mono(C.parse_formula(f)) + HC.ME
    S["mz"] = S["mz"] + 2 * HC.ME
    t = HC.build_table(S, [mz], resolution=R, charge=-1)
    ev, det = HC.row_evidence(t, pd.DataFrame([_row(mz, "C2H2ClO2", "[M+Cl]-")]))
    assert det["ion_counts"].iloc[0] == "C2H2Cl2O2" and ev["usable"].iloc[0] == "Cl"


def test_t3_rows_off_required_lines_are_not_listed():
    t = _biocide_cl2_table(f="C10H16NO4", sn=100)
    ev, _ = HC.row_evidence(t, pd.DataFrame([_row(ion_mz("C10H16NO4"), "C10H15NO4", "[M+H]+")]))
    assert ev.empty


# ------------------------------------------------------------------------------------------------ HC2
def test_hc2_envelope_record_verdicts():
    t = _r4_table()
    ev, det = HC.row_evidence(t, None)
    rec = HC.envelope_record(t, ev, det)
    v = dict(zip(rec["line_mz"].round(4), rec["verdict"]))
    assert v[round(ion_mz(NALED_LIKE_HBR), 4)] == "associated_line"
    t = _r4_table(assoc="0")
    rec = HC.envelope_record(t, *HC.row_evidence(t, None))
    assert dict(zip(rec["line_mz"].round(4), rec["verdict"]))[round(ion_mz(NALED_LIKE_HBR), 4)] == "held_associated"
    assert "decision" not in rec.columns


# ------------------------------------------------------------------------------------------------ routes (writer side)
def _route_lines(sp2=False, sp2_cl=False, sp2_br=False, v4="", req=("Cl",), n_cl="1", sep=True, assoc=""):
    base = dict(mz=300.0, sp2=sp2, sp2_cl=sp2_cl, sp2_br=sp2_br, v4_partner=v4, associated_with=assoc,
                hal_separable=sep, n_Cl=n_cl)
    for x in HC.ELEMENTS:
        base[f"req_{x}"] = x in req
    return pd.Series(base)


def test_routes_v4_opens_cl_only_and_br_never_weak():
    L = _route_lines(v4="360.0324", req=("Cl", "Br"), sep=True)
    partner = _route_lines(req=("Cl", "Br")).to_dict()
    partner.update(mz=360.0324)
    lines = pd.DataFrame([L.to_dict(), partner])
    assert HC.routes_for(L, lines, {"Cl": 1, "Br": 1}) == "Cl:V4"           # no Br route off SP2
    assert HC.routes_for(_route_lines(req=("Br",)), lines, {"Br": 1}) == ""  # Br on the weak route: never
    L2 = _route_lines(sp2=True, sp2_cl=True, sp2_br=True, req=("Cl", "Br"), n_cl="2")
    assert HC.routes_for(L2, lines, {"Cl": 2, "Br": 2}) == "Br:SP2;Cl:SP2"
    assert HC.routes_for(_route_lines(req=("Cl", "S")), lines, {"Cl": 1, "S": 1}) == "Cl:row;S:row"
    assert HC.routes_for(_route_lines(sp2=True, sp2_cl=True, assoc="438.8220-HBr"), lines, {"Cl": 2}) == ""
    bad = partner.copy()
    bad.update(n_Cl="2")                                                    # partner pins another Cl count
    assert HC.routes_for(L, pd.DataFrame([L.to_dict(), bad]), {"Cl": 1}) == "Cl:row"


def test_batch_summary_key():
    t = _r4_table()
    sm = HC.summary(t)
    assert sm["ran"] and sm["version"] == HC.__version__ and len(sm["targets_before_R4"]) == 2
    assert sm["associated"] == [round(ion_mz(NALED_LIKE_HBR), 4)] and sm["dispatched"] == [round(ion_mz(NALED_LIKE), 4)]
    assert HC.summary(None)["ran"] is False


# ------------------------------------------------------------------------------------------------ mutant guards
# Each case below fails on one named rule mutant that every other test of this module lets pass.
BRCL_LOW = "C9H15BrClNO3"                     # a Br1Cl1 line just at the S/N 20 floor: every hypothesis untestable


def test_t2_untestable_passes_carrying_an_element_require_nothing():
    """The tested-pass rule: a line whose passing hypotheses are ALL untestable requires no element, even when
    every one of them carries the same halogen set (here Br1Cl1)."""
    r = read(BRCL_LOW, 25)
    assert r["n_tested_pass"] == 0 and r["n_untestable"] == 5
    hyps = [h.split(":")[0] for h in r["passing"].split(";")]
    assert len(hyps) == 5 and all(h.split("+")[0] == "Br1Cl1" for h in hyps)
    assert not any(r[f"req_{x}"] for x in HC.ELEMENTS) and not r["hal_separable"]
    # the same hypotheses read as passes would require both halogens: the rule, not the hypothesis space, decides
    v = HC.verdict([(h.split("+")[0], h.split("+")[1] if "+" in h else "", float("inf")) for h in hyps])
    assert v["req_Br"] and v["req_Cl"]


@pytest.mark.parametrize("sn", [600, 1500])
def test_t17_sp2_one_halogen_with_a_testable_m4_is_not_sp2(sn):
    """SP2 needs >= 2 halogens on the ion: a Cl1 S2 line whose M+4 is testable, Cl required and separable, is no
    SP2 line."""
    r = read("C10H18ClNO2S2", sn)
    assert r["testable4"] and r["req_Cl"] and r["n_Cl"] == "1" and r["hal_separable"]
    assert r["best"] == "Cl1+S2"
    assert not r["sp2"] and not r["is_target_b"]


def _r4_case(scale, jit=0.0, spread=0.0, seed=3):
    n = len(scale)
    S = series([(NALED_LIKE_HBR, 120, ()), (NALED_LIKE, 110, ())], n=n, scale=scale, jit=jit, seed=seed)
    if spread:
        t = (S["mz"] - ion_mz(NALED_LIKE_HBR)).abs() < 0.5
        f = 1 + spread * np.sin(np.arange(n))
        S.loc[t, "height"] *= f[S.loc[t, "sample_item_id"].to_numpy()]
        S.loc[t, "signal_to_noise"] = S.loc[t, "height"]
    sw = dict(HC.switches({}), assoc="1")
    return HC.build_table(S, [ion_mz(NALED_LIKE_HBR), ion_mz(NALED_LIKE)], resolution=R, sw=sw)


def _iqr_ok(q):
    med = q["ratio_med"]
    return q["ratio_q25"] >= (1 - HC.ASSOC_IQR) * med and q["ratio_q75"] <= (1 + HC.ASSOC_IQR) * med


def test_r4_a_high_r_with_a_wide_ratio_iqr_is_dispatched():
    """R4 one condition at a time (1): r passes, the ratio IQR fails -> no association, the line is dispatched."""
    t = _r4_case(np.exp(np.random.default_rng(1).normal(0.0, 2.0, 24)), spread=0.45)
    q = t.assoc.iloc[0]
    assert q["r"] >= HC.ASSOC_R_MIN and not _iqr_ok(q), q.to_dict()
    assert not bool(q["associated"]) and q["associated_with"] == ""
    assert round(ion_mz(NALED_LIKE_HBR), 4) in set(t.dispatch["mz"].round(4))


def test_r4_a_tight_ratio_iqr_with_a_low_r_is_dispatched():
    """R4 one condition at a time (2): the ratio IQR passes, r fails -> no association, the line is dispatched."""
    t = _r4_case(np.ones(24), jit=0.03)
    q = t.assoc.iloc[0]
    assert q["r"] < HC.ASSOC_R_MIN and _iqr_ok(q), q.to_dict()
    assert not bool(q["associated"]) and q["associated_with"] == ""
    assert round(ion_mz(NALED_LIKE_HBR), 4) in set(t.dispatch["mz"].round(4))


def test_t5_a_child_whose_own_read_is_a_target_is_no_target():
    """A Br2Cl2 ion planted on the +6 apex of a brighter Br2Cl2 line, co-varying at the predicted ratio, is that
    line's child; its own read passes every target clause, and the child mask alone takes it out of the targets."""
    n = 24
    sc = np.exp(np.random.default_rng(1).normal(0.0, 0.8, n))
    my = ion_mz(NALED_LIKE)
    Sy = series([(NALED_LIKE, 300, ())], n=n, scale=sc)
    y = HC.read_line(HC.extract(Sy, [my])[0], my, R)
    b = y["_best_pred"][6]
    pos = my + b["apex"]
    Sx = series([(NALED_LIKE, 300 * b["apexR"], ())], n=n, scale=sc)
    Sx["mz"] += pos - my
    keep = np.ones(len(Sy), bool)
    for m in np.unique(Sx["mz"].round(4)):
        keep &= (Sy["mz"] - m).abs() > 3e-3                     # the child's peaks replace the parent's own there
    S = pd.concat([Sy[keep], Sx], ignore_index=True)
    own = HC.read_line(HC.extract(S, [pos])[0], pos, R)
    assert own["is_target_b"] and own["best_nbr"] == 2 and own["best_ncl"] == 2
    L = HC.build_table(S, [my, pos], resolution=R).lines.sort_values("mz")
    assert L["child_of"].tolist() == ["", f"{my:.4f}+6"]
    assert L["is_target_b"].tolist() == [True, False]


def test_t17_the_merged_isotope_guard_changes_no_row_trial():
    """S3b's recount equals the final ledger's: the merged isotope guard (demote mode) itself moves a Cl2 row
    from Assigned to Candidate after S3b, and the row trials read the same carries before and after."""
    from peaky.assignment import passes as PA
    from peaky.batch import assign_batch as AB
    mz = ion_mz(BIOCIDE_CL2_LIKE)
    lines = pd.DataFrame(dict(mz=[mz, 149.9775], n_null=[12, 22], null_req_Cl=0, null_req_Br=0, null_req_S=0,
                              null_req_Si=0))
    refs = [f"C{k}H{2 * k - 2}O4" for k in range(12, 24)]
    merged = pd.DataFrame([dict(mz=mz, mz_trace=np.nan, neutral_formula="C11H17Cl2NOS", adduct="[M+H]+",
                                tier="Assigned", tier_reason=pd.NA)] +
                          [dict(mz=200.0 + k, mz_trace=np.nan, neutral_formula=r, adduct="[M-H]-", tier="Assigned",
                                tier_reason=pd.NA) for k, r in enumerate(refs)])
    c = "13C reads 4.0 C for 11 (tol 2.5, rule C, 40 spectra)"
    levels = pd.DataFrame([dict(neutral_formula="C11H17Cl2NOS", adduct="[M+H]+", committed_reasons=c,
                                committed_c13=c)] +
                          [dict(neutral_formula=r, adduct="[M-H]-", committed_reasons="",
                                committed_c13=f"13C reads {k:.1f} C for {k}") for k, r in zip(range(12, 24), refs)])
    before = HC.row_trials(lines, merged)
    pre = merged.copy()
    g = AB._merged_isotope_guard(merged, levels, {}, PA.PassConfig(isotope_guard="demote"), log=lambda *a: None)
    assert g["demoted"] == 1 and pre.at[0, "tier"] == "Assigned" and merged.at[0, "tier"] == "Candidate"
    assert before["carry_Cl"].tolist() == [True, False] and before["carry_hal2"].tolist() == [True, False]
    pd.testing.assert_frame_equal(HC.row_trials(lines, merged), before)
