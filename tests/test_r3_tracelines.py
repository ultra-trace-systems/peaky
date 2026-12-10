"""X3 (isotope lines of a trace, formulated or unassigned parent) and X4 (neighbour record
fields of the unknown traces), synthetic."""
import numpy as np
import pandas as pd
import pytest

from peaky.batch import budget_ts as BT
from peaky.batch import isotrace as IT
from peaky.batch import nonanalyte as NA
from peaky.batch import ratiotest as RT
from peaky.chem.resolution import Resolution

RES = Resolution.from_r(200000)
N = 240
R13 = 0.010815
M_E = 0.00054857990946
H, O, S = 1.00782503207, 15.99491461956, 31.97207117


def anion(c, h, o, s=0):
    return 12.0 * c + H * h + O * o + S * s + M_E


def _batch(lines, n=N, seed=21):
    """`lines` = [(mz, role, ion_formula, height_fn(s, rng))]; plus 20 flat stamped ions (a flat common
    mode) and 5 edge lines per spectrum at 1e3 counts."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(n):
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=10 * s), iso_label=None,
                 neutral_formula=None, adduct=None)
        for m, role, ion, fn in lines:
            h = fn(s, rng)
            if h is None or not np.isfinite(h):
                continue
            rows.append(dict(b, mz=m * (1 + rng.normal(0, 0.05) * 1e-6), height=h, role=role, ion_formula=ion,
                             tier="Assigned" if role == "M0" else None,
                             neutral_formula=ion and ion.rstrip("-") + "_n", adduct="[M-H]-" if role == "M0" else None))
        for q in range(20):
            ion = f"C{30 + q}H50O8-"
            rows.append(dict(b, mz=600.0 + 7.0 * q, height=1e5 * 10 ** rng.normal(0, 0.005), role="M0", ion_formula=ion,
                             tier="Assigned", neutral_formula=f"C{30 + q}H51O8", adduct="[M-H]-"))
        for q in range(5):
            rows.append(dict(b, mz=150.0 + q * 0.37, height=1e3, role=None, ion_formula=None, tier=None))
    return pd.DataFrame(rows)


VARY = lambda base: (lambda s, rng: 10 ** (base + 0.8 * np.sin(2 * np.pi * (s / 6.0) / 24.0)) * 10 ** rng.normal(0, 0.01))
FLAT = lambda base: (lambda s, rng: 10 ** base * 10 ** rng.normal(0, 0.003))


def _prop(parent_fn, ratio, noise=0.01, present=1.0):
    def f(s, rng):
        if rng.uniform() > present:
            return None
        return ratio * parent_fn_cache(parent_fn, s, rng) * 10 ** rng.normal(0, noise)
    return f


_cache: dict = {}


def parent_fn_cache(fn, s, rng):
    """The parent's height in spectrum s (drawn once, so its lines follow the SAME draw)."""
    k = (id(fn), s)
    if k not in _cache:
        _cache[k] = fn(s, rng)
    return _cache[k]


def _cached(fn):
    return lambda s, rng: parent_fn_cache(fn, s, rng)


def _label(ts, decoys=True):
    spec, hours = RT.spectrum_index(ts)
    return NA.label(ts, "none", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2, orbitrap=True,
                    rules=("trace isotope line",), curve=RT.NoiseCurve(a=1.0, b=0.01),
                    tol=RT.Tolerance(beta=0.1, f=3.0), decoys=decoys)


def _rule_at(out, m):
    return set(out.loc[(out.mz - m).abs() < 3e-4, "origin_rule"].astype(object).where(lambda v: v.notna(), None))


def _basis_at(out, m):
    return set(out.loc[(out.mz - m).abs() < 3e-4, "origin_basis"].astype(object).where(lambda v: v.notna(), None))


D13, D33 = 1.0033548378, 0.9993878


def test_13c_lines_of_unassigned_traces_are_claimed_and_near_misses_are_not():
    """X3, class 'unassigned parent'. Labelled: the 13C line of a varying unknown trace at its mass-defect
    carbon count (ratio test PASS), and of a FLAT unknown trace (present wherever predicted visible).
    Not labelled: a line at 5x the carbon count; a line 3 mDa off the spacing; a line at the right
    position and median ratio that varies on its own (ratio test FAIL); a flat parent's line seen in
    only 40 % of the spectra where it must be seen."""
    _cache.clear()
    p1, p2, p3, p4 = VARY(5.0), VARY(5.0), VARY(5.0), VARY(5.0)
    p5, p6 = FLAT(5.0), FLAT(5.0)
    m1, m2, m3, m4 = anion(5, 7, 7), anion(6, 9, 7), anion(7, 11, 7), anion(4, 5, 7)
    m5, m6 = anion(8, 13, 7), anion(9, 15, 7)
    lines = [(m1, None, None, _cached(p1)), (m1 + D13, None, None, _prop(p1, 5 * R13 * 0.92)),
             (m2, None, None, _cached(p2)), (m2 + D13, None, None, _prop(p2, 5 * 6 * R13)),
             (m3, None, None, _cached(p3)),
             (m3 + D13, None, None, lambda s, rng: 7 * R13 * 0.92 * 1e5 * 10 ** rng.normal(0, 0.4)),
             (m4, None, None, _cached(p4)), (m4 + D13 + 0.003, None, None, _prop(p4, 4 * R13 * 0.92)),
             (m5, None, None, _cached(p5)), (m5 + D13, None, None, _prop(p5, 8 * R13 * 0.92, noise=0.003)),
             (m6, None, None, _cached(p6)), (m6 + D13, None, None, _prop(p6, 9 * R13 * 0.92, noise=0.003, present=0.4))]
    ts = _batch(lines)
    out, tab, rec = _label(ts)
    g = rec["rules"]["trace isotope line (unassigned parent)"]
    assert _basis_at(out, m1 + D13) == {"13C line of an unassigned trace"}
    assert _basis_at(out, m5 + D13) == {"13C line of an unassigned trace"}
    for m in (m2 + D13, m3 + D13, m4 + D13 + 0.003, m6 + D13):
        assert _rule_at(out, m) == {None}, m
    for m in (m1, m2, m3, m4, m5, m6):                       # the parents themselves are never labelled
        assert _rule_at(out, m) == {None}, m
    assert g["true"] == 2 and g["verdict"] == "accepted" and g["n_offsets"] >= 60
    assert g["false_share_ub95"] == pytest.approx(NA.poisson_ub(g["decoy_total"]) / g["n_offsets"] / 2)
    et = rec["_trace_isotope_lines"]
    assert len(et) == 2 and set(et["class"]) == {"unassigned parent"} and (et.result == "passed").all()
    assert (et.sense == "confirm").all() and (et.reading == "none").all() and et.record_id.str.startswith("isotope_line:").all()
    assert set(et.path.str[:10]) == {"ratio test", "presence w"}
    r1 = et[(et.mz - (m1 + D13)).abs() < 3e-4].iloc[0]
    assert r1.n_carbon_implied == pytest.approx(5 * 0.92 / IT.C13_BIAS, rel=0.05)
    st = tab[(tab.rule == "trace isotope line") & (tab.mz_target - (m3 + D13)).abs().lt(3e-4)]
    assert st.status.str.contains("ratio test FAIL").any()


def test_fine_structure_lines_of_a_formulated_parent_need_the_element():
    """X3, class 'formulated parent': the 33S line of a stamped S-containing ion at its predicted ratio is
    labelled; the same offset from an S-free ion is not (no S in the formula); a 33S line at 3x its
    prediction is not."""
    _cache.clear()
    pa, pb, pc = VARY(6.0), VARY(6.0), VARY(6.0)
    ma, mb, mc = anion(8, 7, 3, 1), anion(9, 9, 4), anion(10, 9, 3, 1)
    lines = [(ma, "M0", "C8H7O3S-", _cached(pa)), (ma + D33, None, None, _prop(pa, 0.007896 * 0.92)),
             (mb, "M0", "C9H9O4-", _cached(pb)), (mb + D33, None, None, _prop(pb, 0.007896 * 0.92)),
             (mc, "M0", "C10H9O3S-", _cached(pc)), (mc + D33, None, None, _prop(pc, 3 * 0.007896))]
    out, tab, rec = _label(_batch(lines))
    g = rec["rules"]["trace isotope line (formulated parent)"]
    assert _basis_at(out, ma + D33) == {"33S line of C8H7O3S-"}
    assert _rule_at(out, mb + D33) == {None} and _rule_at(out, mc + D33) == {None}
    assert g["true"] == 1 and g["n_offsets"] >= 60 and g["verdict"] == "accepted"
    pd.testing.assert_series_equal(out["role"], _batch(lines)["role"])


def test_the_class_is_switched_off_by_its_decoys():
    """The gate is the rule's: with no decoys measured there is no gate (accepted); a class whose decoy
    record fails gate_record labels nothing (simulated: 5 decoy hits per offset)."""
    g = NA.gate_record([5] * 80, 2)
    assert g["off"] and g["verdict"].startswith("rejected")


def test_x3_lists_the_lines_it_tested_and_runs_only_on_the_orbitrap_class_with_a_sigma():
    _cache.clear()
    p1 = VARY(5.0)
    m1 = anion(5, 7, 7)
    ts = _batch([(m1, None, None, _cached(p1)), (m1 + D13, None, None, _prop(p1, 5 * R13 * 0.92))])
    spec, hours = RT.spectrum_index(ts)
    out, tab, rec = NA.label(ts, "none", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=None,
                             orbitrap=True, rules=("trace isotope line",))
    assert "_trace_isotope_lines" not in rec and out.origin.isna().all()
    out, tab, rec = NA.label(ts, "none", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2,
                             orbitrap=False, rules=("trace isotope line",))
    assert "_trace_isotope_lines" not in rec and out.origin.isna().all()


def test_finish_writes_the_x3_records_and_the_x4_table(tmp_path):
    from peaky.batch import r3 as R3
    _cache.clear()
    p1 = VARY(5.0)
    m1 = anion(5, 7, 7)
    ts = _batch([(m1, None, None, _cached(p1)), (m1 + D13, None, None, _prop(p1, 5 * R13 * 0.92))])
    ts["signal_to_noise"] = 10.0
    out = R3.finish(str(tmp_path), ts, RES, "none", sigma_ppm=0.2, orbitrap=True, log=lambda *a: None)
    x3 = pd.read_csv(tmp_path / "r3_trace_isotope_lines.csv")
    assert list(x3.columns) == IT.X3_COLS and len(x3) == 1 and x3.gate_id.iloc[0] == "trace_isotope_line.unassigned_parent"
    nb = pd.read_csv(tmp_path / "trace_neighbours.csv")
    assert list(nb.columns) == BT.NEIGHBOUR_COLS
    import json
    rec = json.load(open(tmp_path / "nonanalyte_record.json"))
    assert "_trace_isotope_lines" not in rec and "trace isotope line (unassigned parent)" in rec["rules"]
    assert "neighbours" in json.load(open(tmp_path / "r3_record.json"))
    # a run in which X3 cannot run (no sigma) removes a stale record table
    R3.finish(str(tmp_path), ts, RES, "none", sigma_ppm=None, orbitrap=True, log=lambda *a: None)
    assert not (tmp_path / "r3_trace_isotope_lines.csv").exists()


# ---- X4 ------------------------------------------------------------------------------------------

def _nb_series(n=40):
    fw = lambda m: m / 200000.0
    rows = []
    for s in range(n):
        b = dict(sample_item_id=f"s{s}", datetime_utc=pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=10 * s),
                 iso_label=None, neutral_formula=None, adduct=None, tier=None, signal_to_noise=10.0, origin=None,
                 origin_basis=None)
        rows += [dict(b, mz=300.0, height=1e3, role=None, ion_formula=None),                    # crowded, disturbed
                 dict(b, mz=300.0 + 2.0 * fw(300.0), height=5e3, role="M0", ion_formula="C15H24O6-"),
                 dict(b, mz=350.0, height=1e3, role=None, ion_formula=None),                    # isolated
                 dict(b, mz=400.0, height=1e3, role=None, ion_formula=None),                    # 0.4x neighbour
                 dict(b, mz=400.0 - 2.0 * fw(400.0), height=400.0, role=None, ion_formula=None, signal_to_noise=3.0),
                 dict(b, mz=450.0, height=1e3, role=None, ion_formula=None, signal_to_noise=3.0),   # never S/N 5
                 dict(b, mz=500.0, height=1e3, role=None, ion_formula=None),                    # labelled peak: no subject
                 ]
    ts = pd.DataFrame(rows)
    ts.loc[ts.mz == 500.0, ["origin", "origin_basis"]] = ["artifact", "side band"]
    return ts


def test_x4_records_crowding_and_the_measured_neighbour_shift():
    ts = _nb_series()
    spec, hours = RT.spectrum_index(ts)
    nb, rec = BT.neighbours(ts, spec, len(hours), resolution=RES, orbitrap=True)
    by = {round(r.mz): r for r in nb.itertuples()}
    assert set(by) == {300, 350, 400}                 # 450 never reaches S/N 5; 500 is a labelled peak
    a = by[300]
    assert a.crowded == "yes" and a.crowd_ratio == pytest.approx(5.0) and a.crowd_widths == pytest.approx(2.0, abs=0.05)
    assert a.crowd_ident == "C15H24O6-" and a.nb_side == "+"
    assert a.shift_bin == "3-10x, 1.5-2.5 widths" and a.shift_toward_ppm == pytest.approx(0.155)
    assert a.mass_disturbed == "yes" and a.shift_mz_ppm == pytest.approx(+0.155)
    assert by[350].crowded == "no" and by[350].shift_bin == "isolated" and by[350].mass_disturbed == "no"
    c = by[400]
    assert c.crowded == "no" and c.nb_ratio == pytest.approx(0.4) and c.nb_side == "-" and c.shift_mz_ppm < 0
    assert rec["n_subjects"] == 3 and rec["n_crowded"] == 1
    nb2, rec2 = BT.neighbours(ts, spec, len(hours), resolution=RES, orbitrap=False)
    assert set(nb2.mass_disturbed) == {"not run"} and "not run" in rec2["shift_table"]
    assert set(nb2.crowded) == set(nb.crowded)                     # crowding is recorded on both classes
    nb3, rec3 = BT.neighbours(ts, spec, len(hours), resolution=None, orbitrap=True)
    assert len(nb3) == 0 and rec3["state"].startswith("not run")


def test_x4_shift_table_bins_and_the_too_few_lines_case():
    lab, v = BT.shift_lookup(5.0, 2.0)
    assert v == (0.155, 0.111, 0.251, 35)
    lab, v = BT.shift_lookup(50.0, 1.0)                            # no bin measured there
    assert v is None and "no bin" in lab
    assert BT.shift_lookup(20.0, 2.0)[1][3] >= BT.SHIFT_MIN_N        # 10-30x at 1.5-2.5: 6 lines, CI includes 0
    assert BT.shift_lookup(20.0, 2.0)[1][1] < 0 < BT.shift_lookup(20.0, 2.0)[1][2]
