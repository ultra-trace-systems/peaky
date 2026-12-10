"""Post-merge rules: merged readings that are another trace's isotope line (synthetic)."""
import numpy as np
import pytest
import pandas as pd

from peaky.batch import isotrace as IT
from peaky.batch import ratiotest as RT

N = 300
HOURS = np.arange(N) / 10.0
CURVE = RT.NoiseCurve(a=1.0, b=0.01)
TOL = RT.Tolerance(beta=0.1, f=3.0)


MP = 179.0197262          # C5H7O7- (C5H8O7 [M-H]-): the only C/H/N/O/S anion at this mass -> 5 carbons
MR = MP + 1.0033548


def _ts(row_ratio=0.055, own13=False, files=2, tier="Candidate", parent_unknown=True, seed=3, mp=MP, base=5.0,
        parent_2x13c=None, parent_13c=None, spacing=1.0033548):
    rng = np.random.default_rng(seed)
    mr = mp + spacing
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(N):
        hp = 10 ** (base + 0.8 * np.sin(2 * np.pi * HOURS[s] / 24)) * 10 ** rng.normal(0, 0.01)
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=6 * s), iso_label=None)
        u = dict(role=None, ion_formula=None, tier=None, neutral_formula=None, adduct=None)
        rows.append(dict(b, mz=mp * (1 + rng.normal(0, 0.1) * 1e-6), height=hp,
                         role=None if parent_unknown else "M0", ion_formula=None if parent_unknown else "C5H7O7-",
                         tier=None if parent_unknown else "Assigned", neutral_formula=None, adduct=None))
        hr = row_ratio * hp * 10 ** rng.normal(0, 0.01)
        rows.append(dict(b, mz=mr * (1 + rng.normal(0, 0.1) * 1e-6), height=hr, role="M0",
                         ion_formula="C8H7N2O5S-", tier=tier, neutral_formula="C8H8N2O5S", adduct="[M-H]-"))
        if own13:
            rows.append(dict(b, **u, mz=(mr + 1.0033548), height=hr * 0.09 * 0.95))
        if parent_2x13c is not None:
            rows.append(dict(b, **u, mz=mp + 2.0067097, height=hp * parent_2x13c * 10 ** rng.normal(0, 0.01)))
        if parent_13c is not None:
            rows.append(dict(b, **u, mz=mp + 1.0033548, height=hp * parent_13c * 10 ** rng.normal(0, 0.01)))
        for q in range(5):                      # the spectrum's noise edge (its 1 % height quantile)
            rows.append(dict(b, **u, mz=150.0 + q, height=1e3))
    ts = pd.DataFrame(rows)
    merged = pd.DataFrame({"mz": [mr], "neutral_formula": ["C8H8N2O5S"], "adduct": ["[M-H]-"], "tier": [tier],
                           "n_files_winner": [files]})
    return ts, merged


def _measure(ts, merged, decoys=False):
    spec, hours = RT.spectrum_index(ts)
    return IT.measure(merged, ts, spec, HOURS, CURVE, TOL, sigma_ppm=0.2, decoys=decoys)


def test_a_13c_line_of_an_unknown_parent_is_withdrawn():
    ts, merged = _ts()
    tab, rec = _measure(ts, merged)
    w = tab[tab.action == "withdraw"]
    assert len(w) == 1 and w.spacing.iloc[0] == "13C"
    kept, gone = IT.withdraw(merged, tab)
    assert len(kept) == 0 and len(gone) == 1


def test_a_row_with_its_own_13c_line_is_kept():
    ts, merged = _ts(own13=True)
    tab, rec = _measure(ts, merged)
    assert (tab.action != "withdraw").all()


def test_a_ratio_beyond_the_physical_bound_is_kept():
    ts, merged = _ts(row_ratio=0.9)        # 90 % of the parent: no carbon count gives that
    tab, rec = _measure(ts, merged)
    assert (tab.action != "withdraw").all()


def test_an_assigned_row_in_many_files_with_an_unknown_parent_is_only_noted():
    ts, merged = _ts(files=5, tier="Assigned")
    tab, rec = _measure(ts, merged)
    assert tab.action.str.startswith("note").any() and (tab.action != "withdraw").all()


def test_unbounded_spacings_are_not_used():
    assert set(IT.SPACINGS) == {"13C", "2x13C", "15N", "18O"}


def test_decoys_switch_the_rule_off_when_they_hit():
    ts, merged = _ts()
    spec, hours = RT.spectrum_index(ts)
    tab, rec = IT.measure(merged, ts, spec, HOURS, CURVE, TOL, sigma_ppm=0.2, shifts=(0.0, 0.0071))
    assert rec["off"] and (tab.action != "withdraw").all()
    tab2, rec2 = IT.measure(merged, ts, spec, HOURS, CURVE, TOL, sigma_ppm=0.2)
    # no decoy hit, but ONE true hit over n offsets: the 95 % false-share bound is 3.0 / n
    from peaky.batch import nonanalyte as NA
    assert rec2["decoy_total"] == 0
    assert rec2["false_share_ub95"] == pytest.approx(NA.poisson_ub(0) / rec2["n_offsets"])
    assert rec2["off"] == (rec2["false_share_ub95"] > NA.FALSE_SHARE_MAX)


def test_untestable_or_failing_ratio_test_never_withdraws():
    """A flat parent (ratio test untestable) and an independent line inside the ratio
    bound (FAIL) are both kept."""
    rng = np.random.default_rng(1)
    ts, merged = _ts()
    p = ts.mz.between(MP - 0.005, MP + 0.005)
    r = ts.mz.between(MR - 0.005, MR + 0.005)
    flat = ts.copy()
    flat.loc[p, "height"] = 1e5 * 10 ** rng.normal(0, 0.01, p.sum())
    flat.loc[r, "height"] = 0.055 * 1e5 * 10 ** rng.normal(0, 0.01, r.sum())
    tab, _ = _measure(flat, merged)
    assert (tab.action != "withdraw").all() and (tab.verdict == RT.UNTESTABLE).any()
    ind = ts.copy()
    ind.loc[r, "height"] = 0.055 * 1e5 * (ind.loc[p, "height"].to_numpy() / 1e5) ** 0.5   # in bound, not proportional
    tab2, _ = _measure(ind, merged)
    assert (tab2.action != "withdraw").all() and (tab2.verdict == RT.FAIL).any()


def test_wp4_decoys_skip_real_mass_relations():
    """2x13C + 8.9 mDa is H2, 18O - 7.1 mDa is 37Cl: those offsets are not decoys. The wide
    offset set (5-60 mDa) is used, cleaned the same way."""
    from peaky.batch import nonanalyte as NA
    kept = NA.clean_offsets(IT.DECOY_DA, tuple(IT.SPACINGS.values()))
    assert 0.0089 not in kept and -0.0071 not in kept and len(kept) < len(IT.DECOY_DA)
    wide = NA.clean_offsets(NA.DECOY_DA_WIDE, tuple(IT.SPACINGS.values()))
    ts, merged = _ts()
    spec, hours = RT.spectrum_index(ts)
    tab, rec = IT.measure(merged, ts, spec, HOURS, CURVE, TOL, sigma_ppm=0.2)
    assert rec["n_offsets"] == len(wide) >= 60          # one true hit needs >= 60 clean offsets
    rel = np.asarray(NA.MASS_RELATIONS)
    for d in wide:
        for D in IT.SPACINGS.values():
            assert np.abs(D + d - rel).min() > NA.DECOY_CLEAR_DA


# ---- the carbon count from the parent's mass and mass defect; the parent's own pattern ----

def test_composition_bounds_from_mass_and_mass_defect():
    from peaky.chem import chemistry as C
    w = lambda m: 3 * 2 ** 0.5 * 0.2e-6 * m
    m = C.ion_mz("C5H8O7", "[M-H]-")
    assert IT.composition_bounds(m, "-", w(m)) == {"C": (5, 5), "N": (0, 0), "O": (7, 7), "n": 1}
    m = C.ion_mz("C10H16O", "[M+H]+")                 # a cation: the electron mass has the other sign
    assert IT.composition_bounds(m, "+", w(m))["C"] == (10, 10)
    assert IT.composition_bounds(m, "-", w(m)) is None
    m = C.ion_mz("C9H16O", "[M+NH4]+")
    assert IT.composition_bounds(m, "+", w(m)) == {"C": (9, 9), "N": (1, 1), "O": (1, 1), "n": 1}
    # a labelled nitrate cluster is only in the space of a labelled profile; the label is not natural N
    m = C.ion_mz("C10H16O4", "[M+^NO3]-")
    b = IT.composition_bounds(m, "-", w(m), labelled=True)
    assert b["C"][0] <= 10 <= b["C"][1] and b["N"][0] == 0
    # a mass no C/H/N/O/S ion has (1.6 mDa off): no bound
    assert IT.composition_bounds(179.0213, "-", w(179.0)) is None


def test_the_ratio_must_fit_the_carbon_count_the_parents_mass_allows():
    """A 15 % neighbour of a 5-carbon parent passed the post-merge bound (0.5 % .. 30 % at m/z 179);
    the mass-defect bound allows 3.3 % .. 8.1 %."""
    ts, merged = _ts(row_ratio=0.15)
    tab, rec = _measure(ts, merged)
    r = tab[tab.spacing == "13C"].iloc[0]
    assert r.action == "kept" and r.verdict == "out of bound" and r.bound_from.startswith("mass defect")
    # too few measured 13C lines in this batch: the fallback range, 1 / 1.5 .. 1.5 of natural (literals: a
    # mutated factor must fail here)
    assert r.k_lo == pytest.approx(5 * 0.010815 / 1.5) and r.k_hi == pytest.approx(5 * 0.010815 * 1.5)
    assert rec["ratio_range"]["source"].startswith("fallback") and rec["ratio_range"]["n"] < IT.RANGE_MIN_PAIRS
    ts2, merged2 = _ts(row_ratio=0.055)
    r2 = _measure(ts2, merged2)[0].iloc[0]
    assert r2.action == "withdraw" and r2.n_implied == pytest.approx(5.5, abs=0.3) and r2.pattern == "not detectable"


def test_a_parent_outside_the_composition_space_has_no_bound_and_withdraws_nothing():
    ts, merged = _ts(mp=179.0213)
    tab, rec = _measure(ts, merged)
    assert not len(tab[tab.spacing == "13C"]) and rec["true"] == 0


def test_the_parents_own_2x13c_line_must_agree_where_it_is_detectable():
    """A bright parent: the 13C reading at 5.5 % implies a 2x13C line at 0.14 % of the parent, far
    above the edge. Absent -> the neighbour is not the parent's 13C line (kept); present at that
    ratio -> withdrawn; present at 5x that ratio -> kept."""
    ts, merged = _ts(base=7.0)
    r = _measure(ts, merged)[0].iloc[0]
    assert r.pattern == "inconsistent" and r.action == "kept" and r.verdict == "parent pattern disagrees"
    n = 0.055 / (IT.R13 * IT.C13_BIAS)
    r2x = n * (n - 1) / 2 * IT.R13 ** 2
    ts, merged = _ts(base=7.0, parent_2x13c=r2x)
    r = _measure(ts, merged)[0].iloc[0]
    assert r.pattern == "consistent" and r.pattern_q == pytest.approx(1.0, abs=0.1) and r.action == "withdraw"
    for x in (0.2, 30.0):                    # far under / far over the prediction (and no own-13C exemption)
        ts, merged = _ts(base=7.0, parent_2x13c=x * r2x)
        r = _measure(ts, merged)[0].iloc[0]
        assert r.pattern == "inconsistent" and r.action == "kept" and not bool(r.own_13C), x


def test_a_2x13c_reading_needs_the_parents_13c_line_at_the_matching_carbon_count():
    n = 5.0
    k13 = n * IT.R13 * IT.C13_BIAS
    k2 = n * (n - 1) / 2 * IT.R13 ** 2
    ts, merged = _ts(base=7.0, row_ratio=k2, spacing=2.0067097, parent_13c=k13)
    t = _measure(ts, merged)[0]
    r = t[t.spacing == "2x13C"].iloc[0]
    assert r.pattern == "consistent" and r.action == "withdraw"
    ts, merged = _ts(base=7.0, row_ratio=k2, spacing=2.0067097)            # no 13C line of the parent
    t = _measure(ts, merged)[0]
    r = t[t.spacing == "2x13C"].iloc[0]
    assert r.pattern == "inconsistent" and r.action == "kept"


def test_the_slope_must_lie_in_the_batchs_two_sided_13c_range():
    """A neighbour that grows as the parent's square root (beta 0.5), inside the ratio bound: the
    symmetric tolerance |beta - 1| <= 0.7 (a batch whose bright parents compress) passes it; the
    two-sided range of the batch's 13C pairs (0.8 .. 1.7) does not. A real line (beta 1) passes both."""
    ts, merged = _ts()
    p = ts.mz.between(MP - 0.005, MP + 0.005)
    r = ts.mz.between(MR - 0.005, MR + 0.005)
    half = ts.copy()
    half.loc[r, "height"] = 0.055 * 1e5 * (half.loc[p, "height"].to_numpy() / 1e5) ** 0.5
    spec, hours = RT.spectrum_index(half)
    sym = RT.Tolerance(beta=0.7, f=1e9)             # the hourly-F clause left open: only the slope is under test
    two = RT.Tolerance(beta=0.7, f=1e9, beta_lo=0.8, beta_hi=1.7)
    t_sym, _ = IT.measure(merged, half, spec, HOURS, CURVE, sym, sigma_ppm=0.2, decoys=False)
    t_two, _ = IT.measure(merged, half, spec, HOURS, CURVE, two, sigma_ppm=0.2, decoys=False)
    assert t_sym.action.iloc[0] == "withdraw" and t_sym.beta.iloc[0] == pytest.approx(0.5, abs=0.1)
    assert t_two.action.iloc[0] == "kept" and t_two.verdict.iloc[0].startswith("slope outside")
    spec, hours = RT.spectrum_index(ts)
    assert IT.measure(merged, ts, spec, HOURS, CURVE, two, sigma_ppm=0.2, decoys=False)[0].action.iloc[0] == "withdraw"


def test_calibration_records_the_two_sided_slope_range():
    rows = [dict(beta=b, se=0.01, n_blocks=10, reliability=0.9, f_hour=1.0) for b in np.linspace(0.9, 1.7, 41)]
    tol = RT.calibrate(rows)
    assert tol.beta_lo == pytest.approx(0.92, abs=0.01) and tol.beta_hi == pytest.approx(1.68, abs=0.01)
    assert tol.beta == pytest.approx(0.68, abs=0.01) and tol.record()["beta_lo"] == round(tol.beta_lo, 4)
    assert tol.in_range(1.6, 0.01) and not tol.in_range(0.5, 0.01) and RT.Tolerance(beta=0.7).in_range(0.5, 0.01)


# ---- the read / natural range comes from the batch's own 13C lines -----------------

def _with_batch_lines(ts, q_lo, q_hi, n_ions=30, seed=8, oxy=4):
    """Add `n_ions` stamped M0 ions (C6..C35 acids), each with its 13C line read at q x natural,
    q uniform in [q_lo, q_hi]: the batch's own isotope-ratio distribution."""
    from peaky.chem import chemistry as C
    rng = np.random.default_rng(seed)
    rows = []
    sids = ts.drop_duplicates("sample_item_id")[["sample_item_id", "datetime_utc"]]
    for i in range(n_ions):
        nc = 6 + i
        f = f"C{nc}H{2 * nc}O{oxy}"
        m = C.ion_mz(f, "[M-H]-")
        ion = f"C{nc}H{2 * nc - 1}O{oxy}-"
        q = rng.uniform(q_lo, q_hi)
        for r in sids.itertuples():
            b = dict(sample_item_id=r.sample_item_id, datetime_utc=r.datetime_utc, iso_label=None)
            rows.append(dict(b, mz=m, height=1e5, role="M0", ion_formula=ion, tier="Assigned", neutral_formula=f, adduct="[M-H]-"))
            rows.append(dict(b, mz=m + 1.0033548, height=1e5 * nc * 0.010815 * q, role="iso_child", ion_formula=ion,
                             tier="Assigned", neutral_formula=f, adduct="[M-H]-"))
    return pd.concat([ts, pd.DataFrame(rows)], ignore_index=True)


def test_the_ratio_range_is_measured_on_the_batchs_own_13c_lines():
    """A fixed 1 / 1.5 floor cut true lines that read 0.66 of natural. In a batch whose own
    13C lines read 0.50-0.70 of natural, a line at 0.55 x natural of a 5-carbon parent is inside the
    range (the fallback would refuse it) and one at 1.3 x natural is outside (the fallback would take
    it). The record says where the range comes from."""
    nat = 5 * 0.010815
    ts, merged = _ts(row_ratio=0.55 * nat)
    low = _with_batch_lines(ts, 0.50, 0.70)
    tab, rec = _measure(low, merged)
    rr = rec["ratio_range"]
    assert rr["source"].startswith("batch") and rr["n"] == 30
    assert 0.50 <= rr["lo"] <= 0.53 and 0.67 <= rr["hi"] <= 0.70 and 0.55 < rr["med"] < 0.65
    r = tab[tab.neutral_formula == "C8H8N2O5S"].iloc[0]
    assert r.action == "withdraw" and r.k_lo == pytest.approx(nat * rr["lo"]) and r.k_hi == pytest.approx(nat * rr["hi"])
    assert r.n_implied == pytest.approx(0.55 * 5 / rr["med"], rel=0.02)
    assert _measure(ts, merged)[0].iloc[0].action == "kept"          # the same line under the fallback floor 0.667
    ts2, merged2 = _ts(row_ratio=1.3 * nat)
    assert _measure(ts2, merged2)[0].iloc[0].action == "withdraw"    # fallback: within 1.5x
    t2 = _measure(_with_batch_lines(ts2, 0.50, 0.70), merged2)[0]
    assert t2[t2.neutral_formula == "C8H8N2O5S"].iloc[0].verdict == "out of bound"


def test_read_range_leaves_blends_out_and_needs_twenty_lines():
    ts, merged = _ts()
    few = _with_batch_lines(ts, 0.6, 0.9, n_ions=12)
    assert _measure(few, merged)[1]["ratio_range"]["source"].startswith("fallback")
    blend = _with_batch_lines(_with_batch_lines(ts, 0.6, 0.9, n_ions=30), 4.0, 6.0, n_ions=5, seed=9, oxy=5)
    rr = _measure(blend, merged)[1]["ratio_range"]          # five more ions whose "13C line" reads 4-6x: blends, left out
    assert rr["n"] == 30 and 0.6 <= rr["lo"] and rr["hi"] <= 0.9


def test_the_read_range_never_reaches_above_natural():
    """A batch whose upper quantile is made of blends (lines reading 1.2-2.5 of natural): the upper end
    of the range stays at natural, so a neighbour at 1.3 x natural is out of bound."""
    nat = 5 * 0.010815
    ts, merged = _ts(row_ratio=1.3 * nat)
    b = _with_batch_lines(_with_batch_lines(ts, 0.6, 0.95, n_ions=24), 1.2, 2.5, n_ions=6, seed=9, oxy=5)
    tab, rec = _measure(b, merged)
    assert rec["ratio_range"]["n"] == 30 and rec["ratio_range"]["hi"] == 1.0
    assert rec["ratio_range"]["source"].startswith("batch")
    assert tab[tab.neutral_formula == "C8H8N2O5S"].iloc[0].verdict == "out of bound"


def test_a_labelled_nitrogen_comes_as_nitrate_in_the_composition_space():
    """Mutant killer: C8H14(15N)O2- (a labelled N with two oxygens) is not in the space of a 15N-nitrate
    batch; C8H14(15N)O3- is."""
    w = 2e-4
    atoms = lambda o: 8 * IT._M["C"] + 14 * IT._M["H"] + IT._M["^N"] + o * IT._M["O"]
    b2 = IT.composition_bounds(atoms(2) + IT._M_E, "-", w, labelled=True)
    b3 = IT.composition_bounds(atoms(3) + IT._M_E, "-", w, labelled=True)
    assert b3 is not None and b3["C"][0] <= 8 <= b3["C"][1]
    assert b2 is None or not (b2["C"][0] <= 8 <= b2["C"][1])


def test_finish_reads_this_runs_withdrawals_and_a_stale_table_is_removed(tmp_path):
    """r3.finish labels the peaks of the readings `after_merge` withdrew in THIS run (it reads
    tables/r3_withdrawals.csv); a run in which the rule does not run removes an old table, so nothing
    stale is ever labelled."""
    from peaky.batch import r3 as R3
    assert R3.withdrawn_readings(str(tmp_path)) is None
    t = pd.DataFrame([dict(neutral_formula="C8H8N2O5S", adduct="[M-H]-", mz=243.008, spacing="13C", parent_mz=242.0046,
                           parent_ion=np.nan, k=0.048, action="withdraw"),
                      dict(neutral_formula="C7H8O4", adduct="[M-H]-", mz=155.03, spacing="13C", parent_mz=154.03,
                           parent_ion=np.nan, k=0.05, action="kept"),
                      dict(neutral_formula="C9H8O4", adduct="[M-H]-", mz=179.03, spacing="13C", parent_mz=178.03,
                           parent_ion=np.nan, k=0.05, action="note (rule off in this batch: decoy rate)")])
    t.to_csv(tmp_path / "r3_withdrawals.csv", index=False)
    w = R3.withdrawn_readings(str(tmp_path))
    assert list(w.neutral_formula) == ["C8H8N2O5S"]                 # only what was withdrawn; notes are not
    pd.DataFrame({"sample_item_id": ["s1"], "mz": [243.008], "neutral_formula": ["C8H8N2O5S"],
                  "adduct": ["[M-H]-"]}).to_csv(tmp_path / "r3_withdrawn_peaks.csv", index=False)
    assert len(R3.withdrawn_peaks(str(tmp_path))) == 1
    res_m = R3.after_merge({"merged": None}, None, str(tmp_path), orbitrap=False, log=lambda *a: None)
    assert not (tmp_path / "r3_withdrawals.csv").exists() and R3.withdrawn_readings(str(tmp_path)) is None
    res_m = R3.after_merge({"merged": None}, None, str(tmp_path), orbitrap=False, log=lambda *a: None)
    assert not (tmp_path / "r3_withdrawals.csv").exists() and R3.withdrawn_readings(str(tmp_path)) is None
    assert not (tmp_path / "r3_withdrawn_peaks.csv").exists() and R3.withdrawn_peaks(str(tmp_path)) is None


# ---- X3 reads the height model; the withdrawal keeps the batch-wide range --------------

def test_range_at_falls_back_without_a_height_model():
    from peaky.batch import isotrace as IT
    fb = {"model": "fallback", "lo": 1 / 1.5, "med": 0.92, "hi": 1.5}
    assert IT.range_at(fb, 1e4) == (fb["lo"], fb["med"], fb["hi"]) and IT.range_at(None, 1e4)[1] == IT.C13_BIAS


def test_a_labelled_nitrogen_comes_as_nitrate_in_the_composition_space():
    """Mutant killer: C8H14(15N)O2- (a labelled N with two oxygens) is not in the space of a 15N-nitrate
    batch; C8H14(15N)O3- is."""
    w = 2e-4
    atoms = lambda o: 8 * IT._M["C"] + 14 * IT._M["H"] + IT._M["^N"] + o * IT._M["O"]
    b2 = IT.composition_bounds(atoms(2) + IT._M_E, "-", w, labelled=True)
    b3 = IT.composition_bounds(atoms(3) + IT._M_E, "-", w, labelled=True)
    assert b3 is not None and b3["C"][0] <= 8 <= b3["C"][1]
    assert b2 is None or not (b2["C"][0] <= 8 <= b2["C"][1])


def test_finish_reads_this_runs_withdrawals_and_a_stale_table_is_removed(tmp_path):
    """r3.finish labels the peaks of the readings `after_merge` withdrew in THIS run (it reads
    tables/r3_withdrawals.csv); a run in which the rule does not run removes an old table, so nothing
    stale is ever labelled."""
    from peaky.batch import r3 as R3
    assert R3.withdrawn_readings(str(tmp_path)) is None
    t = pd.DataFrame([dict(neutral_formula="C8H8N2O5S", adduct="[M-H]-", mz=243.008, spacing="13C", parent_mz=242.0046,
                           parent_ion=np.nan, k=0.048, action="withdraw"),
                      dict(neutral_formula="C7H8O4", adduct="[M-H]-", mz=155.03, spacing="13C", parent_mz=154.03,
                           parent_ion=np.nan, k=0.05, action="kept"),
                      dict(neutral_formula="C9H8O4", adduct="[M-H]-", mz=179.03, spacing="13C", parent_mz=178.03,
                           parent_ion=np.nan, k=0.05, action="note (rule off in this batch: decoy rate)")])
    t.to_csv(tmp_path / "r3_withdrawals.csv", index=False)
    w = R3.withdrawn_readings(str(tmp_path))
    assert list(w.neutral_formula) == ["C8H8N2O5S"]                 # only what was withdrawn; notes are not
    pd.DataFrame({"sample_item_id": ["s1"], "mz": [243.008], "neutral_formula": ["C8H8N2O5S"],
                  "adduct": ["[M-H]-"]}).to_csv(tmp_path / "r3_withdrawn_peaks.csv", index=False)
    assert len(R3.withdrawn_peaks(str(tmp_path))) == 1
    res_m = R3.after_merge({"merged": None}, None, str(tmp_path), orbitrap=False, log=lambda *a: None)
    assert not (tmp_path / "r3_withdrawals.csv").exists() and R3.withdrawn_readings(str(tmp_path)) is None
    assert not (tmp_path / "r3_withdrawn_peaks.csv").exists() and R3.withdrawn_peaks(str(tmp_path)) is None
