"""Post-merge rules: the batch non-analyte library and the labelling of unknown peaks (synthetic)."""
import numpy as np
import pandas as pd
import pytest

from peaky.batch import nonanalyte as NA
from peaky.batch import ratiotest as RT
from peaky.chem import reagents as RG
from peaky.chem.resolution import Resolution

RES = Resolution.from_r(200000)


# ---- the library ---------------------------------------------------------------------

@pytest.mark.parametrize("label,mz", [("15NO3-", 62.98540), ("H15NO3.15NO3-", 126.97808),
                                      ("CO3-.(H15NO3)", 123.97797), ("H15NO4-", 79.98814)])
def test_nitrate_library_masses(label, mz):
    e = {x["label"]: x for x in RG.batch_library("NO3_15N")}[label]
    assert e["mz"] == pytest.approx(mz, abs=2e-5)


def test_library_classes_and_exclusions():
    lib15 = RG.batch_library("NO3_15N")
    basis = {e["label"]: e["basis"] for e in lib15}
    assert basis["15NO3-"] == RG.BASIS_ADDED and basis["CO3-."] == RG.BASIS_SOURCE
    # the 14N reagent analogues stay analyte readings: never in the library
    forms = {e["ion_formula"] for e in lib15} | {e["ion_formula"] for e in RG.batch_library("NO3")}
    assert not ({"NO3-", "HN2O6-", "HN^NO6-", "HN2O5-"} & forms)
    ez = {e["label"]: e["basis"] for e in RG.batch_library("EasyIC")}
    assert ez["[C16H10]+. (fluoranthene)"] == RG.BASIS_ADDED
    assert ez["[NO]+ (air plasma)"] == RG.BASIS_SUSPECTED
    assert any("urea crossover" in k and v == RG.BASIS_SOURCE for k, v in ez.items())
    assert RG.reagent_class("15NO3-", "NO3_15N") == RG.BASIS_ADDED
    assert RG.batch_library("Br") == []


def test_ion_formula_strings_match_the_source_ion_stamp():
    """C.format_formula(...) + sign, as batch/source_ions writes them (CO3- and HCO3- collapse)."""
    f = {e["label"]: e["ion_formula"] for e in RG.batch_library("NO3")}
    assert f["CO3-."] == "CO3-" and f["HCO3-"] == "CHO3-" and f["O2-.(H2O)"] == "H2O3-"


def test_admission_no_closed_shell_chno_reading_except_hco3():
    """Every library anion is a radical, carries 15N, or is HCO3- (named exception: a
    committed reading keeps its reading; the batch rule only labels unknown peaks)."""
    from peaky.chem import chemistry as C
    for e in RG.batch_library("NO3_15N") + RG.batch_library("NO3"):
        d = C.parse_formula(e["ion_formula"].rstrip("-"))
        electrons = d.get("H", 0) + 6 * d.get("C", 0) + 7 * (d.get("N", 0) + d.get("^N", 0)) + 8 * d.get("O", 0) + 1
        radical = electrons % 2 == 1
        # named exceptions: HCO3- and H2CO3.NO3- are also the [M-H]- / [M+NO3]- readings of H2CO3 (a
        # committed reading keeps it; the batch rule only labels unknown peaks); CO3-.(HNO3) is a radical
        assert radical or d.get("^N", 0) > 0 or e["label"] in ("HCO3-", "H2CO3.NO3-", "CO3-.(HNO3)"), e["label"]


def test_per_file_library_unchanged():
    """The per-file entry point is untouched: no nitrate key there."""
    assert RG.build_library("NO3_15N") == [] and RG.reagent_for_adducts(["[M+^NO3]-", "[M-H]-"]) is None


# ---- the labelling -------------------------------------------------------------------

def _ts(n=60, with_twin=True, twin_x=1.0, reading_twin=False, dimer_out=False):
    rng = np.random.default_rng(1)
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(n):
        h = 1e6 * 10 ** rng.normal(0, 0.1)
        base = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=10 * s), tier=None,
                    ion_formula=None, iso_label=None, neutral_formula=None, adduct=None)
        rows.append(dict(base, mz=62.98540, height=h, role=None))                    # 15NO3-, unknown
        rows.append(dict(base, mz=62.98540 + 2.004246, height=h * 0.0062, role=None))  # its 18O line
        if with_twin:
            r = dict(base, mz=62.98540 - 0.997035, height=h * 0.012 * twin_x, role="M0" if reading_twin else None)
            if reading_twin:
                r.update(ion_formula="NO3-", tier="Assigned", neutral_formula="HNO3", adduct="[M-H]-")
            rows.append(r)
        rows.append(dict(base, mz=100.0 + 1e-6 * s, height=5e3, role="M0", ion_formula="C4H4O3-", tier="Assigned"))
        rows.append(dict(base, mz=150.0, height=3e3, role=None))                      # an unrelated unknown
    return pd.DataFrame(rows)


def _label(ts, profile="NO3_15N"):
    spec, hours = RT.spectrum_index(ts)
    return NA.label(ts, profile, spec, len(hours), resolution=RES, hours=hours)


def test_library_ion_its_isotope_line_and_the_impurity_twin_are_labelled():
    ts = _ts()
    out, tab, rec = _label(ts)
    o = out.set_index(out.mz.round(4))["origin"]
    assert (out.loc[out.mz.round(4) == 62.9854, "origin_basis"] == RG.BASIS_ADDED).all()
    assert (out.loc[(out.mz - 64.9896).abs() < 1e-3, "origin"] == "isotopologue").all()
    assert (out.loc[(out.mz - 61.9884).abs() < 1e-3, "origin_rule"] == "14N impurity twin").all()
    assert out.loc[out.mz == 150.0, "origin"].isna().all()
    for c in ("role", "ion_formula", "tier", "iso_label"):
        pd.testing.assert_series_equal(out[c], ts[c])
    assert rec["impurity_f"]["f"] == pytest.approx(0.012, rel=0.1)
    lib = [v for k, v in rec["rules"].items() if k.startswith(("library", "14N"))]
    assert "false_share_ub95" not in rec["rules"].get("line-shape satellite", {})
    assert len(lib) == 3 and all(sum(v["decoy_hits"]) == 0 and v["n_offsets"] >= 8 for v in lib)
    assert all(v["false_share_ub95"] is None or v["false_share_ub95"] > 0 for v in lib)


def test_twin_that_is_a_reading_is_annotated_not_relabelled():
    ts = _ts(reading_twin=True)
    out, tab, rec = _label(ts)
    tw = tab[tab.rule == "14N impurity twin"].iloc[0]
    assert tw.status.startswith("reading kept")
    assert out.loc[(out.mz - 61.9884).abs() < 1e-3, "origin"].isna().all()
    assert out.loc[(out.mz - 61.9884).abs() < 1e-3, "role"].eq("M0").all()


def test_twin_at_five_times_the_impurity_ratio_is_not_labelled():
    ts = _ts(twin_x=5.0)
    spec, hours = RT.spectrum_index(ts)
    st = NA.Stamp(ts, spec, len(hours), RES)
    props = NA.impurity_twins(st, RG.batch_library("NO3_15N"), 0.012)
    tw = [p for p in props if p["label"] == "15NO3- 14N twin"][0]
    assert not tw["accepted"]


def _urea_out_of_window(ratio_x=1.0):
    """(urea)2H+ below the window; its 13C and 15N lines in the window."""
    rng = np.random.default_rng(2)
    par = 121.07200
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(60):
        h = 1e7 * 10 ** rng.normal(0, 0.1)
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=10 * s), tier=None,
                 ion_formula=None, iso_label=None, neutral_formula=None, adduct=None, role=None)
        rows.append(dict(b, mz=par + 1.003355, height=h * 0.0216))
        rows.append(dict(b, mz=par + 0.997035, height=h * 0.0146 * ratio_x))
        rows.append(dict(b, mz=300.0, height=1e4, role="M0", ion_formula="C15H24O4+", tier="Assigned"))
    return pd.DataFrame(rows)


def test_out_of_window_parent_pair_at_the_right_ratio_is_labelled():
    out, tab, rec = _label(_urea_out_of_window(), profile="Ur")
    lab = out[out.origin.notna()]
    assert set(lab.mz.round(3)) == {122.069, 122.075}
    assert (lab.origin == "isotopologue").all()


def test_out_of_window_pair_at_a_wrong_ratio_is_not_labelled():
    out, tab, rec = _label(_urea_out_of_window(ratio_x=3.0), profile="Ur")
    assert out.origin.isna().all()


def test_no_library_profile_labels_nothing():
    ts = _ts()
    out, tab, rec = _label(ts, profile="Br")
    assert out.origin.isna().all() and len(tab) == 0


# ---- side bands and harmonics ---------------------------------------------------------

def _orbi_series(extra, n=200, seed=5, background=0):
    """A bright parent at 300.0 varying over two decades, plus `extra` lines:
    [(mz, height_fn(hp, rng))]."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(n):
        hp = 10 ** (6 + np.sin(s / 15.0)) * 10 ** rng.normal(0, 0.02)
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=10 * s), tier="Assigned",
                 ion_formula="C15H24O6-", iso_label=None, neutral_formula=None, adduct=None, role="M0")
        rows.append(dict(b, mz=300.0 * (1 + rng.normal(0, 0.1) * 1e-6), height=hp))
        for m, fn in extra:
            rows.append(dict(b, mz=m * (1 + rng.normal(0, 0.1) * 1e-6), height=fn(hp, rng), role=None, tier=None,
                             ion_formula=None))
        rows.append(dict(b, mz=20.0, height=10.0, role=None, tier=None, ion_formula=None))   # scan start + edge
        for q in range(background):       # flat stamped ions: the batch's common mode (ion load) is flat
            rows.append(dict(b, mz=400.0 + 7.0 * q, height=1e5 * 10 ** rng.normal(0, 0.01),
                             ion_formula=f"C{20 + q}H30O5-"))
            rows.append(dict(b, mz=21.0 + q, height=10.0, role=None, tier=None, ion_formula=None))   # the noise edge
    return pd.DataFrame(rows)


def _label_wp2(ts, decoys=False):
    spec, hours = RT.spectrum_index(ts)
    return NA.label(ts, "none", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2,
                    rules=("side band", "harmonic"), curve=RT.NoiseCurve(a=1.0, b=0.01),
                    tol=RT.Tolerance(beta=0.1, f=3.0), decoys=decoys)


def test_a_symmetric_pair_is_a_side_band_and_a_lopsided_one_is_not():
    k = lambda hp, rng: 1e-3 * hp * 10 ** rng.normal(0, 0.02)
    out, tab, rec = _label_wp2(_orbi_series([(300.05, k), (299.95, k)]))
    assert (out.loc[(out.mz - 300.05).abs() < 1e-3, "origin_basis"] == "side band").all()
    assert (out.loc[(out.mz - 299.95).abs() < 1e-3, "origin_basis"] == "side band").all()
    out2, _, _ = _label_wp2(_orbi_series([(300.05, k), (299.953, k)]))      # mirror 10 ppm off
    assert out2.origin.isna().all()


def test_harmonic_at_m_over_nine_is_labelled_and_m_over_two_is_not():
    pw = lambda hp, rng: 1e-6 * hp ** 1.4 * 10 ** rng.normal(0, 0.02)
    out, tab, rec = _label_wp2(_orbi_series([(300.0 / 9, pw), (300.0 / 2, pw)]))
    assert (out.loc[(out.mz - 300.0 / 9).abs() < 1e-3, "origin_basis"] == "harmonic n=3").all()
    assert out.loc[(out.mz - 150.0).abs() < 1e-3, "origin"].isna().all()


def test_wp2_is_off_without_an_orbitrap_width_model():
    k = lambda hp, rng: 1e-3 * hp
    ts = _orbi_series([(300.05, k), (299.95, k)])
    spec, hours = RT.spectrum_index(ts)
    out, tab, rec = NA.label(ts, "none", spec, len(hours), resolution=Resolution.from_r(9000), hours=hours,
                             rules=("side band", "harmonic"))
    assert out.origin.isna().all() and "side band" not in rec["rules"]


def test_source_ion_set_and_strings_match_the_source_ion_stamp():
    """The 14N profile's source ions include source_ions.py's H2CO3.NO3- (CH2NO6-), and
    every name of that module present here carries the same ion formula string."""
    from peaky.chem import chemistry as C
    names = {"O2": "O2-.", "H2O3": "O2-.(H2O)", "O3": "O3-.", "CO3": "CO3-.", "HCO3": "HCO3-", "H2CNO6": "H2CO3.NO3-"}
    lib = {e["label"]: e["ion_formula"] for e in RG.batch_library("NO3")}
    for comp, label in names.items():
        assert lib[label] == C.format_formula(C.parse_formula(comp)) + "-"


# ---- invariants and gates ---------------------------------------------------------

def test_stamped_readings_are_never_relabelled_but_an_artifact_stamp_takes_the_reagent_class():
    """An M0, iso_child or reagent stamp on a library line keeps no origin; an 'artifact'
    stamp (a per-file ringing flag on the reagent's own line) gets the reagent class."""
    for role, expect in (("M0", None), ("iso_child", None), ("reagent", None), ("artifact", "reagent")):
        ts = _ts(with_twin=False)
        k = (ts.mz - 62.98540).abs() < 1e-6
        ts.loc[k, "role"] = role
        if role in ("M0", "iso_child"):
            ts.loc[k, "ion_formula"] = "^NO3-"
        out, tab, rec = _label(ts)
        got = out.loc[k, "origin"]
        assert (got.isna().all() if expect is None else (got == expect).all()), role
        pd.testing.assert_series_equal(out["role"], ts["role"])


def test_library_rules_switch_off_when_their_decoys_hit():
    """One line at a decoy offset of the only library ion -> 1 hit over 16 offsets
    > 1 % of 1 true hit: the library rule is off and its labels withdrawn."""
    ts = _ts(with_twin=False)
    d = NA.clean_offsets(NA.DECOY_DA_WIDE, (0.0, 0.9970349, 1.0033548, 2.0042458, 1.0042169, 1.0062767))[0]
    extra = ts[(ts.mz - 62.98540).abs() < 1e-6].assign(mz=62.98540 + d)
    out, tab, rec = _label(pd.concat([ts, extra], ignore_index=True))
    r = rec["rules"]["library"]
    assert r["true"] == 1 and sum(r["decoy_hits"]) >= 1 and r["off"]
    assert out.loc[(out.mz - 62.98540).abs() < 1e-6, "origin"].isna().all()


def test_library_basis_classes():
    """The uronium reagent is the added reagent; urea on a 15N-ammonium source is a
    source ion (crossover); the 15N-ammonium clusters are the added reagent."""
    assert {e["basis"] for e in RG.batch_library("Ur")} == {RG.BASIS_ADDED}
    nh = RG.batch_library("NH4_15N")
    assert all(e["basis"] == RG.BASIS_SOURCE for e in nh if "urea crossover" in e["label"])
    assert any(e["basis"] == RG.BASIS_ADDED for e in nh if "^N" in e["ion_formula"])


def _two_ion_ts(r15=0.006, sat15=True, n=80, seed=12):
    """15NO3- (its 18O line 3x high when `sat15`: saturated) whose 14N twin -- a 14NO3- READING -- sits
    at ratio `r15`, and H15NO3.15NO3- unsaturated with twin ratio 0.012 per 15N."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(n):
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=10 * s), tier=None,
                 ion_formula=None, iso_label=None, neutral_formula=None, adduct=None, role=None)
        h1 = 1e7 * 10 ** rng.normal(0, 0.05)
        h2 = 5e6 * 10 ** rng.normal(0, 0.05)
        rows.append(dict(b, mz=62.98540, height=h1))
        rows.append(dict(b, mz=62.98540 + 2.004246, height=h1 * 0.0062 * (3.0 if sat15 else 1.0)))
        rows.append(dict(b, mz=62.98540 - 0.997035, height=h1 * r15 * 10 ** rng.normal(0, 0.005), role="M0",
                         tier="Assigned", ion_formula="NO3-", neutral_formula="HNO3", adduct="[M-H]-"))
        rows.append(dict(b, mz=126.97808, height=h2))
        rows.append(dict(b, mz=126.97808 + 2.004246, height=h2 * 0.0123))
        rows.append(dict(b, mz=126.97808 - 0.997035, height=h2 * 2 * 0.012 * 10 ** rng.normal(0, 0.005)))
    return pd.DataFrame(rows)


def _stamp_two(**kw):
    ts = _two_ion_ts(**kw)
    spec, hours = RT.spectrum_index(ts)
    return NA.Stamp(ts, spec, len(hours), RES), RG.batch_library("NO3_15N")


def test_impurity_f_skips_a_saturated_parent():
    """The saturated 15NO3- pair has the LOWEST twin ratio (0.006) but f comes from the
    unsaturated dimer (0.012)."""
    st, lib = _stamp_two()
    f, src, rows = NA.impurity_f(st, lib)
    assert f == pytest.approx(0.012, rel=0.1) and "H15NO3.15NO3-" in src
    assert {r["label"]: r["saturated"] for r in rows} == {"15NO3-": True, "H15NO3.15NO3-": False}


def test_a_twin_readings_impurity_share_never_uses_its_own_pair_and_is_clipped():
    """Both ions unsaturated, the 15NO3- pair lowest (0.010): the 14NO3- share is
    measured with the dimer's f -- raw 0.012 / 0.010 = 1.2 (its own pair would give ~1.0) -- and
    reported clipped to 1 with the reason."""
    st, lib = _stamp_two(r15=0.010, sat15=False)
    tw = [p for p in NA.impurity_twins(st, lib, 0.010) if p["label"] == "15NO3- 14N twin"][0]
    assert tw["impurity_share_raw"] == pytest.approx(1.2, rel=0.05)
    assert tw["impurity_share"] == 1.0 and "f differ" in tw["note"]



# ---- the decoy gate (first principles) --------------------------------------------------------

def test_poisson_bound_values():
    assert NA.poisson_ub(0) == pytest.approx(2.9957, abs=1e-3)
    assert NA.poisson_ub(1) == pytest.approx(4.7439, abs=1e-3)
    assert NA.poisson_ub(2) == pytest.approx(6.2958, abs=1e-3)


@pytest.mark.parametrize("dh,T,accepted,ub", [
    ([0] * 82, 1, True, 2.9957 / 82),        # one true hit, clean decoys over many offsets
    ([0] * 16, 1, False, 2.9957 / 16),       # ... over too few offsets: not shown <= 5 %
    ([1] + [0] * 15, 5, False, 4.7439 / 16 / 5),
    ([1] + [0] * 15, 6, True, 4.7439 / 16 / 6),
    ([1] + [0] * 81, 7, True, 4.7439 / 82 / 7),   # a stray decoy hit does not kill a rule with a large excess
    ([2, 1, 2] + [0] * 13, 100, True, 10.5130 / 16 / 100),
    ([2, 1, 2] + [0] * 13, 10, False, 10.5130 / 16 / 10),
])
def test_gate_accepts_when_the_95pc_false_share_bound_is_at_most_5pc(dh, T, accepted, ub):
    g = NA.gate_record(dh, T)
    assert g["false_share_ub95"] == pytest.approx(ub, rel=1e-3)
    assert (not g["off"]) == accepted
    assert g["lambda"] == pytest.approx(sum(dh) / len(dh)) and g["expected_false"] == g["lambda"]
    assert g["verdict"].startswith("accepted" if accepted else "rejected")


def test_gate_without_decoys_or_true_hits():
    assert not NA.gate_record([], 5)["off"]
    g = NA.gate_record([3, 3], 0)
    assert not g["off"] and g["verdict"] == "no true hits" and g["false_share_ub95"] is None


# ---- line-shape satellites, per-parent gates, one-sided side bands ------------------------

def _two_parents(extra_a=(), extra_b=(), n=200, seed=11, flat=True, junk=0, junk_a=0, junk_b=0, b_reading=()):
    """Two bright parents A (m/z 300, an M0 reading) and B (m/z 500, unknown), AGC-flat by default,
    with satellites given in LINE WIDTHS: extra_x = [(x, relative height)]. `junk` unrelated unknown
    traces are scattered over +-8 Da around A."""
    rng = np.random.default_rng(seed)
    fa, fb = 300.0 / RES.r_at(300.0), 500.0 / RES.r_at(500.0)
    jm = 300.0 + rng.uniform(-8.0, 8.0, junk)
    # unrelated unknown lines INSIDE a parent's own window (random offsets 1.5-150 line widths, 0.03-0.3 % of it)
    ja = [(x, r) for x, r in zip(rng.uniform(1.5, 150, junk_a) * rng.choice([-1, 1], junk_a), 10 ** rng.uniform(-3.5, -2.5, junk_a))]
    jb = [(x, r) for x, r in zip(rng.uniform(1.5, 150, junk_b) * rng.choice([-1, 1], junk_b), 10 ** rng.uniform(-3.5, -2.5, junk_b))]
    extra_a, extra_b = list(extra_a) + ja, list(extra_b) + jb
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(n):
        ha = (1e7 * 10 ** rng.normal(0, 0.01)) if flat else 10 ** (6 + np.sin(s / 15.0)) * 10 ** rng.normal(0, 0.02)
        hb = 5e6 * 10 ** rng.normal(0, 0.01)
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=10 * s), tier=None, ion_formula=None,
                 iso_label=None, neutral_formula=None, adduct=None, role=None)
        j = lambda m: m * (1 + rng.normal(0, 0.05) * 1e-6)
        rows.append(dict(b, mz=j(300.0), height=ha, role="M0", tier="Assigned", ion_formula="C15H24O6-"))
        rows.append(dict(b, mz=j(500.0), height=hb))
        for x, r in extra_a:
            rows.append(dict(b, mz=j(300.0 + x * fa), height=r * ha * 10 ** rng.normal(0, 0.03)))
        for x, r in extra_b:
            rows.append(dict(b, mz=j(500.0 + x * fb), height=r * hb * 10 ** rng.normal(0, 0.03)))
        for x, r in b_reading:             # a stamped READING beside B (it must never witness)
            rows.append(dict(b, mz=j(500.0 + x * fb), height=r * hb * 10 ** rng.normal(0, 0.03), role="M0",
                             tier="Candidate", ion_formula="C20H30O14-"))
        for m in jm:
            rows.append(dict(b, mz=j(m), height=2e4 * 10 ** rng.normal(0, 0.03)))
        rows.append(dict(b, mz=20.0, height=10.0))
        rows.append(dict(b, mz=600.0, height=10.0))
    return pd.DataFrame(rows), fa, fb


def _label_t2(ts, rules=("line-shape satellite", "side band", "one-sided side band"), decoys=True):
    spec, hours = RT.spectrum_index(ts)
    return NA.label(ts, "none", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2, rules=rules,
                    curve=RT.NoiseCurve(a=1.0, b=0.01), tol=RT.Tolerance(beta=0.1, f=3.0), decoys=decoys)


def _basis_at(out, m):
    return set(out.loc[(out.mz - m).abs() < 2e-4, "origin_basis"].astype(object).where(lambda v: v.notna(), None))


def _xb(x, fa, fb):
    """The offset about B (m/z 500), in B's line widths, that is the SAME frequency offset as x line
    widths about A (m/z 300): dm / m^1.5 equal."""
    return x * (fa / 300.0 ** 1.5) / (fb / 500.0 ** 1.5)


def _ls(ts):
    out, tab, rec = _label_t2(ts, rules=("line-shape satellite",))
    return out, rec["rules"]["line-shape satellite"]


def test_a_line_shape_satellite_needs_its_mirror_and_the_frequency_lattice():
    """Around a FLAT parent (nothing to co-vary with). Labelled: a pair mirror-symmetric to 0.05 line
    widths whose frequency offset dm / m^1.5 is also occupied at the OTHER parent (either sign, same
    relative height). Not labelled: a mirror pair nobody shares (no lattice), a shared offset with no
    mirror (the clause of the first version that could not be bounded), a lone line."""
    fa, fb = 300.0 / RES.r_at(300.0), 500.0 / RES.r_at(500.0)
    ts, fa, fb = _two_parents(extra_a=[(-8.0, 1e-3), (8.04, 6e-4), (30.0, 1e-3), (-30.0, 1e-3), (5.0, 2e-3), (-12.0, 1e-3)],
                              extra_b=[(_xb(8.0, fa, fb), 1.2e-3), (_xb(5.0, fa, fb), 2e-3)])
    out, g = _ls(ts)
    assert g["verdict"] == "accepted" and g["parents_accepted"] == ["300.0000"] and g["true"] == 2
    for m in (300.0 - 8.0 * fa, 300.0 + 8.04 * fa):
        assert _basis_at(out, m) == {"line-shape satellite"}, m
    for m in (300.0 + 30.0 * fa, 300.0 - 30.0 * fa,          # a mirror pair on no lattice
              300.0 + 5.0 * fa, 500.0 + _xb(5.0, fa, fb) * fb,   # the same offset at both parents, no mirror
              500.0 + _xb(8.0, fa, fb) * fb, 300.0 - 12.0 * fa):
        assert _basis_at(out, m) == {None}, m
    assert out.loc[out.role.notna(), "origin"].isna().all()            # the parents' readings are untouched
    pd.testing.assert_series_equal(out["role"], ts["role"])


def test_line_shape_gate_record_says_what_it_measures():
    """No decoy field: the gate is a bound from the unconfirmed candidates of the parent's own window
    times the coverage, and the record carries the exponent scan of the lattice."""
    fa, fb = 300.0 / RES.r_at(300.0), 500.0 / RES.r_at(500.0)
    ts, fa, fb = _two_parents(extra_a=[(-8.0, 1e-3), (8.04, 6e-4), (40.0, 1e-3)], extra_b=[(_xb(8.0, fa, fb), 1e-3)])
    out, g = _ls(ts)
    assert not any(k.startswith("decoy") or k in ("lambda", "false_share_ub95", "n_offsets") for k in g)
    assert "not a decoy rate" in g["null"]
    pa = g["per_parent"]["300.0000"]
    assert pa["true"] == 2 and pa["candidates"] == 3 and pa["unconfirmed"] == 1 and 0 < pa["coverage"] < 0.01
    assert pa["expected_false_max"] == pytest.approx(pa["coverage"] * 1 / (1 - pa["coverage"]))
    assert g["false_share_max"] == pytest.approx(pa["expected_false_max"] / 2) and g["false_share_max"] <= 0.05
    assert set(g["lattice"]["exponent_scan"]) == {"1.40", "1.45", "1.50", "1.55", "1.60"}
    assert g["lattice"]["exponent_scan"]["1.50"] == 2 and g["lattice"]["exponent_scan"]["1.40"] == 0


def test_the_lattice_is_a_frequency_lattice_exponent_three_halves():
    """The same offset in LINE WIDTHS at both parents is not the same frequency offset when the width
    model's exponent is not 1.5: the match is made in dm / m^1.5."""
    fa, fb = 300.0 / RES.r_at(300.0), 500.0 / RES.r_at(500.0)
    xb = _xb(40.0, fa, fb)
    ts, _, _ = _two_parents(extra_a=[(-40.0, 1e-3), (40.0, 1e-3)], extra_b=[(xb * 1.02, 1e-3)])   # 2 % off in frequency
    assert _ls(ts)[1]["true"] == 0
    ts, _, _ = _two_parents(extra_a=[(-40.0, 1e-3), (40.0, 1e-3)], extra_b=[(xb, 1e-3)])
    assert _ls(ts)[1]["true"] == 2


def test_a_periodic_comb_of_one_parent_is_its_own_lattice():
    """Four mirror pairs one period apart (the far comb of a saturated parent, not replicated at a
    weaker one): labelled without a second parent. Three pairs are no comb."""
    teeth = [20.0, 21.03, 22.06, 23.09]
    pairs = lambda tt: [(sg * t, 1e-4) for t in tt for sg in (1, -1)]
    out, g = _ls(_two_parents(extra_a=pairs(teeth))[0])
    assert g["true"] == 8 and g["per_parent"]["300.0000"]["comb_teeth"] == 4
    assert g["per_parent"]["300.0000"]["comb_period_fwhm"] == pytest.approx(1.03, abs=0.02)
    out, g = _ls(_two_parents(extra_a=pairs(teeth[:3]))[0])
    assert g["true"] == 0 and out.origin.isna().all()
    out, g = _ls(_two_parents(extra_a=pairs([20.0, 21.03, 22.06, 23.09 + 0.4]))[0])      # the 4th off the period
    assert g["true"] == 0


def test_line_shape_tolerances_position_and_relative_height():
    """Mutant killers. A mirror 0.3 line widths off is no pair. A pair at 3 % of its parent is no
    satellite (the 1 % cap; 5 % would take it). The witness at the other parent must have the same
    relative height within 3x (8x: no; 2x: yes). A stamped READING at the other parent never witnesses."""
    fa, fb = 300.0 / RES.r_at(300.0), 500.0 / RES.r_at(500.0)
    xb = _xb(8.0, fa, fb)
    pair = [(-8.0, 1e-3), (8.04, 1e-3)]
    assert _ls(_two_parents(extra_a=pair, extra_b=[(xb, 1e-3)])[0])[1]["true"] == 2                 # the positive control
    assert _ls(_two_parents(extra_a=[(-8.0, 1e-3), (8.3, 1e-3)], extra_b=[(xb, 1e-3)])[0])[1]["true"] == 0
    assert _ls(_two_parents(extra_a=[(-8.0, 3e-2), (8.04, 3e-2)], extra_b=[(xb, 3e-2)])[0])[1]["true"] == 0
    assert _ls(_two_parents(extra_a=[(-8.0, 3e-2), (8.04, 3e-2)], extra_b=[(xb, 5e-3)])[0])[1]["true"] == 0
    assert _ls(_two_parents(extra_a=pair, extra_b=[(xb, 8e-3)])[0])[1]["true"] == 0
    assert _ls(_two_parents(extra_a=pair, extra_b=[(xb, 2e-3)])[0])[1]["true"] == 2
    assert _ls(_two_parents(extra_a=pair, b_reading=[(xb, 1e-3)])[0])[1]["true"] == 0
    # the inner bound: a pair at +-1.0 line widths is the parent's own line, not a satellite
    assert _ls(_two_parents(extra_a=[(-1.0, 1e-3), (1.0, 1e-3)], extra_b=[(_xb(1.0, fa, fb), 1e-3)])[0])[1]["true"] == 0


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_unrelated_lines_inside_one_window_are_not_labelled(seed):
    """A counter-example: no artefact at all, 80 unrelated unknown lines at random offsets
    inside ONE parent's own window. The first version labelled ~5 of them per run through chance
    mirror pairs and its displaced-window gate said 'accepted' (bound 1.25 %; true false share 100 %).
    A chance mirror pair sits on no lattice: nothing is labelled, nothing is accepted."""
    ts, _, _ = _two_parents(junk_a=80, n=40, seed=seed)
    out, g = _ls(ts)
    assert out.origin.isna().all() and g["true"] == 0 and not g["parents_accepted"]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_unrelated_lines_inside_two_windows_do_not_pass_the_gate(seed):
    """80 unrelated lines around EACH of two parents (the first version: 15.8 false labels per run,
    'accepted' 12 of 12). A chance mirror pair can now meet a chance match at the other parent, but
    the gate counts the unconfirmed candidates of the window: no parent is kept."""
    ts, _, _ = _two_parents(junk_a=80, junk_b=80, n=40, seed=seed)
    out, g = _ls(ts)
    assert out.origin.isna().all() and not g["parents_accepted"]
    for v in g["per_parent"].values():
        assert v["unconfirmed"] >= 60 and (v["true"] == 0 or v["false_share_max"] > 0.05)


def test_withdrawn_reading_peaks_are_labelled_as_the_parents_isotope_line():
    """The peaks of a withdrawn reading do not fall back to 'unassigned'. They get
    origin 'isotopologue', the spacing, and the parent trace (also a parent with no formula)."""
    ts = _ts()
    w = pd.DataFrame([dict(mz=150.0, neutral_formula="C8H8N2O5S", adduct="[M-H]-", spacing="13C", parent_mz=148.9966,
                           parent_ion=np.nan, k=0.048),
                      dict(mz=100.0, neutral_formula="C4H5O3", adduct="[M-H]-", spacing="18O", parent_mz=97.99, parent_ion="C4H4O2-", k=0.004)])
    spec, hours = RT.spectrum_index(ts)
    out, tab, rec = NA.label(ts, "NO3_15N", spec, len(hours), resolution=RES, hours=hours, withdrawn=w)
    k = out.mz == 150.0
    assert (out.loc[k, "origin"] == "isotopologue").all() and (out.loc[k, "origin_rule"] == "withdrawn isotope line").all()
    assert (out.loc[k, "origin_basis"] == "13C line of another trace (withdrawn reading)").all()
    assert (out.loc[k, "origin_parent"] == "148.9966 (no formula)").all()
    # a stamped reading at the withdrawn m/z (the re-stamp gave it to someone) is never relabelled
    assert out.loc[(out.mz - 100.0).abs() < 1e-3, "origin"].isna().all()
    assert rec["rules"]["withdrawn isotope line"]["peaks_labelled"] == int(k.sum())
    out0, _, _ = NA.label(ts, "NO3_15N", spec, len(hours), resolution=RES, hours=hours)
    assert out0.loc[out0.mz == 150.0, "origin"].isna().all()
    # with the batch's sigma the window is the withdrawal's own position window: an unknown neighbour
    # 0.4 line widths away (inside half a line width) is NOT the withdrawn line
    near = 150.0 + 0.4 * 150.0 / RES.r_at(150.0)
    w2 = w.iloc[[0]].assign(mz=near)
    out2, _, rec2 = NA.label(ts, "NO3_15N", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2, withdrawn=w2)
    assert out2.loc[out2.mz == 150.0, "origin"].isna().all() and rec2["rules"]["withdrawn isotope line"]["peaks_labelled"] == 0
    out3, _, _ = NA.label(ts, "NO3_15N", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2, withdrawn=w)
    assert (out3.loc[out3.mz == 150.0, "origin"] == "isotopologue").all()


def _props(counts):
    return [dict(parent=p, accepted=True) for p, n in counts.items() for _ in range(n)]


def test_per_parent_gate_keeps_a_clean_parent_beside_a_dirty_one():
    """One parent's forest (decoy hits at every offset) no longer switches the rule off for a
    parent whose own decoys are clean; the whole-batch gate (reported) would have."""
    true = _props({"clean": 4, "forest": 4})
    dec = [_props({"forest": 3}) for _ in range(80)]
    g = NA.gate_per_parent(true, dec)
    assert g["parents_accepted"] == ["clean"] and g["true"] == 4 and g["verdict"] == "accepted"
    assert g["batch_wide"]["off"] and g["per_parent"]["forest"]["off"]


def test_per_parent_gate_confirms_on_offsets_the_selection_never_saw():
    """A parent whose decoy hits all fall on the CONFIRMING offsets passes its own selection (clean
    there) but the family fails the confirmation -- selecting parents on a decoy record and letting
    the same record vouch for them would have accepted it. The halves alternate +/- PAIRS of the
    offset list, so each holds both signs."""
    true = _props({"lucky": 2})
    conf = lambda i: (i // 2) % 2 == 1
    dec = [_props({"lucky": 2}) if conf(i) else [] for i in range(80)]
    g = NA.gate_per_parent(true, dec)
    assert not g["per_parent"]["lucky"]["off"] and g["off"] and g["parents_accepted"] == []
    # mutant guard: with the hits on the selecting half the parent is dropped at selection
    dec2 = [_props({"lucky": 2}) if not conf(i) else [] for i in range(80)]
    assert NA.gate_per_parent(true, dec2)["per_parent"]["lucky"]["off"]
    # hits on one SIGN only (every even index of a +,-,+,- list) reach both halves
    dec3 = [_props({"lucky": 1}) if i % 2 == 0 else [] for i in range(80)]
    g3 = NA.gate_per_parent(true, dec3)
    assert g3["per_parent"]["lucky"]["decoy_total"] == 20 and sum(g3["per_parent"]["lucky"]["decoy_hits_confirm"]) == 20


def test_per_parent_gate_needs_enough_offsets_for_one_true_hit():
    """One true hit, no decoy hit: 40 selecting offsets bound the false share at 3.0 / 40 = 7.5 % (> 5 %)."""
    g = NA.gate_per_parent(_props({"p": 1}), [[] for _ in range(80)])
    assert g["per_parent"]["p"]["false_share_ub95"] == pytest.approx(NA.poisson_ub(0) / 40)
    assert g["parents_accepted"] == []
    assert NA.gate_per_parent(_props({"p": 2}), [[] for _ in range(80)])["parents_accepted"] == ["p"]


def test_per_parent_gate_with_per_parent_offset_sets_sums_the_bounds():
    g = NA.gate_per_parent(_props({"a": 20, "b": 20}), [[] for _ in range(40)],
                           clear={"a": list(range(40)), "b": list(range(8))})
    assert set(g["parents_accepted"]) == {"a", "b"}
    assert g["false_share_ub95"] == pytest.approx((NA.poisson_ub(0) / 20 + NA.poisson_ub(0) / 4) / 40)
    assert len(g["per_parent"]["b"]["decoy_hits_confirm"]) == 4 and g["per_parent"]["b"]["n_offsets"] == 4


def test_side_band_gate_is_per_parent_in_the_labelling():
    k = lambda hp, rng: 1e-3 * hp * 10 ** rng.normal(0, 0.02)
    out, tab, rec = _label_wp2(_orbi_series([(300.05, k), (299.95, k)]), decoys=True)
    g = rec["rules"]["side band"]
    assert g["parents_accepted"] == ["300.0000"] and "batch_wide" in g and g["n_offsets"] == len(NA.SB_DECOY_FW) // 2
    assert (out.loc[(out.mz - 300.05).abs() < 1e-3, "origin_basis"] == "side band").all()


def test_one_sided_side_band_needs_a_varying_parent_and_a_proportional_line():
    """A single line beside a parent that VARIES, proportional to it, whose partner would be under
    the noise, is read; the same line beside a flat parent is not (the ratio test is untestable), nor
    is an independent line."""
    # 10-1000 counts: a 5x weaker partner is under 3x the edge (10)
    k = lambda hp, rng: 1e-4 * hp * 10 ** rng.normal(0, 0.02)
    fw = 300.0 / RES.r_at(300.0)
    ts = _orbi_series([(300.0 + 5 * fw, k)], background=6)
    out, tab, rec = _label_t2(ts, rules=("one-sided side band",))
    assert (out.loc[(out.mz - (300.0 + 5 * fw)).abs() < 2e-4, "origin_basis"] == "side band (one-sided)").all()
    assert rec["rules"]["one-sided side band"]["parents_accepted"] == ["300.0000"]
    assert "partner would be under the noise" in tab.status.iloc[0]
    ind = lambda hp, rng: 10 ** rng.uniform(1.5, 2.5)
    out2, _, rec2 = _label_t2(_orbi_series([(300.0 + 5 * fw, ind)], background=6), rules=("one-sided side band",))
    assert out2.origin.isna().all()
    tsf, fa, _ = _two_parents(extra_a=[(5.0, 1e-5)])                       # a flat parent
    out3, _, _ = _label_t2(tsf, rules=("one-sided side band",))
    assert out3.origin.isna().all()


def test_one_sided_side_band_needs_a_reason_for_the_missing_partner():
    """A bright proportional line whose mirror would stand far above the noise and is not there is no
    side band (a 12 % line beside a fluorinated acid, 3.9 line widths off): left unlabelled, and the
    table says why. With a brighter line ON the mirror position (masked) it is read."""
    k = lambda hp, rng: 0.05 * hp * 10 ** rng.normal(0, 0.02)
    fw = 300.0 / RES.r_at(300.0)
    out, tab, rec = _label_t2(_orbi_series([(300.0 + 5 * fw, k)], background=6), rules=("one-sided side band",))
    assert out.origin.isna().all() and "would have been seen" in tab.status.iloc[0]
    mask = lambda hp, rng: 3e5 * 10 ** rng.normal(0, 0.3)                   # an unrelated brighter line on the mirror
    out2, tab2, _ = _label_t2(_orbi_series([(300.0 + 5 * fw, k), (300.0 - 5 * fw, mask)], background=6),
                              rules=("one-sided side band",))
    assert (out2.loc[(out2.mz - (300.0 + 5 * fw)).abs() < 2e-4, "origin_basis"] == "side band (one-sided)").all()
    assert out2.loc[(out2.mz - (300.0 - 5 * fw)).abs() < 2e-4, "origin"].isna().all()


def test_one_sided_decoy_windows_skip_the_parents_mass_relations():
    fw = 0.5e-3
    clear = [j for j in NA.ONE_DECOY_J if NA._one_windows_clear(113.0, fw, j)]
    for j in NA.ONE_DECOY_J:
        c = j * 2 * NA.ONE_X_MAX * fw
        holds = any(abs(abs(r) - abs(c)) <= NA.ONE_X_MAX * fw for r in NA.MASS_RELATIONS)
        assert (j in clear) != holds or not holds
    assert len(clear) >= 150 and not NA._window_clear(0.99, 1.01) and not NA._window_clear(-2.02, -1.99)


def test_a_side_band_pair_has_two_halves_of_similar_height():
    """A 64x weaker line at the mirror position is not the partner (it is a lobe of the parent's own
    line): the bright line stays unlabelled; a 2x pair is labelled."""
    k = lambda hp, rng: 1e-1 * hp * 10 ** rng.normal(0, 0.02)
    w = lambda hp, rng: 1e-1 / 64 * hp * 10 ** rng.normal(0, 0.02)
    out, tab, rec = _label_wp2(_orbi_series([(300.05, k), (299.95, w)]))
    assert out.origin.isna().all()
    h = lambda hp, rng: 0.5e-1 * hp * 10 ** rng.normal(0, 0.02)
    out2, _, _ = _label_wp2(_orbi_series([(300.05, k), (299.95, h)]))
    assert (out2.loc[(out2.mz - 300.05).abs() < 1e-3, "origin_basis"] == "side band").all()


def test_one_sided_rule_skips_isotopic_fine_structure_positions():
    """Beside an 18O line, the 2x13C line of the same ion (+2.5 mDa) co-varies by nature: it is an
    isotope line, never a one-sided side band."""
    k = lambda hp, rng: 1e-4 * hp * 10 ** rng.normal(0, 0.02)
    d = 2.0067096756 - 2.0042457600
    out, tab, rec = _label_t2(_orbi_series([(300.0 + d, k)], background=6), rules=("one-sided side band",))
    assert out.origin.isna().all() and rec["rules"]["one-sided side band"]["true"] == 0


def test_one_sided_rule_needs_the_ratio_test_the_correlation_and_the_half_parent_bound():
    """Mutant killers for the single-line case. (a) A weak line that correlates with the parent at r >= 0.9 but grows as
    its square root is not proportional: the ratio test FAILS and it is not read. (b) A proportional
    line with heavy independent noise passes the ratio test's slope but correlates below 0.9: not
    read. (c) A line above half its parent is no side band."""
    fw = 300.0 / RES.r_at(300.0)
    rule = ("one-sided side band",)
    sq = lambda hp, rng: 1e-4 * 1e6 * (hp / 1e6) ** 0.5 * 10 ** rng.normal(0, 0.01)
    out, tab, _ = _label_t2(_orbi_series([(300.0 + 5 * fw, sq)], background=6), rules=rule)
    assert out.origin.isna().all() and "ratio test FAIL" in tab.status.iloc[0]
    assert float(tab.pass_share.iloc[0]) >= 0.9                         # it is the ratio test that stops it
    noisy = lambda hp, rng: 1e-4 * hp * 10 ** rng.normal(0, 0.45)
    out, tab, _ = _label_t2(_orbi_series([(300.0 + 5 * fw, noisy)], background=6, n=600), rules=rule)
    assert out.origin.isna().all() and float(tab.pass_share.iloc[0]) < 0.9
    big = lambda hp, rng: 0.7 * hp * 10 ** rng.normal(0, 0.02)
    mask = lambda hp, rng: 3e7 * 10 ** rng.normal(0, 0.3)               # the mirror is masked: a reason exists
    out, tab, _ = _label_t2(_orbi_series([(300.0 + 5 * fw, big), (300.0 - 5 * fw, mask)], background=6), rules=rule)
    assert out.loc[(out.mz - (300.0 + 5 * fw)).abs() < 2e-4, "origin"].isna().all()


# ---- mutant killers (two side-band cases, comb period) and the withdrawn readings' peaks ----

#: one unrelated unknown line in parent A's window
JUNK1 = [(55.0, 1e-3)]


def test_artifact_stamped_traces_witness_but_are_never_line_shape_candidates():
    """Mutant killer: a mirror pair whose peaks are stamped 'artifact' (a per-file flag) is a
    witness, not a candidate: it is never counted as a line-shape label."""
    fa, fb = 300.0 / RES.r_at(300.0), 500.0 / RES.r_at(500.0)
    ts, fa, fb = _two_parents(extra_a=[(-8.0, 1e-3), (8.04, 1e-3), (-20.0, 1e-3), (20.03, 1e-3)] + JUNK1,
                              extra_b=[(_xb(8.0, fa, fb), 1e-3), (_xb(20.0, fa, fb), 1e-3)])
    art = ((ts.mz - (300.0 - 20.0 * fa)).abs() < 2e-4) | ((ts.mz - (300.0 + 20.03 * fa)).abs() < 2e-4)
    ts.loc[art, "role"] = "artifact"
    out, g = _ls(ts)
    assert g["true"] == 2 and g["per_parent"]["300.0000"]["true"] == 2
    assert _basis_at(out, 300.0 - 8.0 * fa) == {"line-shape satellite"}


def test_a_comb_beyond_150_line_widths_is_outside_the_search_bound():
    """Mutant killer: the search bound is 150 line widths (the farthest comb seen: +-135). A comb at
    180-183 widths (still inside the side-band bound of 1e-3 m) is not read."""
    teeth = [180.0, 181.03, 182.06, 183.09]
    assert 183.09 * 300.0 / RES.r_at(300.0) < NA.SB_MAX_REL * 300.0
    out, g = _ls(_two_parents(extra_a=[(sg * t, 1e-4) for t in teeth for sg in (1, -1)])[0])
    assert g["true"] == 0 and out.origin.isna().all()


@pytest.mark.parametrize("period", [0.5, 2.0])
def test_a_chain_of_pairs_off_the_comb_period_is_no_comb(period):
    """Mutant killer (comb period range 0.8-1.3 line widths, measured 1.025-1.05): four mirror pairs
    chained at 0.5 or 2.0 widths are no line-shape comb."""
    teeth = [20.0 + period * k for k in range(4)]
    out, g = _ls(_two_parents(extra_a=[(sg * t, 1e-4) for t in teeth for sg in (1, -1)])[0])
    assert g["true"] == 0 and g["per_parent"]["300.0000"]["comb_teeth"] == 0


def test_a_withdrawn_readings_own_peaks_are_labelled_wherever_they_sit_and_artifact_stamps_too():
    """The withdrawn reading's own M0 peaks just outside the position window, listed in
    tables/r3_withdrawn_peaks.csv, are its peaks all the same; an 'artifact'-stamped peak at the withdrawn
    m/z (the re-stamp's per-file flag) takes the withdrawal's explanation; role is never written; an
    unlisted unknown peak outside the window stays unknown."""
    ts = _ts()
    off = 150.0003                                     # 2 ppm: outside 3 sqrt2 x 0.2 ppm
    first = ts.drop_duplicates("sample_item_id").set_index("sample_item_id")
    extra = pd.DataFrame([dict(first.loc[f"s{s}"].to_dict(), sample_item_id=f"s{s}", mz=off, height=3e3, role=None)
                          for s in range(11)])
    ts = pd.concat([ts, extra], ignore_index=True)
    ts.loc[(ts.mz == 150.0) & (ts.sample_item_id == "s20"), "role"] = "artifact"
    w = pd.DataFrame([dict(mz=150.0, neutral_formula="C8H8N2O5S", adduct="[M-H]-", spacing="13C", parent_mz=148.9966,
                           parent_ion=np.nan, k=0.048)])
    peaks = pd.DataFrame({"sample_item_id": [f"s{s}" for s in range(10)], "mz": [off] * 10,
                          "neutral_formula": "C8H8N2O5S", "adduct": "[M-H]-"})
    spec, hours = RT.spectrum_index(ts)
    out, tab, rec = NA.label(ts, "NO3_15N", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2,
                             withdrawn=w, withdrawn_peaks=peaks)
    k_off = out.mz == off
    listed = k_off & out.sample_item_id.isin([f"s{s}" for s in range(10)])
    assert (out.loc[listed, "origin_rule"] == "withdrawn isotope line").all()
    assert out.loc[k_off & ~listed, "origin"].isna().all()
    a20 = (out.mz == 150.0) & (out.sample_item_id == "s20")
    assert (out.loc[a20, "origin"] == "isotopologue").all() and (out.loc[a20, "role"] == "artifact").all()
    # where the 150.0003 peak shares the spectrum, the window path keeps one peak per spectrum (the tallest
    # within half a line width) before the position cut -- dba226df behaviour, unchanged: checked elsewhere
    rest = (out.mz == 150.0) & ~out.sample_item_id.isin([f"s{s}" for s in range(11)])
    assert (out.loc[rest, "origin_rule"] == "withdrawn isotope line").all()
    pd.testing.assert_series_equal(out["role"], ts["role"])
    # without the peak list only the window applies
    out2, _, _ = NA.label(ts, "NO3_15N", spec, len(hours), resolution=RES, hours=hours, sigma_ppm=0.2, withdrawn=w)
    assert out2.loc[k_off, "origin"].isna().all()

