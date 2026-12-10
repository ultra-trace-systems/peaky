"""Post-merge rules: the 15N pool (synthetic)."""
import numpy as np
import pandas as pd

from peaky.batch import pool15n as PL
from peaky.batch import ratiotest as RT
from peaky.chem import chemistry as C

N = 720                     # 5 days at 10-minute spectra
T0 = pd.Timestamp("2026-01-01", tz="UTC")
NEUTRALS = ["C5H9NO6", "C6H11NO6", "C7H13NO6", "C8H15NO6", "C9H17NO6", "C4H7NO6", "C10H19NO6", "C5H7NO6",
            "C6H9NO6", "C7H11NO6"]


def _ts(bad=None, bad_kind=None, seed=6):
    rng = np.random.default_rng(seed)
    hrs = np.arange(N) / 6.0
    pool = 10 ** (0.3 * np.sin(2 * np.pi * hrs / 31.0) + 0.1 * rng.normal(0, 1, N).cumsum() / 30)   # shared q(t)
    rows = []
    for i, nf in enumerate(NEUTRALS):
        mx = C.ion_mz(nf, "[M+^NO3]-")
        lvl = 10 ** (4 + 0.3 * i / 10)
        for s in range(N):
            b = dict(sample_item_id=f"s{s}", datetime_utc=T0 + pd.Timedelta(minutes=10 * s), iso_label=None)
            hx = lvl * 10 ** (0.4 * np.sin(2 * np.pi * hrs[s] / 24 + i)) * 10 ** rng.normal(0, 0.02)
            q = pool[s]
            if nf == bad and bad_kind == "independent":
                q = 10 ** rng.uniform(-0.3, 0.3)
            if nf == bad and bad_kind == "natural":
                q = 0.0037
            hy = q * hx * 10 ** rng.normal(0, 0.02)
            rows.append(dict(b, mz=mx, height=hx, role="M0", tier="Assigned", ion_formula=None, neutral_formula=nf,
                             adduct="[M+^NO3]-"))
            rows.append(dict(b, mz=mx + PL.D15N, height=hy, role=None, tier=None, ion_formula=None,
                             neutral_formula=None, adduct=None))
            if nf == bad and bad_kind == "13C":
                nc = C.parse_formula(nf)["C"] - 3
                rows.append(dict(b, mz=mx + PL.D15N + 1.0033548, height=hy * nc * 0.0108 * 0.92, role=None, tier=None,
                                 ion_formula=None, neutral_formula=None, adduct=None))
        # the edge
    for s in range(N):
        rows.append(dict(sample_item_id=f"s{s}", datetime_utc=T0 + pd.Timedelta(minutes=10 * s), iso_label=None,
                         mz=100.0, height=10.0, role=None, tier=None, ion_formula=None, neutral_formula=None,
                         adduct=None))
    ts = pd.DataFrame(rows)
    merged = pd.DataFrame({"mz": [C.ion_mz(n, "[M+^NO3]-") for n in NEUTRALS], "neutral_formula": NEUTRALS,
                           "adduct": "[M+^NO3]-", "tier": "Assigned"})
    return ts, merged


def _measure(ts, merged):
    spec, hours = RT.spectrum_index(ts)
    edge = RT.edges(spec, ts.height.to_numpy(float), len(hours))
    return PL.measure(merged, ts, spec, hours, RT.NoiseCurve(a=1.0, b=0.01), sigma_ppm=0.2, edge=edge, decoys=False)


def test_pairs_sharing_the_pool_become_candidate_rows():
    ts, merged = _ts()
    tab, rec = _measure(ts, merged)
    assert tab.accepted.sum() >= 9
    new = PL.new_rows(merged, tab)
    pool = new[new.admitted_by == "r3:pool15N"]
    assert (pool.tier == "Candidate").all() and pool.tier_reason.str.contains("MS2").all()
    r = pool[pool.pool_partner == "C5H9NO6 [M+^NO3]-"].iloc[0]
    # primary reading: the H15NO3-ligand cluster of the N-free neutral (C5H9NO6 - HNO3 = C5H8O3);
    # the covalent 15N reading is the open alternative; the 14N partner carries the note only
    assert r.neutral_formula == "C5H8O3" and r.adduct == "[M+H^NO3+^NO3]-" and r.ion_formula == "C5H9^N2O9-"
    assert "C5H9^NO6 [M+^NO3]-" in r.alternatives and "split open" in r.alternatives
    assert 0 < r.ligand_15n_share < 1 and abs(r.ligand_15n_share - r.ligand_15n_ratio / (1 + r.ligand_15n_ratio)) < 1e-12
    x = new[(new.neutral_formula == "C5H9NO6")].iloc[0]
    assert x.tier == "Assigned" and x.adduct == "[M+^NO3]-" and "C5H8O3 [M+HNO3+^NO3]-" in x.r3_note
    assert abs(r.mz - (C.ion_mz("C5H9NO6", "[M+^NO3]-") + PL.D15N)) < 1e-5
    assert new.loc[new.admitted_by != "r3:pool15N", "tier"].eq("Assigned").all()


def test_an_independent_y_fails_the_pool_test():
    ts, merged = _ts(bad="C7H13NO6", bad_kind="independent")
    tab, rec = _measure(ts, merged)
    assert not tab.set_index("neutral_formula").loc["C7H13NO6", "accepted"]


def test_a_y_at_the_natural_ratio_fails():
    ts, merged = _ts(bad="C7H13NO6", bad_kind="natural")
    tab, rec = _measure(ts, merged)
    r = tab.set_index("neutral_formula").loc["C7H13NO6"]
    assert not r.a_ok and not r.accepted


def test_a_y_whose_13c_line_contradicts_fails():
    ts, merged = _ts(bad="C9H17NO6", bad_kind="13C")
    tab, rec = _measure(ts, merged)
    r = tab.set_index("neutral_formula").loc["C9H17NO6"]
    assert r.b_ok and not r.c_ok and not r.accepted


def test_new_rows_keep_the_merged_ledger_column_types():
    """Regression (real 15N-nitrate run crashed at `~merged["formula_agree"]`): batch-born rows must
    not turn the merged ledger's boolean / integer columns into floats."""
    ts, merged = _ts()
    merged = merged.assign(formula_agree=True, ion_agree=False, intensity_suspect=False, trace_moved=False,
                           n_files=3, n_files_winner=3)
    tab, rec = _measure(ts, merged)
    new = PL.new_rows(merged, tab)
    assert len(new) > len(merged)
    for c in ("formula_agree", "ion_agree", "intensity_suspect", "trace_moved"):
        assert new[c].dtype == bool, c
    assert new["n_files"].dtype == merged["n_files"].dtype
    pool = new.admitted_by == "r3:pool15N"
    assert new.loc[pool, "formula_agree"].all() and new.loc[pool, "ion_agree"].all()
    assert not new.loc[pool, "intensity_suspect"].any() and (new.loc[pool, "n_files"] == 0).all()
    assert int((~new["formula_agree"]).sum()) == 0          # the summary expression of the crash
    assert int((~new["ion_agree"]).sum()) == len(merged)    # existing rows keep their values


def test_solvent_rows_keep_the_column_types():
    from peaky.batch import solvent_trace as SV
    merged = pd.DataFrame({"mz": [100.0], "neutral_formula": ["C5H8O"], "adduct": ["[M+H]+"], "tier": ["Assigned"],
                           "formula_agree": [True], "n_files": [4]})
    tab = pd.DataFrame([dict(neutral_formula="C5H8O", parent_adduct="[M+H]+", adduct="[M+(C5H9NO)H]+", mz=184.1,
                             solvent="C5H9NO", solvent_ion_mz=160.1, k=1e-7, line="unknown trace", accepted=True,
                             status="supported", evidence="solvent association: ...",
                             record_id="solvent_association:184.099800-184.100200:1")])
    new = SV.new_rows(merged, tab)
    assert new["formula_agree"].dtype == bool and new["n_files"].dtype == merged["n_files"].dtype
    assert new.loc[new.mz > 150, "evidence_record_id"].iloc[0] == "solvent_association:184.099800-184.100200:1"


def test_a_library_position_never_becomes_a_pool_row():
    """Regression: HNO2 [M-H]- (14NO2-) and its +0.997 partner ^NO2- = the 15N
    reagent's 15NO2- -- a reagent ion, never an analyte Candidate row."""
    rng = np.random.default_rng(9)
    hrs = np.arange(N) / 6.0
    pool = 10 ** (0.3 * np.sin(2 * np.pi * hrs / 31.0))
    ts, merged = _ts()
    mx = C.ion_mz("HNO2", "[M-H]-")
    rows = []
    for s in range(N):
        b = dict(sample_item_id=f"s{s}", datetime_utc=T0 + pd.Timedelta(minutes=10 * s), iso_label=None)
        hx = 1e4 * 10 ** (0.4 * np.sin(2 * np.pi * hrs[s] / 24)) * 10 ** rng.normal(0, 0.02)
        rows.append(dict(b, mz=mx, height=hx, role="M0", tier="Assigned", ion_formula="NO2-", neutral_formula="HNO2",
                         adduct="[M-H]-"))
        rows.append(dict(b, mz=mx + PL.D15N, height=pool[s] * hx, role=None, tier=None, ion_formula=None,
                         neutral_formula=None, adduct=None))
    ts = pd.concat([ts, pd.DataFrame(rows)], ignore_index=True)
    merged = pd.concat([merged, pd.DataFrame({"mz": [mx], "neutral_formula": ["HNO2"], "adduct": ["[M-H]-"],
                                              "tier": ["Assigned"]})], ignore_index=True)
    spec, hours = RT.spectrum_index(ts)
    edge = RT.edges(spec, ts.height.to_numpy(float), len(hours))
    args = (merged, ts, spec, hours, RT.NoiseCurve(a=1.0, b=0.01))
    tab0, _ = PL.measure(*args, sigma_ppm=0.2, edge=edge, decoys=False)                      # no profile
    assert tab0.set_index("neutral_formula").loc["HNO2", "accepted"]
    tab, _ = PL.measure(*args, sigma_ppm=0.2, edge=edge, decoys=False, profile="NO3_15N")
    r = tab.set_index("neutral_formula").loc["HNO2"]
    assert not r.accepted and r.status.startswith("library position")
    assert "HNO2" not in set(PL.new_rows(merged, tab).pool_partner.dropna().str.split(" ").str[0])
    assert tab.accepted.sum() >= 9                       # the organic pairs are untouched


def test_nfree_neutral_rules():
    assert PL.nfree_neutral("C9H13NO7", "[M+^NO3]-") == "C9H12O4"
    assert PL.nfree_neutral("C10H18N2O8", "[M+^NO3]-") is None        # two N: no N-free neutral
    assert PL.nfree_neutral("C6H5NO3", "[M-H]-") is None                # not a nitrate cluster
    assert PL.nfree_neutral("HNO3", "[M+^NO3]-") is None                # nothing left
    assert PL.nfree_neutral("C6H5NO3", "[M+^NO3]-") is None             # nitrophenol: X - HNO3 = C6H4


def test_the_pool_rule_switches_off_when_a_decoy_position_follows_the_pool():
    """A trace at a decoy offset of one pair that follows the pool exactly -> decoy hit -> off."""
    ts, merged = _ts()
    from peaky.batch import nonanalyte as NA
    ds = [x * 1e3 for x in NA.clean_offsets(tuple(v * 1e-3 for v in PL.DECOY_MDA), (PL.D15N,))][:3]
    for d in ds:                                    # every pair has followers at three decoy offsets
        for nf in NEUTRALS:
            y = ts[(ts.mz - (C.ion_mz(nf, "[M+^NO3]-") + PL.D15N)).abs() < 1e-6].assign(mz=lambda x, d=d: x.mz + d * 1e-3)
            ts = pd.concat([ts, y], ignore_index=True)
    spec, hours = RT.spectrum_index(ts)
    edge = RT.edges(spec, ts.height.to_numpy(float), len(hours))
    tab, rec = PL.measure(merged, ts, spec, hours, RT.NoiseCurve(a=1.0, b=0.01), sigma_ppm=0.2, edge=edge)
    assert sum(rec["decoy_hits"]) >= 20 and rec["off"] and not tab.accepted.any()
    assert rec["false_share_ub95"] is not None


def test_library_masses_cover_isotope_lines_and_14n_twins():
    """The excluded positions include every library ion's predicted isotope lines and the one-14N
    twin of a 15N ion, not only its M0."""
    m = PL.library_masses("NO3_15N")
    no3 = 62.98540
    for x in (no3, no3 + 2.004246, no3 - PL.D15N):        # 15NO3-, its 18O line, its 14N twin
        assert np.min(np.abs(m - x)) < 1e-4, x


def test_the_ligand_reading_is_offered_for_deprotonated_pairs():
    """An [X-H]- pair whose X - HNO3 is admissible reads as the 15N nitrate on M0."""
    assert PL.nfree_neutral("C5H5NO4", "[M-H]-") == "C5H4O"
    assert PL.NFREE_READING["[M-H]-"] == ("[M+^NO3]-", "[M+NO3]-")
    tab = pd.DataFrame([dict(neutral_formula="C5H5NO4", adduct="[M-H]-", mz_y=C.ion_mz("C5H5^NO4", "[M-H]-"),
                             q_med=1.0, accepted=True)])
    merged = pd.DataFrame({"mz": [C.ion_mz("C5H5NO4", "[M-H]-")], "neutral_formula": ["C5H5NO4"],
                           "adduct": ["[M-H]-"], "tier": ["Assigned"]})
    new = PL.new_rows(merged, tab)
    r = new[new.admitted_by == "r3:pool15N"].iloc[0]
    assert r.neutral_formula == "C5H4O" and r.adduct == "[M+^NO3]-" and r.ion_formula == "C5H4^NO4-"
    assert abs(r.mz - C.ion_mz("C5H5^NO4", "[M-H]-")) < 1e-6
    assert "[M+NO3]-" in new[new.neutral_formula == "C5H5NO4"].r3_note.iloc[0]


def test_pool_decoys_use_relation_clean_offsets():
    """15N + 10.5 mDa (= +H) and 15N + 9.5 mDa (= 2H) are not decoys."""
    ts, merged = _ts()
    spec, hours = RT.spectrum_index(ts)
    edge = RT.edges(spec, ts.height.to_numpy(float), len(hours))
    tab, rec = PL.measure(merged, ts, spec, hours, RT.NoiseCurve(a=1.0, b=0.01), sigma_ppm=0.2, edge=edge)
    from peaky.batch import nonanalyte as NA
    kept = NA.clean_offsets(tuple(v * 1e-3 for v in PL.DECOY_MDA), (PL.D15N,))
    assert rec["n_offsets"] == len(kept) < len(PL.DECOY_MDA)
    assert all(abs(k - 0.0105) > 1e-6 and abs(k - 0.0095) > 1e-6 for k in kept)
