"""chem/reference_ions.py -- the external mass yardstick."""
import csv

import numpy as np
import pytest

from peaky.chem import chemistry as C
from peaky.chem import reference_ions as RI
from peaky.paths import pkg_data


def test_the_nitrate_core_is_thirty_ions_with_eleven_anchors():
    t = RI.nitrate()
    assert len(t) == 30
    assert int(t["anchor"].sum()) == 11
    assert list(t.columns) == RI.COLUMNS
    assert (t["reagent"] == "NO3").all()
    assert set(t["channel"]) <= set(C.ADDUCT_SHIFTS)


def test_masses_come_from_chem_ion_mz():
    t = RI.nitrate()
    for _, r in t.iterrows():
        assert abs(r["mz"] - C.ion_mz(r["neutral"], r["channel"])) < 1e-9
    hno3 = t[(t["neutral"] == "HNO3") & (t["channel"] == "[M-H]-")].iloc[0]
    assert abs(hno3["mz"] - 61.98837) < 1e-4


def test_the_15n_variant_moves_only_the_cluster_channel():
    a, b = RI.nitrate(), RI.nitrate(label_15n=True)
    assert (b["reagent"] == "NO3_15N").all()
    assert "[M+^NO3]-" in set(b["channel"]) and "[M+NO3]-" not in set(b["channel"])
    ka = a.set_index(["neutral", "identity"])["mz"]
    kb = b.set_index(["neutral", "identity"])["mz"]
    d = (kb - ka).dropna()
    clus = a.set_index(["neutral", "identity"])["channel"] == "[M+NO3]-"
    assert np.allclose(d[clus], 0.9970349, atol=1e-6)      # 15N - 14N
    assert np.allclose(d[~clus], 0.0)


def test_bromide_carries_a_heavy_twin_for_every_br_adduct():
    t = RI.bromide()
    light = t[(t["channel"] == "[M+Br]-")]
    heavy = t[(t["channel"] == "[M+81Br]-")]
    assert len(light) == len(heavy) >= 8
    for _, r in light.iterrows():
        h = heavy[heavy["twin_key"] == r["twin_key"]]
        assert len(h) == 1
        assert abs(h.iloc[0]["mz"] - r["mz"] - 1.9979521) < 1e-6
        assert h.iloc[0]["iso"] == "81Br" and r["iso"] == ""
        assert not h.iloc[0]["anchor"]                  # twins never calibrate on their own
    assert (t["reagent"] == "Br").all()


def test_get_resolves_aliases_and_refuses_unknown_reagents():
    assert len(RI.get("nitrate")) == 30
    assert RI.get("^NO3")["reagent"].iloc[0] == "NO3_15N"
    assert RI.get("Br-")["reagent"].iloc[0] == "Br"
    with pytest.raises(KeyError):
        RI.get("I")
    assert RI.available() == ["NO3", "NO3_15N", "Br", "PAm"]


def test_the_shipped_csv_carries_no_site_or_instrument_columns():
    with open(pkg_data("reference_ions", "nitrate.csv"), newline="") as fh:
        header = next(csv.reader(fh))
    assert header == ["neutral", "channel", "identity", "grade", "anchor", "blend_flag"]


def test_a_composed_reagent_name_unions_both_channels_tables():
    # `profiles.compose` names a mixed inlet 'Br+NO3'. That name matched no table,
    # so a mixed-reagent TOF -- the instrument the wave exists for -- ran with no
    # calibrants at all and silently skipped mass-qc.
    no3, br = RI.get("NO3"), RI.get("Br")
    both = RI.get("Br+NO3")
    assert RI.get("NO3+Br").equals(both)                 # order is not information
    # the union, minus the ions certain in BOTH tables (HNO3 [M-H]- and one more)
    shared = 2
    assert len(both) == len(no3) + len(br) - shared == 53
    assert both["mz"].is_monotonic_increasing
    # an ion kept once, at its STRONGER grading: HNO3 [M-H]- is a nitrate anchor
    # and a B-grade bystander for bromide
    hno3 = both[(both["neutral"] == "HNO3") & (both["channel"] == "[M-H]-")]
    assert len(hno3) == 1 and hno3.iloc[0]["grade"] == "A" and bool(hno3.iloc[0]["anchor"])
    # the 79/81Br pairs share a twin_key on purpose -- dedup must not collapse them
    assert (both["iso"] == "81Br").sum() == (br["iso"] == "81Br").sum() == 12
    assert both.duplicated(subset=["neutral", "channel", "iso"]).sum() == 0


def test_a_composed_name_still_refuses_when_no_part_is_known():
    with pytest.raises(KeyError):
        RI.get("I+EasyIC")
    # one known part is enough, and gives exactly that part
    assert RI.get("NO3+I").equals(RI.get("NO3"))


# -- a run's own references (EXTRA_ENV / `peaky batch --reference-ions`) ----------------------------------------
def _extra_csv(tmp_path, rows, header="neutral,channel,identity,grade,anchor,blend_flag,reagent"):
    p = tmp_path / "extra.csv"
    p.write_text(header + "\n" + "\n".join(rows) + "\n")
    return str(p)


def test_no_extra_file_leaves_the_shipped_table(monkeypatch):
    monkeypatch.delenv(RI.EXTRA_ENV, raising=False)
    assert RI.extra("NO3") is None
    assert len(RI.get("NO3")) == len(RI.nitrate())


def test_extra_rows_join_their_reagent_table_with_their_own_masses(tmp_path, monkeypatch):
    path = _extra_csv(tmp_path, ["C10H14O9,[M+NO3]-,HOM C10H14O9,A-chamber,True,False,NO3",
                                 "C20H30O14,[M+NO3]-,HOM dimer,A-chamber,False,False,",
                                 "HBr,[M-H]-,not for nitrate,A,True,False,Br"])
    monkeypatch.setenv(RI.EXTRA_ENV, path)
    t = RI.get("NO3")
    assert len(t) == len(RI.nitrate()) + 2                   # the Br row stays out of the nitrate table
    hom = t[t["neutral"] == "C10H14O9"].iloc[0]
    assert abs(hom["mz"] - C.ion_mz("C10H14O9", "[M+NO3]-")) < 1e-9
    assert bool(hom["anchor"]) and hom["reagent"] == "NO3"
    assert list(t.columns) == RI.COLUMNS and t["mz"].is_monotonic_increasing
    assert "HBr" not in set(RI.get("NO3")["neutral"])


def test_a_shipped_row_wins_a_duplicate_and_15n_moves_the_cluster(tmp_path, monkeypatch):
    path = _extra_csv(tmp_path, ["HNO3,[M+NO3]-,a second HNO3.NO3-,B,False,False,",
                                 "C10H14O7,[M+NO3]-,dup of the shipped HOM,A-,False,False,"])
    monkeypatch.setenv(RI.EXTRA_ENV, path)
    t = RI.get("NO3")
    assert len(t) == len(RI.nitrate())                        # both rows already shipped: one ion, one row
    hn = t[(t["neutral"] == "HNO3") & (t["channel"] == "[M+NO3]-")].iloc[0]
    assert hn["identity"] == "nitric acid"
    t15 = RI.get("NO3_15N")
    assert "[M+NO3]-" not in set(t15["channel"])


def test_a_malformed_extra_file_is_refused(tmp_path, monkeypatch):
    path = _extra_csv(tmp_path, ["C10H14O9,[M+NO3]-"], header="neutral,channel")
    monkeypatch.setenv(RI.EXTRA_ENV, path)
    with pytest.raises(ValueError, match="lacks column"):
        RI.get("NO3")


# -- propylamine CIMS (PAm) ------------------------------------------------------------------------------------
PAM_IONS = {("C3H4", "[M+H]+"), ("C3H6", "[M+H]+"), ("C3H9N", "[M+H]+"), ("C6H15N", "[M+H]+"),
            ("C3H9N", "[M+C3H7NH3]+"), ("C3H8N2O", "[M+C3H7NH3]+")}


def test_the_propylamine_table_is_six_cations_above_m_z_40():
    t = RI.get("PAm")
    assert (t["reagent"] == "PAm").all() and list(t.columns) == RI.COLUMNS
    assert set(zip(t["neutral"], t["channel"])) == PAM_IONS
    for n, c, mz in zip(t["neutral"], t["channel"], t["mz"]):
        assert abs(mz - C.ion_mz(n, c)) < 1e-9
    assert t["mz"].is_monotonic_increasing
    # the reagent ion, its proton-bound dimer and the C3H8N2O cluster at the masses the spectra show
    assert t["mz"].round(3).tolist() == [41.039, 43.054, 60.081, 102.128, 119.154, 148.144]
    # NH4+ and H3O+ are always present but read -54 to -28 ppm (day medians) below the curved low end: not in the table
    assert t["mz"].min() > 40.0
    anchors = set(zip(t.loc[t["anchor"], "neutral"], t.loc[t["anchor"], "channel"]))
    assert anchors == {("C3H4", "[M+H]+"), ("C3H9N", "[M+H]+"), ("C3H9N", "[M+C3H7NH3]+")}
    assert (t["iso"] == "").all() and not t["blend_flag"].any()


def test_every_pam_profile_alias_finds_the_table():
    from peaky.chem import profiles as P
    prof = P.resolve("PAm")
    for name in (prof.name, *prof.aliases):
        assert RI.get(name)["reagent"].iloc[0] == "PAm", name


def test_a_run_s_amine_cluster_references_join_the_pam_table(tmp_path, monkeypatch):
    path = _extra_csv(tmp_path, ["C10H16O2,[M+C3H7NH3]+,chamber product . C3H10N+,B-chamber,False,False,PAm",
                                 "C10H14O9,[M+NO3]-,not for the amine,A,True,False,NO3"])
    monkeypatch.setenv(RI.EXTRA_ENV, path)
    t = RI.get("propylamine")
    assert len(t) == len(PAM_IONS) + 1
    row = t[t["neutral"] == "C10H16O2"].iloc[0]
    assert row["reagent"] == "PAm" and abs(row["mz"] - 228.19581) < 1e-4
