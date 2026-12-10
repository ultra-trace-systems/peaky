"""Two guards on the TOF axis (batch.tofaxis 0.4.0): a reagent's own ion never anchors it, however faint
(tofaxis.REAGENT_IONS -- one NO2- at m/z 46, the cleanest trace of a field nitrate TOF, read +27 ppm, beat the hinge
its thirteen analyte ions agreed on and put a constant 16 ppm on the m/z), and an axis whose reference ions scatter
beyond MAX_APPLY_SIGMA_PPM is recorded but not applied (assign_batch._apply_tof_axis). Synthetic, offline."""
import numpy as np
import pandas as pd

from peaky.batch import assign_batch as AB
from peaky.batch import tofaxis as TA
from peaky.chem import reference_ions as RI


def _quiet(*a, **k):
    return None


def _probe(neutral, channel, mz, off, sigma, twin_key=None):
    n = len(mz)
    return pd.DataFrame(dict(neutral=neutral, channel=channel, mz_theory=mz, offset_ppm=off, sigma_ppm=sigma,
                             occurrence=[1.0] * n, height=[1.0] * n, found=[True] * n,
                             twin_key=twin_key if twin_key is not None else [""] * n))


# --------------------------------------------------------------------------- A: the reagent's own ions
def test_every_reagent_ion_of_the_nitrate_and_bromide_lists_is_named_and_no_analyte_is():
    for reagent in ("NO3", "NO3_15N", "Br"):
        t = RI.get(reagent)
        own = TA.reagent_ion(t)
        names = set(t.loc[own, "neutral"] + t.loc[own, "channel"])
        if reagent == "Br":
            assert names == {"HBr[M-H]-", "HBr[M-H]-(+1x81Br)", "H3BrO[M-H]-", "H3BrO[M-H]-(+1x81Br)",
                             "H2Br2[M-H]-", "H2Br2[M-H]-(+1x81Br)", "H2Br2[M-H]-(+2x81Br)", "HNO3[M-H]-"}
        else:
            ch = "[M+^NO3]-" if reagent == "NO3_15N" else "[M+NO3]-"
            assert names == {"HNO2[M-H]-", "HNO3[M-H]-", f"H2O{ch}", f"HNO3{ch}", f"H2N2O6{ch}"}
    br = RI.get("Br")                            # HNO2.Br- / HNO3.Br-: ambient acids on a bromide reagent, analytes
    assert not TA.reagent_ion(br[br.channel.isin(["[M+Br]-", "[M+81Br]-"])]).any()
    assert not TA.reagent_ion(pd.DataFrame(dict(mz_theory=[100.0]))).any()          # a table with no names: none


def test_a_faint_clean_no2_line_far_off_the_analyte_axis_no_longer_flattens_its_hinge():
    """The field case: NO2- +27 ppm with the tightest trace; the analyte ions -2 ppm at m/z 103 rising to +23 at 264."""
    m = np.array([45.99, 103.00, 107.99, 151.98, 166.00, 175.98, 180.01, 192.01, 194.03, 220.05, 222.06, 234.06,
                  250.06, 264.07])
    off = np.array([26.9, -2.1, -2.1, 7.2, 9.7, 13.1, 12.1, 14.7, 13.9, 17.9, 16.0, 19.6, 21.8, 23.2])
    sig = np.array([1.44, 2.48, 2.95, 3.48, 1.39, 2.97, 1.75, 3.38, 2.49, 1.33, 2.77, 1.80, 3.06, 3.86])
    names = ["HNO2", "C3H4O4", "CH2O2", "C2H2O4", "C3H4O4", "C2HF3O2", "C4H6O4", "C5H6O4", "C5H8O4", "C7H10O4",
             "C7H12O4", "C8H12O4", "C8H12O5", "C9H14O5"]
    chans = ["[M-H]-", "[M-H]-"] + ["[M+NO3]-"] * 12
    ax, t = TA.fit_from_table(_probe(names, chans, m, off, sig))
    assert t.tof_axis_use.iloc[0].startswith("a reagent's own ion")
    assert ax.model == "hinge" and ax.sigma == TA.SIGMA_FLOOR_PPM and ax.n == 13
    assert abs(float(ax.centre(103.0)) - (-2.1)) < 3.5 and abs(float(ax.centre(264.0)) - 23.2) < 3.0
    old = TA.fit(m, off, sig)                                                      # NO2- offered: the old fit
    # its RMS rule alone kept the constant (the one off-axis ion inflates both RMS) and so clipped nothing; the
    # median-absolute LOO (tofaxis 0.5.0) sees the rise the thirteen agree on, and the clip that follows drops NO2-
    assert old.model == "hinge" and not bool(old.ions["kept"].iloc[0])


def test_a_bright_reagent_ion_keeps_its_bright_reading_and_the_bright_median_is_unchanged():
    m = np.array([61.99, 80.0, 103.0, 125.0, 152.0, 166.0, 180.0, 194.0])
    t = _probe(["HNO3", "H2O", "C3H4O4", "HNO3", "C2H2O4", "C3H4O4", "C4H6O4", "C5H8O4"],
               ["[M-H]-", "[M+NO3]-", "[M-H]-", "[M+NO3]-"] + ["[M+NO3]-"] * 4, m, [0.0] * 8, [0.8] * 8)
    t.loc[[0, 3], "height"] = 500.0
    why = TA.usable(t)
    assert why.iloc[0].startswith("bright") and why.iloc[3].startswith("bright")
    assert why.iloc[1].startswith("a reagent's own ion") and (why.iloc[2:3] == "").all() and (why.iloc[4:] == "").all()


def test_an_81br_twin_of_the_reagent_ladder_is_named_by_its_twin_key():
    t = _probe(["HBr", "HBr", "H2Br2", "CH2O2"], ["[M-H]-", "[M-H]-(+1x81Br)", "[M-H]-(+2x81Br)", "[M+Br]-"],
               [78.9, 80.9, 161.8, 124.9], [0.0] * 4, [0.8] * 4,
               twin_key=["HBr|[M-H]-", "HBr|[M-H]-", "H2Br2|[M-H]-(2x81Br)", "CH2O2|[M+Br]-"])
    assert TA.reagent_ion(t).tolist() == [True, True, True, False]


# --------------------------------------------------------------------------- B: an axis no reference agrees on
def _info(ax):
    return {"applied": False, "tof_axis": {"fitted": True, **ax.as_dict()}}


def test_an_axis_whose_reference_ions_scatter_is_recorded_and_not_applied():
    ts = pd.DataFrame(dict(sample_item_id=["s"] * 3, mz=[100.0, 200.0, 300.0], height=[1.0] * 3))
    wide = TA.TofAxis(a=4.75, sigma=9.8, first=80.0, last=308.0, n=19)
    out, info, _ = AB._apply_tof_axis(ts, _info(wide), None, None, _quiet)
    assert out is ts and "sigma is 9.8 ppm" in info["held"] and info["tof_axis"]["a"] == 4.75
    assert "applied" not in info["tof_axis"]                     # the levels read the fitted axis, its spread with it
    tight = TA.TofAxis(a=4.75, sigma=2.0, first=80.0, last=308.0, n=19)
    out2, info2, _ = AB._apply_tof_axis(ts, _info(tight), None, None, _quiet)
    assert "held" not in info2 and info2["tof_axis"]["applied"]["a"] == 4.75 and info2["tof_axis"]["a"] == 0.0
    assert np.allclose(out2[AB.AXIS_COL], 4.75)
    edge = TA.TofAxis(a=4.75, sigma=TA.MAX_APPLY_SIGMA_PPM, first=80.0, last=308.0, n=19)
    assert "held" not in AB._apply_tof_axis(ts, _info(edge), None, None, _quiet)[1]
