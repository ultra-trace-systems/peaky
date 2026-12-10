"""Three TOF gates and the reagent-side lines: the isotope audit's 13C completeness check on a TOF-class run
looks for the satellite within half a line width and counts its absence only where the picker would have reported
it (postprocess._tof_satellite); a TOF-class run's grid reaches PassConfig.tof_search_ppm; the source ions and the
reagent rows' isotope lines a batch shows become stamp rows (batch.source_ions). Synthetic, offline."""
import numpy as np
import pandas as pd

from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.batch import source_ions as SI
from peaky.chem import profiles as PR
from peaky.chem.resolution import Resolution

TOF = Resolution(coef=1 / 9000, exponent=1.0, offset=0.0).as_dict()       # R = 9 000: FWHM(311) = 0.035 Da
D13C = 1.0033548


# --------------------------------------------------------------------------- the 13C completeness check on a TOF
def _audit(extra, *, tof=True):
    """A C10 reading at 3 000 cps (13C expected ~321 cps, above 1.5 x the 100 cps gate), plus `extra` peaks."""
    rows = [dict(peak_id="M", mz=310.078, height=3000.0, area=3.0, signal_to_noise=30.0)] + [
        dict(peak_id=f"x{i}", mz=m, height=h, area=h / 1000, signal_to_noise=5.0) for i, (m, h) in enumerate(extra)]
    led = L.new_ledger(pd.DataFrame(rows))
    L.commit_assignment(led, "M", neutral_formula="C10H16O7", adduct="[M+NO3]-", ion_formula="C10H16NO10-",
                        ion_score=0.9, ppm_error=0.1, pass_no=1, method="test", confidence="Fair", commentary="t")
    cfg = P.PassConfig(height_cutoff_cps=100.0)
    if tof:
        cfg.width_model = TOF
    P.audit_isotopes(led, cfg, log=lambda *a: None)
    return L.role_of(led, "M")


def test_a_line_within_half_a_tof_width_of_the_13c_position_is_not_an_absent_satellite():
    near = [(310.078 + D13C + 0.010, 200.0), (290.0, 10.0), (330.0, 10.0)]   # 32 ppm off 13C: a blend / a shift
    assert _audit(near, tof=True) == L.ROLE_M0
    assert _audit(near, tof=False) != L.ROLE_M0                             # Orbitrap-class: 5 ppm, cleared


def test_a_satellite_under_the_local_floor_or_the_pickers_residual_proves_nothing():
    crowded = [(300.0 + k, 400.0) for k in range(-10, 21) if abs(300.0 + k - 311.08) > 0.6]
    assert _audit(crowded) == L.ROLE_M0                                     # 321 < 1.5 x a 400 cps local floor
    tall = [(311.06, 5000.0), (290.0, 10.0), (330.0, 10.0)]                 # 0.6 FWHM away: not the line itself
    assert _audit(tall) == L.ROLE_M0                                        # 321 < 10 % of 5 000 at that mass


def test_a_clean_tof_neighbourhood_still_clears_a_formula_its_13c_refutes():
    assert _audit([(290.0, 10.0), (330.0, 10.0)]) != L.ROLE_M0


# --------------------------------------------------------------------------- the TOF grid
def test_a_tof_class_run_widens_its_grid_and_an_explicit_none_keeps_it():
    from tests.test_carried_readings import _run
    res, cfg = _run("grid-tof", False)
    assert cfg.instrument_class == "tof" and cfg.search_ppm == P.PassConfig().tof_search_ppm == 8.0
    assert P.PassConfig().search_ppm == 3.0


# --------------------------------------------------------------------------- source ions and isotope lines
def _ts(n=40, seed=3, m2_x=1.0, with_co3=True):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2026-08-01T00:00Z")
    rung = 79.99893
    for k in range(n):
        sid, dt = f"s{k}", t0 + pd.Timedelta(minutes=k)
        lines = [(60.99312, 30.0), (rung, 1000.0), (rung + 0.99944, 1000 * 0.00543), (rung + 2.00425, 1000 * 0.0082 * m2_x)]
        if with_co3:
            lines.append((59.98529, 50.0))
        lines += [(float(m), float(h)) for m, h in zip(rng.uniform(40, 200, 150), rng.uniform(0.5, 5, 150))]
        rows += [dict(sample_item_id=sid, datetime_utc=dt, mz=m * (1 + rng.normal(0, 3e-6)), height=h) for m, h in lines]
    return pd.DataFrame(rows)


RUNG = pd.DataFrame(dict(ion_formula=["H2NO4-"], mz=[79.99893], mz_obs=[79.99893]))


def test_the_source_ions_a_batch_shows_pass_and_an_absent_one_does_not():
    found = SI.detect(_ts(), ("CO3", "HCO3", "O3"), tol_ppm=12.0, resolution=TOF)
    assert set(found["name"]) == {"CO3-.", "HCO3-"} and (found["presence"] == 1.0).all()
    assert SI.detect(_ts(with_co3=False), ("CO3",), tol_ppm=12.0, resolution=TOF).empty
    assert SI.detect(_ts(), ("CO3",), tol_ppm=12.0, resolution=TOF, polarity="+").empty


def test_a_reagent_rows_isotope_lines_at_their_natural_ratio_are_stamped_and_an_overgrown_one_is_not():
    iso = SI.iso_lines(_ts(), RUNG, tol_ppm=12.0, resolution=TOF)
    assert sorted(iso["line"]) == ["M+1 (N/O/H)", "M+2 (18O)"]
    assert np.allclose(iso.sort_values("line")["ratio"], [0.00543, 0.0082], rtol=0.1)
    iso3 = SI.iso_lines(_ts(m2_x=3.0), RUNG, tol_ppm=12.0, resolution=TOF)  # 3x the 18O share: another line there
    assert list(iso3["line"]) == ["M+1 (N/O/H)"]


def test_the_stamp_rows_and_the_profiles_that_declare_source_ions():
    out = SI.measure(_ts(), PR.resolve("NO3"), tol_ppm=12.0, resolution=TOF, reagent_rows=RUNG, log=lambda *a: None)
    rows = SI.stamp_rows(out["found"])
    assert set(rows.loc[rows.role == "reagent", "ion_formula"]) == {"CO3-", "HCO3-"}
    assert set(rows.loc[rows.role == "iso_child", "ion_formula"]) == {"H2NO4-"}
    assert rows.loc[rows.role == "iso_child", "neutral_formula"].isna().all()
    assert out["summary"]["n_iso_lines"] == 2 and not out["summary"]["carried"]
    br = SI.measure(_ts(), PR.resolve("Br"), tol_ppm=12.0, resolution=TOF, carried=True, log=lambda *a: None)
    assert "HN2O6" in br["summary"]["declared"] and "H2CNO6" in br["summary"]["declared"]
    assert PR.resolve("NO3").source_ions and PR.resolve("Br").source_ions and not PR.resolve("Ur").source_ions
    assert SI.iso_shifts("H4BrO2") == [s for s in SI.iso_shifts("H4BrO2") if not s[0].startswith("M+2")]


# --------------------------------------------------------------------------- a batch of a few spectra
def test_a_few_spectrum_batch_whose_reference_spread_is_unmeasured_still_fits_its_axis():
    from peaky.batch import tofaxis as TA
    from tests.test_tofaxis import MZ, _table
    off = 3.2 + np.random.default_rng(9).normal(0, 0.5, len(MZ))
    ax, t = TA.fit_from_table(_table(MZ, off, sigma=np.nan))              # five spectra: no trace spread measured
    assert ax is not None and abs(ax.a - 3.2) < 1.0 and (t.tof_axis_use == "").all()
    assert TA.fit_from_table(_table(MZ, off, sigma=5.0))[0] is None       # a measured noisy spread still excludes
