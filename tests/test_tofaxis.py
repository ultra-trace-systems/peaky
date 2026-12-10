"""batch.tofaxis: the TOF axis the evidence windows read -- a constant or a hinge fitted on every
usable reference ion of the mass-axis probe, weighted by trace cleanliness, with a sigma floor and an
`extrapolated` scope -- and its record on a TOF batch (assign_batch.measure_axis -> mass_axis['tof_axis'])."""
import json

import numpy as np
import pandas as pd
import pytest

from peaky.batch import assign_batch as AB
from peaky.batch import tofaxis as TA
from peaky.chem import reference_ions as RI
from tests.test_massqc import _batch


def _quiet(*a, **k):
    return None


def _table(mz, off, *, sigma=0.8, occ=1.0, height=1.0, found=True):
    n = len(mz)
    col = lambda v: v if np.ndim(v) else [v] * n
    return pd.DataFrame(dict(mz_theory=mz, offset_ppm=off, sigma_ppm=col(sigma), occurrence=col(occ),
                             height=col(height), found=col(found)))


def _hinge(m, a=0.4, s=0.08, m0=220.0):
    return a + s * np.clip(np.asarray(m, float) - m0, 0, None)


MZ = np.array([80, 103, 108, 125, 152, 166, 180, 188, 192, 194, 210, 220, 222, 234, 250, 264, 267, 292], float)


def test_a_flat_axis_is_a_constant_with_the_floor_sigma():
    rng = np.random.default_rng(1)
    ax, t = TA.fit_from_table(_table(MZ, 0.6 + rng.normal(0, 0.3, len(MZ))))
    assert ax.model == "constant" and ax.s == 0.0
    assert ax.a == pytest.approx(0.6, abs=0.3) and ax.sigma == TA.SIGMA_FLOOR_PPM
    assert (t.tof_axis_use == "").all() and t.tof_axis_kept.all()


def test_a_rise_above_a_knee_is_a_hinge_that_predicts_it():
    rng = np.random.default_rng(2)
    ax, _ = TA.fit_from_table(_table(MZ, _hinge(MZ) + rng.normal(0, 0.3, len(MZ))))
    assert ax.model == "hinge" and ax.loo_hinge <= TA.LOO_GAIN * ax.loo_constant
    assert ax.m0 == pytest.approx(220, abs=20) and ax.s == pytest.approx(0.08, rel=0.3)
    assert float(ax.centre(292)) == pytest.approx(float(_hinge(292)), abs=1.0)


def test_off_axis_ions_are_clipped_and_bright_reagent_ions_never_offered():
    rng = np.random.default_rng(3)
    off = _hinge(MZ) + rng.normal(0, 0.3, len(MZ))
    off[[1, 6]] += [11.0, 21.0]                      # an in-instrument small ion, a blend
    h = np.ones(len(MZ)); h[3] = 900.0               # the reagent dimer
    off[3] = -8.0
    ax, t = TA.fit_from_table(_table(MZ, off, height=h))
    assert t.tof_axis_use.iloc[3].startswith("bright")
    assert t.tof_axis_use.iloc[1].startswith("outlier") and t.tof_axis_use.iloc[6].startswith("outlier")
    assert ax.model == "hinge" and ax.n == len(MZ) - 3


def test_a_noisy_trace_weighs_less_than_a_clean_one():
    """A weak, noisy high-mass ion off the curve does not flatten a hinge the clean ions carry."""
    rng = np.random.default_rng(4)
    off = _hinge(MZ) + rng.normal(0, 0.2, len(MZ))
    sig = np.full(len(MZ), 0.6); off[-1] = 1.0; sig[-1] = 3.9      # the top ion reads low and is noisy
    ax, _ = TA.fit_from_table(_table(MZ, off, sigma=sig))
    assert ax.model == "hinge" and float(ax.centre(267)) == pytest.approx(float(_hinge(267)), abs=1.0)


def test_the_usability_gates():
    t = _table(MZ[:4], [0.0] * 4, occ=[0.9, 0.3, 0.9, 0.9], sigma=[0.5, 0.5, 5.0, 0.5], found=[True, True, True, False])
    why = TA.usable(t)
    assert why.iloc[0] == "" and "occurrence" in why.iloc[1] and "sigma" in why.iloc[2] and why.iloc[3] == "not found"
    twin = _table(MZ[:3], [0.0] * 3).assign(twin_ok=[True, False, np.nan])
    assert list(TA.usable(twin)) == ["", "81Br twin disagrees", ""]


def test_too_few_ions_is_no_fit():
    assert TA.fit_from_table(_table(MZ[:2], [0.0] * 2))[0] is None


def test_few_ions_fit_a_constant_or_a_straight_line_from_the_first_ion():
    """A cold chamber run sees few small acids: 3 ions give a constant, 4-5 a constant or a line from the first ion."""
    m3 = np.array([108.0, 176.0, 250.0])
    ax = TA.fit_from_table(_table(m3, [2.0, 2.4, 1.8]))[0]
    assert ax.model == "constant" and ax.n == 3 and abs(ax.a - 2.0) < 0.5
    m5 = np.array([108.0, 176.0, 224.0, 250.0, 292.0])
    rising = 4.9 + 0.0466 * (m5 - 108.0) + np.array([0.3, -0.2, 0.1, -0.1, 0.2])
    ax = TA.fit_from_table(_table(m5, rising))[0]
    assert ax.model == "hinge" and ax.m0 == 108.0 and abs(ax.s - 0.0466) < 0.01 and ax.n == 5
    flat = TA.fit_from_table(_table(m5, [3.0, 3.3, 2.8, 3.1, 2.9]))[0]
    assert flat.model == "constant"


def test_scope_sigma_growth_window_and_round_trip():
    ax = TA.TofAxis(a=0.5, s=0.1, m0=200.0, sigma=2.0, first=80.0, last=290.0, n=20, model="hinge")
    assert not ax.extrapolated(150.0) and ax.extrapolated(300.0) and ax.extrapolated(60.0)
    assert float(ax.sigma_at(150.0)) == 2.0
    assert float(ax.sigma_at(390.0)) == pytest.approx(2.0 + TA.GROWTH_PPM_PER_DA * 100)
    lo, hi = ax.window(250.0)
    assert float(lo) == pytest.approx(5.5 - 6.0) and float(hi) == pytest.approx(5.5 + 6.0)
    back = TA.TofAxis.from_dict(json.loads(json.dumps(ax.as_dict())))
    assert back.as_dict() == ax.as_dict()


def test_the_record_round_trip_keeps_the_leave_one_out_errors():
    """A fitted axis's leave-one-out errors survive a record read and written again (the applied and the residual
    record are both written from an axis read back from the fitted record)."""
    m = MZ
    ax = TA.fit_from_table(_table(m, _hinge(m)))[0]
    assert np.isfinite(ax.loo_constant) and np.isfinite(ax.loo_hinge)
    rec = json.loads(json.dumps(ax.as_dict()))
    back = TA.TofAxis.from_dict(rec)
    assert back.as_dict() == rec
    assert back.as_dict()["loo_constant"] is not None and back.as_dict()["loo_hinge"] is not None
    assert back.residual().as_dict()["loo_hinge"] == rec["loo_hinge"]


def test_fit_from_run_prefers_the_record_and_falls_back_to_the_probe_table(tmp_path):
    (tmp_path / "tables").mkdir()
    rec = TA.TofAxis(a=1.0, sigma=2.0, first=80.0, last=250.0, n=10).as_dict()
    (tmp_path / "batch_summary.json").write_text(json.dumps({"mass_axis": {"tof_axis": {"fitted": True, **rec}}}))
    assert TA.fit_from_run(str(tmp_path)).a == 1.0
    (tmp_path / "batch_summary.json").write_text(json.dumps({"mass_axis": {}}))
    rng = np.random.default_rng(5)
    _table(MZ, 0.7 + rng.normal(0, 0.2, len(MZ))).to_csv(tmp_path / "tables" / "mass_axis.csv", index=False)
    assert TA.fit_from_run(str(tmp_path)).a == pytest.approx(0.7, abs=0.3)


def test_probe_extra_is_the_nitrate_core_on_a_bromide_batch_only():
    assert TA.probe_extra("Br") is not None and len(TA.probe_extra("Br")) == len(RI.get("NO3"))
    assert TA.probe_extra("NO3") is None and TA.probe_extra("Ur") is None


def test_a_tof_batch_is_corrected_by_its_axis_and_records_the_residual():
    refs = RI.nitrate()
    rng = np.random.default_rng(34)
    ts = _batch(rng, refs, offset=lambda mz: float(_hinge(mz)), sigma=0.8)
    out, info, table = AB.measure_axis(ts, "NO3", "tof", log=_quiet)
    assert info["applied"] and info["wave"]["kind"] == TA.KIND
    rec = info["tof_axis"]
    applied = rec["applied"]
    assert applied["model"] == "hinge" and applied["last"] > 290
    ax = TA.TofAxis.from_dict(applied)
    assert float(ax.centre(300)) == pytest.approx(float(_hinge(300)), abs=1.0)
    # the m/z moved by the axis's centre; the levels read the residual: centred at 0, the same spread and span
    assert np.allclose(out[AB.AXIS_COL].to_numpy(), ax.predict(ts["mz"].to_numpy(), extrapolate=True))
    assert rec["a"] == 0 and rec["s"] == 0 and rec["sigma"] == applied["sigma"] and rec["last"] == applied["last"]
    assert AB._levels_mass_axis(info)["tof_axis"]["applied"] == applied
    # held by the caller (a pool, server-side scoring): measured, the fit itself recorded, nothing moved
    out2, info2, _ = AB.measure_axis(ts, "NO3", "tof", hold="a pool of batches", log=_quiet)
    assert out2 is ts and not info2["applied"] and "applied" not in info2["tof_axis"]
    t = info.pop("_tof_axis_table")
    assert set(t.source) == {"reagent"} and "tof_axis_use" in t
    json.dumps(info, default=str)                                   # the record stays JSON-safe
    _, oinfo, _ = AB.measure_axis(ts, "NO3", "orbitrap", log=_quiet)
    assert "tof_axis" not in oinfo and "_tof_axis_table" not in oinfo


def test_the_batch_hands_its_fitted_tof_axis_to_the_evidence_levels():
    rec = TA.TofAxis(a=1.0, sigma=2.0, first=80.0, last=250.0, n=10).as_dict()
    assert AB._levels_mass_axis({"tof_axis": {"fitted": True, **rec}}) == {"tof_axis": {"fitted": True, **rec}}
    assert AB._levels_mass_axis({"tof_axis": {"fitted": False}}) == {}
    assert AB._levels_mass_axis({"applied": False}) == {} and AB._levels_mass_axis(None) == {}


def test_an_end_ions_own_peak_is_inside_the_span():
    """The span's ends are theoretical masses: an end ion's observed peak sits at its m/z plus the axis offset, so a
    position within EDGE_K sigma of the window at an end is inside, and one beyond is extrapolated."""
    ax = TA.TofAxis(a=1.0, sigma=2.0, first=80.0, last=250.0, n=10)
    assert not ax.extrapolated(250.0 * (1 + 3e-6)) and not ax.extrapolated(80.0 * (1 - 4e-6))
    assert ax.extrapolated(250.0 * (1 + 8e-6)) and ax.extrapolated(80.0 * (1 - 6e-6))


def test_the_tof_axis_is_a_correction_model():
    from peaky.batch import massqc as MQ
    ax = TA.TofAxis(a=15.0, s=0.1, m0=200.0, sigma=2.0, first=80.0, last=260.0, n=12, model="hinge")
    back = MQ.fit_from_record(json.loads(json.dumps(ax.as_dict())))
    assert isinstance(back, TA.TofAxis) and back.as_dict() == ax.as_dict()
    mz = np.array([60.0, 150.0, 250.0, 320.0])
    assert MQ.in_scope(ax, mz).all()                                # a TOF axis reaches every m/z
    corr = MQ.apply_correction(ax, mz)
    assert np.allclose(corr, mz * (1 - ax.predict(mz, extrapolate=True) * 1e-6))
    assert np.allclose(MQ.invert_correction(ax, corr), mz, atol=1e-7)
    # beyond the span the correction holds the end value (21 ppm at m/z 260), never the hinge carried on (27 at 320)
    assert np.isnan(ax.predict(320.0)) and ax.predict(320.0, extrapolate=True) == pytest.approx(21.0)
    assert ax.predict(40.0, extrapolate=True) == pytest.approx(15.0)
    assert ax.K == 1 and TA.TofAxis(a=1.0).K == 0 and ax.peak_ppm() == pytest.approx(21.0)
    r = ax.residual()
    assert r.a == 0 and r.s == 0 and r.sigma == ax.sigma and (r.first, r.last) == (ax.first, ax.last)


def test_a_tof_axis_too_small_or_too_large_is_not_applied():
    refs = RI.nitrate()
    rng = np.random.default_rng(7)
    flat = _batch(rng, refs, offset=lambda mz: 0.1, sigma=0.3)
    _out, info, _ = AB.measure_axis(flat, "NO3", "tof", log=_quiet)
    assert not info["applied"] and "nothing to correct" in info["held"]


def test_the_measured_propylamine_probe_fits_a_constant_held_from_the_m_z():
    # the PAm table's six ions as a 9-day propylamine-CIMS TOF batch measured them (1262 spectra, R ~2800 at
    # m/z 200, the server's two-parameter axis applied per file): the offsets scatter +-8 ppm about every smooth
    # form, so the fit is a constant whose sigma is above MAX_APPLY_SIGMA_PPM -- the levels read a wide window,
    # the m/z is not moved
    t = RI.get("PAm")
    off = {41.039: -7.53, 43.054: -12.84, 60.081: 1.18, 102.128: -6.65, 119.154: 3.91, 148.144: 8.48}
    sig = {41.039: 0.88, 43.054: 1.61, 60.081: 0.50, 102.128: 2.22, 119.154: 0.67, 148.144: 3.28}
    k = t["mz"].round(3)
    probe = _table(t["mz"].to_numpy(), k.map(off).to_numpy(), sigma=k.map(sig).to_numpy(), occ=0.98,
                   height=[66.6, 90.1, 2199.7, 9.6, 110.2, 6.1])
    ax, tt = TA.fit_from_table(probe)
    assert (tt["tof_axis_use"] == "").all()            # the reagent ion is no REAGENT_IONS entry, and < 100x the median
    assert ax.model == "constant" and ax.n == 6
    assert ax.a == pytest.approx(1.18, abs=0.01)
    assert ax.sigma == pytest.approx(8.48, abs=0.05) and ax.sigma > TA.MAX_APPLY_SIGMA_PPM
    assert (ax.first, ax.last) == pytest.approx((41.0386, 148.1444), abs=1e-3)
    assert TA.probe_extra("PAm") is None               # a positive reagent: no carried-over nitrate core


def test_the_propylamine_constant_is_the_reagent_ion_s_own_offset():
    # the fit is a 1/sigma^2-weighted median: C3H10N+ has the lowest trace sigma (0.50 ppm, weight 4.0 of 8.2), so the
    # constant lands on that one ion's offset; the six ions' unweighted median is ~ -2.7 ppm. The docs say so.
    t = RI.get("PAm")
    off = {41.039: -7.53, 43.054: -12.84, 60.081: 1.18, 102.128: -6.65, 119.154: 3.91, 148.144: 8.48}
    sig = {41.039: 0.88, 43.054: 1.61, 60.081: 0.50, 102.128: 2.22, 119.154: 0.67, 148.144: 3.28}
    k = t["mz"].round(3)
    probe = _table(t["mz"].to_numpy(), k.map(off).to_numpy(), sigma=k.map(sig).to_numpy(), occ=0.98,
                   height=[66.6, 90.1, 2199.7, 9.6, 110.2, 6.1])
    ax, _tt = TA.fit_from_table(probe)
    assert ax.a == off[60.081]                                  # exactly the reagent ion's offset
    assert np.median(list(off.values())) == pytest.approx(-2.735, abs=1e-9)
    w = {m: 1.0 / s ** 2 for m, s in sig.items()}
    assert w[60.081] == max(w.values()) and w[60.081] / sum(w.values()) == pytest.approx(0.49, abs=0.01)
