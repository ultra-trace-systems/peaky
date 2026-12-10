"""batch.tofselfcal: a TOF batch's mass axis extended by its own peaks (a ladder self-calibration), and the
self-calibrated TofAxis it adopts (batch.tofaxis 0.5.0: forms, a capped continuation, the 'self-calibrated' levels
scope). Synthetic, offline: an imposed axis on peaks of ion compositions the clean-chamber context makes unique,
radical / out-of-window decoys, a dense context, channels of every reagent family."""
import json

import numpy as np
import pandas as pd
import pytest

from peaky.assignment.passes import config as PCfg
from peaky.assignment.passes import core as PC
from peaky.batch import assign_batch as AB
from peaky.batch import tofaxis as TA
from peaky.batch import tofselfcal as SC
from peaky.chem import chemistry as C
from peaky.chem import contexts as CX
from peaky.chem import profiles as PR
from peaky.chem import reference_ions as RI
from tests.test_massqc import _batch

CLEAN = CX.get_context("clean-chamber")
AMBIENT = CX.get_context("ambient-air")


def _quiet(*a, **k):
    return None


def _imposed(m):
    return 2.0 + 0.03 * (np.asarray(m, float) - 100.0)


@pytest.fixture(scope="module")
def sets():
    chans, why = SC.channels("NO3")
    assert chans and not why
    strict, comp = SC.build_sets(CLEAN, chans, "NO3", 97.5, 470.0)
    return chans, strict, comp


def _unique_ions(strict, comp, *, cmin=5, lo=150.0, hi=455.0, ppm=15.0, step=9.0):
    """Strict ions with C >= cmin alone in the competitor set within +-ppm, about `step` Da apart."""
    out, last = [], -1e9
    for i in np.flatnonzero((strict["mz"] >= lo) & (strict["mz"] <= hi) & (strict["neutral"][:, 0] >= cmin)):
        m = strict["mz"][i]
        tol = m * ppm * 1e-6
        if np.searchsorted(comp, m + tol, "right") - np.searchsorted(comp, m - tol) == 1 and m - last >= step:
            out.append(i)
            last = m
    return out


def _decoys(strict, comp, lo=150.0, hi=455.0, ppm=15.0, n=8):
    """Competitor-only masses (a radical, an out-of-window composition) alone within +-ppm."""
    out = []
    for m in comp[(comp >= lo) & (comp <= hi)][::997]:
        tol = m * ppm * 1e-6
        j = np.searchsorted(strict["mz"], m - 1e-6)
        is_strict = j < len(strict["mz"]) and abs(strict["mz"][j] - m) < 1e-6
        if not is_strict and np.searchsorted(comp, m + tol, "right") - np.searchsorted(comp, m - tol) == 1:
            out.append(float(m))
        if len(out) >= n:
            break
    return out


def _ts(ions, *, axis=_imposed, n=8, jitter=0.4, seed=5, extra=()):
    """Peaks of the given ion m/z (and their M+1 at 1.5x a 13C ratio of C10), n spectra, on the imposed axis."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        for m, h, p in ions:
            mz = m * (1 + (float(axis(m)) + rng.normal(0, jitter)) * 1e-6)
            rows.append((f"s{s}", mz, h))
            rows.append((f"s{s}", mz + SC.C13, h * p * 1.5))
        for m in extra:
            rows.append((f"s{s}", m * (1 + (float(axis(m)) + rng.normal(0, jitter)) * 1e-6), 500.0))
    return pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])


# --------------------------------------------------------------------------- formula space and channels
def test_one_ion_composition_reached_through_two_channels_is_one_competitor(sets):
    _chans, _strict, comp = sets
    a, b = C.ion_mz("C10H17NO10", "[M-H]-"), C.ion_mz("C10H16O7", "[M+NO3]-")
    assert abs(a - b) < 1e-9
    assert np.searchsorted(comp, a + 1e-5) - np.searchsorted(comp, a - 1e-5) == 1


def test_competitors_hold_radicals_and_widened_windows_the_candidates_do_not(sets):
    _chans, strict, comp = sets
    rad = C.neutral_mass("C10H15O8") + C.ADDUCT_SHIFTS["[M+NO3]-"]      # an RO2 radical's nitrate cluster
    smz = strict["mz"]
    assert np.min(np.abs(comp - rad)) < 1e-6 and np.min(np.abs(smz - rad)) > 1e-6
    assert len(comp) > len(smz)


@pytest.mark.parametrize("reagent", sorted(PR.PROFILES))
def test_every_reagent_familys_channels_map_or_abstain_cleanly(reagent):
    prof = PR.resolve(reagent)
    chans, why = SC.channels(prof)
    assert chans is not None, why
    assert [c[0] for c in chans] == list(prof.adducts)
    assert all(c[2] == (-1 if prof.polarity == "-" else 1) for c in chans)


def test_a_channel_with_no_ion_composition_fails_the_calibration_closed():
    prof = PR.ReagentProfile(name="naX", label="Na+", polarity="+", adducts=["[M+Na]+", "[M+H]+"],
                             normaliser="tic", reagent_ion_re=None, ranges="", detect_adduct=None)
    chans, why = SC.channels(prof)
    assert chans is None and "[M+Na]+" in why
    ax, rec, tab = SC.run(_ts([(200.0, 1e3, 0.1)]), None, None, context=CLEAN, reagent=prof, log=_quiet)
    assert ax is None and tab is None and not rec["adopted"] and "[M+Na]+" in rec["why"]
    ax, rec, _ = SC.run(_ts([(200.0, 1e3, 0.1)]), None, None, context=None, reagent="NO3", log=_quiet)
    assert ax is None and "context" in rec["why"]


@pytest.mark.parametrize("reagent", ["Br", "I", "Ur"])
def test_bromide_iodide_and_positive_runs_produce_candidates_or_abstain(reagent):
    chans, _ = SC.channels(reagent)
    strict, comp = SC.build_sets(CLEAN, chans, reagent, 97.5, 330.0)
    assert len(strict["mz"]) > 0 and len(comp) >= len(strict["mz"])
    ions = _unique_ions(strict, comp, lo=150.0, hi=320.0)[:12]
    peaks = [(float(strict["mz"][i]), 1e3, float(SC.m1_ratio(strict["counts"][i]))) for i in ions]
    ax, rec, _tab = SC.run(_ts(peaks), None, None, context=CLEAN, reagent=reagent, log=_quiet)
    assert rec["channels"] == list(PR.resolve(reagent).adducts) and isinstance(rec["why"], str)
    assert rec["n"] >= 8 and np.isfinite(rec["density_unique"])      # candidates found; the guard decides
    json.dumps(rec)


def test_a_context_opening_fluorine_is_not_enumerated():
    prof = CX.ContextProfile(label="x", description="x", max_F=4)
    ax, rec, _ = SC.run(_ts([(200.0, 1e3, 0.1)]), None, None, context=prof, reagent="NO3", log=_quiet)
    assert ax is None and "F" in rec["why"]


# --------------------------------------------------------------------------- the ladder on an imposed axis
def test_the_ladder_recovers_an_imposed_axis_and_takes_no_decoy(sets):
    _chans, strict, comp = sets
    ions = _unique_ions(strict, comp)
    assert len(ions) >= 15
    peaks = [(float(strict["mz"][i]), 1e3, float(SC.m1_ratio(strict["counts"][i]))) for i in ions]
    decoys = _decoys(strict, comp)
    assert decoys
    ts = _ts(peaks, extra=decoys)
    seeds = [(float(strict["mz"][i]), float(_imposed(strict["mz"][i]))) for i in ions[:3]]
    ref = pd.DataFrame(dict(mz_theory=[s[0] for s in seeds], offset_ppm=[s[1] for s in seeds], tof_axis_use=""))
    ref_axis = TA.TofAxis(a=float(np.mean(ref.offset_ppm)), sigma=2.0, first=float(ref.mz_theory.min()),
                          last=float(ref.mz_theory.max()), n=3)
    ax, rec, tab = SC.run(ts, ref_axis, ref, context=CLEAN, reagent="NO3", log=_quiet)
    assert rec["adopted"], rec["why"]
    assert ax is not None and ax.scope == TA.SELF_SCOPE and ax.form in TA.FORMS
    g = np.linspace(160.0, 450.0, 30)
    assert np.max(np.abs(ax.predict(g, extrapolate=True) - _imposed(g))) < 1.0
    picked = tab["mz_theory"].to_numpy(float)
    assert not any(np.min(np.abs(picked - d)) < 1e-3 for d in decoys)
    assert (tab["neutral"].map(lambda f: C.parse_formula(f).get("C", 0)) >= SC.MIN_C).all()
    # every calibrant carries its leave-one-out residual, and the axis its leave-one-out shift: never its own zero
    assert tab["loo_ppm"].notna().all() and len(ax.self_cal) == int(tab["kept"].sum())
    assert any(abs(d) > 0 for _m, d in ax.self_cal)
    # `a` is a centre the axis takes, never the form's intercept; held unapplied, the levels' run window reads it
    cg = ax.centre(np.linspace(ax.first, ax.last, 50))
    assert cg.min() - 1e-9 <= ax.a <= cg.max() + 1e-9 and rec["a"] == pytest.approx(ax.a, abs=1e-4)
    from peaky.assignment.levels import context as LCX
    from tests.test_levels_tof import TOF, _file, _summary
    led = _file([("C10H16O6", "[M+NO3]-")])
    held = _summary(TOF, axis=ax)
    ctx = LCX.build_run_context(held, {"f1": led}, LCX.run_windows(held, {"f1": led}), nmin=1)
    assert ctx.run_window[0] == pytest.approx(ax.a, abs=1e-3) and cg.min() - 1e-9 <= ctx.run_window[0] <= cg.max() + 1e-9
    assert rec["loo_sigma"] is not None and rec["n_clipped"] == int((~tab["kept"]).sum())


def test_with_no_reference_ion_the_ladder_starts_at_zero_and_adopts_only_on_strong_evidence(sets):
    _chans, strict, comp = sets
    ions = _unique_ions(strict, comp, ppm=25.0, step=6.0)
    peaks = [(float(strict["mz"][i]), 1e3, float(SC.m1_ratio(strict["counts"][i]))) for i in ions]
    flat = lambda m: 1.5 + 0.0 * np.asarray(m, float)
    ax, rec, tab = SC.run(_ts(peaks, axis=flat), None, None, context=CLEAN, reagent="NO3", log=_quiet)
    assert rec["n_seed"] == 0 and rec["n"] >= SC.NOREF_MIN_SELF
    assert rec["adopted"], rec["why"]
    assert np.isnan(ax.ref_first) and abs(float(ax.centre(300.0)) - 1.5) < 1.0
    few = peaks[:4]
    ax2, rec2, _ = SC.run(_ts(few, axis=flat), None, None, context=CLEAN, reagent="NO3", log=_quiet)
    assert ax2 is None and not rec2["adopted"] and "no reference axis" in rec2["why"]


def test_a_dense_context_is_not_adopted_and_the_record_stays_byte_identical():
    refs = RI.nitrate()
    rng = np.random.default_rng(34)
    ts = _batch(rng, refs, offset=lambda mz: 0.4 + 0.08 * max(0.0, mz - 220.0), sigma=0.8, n=24)
    out0, info0, _ = AB.measure_axis(ts, "NO3", "tof", log=_quiet)
    out1, info1, _ = AB.measure_axis(ts, "NO3", "tof", log=_quiet, context=AMBIENT)
    assert "tof_selfcal" not in info0
    assert not info1["tof_selfcal"]["adopted"] and info1["tof_selfcal"]["why"]
    assert info1["tof_axis"] == info0["tof_axis"] and info1["wave"] == info0["wave"]
    assert np.array_equal(out1["mz"].to_numpy(), out0["mz"].to_numpy())
    assert "scope" not in info1["tof_axis"] and "form" not in info1["tof_axis"]["applied"]
    _o, oinfo, _t = AB.measure_axis(ts, "NO3", "orbitrap", log=_quiet, context=CLEAN)
    assert "tof_selfcal" not in oinfo and "tof_axis" not in oinfo


def test_a_dense_context_with_peaks_to_m_z_1800_abstains_before_its_space_is_built(monkeypatch):
    """An ambient field TOF's persistent peaks reach m/z 1500-2000: its formula space there would need tens of GB.
    The density is read on the m/z 300 window alone and the step stops before anything else is enumerated."""
    import tracemalloc
    called = []
    monkeypatch.setattr(SC, "build_sets", lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError))
    ts = _ts([(250.0, 1e3, 0.1), (900.0, 1e3, 0.3), (1800.0, 1e3, 0.6)])
    ref_axis = TA.TofAxis(a=1.0, sigma=2.0, first=100.0, last=300.0, n=8)
    tracemalloc.start()
    ax, rec, tab = SC.run(ts, ref_axis, None, context=AMBIENT, reagent="NO3", log=_quiet)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert ax is None and tab is None and not called and not rec["adopted"]
    assert "dense context" in rec["why"] and rec["density_unique"] < SC.DENSE_MIN_UNIQUE
    assert rec["mz_max"] == SC.MZ_MAX_SELFCAL and peak < 200e6
    json.dumps(rec)


def test_a_sparse_context_is_enumerated_no_further_than_the_cap(monkeypatch):
    seen = []
    real = SC.build_sets
    monkeypatch.setattr(SC, "build_sets", lambda prof, ch, rg, lo, hi: seen.append(hi) or real(prof, ch, rg, lo, 330.0))
    ts = _ts([(250.0, 1e3, 0.1), (1200.0, 1e3, 0.5), (1800.0, 1e3, 0.6)])
    _ax, rec, _ = SC.run(ts, None, None, context=CLEAN, reagent="NO3", log=_quiet)
    assert seen and seen[0] <= SC.MZ_MAX_SELFCAL * (1 + 60e-6) + 0.01
    assert rec["n_clusters_above_max"] == 4 and rec["n_clusters"] == 2       # each peak and its M+1 line
    cl, _f = SC.clusters(ts)
    assert SC._eligible(cl)["mz"].max() < SC.MZ_MAX_SELFCAL


def test_the_density_of_a_dense_and_a_sparse_context(sets):
    _chans, strict, _comp = sets
    chans, _ = SC.channels("NO3")
    amb, _ = SC.build_sets(AMBIENT, chans, "NO3", 280.0, 320.0)
    assert SC.density(strict) >= SC.DENSE_MIN_UNIQUE > SC.density(amb)


def test_the_13c_line_of_an_observed_neighbour_is_no_calibrant(sets):
    _chans, strict, comp = sets
    ions = _unique_ions(strict, comp)
    # a cluster sitting exactly on an observed bright M-1 neighbour's 13C line: veto it whatever it reads
    i = ions[len(ions) // 2]
    m = float(strict["mz"][i])
    peaks = [(float(strict["mz"][j]), 1e3, float(SC.m1_ratio(strict["counts"][j]))) for j in ions if j != i]
    peaks.append((m, 50.0, float(SC.m1_ratio(strict["counts"][i]))))
    ts = _ts(peaks, extra=())
    nb = pd.DataFrame(dict(sample_item_id=[f"s{s}" for s in range(8)],
                           mz=[(m - SC.C13) * (1 + _imposed(m) * 1e-6)] * 8, height=[2e4] * 8))
    ts = pd.concat([ts, nb], ignore_index=True)
    cl, floor = SC.clusters(ts)
    seed_m = np.array([float(strict["mz"][j]) for j in ions[:3]])
    fit, cal, *_ = SC.ladder(cl, strict, comp, seed_m, _imposed(seed_m), floor)
    assert len(cal) and not (np.abs(cal["mz_theory"].to_numpy() - m) < 1e-4).any()


def test_a_calibrant_set_that_cycles_ends_in_the_intersection(monkeypatch, sets):
    _chans, strict, comp = sets
    base = [dict(cl=k, cluster_mz=200.0 + 10 * k, mz_theory=200.0 + 10 * k, idx=0, offset_ppm=1.0,
                 occurrence=1.0, spread_ppm=0.5, height=1e3, iso_ratio=np.nan, iso_pred=0.1) for k in range(12)]
    A = pd.DataFrame(base[:10], columns=SC.SELECT_COLUMNS)
    B = pd.DataFrame(base[2:12], columns=SC.SELECT_COLUMNS)
    seq = iter([A, B, A, B, A, B, A, B])
    monkeypatch.setattr(SC, "_select", lambda *a, **k: next(seq))
    cl = pd.DataFrame(dict(cl=[0], mz=[200.0], nf=[8], h=[1.0], spread=[0.1], occ=[1.0]))
    fit, cal, rounds, cycle, _k = SC.ladder(cl, strict, comp, np.zeros(0), np.zeros(0), 0.0)
    assert cycle and rounds <= SC.MAX_ITER and set(cal["cl"]) == set(range(2, 10))


def test_the_adoption_guard_refuses_an_axis_that_moves_the_reference_ions():
    m = np.linspace(150, 450, 12)
    fit = SC.fit_points(m, _imposed(m), np.ones(12))
    cal = pd.DataFrame(dict(mz_theory=m))
    ref_axis = TA.TofAxis(a=2.0, sigma=2.0, first=100.0, last=300.0, n=6)
    ref_m = np.array([110.0, 150.0, 190.0, 230.0, 270.0, 300.0])
    ok, why = SC.adopt(fit, cal, ref_axis, ref_m, _imposed(ref_m), 0.9, 0.5)
    assert ok, why
    bad = _imposed(ref_m) + np.array([0, 0, 8.0, -8.0, 0, 0])            # 2 of 6 off by 8 ppm
    ok, why = SC.adopt(fit, cal, ref_axis, ref_m, bad, 0.9, 0.5)
    assert not ok and "reference ions off" in why
    near = pd.DataFrame(dict(mz_theory=np.linspace(150, 310, 12)))
    ok, why = SC.adopt(fit, near, ref_axis, ref_m, _imposed(ref_m), 0.9, 0.5)
    assert not ok and "reach" in why


def test_a_reference_ion_is_judged_at_its_leave_one_out_prediction():
    """A seed weighs REF_WEIGHT calibrants: a flexible form bends through one 9 ppm off at the span's low end, and a
    check against that fit passes by construction; the axis refitted without it predicts it 9 ppm off."""
    rng = np.random.default_rng(1)
    cm = np.linspace(160, 450, 14)
    sm = np.array([105.0, 200.0, 250.0])
    sy = _imposed(sm) + np.array([9.0, 0.0, 0.0])
    m, y = np.r_[sm, cm], np.r_[sy, _imposed(cm) + rng.normal(0, 0.3, len(cm))]
    w = np.r_[np.full(3, SC.REF_WEIGHT), np.ones(len(cm))]
    fit = SC.fit_points(m, y, w)
    assert np.all(np.abs(sy - fit.centre(sm)) < 3.0)                    # the fit through it agrees with it
    err = SC.loo_errors(fit, m, y, w, np.arange(3))
    assert abs(err[0]) > 6.0 and np.all(np.abs(err[1:]) < 2.0)
    cal = pd.DataFrame(dict(mz_theory=cm))
    ref_axis = TA.TofAxis(a=2.0, sigma=2.0, first=105.0, last=250.0, n=3)
    assert SC.adopt(fit, cal, ref_axis, sm, sy, 0.9, 0.5)[0]
    ok, why = SC.adopt(fit, cal, ref_axis, sm, sy, 0.9, 0.5, ref_err=err)
    assert not ok and "leave-one-out" in why


def test_the_robust_rule_draws_no_line_through_four_or_five_ions():
    """The median-absolute LOO rule picks the hinge on >= MIN_IONS ions only: on five ions scattered about 0 it would
    have drawn a straight line the RMS rule refuses."""
    m = np.array([110.0, 150.0, 190.0, 230.0, 270.0])
    y = np.array([-0.3, 2.7, -1.3, 0.7, 1.8])
    w = np.ones(5)
    rc, rh = TA._loo(m, y, w, False, robust=True), TA._loo_line(m, y, w, robust=True)
    assert rh <= TA.LOO_GAIN * rc and not TA._loo_line(m, y, w) <= TA.LOO_GAIN * TA._loo(m, y, w, False)
    ax = TA.fit(m, y)
    assert ax.model == "constant" and ax.selected_by == ""


def test_model_selection_prefers_the_tof_form_that_keeps_rising():
    """sqrt(m/z) = a t + b + c t^2: the c term's error grows as sqrt(m); A + B/sqrt(m) would flatten above 400."""
    rng = np.random.default_rng(3)
    m = np.linspace(110, 500, 30)
    y = 1.0 - 30.0 / np.sqrt(m) + 0.9 * np.sqrt(m / 100.0) * 3 + rng.normal(0, 0.2, len(m))
    y[[4, 17]] += [7.0, -6.0]                                            # two blends: the median LOO ignores them
    fit = SC.fit_points(m, y, np.ones(len(m)))
    assert fit.form in ("tof3", "line")
    true = lambda x: 1.0 - 30.0 / np.sqrt(x) + 2.7 * np.sqrt(x / 100.0)
    assert abs(float(fit.fn(480.0)[0]) - true(480.0)) < 0.6
    flat = SC.fit_points(m, 2.0 + rng.normal(0, 0.2, len(m)), np.ones(len(m)))
    assert flat.form == "const"


# --------------------------------------------------------------------------- the self-calibrated TofAxis
def _self_axis(**kw):
    d = dict(a=1.0, sigma=2.0, first=150.0, last=400.0, n=30, model="self-calibrated line", form="line",
             coef=(1.0, 2.0), slope_cap=SC.SLOPE_CAP, cont_da=SC.CONT_MAX_DA, scope=TA.SELF_SCOPE,
             ref_first=100.0, ref_last=300.0, self_sigma=1.2, self_cal=((350.0, 0.7), (380.0, -0.4)))
    d.update(kw)
    return TA.TofAxis(**d)


def test_the_continuation_is_capped_in_slope_and_length_then_held():
    ax = _self_axis()                                                    # 0.02 ppm/Da inside: under the cap
    assert float(ax.centre(400.0)) == pytest.approx(9.0)
    assert float(ax.predict(430.0, extrapolate=True)) == pytest.approx(9.6)
    held = 9.0 + 0.02 * SC.CONT_MAX_DA
    assert float(ax.predict(1100.0, extrapolate=True)) == pytest.approx(held)
    steep = _self_axis(coef=(1.0, 30.0))                                 # 0.3 ppm/Da inside: continued at 0.1
    end = float(steep.centre(400.0))
    assert float(steep.predict(420.0, extrapolate=True)) == pytest.approx(end + 0.1 * 20)
    assert float(steep.predict(900.0, extrapolate=True)) == pytest.approx(end + 0.1 * SC.CONT_MAX_DA)
    # MAX_APPLY_PPM is judged over the batch's range, the continuation included
    assert steep.peak_ppm((60.0, 1100.0)) == pytest.approx(end + 0.1 * SC.CONT_MAX_DA, abs=1e-6)
    assert steep.peak_ppm() == pytest.approx(end)
    assert np.isnan(ax.predict(430.0)) and ax.K == 1 and _self_axis(form="const", coef=(2.0,)).K == 0


def test_the_self_calibrated_scope_and_its_leave_one_out_shift():
    ax = _self_axis()
    r = ax.residual()
    assert r.scope == TA.SELF_SCOPE and r.self_cal == ax.self_cal and float(r.centre(350.0)) == 0.0
    # inside the reference span: calibrated; the self-only span: calibrated while self_sigma <= the cap
    assert not r.extrapolated(250.0) and not r.extrapolated(350.0) and r.extrapolated(470.0)
    assert float(r.sigma_at(350.0)) == 2.0
    loose = _self_axis(self_sigma=3.1).residual()
    assert not loose.extrapolated(250.0) and loose.extrapolated(350.0)
    assert float(loose.sigma_at(350.0)) == pytest.approx(3.1) and float(loose.sigma_at(250.0)) == 2.0
    noref = _self_axis(ref_first=float("nan"), ref_last=float("nan"), self_sigma=2.9).residual()
    assert noref.extrapolated(200.0)
    assert ax.self_delta(350.0) == pytest.approx(0.7) and ax.self_delta(351.0) == 0.0
    back = TA.TofAxis.from_dict(json.loads(json.dumps(r.as_dict())))
    assert back.as_dict() == r.as_dict() and back.self_cal == ((350.0, 0.7), (380.0, -0.4))
    back = TA.TofAxis.from_dict(json.loads(json.dumps(ax.as_dict())))
    assert back.as_dict() == ax.as_dict() and float(back.centre(500.0)) == pytest.approx(float(ax.centre(500.0)))


def test_a_reference_axis_record_has_no_new_key():
    ax = TA.TofAxis(a=0.4, s=0.08, m0=220.0, sigma=2.0, first=80.0, last=300.0, n=20, model="hinge")
    assert set(ax.as_dict()) == {"model", "a", "s", "m0", "sigma", "first", "last", "n", "growth", "loo_constant",
                                 "loo_hinge", "version", "kind"}
    assert set(ax.residual().as_dict()) == set(ax.as_dict())


# --------------------------------------------------------------------------- one owner of the m/z trend
def test_an_applied_m_z_dependent_tof_axis_owns_the_trend():
    hinge = TA.TofAxis(a=0.4, s=0.08, m0=220.0, sigma=2.0, first=80.0, last=300.0, n=20, model="hinge")
    const = TA.TofAxis(a=2.0, sigma=2.0, first=80.0, last=300.0, n=20)
    rec = lambda ax: {"applied": True, "tof_axis": {"fitted": True, "applied": ax.as_dict()}}
    assert AB._axis_trend_owner(rec(hinge)) == "tof_axis"
    assert AB._axis_trend_owner(rec(_self_axis())) == "tof_axis"
    assert AB._axis_trend_owner(rec(const)) is None
    assert AB._axis_trend_owner({"applied": True, "wave": {"model": "locks"}}) is None
    assert AB._axis_trend_owner({"applied": False, "tof_axis": {"fitted": True}}) is None
    assert "axis_trend_owner" in PCfg.PassConfig.RUNTIME_FIELDS


def test_calibrate_fits_no_trend_on_top_of_the_owning_axis():
    from tests.test_c42_centre import _backbone_ledger
    cfg = PCfg.PassConfig()
    assert PC.calibrate(_backbone_ledger(with_pattern=True), cfg, log=_quiet) and cfg.cal_b is not None
    owned = PCfg.PassConfig(axis_trend_owner="tof_axis")
    logs = []
    assert PC.calibrate(_backbone_ledger(with_pattern=True), owned, log=logs.append)
    assert owned.cal_b is None and owned.cal_mu == cfg.cal_mu
    assert any("owns the m/z-dependent centre" in x for x in logs)


# --------------------------------------------------------------------------- applying it: the batch's whole m/z range
def test_an_axis_whose_continuation_passes_max_apply_over_the_batchs_range_is_held():
    steep = _self_axis(coef=(-50.0, 18.0), first=150.0, last=420.0)        # +25.6 ppm at 420, 0.18 ppm/Da there
    end = float(steep.centre(420.0))
    assert end < TA.MAX_APPLY_PPM < end + SC.SLOPE_CAP * SC.CONT_MAX_DA
    rec = {"fitted": True, **steep.as_dict()}
    inside = pd.DataFrame(dict(sample_item_id="s0", mz=np.linspace(160.0, 410.0, 30), height=1e3))
    wide = pd.DataFrame(dict(sample_item_id="s0", mz=np.linspace(160.0, 900.0, 30), height=1e3))
    _ts1, info1, _ = AB._apply_tof_axis(inside, {"tof_axis": dict(rec)}, None, None, _quiet)
    assert "held" not in info1 and info1["max_abs_ppm"] == pytest.approx(steep.peak_ppm((160.0, 410.0)), abs=1e-3)
    _ts2, info2, _ = AB._apply_tof_axis(wide, {"tof_axis": dict(rec)}, None, None, _quiet)
    assert "above" in info2["held"] and info2["max_abs_ppm"] > TA.MAX_APPLY_PPM
    assert info2["tof_axis"] == rec                                        # held: the record is the axis's own


def test_same_air_registration_never_replaces_a_self_calibrated_axis():
    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import context as LCX
    from peaky.assignment.levels import sameair as SA
    from peaky.assignment.levels import source as SRC
    from tests.test_levels_sameair import ACIDS, _ledgers, _ts as _sa_ts, _walks
    from tests.test_levels_tof import TOF, _summary
    neu = ACIDS[4:]
    own = _walks(neu, seed=31)
    me_ts = _sa_ts(neu, ["[M+NO3]-"], seed=32, own=own, mz_ppm=0.4)
    levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+Br]-", evidence_level="4b"))
    partner = SA.SameAir.from_frames("bromide run", "Br", _sa_ts(neu, ["[M+Br]-"], seed=33, own=own), levels=levels)
    table = pd.DataFrame(dict(mz_theory=np.linspace(80, 200, 8), offset_ppm=0.4, sigma_ppm=0.5, occurrence=1.0,
                              height=1.0, found=True, source="reagent"))
    selfax = _self_axis(form="const", coef=(0.4,), a=0.4, first=80.0, last=200.0, ref_first=80.0, ref_last=150.0)
    s = _summary(TOF, axis=selfax)
    src = EV.source_from_frames(_ledgers([(n, "[M+NO3]-") for n in neu], ppm=0.4),
                                run_inputs=SRC.RunInputs(summary=s, ts=me_ts), mode="run")
    rec = SRC.attach_same_air(src, partner, axis_table=table)
    ax = LCX.tof_axis_of(src.summary)
    assert ax.scope == TA.SELF_SCOPE and ax.self_cal == selfax.self_cal and ax.last == pytest.approx(200.0)
    assert rec["registered"]["n_used"] == 0 and "self-calibrated" in rec["registered"]["why"]
