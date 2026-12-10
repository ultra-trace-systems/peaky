"""timeseries.observable_ids and the selection stages on observables.

Synthetic tables only. A resolution model is FWHM in Th = coef * m ** exponent
(+ offset) -- chem.resolution.Resolution, as batch_summary['resolution'] records it."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky.batch import sampling as SS  # noqa: E402
from peaky.batch import timeseries as TS  # noqa: E402
from peaky.chem.resolution import Resolution  # noqa: E402

TOF = Resolution.from_r(7700.0)                  # HWHM at m/z 200 = 64.9 ppm; 0.4 HWHM = 26 ppm
# an Orbitrap: R = 200 000 at m/z 200 falling as m^-1/2 -> FWHM = m^1.5 / (R200 * sqrt(200))
ORBI = Resolution(coef=1.0 / (200_000.0 * 200.0 ** 0.5), exponent=1.5)


def _ppm(m, p):
    return m * (1 + p * 1e-6)


def _hwhm_ppm(res, m):
    return res.hwhm(m) / m * 1e6


def test_no_model_is_bin_ids_exactly():
    rng = np.random.default_rng(0)
    mz = np.r_[100 + rng.normal(0, 1e-4, 50), 250 + rng.normal(0, 3e-4, 50), [400.0, _ppm(400.0, 5.5)]]
    pk = pd.DataFrame({"sample_item_id": rng.choice(["a", "b", "c"], len(mz)), "mz": mz,
                       "height": rng.uniform(1, 1e3, len(mz))})
    pk.loc[7, "height"] = np.nan                                     # a dropped row stays -1
    for tol in (5.0, 6.0):
        assert np.array_equal(TS.observable_ids(pk, tol_ppm=tol), TS.bin_ids(pk, tol_ppm=tol))
        assert np.array_equal(TS.observable_ids(pk, resolution=None, tol_ppm=tol),
                              TS.bin_ids(pk, tol_ppm=tol))


def test_high_resolution_gives_the_6ppm_bins():
    # every pair 0.4 HWHM apart is far below 6 ppm on an Orbitrap: the gap stays 6 ppm
    rng = np.random.default_rng(1)
    centres = np.sort(rng.uniform(60, 900, 400))
    centres = centres[np.r_[True, np.diff(centres) / centres[:-1] * 1e6 > 10.0]]   # distinct ions
    mz = np.concatenate([c * (1 + rng.normal(0, 1.0, 30) * 1e-6) for c in centres])
    # each ion read once in each of 30 spectra (one spectrum holds one pick of an ion: two picks of
    # one spectrum ~1 ppm apart would be two resolved ions, which the clump split separates)
    pk = pd.DataFrame({"sample_item_id": np.tile([f"s{i:02d}" for i in range(30)], len(centres)), "mz": mz,
                       "height": rng.uniform(1, 1e4, len(mz))})
    assert max(ORBI.dedup_ppm(m) for m in (60.0, 900.0)) < 6.0
    assert np.array_equal(TS.observable_ids(pk, resolution=ORBI, tol_ppm=6.0),
                          TS.bin_ids(pk, tol_ppm=6.0))
    # the model as batch_summary records it (a dict) reads the same
    assert np.array_equal(TS.observable_ids(pk, resolution=ORBI.as_dict(), tol_ppm=6.0),
                          TS.bin_ids(pk, tol_ppm=6.0))


def _tof_jitter_batch():
    """One ion at m/z 200 read in 9 spectra, its centroid jittering +-13 ppm
    (6.5 ppm steps: every consecutive pair is > 6 ppm apart), plus a second ion
    far away so the table has more than one unit."""
    offs = [-13.0, -6.5, 0.0, 6.5, 13.0, -13.0, 0.0, 13.0, 6.5]
    rows = [dict(sample_item_id=f"s{i}", mz=_ppm(200.0, o), height=1e3) for i, o in enumerate(offs)]
    rows += [dict(sample_item_id=f"s{i}", mz=_ppm(350.0, 0.0), height=5e2) for i in range(9)]
    return pd.DataFrame(rows)


def test_tof_jitter_is_one_observable_where_6ppm_bins_give_several():
    pk = _tof_jitter_batch()
    ion = (pk["mz"] < 300).to_numpy()
    bins = TS.bin_ids(pk, tol_ppm=6.0)
    obs = TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0)
    assert len(set(bins[ion].tolist())) == 5
    assert len(set(obs[ion].tolist())) == 1
    assert len(set(obs.tolist())) == 2
    # numbered 0.. in ascending m/z, like bin_ids
    assert obs[ion][0] == 0 and obs[~ion][0] == 1


def test_two_ions_point3_hwhm_one_observable_point6_two():
    h = _hwhm_ppm(TOF, 200.0)
    for sep, n_expect in ((0.3, 1), (0.6, 2)):
        pk = pd.DataFrame({"sample_item_id": ["a", "a", "b", "b"],
                           "mz": [200.0, _ppm(200.0, sep * h), 200.0, _ppm(200.0, sep * h)],
                           "height": [1e3, 8e2, 9e2, 7e2]})
        obs = TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0)
        assert len(set(obs.tolist())) == n_expect, (sep, obs)
        assert len(set(TS.bin_ids(pk, tol_ppm=6.0).tolist())) == 2       # both > 6 ppm


def test_a_scalar_resolving_power_and_the_offset_term():
    pk = _tof_jitter_batch()
    assert np.array_equal(TS.observable_ids(pk, resolution=7700.0, tol_ppm=6.0),
                          TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0))
    # a TOF rational model with a constant width term widens the gap at low m/z
    wide = Resolution(coef=1.0 / 7700.0, exponent=1.0, offset=0.02)
    pk2 = pd.DataFrame({"sample_item_id": ["a", "b"], "mz": [100.0, _ppm(100.0, 60.0)], "height": [1.0, 1.0]})
    assert len(set(TS.observable_ids(pk2, resolution=TOF, tol_ppm=6.0).tolist())) == 2
    assert len(set(TS.observable_ids(pk2, resolution=wide, tol_ppm=6.0).tolist())) == 1


def test_the_gap_is_never_below_the_tolerance():
    # a model so sharp that 0.4 HWHM is 0.1 ppm: the tolerance still binds (7 ppm pair -> two at 6, one at 8)
    sharp = Resolution.from_r(2e6)
    pk = pd.DataFrame({"sample_item_id": ["a", "b"], "mz": [300.0, _ppm(300.0, 7.0)], "height": [1.0, 1.0]})
    assert len(set(TS.observable_ids(pk, resolution=sharp, tol_ppm=6.0).tolist())) == 2
    assert len(set(TS.observable_ids(pk, resolution=sharp, tol_ppm=8.0).tolist())) == 1


# --------------------------------------------------------------------------- the stages
def _stage_batch():
    """12 samples; a jittering TOF ion at m/z 200 present in every sample (its 6 ppm
    sub-bins scattered), and background ions at fixed m/z."""
    rng = np.random.default_rng(3)
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    offs = [-13.0, -6.5, 0.0, 6.5, 13.0]
    rows = []
    for i in range(12):
        sid = f"s{i:02d}"
        t = t0 + pd.Timedelta(minutes=10 * i)
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=_ppm(200.0, offs[i % 5]), height=2e3))
        for m in (150.0, 260.0, 410.0):
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=_ppm(m, rng.normal(0, 0.5)), height=1e3))
        for k in range(40):                                       # faint rows pin the edge
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0 + 10.0 * k, height=10.0))
    return pd.DataFrame(rows)


def test_cover_counts_observables_with_a_model():
    pk = _stage_batch()
    a = SS.select_cover_samples(pk, k_min=1, k_max=5)
    b = SS.select_cover_samples(pk, k_min=1, k_max=5, resolution=TOF)
    ma, mb = a.attrs["selection"], b.attrs["selection"]
    assert ma["unit"] == "bin" and mb["unit"] == "observable"
    # the jittering ion is 5 universe bins without the model and 1 observable with it
    assert ma["n_bins"] - mb["n_bins"] == 4
    # no model: byte-identical to the call without the argument
    c = SS.select_cover_samples(pk, k_min=1, k_max=5, resolution=None)
    assert c.equals(a) and c.attrs["selection"] == ma


def test_residual_universe_reads_a_jittering_ion_as_covered():
    pk = _stage_batch()
    # assign s00 only: the ion sits at -13 ppm there; elsewhere it is at another 6 ppm sub-bin
    r_bins = SS.residual_universe(pk, assigned=["s00"], min_sn=5.0)
    r_obs = SS.residual_universe(pk, assigned=["s00"], min_sn=5.0, resolution=TOF)
    near = lambda r: r[(r["bin_mz"] > 199) & (r["bin_mz"] < 201)]       # noqa: E731
    assert len(near(r_bins)) == 4          # four uncovered sub-bins of one ion, each a target
    assert len(near(r_obs)) == 0           # one observable, present in the assigned file
    assert r_bins.attrs["residual"]["unit"] == "bin" and r_obs.attrs["residual"]["unit"] == "observable"
    # no model: identical to the call without the argument
    r_none = SS.residual_universe(pk, assigned=["s00"], min_sn=5.0, resolution=None)
    assert r_none.equals(r_bins) and r_none.attrs == r_bins.attrs


def test_residual_cover_targets_observables_and_keeps_the_6ppm_bin_column():
    pk = _stage_batch()
    # nothing assigned: every ion is residual; with the model the jittering ion is one target
    r_obs = SS.residual_universe(pk, assigned=[], min_sn=5.0, resolution=TOF)
    assert "observable" in r_obs.columns
    ion = r_obs[(r_obs["bin_mz"] > 199) & (r_obs["bin_mz"] < 201)]
    assert len(ion) == 1
    # `bin` stays a 6 ppm bin number of build_matrix (that of the observable's brightest row)
    b6 = TS.bin_ids(pk, tol_ppm=SS.BATCH_TOL_PPM)
    assert int(ion["bin"].iloc[0]) in set(b6[(pk["mz"] > 199).to_numpy() & (pk["mz"] < 201).to_numpy()].tolist())
    sel = SS.select_residual_cover(pk, r_obs, frac_of_max=0.5, k_max=10, resolution=TOF)
    assert sel.attrs["selection"]["n_bins"] == len(r_obs)
    assert sel.attrs["selection"]["achieved_coverage"] == 1.0
    assert set(sel.attrs["covered_by"]) == set(r_obs["observable"].astype(int))


def test_residual_bin_column_is_the_brightest_rows_6ppm_bin_not_the_observable():
    # an ion jittering over five 6 ppm sub-bins, brightest at its +13 ppm reading: the
    # residual row's `bin` must be THAT row's bin of build_matrix, never the observable id
    rows = []
    offs = [-13.0, -6.5, 0.0, 6.5, 13.0]
    for i, o in enumerate(offs * 2):
        sid = f"s{i:02d}"
        rows.append(dict(sample_item_id=sid, mz=_ppm(200.0, o), height=9e3 if o == 13.0 else 2e3))
        rows += [dict(sample_item_id=sid, mz=500.0 + 10.0 * k, height=10.0) for k in range(30)]
    pk = pd.DataFrame(rows)
    r = SS.residual_universe(pk, assigned=[], min_sn=5.0, resolution=TOF)
    ion = r[(r["bin_mz"] > 199) & (r["bin_mz"] < 201)]
    assert len(ion) == 1
    b6 = TS.bin_ids(pk, tol_ppm=SS.BATCH_TOL_PPM)
    brightest = int(pk["height"].to_numpy().argmax())
    assert int(ion["bin"].iloc[0]) == int(b6[brightest])
    assert int(ion["bin"].iloc[0]) != int(ion["observable"].iloc[0])
    # the unit's span over the batch rides along (the trace-first residual scope reads it)
    assert ion["mz_lo"].iloc[0] == pytest.approx(_ppm(200.0, -13.0))
    assert ion["mz_hi"].iloc[0] == pytest.approx(_ppm(200.0, 13.0))


def test_residual_cover_refuses_a_unit_mismatch():
    pk = _stage_batch()
    r_obs = SS.residual_universe(pk, assigned=[], min_sn=5.0, resolution=TOF)
    r_bin = SS.residual_universe(pk, assigned=[], min_sn=5.0)
    with pytest.raises(ValueError, match="disagree on the unit"):
        SS.select_residual_cover(pk, r_obs, k_max=10)                  # observables read as bins
    with pytest.raises(ValueError, match="disagree on the unit"):
        SS.select_residual_cover(pk, r_bin, k_max=10, resolution=TOF)  # bins read as observables


def test_cover_on_observables_drops_the_rows_the_matrix_drops():
    # two rows without an m/z (dropped: unit -1) in two samples must not become a unit
    pk = _stage_batch()
    bad = pd.DataFrame({"sample_item_id": ["s00", "s01"], "datetime_utc": pk["datetime_utc"].iloc[:2].to_numpy(),
                        "mz": [np.nan, np.nan], "height": [1e3, 1e3]})
    pk2 = pd.concat([pk, bad], ignore_index=True)
    m_obs = SS.select_cover_samples(pk2, k_min=1, k_max=5, resolution=ORBI).attrs["selection"]
    m_bin = SS.select_cover_samples(pk2, k_min=1, k_max=5).attrs["selection"]
    assert m_obs["n_bins_total"] == m_bin["n_bins_total"] and m_obs["n_bins"] == m_bin["n_bins"]


def test_episode_universe_on_observables():
    # a plume ion in 4 consecutive spectra of 60, its centroid jittering over 3 sub-bins
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    offs = {20: -13.0, 21: 0.0, 22: 13.0, 23: 0.0}
    for i in range(60):
        sid = f"s{i:02d}"
        t = t0 + pd.Timedelta(minutes=5 * i)
        if i in offs:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=_ppm(300.0, offs[i]), height=5e3))
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=150.0, height=1e3))
        for k in range(30):
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0 + 10.0 * k, height=10.0))
    pk = pd.DataFrame(rows)
    e_bins = SS.episode_universe(pk)
    e_obs = SS.episode_universe(pk, resolution=TOF)
    # 6 ppm bins: each sub-bin is in < 3 spectra (two at 0 ppm, one each at +-13): no episodic bin
    assert len(e_bins) == 0
    assert len(e_obs) == 1 and int(e_obs["n_present"].iloc[0]) == 4
    assert e_obs.attrs["episode_meta"]["unit"] == "observable"
    e_none = SS.episode_universe(pk, resolution=None)
    assert e_none.equals(e_bins) and e_none.attrs == e_bins.attrs


def test_unit_ids_helper():
    pk = _tof_jitter_batch()
    assert np.array_equal(SS.unit_ids(pk, tol_ppm=6.0), TS.bin_ids(pk, tol_ppm=6.0))
    assert np.array_equal(SS.unit_ids(pk, tol_ppm=6.0, resolution=TOF),
                          TS.observable_ids(pk, tol_ppm=6.0, resolution=TOF))


def test_observables_are_unions_of_bins():
    # the observable gap is never below the tolerance, so a new observable starts only where
    # a new bin starts: every tol_ppm bin (what the merge and the admission table see) lies
    # inside exactly one observable
    rng = np.random.default_rng(11)
    mz = np.sort(rng.uniform(80, 700, 4000))
    pk = pd.DataFrame({"sample_item_id": rng.choice(list("abcdef"), len(mz)), "mz": mz,
                       "height": rng.uniform(1, 1e3, len(mz))})
    b = TS.bin_ids(pk, tol_ppm=6.0)
    o = TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0)
    per_bin = pd.DataFrame({"b": b, "o": o}).groupby("b")["o"].nunique()
    assert (per_bin == 1).all()
    assert len(np.unique(o)) < len(np.unique(b))


# --------------------------------------------------------------------------- no unit wider than one FWHM
def _span_fwhm(pk, ids, res):
    d = pd.DataFrame({"o": ids, "mz": pk["mz"].to_numpy()})[ids >= 0]
    g = d.groupby("o")["mz"].agg(["min", "max"])
    return (g["max"] - g["min"]).to_numpy() / TS.observable_fwhm(0.5 * (g["min"] + g["max"]).to_numpy(), res)


def test_a_dense_comb_does_not_chain_into_one_observable():
    # peaks every 0.3 HWHM (each pair below the 0.4 HWHM gap, above the 6 ppm tolerance) over 3 Th:
    # the pairwise gap alone chains them into ONE 3-Th observable
    step = 0.3 * TOF.hwhm(300.0)
    mz = 300.0 + step * np.arange(int(3.0 / step) + 1)
    pk = pd.DataFrame({"sample_item_id": np.where(np.arange(len(mz)) % 2, "a", "b"), "mz": mz,
                       "height": 1e3})
    gap_only = TS._gap_rule(pk, 6.0, lambda m: TS.observable_gap_ppm(m, TOF, tol_ppm=6.0),
                            "mz", "height", "sample_item_id")
    assert len(np.unique(gap_only)) == 1                       # what the pairwise rule did
    o = TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0)
    assert len(np.unique(o)) >= int(3.0 / TOF.fwhm(301.5))     # ~ one per resolution element
    assert (_span_fwhm(pk, o, TOF) <= TS.OBSERVABLE_MAX_FWHM + 1e-9).all()
    # still unions of 6 ppm bins
    b = TS.bin_ids(pk, tol_ppm=6.0)
    assert (pd.DataFrame({"b": b, "o": o}).groupby("b")["o"].nunique() == 1).all()


def test_a_jittering_ion_stays_one_observable():
    # one ion read in 200 spectra, its centroid anywhere within +-50 ppm (FWHM 130 ppm at m/z 200)
    rng = np.random.default_rng(4)
    mz = 200.0 * (1 + rng.uniform(-50, 50, 200) * 1e-6)
    pk = pd.DataFrame({"sample_item_id": [f"s{i}" for i in range(200)], "mz": mz, "height": 1e3})
    assert len(np.unique(TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0))) == 1
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=6.0))) >= 1


def test_a_single_bin_wider_than_fwhm_is_never_split():
    # 41 peaks 5 ppm apart (one 6 ppm bin, 200 ppm wide) under a model 100 ppm wide: observables nest bins
    sharp = Resolution.from_r(10_000.0)
    mz = 400.0 * (1 + 5e-6 * np.arange(41))
    pk = pd.DataFrame({"sample_item_id": "a", "mz": mz, "height": 1.0})
    assert len(np.unique(TS.bin_ids(pk, tol_ppm=6.0))) == 1
    assert len(np.unique(TS.observable_ids(pk, resolution=sharp, tol_ppm=6.0))) == 1


def test_wide_groups_split_at_their_largest_bin_boundary():
    # three clusters chained by 20 ppm steps; the widest internal step (24 ppm, < the 26 ppm gap)
    # is where the first split goes
    m0 = 200.0
    offs = np.r_[0, 20, 40, 64, 84, 104, 124, 144, 164]          # one chain, 164 ppm > FWHM 130 ppm
    pk = pd.DataFrame({"sample_item_id": "a", "mz": m0 * (1 + offs * 1e-6), "height": 1.0})
    o = TS.observable_ids(pk, resolution=TOF, tol_ppm=6.0)
    assert o.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]


def test_observable_ids_needs_the_tolerance_spelled_out():
    pk = _tof_jitter_batch()
    with pytest.raises(TypeError):
        TS.observable_ids(pk, resolution=TOF)                     # no silent 5 ppm default
    with pytest.raises(TypeError):
        TS.observable_gap_ppm(200.0, TOF)


# --------------------------------------------------------------------------- the width-model guard
R323 = Resolution(coef=(200 / 323.0) / 200 ** 0.5, exponent=0.5)   # a TOF read at R(200) = 323


def _tof_like_spectra(n=20, seed=8):
    """TOF-like spectra at R ~ 8 000: per nominal mass three peaks >= 2 FWHM apart, and 3 % of
    them with a neighbour 0.4 FWHM away (a fit-resolved pair)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for nom in range(100, 600):
            for off in (-0.15, 0.0, 0.2):
                m = nom + off + rng.normal(0, 2e-6 * nom)
                rows.append((f"s{i:02d}", m, 1e3))
                if rng.random() < 0.03:
                    rows.append((f"s{i:02d}", m + 0.4 * m / 8000.0, 5e2))
    return pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])


def test_width_guard_trusts_a_plausible_model():
    pk = _tof_like_spectra()
    rec = SS.width_model_check(pk, Resolution.from_r(8000.0), instrument_class="tof")
    assert rec["trusted"] and rec["reason"] is None
    assert rec["nn_q_hwhm"] >= rec["nn_min_hwhm"] == 0.3 and rec["r_at_200"] == pytest.approx(8000.0)


def test_width_guard_refuses_r323_on_a_tof_like_batch():
    pk = _tof_like_spectra()
    rec = SS.width_model_check(pk, R323, instrument_class="tof")
    assert not rec["trusted"]
    assert "outside the plausible tof range" in rec["reason"]
    assert "too wide" in rec["reason"] and rec["nn_q_hwhm"] < rec["nn_min_hwhm"]
    # without a class the model's own (R < 50 000 -> tof) decides the range
    assert not SS.width_model_check(pk, R323)["trusted"]


def test_width_guard_range_alone_and_no_model():
    pk = _tof_like_spectra(n=3)
    rec = SS.width_model_check(pk, Resolution.from_r(200_000.0), instrument_class="tof")
    assert not rec["trusted"] and "outside the plausible tof range" in rec["reason"]
    assert "too wide" not in rec["reason"]                  # too narrow is not a spacing failure
    assert SS.width_model_check(pk, ORBI, instrument_class="orbitrap")["trusted"]
    none = SS.width_model_check(pk, None)
    assert not none["trusted"] and none["reason"] == "no width model"


def _dense_tof_spectra(n=20, *, r=8000.0, lo=150.0, hi=250.0, pair_share=0.0, seed=12):
    """Crowded TOF-like spectra at resolving power `r`: consecutive picks never closer than 1
    HWHM (the picker's resolution hole), the steps beyond it exponential (mean 1.5 HWHM), so many
    neighbours sit 1-2 HWHM apart; `pair_share` of the picks get a fit-resolved partner 0.5-1
    HWHM away (a real TOF has a few)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        m = lo
        while m < hi:
            hw = 0.5 * m / r
            rows.append((f"s{i:02d}", m, 1e3))
            if rng.random() < pair_share:
                rows.append((f"s{i:02d}", m + hw * rng.uniform(0.5, 1.0), 5e2))
            m += hw * (1.0 + rng.exponential(1.5)) + (hw * 1.0 if rng.random() < pair_share else 0.0)
    return pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])


def _widen(res, f):
    return Resolution(coef=res.coef * f, exponent=res.exponent, offset=res.offset * f)


def test_hole_guard_trusts_the_true_model_and_refuses_one_2x_too_wide():
    pk = _dense_tof_spectra()
    true = Resolution.from_r(8000.0)
    rec = SS.width_model_check(pk, true, instrument_class="tof")
    assert rec["trusted"], rec["reason"]
    assert rec["hole_ratio"] < SS.WIDTH_HOLE_MAX / 2 and rec["hole_max"] == SS.WIDTH_HOLE_MAX
    assert rec["n_hole_ref"] >= SS.WIDTH_HOLE_MIN_PEAKS and rec["n_active"] == rec["n_peaks_read"]
    wide = SS.width_model_check(pk, _widen(true, 2.0), instrument_class="tof")
    # R(200) 4 000 is a plausible TOF and the closest picks still sit >= 0.5 model HWHM apart
    # (the old spacing bar passes): only the resolution hole sees the model is too wide
    assert wide["nn_q_hwhm"] >= wide["nn_min_hwhm"]
    assert not wide["trusted"] and wide["hole_ratio"] > SS.WIDTH_HOLE_MAX
    assert "resolution hole" in wide["reason"] and "outside the plausible" not in wide["reason"]
    json.dumps(wide)


def test_hole_guard_with_a_few_fit_resolved_pairs():
    pk = _dense_tof_spectra(pair_share=0.01, seed=13)
    true = Resolution.from_r(8000.0)
    assert SS.width_model_check(pk, true, instrument_class="tof")["trusted"]
    assert not SS.width_model_check(pk, _widen(true, 2.0), instrument_class="tof")["trusted"]


def test_spacing_bar_still_refuses_a_4x_wide_model():
    # the 0.3 HWHM spacing bar must bind on its own -- a 4x model reads the closest
    # picks at 0.25 model HWHM and is refused BY the spacing bar (and by the hole)
    pk = _dense_tof_spectra()
    rec = SS.width_model_check(pk, _widen(Resolution.from_r(8000.0), 4.0), instrument_class="tof")
    assert not rec["trusted"]
    assert SS.WIDTH_NN_Q * 100 > 0 and rec["nn_q_hwhm"] < 0.3
    assert "too wide for the peaks it would group" in rec["reason"]
    assert "resolution hole" in rec["reason"]


def test_spacing_is_read_in_the_hwhm_at_each_peak_not_at_mz_200():
    # peaks near m/z 1 000 where a TOF model (FWHM ~ m^0.7) is 3.1x wider than at
    # m/z 200. Their neighbours sit 0.5-1.5 HWHM(1 000) apart: per peak the model is too wide (half
    # of them inside the hole); read in HWHM(200) they would sit 1.6-4.7 "HWHM" apart and pass.
    rng = np.random.default_rng(14)
    tof = Resolution(coef=200.0 ** 0.3 / 8000.0, exponent=0.7)    # R(200) = 8 000
    rows = []
    for i in range(10):
        m = 950.0
        while m < 1050.0:
            rows.append((f"s{i}", m, 1e3))
            m += tof.hwhm(m) * rng.uniform(0.5, 1.5)
    pk = pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])
    rec = SS.width_model_check(pk, tof, instrument_class="tof")
    assert not rec["trusted"] and "resolution hole" in rec["reason"]
    assert rec["hole_ratio"] > 0.5


def test_a_model_that_decides_nothing_is_not_judged_by_the_hole():
    # an Orbitrap: 0.4 HWHM is under the 6 ppm tolerance at every peak, so the observables ARE the
    # bins whatever the model's width -- the hole is not read there (its picks sit ~3 HWHM apart)
    rng = np.random.default_rng(15)
    rows = [(f"s{i}", m, 1e3) for i in range(5) for m in np.sort(rng.uniform(100, 600, 2000))]
    pk = pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])
    rec = SS.width_model_check(pk, ORBI, instrument_class="orbitrap")
    assert rec["trusted"] and rec["n_active"] == 0 and rec["hole_ratio"] is None
    assert rec["hole_note"] is not None and "tolerance" in rec["hole_note"]


# --------------------------------------------------------------------------- unit membership
def test_in_unit_spans_is_membership_not_distance_to_a_centroid():
    lo, hi = np.array([300.0, 400.0]), np.array([300.012, 400.0])
    m = np.array([300.0, 300.006, 300.012, 300.0125, 300.02, 399.9999, 350.0, np.nan])
    got = SS.in_unit_spans(m, lo, hi, tol_ppm=6.0)
    assert got.tolist() == [True, True, True, True, False, True, False, False]
    assert SS.in_unit_spans(m, lo, hi, tol_ppm=0.0).tolist()[3] is False
    assert not SS.in_unit_spans(m, [], [], tol_ppm=6.0).any()


def _episode_batch():
    """A plume ion in 3 consecutive spectra of 40, read at -20, 0 and +20 ppm (one observable on a
    TOF, three 6 ppm bins), brightest at -20 ppm so its centroid sits near that end."""
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    offs = {20: (-20.0, 6e3), 21: (0.0, 6e2), 22: (20.0, 6e2)}
    for i in range(40):
        sid = f"s{i:02d}"
        t = t0 + pd.Timedelta(minutes=5 * i)
        if i in offs:
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=_ppm(400.0, offs[i][0]), height=offs[i][1],
                             peak_id=f"e{i}"))
        rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=150.0, height=1e3, peak_id=f"b{i}"))
        for k in range(30):
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=500.0 + 10.0 * k, height=10.0,
                             peak_id=f"f{i}_{k}"))
    return pd.DataFrame(rows)


def test_episode_row_flag_matches_a_row_without_peak_id_by_unit_membership():
    pk = _episode_batch()
    u = SS.episode_universe(pk, resolution=TOF)
    assert len(u) == 1
    centre = float(u["bin_mz"].iloc[0])
    far = _ppm(400.0, 20.0)
    assert abs(far - centre) / centre * 1e6 > TS.observable_gap_ppm(400.0, TOF, tol_ppm=6.0)
    led = pd.DataFrame({"peak_id": [None, None, "e20", None],
                        "mz": [far, _ppm(400.0, -20.0), _ppm(400.0, -20.0), 401.0]})
    f = SS.episode_row_flags(led, "s20", u, ["s20"])
    # the +20 ppm reading is ON the observable (inside its span), though > one gap from its centroid
    assert f.tolist() == [True, True, True, False]
    # a file the episode did not want: nothing flagged
    assert not SS.episode_row_flags(led, "s05", u, ["s20"]).any()


def test_a_too_narrow_model_is_not_refused_by_the_hole():
    # at half the true width the 1-2 HWHM reference lies inside the picker's hole: nearly empty,
    # so the ratio of two near-empty counts is not read (and a too-narrow model is never refused)
    pk = _dense_tof_spectra(pair_share=0.01, seed=16)
    rec = SS.width_model_check(pk, _widen(Resolution.from_r(8000.0), 0.5), instrument_class="tof")
    assert rec["trusted"] and rec["hole_ratio"] is None
    assert rec["n_hole_ref"] < SS.WIDTH_HOLE_MIN_SHARE * rec["n_active"]
    assert "nothing to read" in rec["hole_note"]


def _pairs_spectrum(n_ref, n_in, *, r=8000.0, lo=200.0, sid="s0"):
    """Isolated pairs 10 HWHM apart: `n_ref` pairs 1.5 HWHM wide (both peaks in the 1-2 HWHM
    reference) and `n_in` pairs 0.7 HWHM wide (both inside the hole): hole ratio = n_in / n_ref."""
    rows, m = [], lo
    for k in range(n_ref + n_in):
        hw = 0.5 * m / r
        s = 1.5 if k < n_ref else 0.7
        rows += [(sid, m, 1e3), (sid, m + s * hw, 1e3)]
        m += 10.0 * hw
    return pd.DataFrame(rows, columns=["sample_item_id", "mz", "height"])


def test_the_hole_bar_is_one_in_eight():
    tof = Resolution.from_r(8000.0)
    ok = SS.width_model_check(_pairs_spectrum(80, 8), tof, instrument_class="tof")       # 0.10
    bad = SS.width_model_check(_pairs_spectrum(80, 16), tof, instrument_class="tof")     # 0.20
    assert ok["hole_ratio"] == pytest.approx(0.1) and ok["trusted"]
    assert bad["hole_ratio"] == pytest.approx(0.2) and not bad["trusted"]
    assert SS.WIDTH_HOLE_MAX == 0.125 and SS.WIDTH_HOLE_MIN_PEAKS == 50 and SS.WIDTH_HOLE_MIN_SHARE == 0.05
    # 24 reference pairs = 48 peaks < WIDTH_HOLE_MIN_PEAKS: not read, whatever the ratio
    few = SS.width_model_check(_pairs_spectrum(24, 12), tof, instrument_class="tof")
    assert few["hole_ratio"] is None and few["trusted"] and few["n_hole_ref"] == 48


def test_the_hole_is_read_only_where_the_model_sets_the_gap():
    # the same pairs read at a tolerance above 0.4 HWHM (65 ppm at m/z 200, R 8 000 -> 0.4 HWHM = 25
    # ppm): the model sets no gap, the observables are the bins, the hole is not read
    pk = _pairs_spectrum(80, 16)
    tof = Resolution.from_r(8000.0)
    assert not SS.width_model_check(pk, tof, instrument_class="tof", tol_ppm=6.0)["trusted"]
    rec = SS.width_model_check(pk, tof, instrument_class="tof", tol_ppm=30.0)
    assert rec["trusted"] and rec["n_active"] == 0 and rec["tol_ppm"] == 30.0


def test_the_residual_scope_widens_by_the_mass_floor_at_low_mz():
    # at m/z 100 the bin tolerance (6 ppm = 0.6 mDa) is under traces.MZ_FLOOR_DA
    # (1.5 mDa): a residual file's M0 read 1.2 mDa past the unit's span is still on it
    from peaky.batch import assign_batch as AB
    from peaky.batch import traces as TR
    assert TR.MZ_FLOOR_DA == pytest.approx(0.0015)
    scope = (np.array([100.0]), np.array([100.001]))
    m = pd.Series([100.0022, 100.0027, 99.9988, 99.9984])
    assert AB._residual_scope_keep(m, scope, 6.0).tolist() == [True, False, True, False]


def test_the_width_cap_is_read_at_the_groups_centre():
    # a group 2.02 Th wide from m/z 100 under a model whose FWHM grows as m^1.5
    # (2.000 Th at m/z 100, 2.030 at its centre 101.01): it fits one FWHM at its centre, not at
    # its low end -- the cap is read at the centre, so it stays one observable
    res = Resolution(coef=2.0 / 100.0 ** 1.5, exponent=1.5)
    mz = np.round(np.arange(100.0, 102.0201, 0.101), 6)        # 0.1 Th steps: bin boundaries, < 0.4 HWHM
    assert mz[-1] - mz[0] == pytest.approx(2.02, abs=1e-6)
    pk = pd.DataFrame({"sample_item_id": [f"s{i}" for i in range(len(mz))], "mz": mz, "height": 1.0})
    fw_lo, fw_c = TS.observable_fwhm(np.array([100.0, 0.5 * (mz[0] + mz[-1])]), res)
    assert fw_lo < mz[-1] - mz[0] <= fw_c
    assert len(np.unique(TS.observable_ids(pk, resolution=res, tol_ppm=6.0))) == 1
    # and the other way round (a width that FALLS with m/z): 2.000 Th at the group's centre, wider at
    # its low end -- too wide at its centre, so it is split, though it fits the low end's width
    # (for widths growing with m/z the recursion re-reads every piece at its centre anyway)
    res_dn = Resolution(coef=2.0 * 101.01 ** 1.5, exponent=-1.5)
    fw_lo, fw_c = TS.observable_fwhm(np.array([100.0, 101.01]), res_dn)
    assert fw_c < mz[-1] - mz[0] <= fw_lo
    assert len(np.unique(TS.observable_ids(pk, resolution=res_dn, tol_ppm=6.0))) == 2
