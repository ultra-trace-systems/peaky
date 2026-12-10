"""batch/sampling.brightness: a row's brightness is the S/N the line scorer would judge
it at: per sample, io.local_scoring.assess_snr decides whether the
table's signal_to_noise is one; 'server' -> that value, 'poisson_fallback' ->
local_scoring.poisson_snr(height, edge), no S/N at all -> the labelled edge multiple.

Synthetic tables only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky import pipeline as PL  # noqa: E402
from peaky.batch import sampling as SS  # noqa: E402
from peaky.io import local_scoring as LS  # noqa: E402


def _sample(sid, n=400, *, sn_mode="tracks", seed=0, scale=1.0, edge=10.0):
    """One sample: heights log-uniform over 1..1000x `edge` (times `scale`, for units that are
    not counts); a server S/N that tracks height ('tracks'), is unrelated to it ('random'),
    or is missing on part of the rows ('gaps')."""
    rng = np.random.default_rng(seed)
    x = np.r_[np.ones(max(n // 50, 2)), 10 ** rng.uniform(0.0, 3.0, n - max(n // 50, 2))]
    h = x * edge * scale
    sn = 3.0 * x * 10 ** rng.normal(0.0, 0.05, len(x))
    if sn_mode == "random":
        sn = 10 ** rng.uniform(0.0, 2.0, len(x))
    out = pd.DataFrame({"sample_item_id": sid, "peak_id": [f"{sid}_{i}" for i in range(len(x))],
                        "mz": rng.uniform(50, 500, len(x)), "height": h, "signal_to_noise": sn})
    if sn_mode == "gaps":
        out.loc[rng.random(len(x)) < 0.5, "signal_to_noise"] = np.nan
    return out


def test_constants_are_shared_with_the_scorer():
    assert SS.BRIGHT_SN == 5.0
    _, rec = SS.brightness(_sample("a"))
    assert rec["snr_min_spearman"] == LS.SNR_MIN_SPEARMAN
    assert rec["band_min_spearman"] == LS.SNR_BAND_MIN_SPEARMAN
    # nothing of the old pooled calibration is left to select on
    for name in ("sn_from_x_edge", "x_edge_from_sn", "_fit_brightness", "BRIGHT_CAL_MIN_SPEARMAN"):
        assert not hasattr(SS, name)


def test_a_server_sample_reads_the_server_value_as_is():
    pk = _sample("a")
    sn, rec = SS.brightness(pk)
    assert LS.assess_snr(pk)["source"] == LS.SNR_SOURCE_SERVER
    assert rec["source"] == SS.BRIGHT_SOURCE_SERVER and rec["unit"] == "S/N"
    assert sn.index.equals(pk.index)
    assert np.array_equal(sn.to_numpy(), pk["signal_to_noise"].to_numpy())
    assert rec["n_bright"] == int((pk["signal_to_noise"] >= 5).sum())


def test_a_refused_column_is_read_as_the_scorers_counting_sn():
    # S/N unrelated to height: assess_snr refuses it; brightness is poisson_snr(height, edge),
    # with the edge assess_snr reports -- exactly what the scorer scores the file at
    pk = _sample("a", sn_mode="random", seed=1)
    a = LS.assess_snr(pk)
    assert a["source"] == LS.SNR_SOURCE_POISSON
    sn, rec = SS.brightness(pk)
    assert np.allclose(sn.to_numpy(), LS.poisson_snr(pk["height"].to_numpy(), a["edge"]), equal_nan=True)
    assert np.allclose(sn.to_numpy(), LS.with_poisson_snr(pk, a["edge"])["signal_to_noise"].to_numpy(),
                       equal_nan=True)
    assert rec["source"] == SS.BRIGHT_SOURCE_POISSON
    assert rec["poisson"]["n_samples"] == 1 and rec["poisson"]["units_suspect"] is False


def test_the_policy_is_decided_per_sample_not_per_batch():
    good, bad = _sample("a", seed=2), _sample("b", sn_mode="random", seed=3)
    pk = pd.concat([good, bad], ignore_index=True)
    sn, rec = SS.brightness(pk)
    assert rec["source"] == SS.BRIGHT_SOURCE_MIXED
    assert rec["samples_by_source"] == {"poisson_fallback": 1, "server": 1}
    a_rows = (pk["sample_item_id"] == "a").to_numpy()
    assert np.array_equal(sn.to_numpy()[a_rows], good["signal_to_noise"].to_numpy())
    edge_b = LS.assess_snr(bad)["edge"]
    assert np.allclose(sn.to_numpy()[~a_rows], LS.poisson_snr(bad["height"].to_numpy(), edge_b))
    assert sum(rec["bright_by_source"].values()) == rec["n_bright"]


def test_server_rows_without_a_value_are_not_bright():
    # the scorer scores such a line at NaN; no calibration, no Poisson stand-in
    pk = _sample("a", sn_mode="gaps", seed=4)
    sn, rec = SS.brightness(pk)
    miss = pk["signal_to_noise"].isna().to_numpy()
    assert LS.assess_snr(pk)["source"] == LS.SNR_SOURCE_SERVER
    assert sn[miss].isna().all()
    assert rec["n_server_rows_without_sn"] == int(miss.sum()) and "not bright" in rec["note"]
    assert rec["n_bright"] == int((pk["signal_to_noise"] >= 5).sum())


def test_heights_that_are_not_counts_are_flagged():
    # a refused column on heights ~0.001-1 (not counts): the counting S/N reads the median picked
    # peak far below 1 -- recorded, not hidden
    pk = _sample("a", sn_mode="random", seed=5, scale=1e-4)
    sn, rec = SS.brightness(pk)
    assert rec["poisson"]["units_suspect"] is True and rec["poisson_units_suspect"] is True
    assert rec["poisson"]["median_sn"] < SS.POISSON_MIN_MEDIAN_SN
    assert "not counts" in rec["note"]
    assert (sn < SS.BRIGHT_SN).all()


def _tof_banded(sid="a", seed=6, n=2000):
    """the server S/N tracks height inside each 25 Th band, but the noise falls 1000x with m/z,
    so a file-wide rank test is confounded (a TOF's)"""
    rng = np.random.default_rng(seed)
    mz = rng.uniform(100, 700, n)
    noise = np.where(mz < 400, 0.02, 0.00002)
    h = np.where(mz < 400, 10 ** rng.uniform(-2, 0, n), 10 ** rng.uniform(-4, -2, n))
    return pd.DataFrame({"sample_item_id": sid, "peak_id": [f"{sid}{i}" for i in range(n)], "mz": mz,
                         "height": h, "signal_to_noise": h / noise * 10 ** rng.normal(0, 0.1, n)})


def test_an_mz_dependent_noise_is_read_as_the_server_sn():
    # the scorer's test is read within m/z bands, so this column is a S/N and brightness is
    # the server's value as it is (before, the file-wide test refused it and the counting S/N of
    # heights that are not counts made almost nothing bright)
    pk = _tof_banded()
    a = LS.assess_snr(pk)
    assert a["source"] == LS.SNR_SOURCE_SERVER and a["decided_by"] == LS.SNR_DECIDED_BAND
    assert a["spearman_file"] < LS.SNR_MIN_SPEARMAN
    sn, rec = SS.brightness(pk)
    assert rec["source"] == SS.BRIGHT_SOURCE_SERVER and rec["decided_by"] == {"band": 1}
    assert np.array_equal(sn.to_numpy(), pk["signal_to_noise"].to_numpy())
    assert rec["spearman_q10_50_90"][1] == a["spearman"]
    assert rec["spearman_file_q10_50_90"][1] == a["spearman_file"]
    assert rec["spearman_band_q10_50_90"][1] == a["spearman_band"]


def test_a_sparse_tof_file_takes_the_batch_verdict_and_the_scorer_agrees():
    # a TOF file of 80 peaks has under 3 qualifying bands; its file-wide rho is
    # confounded by the m/z noise step. Brightness reads the batch's banded verdict (server:
    # the server S/N as it is), and the scorer's snapshot, handed the same batch verdict through
    # io_mascope.set_batch_snr_verdict, judges the file the same way
    from peaky.io import io_mascope as IO
    thin = _tof_banded("thin", seed=21).sample(80, random_state=2)
    pk = pd.concat([_tof_banded("f1", seed=22), _tof_banded("f2", seed=23), _tof_banded("f3", seed=24), thin],
                   ignore_index=True)
    alone = LS.assess_snr(thin)
    assert alone["n_bands"] < LS.SNR_MIN_BANDS and alone["spearman_file"] < LS.SNR_MIN_SPEARMAN
    sn, rec = SS.brightness(pk)
    assert rec["decided_by"] == {"band": 3, "batch": 1} and rec["source"] == SS.BRIGHT_SOURCE_SERVER
    assert rec["batch_verdict"]["source"] == LS.SNR_SOURCE_SERVER and rec["batch_verdict"]["n_samples"] == 3
    t = (pk["sample_item_id"] == "thin").to_numpy()
    assert np.array_equal(sn.to_numpy()[t], pk["signal_to_noise"].to_numpy()[t])
    IO._SCORING_CACHE.clear()
    try:
        IO.set_batch_snr_verdict(["thin"], rec["batch_verdict"])
        keys = IO._snr_policy_keys("thin", thin)
        assert keys["snr_decided_by"] == LS.SNR_DECIDED_BATCH and keys["snr_source"] == LS.SNR_SOURCE_SERVER
        # a batch whose columns are no S/N: brightness and the scorer both read the thin file at
        # the counting S/N
        bad = pd.concat([_sample(f"r{i}", n=3000, sn_mode="random", seed=30 + i) for i in range(3)] + [thin],
                        ignore_index=True)
        sn2, rec2 = SS.brightness(bad)
        assert rec2["batch_verdict"]["source"] == LS.SNR_SOURCE_POISSON
        t2 = (bad["sample_item_id"] == "thin").to_numpy()
        assert np.allclose(sn2.to_numpy()[t2], LS.poisson_snr(thin["height"].to_numpy(), alone["edge"]))
        IO.set_batch_snr_verdict(["thin"], rec2["batch_verdict"])
        assert IO._snr_policy_keys("thin", thin)["snr_source"] == LS.SNR_SOURCE_POISSON
        # cleared: the file is kept unjudged on its server column again
        IO.clear_batch_snr_verdict(["thin"])
        k0 = IO._snr_policy_keys("thin", thin)
        assert k0["snr_decided_by"] == LS.SNR_DECIDED_FEW_BANDS and k0["snr_source"] == LS.SNR_SOURCE_SERVER
    finally:
        IO.clear_batch_snr_verdict()
        IO._SCORING_CACHE.clear()


def test_the_poisson_record_keeps_the_banded_rho_of_the_refused_files():
    pk = _sample("a", sn_mode="random", seed=8, n=3000)
    pk["mz"] = np.random.default_rng(9).uniform(50, 500, len(pk))
    _, rec = SS.brightness(pk)
    a = LS.assess_snr(pk)
    assert a["decided_by"] == LS.SNR_DECIDED_BAND and rec["source"] == SS.BRIGHT_SOURCE_POISSON
    assert rec["poisson"]["spearman_within_mz_bands"][1] == a["spearman_band"]


def test_brightness_follows_the_scorers_function_not_a_copy(monkeypatch):
    # brightness reads local_scoring.assess_snr (through assess_snr_batch): change the scorer's
    # verdict and brightness changes with it
    pk = _sample("a")
    real = LS.assess_snr

    def refuse(tab, **kw):
        a = real(tab, **kw)
        return {**a, "source": LS.SNR_SOURCE_POISSON}
    monkeypatch.setattr(LS, "assess_snr", refuse)
    sn, rec = SS.brightness(pk)
    assert rec["source"] == SS.BRIGHT_SOURCE_POISSON
    assert np.allclose(sn.to_numpy(), LS.poisson_snr(pk["height"].to_numpy(), real(pk)["edge"]))


def test_no_sn_anywhere_falls_back_to_the_labelled_edge_multiple():
    pk = _sample("a").drop(columns=["signal_to_noise"])
    sn, rec = SS.brightness(pk)
    assert rec["source"] == SS.BRIGHT_SOURCE_EDGE and rec["unit"] == "x_edge"
    assert np.allclose(sn.to_numpy(), SS.edge_multiple(pk))
    assert "not S/N" in rec["note"]
    sn2, rec2 = SS.brightness(pk.assign(signal_to_noise=np.nan))
    assert rec2["source"] == SS.BRIGHT_SOURCE_EDGE and np.allclose(sn2.to_numpy(), sn.to_numpy())


def test_record_is_json_ready_and_empty_table():
    pk = pd.concat([_sample("a"), _sample("b", sn_mode="random", seed=7)], ignore_index=True)
    _, rec = SS.brightness(pk)
    json.dumps(rec)
    sn, rec = SS.brightness(pd.DataFrame(columns=["sample_item_id", "mz", "height"]))
    assert len(sn) == 0 and rec["source"] == SS.BRIGHT_SOURCE_EMPTY


def test_edge_multiple_reads_the_first_percentile():
    pk = _sample("a")
    edge = pk["height"].quantile(SS.EDGE_Q)
    assert np.allclose(SS.edge_multiple(pk), pk["height"].to_numpy() / edge)


def test_pool_trim_keeps_the_server_sn_column():
    # the pooled run trims the time series before handing it on; S/N must survive
    assert "signal_to_noise" in PL.TS_COLS
    assert {"sample_item_id", "mz", "height"} <= set(PL.TS_COLS)
