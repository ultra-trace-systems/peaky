"""The signal-to-noise the score reads is judged before it is believed (C46).

On one TOF the server's `signal_to_noise` column is not a signal-to-noise: over
a file's peaks it does not track height (a 478-count peak carries 1.1, a 2-count
peak 12), where every Orbitrap file gives Spearman 0.999. Read as an SNR it
excuses every missing line of a bright ion and charges dim ions for lines they
could never show. A table whose column fails the test is scored at the
counting-statistics SNR h / sqrt(h + edge^2) instead.

Offline: a stub client, no network.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mascope_tools.composition import PatternScoring  # noqa: E402
from mascope_tools.composition.heuristic_filter import (  # noqa: E402
    anchor_on_monoisotopic,
    predict_isotopes,
)

from peaky.io import io_mascope  # noqa: E402
from peaky.io import local_scoring as LS  # noqa: E402


def _table(n=1200, *, tracking: bool, seed=0, height_col="height") -> pd.DataFrame:
    """`n` picked peaks over m/z 60-600 (1,200: ~55 per 25 Th band, so the bands
    decide). `tracking`: SNR = height / 20 (an Orbitrap's flat ~20 cps noise);
    otherwise an SNR that has nothing to do with height (the TOF's)."""
    rng = np.random.default_rng(seed)
    h = np.exp(rng.uniform(np.log(1.0), np.log(5000.0), n))
    snr = h / 20.0 if tracking else rng.uniform(0.5, 2.0, n)
    return pd.DataFrame({"peak_id": [f"p{i}" for i in range(n)],
                         "mz": np.sort(rng.uniform(60, 600, n)), height_col: h,
                         "signal_to_noise": snr})


class TestAssessSnr:
    def test_a_column_that_tracks_height_is_the_servers_own(self):
        a = LS.assess_snr(_table(tracking=True))
        assert a["source"] == LS.SNR_SOURCE_SERVER
        assert a["spearman"] > 0.99 and a["n"] == 1200
        assert a["edge"] == pytest.approx(np.percentile(_table(tracking=True)["height"], 1))

    def test_a_column_unrelated_to_height_is_not_a_signal_to_noise(self):
        a = LS.assess_snr(_table(tracking=False))
        assert a["source"] == LS.SNR_SOURCE_POISSON
        assert abs(a["spearman"]) < LS.SNR_BAND_MIN_SPEARMAN and a["decided_by"] == LS.SNR_DECIDED_BAND
        assert a["edge"] is not None and a["edge"] > 0

    def test_too_few_peaks_to_judge_keep_the_column(self):
        a = LS.assess_snr(_table(n=LS.SNR_ASSESS_MIN_PEAKS - 1, tracking=False))
        assert a["source"] == LS.SNR_SOURCE_SERVER and a["spearman"] is None
        assert a["n"] == LS.SNR_ASSESS_MIN_PEAKS - 1

    def test_no_column_or_no_value_is_the_no_snr_mode(self):
        t = _table(tracking=True)
        assert LS.assess_snr(t.drop(columns=["signal_to_noise"]))["source"] == LS.SNR_SOURCE_NONE
        t["signal_to_noise"] = np.nan
        assert LS.assess_snr(t)["source"] == LS.SNR_SOURCE_NONE
        assert LS.assess_snr(_table(tracking=True, height_col="intensity"))["source"] == LS.SNR_SOURCE_NONE

    def test_one_peak_per_peak_id(self):
        """The raw server table has one row per match; a peak counted five
        times must not weigh five times in the correlation."""
        t = _table(n=40, tracking=False)
        dup = pd.concat([t, t.iloc[:5]] * 4, ignore_index=True)
        assert LS.assess_snr(dup)["n"] == 40


class TestPoissonSnr:
    def test_the_counting_statistics_formula(self):
        out = LS.poisson_snr([478.0, 4.0, 0.0, np.nan, -1.0], 0.8)
        assert out[0] == pytest.approx(478.0 / np.sqrt(478.0 + 0.64))
        assert out[1] == pytest.approx(4.0 / np.sqrt(4.0 + 0.64))
        assert np.isnan(out[2]) and np.isnan(out[3]) and np.isnan(out[4])

    def test_no_edge_is_sqrt_h(self):
        assert LS.poisson_snr([100.0], None)[0] == pytest.approx(10.0)
        assert LS.poisson_snr([100.0], 0.0)[0] == pytest.approx(10.0)

    def test_with_poisson_snr_replaces_only_that_column(self):
        t = _table(n=50, tracking=False)
        out = LS.with_poisson_snr(t, 0.7)
        assert list(out.columns) == list(t.columns)
        assert (out["height"] == t["height"]).all()
        np.testing.assert_allclose(out["signal_to_noise"], LS.poisson_snr(t["height"], 0.7))
        assert not (out["signal_to_noise"] == t["signal_to_noise"]).any()


def _bromide_spectrum(*, base_height: float, snr_value: float, drop: set, filler: int = 120):
    """The [M+Br]- ion of C10H16O6 with the lines in `drop` left out, every peak
    carrying the server's `snr_value`, plus `filler` dim far-away peaks (one per
    Th from m/z 60, heights over a decade) so the table can be judged within m/z
    bands. The 81Br line (0.97x) is the one a bromide cluster must show."""
    mzs, ints, labels = anchor_on_monoisotopic(*predict_isotopes("C10H16O6Br", -1))
    rel = ints / ints[0]
    rows = []
    for i, (m, r, lab) in enumerate(zip(mzs, rel, labels)):
        if lab in drop or r < 0.01:
            continue
        rows.append({"peak_id": f"L{i}", "mz": float(m), "height": base_height * float(r),
                     "signal_to_noise": snr_value})
    rng = np.random.default_rng(1)
    for j in range(filler):
        rows.append({"peak_id": f"f{j}", "mz": 60.0 + j * 1.0, "height": float(10 ** rng.uniform(0.0, 1.0)),
                     "signal_to_noise": snr_value})
    return pd.DataFrame(rows), labels


TOF = PatternScoring(sigma_ppm=4.0, mu_ppm=0.0, mz_tolerance_ppm=15.0)


def _score(peaks):
    out = LS.score_candidates_local(peaks, ["C10H16O6"], ["[M+Br]-"], scoring=TOF)
    base = out[out["is_base"]]
    assert len(base) == 1
    return float(base["ion_score"].iloc[0])


class TestWhatTheFallbackChanges:
    def test_a_bright_bromide_cluster_with_no_81br_line_is_excused_by_the_bogus_column(self):
        peaks, labels = _bromide_spectrum(base_height=500.0, snr_value=1.1, drop={"81Br"})
        assert "81Br" in set(labels)
        with_server = _score(peaks)
        a = LS.assess_snr(peaks)
        assert a["source"] == LS.SNR_SOURCE_POISSON  # a flat column over 120+ peaks, judged in bands
        with_fallback = _score(LS.with_poisson_snr(peaks, a["edge"]))
        # at "SNR" 1.1 the 0.97x line is under the detectability gate: nothing is
        # charged and the reading scores as if the line were there
        assert with_server >= LS.PROBABLE_THRESHOLD
        # at the counting-statistics SNR (~22 at 500 counts) the missing line is
        # charged at its weight: a bromide cluster without its 81Br line is not Good
        assert with_fallback < LS.PROBABLE_THRESHOLD
        assert with_fallback < with_server

    def test_a_dim_ion_is_no_longer_charged_for_a_line_it_could_not_show(self):
        """The other face of the column: dim peaks carry HIGH values, so their
        missing lines are charged although they were never within reach."""
        peaks, _ = _bromide_spectrum(base_height=2.0, snr_value=35.0, drop={"81Br"})
        with_server = _score(peaks)
        with_fallback = _score(LS.with_poisson_snr(peaks, 0.7))
        assert with_server < LS.PROBABLE_THRESHOLD
        assert with_fallback > with_server
        assert with_fallback >= LS.PROBABLE_THRESHOLD  # the tier pass's floor decides such a row

    def test_a_complete_envelope_scores_the_same_either_way(self):
        peaks, _ = _bromide_spectrum(base_height=500.0, snr_value=1.1, drop=set())
        a = LS.assess_snr(peaks)
        assert abs(_score(peaks) - _score(LS.with_poisson_snr(peaks, a["edge"]))) < 0.02


class _Samples:
    def get(self, sample_id):
        return {"filename": "KLTOF2_x_2026.03.30-16h59m12s", "instrument": "KLTOF2"}


class _Client:
    def __init__(self):
        self.samples = _Samples()


@pytest.fixture(autouse=True)
def _no_cache():
    io_mascope._SCORING_CACHE.clear()
    yield
    io_mascope._SCORING_CACHE.clear()


class TestTheSnapshotAndTheTableTheScorerReads:
    def test_the_snapshot_records_the_fallback_and_peaks_for_scoring_applies_it(self):
        peaks = _table(tracking=False)
        io_mascope.scoring_for_sample(_Client(), "tof1", peaks=peaks)
        snap = io_mascope.scoring_snapshot(_Client(), "tof1", peaks=peaks)
        assert snap["snr_source"] == io_mascope.SNR_SOURCE_POISSON
        assert snap["snr_n"] == 1200 and abs(snap["snr_spearman"]) < 0.5
        assert snap["snr_edge"] == pytest.approx(np.percentile(peaks["height"], 1))
        out = io_mascope.peaks_for_scoring("tof1", peaks)
        np.testing.assert_allclose(out["signal_to_noise"], LS.poisson_snr(peaks["height"], snap["snr_edge"]))

    def test_a_tracking_column_is_left_alone(self):
        peaks = _table(tracking=True)
        io_mascope.scoring_for_sample(_Client(), "orbi1", peaks=peaks)
        snap = io_mascope.scoring_snapshot(_Client(), "orbi1", peaks=peaks)
        assert snap["snr_source"] == io_mascope.SNR_SOURCE_SERVER
        assert io_mascope.peaks_for_scoring("orbi1", peaks) is peaks

    def test_an_unjudged_sample_reads_its_table_as_it_is(self):
        peaks = _table(tracking=False)
        assert io_mascope.peaks_for_scoring("never-scored", peaks) is peaks

    def test_a_stand_in_judges_its_own_table(self):
        """An offline sample inherits another sample's width and offset; whether
        its own peaks carry a signal-to-noise -- and whether that is one -- is
        this table's own question."""
        given = {"sigma_ppm": 4.0, "mu_ppm": 0.0, "mz_tolerance_ppm": 15.0, "instrument_type": "tof",
                 "sigma_source": "fitted", "mu_source": "fitted", "fitted_anchors": 40}
        _, snap = io_mascope._inherited_scoring(given, _table(tracking=False))
        assert snap["snr_source"] == io_mascope.SNR_SOURCE_POISSON
        _, snap2 = io_mascope._inherited_scoring(given, _table(tracking=True))
        assert snap2["snr_source"] == io_mascope.SNR_SOURCE_SERVER


class TestEdgesOfTheAssessment:
    def test_non_positive_values_are_not_a_signal_to_noise_reading(self):
        t = _table(n=80, tracking=True)
        t.loc[t.index[:50], "signal_to_noise"] = 0.0           # 50 peaks carry 0: no reading
        a = LS.assess_snr(t)
        assert a["n"] == 30 and a["source"] == LS.SNR_SOURCE_SERVER
        t.loc[t.index[:51], "signal_to_noise"] = 0.0
        assert LS.assess_snr(t)["n"] == 29 and LS.assess_snr(t)["spearman"] is None

    def test_a_stand_ins_snapshot_records_the_measured_samples_verdict_beside_its_own(self):
        given = {"sigma_ppm": 4.0, "mu_ppm": 0.0, "mz_tolerance_ppm": 15.0, "instrument_type": "tof",
                 "sigma_source": "fitted", "mu_source": "fitted", "fitted_anchors": 40,
                 "snr_source": LS.SNR_SOURCE_POISSON}
        _, snap = io_mascope._inherited_scoring(given, _table(tracking=True))
        assert snap["inherited"]["snr_source"] == LS.SNR_SOURCE_POISSON
        assert snap["snr_source"] == LS.SNR_SOURCE_SERVER        # this table's own column tracks height

    def test_the_runtime_fields_are_declared_once(self):
        from peaky.assignment.passes.config import PassConfig
        assert {"noise_edge_batch_cps", "instrument_type"} <= set(PassConfig.RUNTIME_FIELDS)


# ---------------------------------------------------------------------------
# the test is read within m/z bands (local_scoring module note)
# ---------------------------------------------------------------------------
def _banded(n=2400, *, mode="tracks", seed=11, lo=100.0, hi=700.0, flat_above=None):
    """A spectrum whose noise falls 1000x above m/z 400 (a TOF's): S/N = height / local noise.
    mode 'tracks' -> the server's S/N; 'random' -> a column with nothing to do with height.
    `flat_above`: rows above that m/z are floor picks of one height (a 10 % spread) whose
    S/N jitters -- bands a S/N cannot be ranked in."""
    rng = np.random.default_rng(seed)
    mz = rng.uniform(lo, hi, n)
    noise = np.where(mz < 400, 0.02, 0.00002)
    h = np.where(mz < 400, 10 ** rng.uniform(-2, 0, n), 10 ** rng.uniform(-4, -2, n))
    sn = h / noise * 10 ** rng.normal(0, 0.1, n)
    if flat_above is not None:
        f = mz > flat_above
        h[f] = 2e-4 * 10 ** rng.uniform(0, 0.04, f.sum())
        sn[f] = 10 ** rng.uniform(0.5, 1.0, f.sum())
    if mode == "random":
        sn = 10 ** rng.uniform(0, 2, n)
    return pd.DataFrame({"peak_id": [f"p{i}" for i in range(n)], "mz": mz, "height": h,
                         "signal_to_noise": sn})


class TestBandedAssessment:
    def test_an_mz_dependent_noise_is_a_signal_to_noise_within_bands(self):
        t = _banded()
        a = LS.assess_snr(t)
        # file-wide the noise step confounds the ranks; inside each band the column tracks height
        assert a["spearman_file"] < LS.SNR_MIN_SPEARMAN
        assert a["spearman_band"] > 0.8 and a["n_bands"] >= LS.SNR_MIN_BANDS
        assert a["decided_by"] == LS.SNR_DECIDED_BAND and a["spearman"] == a["spearman_band"]
        assert a["source"] == LS.SNR_SOURCE_SERVER

    def test_a_column_that_is_no_snr_fails_inside_the_bands_too(self):
        a = LS.assess_snr(_banded(mode="random"))
        assert a["decided_by"] == LS.SNR_DECIDED_BAND and abs(a["spearman_band"]) < 0.2
        assert a["source"] == LS.SNR_SOURCE_POISSON

    def test_bands_of_floor_picks_of_one_height_do_not_vote(self):
        # below m/z 250 the column tracks height; above it the picks are one height with jittering
        # S/N. Counted, those bands would hold the median under the bar; they are left out
        t = _banded(n=3000, flat_above=250.0)
        a = LS.assess_snr(t)
        assert a["source"] == LS.SNR_SOURCE_SERVER and a["spearman_band"] > 0.8
        assert a["n_bands"] == 6                       # 100-250 Th: six 25 Th bands
        rho_all = []
        for _, g in t.groupby(np.floor(t["mz"] / LS.SNR_BAND_TH)):
            rho_all.append(LS._rank_corr(g["height"], g["signal_to_noise"]))
        assert np.median(rho_all) < LS.SNR_MIN_SPEARMAN   # what the median of every band would read

    def test_too_few_qualifying_bands_never_fall_back_to_the_file_wide_rho(self):
        # a file the bands cannot judge is kept unjudged
        # (or takes the batch verdict, below) -- the file-wide rho, the m/z-confounded statistic,
        # never decides, even when it reads far under its bar
        rng = np.random.default_rng(3)
        n = 3 * LS.SNR_BAND_MIN_PEAKS
        # three bands of exactly SNR_BAND_MIN_PEAKS peaks: banded
        mz = np.repeat([101.0, 126.0, 151.0], LS.SNR_BAND_MIN_PEAKS) + rng.uniform(0, 23, n)
        h = 10 ** rng.uniform(0, 3, n)
        t = pd.DataFrame({"peak_id": np.arange(n).astype(str), "mz": mz, "height": h,
                          "signal_to_noise": h / 20.0})
        assert LS.assess_snr(t)["decided_by"] == LS.SNR_DECIDED_BAND
        assert LS.assess_snr(t)["n_bands"] == 3
        # one peak fewer in one band: two bands qualify -> unjudged, the server column kept
        t2 = t.drop(index=0)
        a2 = LS.assess_snr(t2)
        assert a2["n_bands"] == 2 and a2["spearman_band"] is None
        assert a2["decided_by"] == LS.SNR_DECIDED_FEW_BANDS and a2["spearman"] is None
        assert a2["source"] == LS.SNR_SOURCE_SERVER and a2["spearman_file"] > 0.99
        # ... also when the file-wide rho says "no S/N": it is recorded, it decides nothing
        t3 = t2.copy()
        t3["signal_to_noise"] = rng.permutation(t3["signal_to_noise"].to_numpy())
        a3 = LS.assess_snr(t3)
        assert a3["spearman_file"] < LS.SNR_MIN_SPEARMAN
        assert a3["decided_by"] == LS.SNR_DECIDED_FEW_BANDS and a3["source"] == LS.SNR_SOURCE_SERVER
        # no m/z column: no band can qualify -> unjudged too
        a4 = LS.assess_snr(t.drop(columns=["mz"]))
        assert a4["decided_by"] == LS.SNR_DECIDED_FEW_BANDS and a4["n_bands"] == 0
        assert a4["source"] == LS.SNR_SOURCE_SERVER

    def test_a_file_that_cannot_judge_itself_takes_a_batch_verdict(self):
        rng = np.random.default_rng(13)
        n = 40                                             # 2 bands of 20: too few
        mz = np.repeat([101.0, 126.0], 20) + rng.uniform(0, 23, n)
        h = 10 ** rng.uniform(0, 3, n)
        t = pd.DataFrame({"peak_id": np.arange(n).astype(str), "mz": mz, "height": h,
                          "signal_to_noise": h / 20.0})
        bad = {"source": LS.SNR_SOURCE_POISSON, "spearman": 0.12, "n_samples": 9}
        a = LS.assess_snr(t, batch_verdict=bad)
        assert a["decided_by"] == LS.SNR_DECIDED_BATCH and a["source"] == LS.SNR_SOURCE_POISSON
        assert a["spearman"] == 0.12 and a["edge"] is not None
        # a verdict without a source (too few band-decided files) is no verdict
        a0 = LS.assess_snr(t, batch_verdict={"source": None, "spearman": None, "n_samples": 2})
        assert a0["decided_by"] == LS.SNR_DECIDED_FEW_BANDS and a0["source"] == LS.SNR_SOURCE_SERVER
        # a file of too few peaks takes it as well
        a1 = LS.assess_snr(t.iloc[:LS.SNR_ASSESS_MIN_PEAKS - 1], batch_verdict=bad)
        assert a1["decided_by"] == LS.SNR_DECIDED_BATCH and a1["source"] == LS.SNR_SOURCE_POISSON
        # a file the bands decide ignores the batch verdict
        good = _banded(seed=14)
        assert LS.assess_snr(good, batch_verdict=bad) == LS.assess_snr(good)

    def test_the_banded_bar_is_its_own_constant(self):
        # within each band the column tracks height only in the band's top 25 %; below it the
        # values are random under that top: the median band rho lands between the file-wide bar
        # (0.5) and the banded bar (0.65) -- accepted at 0.5, refused now
        rng = np.random.default_rng(15)
        t = _banded(n=4000, seed=16)
        b = np.floor(t["mz"].to_numpy() / LS.SNR_BAND_TH)
        h, sn = t["height"].to_numpy(), t["signal_to_noise"].to_numpy().copy()
        for x in np.unique(b):
            m = b == x
            top = m & (h >= np.quantile(h[m], 0.75))
            lo = sn[top].min()
            sn[m & ~top] = rng.uniform(0, lo, int((m & ~top).sum()))
        t["signal_to_noise"] = sn
        a = LS.assess_snr(t)
        assert a["decided_by"] == LS.SNR_DECIDED_BAND
        assert LS.SNR_MIN_SPEARMAN < a["spearman_band"] < LS.SNR_BAND_MIN_SPEARMAN
        assert a["source"] == LS.SNR_SOURCE_POISSON

    def test_the_band_test_ignores_the_file_wide_rho_when_it_decides(self):
        # the verdict is the banded rho alone, never max(band, file). A column that
        # follows the m/z band's height level but not the heights within a band: file-wide it
        # tracks height (bands of rising height carry rising S/N), within a band it is noise
        rng = np.random.default_rng(17)
        n = 3000
        mz = rng.uniform(100, 600, n)
        level = (mz - 100) / 500 * 3                      # each band's height level, 0-3 decades
        h = 10 ** (level + rng.uniform(0, 0.8, n))
        sn = 10 ** (level + rng.uniform(0, 0.8, n))       # the band level, nothing within the band
        t = pd.DataFrame({"peak_id": np.arange(n).astype(str), "mz": mz, "height": h, "signal_to_noise": sn})
        a = LS.assess_snr(t)
        assert a["spearman_file"] > LS.SNR_BAND_MIN_SPEARMAN > a["spearman_band"]
        assert a["decided_by"] == LS.SNR_DECIDED_BAND and a["spearman"] == a["spearman_band"]
        assert a["source"] == LS.SNR_SOURCE_POISSON

    def test_the_band_spread_is_read_on_height_not_on_the_snr(self):
        # which bands vote is set by the HEIGHT spread. Above m/z 250 the picks are
        # floor picks of one height whose S/N spreads half a decade (a column that ranks nothing
        # there): read on the S/N, those bands would vote and pull the median under the bar
        t = _banded(n=3000, flat_above=250.0, seed=18)
        f = t["mz"].to_numpy() > 250.0
        rng = np.random.default_rng(19)
        t.loc[f, "signal_to_noise"] = 10 ** rng.uniform(0.0, 1.5, int(f.sum()))
        a = LS.assess_snr(t)
        assert a["n_bands"] == 6 and a["source"] == LS.SNR_SOURCE_SERVER
        rho_s, nb_s = LS.band_spearman(t["mz"], t["signal_to_noise"], t["height"])   # spread read on S/N
        assert nb_s > a["n_bands"] and rho_s < LS.SNR_BAND_MIN_SPEARMAN

    def test_a_narrow_height_spread_disqualifies_a_band(self):
        rng = np.random.default_rng(4)
        n = 60
        mz = np.repeat([101.0, 126.0, 151.0], 20) + rng.uniform(0, 23, n)
        # heights spread just under half a decade between q10 and q90 in every band
        h = 10 ** rng.uniform(0, 0.55, n)
        assert all(np.log10(np.quantile(h[i * 20:(i + 1) * 20], 0.9) / np.quantile(h[i * 20:(i + 1) * 20], 0.1))
                   < LS.SNR_BAND_MIN_DECADES for i in range(3))
        t = pd.DataFrame({"peak_id": np.arange(n).astype(str), "mz": mz, "height": h,
                          "signal_to_noise": h})
        assert LS.assess_snr(t)["n_bands"] == 0

    def test_an_orbitrap_flat_noise_reads_the_same_either_way(self):
        # flat ~20 cps noise: file-wide and banded rho ~1, server, every value read as it is
        rng = np.random.default_rng(5)
        n = 2300
        mz = rng.uniform(100, 500, n)
        h = 10 ** rng.uniform(1.5, 5, n)
        t = pd.DataFrame({"peak_id": np.arange(n).astype(str), "mz": mz, "height": h,
                          "signal_to_noise": h / 19.0 * (1 + rng.normal(0, 0.002, n))})
        a = LS.assess_snr(t)
        assert a["source"] == LS.SNR_SOURCE_SERVER and a["decided_by"] == LS.SNR_DECIDED_BAND
        assert a["spearman_file"] > 0.99 and a["spearman_band"] > 0.99

    def test_the_constants(self):
        assert (LS.SNR_BAND_TH, LS.SNR_BAND_MIN_PEAKS, LS.SNR_BAND_MIN_DECADES, LS.SNR_MIN_BANDS) == (25.0, 20, 0.5, 3)
        assert LS.SNR_MIN_SPEARMAN == 0.5 and LS.SNR_BAND_MIN_SPEARMAN == 0.65 and LS.SNR_BATCH_MIN_FILES == 3

    def test_band_spearman_matches_a_per_band_rank_correlation(self):
        t = _banded(n=1500, seed=21)
        rho, nb = LS.band_spearman(t["mz"], t["height"], t["signal_to_noise"])
        ref = [LS._rank_corr(g["height"], g["signal_to_noise"])
               for _, g in t.groupby(np.floor(t["mz"] / LS.SNR_BAND_TH)) if len(g) >= LS.SNR_BAND_MIN_PEAKS]
        assert nb == len(ref) and rho == pytest.approx(float(np.median(ref)), abs=1e-9)


class TestAssessSnrBatch:
    def _batch(self):
        return {"s1": _banded(seed=31), "s2": _banded(mode="random", seed=32),
                "s3": _table(n=20, tracking=False), "s4": _table(tracking=True).drop(columns=["signal_to_noise"])}

    def test_per_sample_verdicts_are_assess_snr_exactly(self):
        b = self._batch()
        out = LS.assess_snr_batch(b)
        assert list(out["per_sample"]) == ["s1", "s2", "s3", "s4"]
        for sid, tab in b.items():
            assert out["per_sample"][sid] == LS.assess_snr(tab)

    def test_a_long_table_and_a_mapping_give_the_same_answer(self):
        b = self._batch()
        long = pd.concat([t.assign(sample_item_id=sid) for sid, t in b.items()], ignore_index=True)
        assert LS.assess_snr_batch(long) == LS.assess_snr_batch(b)
        with pytest.raises(ValueError):
            LS.assess_snr_batch(long.drop(columns=["sample_item_id"]))

    def test_the_summary(self):
        s = LS.assess_snr_batch(self._batch())["summary"]
        assert s["source"] == "mixed" and s["n_samples"] == 4
        assert s["samples_by_source"] == {"none": 1, "poisson_fallback": 1, "server": 2}
        assert s["decided_by"] == {"band": 2, "none": 1, "too_few_peaks": 1}
        per = LS.assess_snr_batch(self._batch())["per_sample"]
        assert s["spearman_median"] == pytest.approx(
            round(float(np.median([per["s1"]["spearman"], per["s2"]["spearman"]])), 4))
        assert s["min_bands"] == LS.SNR_MIN_BANDS and s["band_th"] == LS.SNR_BAND_TH
        json.dumps(s)

    def test_a_thinned_tof_file_is_decided_by_the_batch_verdict(self):
        # a TOF-like batch (noise falls 1000x above m/z 400): three full files the bands decide,
        # and one thinned to 60 peaks -- under 3 qualifying bands, its file-wide rho confounded
        # by the m/z step. It takes the batch's banded verdict, never its own file-wide rho
        thin = _banded(seed=61).sample(60, random_state=1).reset_index(drop=True)
        alone = LS.assess_snr(thin)
        assert alone["n_bands"] < LS.SNR_MIN_BANDS and alone["spearman_file"] < LS.SNR_MIN_SPEARMAN
        b = {"f1": _banded(seed=62), "f2": _banded(seed=63), "f3": _banded(seed=64), "thin": thin}
        out = LS.assess_snr_batch(b)
        bv = out["summary"]["batch_verdict"]
        assert bv["source"] == LS.SNR_SOURCE_SERVER and bv["n_samples"] == 3
        assert bv["spearman"] == pytest.approx(
            round(float(np.median([out["per_sample"][k]["spearman_band"] for k in ("f1", "f2", "f3")])), 4))
        v = out["per_sample"]["thin"]
        assert v["decided_by"] == LS.SNR_DECIDED_BATCH and v["source"] == LS.SNR_SOURCE_SERVER
        assert v == LS.assess_snr(thin, batch_verdict=bv)            # the contract: assess_snr + the batch verdict
        assert out["summary"]["decided_by"] == {"band": 3, "batch": 1}
        # a batch whose files' columns are no S/N refuses the thinned file's too
        b2 = {f"r{i}": _banded(mode="random", seed=70 + i) for i in range(3)} | {"thin": thin}
        out2 = LS.assess_snr_batch(b2)
        assert out2["summary"]["batch_verdict"]["source"] == LS.SNR_SOURCE_POISSON
        assert out2["per_sample"]["thin"]["source"] == LS.SNR_SOURCE_POISSON
        assert out2["per_sample"]["thin"]["decided_by"] == LS.SNR_DECIDED_BATCH

    def test_a_lone_sparse_file_stays_unjudged(self):
        thin = _banded(seed=61).sample(60, random_state=1).reset_index(drop=True)
        for b in ({"thin": thin}, {"thin": thin, "f1": _banded(seed=62), "f2": _banded(seed=63)}):
            out = LS.assess_snr_batch(b)                     # 0 or 2 band-decided files: no batch verdict
            assert out["summary"]["batch_verdict"]["source"] is None
            v = out["per_sample"]["thin"]
            assert v["decided_by"] == LS.SNR_DECIDED_FEW_BANDS and v["source"] == LS.SNR_SOURCE_SERVER
            assert v == LS.assess_snr(thin)

    def test_a_file_of_too_few_peaks_takes_the_batch_verdict_too(self):
        # the batch view judges again BOTH kinds of file that cannot judge themselves --
        # too few qualifying bands AND fewer than SNR_ASSESS_MIN_PEAKS peaks
        tiny = _banded(seed=65).sample(LS.SNR_ASSESS_MIN_PEAKS - 5, random_state=2).reset_index(drop=True)
        assert LS.assess_snr(tiny)["decided_by"] == LS.SNR_DECIDED_TOO_FEW
        b = {f"r{i}": _banded(mode="random", seed=90 + i) for i in range(3)} | {"tiny": tiny}
        out = LS.assess_snr_batch(b)
        assert out["summary"]["batch_verdict"]["source"] == LS.SNR_SOURCE_POISSON
        v = out["per_sample"]["tiny"]
        assert v["decided_by"] == LS.SNR_DECIDED_BATCH and v["source"] == LS.SNR_SOURCE_POISSON
        assert out["summary"]["decided_by"] == {"band": 3, "batch": 1}

    def test_one_kind_and_empty(self):
        s = LS.assess_snr_batch({"a": _banded(seed=41), "b": _banded(seed=42)})["summary"]
        assert s["source"] == LS.SNR_SOURCE_SERVER
        e = LS.assess_snr_batch({})
        assert e["per_sample"] == {} and e["summary"]["source"] == "empty" and e["summary"]["spearman_median"] is None


class TestTheBatchVerdictReachesTheScorer:
    def test_a_registered_batch_verdict_replaces_a_cached_snapshot(self):
        # the scorer caches each sample's snapshot; registering the batch's verdict drops it, so
        # the next snapshot of a sample that cannot judge its own column reads the batch verdict
        thin = _banded(seed=81).sample(60, random_state=3).reset_index(drop=True)
        try:
            io_mascope.scoring_for_sample(_Client(), "thin1", peaks=thin)
            snap = io_mascope.scoring_snapshot(_Client(), "thin1", peaks=thin)
            assert snap["snr_decided_by"] == LS.SNR_DECIDED_FEW_BANDS and snap["snr_source"] == LS.SNR_SOURCE_SERVER
            io_mascope.set_batch_snr_verdict(["thin1"], {"source": LS.SNR_SOURCE_POISSON, "spearman": 0.1,
                                                         "n_samples": 5})
            snap2 = io_mascope.scoring_snapshot(_Client(), "thin1", peaks=thin)
            assert snap2["snr_decided_by"] == LS.SNR_DECIDED_BATCH and snap2["snr_source"] == LS.SNR_SOURCE_POISSON
            out = io_mascope.peaks_for_scoring("thin1", thin)
            assert not np.allclose(out["signal_to_noise"], thin["signal_to_noise"])
            io_mascope.clear_batch_snr_verdict(["thin1"])
            snap3 = io_mascope.scoring_snapshot(_Client(), "thin1", peaks=thin)
            assert snap3["snr_decided_by"] == LS.SNR_DECIDED_FEW_BANDS
        finally:
            io_mascope.clear_batch_snr_verdict()


class TestADecoyArmTakesItsRealArmsBatchVerdict:
    """A stand-in registered with its measured sample's snapshot (a decoy arm) is judged
    as that sample was where its own table cannot judge its column: by the batch verdict the measured
    snapshot recorded (snr_decided_by 'batch'), or one registered under the stand-in's own id."""
    GIVEN = {"sigma_ppm": 4.0, "mu_ppm": 0.0, "mz_tolerance_ppm": 15.0, "instrument_type": "tof",
             "sigma_source": "fitted", "mu_source": "fitted", "fitted_anchors": 40,
             "snr_source": LS.SNR_SOURCE_POISSON, "snr_decided_by": LS.SNR_DECIDED_BATCH, "snr_spearman": 0.31}

    def _thin(self):
        return _banded(seed=82).sample(60, random_state=4).reset_index(drop=True)

    def test_the_measured_samples_batch_verdict(self):
        thin = self._thin()
        assert LS.assess_snr(thin)["decided_by"] == LS.SNR_DECIDED_FEW_BANDS
        _, snap = io_mascope._inherited_scoring(self.GIVEN, thin, "decoy-1")
        assert snap["snr_decided_by"] == LS.SNR_DECIDED_BATCH and snap["snr_source"] == LS.SNR_SOURCE_POISSON
        assert snap["snr_spearman"] == 0.31

    def test_a_band_decided_measured_sample_lends_no_verdict(self):
        given = dict(self.GIVEN, snr_decided_by=LS.SNR_DECIDED_BAND)
        _, snap = io_mascope._inherited_scoring(given, self._thin(), "decoy-1")
        assert snap["snr_decided_by"] == LS.SNR_DECIDED_FEW_BANDS and snap["snr_source"] == LS.SNR_SOURCE_SERVER

    def test_a_verdict_registered_under_the_stand_ins_id_wins(self):
        try:
            io_mascope.set_batch_snr_verdict(["decoy-2"], {"source": LS.SNR_SOURCE_SERVER, "spearman": 0.8,
                                                           "n_samples": 5})
            _, snap = io_mascope._inherited_scoring(self.GIVEN, self._thin(), "decoy-2")
            assert snap["snr_decided_by"] == LS.SNR_DECIDED_BATCH and snap["snr_source"] == LS.SNR_SOURCE_SERVER
            # and another sample's registered verdict is never read for it
            _, snap2 = io_mascope._inherited_scoring(dict(self.GIVEN, snr_decided_by=None), self._thin(), "decoy-3")
            assert snap2["snr_decided_by"] == LS.SNR_DECIDED_FEW_BANDS
        finally:
            io_mascope.clear_batch_snr_verdict()

    def test_through_the_offline_registration(self):
        thin = self._thin()
        try:
            io_mascope.register_offline_sample("decoy-4", thin, scoring=self.GIVEN)
            snap = io_mascope.scoring_snapshot(_Client(), "decoy-4", peaks=thin)
            assert snap["snr_source"] == LS.SNR_SOURCE_POISSON and snap["snr_decided_by"] == LS.SNR_DECIDED_BATCH
            out = io_mascope.peaks_for_scoring("decoy-4", thin)
            assert not np.allclose(out["signal_to_noise"], thin["signal_to_noise"])
        finally:
            io_mascope.unregister_offline_sample("decoy-4")


class TestTheSnapshotRecordsHowTheColumnWasJudged:
    def test_snapshot_keys(self):
        peaks = _banded(seed=51)
        io_mascope.scoring_for_sample(_Client(), "tofband", peaks=peaks)
        snap = io_mascope.scoring_snapshot(_Client(), "tofband", peaks=peaks)
        assert snap["snr_source"] == io_mascope.SNR_SOURCE_SERVER
        assert snap["snr_decided_by"] == LS.SNR_DECIDED_BAND
        assert snap["snr_spearman_file"] < LS.SNR_MIN_SPEARMAN < snap["snr_spearman_band"]
        assert snap["snr_spearman"] == snap["snr_spearman_band"]
        assert io_mascope.peaks_for_scoring("tofband", peaks) is peaks
