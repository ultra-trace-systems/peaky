"""Two optional readings of an absent predicted isotope line (local_scoring module note "Two optional readings of
an absent predicted line"), each its own switch, both off by default.

(a) Detection-weighted charge (Orbitrap-class runs): a line the fit charges as absent keeps L = 0.3 but its weight
    is pr x p_det(S), S = natural share x the M0's S/N, p_det = 1 / (1 + (S50 / S)^beta). Only where the fit charges
    today (pr x S/N0 >= 3): a weight can only fall.
(b) The reagent's own heavy-halogen line under a taller neighbour (TOF-class runs): the 81Br line of [M+Br]- on a
    Br-free neutral (37Cl of [M+Cl]- likewise), with no matched peak and charged by the fit, is left out of the score
    when a peak no line of the envelope matched (one in the line's own window included), at least as tall as the
    line's predicted height, lies within 1 FWHM. Under the merge a merged line counts only when the heavy-isotope
    member carries >= 0.90 of its members' share; that share is recorded on every examined line.

Every spectrum is built by hand from the predictor's own envelope; the formulas are synthetic test compositions
chosen for their isotope structure only. Offline: nothing here touches a network.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mascope_tools.composition import PatternScoring, utils  # noqa: E402
from mascope_tools.composition.heuristic_filter import (  # noqa: E402
    anchor_on_monoisotopic,
    predict_isotopes,
    score_pattern_v2,
)

from peaky.assignment.passes import PassConfig  # noqa: E402
from peaky.chem.resolution import Resolution  # noqa: E402
from peaky.io import local_scoring as LS  # noqa: E402

ORBI_SC = PatternScoring(sigma_ppm=0.58, mu_ppm=0.0, mz_tolerance_ppm=5.0)
TOF_SC = PatternScoring(sigma_ppm=3.04, mu_ppm=0.0, mz_tolerance_ppm=15.0)
ORBI_MODEL = Resolution.from_mascope([120_000.0 * 200.0 ** 0.5], "orbitrap")
#: a TOF width model (the rational form): FWHM = a * m + b (~22 mDa at m/z 205)
TOF_MODEL = Resolution.from_mascope([1.0e-4, 2.0e-3], "tof")
TOF_W = LS.line_fwhm(TOF_MODEL)[0]
PDET = {"S50": LS.PDET_S50, "beta": LS.PDET_BETA}
RL = {"resolution": TOF_MODEL.as_dict()}
H0 = 1.0e6


def _mech(adduct):
    return utils.parse_ionization(LS.adduct_to_mech(adduct))


def _envelope(neutral, adduct):
    im = _mech(adduct)
    body = utils.combine_formula_and_ionization(neutral, im)[:-1]
    mz, it, lab = anchor_on_monoisotopic(*predict_isotopes(body, im.charge))
    return np.asarray(mz, float), np.asarray(it, float) / float(it[0]), [str(x) for x in lab]


def _spectrum(mz, rel, snr0, *, drop=(), height=None, extra=()):
    """One peak per predicted line (the M0 at H0, every line at its share unless `height` maps an index to
    another share), S/N proportional to height (an Orbitrap's flat noise), lines in `drop` left out, `extra`
    (m/z, height) peaks added."""
    rows = []
    for i, (m, r) in enumerate(zip(mz, rel)):
        if i in drop:
            continue
        h = (height or {}).get(i, r) * H0
        rows.append((f"p{i}", float(m), h))
    for j, (m, h) in enumerate(extra):
        rows.append((f"x{j}", float(m), float(h)))
    out = pd.DataFrame(rows, columns=["peak_id", "mz", "height"])
    out["area"] = out["height"]
    out["signal_to_noise"] = out["height"] / H0 * snr0
    return out.sort_values("mz").reset_index(drop=True)


def _score(peaks, neutral, adduct, scoring=ORBI_SC, **kw):
    flat = LS.score_candidates_local(peaks, [neutral], [adduct], scoring=scoring, **kw)
    return flat


def _ion(flat):
    return float(flat["ion_score"].iloc[0])


def _p(s):
    return 1.0 / (1.0 + (LS.PDET_S50 / s) ** LS.PDET_BETA)


# ---------------------------------------------------------------------------------------------------------------
# (a) the detection-weighted charge
# ---------------------------------------------------------------------------------------------------------------
CHO, CHO_ADD = "C10H16O4", "[M-H]-"


class TestTheCurve:
    def test_the_fixed_pair_and_its_shape(self):
        assert 5.9 <= LS.PDET_S50 <= 6.0 and 8.0 <= LS.PDET_BETA <= 8.1
        assert LS.detection_probability(LS.PDET_S50) == pytest.approx(0.5)
        for s in (3.0, 5.0, 6.0, 8.0, 24.0, 100.0):
            assert LS.detection_probability(s) == pytest.approx(_p(s), rel=1e-12)
            assert 0.0 < LS.detection_probability(s) < 1.0
        assert LS.detection_probability(24.0) >= 0.99998
        assert LS.detection_probability(0.0) == 0.0 and LS.detection_probability(float("nan")) == 0.0
        s = np.linspace(0.5, 200, 400)
        assert np.all(np.diff(LS.detection_probability(s)) >= 0)

    def test_the_weighted_fit_is_the_library_s_with_factor_one(self):
        rng = np.random.default_rng(3)
        for _ in range(400):
            n = int(rng.integers(1, 9))
            pr = np.concatenate([[1.0], 10 ** rng.uniform(-4, 0.3, n - 1)])
            oi = np.where(rng.uniform(size=n) < 0.4, 0.0, pr * rng.uniform(0.5, 1.5, n) * 1e5)
            oi[0] = 1e5 if rng.uniform() < 0.95 else 0.0
            me = rng.normal(0, 1, n)
            snr = np.where(rng.uniform(size=n) < 0.1, np.nan, 10 ** rng.uniform(0, 4, n))
            a = score_pattern_v2(me, oi, snr, pr, sigma_ppm=0.6, k_detect=3.0)
            b = LS.score_v2_absence_weighted(me, oi, snr, pr, np.ones(n), sigma_ppm=0.6, k_detect=3.0)
            assert a == b
            # the mirror path itself (a factor just below 1 forces it) stays within rounding of the library
            c = LS.score_v2_absence_weighted(me, oi, snr, pr, np.full(n, 1.0 - 1e-15), sigma_ppm=0.6, k_detect=3.0)
            assert c == pytest.approx(a, rel=1e-12, abs=1e-15)

    def test_a_factor_can_only_lower_a_weight(self):
        # a factor above 1 is clipped: a charged line never weighs more than pr
        me, oi, snr, pr = np.zeros(2), np.array([1e5, 0.0]), np.array([100.0, np.nan]), np.array([1.0, 0.5])
        base = score_pattern_v2(me, oi, snr, pr, sigma_ppm=0.6)
        assert LS.score_v2_absence_weighted(me, oi, snr, pr, np.array([1.0, 5.0]), sigma_ppm=0.6) == base
        assert LS.score_v2_absence_weighted(me, oi, snr, pr, np.array([1.0, 0.5]), sigma_ppm=0.6) > base


class TestTheChargedLine:
    """Every line present but the 13C line, which is absent at a chosen predicted S/N S."""

    def _case(self, s, **kw):
        mz, rel, lab = _envelope(CHO, CHO_ADD)
        i13 = lab.index("13C")
        snr0 = s / rel[i13]
        peaks = _spectrum(mz, rel, snr0, drop={i13})
        off = _score(peaks, CHO, CHO_ADD, **kw)
        on = _score(peaks, CHO, CHO_ADD, iso_absence_pdet=PDET, **kw)
        return off, on, i13, snr0

    def test_off_is_the_scorer_as_before(self):
        off, _, _, _ = self._case(8.0)
        assert "iso_pdet_weight" not in off.columns

    def test_below_the_s_n_3_gate_the_line_is_left_out_as_before(self):
        off, on, i13, _ = self._case(2.9)
        assert _ion(on) == _ion(off)
        assert on["iso_pdet_weight"].isna().all()

    @pytest.mark.parametrize("s", [3.0 * (1 + 1e-9), 5.0, 6.0, 8.0, 24.0, 100.0])
    def test_a_charged_line_weighs_pr_times_p_det(self, s):
        off, on, i13, snr0 = self._case(s)
        row = on[on["iso_label"] == "13C"].iloc[0]
        assert pd.isna(row["sample_peak_id"])
        assert row["iso_pdet_weight"] == pytest.approx(_p(row["rel_abundance"] * snr0), rel=1e-12)
        # every other line is matched at its own share (L = 1): the score is the weighted mean of the one 0.3
        others = on[on["iso_label"] != "13C"]
        assert others["sample_peak_id"].notna().all()
        assert others["iso_pdet_weight"].isna().all()
        w = row["rel_abundance"] * _p(row["rel_abundance"] * snr0)
        expect = np.exp(w * np.log(0.3) / (others["rel_abundance"].sum() + w))
        assert _ion(on) == pytest.approx(expect, rel=1e-7)
        w0 = row["rel_abundance"]
        assert _ion(off) == pytest.approx(np.exp(w0 * np.log(0.3) / (others["rel_abundance"].sum() + w0)), rel=1e-7)
        assert _ion(on) >= _ion(off)
        if s >= 24.0:
            assert _ion(on) - _ion(off) <= 1e-4
        # the mass-free score reads the same weights
        assert on["ion_score_massfree"].iloc[0] == pytest.approx(expect, rel=1e-7)

    def test_without_an_m0_s_n_the_fallback_is_untouched(self):
        mz, rel, lab = _envelope(CHO, CHO_ADD)
        peaks = _spectrum(mz, rel, 50.0, drop={lab.index("13C")}).drop(columns=["signal_to_noise"])
        off = _score(peaks, CHO, CHO_ADD)
        on = _score(peaks, CHO, CHO_ADD, iso_absence_pdet=PDET)
        assert _ion(on) == _ion(off)
        assert on["iso_pdet_weight"].isna().all()

    def test_matched_lines_and_the_mass_terms_are_untouched(self):
        # a mass error on the M0 and a short (but matched) 13C line: nothing absent above the gate, same score
        mz, rel, lab = _envelope(CHO, CHO_ADD)
        i13 = lab.index("13C")
        peaks = _spectrum(mz, rel, 2000.0, height={i13: rel[i13] * 0.8})
        peaks.loc[peaks["peak_id"] == "p0", "mz"] *= 1 + 0.4e-6
        off = _score(peaks, CHO, CHO_ADD)
        on = _score(peaks, CHO, CHO_ADD, iso_absence_pdet=PDET)
        assert _ion(on) == _ion(off) and on["iso_pdet_weight"].isna().all()
        pd.testing.assert_frame_equal(on.drop(columns=["iso_pdet_weight"]), off)


class TestTheNaturalShare:
    """An area-read band lowers the share the fit gates on; the curve is read at the natural share."""

    RESP = {"x": [0.0, 4.0], "y": [0.6, 0.6], "lo": [0.6, 0.6], "col": "area"}

    def test_p_det_is_read_at_the_natural_share(self):
        mz, rel, lab = _envelope(CHO, CHO_ADD)
        i13 = lab.index("13C")
        snr0 = 4.0 / (0.6 * rel[i13])            # gated share x S/N0 = 4 (charged); natural share x S/N0 = 6.67
        peaks = _spectrum(mz, rel, snr0, drop={i13})
        kw = dict(intensity_col="area", iso_response=self.RESP)
        off = _score(peaks, CHO, CHO_ADD, **kw)
        on = _score(peaks, CHO, CHO_ADD, iso_absence_pdet=PDET, **kw)
        row = on[on["iso_label"] == "13C"].iloc[0]
        assert row["rel_abundance"] == pytest.approx(0.6 * rel[i13], rel=1e-9)       # the band's lowered share
        assert row["iso_pdet_weight"] == pytest.approx(_p(rel[i13] * snr0), rel=1e-9)   # natural: S = 6.67
        assert row["iso_pdet_weight"] != pytest.approx(_p(0.6 * rel[i13] * snr0), rel=1e-3)
        assert _ion(on) > _ion(off)


def _c20_like_spectrum(wrong_ion_neutral, adduct, truth_neutral, snr0, truth_adduct=None):
    """Peaks at the wrong formula's predicted m/z, each at the height of the same-labelled line of a truth
    envelope (`truth_adduct`, default the same adduct; lines the truth lacks are not placed)."""
    mz, rel, lab = _envelope(wrong_ion_neutral, adduct)
    _, trel, tlab = _envelope(truth_neutral, truth_adduct or adduct)
    share = dict(zip(tlab, trel))
    keep = {i: share[lb] for i, lb in enumerate(lab) if lb in share}
    return _spectrum(mz, rel, snr0, drop={i for i in range(len(lab)) if i not in keep}, height=keep)


class TestCarbonCountTestKept:
    """A wrong low-carbon formula on a C20-like envelope at S/N 1000: its 13C line reads far off its share and is
    charged at S >> 24, where p_det ~ 1: the wrong formula gains nothing that matters."""

    def test_new_is_not_above_base(self):
        peaks = _c20_like_spectrum("C14H16O11", "[M-H]-", "C20H16O11", 1000.0)
        off = _score(peaks, "C14H16O11", "[M-H]-")
        on = _score(peaks, "C14H16O11", "[M-H]-", iso_absence_pdet=PDET)
        r13 = on[on["iso_label"] == "13C"].iloc[0]
        assert pd.isna(r13["sample_peak_id"]) and r13["iso_pdet_weight"] > 0.99999
        assert _ion(on) <= _ion(off) + 1e-4


class TestOnePeakUnderTwoLines:
    """Merge off: one peak at the 18O m/z holds the 13C2 and the 18O share; both lines read absent. Where both
    sit at S >= 24 the score is unchanged to 1e-4; where they sit in S 3-8 the charge falls (by the rule)."""

    N, A = "C24H36O12", "[M-H]-"

    def _case(self, snr0):
        mz, rel, lab = _envelope(self.N, self.A)
        i2, io = lab.index("13C2"), lab.index("18O")
        peaks = _spectrum(mz, rel, snr0, drop={i2}, height={io: rel[i2] + rel[io]})
        off = _score(peaks, self.N, self.A)
        on = _score(peaks, self.N, self.A, iso_absence_pdet=PDET)
        return off, on, min(rel[i2], rel[io]) * snr0, max(rel[i2], rel[io]) * snr0

    def test_bright_new_is_not_above_base(self):
        off, on, s_lo, _ = self._case(2000.0)
        assert s_lo >= 24.0
        assert _ion(on) <= _ion(off) + 1e-4

    def test_in_the_steep_band_the_rise_is_the_rule_s(self):
        off, on, s_lo, s_hi = self._case(200.0)
        assert 3.0 <= s_lo and s_hi <= 8.0
        ch = on[on["iso_pdet_weight"].notna()]
        assert set(ch["iso_label"]) >= {"13C2", "18O"}
        assert _ion(on) > _ion(off)          # reported: rule-licensed (a lower charge in S 3-8)


class TestNoConfirmationState:
    """(a) adds one row column and changes one weight: no row says an element or a line is confirmed or
    untested, whatever the case (a wrong K adduct, a wrong S-for-Br, a wrong Si-for-S, a wrong Cl-S-Si formula)."""

    CASES = [("C8H8O3", "[M+K]+", "C8H8O3", 50.0, "[M+Na]+"),
             ("C6H5BrO2S2", "[M-H]-", "C6H5BrO2", 50.0, None),
             ("C12H10O7Si5", "[M-H]-", "C12H10O7S3", 300.0, None),
             ("C17H23ClO8S3Si3", "[M-H]-", "C17H23ClO8S3", 17.0, None)]

    @pytest.mark.parametrize("wrong, add, truth, snr0, tadd", CASES)
    def test_only_the_weight_column_is_added(self, wrong, add, truth, snr0, tadd):
        peaks = _c20_like_spectrum(wrong, add, truth, snr0, tadd)
        off = _score(peaks, wrong, add)
        on = _score(peaks, wrong, add, iso_absence_pdet=PDET)
        if off.empty:
            assert on.empty
            return
        assert set(on.columns) - set(off.columns) == {"iso_pdet_weight"}
        assert not any(("confirm" in c) or ("untested" in c) or ("unverified" in c) or ("support" in c)
                       for c in on.columns)
        assert _ion(on) >= _ion(off)
        pd.testing.assert_frame_equal(on.drop(columns=["iso_pdet_weight", "compound_score", "ion_score",
                                                       "ion_score_massfree", "iso_score", "compound_category",
                                                       "ion_category", "iso_category"]),
                                      off.drop(columns=["compound_score", "ion_score", "ion_score_massfree",
                                                        "iso_score", "compound_category", "ion_category",
                                                        "iso_category"]))


# ---------------------------------------------------------------------------------------------------------------
# (b) the reagent's own heavy-halogen line under a taller neighbour (TOF)
# ---------------------------------------------------------------------------------------------------------------
BRFREE, BR_ADD = "C6H6O3", "[M+Br]-"


def _br_case(neutral=BRFREE, adduct=BR_ADD, *, f_height=1.5, f_dist=0.6, snr0=200.0, line="81Br", side=1.0,
             drop_labels=("81Br",), **kw):
    mz, rel, lab = _envelope(neutral, adduct)
    i = lab.index(line)
    drop = {lab.index(x) for x in drop_labels}
    extra = [(mz[i] + side * f_dist * TOF_W(mz[i]), f_height * rel[i] * H0)]
    peaks = _spectrum(mz, rel, snr0, drop=drop, extra=extra)
    off = _score(peaks, neutral, adduct, scoring=TOF_SC, **kw)
    on = _score(peaks, neutral, adduct, scoring=TOF_SC, iso_absence_reagent_line=RL, **kw)
    return off, on


def _row(flat, label):
    return flat[flat["iso_label"] == label].iloc[0]


class TestTheReagentLine:
    def test_off_is_the_scorer_as_before(self):
        off, _ = _br_case()
        assert "iso_reagent_line_left_out" not in off.columns

    @pytest.mark.parametrize("side", [1.0, -1.0])
    def test_a_taller_unmatched_neighbour_within_one_fwhm_leaves_it_out(self, side):
        off, on = _br_case(side=side)
        r = _row(on, "81Br")
        assert bool(r["iso_reagent_line_left_out"]) and r["iso_reagent_line_peak_id"] == "x0"
        assert pd.isna(r["sample_peak_id"])
        assert int(on["iso_reagent_line_left_out"].sum()) == 1
        # left out = as below noise: the score is the one with that line's share at 0
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        assert _ion(on) > _ion(off)
        assert _ion(on) == pytest.approx(1.0, abs=1e-6)       # every other line present at its own share

    @pytest.mark.parametrize("f_height, f_dist", [(0.9, 0.6), (1.5, 1.1), (0.999, 0.99)])
    def test_a_shorter_or_farther_neighbour_leaves_it_charged(self, f_height, f_dist):
        off, on = _br_case(f_height=f_height, f_dist=f_dist)
        assert not on["iso_reagent_line_left_out"].any()
        assert _ion(on) == _ion(off)

    def test_at_the_bounds_it_is_left_out(self):
        _, on = _br_case(f_height=1.0 + 1e-9, f_dist=1.0 - 1e-9)
        assert bool(_row(on, "81Br")["iso_reagent_line_left_out"])

    def test_with_the_tof_minor_line_record_too(self):
        rec = {"resolution": TOF_MODEL.as_dict(), "edge": 50.0, "m1": None}
        off, on = _br_case(tof_lines=rec)
        assert bool(_row(on, "81Br")["iso_reagent_line_left_out"]) and _ion(on) > _ion(off)

    @pytest.mark.parametrize("neutral, adduct", [("C7H5BrO2", "[M-H]-"), ("C6H5BrO3", "[M+Br]-")])
    def test_a_neutral_s_own_bromine_line_is_never_left_out(self, neutral, adduct):
        off, on = _br_case(neutral, adduct)
        assert not on["iso_reagent_line_left_out"].any()
        assert _ion(on) == _ion(off)
        pd.testing.assert_frame_equal(on.drop(columns=["iso_reagent_line_left_out", "iso_reagent_line_peak_id",
                                                       "iso_reagent_line_share"]),
                                      off)

    def test_a_neighbour_another_line_of_the_envelope_matched_is_no_relief(self):
        # a Cl3 neutral on [M+Br]-: its 37Cl line (share ~0.96) matches a peak 14 ppm below it, outside the 81Br
        # line's window (0.9 mDa above the 37Cl line) and within 1 FWHM of it, taller than the 81Br line
        n = "C6H3Cl3O"
        mz, rel, lab = _envelope(n, BR_ADD)
        icl, ibr = lab.index("37Cl"), lab.index("81Br")
        pos = mz[icl] * (1 - 14e-6)
        h = 1.2 * rel[icl]
        assert h >= rel[ibr] and abs(pos - mz[ibr]) / mz[ibr] * 1e6 > 15.0 and abs(pos - mz[ibr]) < TOF_W(mz[ibr])
        peaks = _spectrum(mz, rel, 200.0, drop={icl, ibr}, extra=[(pos, h * H0)])
        on = _score(peaks, n, BR_ADD, scoring=TOF_SC, iso_absence_reagent_line=RL)
        off = _score(peaks, n, BR_ADD, scoring=TOF_SC)
        assert _row(on, "37Cl")["sample_peak_id"] == "x0"
        assert not on["iso_reagent_line_left_out"].any()
        assert _ion(on) == _ion(off)

    def test_an_over_tall_peak_in_the_line_s_own_window_is_the_taller_neighbour(self):
        # a too-tall peak in the 81Br line's own window (read, failed the ratio test, matched by no line): relieves
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        i = lab.index("81Br")
        assert 0.1 * TOF_W(mz[i]) / mz[i] * 1e6 < TOF_SC.mz_tolerance_ppm
        off, on = _br_case(f_height=3.0, f_dist=0.1)
        r = _row(on, "81Br")
        assert bool(r["iso_reagent_line_left_out"]) and r["iso_reagent_line_peak_id"] == "x0"
        assert pd.isna(r["sample_peak_id"]) and _ion(on) > _ion(off)
        assert _ion(on) == pytest.approx(1.0, abs=1e-6)

    def test_a_too_short_peak_in_the_window_does_not_block_a_qualifying_neighbour(self):
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        i = lab.index("81Br")
        extra = [(mz[i] + 0.02 * TOF_W(mz[i]), 0.5 * rel[i] * H0),       # in the window, too short (fails the ratio)
                 (mz[i] - 0.7 * TOF_W(mz[i]), 1.2 * rel[i] * H0)]        # outside the window, qualifies
        assert abs(extra[0][0] - mz[i]) / mz[i] * 1e6 < TOF_SC.mz_tolerance_ppm
        assert abs(extra[1][0] - mz[i]) / mz[i] * 1e6 > TOF_SC.mz_tolerance_ppm
        peaks = _spectrum(mz, rel, 200.0, drop={i}, extra=extra)
        off = _score(peaks, BRFREE, BR_ADD, scoring=TOF_SC)
        on = _score(peaks, BRFREE, BR_ADD, scoring=TOF_SC, iso_absence_reagent_line=RL)
        r = _row(on, "81Br")
        assert pd.isna(r["sample_peak_id"])
        assert bool(r["iso_reagent_line_left_out"]) and r["iso_reagent_line_peak_id"] == "x1"
        assert _ion(on) > _ion(off)

    @pytest.mark.parametrize("side", [1.0, -1.0])
    def test_a_neighbour_at_exactly_one_fwhm_qualifies(self, side):
        off, on = _br_case(f_height=1.0, f_dist=1.0, side=side)
        assert bool(_row(on, "81Br")["iso_reagent_line_left_out"]) and _ion(on) > _ion(off)

    def test_composite_lines_of_a_two_bromine_adduct_are_untouched(self):
        mz, rel, lab = _envelope(BRFREE, "[M+HBr+Br]-")
        comp = [x for x in ("13C+81Br", "81Br2") if x in lab]
        assert comp
        drop = {lab.index(x) for x in comp}
        extra = [(mz[lab.index(x)] + 0.6 * TOF_W(mz[lab.index(x)]), 3.0 * rel[lab.index(x)] * H0) for x in comp]
        peaks = _spectrum(mz, rel, 200.0, drop=drop, extra=extra)
        on = _score(peaks, BRFREE, "[M+HBr+Br]-", scoring=TOF_SC, iso_absence_reagent_line=RL)
        off = _score(peaks, BRFREE, "[M+HBr+Br]-", scoring=TOF_SC)
        assert not on["iso_reagent_line_left_out"].any() and _ion(on) == _ion(off)
        # its single-81Br line, absent under such a neighbour, is the one line that may be left out
        i = lab.index("81Br")
        peaks2 = _spectrum(mz, rel, 200.0, drop={i}, extra=[(mz[i] + 0.6 * TOF_W(mz[i]), 3.0 * rel[i] * H0)])
        on2 = _score(peaks2, BRFREE, "[M+HBr+Br]-", scoring=TOF_SC, iso_absence_reagent_line=RL)
        assert list(on2.loc[on2["iso_reagent_line_left_out"], "iso_label"]) == ["81Br"]

    def test_a_chloride_adduct_s_37cl_line_likewise(self):
        off, on = _br_case(BRFREE, "[M+Cl]-", line="37Cl", drop_labels=("37Cl",))
        assert bool(_row(on, "37Cl")["iso_reagent_line_left_out"]) and _ion(on) > _ion(off)

    def test_a_13c_line_is_never_left_out(self):
        off, on = _br_case(line="13C", drop_labels=("13C",), f_height=3.0)
        assert not on["iso_reagent_line_left_out"].any() and _ion(on) == _ion(off)


class TestTwoReadingsOfOneIon:
    """One ion C6H4BrO3S-, read as [M+Br]- of the Br-free C6H4O3S and as [M-H]- of the Br-carrying C6H5BrO3S; its
    81Br line absent under a 3x neighbour at 0.3 FWHM. The Br-carrying reading is unchanged either way. The
    [M+Br]- reading's reagent line is left out whether or not a peak sits on the 34S line (10 ppm from the 81Br
    line on this TOF, inside its window: the 34S line matches it, so it is no neighbour and no obstacle); under
    the merge the 34S member holds ~0.04 of the merged line and the line still counts."""

    @pytest.mark.parametrize("merge", [False, True])
    @pytest.mark.parametrize("stray_34s", [True, False])
    def test_the_br_carrying_reading_is_unchanged(self, stray_34s, merge):
        mz, rel, lab = _envelope("C6H4O3S", BR_ADD)
        i = lab.index("81Br")
        drop = {i} if stray_34s else {i, lab.index("34S")}
        peaks = _spectrum(mz, rel, 200.0, drop=drop, extra=[(mz[i] + 0.3 * TOF_W(mz[i]), 3.0 * rel[i] * H0)])
        kw = {"iso_merge": MERGE} if merge else {}
        res = {}
        for n, a in (("C6H4O3S", BR_ADD), ("C6H5BrO3S", "[M-H]-")):
            res[(n, "off")] = _ion(_score(peaks, n, a, scoring=TOF_SC, **kw))
            on = _score(peaks, n, a, scoring=TOF_SC, iso_absence_reagent_line=RL, **kw)
            res[(n, "on")] = _ion(on)
            if n == "C6H5BrO3S":
                assert on["iso_reagent_line_share"].isna().all()
        assert res[("C6H5BrO3S", "on")] == res[("C6H5BrO3S", "off")]
        assert res[("C6H4O3S", "on")] > res[("C6H4O3S", "off")]


class TestADecoyReading:
    """A non-Br [M-H]- ion (C7H10NO5S2-) and a wrong [M+Br]- reading of a Br-free neutral (C8H13O4 + Br) 1.3 ppm
    apart, a taller unmatched peak near the wrong reading's 81Br line. The truth's own 34S peak sits in that line's
    window (7 ppm off) but is far shorter than the line's prediction: it neither qualifies nor blocks, so the wrong
    reading's line is left out with that peak present or gone. The stated residual of the rule: the wrong reading
    gains (here across 0.70), the truth's score does not move, and the wrong reading stays below the truth."""

    T, TA, W, WA = "C7H11NO5S2", "[M-H]-", "C8H13O4", BR_ADD

    def _peaks(self, keep_34s):
        mz, rel, lab = _envelope(self.T, self.TA)
        wmz, wrel, wlab = _envelope(self.W, self.WA)
        i = wlab.index("81Br")
        drop = set() if keep_34s else {lab.index("34S")}
        return _spectrum(mz, rel, 200.0, drop=drop, extra=[(wmz[i] + 0.6 * TOF_W(wmz[i]), 1.5 * wrel[i] * H0)])

    def _scores(self, peaks):
        out = {}
        for n, a in ((self.T, self.TA), (self.W, self.WA)):
            for k, kw in (("off", {}), ("on", {"iso_absence_reagent_line": RL})):
                f = _score(peaks, n, a, scoring=TOF_SC, **kw)
                out[(n, k)] = _ion(f) if not f.empty else 0.0
        return out

    @pytest.mark.parametrize("keep_34s", [True, False])
    def test_the_wrong_reading_gains_and_the_truth_does_not_move(self, keep_34s):
        s = self._scores(self._peaks(keep_34s))
        assert s[(self.T, "on")] == s[(self.T, "off")]
        assert s[(self.W, "on")] > s[(self.W, "off")]
        assert s[(self.W, "on")] < s[(self.T, "on")]


# ---------------------------------------------------------------------------------------------------------------
# (b) the share a merged line's heavy-halogen member holds, the examined lines, the fit's own charge
# ---------------------------------------------------------------------------------------------------------------
MERGE = {"resolution": TOF_MODEL.as_dict()}


def _plus2_case(neutral, adduct, *, merge=True, f_height=1.5, f_dist=0.6, snr0=200.0, no_snr=False, **kw):
    """Every predicted line at nominal +2 dropped (so the merged +2 line is absent), a peak `f_height` x the
    heavy-halogen line's share at `f_dist` FWHM above it."""
    mz, rel, lab = _envelope(neutral, adduct)
    x = "81Br" if "Br" in adduct else "37Cl"
    i = lab.index(x)
    nom = np.rint(mz - mz[0])
    drop = {j for j in range(len(mz)) if nom[j] == nom[i]}
    peaks = _spectrum(mz, rel, snr0, drop=drop, extra=[(mz[i] + f_dist * TOF_W(mz[i]), f_height * rel[i] * H0)])
    if no_snr:
        peaks = peaks.drop(columns=["signal_to_noise"])
    mk = {"iso_merge": MERGE} if merge else {}
    off = _score(peaks, neutral, adduct, scoring=TOF_SC, **mk, **kw)
    on = _score(peaks, neutral, adduct, scoring=TOF_SC, iso_absence_reagent_line=RL, **mk, **kw)
    return off, on


def _examined(flat):
    return flat[flat["iso_reagent_line_share"].notna()]


class TestTheMergedShare:
    def test_the_constant(self):
        assert LS.REAGENT_LINE_MERGED_SHARE_MIN == 0.9

    @pytest.mark.parametrize("neutral, lo, hi", [("C20H30O8", 0.95, 0.975),      # 81Br | 18O | 13C2
                                                 ("C10H16O5", 0.98, 0.995),      # 81Br | 18O
                                                 ("C10H16O5S", 0.93, 0.955)])    # 34S | 81Br | 18O
    def test_a_br_free_bromide_adduct_s_merged_line_is_left_out(self, neutral, lo, hi):
        off, on = _plus2_case(neutral, BR_ADD)
        ex = _examined(on)
        assert len(ex) == 1
        r = ex.iloc[0]
        assert "81Br" in str(r["iso_merged_labels"]).split("|") and len(str(r["iso_merged_labels"]).split("|")) > 1
        assert lo < r["iso_reagent_line_share"] < hi
        assert bool(r["iso_reagent_line_left_out"]) and r["iso_reagent_line_peak_id"] == "x0"
        assert _ion(on) > _ion(off)

    def test_the_share_is_the_heavy_member_s_share_of_the_members_sum(self):
        # merged line 34S | 81Br | 18O: the 81Br member over the three members' summed share (going into the merge)
        mz, rel, lab = _envelope("C10H16O5S", BR_ADD)
        want = rel[lab.index("81Br")] / sum(rel[lab.index(x)] for x in ("81Br", "34S", "18O"))
        _, on = _plus2_case("C10H16O5S", BR_ADD)
        assert _examined(on).iloc[0]["iso_reagent_line_share"] == pytest.approx(want, rel=1e-12)

    @pytest.mark.parametrize("neutral", ["C10H16O5S", "C12H20O6S"])
    def test_a_chloride_adduct_with_one_s_is_examined_not_relieved(self, neutral):
        off, on = _plus2_case(neutral, "[M+Cl]-")
        ex = _examined(on)
        assert len(ex) == 1
        r = ex.iloc[0]
        assert r["iso_label"] == "37Cl" and "34S" in str(r["iso_merged_labels"])
        assert 0.8 < r["iso_reagent_line_share"] < 0.88
        assert not on["iso_reagent_line_left_out"].any() and pd.isna(r["iso_reagent_line_peak_id"])
        assert _ion(on) == _ion(off)
        pd.testing.assert_frame_equal(on.drop(columns=["iso_reagent_line_left_out", "iso_reagent_line_peak_id",
                                                       "iso_reagent_line_share"]), off)

    def test_without_the_merge_the_same_37cl_line_is_its_own_and_left_out(self):
        off, on = _plus2_case("C10H16O5S", "[M+Cl]-", merge=False)
        r = _row(on, "37Cl")
        assert r["iso_reagent_line_share"] == 1.0 and bool(r["iso_reagent_line_left_out"])
        assert _ion(on) > _ion(off)

    def test_an_unmerged_line_under_the_merge_holds_share_one(self):
        # C6H6O3 + Br: nothing at nominal +2 joins the 81Br line
        off, on = _plus2_case("C6H6O3", BR_ADD)
        r = _row(on, "81Br")
        assert pd.isna(r["iso_merged_labels"]) and r["iso_reagent_line_share"] == 1.0
        assert bool(r["iso_reagent_line_left_out"])


class TestTheExaminedRecord:
    def test_the_column_is_nan_on_every_line_not_examined(self):
        _, on = _br_case()
        ex = _examined(on)
        assert list(ex["iso_label"]) == ["81Br"] and ex.iloc[0]["iso_reagent_line_share"] == 1.0
        assert on.loc[on["iso_label"] != "81Br", "iso_reagent_line_share"].isna().all()

    def test_nan_on_m0_13c_34s_and_composite_lines(self):
        mz, rel, lab = _envelope("C6H6O3S", "[M+HBr+Br]-")
        keep = {"M0"}
        drop = {j for j, x in enumerate(lab) if x not in keep}
        peaks = _spectrum(mz, rel, 200.0, drop=drop)
        on = _score(peaks, "C6H6O3S", "[M+HBr+Br]-", scoring=TOF_SC, iso_absence_reagent_line=RL)
        ex = _examined(on)
        assert list(ex["iso_label"]) == ["81Br"]
        for x in ("M0", "13C", "34S", "81Br2", "13C+81Br"):
            if x in lab:
                assert pd.isna(_row(on, x)["iso_reagent_line_share"]), x

    def test_a_matched_heavy_line_is_not_examined(self):
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        on = _score(_spectrum(mz, rel, 200.0), BRFREE, BR_ADD, scoring=TOF_SC, iso_absence_reagent_line=RL)
        assert on["iso_reagent_line_share"].isna().all() and not on["iso_reagent_line_left_out"].any()

    @pytest.mark.parametrize("neutral, adduct", [("C7H5BrO2", "[M-H]-"), ("C6H5BrO3", "[M+Br]-")])
    def test_nan_on_an_ion_whose_neutral_carries_the_halogen(self, neutral, adduct):
        _, on = _br_case(neutral, adduct)
        assert on["iso_reagent_line_share"].isna().all()

    def test_absent_with_the_reading_off(self):
        off, _ = _br_case()
        assert "iso_reagent_line_share" not in off.columns
        offm, _ = _plus2_case("C10H16O5S", BR_ADD)
        assert "iso_reagent_line_share" not in offm.columns

    def test_absent_on_an_orbitrap_scored_table_when_not_handed_over(self):
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        peaks = _spectrum(mz, rel, 200.0, drop={lab.index("81Br")})
        flat = _score(peaks, BRFREE, BR_ADD, scoring=ORBI_SC, iso_absence_pdet=PDET)
        assert not {"iso_reagent_line_share", "iso_reagent_line_left_out"} & set(flat.columns)
        from peaky.assignment import assign as A
        cfg = PassConfig(iso_absence_reagent_line=True)
        cfg.instrument_class = "orbitrap"
        assert A._iso_absence_records(cfg, ORBI_MODEL)[1] is None


class TestTheFitsOwnCharge:
    @pytest.mark.parametrize("snr0", [3.0, 2.5])
    def test_a_line_below_the_s_n_gate_is_recorded_never_flagged(self, snr0):
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        assert rel[lab.index("81Br")] * snr0 < 3.0
        off, on = _br_case(snr0=snr0)
        r = _row(on, "81Br")
        assert r["iso_reagent_line_share"] == 1.0
        assert not bool(r["iso_reagent_line_left_out"]) and pd.isna(r["iso_reagent_line_peak_id"])
        assert _ion(on) == _ion(off)

    def test_just_above_the_gate_it_is_relieved(self):
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        snr0 = 3.0 / rel[lab.index("81Br")] * (1 + 1e-9)
        off, on = _br_case(snr0=snr0)
        assert bool(_row(on, "81Br")["iso_reagent_line_left_out"]) and _ion(on) > _ion(off)

    def test_a_merged_line_below_the_gate_is_recorded_never_flagged(self):
        off, on = _plus2_case("C10H16O5S", BR_ADD, snr0=2.5)
        r = _examined(on).iloc[0]
        assert r["iso_reagent_line_share"] > 0.9 and not bool(r["iso_reagent_line_left_out"])
        assert _ion(on) == _ion(off)

    def test_without_an_m0_s_n_the_library_s_abundance_rule_decides(self):
        from mascope_tools.composition.heuristic_filter import REL_DETECT_NO_SNR
        mz, rel, lab = _envelope(BRFREE, BR_ADD)
        i = lab.index("81Br")
        peaks = _spectrum(mz, rel, 200.0, drop={i}, extra=[(mz[i] + 0.6 * TOF_W(mz[i]), 1.5 * rel[i] * H0)])
        peaks = peaks.drop(columns=["signal_to_noise"])
        off = _score(peaks, BRFREE, BR_ADD, scoring=TOF_SC)
        on = _score(peaks, BRFREE, BR_ADD, scoring=TOF_SC, iso_absence_reagent_line=RL)
        assert rel[i] >= REL_DETECT_NO_SNR
        assert bool(_row(on, "81Br")["iso_reagent_line_left_out"]) and _ion(on) > _ion(off)
        # the gate itself, against the library's on a two-line envelope (the line absent)
        for pr in (0.05, 0.0999, 0.10, 0.32, 0.97):
            for s0 in (float("nan"), 0.0, 2.0, 3.0 / pr, 50.0):
                lib = score_pattern_v2(np.array([0.0, np.nan]), np.array([1.0, 0.0]),
                                       np.array([s0, np.nan]), np.array([1.0, pr]))
                charged = lib < 1.0
                assert LS.base_charges_absent(pr, s0, k_detect=3.0) is charged, (pr, s0)

    def test_a_quiet_or_dropped_share_is_never_charged(self):
        assert LS.base_charges_absent(0.0, 200.0) is False
        assert LS.base_charges_absent(float("nan"), 200.0) is False
        assert LS.base_charges_absent(0.0, float("nan")) is False


# ---------------------------------------------------------------------------------------------------------------
# the wiring: switches, records, the instrument class each acts on
# ---------------------------------------------------------------------------------------------------------------
class TestTheWiring:
    SID = "absence-wiring"

    def _table(self):
        return pd.DataFrame({"peak_id": ["a", "b"], "mz": [100.0, 200.0], "height": [1000.0, 500.0]})

    def test_the_default_config_is_off(self):
        from peaky.assignment import assign as A
        cfg = PassConfig()
        assert cfg.iso_absence_pdet is False and cfg.iso_absence_reagent_line is False
        cfg.instrument_class = "orbitrap"
        assert A._iso_absence_records(cfg, ORBI_MODEL) == (None, None, None, None)

    @pytest.mark.parametrize("cls", ["orbitrap", "tof", None])
    def test_each_switch_acts_on_its_class_only(self, cls):
        from peaky.assignment import assign as A
        cfg = PassConfig(iso_absence_pdet=True, iso_absence_reagent_line=True)
        cfg.instrument_class = cls
        model = TOF_MODEL if cls == "tof" else ORBI_MODEL
        ra, rb, sa, sb = A._iso_absence_records(cfg, model)
        assert (ra is not None) is (cls == "orbitrap")
        assert (rb is not None) is (cls == "tof")
        assert sa["applied"] is (cls == "orbitrap") and sb["applied"] is (cls == "tof")
        assert sa["S50"] == LS.PDET_S50 and sa["beta"] == LS.PDET_BETA and sa["share_source"] == "natural"
        assert sb["fwhm_rule"] == 1.0 and sb["width_source"] == "model" and sb["merged_share_min"] == 0.9
        if cls != "orbitrap":
            assert "not applied" in sa["note"]
        if cls != "tof":
            assert "not applied" in sb["note"]
        if cls == "tof":
            assert rb == {"resolution": TOF_MODEL.as_dict()}

    def test_without_a_width_model_the_reagent_line_reading_is_not_applied(self):
        from peaky.assignment import assign as A
        cfg = PassConfig(iso_absence_reagent_line=True)
        cfg.instrument_class = "tof"
        ra, rb, sa, sb = A._iso_absence_records(cfg, None)
        assert ra is None and rb is None and sa is None
        assert sb["applied"] is False and "width model" in sb["note"]

    def test_the_local_scorer_is_handed_the_sample_s_records(self, monkeypatch):
        from peaky.io import io_mascope as IO
        seen = {}

        def spy(peaks, formulas, mechanisms=None, **kw):
            seen.update(kw)
            return pd.DataFrame()
        IO.register_offline_sample(self.SID, self._table(), ["[M-H]-"], scoring="orbi")
        try:
            IO.set_iso_absence_pdet(self.SID, dict(PDET))
            IO.set_iso_absence_reagent_line(self.SID, dict(RL))
            monkeypatch.setattr(LS, "score_candidates_local", spy)
            IO._score_candidates_local(None, self.SID, ["C6H12O6"], [])
            assert seen["iso_absence_pdet"] == PDET and seen["iso_absence_reagent_line"] == RL
            restore = IO.sample_state_restorer(self.SID)
            IO.set_iso_absence_pdet(self.SID, None)
            IO.set_iso_absence_reagent_line(self.SID, None)
            IO._score_candidates_local(None, self.SID, ["C6H12O6"], [])
            assert seen["iso_absence_pdet"] is None and seen["iso_absence_reagent_line"] is None
            restore()
            assert IO.iso_absence_pdet_of(self.SID) == PDET
        finally:
            IO.unregister_offline_sample(self.SID)
        assert IO.iso_absence_pdet_of(self.SID) is None and IO.iso_absence_reagent_line_of(self.SID) is None

    @pytest.mark.parametrize("cmd", ["assign", "batch", "pool"])
    def test_the_switches_reach_the_run_config(self, cmd):
        from peaky import cli
        ap = cli.build_parser()
        base = {"assign": ["assign", "--sample-id", "s"], "batch": ["batch", "--batch", "b"],
                "pool": ["pool", "--batches", "b"]}[cmd]
        try:
            a = ap.parse_args(base + ["--iso-absence-pdet", "on", "--iso-absence-reagent-line", "on"])
        except SystemExit:
            pytest.skip(f"{cmd}: base arguments differ")
        assert a.iso_absence_pdet == "on" and a.iso_absence_reagent_line == "on"
        if cmd != "assign":
            c = cli._sidelobe_cfg(a)["cfg"]
            assert c.iso_absence_pdet is True and c.iso_absence_reagent_line is True
            off = ap.parse_args(base + ["--iso-absence-pdet", "off"])
            assert cli._sidelobe_cfg(off) == {}

    def test_server_scoring_warns_that_the_switches_are_ignored(self, monkeypatch):
        from peaky.assignment import assign as A
        msgs = []
        monkeypatch.setenv("PEAKY_LOCAL_SCORING", "0")
        cfg = PassConfig(iso_absence_pdet=True)
        cfg.instrument_class = "orbitrap"
        A._iso_absence_records(cfg, ORBI_MODEL, log=msgs.append)
        assert len(msgs) == 1 and "WARNING" in msgs[0]


# ---------------------------------------------------------------------------------------------------------------
# Both readings act on the base's final reading: the TOF floor decisions and the matched set are the base's
# ---------------------------------------------------------------------------------------------------------------
FLOOR_MODEL = Resolution.from_mascope([1.0e-5, 1.0e-3], "tof")
FLOOR_TOF = {"resolution": FLOOR_MODEL.as_dict(), "edge": 20.0, "m1": None}
FLOOR_SC = PatternScoring(sigma_ppm=3.0, mu_ppm=0.0, mz_tolerance_ppm=15.0)
FLOOR_NEUTRAL = "C10H16O5"
SCORE_COLS = {"compound_score", "ion_score", "ion_score_massfree", "iso_score", "compound_category", "ion_category",
              "iso_category"}
NEW_COLS = {"iso_pdet_weight", "iso_reagent_line_left_out", "iso_reagent_line_peak_id", "iso_reagent_line_share"}


def _floor_peaks(s0, k, snr_line, h0=1.0e5):
    """[M+Br]- of a Br-free neutral on a TOF: M0, 13C, 18O, 13C2, 13C+81Br at prediction (18O x k, over-tall
    within the ratio test), 81Br absent with a 1.5x unmatched peak 0.6 FWHM above it."""
    mz, rel, lab = _envelope(FLOOR_NEUTRAL, BR_ADD)
    rows = []
    for i, (m, r, lb) in enumerate(zip(mz, rel, lab)):
        if lb == "81Br":
            rows.append(("nb", m + 0.6 * float(FLOOR_MODEL.fwhm(m)), 1.5 * r * h0))
        elif lb in ("M0", "13C", "18O", "13C2", "13C+81Br"):
            rows.append((f"L{i}", m, h0 * r * (k if lb == "18O" else 1.0)))
    df = pd.DataFrame(rows, columns=["peak_id", "mz", "height"])
    df["signal_to_noise"] = df["height"] / h0 * s0 if snr_line == "prop" else float(s0)
    df["area"] = df["height"]
    return df


FLOOR_GRID = [(s0, k, sl) for s0 in (100, 200, 400, 800, 1500, 3000) for k in (1.05, 1.1, 1.2, 1.3, 1.38)
              for sl in ("prop", "flat")]


def _recorded_base(peaks, neutral, adduct, **kw):
    """The base scorer's rows and its score_pattern_v2 calls (arguments copied)."""
    import mascope_tools.composition.heuristic_filter as HF
    calls = []
    orig = HF.score_pattern_v2

    def rec(me, oi, snr, pr, **k):
        calls.append({"me": np.array(me, float, copy=True), "oi": np.array(oi, float, copy=True),
                      "snr": None if snr is None else np.array(snr, float, copy=True),
                      "pr": np.array(pr, float, copy=True), "kw": dict(k)})
        return orig(me, oi, snr, pr, **k)
    HF.score_pattern_v2 = rec
    try:
        rows = _score(peaks, neutral, adduct, **kw)
    finally:
        HF.score_pattern_v2 = orig
    return rows, calls


def _same_but_scores(base, on):
    keep = [c for c in base.columns if c not in SCORE_COLS]
    assert set(on.columns) - set(base.columns) <= NEW_COLS
    pd.testing.assert_frame_equal(on[keep].reset_index(drop=True), base[keep].reset_index(drop=True))


class TestTheBaseFinalReading:
    def test_the_floor_grid_flips_no_match(self):
        flips = 0
        relieved = 0
        for s0, k, sl in FLOOR_GRID:
            peaks = _floor_peaks(s0, k, sl)
            off = _score(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF)
            on = _score(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF,
                        iso_absence_reagent_line={"resolution": FLOOR_MODEL.as_dict()})
            flips += int((off["sample_peak_id"].isna() != on["sample_peak_id"].isna()).any())
            relieved += int(on["iso_reagent_line_left_out"].any())
            _same_but_scores(off, on)
        assert flips == 0
        assert relieved == len(FLOOR_GRID)       # the reading acts on every point of the grid

    @pytest.mark.parametrize("s0, k, sl", [FLOOR_GRID[j] for j in (0, 3, 9, 14, 25, 33, 47, 59)])
    def test_the_score_is_the_rule_on_the_base_final_terms(self, s0, k, sl):
        peaks = _floor_peaks(s0, k, sl)
        off, calls = _recorded_base(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF)
        on = _score(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF,
                    iso_absence_reagent_line={"resolution": FLOOR_MODEL.as_dict()})
        _same_but_scores(off, on)
        first, last = calls[0], calls[-1]          # the first fit call and the mass-free call (the final matching)
        i = list(off["iso_label"]).index("81Br")
        assert bool(on["iso_reagent_line_left_out"].iloc[i])
        pr = first["pr"].copy()
        pr[i] = 0.0
        want = score_pattern_v2(first["me"], last["oi"], first["snr"], pr, **first["kw"])
        want_mf = score_pattern_v2(last["me"], last["oi"], last["snr"], pr, **last["kw"])
        assert _ion(on) == want
        assert float(on["ion_score_massfree"].iloc[0]) == want_mf
        assert _ion(off) == score_pattern_v2(first["me"], last["oi"], first["snr"], first["pr"], **first["kw"])

    def test_the_detection_weight_leaves_the_floor_decisions_alone(self):
        # scorer level: (a) handed with the TOF minor-line record (a run never does); the matching is the base's
        # and the score the weighted fit on the base's final terms
        for s0, k, sl in [(s, k, sl) for s in (4, 5, 6, 7, 8, 12, 20, 40, 100, 400) for k in (1.05, 1.2, 1.3, 1.38)
                          for sl in ("prop", "flat")]:
            peaks = _floor_peaks(s0, k, sl)
            off, calls = _recorded_base(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF)
            on = _score(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF, iso_absence_pdet=PDET)
            _same_but_scores(off, on)
            first, last = calls[0], calls[-1]
            mz, rel, lab = _envelope(FLOOR_NEUTRAL, BR_ADD)
            nat = np.asarray(on["rel_abundance"], float)  # natural share = rel_abundance here (no band)
            s_0 = first["snr"][0]
            fac = np.asarray(LS.detection_probability(nat * s_0), float)
            want = LS.score_v2_absence_weighted(first["me"], last["oi"], first["snr"], first["pr"], fac,
                                                sigma_ppm=first["kw"]["sigma_ppm"], k_detect=first["kw"]["k_detect"])
            assert _ion(on) == pytest.approx(want, rel=0, abs=0)

    def test_without_relief_or_weight_the_score_is_the_base_s(self):
        peaks = _floor_peaks(100, 1.2, "prop")
        peaks = peaks[peaks["peak_id"] != "nb"]
        off = _score(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF)
        on = _score(peaks, FLOOR_NEUTRAL, BR_ADD, scoring=FLOOR_SC, tof_lines=FLOOR_TOF,
                    iso_absence_reagent_line={"resolution": FLOOR_MODEL.as_dict()})
        assert not on["iso_reagent_line_left_out"].any()
        pd.testing.assert_frame_equal(on[list(off.columns)], off)


# ---------------------------------------------------------------------------------------------------------------
# The merged-line share reads the natural shares as predicted (before the TOF bookkeeping and the merge)
# ---------------------------------------------------------------------------------------------------------------
class TestTheNaturalMemberShare:
    @pytest.mark.parametrize("neutral", ["C20H30O8", "C10H16O5S", "C10H16O5"])
    def test_the_share_is_the_isospec_ratio_with_the_minor_line_record_and_the_merge(self, neutral):
        rec = {"resolution": TOF_MODEL.as_dict(), "edge": 50.0, "m1": None}
        mz, rel, lab = _envelope(neutral, BR_ADD)
        off, on = _plus2_case(neutral, BR_ADD, tof_lines=rec)
        # the TOF bookkeeping moved the 13C line off its natural share (the bump is non-zero here)
        r13 = _row(on, "13C")
        assert abs(float(r13["rel_abundance"]) - rel[lab.index("13C")]) > 1e-6
        ex = _examined(on)
        assert len(ex) == 1
        mem = str(ex.iloc[0]["iso_merged_labels"]).split("|")
        want = rel[lab.index("81Br")] / sum(rel[lab.index(x)] for x in mem)
        assert ex.iloc[0]["iso_reagent_line_share"] == pytest.approx(want, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# The stats note names every reason a reading is not applied
# ---------------------------------------------------------------------------------------------------------------
class TestTheNotAppliedNote:
    def _rec(self, cls, model):
        from peaky.assignment import assign as A
        cfg = PassConfig(iso_absence_reagent_line=True)
        cfg.instrument_class = cls
        return A._iso_absence_records(cfg, model)[3]

    def test_not_a_tof_class_run(self):
        assert self._rec("orbitrap", ORBI_MODEL)["note"] == "not applied (acts on a TOF-class run only)"

    def test_no_width_model(self):
        sb = self._rec("tof", None)
        assert sb["note"] == "not applied (the run has no width model)"

    @pytest.mark.parametrize("cls", [None, "orbitrap"])
    def test_both_reasons(self, cls):
        sb = self._rec(cls, None)
        assert sb["note"] == "not applied (acts on a TOF-class run only; the run has no width model)"
        assert "not applied" in sb["note"] and "width model" in sb["note"]

    def test_applied_has_no_note(self):
        assert "note" not in self._rec("tof", TOF_MODEL)


# ---------------------------------------------------------------------------------------------------------------
# Per-file counts of the lines each reading touched
# ---------------------------------------------------------------------------------------------------------------
COUNT_NEUTRALS = ["C10H16O4", "C9H14O5", "C6H6O3", "C10H16O5", "C12H18O6", "C7H5BrO2", "C8H8O3S"]


def _count_table(kind, adduct, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for n in COUNT_NEUTRALS:
        mz, rel, lab = _envelope(n, adduct)
        h = 10 ** rng.uniform(4, 6)
        for i, (m, r) in enumerate(zip(mz, rel)):
            if kind == "tof" and lab[i] == "81Br":
                # the reagent line absent, a taller unmatched peak 0.6 FWHM above it
                rows.append((m + 0.6 * float(TOF_MODEL.fwhm(m)), h * r * 1.5))
                continue
            if i > 0 and rng.uniform() < 0.3:
                continue
            sh = rng.normal(0, 0.3e-6 if kind == "orbi" else 4e-6)
            rows.append((m * (1 + sh), h * r * rng.uniform(0.8, 1.2)))
            if i > 0 and rng.uniform() < 0.3:
                rows.append((m + 0.6 * (m / 9000.0 if kind == "tof" else m / 120000.0), h * r * 1.5))
    bg = rng.uniform(100, 400, 150)
    rows += [(float(x), float(10 ** rng.uniform(2.5, 4.5))) for x in bg]
    df = pd.DataFrame(rows, columns=["mz", "height"]).sort_values("mz").reset_index(drop=True)
    df["peak_id"] = [f"q{i}" for i in range(len(df))]
    df["area"] = df["height"] * 2.0
    df["signal_to_noise"] = df["height"] / (20.0 if kind == "orbi" else 5.0)
    return df


def _counted_run(monkeypatch, sid, kind, *, merge=False, table=None, a=True, b=True):
    """assign.run offline; returns (stats, the distinct lines the scorer's rows show over every call)."""
    from peaky.assignment import assign as A
    seen = {"applied": set(), "below_half": set(), "examined": set(), "relieved": set(), "calls": 0,
            "repeat": 0}
    orig = LS.score_candidates_local
    keyed = set()

    def spy(*args, **kw):
        out = orig(*args, **kw)
        seen["calls"] += 1
        for r in out.to_dict("records"):
            key = (str(r["ion_formula"]), str(r["mechanism_id"]), str(r["iso_label"]))
            touched = False
            p = r.get("iso_pdet_weight")
            if p is not None and np.isfinite(p):
                seen["applied"].add(key)
                touched = True
                if p < 0.5:
                    seen["below_half"].add(key)
            s = r.get("iso_reagent_line_share")
            if s is not None and np.isfinite(s):
                seen["examined"].add(key)
                touched = True
            if r.get("iso_reagent_line_left_out"):
                seen["relieved"].add(key)
            if touched:
                seen["repeat"] += int(key in keyed)
                keyed.add(key)
        return out
    monkeypatch.setattr(LS, "score_candidates_local", spy)
    add = "[M-H]-" if kind == "orbi" else "[M+Br]-"
    cfg = PassConfig(iso_merge=merge, iso_absence_pdet=a, iso_absence_reagent_line=b)
    kw = {"resolving_power": TOF_MODEL} if kind == "tof" else {}
    out = A.run(sid, context="ambient-air", cfg=cfg, peaks=table if table is not None else _count_table(kind, add),
                use_cache=False, scoring=kind, adducts=[add] + (["[M-H]-"] if add != "[M-H]-" else []),
                reagent_n_relabel=False, log=lambda *x: None, **kw)
    monkeypatch.setattr(LS, "score_candidates_local", orig)
    return out["stats"], seen


class TestThePerFileCounts:
    @pytest.mark.parametrize("kind, merge", [("orbi", False), ("tof", False), ("tof", True)])
    def test_the_counts_are_the_distinct_lines_over_every_scorer_call(self, monkeypatch, kind, merge):
        from peaky.io import io_mascope as IO
        sid = f"counts-{kind}-{merge}"
        try:
            st, seen = _counted_run(monkeypatch, sid, kind, merge=merge)
        finally:
            IO.unregister_offline_sample(sid)
        sa, sb = st["iso_absence_pdet"], st["iso_absence_reagent_line"]
        for d, keys in ((sa, ("n_applied", "n_below_half")), (sb, ("n_examined", "n_relieved"))):
            for k in keys:
                assert type(d[k]) is int
        assert sa["n_applied"] == len(seen["applied"]) and sa["n_below_half"] == len(seen["below_half"])
        assert sb["n_examined"] == len(seen["examined"]) and sb["n_relieved"] == len(seen["relieved"])
        assert seen["calls"] > 1
        if kind == "orbi":
            assert sa["applied"] and sa["n_applied"] > 0
            assert sb["n_examined"] == 0 and sb["n_relieved"] == 0           # not applied: 0
        else:
            assert sb["applied"] and sb["n_examined"] > 0 and sb["n_relieved"] > 0
            assert sa["n_applied"] == 0 and sa["n_below_half"] == 0         # not applied: 0
        assert seen["repeat"] > 0         # a line seen in more than one call is counted once

    def test_off_has_no_counts_and_the_stats_are_as_before(self, monkeypatch):
        from peaky.io import io_mascope as IO
        sid = "counts-off"
        try:
            st, _ = _counted_run(monkeypatch, sid, "tof", a=False, b=False)
        finally:
            IO.unregister_offline_sample(sid)
        assert "iso_absence_pdet" not in st and "iso_absence_reagent_line" not in st
        assert IO.iso_absence_counts_of(sid) == dict.fromkeys(IO.ISO_ABSENCE_COUNT_KEYS, 0)
        assert sid not in IO._ISO_ABSENCE_COUNTS

    def test_no_leak_across_samples_and_a_run_starts_from_zero(self, monkeypatch):
        from peaky.io import io_mascope as IO
        orig = IO.register_offline_sample
        stale = {k: {("X", "Y", f"z{j}") for j in range(7)} for k in IO.ISO_ABSENCE_COUNT_KEYS}

        def reg(sample_id, *a, **k):       # a sample whose store already holds counts (an earlier run online)
            orig(sample_id, *a, **k)
            IO._ISO_ABSENCE_COUNTS[str(sample_id)] = {kk: set(v) for kk, v in stale.items()}
        monkeypatch.setattr(IO, "register_offline_sample", reg)
        try:
            st1, seen1 = _counted_run(monkeypatch, "counts-s1", "tof")
            st2, seen2 = _counted_run(monkeypatch, "counts-s2", "orbi")
        finally:
            monkeypatch.setattr(IO, "register_offline_sample", orig)
            IO.unregister_offline_sample("counts-s1")
            IO.unregister_offline_sample("counts-s2")
        assert st1["iso_absence_reagent_line"]["n_examined"] == len(seen1["examined"])
        assert st1["iso_absence_reagent_line"]["n_relieved"] == len(seen1["relieved"])
        assert st2["iso_absence_pdet"]["n_applied"] == len(seen2["applied"])
        assert st2["iso_absence_reagent_line"]["n_examined"] == 0
        assert IO.iso_absence_counts_of("counts-s1") == dict.fromkeys(IO.ISO_ABSENCE_COUNT_KEYS, 0)

    def test_a_rescored_candidate_counts_once_and_samples_stay_apart(self):
        from peaky.io import io_mascope as IO
        off, on = _br_case()
        both = _score(_spectrum(*_envelope("C10H16O5", "[M-H]-")[:2], 50.0, drop={1}), "C10H16O5", "[M-H]-",
                      iso_absence_pdet=PDET)
        try:
            IO._note_iso_absence_counts("cnt-a", on)
            IO._note_iso_absence_counts("cnt-a", on)          # the same candidate scored again
            IO._note_iso_absence_counts("cnt-b", both)
            IO._note_iso_absence_counts("cnt-a", off)         # no reading columns: no-op
            a, b = IO.iso_absence_counts_of("cnt-a"), IO.iso_absence_counts_of("cnt-b")
            assert a == {"applied": 0, "below_half": 0, "examined": 1, "relieved": 1}
            assert b["examined"] == 0 and b["relieved"] == 0 and b["applied"] == int(
                np.isfinite(both["iso_pdet_weight"]).sum())
            restore = IO.sample_state_restorer("cnt-a")
            IO._note_iso_absence_counts("cnt-a", both)
            assert IO.iso_absence_counts_of("cnt-a")["applied"] == b["applied"]
            restore()
            assert IO.iso_absence_counts_of("cnt-a") == a
        finally:
            IO._ISO_ABSENCE_COUNTS.pop("cnt-a", None)
            IO._ISO_ABSENCE_COUNTS.pop("cnt-b", None)
        IO.register_offline_sample("cnt-c", pd.DataFrame({"peak_id": ["a"], "mz": [100.0], "height": [1.0]}))
        IO._note_iso_absence_counts("cnt-c", on)
        assert IO.iso_absence_counts_of("cnt-c")["relieved"] == 1
        IO.unregister_offline_sample("cnt-c")
        assert "cnt-c" not in IO._ISO_ABSENCE_COUNTS
