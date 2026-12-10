"""Predicted isotope lines one picked peak holds are scored as one line (local_scoring, "Unresolved fine structure").

The predictor lists an envelope's FINE structure: an 81Br and a 37Cl substitution are two lines 0.9 mDa apart,
which no analyser separates, so the spectrum holds one peak where the prediction holds two or three lines. Matched
line by line, each sub-line meets that one merged peak, reads far too tall for its own share and is charged as
absent: an ion whose whole pattern is in the spectrum scores near zero. With a merge record the scorer merges
those sub-lines before anything is matched, at the run's width model (an Orbitrap's widens as m^1.5, a TOF's as
a*m + b) or, without one, at a conservative Orbitrap default. The picker reports the apex of the summed profile
(lower than the sum, pulled toward the taller line), and the scorer predicts the merged line at that apex whether
the run reads height or area. For an area read that is the stated approximation: the measured area of a minor
member on the flank of a taller line (a 34S line 0.14 of a 37Cl line, about one FWHM away) reads at the apex
value; for a broad near-equal pair (18O | 13C2 at 0.75 FWHM) it lies between the apex and the sum (median about
1.2 x the apex against a sum of about 1.47 x). The hand-built spectra below set `area` = `height`, the apex value.

Every spectrum here is built by hand from the predictor's own envelope. The ion formulas are synthetic test
compositions, chosen for their isotope structure only.

Offline: mascope_tools is a hard dependency, and nothing here touches a network.
"""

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

from peaky.assignment.passes import PassConfig  # noqa: E402
from peaky.chem.resolution import Resolution  # noqa: E402
from peaky.io import local_scoring as LS  # noqa: E402

ADDUCT = "[M-H]-"
# two Br and two Cl: M+2 / M+4 / M+6 are two, three and two fine-structure lines each (81Br vs 37Cl, 0.9 mDa)
HAL_NEUTRAL, HAL_ION = "C6H4Br2Cl2", "C6H3Br2Cl2"
# one S and eight O: its M+2 is a 34S line and an 18O line 8.4 mDa apart -- resolved on an Orbitrap, not on a TOF
SO_NEUTRAL, SO_ION = "C3H6O8S", "C3H5O8S"

R200 = 120_000.0
#: an Orbitrap width model as the server's instrument function gives it: R(m) = a / sqrt(m), FWHM = m^1.5 / a
ORBI_MODEL = Resolution.from_mascope([R200 * 200.0 ** 0.5], "orbitrap")
#: a TOF width model (the rational form): FWHM = a * m + b
TOF_MODEL = Resolution.from_mascope([1.0e-4, 2.0e-3], "tof")
ORBI_SC = PatternScoring(sigma_ppm=0.58, mu_ppm=0.0, mz_tolerance_ppm=5.0)
TOF_SC = PatternScoring(sigma_ppm=3.04, mu_ppm=0.0, mz_tolerance_ppm=15.0)
SNR = 1000.0     # a bright ion: every predicted line above ~0.3 % of the M0 is one the noise says must be seen
TAU_LOW = PassConfig().tau_low


def _envelope(ion: str, charge: int = -1):
    mz, it, lab = anchor_on_monoisotopic(*predict_isotopes(ion, charge))
    return np.asarray(mz, float), np.asarray(it, float), list(lab)


def _brute_apex(mz, it, fwhm_th: float) -> tuple[float, float]:
    """(m/z, height) of the summed Gaussian profile's maximum, found on a fine grid (independent of the scorer)."""
    sig = fwhm_th / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    x = np.linspace(float(np.min(mz)) - fwhm_th, float(np.max(mz)) + fwhm_th, 200_001)
    prof = (np.asarray(it)[None, :] * np.exp(-0.5 * ((x[:, None] - np.asarray(mz)[None, :]) / sig) ** 2)).sum(1)
    k = int(np.argmax(prof))
    return float(x[k]), float(prof[k])


def _merged_spectrum(ion: str, charge: int = -1, *, only_m0: bool = False, fwhm=None) -> pd.DataFrame:
    """The peak list an unresolving analyser shows for `ion`: one peak per nominal mass offset, every peak at S/N
    SNR. Without `fwhm`: the summed share of the lines there (the M0 at 1e6), at their abundance-weighted m/z. With
    `fwhm` (mz -> FWHM in Th): the apex of the lines' summed Gaussian profile at that width -- what a
    local-maximum picker reads -- and the peak sits at that apex. `area` is set to the height: the scorer's stated
    approximation for an area read (measured: at the apex for a minor member on a taller line's flank, between
    the apex and the sum for a broad near-equal pair). `only_m0`: the M0 peak alone."""
    mz, it, _ = _envelope(ion, charge)
    nom = np.rint((mz - mz[0]) * abs(charge)).astype(int)
    rows = []
    for k in sorted(set(nom.tolist())):
        sel = nom == k
        cen, area = float(np.dot(mz[sel], it[sel]) / it[sel].sum()), float(it[sel].sum())
        pos, h = (cen, area) if fwhm is None or sel.sum() == 1 else _brute_apex(mz[sel], it[sel], fwhm(cen))
        rows.append((f"n{k}", pos, h))
        if only_m0:
            break
    out = pd.DataFrame(rows, columns=["peak_id", "mz", "height"])
    out["height"] *= 1e6 / float(out["height"].iloc[0])
    out["area"] = out["height"]
    return out.assign(signal_to_noise=SNR).sort_values("mz").reset_index(drop=True)


def _line_spectrum(ion: str, charge: int = -1) -> pd.DataFrame:
    """One peak per predicted line (an analyser that resolves every line the prediction lists)."""
    mz, it, _ = _envelope(ion, charge)
    out = pd.DataFrame({"peak_id": [f"p{i}" for i in range(mz.size)], "mz": mz, "height": it / it[0] * 1e6})
    return out.assign(signal_to_noise=SNR).sort_values("mz").reset_index(drop=True)


def _ion_score(flat: pd.DataFrame) -> float:
    return 0.0 if flat.empty else float(flat["ion_score"].iloc[0])


def _record(resolution):
    """The merge record assign.run registers (`_iso_merge_record`): the width model's as_dict, or None."""
    return {"resolution": resolution.as_dict() if hasattr(resolution, "as_dict") else resolution}


@pytest.fixture
def prefix_score():
    """The scorer before the merge: no merge record (the default), every predicted line matched on its own."""
    def score(peaks, neutral, scoring=ORBI_SC):
        return _ion_score(LS.score_candidates_local(peaks, [neutral], [ADDUCT], scoring=scoring))
    return score


@pytest.fixture
def merged_score():
    """The scorer with the run's merge record at `resolution` (a width model, or None: the default width), reading
    the `col` column (height, or area)."""
    def score(peaks, neutral, scoring=ORBI_SC, resolution=ORBI_MODEL, col="height"):
        return _ion_score(LS.score_candidates_local(peaks, [neutral], [ADDUCT], scoring=scoring,
                                                    intensity_col=col, iso_merge=_record(resolution)))
    return score


ORBI_W = LS.line_fwhm(ORBI_MODEL)[0]
TOF_W = LS.line_fwhm(TOF_MODEL)[0]
DEFAULT_W = LS.line_fwhm(None)[0]


class TestTheWidth:
    """The merge reads the width the picker and the matcher read: the run's width model, else a narrow default."""

    def test_an_orbitrap_model_widens_as_m_to_the_one_and_a_half(self):
        f, src = LS.line_fwhm(ORBI_MODEL)
        assert src == LS.MERGE_WIDTH_MODEL
        assert f(200.0) == pytest.approx(200.0 / R200, rel=1e-9)
        assert f(800.0) / f(200.0) == pytest.approx(4.0 ** 1.5, rel=1e-9)
        # the run's recorded model (its as_dict) reads the same width
        g, src2 = LS.line_fwhm(ORBI_MODEL.as_dict())
        assert src2 == LS.MERGE_WIDTH_MODEL and g(450.0) == pytest.approx(f(450.0), rel=1e-12)

    def test_a_tof_model_widens_as_its_rational_form_and_reads_from_the_minor_line_record(self):
        assert TOF_MODEL.is_tof
        f, src = LS.line_fwhm(TOF_MODEL)
        assert src == LS.MERGE_WIDTH_MODEL and f(300.0) == pytest.approx(1.0e-4 * 300.0 + 2.0e-3, rel=1e-9)
        # a TOF-class run's minor-line record carries the same model (assign._tof_lines_record)
        tof_lines = {"resolution": TOF_MODEL.as_dict(), "edge": 1.0, "m1": None}
        g, _ = LS.line_fwhm(tof_lines["resolution"])
        assert g(300.0) == pytest.approx(f(300.0), rel=1e-12)
        # a declared resolving power is the constant-R model
        h, src3 = LS.line_fwhm(10_000)
        assert src3 == LS.MERGE_WIDTH_MODEL and h(300.0) == pytest.approx(0.03, rel=1e-9)

    def test_without_a_model_the_default_is_a_narrow_orbitrap(self):
        f, src = LS.line_fwhm(None)
        assert src == LS.MERGE_WIDTH_DEFAULT
        assert f(200.0) == pytest.approx(200.0 / LS.MERGE_FALLBACK_R200, rel=1e-9)
        assert f(800.0) / f(200.0) == pytest.approx(4.0 ** 1.5, rel=1e-9)
        # narrower than the model fixture: the default merges less, never more
        assert f(300.0) < LS.line_fwhm(ORBI_MODEL)[0](300.0)
        for bad in ({"coef": None}, {}, "not a width", True):
            assert LS.line_fwhm(bad)[1] == LS.MERGE_WIDTH_DEFAULT

    def test_a_model_with_no_usable_width_at_a_mass_falls_back_there(self):
        broken = Resolution(coef=1.0e-4, exponent=1.0, offset=-1.0)     # FWHM <= 0 below m/z 10 000
        f, src = LS.line_fwhm(broken)
        assert src == LS.MERGE_WIDTH_MODEL
        assert f(300.0) == pytest.approx(LS.line_fwhm(None)[0](300.0), rel=1e-12)


class TestTheGroups:
    """Which predicted lines one picked peak holds."""

    ORBI = staticmethod(LS.line_fwhm(ORBI_MODEL)[0])
    TOF = staticmethod(LS.line_fwhm(TOF_MODEL)[0])

    def test_a_sub_mda_pair_is_one_peak(self):
        g = LS.unresolved_groups([298.0, 300.0, 300.0009], [1.0, 0.5, 0.5], -1, self.ORBI)
        assert g == [[0], [1, 2]]

    def test_a_resolvable_pair_stays_split(self):
        # 10 mDa at m/z 300 is ~6.5 HWHM of this Orbitrap: two peaks
        g = LS.unresolved_groups([298.0, 300.0, 300.010], [1.0, 0.5, 0.5], -1, self.ORBI)
        assert g == [[0], [1], [2]]

    def test_the_same_pair_is_one_peak_on_a_tof(self):
        g = LS.unresolved_groups([298.0, 300.0, 300.010], [1.0, 0.5, 0.5], -1, self.TOF)
        assert g == [[0], [1, 2]]

    def test_lines_of_different_nominal_mass_never_merge(self):
        g = LS.unresolved_groups([298.0, 299.0, 300.0], [1.0, 0.5, 0.5], -1, lambda m: 5.0)
        assert g == [[0], [1], [2]]

    def test_a_line_on_the_anchor_s_own_mass_is_folded_into_it(self):
        mz, rel, lab = [300.0, 302.0, 300.0005], [1.0, 0.3, 0.01], ["M0", "81Br", "x"]
        g = LS.unresolved_groups(mz, rel, -1, self.ORBI)
        assert g == [[0, 2], [1]]
        out_mz, out_rel, out_lab, (out_nat,), members = LS.merge_lines(g, mz, rel, lab, rel)
        # the anchor keeps its own m/z and label; the envelope is renormalised to its new share
        assert out_mz[0] == 300.0 and out_lab == ["M0", "81Br"]
        assert out_rel == pytest.approx([1.0, 0.3 / 1.01]) and out_nat == pytest.approx(out_rel)
        assert members == [["M0", "x"], ["81Br"]]

    def test_a_merged_line_sits_at_the_weighted_centroid_with_the_summed_share(self):
        mz, rel, lab = [298.0, 300.0, 300.0009], [1.0, 0.75, 0.25], ["M0", "81Br", "37Cl"]
        g = LS.unresolved_groups(mz, rel, -1, self.ORBI)
        out_mz, out_rel, out_lab, extras, members = LS.merge_lines(g, mz, rel, lab)
        assert extras == ()
        assert out_mz[1] == pytest.approx(300.0 + 0.0009 * 0.25, abs=1e-9)
        assert out_rel == pytest.approx([1.0, 1.0]) and out_lab == ["M0", "81Br"]
        assert members == [["M0"], ["81Br", "37Cl"]]

    def test_an_apex_read_sits_at_the_summed_profile_s_maximum(self):
        # an equal pair just inside the bimodality threshold: the summed profile is flat-topped, its apex well
        # below the summed height, at the midpoint
        from peaky.chem.resolution import d_crit_hwhm
        w = float(self.ORBI(300.0))
        sep = 0.9 * d_crit_hwhm(1.0) * 0.5 * w
        mz, rel = [298.0, 300.0, 300.0 + sep], [1.0, 0.5, 0.5]
        g = LS.unresolved_groups(mz, rel, -1, self.ORBI)
        assert g == [[0], [1, 2]]
        pos, h = _brute_apex(mz[1:], rel[1:], float(self.ORBI(300.0 + sep / 2)))
        x, hx = LS.summed_apex(mz[1:], rel[1:], float(self.ORBI(300.0 + sep / 2)))
        assert x == pytest.approx(pos, abs=1e-6) and hx == pytest.approx(h, rel=1e-5)
        assert x == pytest.approx(300.0 + sep / 2, abs=1e-7) and hx < 0.75 * 1.0
        out_mz, out_rel, _, (out_nat,), _ = LS.merge_lines(g, mz, rel, ["M0", "a", "b"], rel, fwhm=self.ORBI)
        assert out_mz[1] == pytest.approx(x, abs=1e-9) and out_rel[1] == pytest.approx(hx, rel=1e-9)
        assert out_nat == pytest.approx(out_rel)                          # the extra share scaled the same way
        # without a width: the summed share at the centroid (the scorer no longer takes this path for either read)
        sum_mz, sum_rel, _, _, _ = LS.merge_lines(g, mz, rel, ["M0", "a", "b"])
        assert sum_rel[1] == pytest.approx(1.0) and sum_mz[1] == pytest.approx(300.0 + sep / 2)

    def test_an_apex_read_is_pulled_toward_the_taller_line(self):
        mz, rel = [298.0, 300.0, 300.0009], [1.0, 0.75, 0.25]
        w = lambda m: 0.002                                                # noqa: E731 -- a narrow fixed width
        g = LS.unresolved_groups(mz, rel, -1, w)
        assert g == [[0], [1, 2]]
        out_mz, out_rel, out_lab, _, _ = LS.merge_lines(g, mz, rel, ["M0", "81Br", "37Cl"], fwhm=w)
        cen = 300.0 + 0.0009 * 0.25
        pos, h = _brute_apex(mz[1:], rel[1:], 0.002)
        assert 300.0 < out_mz[1] < cen and out_mz[1] == pytest.approx(pos, abs=1e-7)
        assert out_rel[1] == pytest.approx(h, rel=1e-5) and out_rel[1] < 1.0
        assert out_lab == ["M0", "81Br"] and out_rel[0] == 1.0

    def test_nothing_merges_the_group_count_is_the_line_count(self):
        mz, it, _ = _envelope(SO_ION)
        assert len(LS.unresolved_groups(mz, it / it[0], -1, self.ORBI)) == mz.size


class TestTheScore:
    """The pattern an unresolving analyser shows is read against the prediction it shows."""

    def test_the_fixture_ion_has_unresolved_fine_structure(self):
        mz, _, lab = _envelope(HAL_ION)
        nom = np.rint(mz - mz[0]).astype(int)
        per = {k: int((nom == k).sum()) for k in (2, 4, 6)}
        assert per == {2: 2, 4: 3, 6: 2}

    def test_a_merged_pattern_scores_low_before_the_merge(self, prefix_score):
        peaks = _merged_spectrum(HAL_ION)
        assert prefix_score(peaks, HAL_NEUTRAL) < LS.POSSIBLE_THRESHOLD

    def test_a_merged_pattern_scores_high_after_the_merge(self, merged_score):
        peaks = _merged_spectrum(HAL_ION, fwhm=ORBI_W)
        assert merged_score(peaks, HAL_NEUTRAL) >= TAU_LOW

    def test_a_run_read_by_area_scores_the_apex_share(self, merged_score):
        peaks = _merged_spectrum(HAL_ION, fwhm=ORBI_W)
        assert merged_score(peaks, HAL_NEUTRAL, col="area") >= TAU_LOW
        # the default width, on the spectrum an analyser at that width shows
        peaks = _merged_spectrum(HAL_ION, fwhm=DEFAULT_W)
        assert merged_score(peaks, HAL_NEUTRAL, resolution=None, col="area") >= TAU_LOW

    def test_the_conservative_default_width_still_merges_a_sub_mda_pair(self, merged_score):
        peaks = _merged_spectrum(HAL_ION, fwhm=DEFAULT_W)
        assert merged_score(peaks, HAL_NEUTRAL, resolution=None) >= TAU_LOW

    def test_a_read_is_scored_against_the_apex_not_the_sum(self, merged_score, monkeypatch):
        # at the narrow default width the 81Br / 37Cl pairs at m/z ~305 sit near the threshold: the picker's apex
        # reads well below the summed share. Predicted as the apex the pattern scores high by height and by area
        # alike; predicted as the sum at the weighted centroid (merge_lines without a width) it does not
        peaks = _merged_spectrum(HAL_ION, fwhm=DEFAULT_W)
        apex = merged_score(peaks, HAL_NEUTRAL, resolution=None)
        apex_area = merged_score(peaks, HAL_NEUTRAL, resolution=None, col="area")
        orig = LS.merge_lines
        monkeypatch.setattr(LS, "merge_lines", lambda *a, fwhm=None, **k: orig(*a, **k))
        summed = merged_score(peaks, HAL_NEUTRAL, resolution=None, col="area")
        assert apex >= TAU_LOW and apex_area >= TAU_LOW and summed < TAU_LOW and apex_area > summed

    def test_a_tof_width_merges_them_too(self, merged_score):
        peaks = _merged_spectrum(HAL_ION, fwhm=TOF_W)
        assert merged_score(peaks, HAL_NEUTRAL, scoring=TOF_SC, resolution=TOF_MODEL) >= TAU_LOW

    def test_a_merge_buys_nothing_the_spectrum_does_not_show(self, merged_score, prefix_score):
        # the M0 alone: every merged heavy line is absent where the noise says it must be seen
        peaks = _merged_spectrum(HAL_ION, only_m0=True)
        assert merged_score(peaks, HAL_NEUTRAL) < TAU_LOW
        assert prefix_score(peaks, HAL_NEUTRAL) < TAU_LOW

    def test_the_merged_rows_name_their_members(self):
        peaks = _merged_spectrum(HAL_ION, fwhm=ORBI_W)
        flat = LS.score_candidates_local(peaks, [HAL_NEUTRAL], [ADDUCT], scoring=ORBI_SC,
                                         iso_merge=_record(ORBI_MODEL))
        mz, _, lab = _envelope(HAL_ION)
        nom = np.rint(mz - mz[0]).astype(int)
        assert len(flat) == len(set(nom.tolist()))                     # one row per nominal mass
        m4 = flat[np.rint(flat["theo_mz"] - mz[0]).astype(int) == 4].iloc[0]
        assert set(m4["iso_merged_labels"].split("|")) == {lab[i] for i in np.flatnonzero(nom == 4)}
        assert flat.loc[flat["is_base"], "iso_merged_labels"].isna().all()
        # every merged line matched its one peak
        assert flat["sample_peak_id"].notna().all()

    def test_without_a_record_the_rows_are_as_before(self):
        peaks = _merged_spectrum(HAL_ION)
        flat = LS.score_candidates_local(peaks, [HAL_NEUTRAL], [ADDUCT], scoring=ORBI_SC)
        assert "iso_merged_labels" not in flat.columns
        assert len(flat) == _envelope(HAL_ION)[0].size


class TestResolvedLines:
    """Lines the analyser resolves are scored exactly as before."""

    def test_a_resolved_pair_scores_and_reads_as_without_the_merge(self):
        peaks = _line_spectrum(SO_ION)
        off = LS.score_candidates_local(peaks, [SO_NEUTRAL], [ADDUCT], scoring=ORBI_SC)
        on = LS.score_candidates_local(peaks, [SO_NEUTRAL], [ADDUCT], scoring=ORBI_SC,
                                       iso_merge=_record(ORBI_MODEL))
        assert on["iso_merged_labels"].isna().all()
        pd.testing.assert_frame_equal(on[off.columns], off)

    def test_the_same_pair_is_one_line_at_a_tof_width(self):
        peaks = _line_spectrum(SO_ION)
        mz, _, lab = _envelope(SO_ION)
        nom = np.rint(mz - mz[0]).astype(int)
        m2 = {lab[i] for i in np.flatnonzero(nom == 2)}
        assert len(m2) == 2                                            # the 34S and the 18O line
        on = LS.score_candidates_local(peaks, [SO_NEUTRAL], [ADDUCT], scoring=TOF_SC,
                                       iso_merge=_record(TOF_MODEL))
        assert len(on) == mz.size - 1
        merged = on["iso_merged_labels"].dropna()
        assert len(merged) == 1 and set(merged.iloc[0].split("|")) == m2


class TestTheWiring:
    """The run's switch reaches the scorer of every sample it scores."""

    SID = "merge-wiring"

    def _table(self):
        return pd.DataFrame({"peak_id": ["a", "b"], "mz": [100.0, 200.0], "height": [1000.0, 500.0]})

    def test_the_default_config_does_not_merge(self):
        from peaky.assignment import assign as A
        assert PassConfig().iso_merge is False
        assert A._iso_merge_record(PassConfig(), ORBI_MODEL) is None

    def test_the_record_carries_the_run_s_width_model_or_the_default(self):
        from peaky.assignment import assign as A
        cfg = PassConfig(iso_merge=True)
        assert A._iso_merge_record(cfg, ORBI_MODEL) == {"resolution": ORBI_MODEL.as_dict(), "width_source": "model"}
        assert A._iso_merge_record(cfg, None) == {"resolution": None, "width_source": "default"}

    def test_the_local_scorer_is_handed_the_sample_s_record(self, monkeypatch):
        from peaky.io import io_mascope as IO
        seen = {}

        def spy(peaks, formulas, mechanisms=None, **kw):
            seen.update(kw)
            return pd.DataFrame()
        IO.register_offline_sample(self.SID, self._table(), ["[M-H]-"], scoring="orbi")
        try:
            rec = {"resolution": ORBI_MODEL.as_dict(), "width_source": "model"}
            IO.set_iso_merge(self.SID, rec)
            monkeypatch.setattr(LS, "score_candidates_local", spy)
            IO._score_candidates_local(None, self.SID, ["C6H12O6"], [])
            assert seen["iso_merge"] == rec
            IO.set_iso_merge(self.SID, None)
            IO._score_candidates_local(None, self.SID, ["C6H12O6"], [])
            assert seen["iso_merge"] is None
        finally:
            IO.unregister_offline_sample(self.SID)
        assert IO.iso_merge_of(self.SID) is None

    def test_a_re_registration_forgets_it_and_the_restorer_keeps_it(self):
        from peaky.io import io_mascope as IO
        rec = {"resolution": None, "width_source": "default"}
        IO.register_offline_sample(self.SID, self._table())
        try:
            IO.set_iso_merge(self.SID, rec)
            restore = IO.sample_state_restorer(self.SID)
            IO.set_iso_merge(self.SID, {"resolution": TOF_MODEL.as_dict(), "width_source": "model"})
            restore()
            assert IO.iso_merge_of(self.SID) == rec
            IO.register_offline_sample(self.SID, self._table())
            assert IO.iso_merge_of(self.SID) is None
        finally:
            IO.unregister_offline_sample(self.SID)

    @pytest.mark.parametrize("on", [True, False])
    def test_assign_run_registers_the_record_for_its_sample(self, monkeypatch, on):
        # assign.run must hand the sample's record to io_mascope.set_iso_merge (a record when the switch is on, None
        # -- a clear -- when off), built with the run's own log; the spy stops the run there
        from peaky.assignment import assign as A
        from peaky.io import io_mascope as IO

        class _Stop(Exception):
            pass
        calls, logs = [], []
        real_rec = A._iso_merge_record

        def rec_spy(cfg, width_model, log=None):
            logs.append(log)
            return real_rec(cfg, width_model, log)

        def set_spy(sample_id, rec):
            calls.append((sample_id, rec))
            raise _Stop
        monkeypatch.setattr(A, "_iso_merge_record", rec_spy)
        monkeypatch.setattr(IO, "set_iso_merge", set_spy)
        run_log = lambda *a: None                                         # noqa: E731
        table = self._table().assign(signal_to_noise=100.0)
        try:
            with pytest.raises(_Stop):
                A.run(self.SID, context="ambient-air", cfg=PassConfig(iso_merge=on), peaks=table, use_cache=False,
                      scoring="orbi", adducts=[ADDUCT], reagent_n_relabel=False, log=run_log)
        finally:
            IO.unregister_offline_sample(self.SID)
        assert len(calls) == 1, "assign.run never registered the merge record (io_mascope.set_iso_merge)"
        sid, rec = calls[0]
        assert sid == self.SID
        assert (rec is not None) is on
        if on:
            assert rec["width_source"] in ("model", "default")
        assert logs == [run_log]

    def test_server_scoring_warns_that_the_merge_is_ignored(self, monkeypatch):
        from peaky.assignment import assign as A
        msgs = []
        monkeypatch.setenv("PEAKY_LOCAL_SCORING", "0")
        rec = A._iso_merge_record(PassConfig(iso_merge=True), ORBI_MODEL, log=msgs.append)
        assert rec is not None                                  # the record is still kept for the run's provenance
        assert len(msgs) == 1 and "WARNING" in msgs[0] and "PEAKY_LOCAL_SCORING=0" in msgs[0]
        # off, nothing to warn about
        msgs.clear()
        assert A._iso_merge_record(PassConfig(), ORBI_MODEL, log=msgs.append) is None and msgs == []
        # local scoring (the default): no warning
        monkeypatch.delenv("PEAKY_LOCAL_SCORING")
        A._iso_merge_record(PassConfig(iso_merge=True), ORBI_MODEL, log=msgs.append)
        assert msgs == []

    def test_the_switch_reaches_the_run_config(self):
        from peaky import cli
        ap = cli.build_parser()
        a = ap.parse_args(["batch", "--batch", "b", "--iso-merge"])
        assert cli._sidelobe_cfg(a)["cfg"].iso_merge is True
        assert cli._sidelobe_cfg(ap.parse_args(["batch", "--batch", "b"])) == {}


# a generic Orbitrap width model: the ideal FWHM = c * m^1.5, scaled to R 180 000 at m/z 200 -- FWHM ~1.1 mDa at
# m/z 200, ~3.6 mDa at m/z 440 (synthetic round numbers, not a fit to any run)
GENERIC_R200 = 180_000.0
GENERIC_ORBI = Resolution(coef=(200.0 / GENERIC_R200) / 200.0 ** 1.5, exponent=1.5, source="declared")
# a heavier two-Br two-Cl ion (no O, N or S: its M+2 / M+4 / M+6 fine structure is Br / Cl / 13C only)
HEAVY_NEUTRAL, HEAVY_ION = "C17H14Br2Cl2", "C17H13Br2Cl2"


class TestAGenericOrbitrapWidth:
    """The real 81Br / 37Cl sub-line separation (0.90 mDa) at a generic Orbitrap width: one peak; a pair several
    mDa apart at the same mass: two."""

    W = staticmethod(LS.line_fwhm(GENERIC_ORBI)[0])

    def test_the_model_reads_r_180k_at_m_200_and_widens_as_m_to_the_one_and_a_half(self):
        f, src = LS.line_fwhm(GENERIC_ORBI)
        assert src == LS.MERGE_WIDTH_MODEL
        assert 200.0 / f(200.0) == pytest.approx(GENERIC_R200, rel=1e-9)
        assert f(440.0) == pytest.approx((200.0 / GENERIC_R200) * 2.2 ** 1.5, rel=1e-9)     # ~3.6 mDa
        assert f(800.0) / f(200.0) == pytest.approx(4.0 ** 1.5, rel=1e-9)

    def test_a_resolvable_pair_at_the_same_mass_stays_split(self):
        # a 34S / 18O-like pair (8.4 mDa) at m/z 440 is several HWHM apart at this width: two peaks
        g = LS.unresolved_groups([438.0, 440.0, 440.0084], [1.0, 0.5, 0.5], -1, self.W)
        assert g == [[0], [1], [2]]

    def test_the_br_cl_sub_lines_sit_0_9_mda_apart_and_are_one_group(self):
        mz, it, lab = _envelope(HEAVY_ION)
        assert 430.0 < mz[0] < 450.0
        nom = np.rint(mz - mz[0]).astype(int)
        g = LS.unresolved_groups(mz, it / it[0], -1, self.W)
        where = {i: k for k, grp in enumerate(g) for i in grp}
        # the closest same-nominal pair of the M+2 is the 81Br / 37Cl substitution pair, 0.90 mDa apart
        m2 = np.sort(mz[nom == 2])
        assert np.min(np.diff(m2)) == pytest.approx(0.90e-3, abs=0.02e-3)
        # every same-nominal pair closer than 2 mDa (the Br / Cl sub-lines, ~0.5 HWHM here) is one peak
        pairs = 0
        for a in range(mz.size):
            for b in range(a + 1, mz.size):
                if nom[a] == nom[b] and abs(mz[a] - mz[b]) < 2.0e-3:
                    assert where[a] == where[b]
                    pairs += 1
        assert pairs >= 4                                       # M+2: 1, M+4: 2, M+6: 1 sub-line pairs at least
        assert len(g) < mz.size

    def test_the_pattern_scores_high_merged_and_low_line_by_line(self, merged_score, prefix_score):
        peaks = _merged_spectrum(HEAVY_ION, fwhm=self.W)
        assert merged_score(peaks, HEAVY_NEUTRAL, resolution=GENERIC_ORBI) >= TAU_LOW
        assert merged_score(peaks, HEAVY_NEUTRAL, resolution=GENERIC_ORBI.as_dict()) >= TAU_LOW
        assert prefix_score(peaks, HEAVY_NEUTRAL) < LS.POSSIBLE_THRESHOLD


class TestTheMergeThreshold:
    """Two lines are one peak below d_crit_hwhm(their ratio) x HWHM and two above it: the threshold is in HWHM
    (half the FWHM), for the abundance ratio of the pair."""

    @pytest.mark.parametrize("ratio", [1.0, 0.5, 0.1])
    @pytest.mark.parametrize("f, one_peak", [(0.97, True), (1.03, False)])
    def test_a_pair_at_the_threshold_at_a_fixed_width(self, ratio, f, one_peak):
        from peaky.chem.resolution import d_crit_hwhm
        fw = 0.004
        sep = f * d_crit_hwhm(ratio) * 0.5 * fw
        g = LS.unresolved_groups([298.0, 300.0, 300.0 + sep], [1.0, 0.5, 0.5 * ratio], -1, lambda m: fw)
        assert (g == [[0], [1, 2]]) is one_peak
        assert (g == [[0], [1], [2]]) is (not one_peak)

    @pytest.mark.parametrize("f, one_peak", [(0.97, True), (1.03, False)])
    def test_a_pair_at_the_threshold_at_the_generic_orbitrap_width(self, f, one_peak):
        from peaky.chem.resolution import d_crit_hwhm
        w = LS.line_fwhm(GENERIC_ORBI)[0]
        ratio = 0.3
        sep = f * d_crit_hwhm(ratio) * 0.5 * w(440.0)          # the width moves < 1e-5 across the pair
        g = LS.unresolved_groups([438.0, 440.0, 440.0 + sep], [1.0, 1.0, ratio], -1, w)
        assert (g == [[0], [1, 2]]) is one_peak


# ---- a minor line on the flank of a heavy line, and the label readers ------------------------------------------
# one Cl and one S (synthetic composition): its M+2 is a 37Cl line with a 34S line 1.25 mDa below it at 1/7 of its
# height. At m/z ~212 on an Orbitrap at R ~170 000 (m/z 200) that is about one FWHM: no minimum between them, so the
# picker reports ONE peak, at the apex -- next to the 37Cl line, not at the abundance-weighted centroid 0.7 ppm lower
# -- and for this minor member on the flank the measured area reads at that apex value, not the summed share.
CLS_NEUTRAL, CLS_ADDUCT, CLS_ION = "C6H10ClNO3S", "[M+H]+", "C6H11ClNO3S"
FLANK_ORBI = Resolution(coef=(200.0 / 170_000.0) / 200.0 ** 1.5, exponent=1.5, source="declared")
# one Br and one Cl (synthetic composition): its M+2 is an 81Br line with a 37Cl line 0.90 mDa above it at 1/3
BRCL_NEUTRAL, BRCL_ADDUCT, BRCL_ION = "C3H4BrClO2", "[M-H]-", "C3H3BrClO2"
FLANK_SNR = 50.0     # a moderate ion: a 34S line at 4.5 % of the M0 is under the detection floor


def _picker_spectrum(ion: str, charge: int, fwhm, snr: float = FLANK_SNR) -> pd.DataFrame:
    """The peak list a local-maximum picker reads at width `fwhm` (mz -> FWHM in Th): one peak per group of lines
    with no minimum between them (`unresolved_groups`), at the apex of their summed profile found on a grid
    (`_brute_apex`, independent of the scorer), height = that apex, area set to the height (the measured area for
    a minor flank member; the stated approximation otherwise); peaks under S/N 3 are not picked."""
    mz, it, _ = _envelope(ion, charge)
    groups = LS.unresolved_groups(mz, it / it[0], charge, fwhm)
    rows = []
    for k, g in enumerate(groups):
        g = np.asarray(g)
        if g.size == 1:
            pos, h = float(mz[g[0]]), float(it[g[0]])
        else:
            cen = float(np.dot(mz[g], it[g]) / it[g].sum())
            pos, h = _brute_apex(mz[g], it[g], float(fwhm(cen)))
        rows.append((f"g{k}", pos, h))
    out = pd.DataFrame(rows, columns=["peak_id", "mz", "height"])
    out["height"] *= 1e6 / float(out["height"].iloc[0])
    out["area"] = out["height"]
    out["signal_to_noise"] = snr * out["height"] / 1e6
    out = out[out["signal_to_noise"] >= 3.0]
    return out.sort_values("mz").reset_index(drop=True)


def _flat(peaks, neutral, adduct, *, col="height", resolution=None, merge=True):
    return LS.score_candidates_local(peaks, [neutral], [adduct], scoring=ORBI_SC, intensity_col=col,
                                     iso_merge=_record(resolution) if merge else None)


def _tier_side(score: float) -> tuple:
    """Which side of every score edge a tier rule reads the ion score at: the engine's Possible band, the Suspect
    band edge (PassConfig.tau_suspect), tau_low and tau_high."""
    cfg = PassConfig()
    return tuple(score >= e for e in (LS.POSSIBLE_THRESHOLD, cfg.tau_suspect, cfg.tau_low, cfg.tau_high))


class TestAMinorLineOnTheFlank:
    """A merged line is predicted where the picker puts it -- the apex of the members' summed profile -- for a run
    read by height and for one read by area: merge on and off then judge a Cl + S ion alike."""

    W = staticmethod(LS.line_fwhm(FLANK_ORBI)[0])

    def _m2(self):
        mz, it, lab = _envelope(CLS_ION, 1)
        nom = np.rint(mz - mz[0]).astype(int)
        i34, i37 = lab.index("34S"), lab.index("37Cl")
        assert nom[i34] == nom[i37] == 2
        return mz, it, lab, i34, i37

    def test_the_34s_line_is_on_the_flank_of_the_37cl_line_and_one_peak_with_it(self):
        mz, it, lab, i34, i37 = self._m2()
        sep = mz[i37] - mz[i34]
        assert sep == pytest.approx(1.25e-3, abs=0.02e-3)
        assert 0.9 < sep / self.W(mz[i37]) < 1.2                     # about one FWHM
        assert it[i34] / it[i37] == pytest.approx(0.14, abs=0.01)
        g = LS.unresolved_groups(mz, it / it[0], 1, self.W)
        assert sorted([i34, i37]) in [sorted(x) for x in g]
        peaks = _picker_spectrum(CLS_ION, 1, self.W)
        assert ((peaks["mz"] - mz[i37]).abs() < 0.01).sum() == 1      # one picked peak there

    @pytest.mark.parametrize("col", ["height", "area"])
    def test_the_merged_line_sits_at_the_apex_whichever_column_is_read(self, col):
        mz, it, lab, i34, i37 = self._m2()
        pos, h = _brute_apex(mz[[i34, i37]], it[[i34, i37]], float(self.W(mz[i37])))
        cen = float(np.dot(mz[[i34, i37]], it[[i34, i37]]) / it[[i34, i37]].sum())
        assert abs(cen - pos) / pos * 1e6 > 0.5                       # the weighted centroid is 0.7 ppm off the apex
        flat = _flat(_picker_spectrum(CLS_ION, 1, self.W), CLS_NEUTRAL, CLS_ADDUCT, col=col, resolution=FLANK_ORBI)
        row = flat[flat["iso_merged_labels"].astype(str) == "|".join(sorted(["34S", "37Cl"]))]
        assert len(row) == 1
        row = row.iloc[0]
        assert abs(row["theo_mz"] - pos) / pos * 1e6 < 0.02
        assert row["rel_abundance"] == pytest.approx(h / it[0], rel=1e-3)
        assert row["sample_peak_id"] is not None and abs(row["ppm_error"]) < 0.05

    @pytest.mark.parametrize("col", ["height", "area"])
    def test_merge_on_and_off_judge_the_cl_s_ion_alike(self, col):
        peaks = _picker_spectrum(CLS_ION, 1, self.W)
        off = _ion_score(_flat(peaks, CLS_NEUTRAL, CLS_ADDUCT, col=col, merge=False))
        on = _ion_score(_flat(peaks, CLS_NEUTRAL, CLS_ADDUCT, col=col, resolution=FLANK_ORBI))
        assert off >= PassConfig().tau_low
        assert _tier_side(on) == _tier_side(off)
        assert on == pytest.approx(off, abs=0.05)

    def test_the_cl_s_ion_scores_the_same_by_height_and_by_area(self):
        peaks = _picker_spectrum(CLS_ION, 1, self.W)
        by_h = _ion_score(_flat(peaks, CLS_NEUTRAL, CLS_ADDUCT, col="height", resolution=FLANK_ORBI))
        by_a = _ion_score(_flat(peaks, CLS_NEUTRAL, CLS_ADDUCT, col="area", resolution=FLANK_ORBI))
        assert by_a == pytest.approx(by_h, abs=1e-9)


class TestABrClIon:
    """One Br and one Cl: resolved, merge on and off read the same lines; on the flank, the merged line is the
    picker's apex and the ion scores high by height and by area."""

    def _pair(self):
        mz, it, lab = _envelope(BRCL_ION, -1)
        i81, i37 = lab.index("81Br"), lab.index("37Cl")
        return mz, it, lab, i81, i37

    @pytest.mark.parametrize("col", ["height", "area"])
    def test_resolved_merge_on_and_off_are_the_same(self, col):
        mz, it, lab, i81, i37 = self._pair()
        res = Resolution(coef=(200.0 / 480_000.0) / 200.0 ** 1.5, exponent=1.5, source="declared")
        w = LS.line_fwhm(res)[0]
        assert abs(mz[i37] - mz[i81]) > 2.0 * w(mz[i81])               # two FWHM apart: two peaks
        peaks = _picker_spectrum(BRCL_ION, -1, w)
        off = _flat(peaks, BRCL_NEUTRAL, BRCL_ADDUCT, col=col, merge=False)
        on = _flat(peaks, BRCL_NEUTRAL, BRCL_ADDUCT, col=col, resolution=res)
        assert on["iso_merged_labels"].isna().all()
        pd.testing.assert_frame_equal(on[off.columns], off)
        assert _ion_score(off) >= PassConfig().tau_low

    @pytest.mark.parametrize("col", ["height", "area"])
    def test_on_the_flank_the_merged_line_is_the_apex_and_scores_high(self, col):
        from peaky.chem.resolution import d_crit_hwhm
        mz, it, lab, i81, i37 = self._pair()
        sep = abs(mz[i37] - mz[i81])
        assert sep == pytest.approx(0.90e-3, abs=0.02e-3)
        fw = sep / (0.95 * d_crit_hwhm(it[i37] / it[i81]) * 0.5)       # the pair just inside the threshold
        r_const = float(mz[i81]) / fw                                  # a constant-R record with that width there
        w = LS.line_fwhm(r_const)[0]
        g = LS.unresolved_groups(mz, it / it[0], -1, w)
        assert sorted([i81, i37]) in [sorted(x) for x in g]
        peaks = _picker_spectrum(BRCL_ION, -1, w)
        on_flat = _flat(peaks, BRCL_NEUTRAL, BRCL_ADDUCT, col=col, resolution=r_const)
        pos, _ = _brute_apex(mz[[i81, i37]], it[[i81, i37]], float(w(mz[i81])))
        row = on_flat[on_flat["iso_label"] == "81Br"].iloc[0]
        assert set(str(row["iso_merged_labels"]).split("|")) == {"81Br", "37Cl"}
        assert abs(row["theo_mz"] - pos) / pos * 1e6 < 0.02
        on = _ion_score(on_flat)
        off = _ion_score(_flat(peaks, BRCL_NEUTRAL, BRCL_ADDUCT, col=col, merge=False))
        assert on >= PassConfig().tau_low and on >= off


class TestTheMergedRowsForTheLabelReaders:
    """The readers that decide a tier or a gate from isotope labels (tiers._iso_labels, cleanup._confirmed_iso_labels,
    the pass-1 evidence penalty's '+' split, the pass-0 / pass-7 diagnostic-label match) read `iso_label`. A merged
    row's `iso_label` is its tallest member's own plain label -- never a joined string -- so each reads the line as
    that one isotope; the members are listed in `iso_merged_labels` only."""

    def _rows(self):
        w = LS.line_fwhm(FLANK_ORBI)[0]
        cls = _flat(_picker_spectrum(CLS_ION, 1, w), CLS_NEUTRAL, CLS_ADDUCT, resolution=FLANK_ORBI)
        mz, it, lab = _envelope(BRCL_ION, -1)
        i81, i37 = lab.index("81Br"), lab.index("37Cl")
        from peaky.chem.resolution import d_crit_hwhm
        fw = abs(mz[i37] - mz[i81]) / (0.95 * d_crit_hwhm(it[i37] / it[i81]) * 0.5)
        r_const = float(mz[i81]) / fw
        brcl = _flat(_picker_spectrum(BRCL_ION, -1, LS.line_fwhm(r_const)[0]), BRCL_NEUTRAL, BRCL_ADDUCT,
                     resolution=r_const)
        return cls, brcl

    def test_a_merged_row_carries_its_tallest_member_s_plain_label(self):
        cls, brcl = self._rows()
        for flat, tallest, members in ((cls, "37Cl", {"34S", "37Cl"}), (brcl, "81Br", {"81Br", "37Cl"})):
            merged = flat[flat["iso_merged_labels"].notna()]
            assert len(merged) >= 1
            assert not flat["iso_label"].astype(str).str.contains("|", regex=False).any()
            row = merged[merged["iso_label"] == tallest]
            assert len(row) == 1 and set(row["iso_merged_labels"].iloc[0].split("|")) == members

    def test_the_label_readers_read_a_merged_row_as_its_tallest_member(self):
        import json

        from peaky.assignment import cleanup, tiers

        cls, brcl = self._rows()
        for flat, tallest in ((cls, "37Cl"), (brcl, "81Br")):
            merged = flat[flat["iso_merged_labels"].notna() & (flat["iso_label"] == tallest)].iloc[0]
            cell = json.dumps([{"label": merged["iso_label"], "score": 1.0, "peak_id": "x"}])
            assert tiers._iso_labels(cell) == [tallest]
            assert cleanup._confirmed_iso_labels(cell) == {tallest}
            assert set(str(merged["iso_label"]).split("+")) == {tallest}
            assert pd.Series([merged["iso_label"]]).str.contains("34S|37Cl|81Br").all()
