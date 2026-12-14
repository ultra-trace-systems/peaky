"""The isotope-led search (peaky/batch/isoled.py): synthetic series only."""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

from peaky.batch import isoled as IL
from peaky.batch import why_codes as W
from peaky.chem import chemistry as CH
from peaky.chem.resolution import Resolution

RES = Resolution(coef=6e-7, exponent=1.45)          # an Orbitrap-like width model (R ~ 150k at m/z 200)
TOF = Resolution(coef=0.002, exponent=0.5)          # a TOF-like one: the three spacings in one window
ICL2 = CH.ion_mass("Cl2I", -1)                      # 196.84273
D37 = IL.SPACING["Cl"]
D81 = IL.SPACING["Br"]
P37 = IL.PER_ATOM["Cl"]


def _spectra(n=12, seed=0, scale_sd=0.5):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2020-01-01", tz="UTC")
    return [(f"s{i:02d}", t0 + pd.Timedelta(hours=i), float(rng.lognormal(np.log(5e4), scale_sd))) for i in range(n)]


def _series(lines, n=12, seed=0, area=True, scale_sd=0.5):
    """lines: [(mz, rel, role, ion_formula, tier[, opts])]; one peak per line per spectrum. opts: "sd" its own
    lognormal scatter (independent of the line it partners), "mult" a per-spectrum multiplier list, "snr" a
    factor on its S/N (h / 20), "spectra" the spectrum indices it is present in."""
    rng = np.random.default_rng(seed + 1)
    rows = []
    for k, (sid, t, scale) in enumerate(_spectra(n, seed, scale_sd)):
        for ln in lines:
            mz, rel, role, ion, tier = ln[:5]
            o = ln[5] if len(ln) > 5 else {}
            if "spectra" in o and k not in o["spectra"]:
                continue
            h = scale * rel * float(rng.normal(1.0, 0.01))
            if "sd" in o:
                h *= float(rng.lognormal(0.0, o["sd"]))
            if "mult" in o:
                h *= o["mult"][k]
            rows.append({"sample_item_id": sid, "datetime_utc": t, "mz": mz * (1 + rng.normal(0, 5e-8)),
                         "height": h, "area": h * 1e-3 if area else np.nan,
                         "signal_to_noise": h / 20.0 * o.get("snr", 1.0),
                         "role": role, "ion_formula": ion, "tier": tier})
    return pd.DataFrame(rows)


def _record(mzs, state="unassigned"):
    return pd.DataFrame([{"record_id": f"{m - 2e-5:.6f}-{m + 2e-5:.6f}", "mz": m, "mz_lo": m - 2e-5, "mz_hi": m + 2e-5,
                          "sn_max": 3000.0, "state": state, "why_code": "nothing_enumerable"} for m in mzs])


def _icl2_lines(**partner):
    return [(ICL2, 1.0, None, None, None), (ICL2 + D37, 2 * P37, None, None, None, partner)]


def _judge(lines, mzs, res=RES, sigma_ppm=0.2, **kw):
    S = IL.Series(_series(lines, **kw), res)
    t, dec, h = IL.build(_record(mzs), S, axis_bound=None, sigma_ppm=sigma_ppm, charge=-1)
    return t, dec, h


@pytest.fixture
def few_trials(monkeypatch):
    """One record's 24 decoy trials are enough (the default asks for 100: several records)."""
    monkeypatch.setattr(IL, "CHANCE_MIN_TRIALS", 2 * len(IL.CHANCE_BASE_DA))


# --------------------------------------------------------------------------------------------- the switch
def test_switch_default_off_and_strict_values():
    assert IL.switch_on({}) is False
    assert IL.switch_on({IL.SWITCH_ENV: ""}) is False
    assert IL.switch_on({IL.SWITCH_ENV: "0"}) is False
    assert IL.switch_on({IL.SWITCH_ENV: "1"}) is True
    with pytest.raises(ValueError):
        IL.check_switch({IL.SWITCH_ENV: "yes"})


def test_why_token_is_in_the_closed_list():
    assert W.group(IL.WHY_NO_FIT) == 4


# --------------------------------------------------------------------------------------------- the space
def test_space_holds_icl2_at_its_exact_mass_and_only_even_electron_ions():
    mass, cnt, els = IL.space(-1)
    hits = IL.search(ICL2, 1.0, [[("Cl", 2)]], -1)
    assert [h["formula"] for h in hits][0] == "Cl2I"
    assert abs(hits[0]["ion_mz"] - ICL2) < 1e-9
    z = np.array([IL._Z[e] for e in els])
    assert np.all(((cnt @ z) + 1) % 2 == 0)                      # anions: electrons = sum Z + 1, even
    assert np.all(cnt[:, els.index("C")] <= IL.BOUNDS["C"][1])


def test_search_keeps_only_the_fixed_counts_of_every_partner():
    wide = IL.search(ICL2, 3000.0, [], -1)
    assert {h["counts"].get("Cl", 0) for h in wide} != {2}       # the window holds other Cl counts
    hits = IL.search(ICL2, 3000.0, [[("Cl", 2)]], -1)
    assert hits and all(h["counts"].get("Cl", 0) == 2 for h in hits)
    both = IL.search(ICL2, 3000.0, [[("Cl", 2)], [("S", 1)]], -1)       # two partners: both counts
    assert all(h["counts"].get("Cl", 0) == 2 and h["counts"].get("S", 0) == 1 for h in both)
    alt = IL.search(ICL2, 3000.0, [[("Cl", 2), ("Br", 1)]], -1)          # one partner, two hypotheses: either
    assert all(h["counts"].get("Cl", 0) == 2 or h["counts"].get("Br", 0) == 1 for h in alt)


def test_the_count_is_fixed_by_likelihood_within_three_sigma():
    f = IL.fix_count(0.64, "Cl", 0.10)
    assert f["n"] == 2 and f["fixed"] and abs(f["d_best"]) < 0.01 and f["lr"] >= 20
    assert IL.fix_count(0.97, "Br", 0.10)["n"] == 1 and IL.fix_count(0.97, "Br", 0.10)["fixed"]
    # 0.80 sits between Cl2 (0.64) and Cl3 (0.96): too close to call at sigma 0.10
    f = IL.fix_count(0.80, "Cl", 0.10)
    assert f["n"] == 3 and not f["fixed"] and f["why"] == "between_bars" and 1 < f["lr"] < 20
    # the same likelihood bar at a wider sigma: 0.64 against Cl1 / Cl3 no longer decisive
    assert not IL.fix_count(0.64, "Cl", 0.30)["fixed"]
    # a decisive best count beyond 3 sigma of the measurement is not fixed either
    f = IL.fix_count(0.45, "Cl", 0.02)
    assert f["n"] == 1 and not f["fixed"] and f["why"] == "beyond_3_sigma" and f["lr"] >= 20
    assert (IL.SIGMA_K, IL.LR_MIN) == (3.0, 20.0)


def test_the_response_sigma_is_the_runs_isotope_line_spread_at_the_partner_snr():
    import math
    from peaky.assignment import iso_response as IR
    resp = {"x": [0.5, 1.5], "y": [0.6, 0.95], "lo": [0.4, 0.9], "n": 20, "col": "area"}
    z = IL._z_lo()
    s, src = IL.response_sigma([resp, resp], None, 10 ** 1.5)
    assert src.startswith("iso_response") and s == pytest.approx(math.log(0.95 / 0.9) / z, rel=1e-6)
    assert IL.response_sigma([resp], None, 10 ** 0.5)[0] == pytest.approx(math.log(0.6 / 0.4) / z, rel=1e-6)
    assert z == pytest.approx(0.8416, abs=1e-3) and IR.Q_LO == 0.2
    flat = {"x": [1.0, 2.0], "y": [1.0, 1.0], "lo": [1.0, 1.0], "n": 20, "col": "area"}
    assert IL.response_sigma([flat], None, 100.0)[0] == IL.SIGMA_RESP_FLOOR
    # no response: the 13C pairs of the run's ratio calibration (PASS), robust sd of ln(measured / expected)
    rows = [{"ion": f"C{c}H10O4-", "k": c * IL.R13C * math.exp(d), "verdict": "PASS"}
            for c in range(5, 17) for d in (0.1, -0.1)] + [{"ion": "C9H10O4-", "k": 1.0, "verdict": "FAIL"}]
    s, src = IL.response_sigma([], pd.DataFrame(rows), 50.0)
    assert src.startswith("ratio_calibration") and s == pytest.approx(1.4826 * 0.1, rel=1e-3)
    assert IL.response_sigma([], pd.DataFrame(rows[:6]), 50.0) == (IL.SIGMA_RESP_DEFAULT, "default")
    assert IL.response_sigma([None, {}], None, 50.0) == (IL.SIGMA_RESP_DEFAULT, "default") == (0.10, "default")


def test_mass_window_is_the_axis_bound_else_three_sigma_else_the_fallback():
    ab = pd.DataFrame({"mz": [100.0, 200.0], "centre_ppm": [-0.5, 0.4], "bound_ppm": [1.0, 1.1]})
    assert IL.mass_window(190.0, ab, 0.2) == (pytest.approx(1.5), "axis_bound")
    assert IL.mass_window(190.0, None, 0.2) == (pytest.approx(0.6), "3 x run sigma")
    assert IL.mass_window(190.0, None, None) == (IL.MASS_FALLBACK_PPM, "fallback")


# --------------------------------------------------------------------------------------------- one line
def test_icl2_reads_a_single_formula_with_its_37cl_evidence(few_trials):
    t, dec, h = _judge(_icl2_lines(), [ICL2, ICL2 + D37])
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "single_formula" and r["iso_led_element"] == "37Cl"
    assert r["iso_led_count"] == "Cl2" and r["iso_led_formulas"].startswith("Cl2I-")
    assert abs(r["iso_led_ratio"] - 0.6398) < 0.02 and abs(r["iso_led_expected"] - 0.6398) < 0.01
    assert abs(r["iso_led_partner_mz"] - (ICL2 + D37)) < 1e-4
    assert r["iso_led_reading"].startswith(IL.READING + ": 37Cl partner") and "single formula: Cl2I-" in \
        r["iso_led_reading"] and "dichloroiodate" in r["iso_led_reading"]
    assert r["iso_led_chance"] == 0.0 and len(dec) == 1 and dec.loc[0, "n_trials"] == 24
    assert h["chance"]["single_allowed"] and h["single_formula"][0]["mz"] == pytest.approx(ICL2)
    # the 37Cl partner line itself is the heavy isotopologue: never searched
    assert t.iloc[1]["iso_led_outcome"] == "heavy_line" and t.iloc[1]["iso_led_why"] == "m0_is_heavy_line"
    # no level, no ledger vocabulary
    assert not any("level" in c for c in IL.NEW_COLUMNS)


def test_a_single_fit_without_enough_decoy_trials_is_a_candidate():
    t, dec, h = _judge(_icl2_lines(), [ICL2])
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "candidate" and r["iso_led_why"] == "too_few_decoy_trials"
    assert "candidate, chance level 0.0 %" in r["iso_led_reading"]
    assert h["chance"]["n_trials"] == 24 and not h["chance"]["single_allowed"]


def test_the_chance_bound():
    ok = IL.chance_record([{"n_trials": 200, "n_single": 2, "n_several": 0, "n_none": 198}])
    assert ok["chance"] == pytest.approx(0.01) and ok["single_allowed"]
    hi = IL.chance_record([{"n_trials": 200, "n_single": 3, "n_several": 0, "n_none": 197}])
    assert not hi["single_allowed"] and hi["upper95"] > hi["chance"]
    few = IL.chance_record([{"n_trials": 99, "n_single": 0, "n_several": 0, "n_none": 99}])
    assert not few["single_allowed"]
    assert (IL.CHANCE_MAX, IL.CHANCE_MIN_TRIALS) == (0.01, 100)


def test_decoys_sit_outside_the_records_own_window():
    offs = IL.decoy_offsets(200.0, 2.0)
    w = 2.0 * 200.0 * 1e-6
    assert len(offs) == 2 * len(IL.CHANCE_BASE_DA) and min(abs(o) for o in offs) > 2 * w
    assert max(abs(o) for o in offs) == pytest.approx(2 * w + 0.060)


def test_chance_above_the_bound_downgrades_a_single_fit(monkeypatch):
    monkeypatch.setattr(IL, "CHANCE_MIN_TRIALS", 1)
    monkeypatch.setattr(IL, "decoys", lambda ctx, charge: {"n_trials": 24, "n_single": 1, "n_several": 0,
                                                           "n_none": 23})
    t, dec, h = _judge(_icl2_lines(), [ICL2])
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "candidate" and r["iso_led_why"] == "chance_above_bound"
    assert "candidate, chance level 4.2 %" in r["iso_led_reading"] and dec.loc[0, "n_single"] == 1


def test_no_partner_no_trigger_and_nothing_fits_says_so():
    t, _, _ = _judge([(ICL2, 1.0, None, None, None)], [ICL2])
    assert t.iloc[0]["iso_led_outcome"] == "no_trigger" and t.iloc[0]["iso_led_reading"] == ""
    m = 230.5                                    # a Cl2 pattern where no Cl2 ion of the space sits within the window
    assert not IL.search(m, 0.6, [[("Cl", 2)]], -1)
    t, _, _ = _judge([(m, 1.0, None, None, None), (m + D37, 2 * P37, None, None, None)], [m])
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "none" and r["iso_led_why"] == IL.WHY_NO_FIT
    assert r["iso_led_reading"].endswith("none: no ion of the element space fits within +-0.60 ppm")


def test_ratio_that_contradicts_the_candidates_is_not_a_reading():
    # a 37Cl-spaced line at 0.32 (one Cl) on the ICl2- mass: no Cl1 ion sits there
    t, _, _ = _judge([(ICL2, 1.0, None, None, None), (ICL2 + D37, P37, None, None, None)], [ICL2])
    assert t.iloc[0]["iso_led_outcome"] == "none"


# --------------------------------------------------------------------------------------------- the trigger
def test_a_line_seen_in_fewer_than_three_spectra_never_triggers():
    for n in (1, 2):
        t, _, _ = _judge(_icl2_lines(), [ICL2], n=n)
        assert t.iloc[0]["iso_led_outcome"] == "no_trigger" and t.iloc[0]["iso_led_why"] == "line_in_fewer_spectra"
    t, _, _ = _judge(_icl2_lines(), [ICL2], n=3)
    assert t.iloc[0]["iso_led_outcome"] in ("single_formula", "candidate")


def test_the_partner_needs_three_spectra_of_its_own():
    # line in 3 spectra, partner in 2: 67 % presence, but two spectra
    t, _, _ = _judge(_icl2_lines(spectra={0, 1}), [ICL2], n=3)
    assert t.iloc[0]["iso_led_outcome"] == "no_trigger"


def test_presence_below_sixty_percent_is_no_trigger():
    t, _, _ = _judge(_icl2_lines(spectra=set(range(6))), [ICL2])            # 6 of 12
    assert t.iloc[0]["iso_led_outcome"] == "no_trigger"
    t, _, _ = _judge(_icl2_lines(spectra=set(range(8))), [ICL2])            # 8 of 12
    assert t.iloc[0]["iso_led_outcome"] in ("single_formula", "candidate")


def test_a_partner_that_does_not_covary_is_no_trigger():
    t, _, _ = _judge(_icl2_lines(sd=1.0), [ICL2], scale_sd=0.3)
    r = json.loads(t.iloc[0]["iso_led_detail"])["partners"]["37Cl"]
    assert r["n_both"] >= IL.R_NMIN and r["r"] < IL.R_MIN
    assert t.iloc[0]["iso_led_outcome"] == "no_trigger"


def test_the_partner_snr_is_its_median_per_spectrum_never_pooled():
    # partner S/N 5 in every spectrum: below 10, however many spectra (the line itself is at S/N ~2500)
    t, _, _ = _judge(_icl2_lines(snr=5.0 / (2 * P37 * 2500)), [ICL2], n=40)
    d = json.loads(t.iloc[0]["iso_led_detail"])["partners"]["37Cl"]
    assert d["sn_partner"] < IL.PARTNER_MIN_SNR and d["sn_line"] * d["ratio"] * np.sqrt(d["n_both"]) > 10
    assert t.iloc[0]["iso_led_outcome"] == "no_trigger"


def test_committed_partner_is_not_a_trigger():
    lines = [(ICL2, 1.0, None, None, None), (ICL2 + D37, 2 * P37, "M0", "X-", "Assigned")]
    t, _, _ = _judge(lines, [ICL2])
    assert t.iloc[0]["iso_led_outcome"] == "no_trigger"


def test_a_heavy_line_needs_a_covarying_lower_line():
    # a tall line one 37Cl spacing below that does NOT co-vary (12 spectra, r < 0.8): ICl2- is still searched
    lower = (ICL2 - D37, 1.0 / P37, None, None, None, {"sd": 1.0})
    t, _, _ = _judge(_icl2_lines() + [lower], [ICL2], scale_sd=0.3)
    assert t.iloc[0]["iso_led_outcome"] in ("single_formula", "candidate")
    # the same lower line co-varying: this line is its heavy isotopologue
    t, _, _ = _judge(_icl2_lines() + [lower[:5]], [ICL2], scale_sd=0.3)
    assert t.iloc[0]["iso_led_outcome"] == "heavy_line"


# --------------------------------------------------------------------------------------------- one element per peak
BR = CH.ion_mass("Br", -1)                         # Br- 78.918
MID = Resolution(coef=3e-5, exponent=1.0)          # 2.4 mDa FWHM at m/z 79: the 37Cl and 81Br windows overlap


def test_one_partner_peak_is_one_element_decided_by_its_offset():
    t, _, _ = _judge([(BR, 1.0, None, None, None), (BR + D81, IL.PER_ATOM["Br"], None, None, None)], [BR], res=MID)
    r = t.iloc[0]
    d = json.loads(r["iso_led_detail"])["partners"]
    assert d["37Cl"]["n_both"] == 12 and d["81Br"]["n_both"] == 12        # both windows hold the one peak
    assert IL.fix_count(r["iso_led_ratio"], "Cl", 0.10)["n"] == 3      # read as Cl it would be a Cl3
    assert r["iso_led_element"] == "81Br" and r["iso_led_count"] == "Br1"
    assert r["iso_led_outcome"] in ("single_formula", "candidate") and r["iso_led_formulas"].startswith("Br-")
    # D5: the reading names the element actually used
    assert "81Br partner" in r["iso_led_reading"] and "37Cl" not in r["iso_led_reading"]


def test_an_undecided_element_gives_at_most_several():
    # TOF width, a 90 ppm mass window: 37Cl, 81Br and 34S all within the run's accuracy of the offset
    t, dec, _ = _judge(_icl2_lines(), [ICL2], res=TOF, sigma_ppm=30.0)
    r = t.iloc[0]
    assert r["iso_led_element"] == "37Cl|81Br|34S"
    assert r["iso_led_outcome"] in ("several", "none") and len(dec) == 0       # never a single: no decoys either


def _wide_cal(sd):
    import math
    return pd.DataFrame([{"ion": f"C{c}H10O4-", "k": c * IL.R13C * math.exp(d), "verdict": "PASS"}
                         for c in range(5, 17) for d in (sd, -sd)])


def test_an_undecided_element_with_no_fixed_count_is_count_not_fixed_never_several():
    S = IL.Series(_series(_icl2_lines()), TOF)
    t, dec, h = IL.build(_record([ICL2]), S, sigma_ppm=30.0, charge=-1, ratio_cal=_wide_cal(0.35))
    r = t.iloc[0]
    assert r["iso_led_element"] == "37Cl|81Br|34S" and r["iso_led_sigma_resp"] > 0.5
    assert r["iso_led_outcome"] == "count_not_fixed" and r["iso_led_why"] == "no_element_count_fixed"


def test_a_run_whose_response_sigma_fixes_no_count_says_so_once():
    assert IL.SIGMA_USABLE_MAX == pytest.approx(np.log(2) / np.sqrt(2 * np.log(20)))
    S = IL.Series(_series(_icl2_lines()), RES)
    t, dec, h = IL.build(_record([ICL2]), S, sigma_ppm=0.2, charge=-1, ratio_cal=_wide_cal(0.35))
    note = h["isotope_ratios"]
    assert note.startswith("isotope ratios not usable on this run (sigma 0.519, source ratio_calibration")
    assert list(dec["note"].dropna()) == [note] and t.iloc[0]["iso_led_outcome"] == "count_not_fixed"
    _, dec2, h2 = IL.build(_record([ICL2]), S, sigma_ppm=0.2, charge=-1)
    assert h2["isotope_ratios"] == "usable" and dec2["note"].isna().all()


def test_a_partner_off_every_spacing_is_no_count():
    # a TOF-width window catches a line at +2.0100 Da; the narrow mass window puts it off all three spacings
    t, _, _ = _judge([(ICL2, 1.0, None, None, None), (ICL2 + 2.0100, 2 * P37, None, None, None)], [ICL2], res=TOF)
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "no_count" and r["iso_led_why"] == "partner_off_spacing"


def test_the_pattern_must_fit_every_partner():
    # undecided (TOF) partner fixing Cl2: a Cl2 ion that also carries Br would put ~1.6 at the same peak
    t, _, _ = _judge(_icl2_lines(), [ICL2], res=TOF, sigma_ppm=100.0)
    r = t.iloc[0]
    hits = IL.search(ICL2, r["iso_led_window_ppm"], [[("Cl", 2)]], -1)
    assert any("Br" in h["counts"] for h in hits)
    assert r["iso_led_outcome"] == "several" and "Br" not in r["iso_led_formulas"]


def test_an_element_measured_absent_rules_out_candidates_carrying_it():
    # a line at the mass of a Cl2 + S ion with only a 37Cl partner: its 34S line (resolved, S/N > 10) is absent
    hits = [h for h in IL.search(ICL2, 3000.0, [[("Cl", 2)]], -1) if h["counts"].get("S")]
    m = hits[0]["ion_mz"]
    assert [h["formula"] for h in IL.search(m, 0.6, [[("Cl", 2)]], -1)] == [hits[0]["formula"]]
    t, _, _ = _judge([(m, 1.0, None, None, None), (m + D37, 2 * P37, None, None, None)], [m])
    r = t.iloc[0]
    assert "S" in json.loads(r["iso_led_detail"])["absent_elements"]
    assert r["iso_led_outcome"] == "none"


# --------------------------------------------------------------------------------------------- tolerances
def _calibrants(factor):
    lines = []
    for k in range(6):                                       # six committed Cl1 ions with their 37Cl lines
        c = {"C": 2 + k, "H": 2, "Cl": 1, "O": 2}
        m = CH.ion_mass(c, -1)
        lines += [(m, 1.0, "M0", CH.format_formula(c) + "-", "Assigned"),
                  (m + D37, IL.predicted_at(c, D37, RES.hwhm(m)) * factor, "iso_child", None, None)]
    return lines


def test_run_tolerance_reads_the_runs_own_committed_halogen_ions_as_information_only():
    tol = IL.run_tolerance(IL.Series(_series(_calibrants(1.05)), RES))
    assert tol["Cl"]["n_ions"] == 6 and "refused" not in tol["Cl"]
    assert abs(tol["Cl"]["tol"] - IL.TOL_K * 1.4826 * np.log(1.05)) < 0.03
    assert tol["Br"]["n_ions"] == 0
    no_roles = IL.run_tolerance(IL.Series(_series(_icl2_lines()).drop(columns=["role"]), RES))
    assert no_roles["Cl"]["n_ions"] == 0


def test_committed_misreads_do_not_refuse_an_element():
    # six committed Cl ions reading 12 % high (their spread 0.50 > the old cap): ICl2- is still read
    t, _, h = _judge(_calibrants(1.12) + _icl2_lines(), [ICL2])
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "candidate" and r["iso_led_count"] == "Cl2"
    assert h["calibrant_tolerance"]["Cl"]["tol"] > 0.35 and "refused" not in IL.OUTCOMES


def test_the_sigma_is_the_lines_scatter_and_the_response_in_quadrature():
    t, _, h = _judge(_icl2_lines(), [ICL2])
    r = t.iloc[0]
    assert r["iso_led_sigma_resp"] == IL.SIGMA_RESP_DEFAULT and h["sigma_resp_source"] == "default"
    assert r["iso_led_sigma"] == pytest.approx(np.hypot(r["iso_led_sigma_line"], r["iso_led_sigma_resp"]), abs=1e-4)
    assert abs(r["iso_led_d_best"]) < 0.03 and r["iso_led_lr"] >= IL.LR_MIN
    # a line's own scatter (+-0.33 ln per spectrum) enters through sigma_line, never as a refusal
    mult = [np.exp(0.33 if k % 2 else -0.33) for k in range(12)]
    t, _, _ = _judge(_icl2_lines(mult=mult), [ICL2], scale_sd=1.0)
    r = t.iloc[0]
    assert 0.08 < r["iso_led_sigma_line"] < 0.12
    assert r["iso_led_sigma"] == pytest.approx(np.hypot(r["iso_led_sigma_line"], 0.10), abs=1e-4)
    assert r["iso_led_outcome"] in ("candidate", "count_not_fixed", "none")


def test_a_ratio_twelve_percent_off_is_fixed_through_the_response_sigma():
    # no per-spectrum scatter (sigma_line ~0.003): the response sigma 0.10 carries the instrument's accuracy
    t, _, _ = _judge(_icl2_lines(mult=[np.exp(0.12)] * 12), [ICL2])
    r = t.iloc[0]
    assert r["iso_led_sigma_line"] < 0.01 and r["iso_led_count"] == "Cl2"
    assert r["iso_led_outcome"] == "candidate" and 3.0 <= np.log(r["iso_led_lr"]) and abs(r["iso_led_d_best"]) <= 0.3


def test_two_counts_too_close_to_call_are_not_fixed():
    # 0.80 = midway between Cl2 (0.64) and Cl3 (0.96): best Cl3, likelihood ratio < 20
    t, _, _ = _judge(_icl2_lines(mult=[0.80 / (2 * P37)] * 12), [ICL2])
    r = t.iloc[0]
    assert r["iso_led_outcome"] == "count_not_fixed" and r["iso_led_why"] == "between_bars"
    assert 1 < r["iso_led_lr"] < IL.LR_MIN


def test_an_empty_run_table_reads_as_none(tmp_path):
    (tmp_path / "ratio_calibration.csv").write_text("\n")
    assert IL._read_csv(str(tmp_path / "ratio_calibration.csv")) is None
    assert IL._read_csv(str(tmp_path / "missing.csv")) is None


def test_the_runs_response_reaches_the_records(monkeypatch):
    resp = {"x": [0.5, 3.5], "y": [0.9, 0.95], "lo": [0.7, 0.9], "n": 20, "col": "area"}
    S = IL.Series(_series(_icl2_lines()), RES)
    t, _, h = IL.build(_record([ICL2]), S, sigma_ppm=0.2, charge=-1, responses=[resp])
    assert h["sigma_resp_source"].startswith("iso_response") and t.iloc[0]["iso_led_sigma_resp"] < 0.10


# --------------------------------------------------------------------------------------------- counts, rows
def test_only_unassigned_rows_are_read():
    S = IL.Series(_series(_icl2_lines()), RES)
    t, _, _ = IL.build(_record([ICL2], state="nonanalyte"), S, sigma_ppm=0.2, charge=-1)
    assert t.iloc[0]["iso_led_outcome"] == "not_eligible"


def test_the_counts_cover_every_triggered_record():
    lines = _icl2_lines() + [(230.5, 1.0, None, None, None), (230.5 + D37, 2 * P37, None, None, None)]
    t, _, h = _judge(lines, [ICL2, ICL2 + D37, 230.5, 150.0])
    assert sum(h["outcomes"].values()) == len(t) == 4
    assert h["n_triggered"] == int(t["iso_led_outcome"].isin(IL.TRIGGERED).sum()) == 2


def test_the_line_is_read_at_the_trace_centre_not_its_span():
    # a taller line 40 mDa below the centre, inside a wide record span, with a 37Cl-spaced line of its own
    other = ICL2 - 0.040
    lines = _icl2_lines() + [(other, 3.0, None, None, None), (other + D37, 3.0 * 4 * P37, None, None, None)]
    S = IL.Series(_series(lines), RES)
    rec = _record([ICL2]).assign(mz_lo=other, span_fwhm=30.0)
    t, _, _ = IL.build(rec, S, sigma_ppm=0.2, charge=-1)
    assert t.iloc[0]["iso_led_outcome"] in ("single_formula", "candidate") and t.iloc[0]["iso_led_count"] == "Cl2"


# --------------------------------------------------------------------------------------------- polarity (D6)
def test_the_runs_charge_is_its_polarity_never_the_label_text():
    assert IL.run_charge({"polarity": "+", "label": "NO3- CIMS", "reagent": "NO3"}) == 1
    assert IL.run_charge({"polarity": "negative", "label": "H3O+ CIMS"}) == -1
    assert IL.run_charge({"label": "X+ CIMS", "reagent": "NO3"}) == -1              # the reagent's profile
    assert IL.run_charge({"label": "NO3- CIMS", "reagent": "Ur"}) == 1
    with pytest.raises(ValueError):
        IL.run_charge({"label": "NO3- CIMS"})


# --------------------------------------------------------------------------------------------- the batch hook
def _run_folder(tmp_path):
    tab = tmp_path / "run" / "tables"
    tab.mkdir(parents=True)
    rec = _record([ICL2, ICL2 + D37, 150.0])
    rec["note"] = ['a "quoted", text', "", "x"]               # quoting survives the column append
    rec.to_csv(tab / "unassigned_record.csv", index=False)
    merged = pd.DataFrame({"mz": [62.0, 124.98], "neutral_formula": ["HNO3", "H2SO4"], "adduct": ["[M-H]-", "[M+NO3]-"],
                           "tier": ["Assigned", "Candidate"], "evidence_level": ["4a", "5a"]})
    merged.to_csv(tmp_path / "run" / "merged_ledger.csv", index=False)
    return tmp_path / "run", tab


def _bytes(p):
    with open(p, "rb") as fh:
        return fh.read()


def test_hook_off_changes_nothing(tmp_path):
    run, tab = _run_folder(tmp_path)
    before = {p: _bytes(p) for p in (tab / "unassigned_record.csv", run / "merged_ledger.csv")}
    for env in ({}, {IL.SWITCH_ENV: "0"}, {IL.SWITCH_ENV: ""}):
        assert IL.batch_hook(str(tab), str(run), _series(_icl2_lines()), resolution=RES, env=env) is None
    assert {p: _bytes(p) for p in before} == before
    assert sorted(os.listdir(tab)) == ["unassigned_record.csv"]


def test_hook_on_adds_record_columns_and_its_own_tables_only(tmp_path):
    run, tab = _run_folder(tmp_path)
    rec0, led0 = _bytes(tab / "unassigned_record.csv"), _bytes(run / "merged_ledger.csv")
    h = IL.batch_hook(str(tab), str(run), _series(_icl2_lines()), resolution=RES, sigma_ppm=0.2,
                      env={IL.SWITCH_ENV: "1"})
    assert h["ran"] and h["outcomes"]["candidate"] == 1 and h["n_triggered"] == 1
    assert _bytes(run / "merged_ledger.csv") == led0                       # the ledger is never written
    assert sorted(os.listdir(run)) == ["merged_ledger.csv", "tables"]
    assert sorted(os.listdir(tab)) == ["isotope_led.csv", "isotope_led.json", "isotope_led_decoys.csv",
                                       "unassigned_record.csv"]
    old = list(csv.reader(rec0.decode().splitlines()))
    new = list(csv.reader(open(tab / "unassigned_record.csv", newline="").read().splitlines()))
    assert [r[:len(old[0])] for r in new] == old
    assert new[0][len(old[0]):] == IL.NEW_COLUMNS
    assert new[1][len(old[0]) + IL.NEW_COLUMNS.index("iso_led_reading")].startswith(IL.READING)
    assert json.load(open(tab / "isotope_led.json"))["chance"]["n_trials"] == 24


def test_hook_never_fails_the_batch_and_leaves_the_record(tmp_path, monkeypatch):
    run, tab = _run_folder(tmp_path)
    rec0 = _bytes(tab / "unassigned_record.csv")
    h = IL.batch_hook(str(tab), str(run), pd.DataFrame({"mz": [1.0]}), resolution=RES, env={IL.SWITCH_ENV: "1"})
    assert h["ran"] is False and "error" in h
    assert _bytes(tab / "unassigned_record.csv") == rec0

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(IL.json, "dump", boom)                   # a failure after the tables began
    h = IL.batch_hook(str(tab), str(run), _series(_icl2_lines()), resolution=RES, sigma_ppm=0.2,
                      env={IL.SWITCH_ENV: "1"})
    assert h["ran"] is False and _bytes(tab / "unassigned_record.csv") == rec0


# --------------------------------------------------------------------------------------------- a finished run
def test_apply_to_a_finished_run_writes_elsewhere_only(tmp_path):
    run, tab = _run_folder(tmp_path)
    (run / "per_file").mkdir()
    _series(_icl2_lines()).to_parquet(run / "per_file" / "_batch_ts.parquet")
    json.dump({"label": "X+ CIMS", "reagent": "NO3", "resolution": {"coef": 6e-7, "exponent": 1.45},
               "mass_scale": {"sigma_ppm": 0.2}}, open(run / "batch_summary.json", "w"))
    snap = {p: _bytes(p) for p in run.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        IL.apply_to_run(str(run), str(run / "out"))
    out = tmp_path / "out"
    h = IL.apply_to_run(str(run), str(out))
    assert {p: _bytes(p) for p in run.rglob("*") if p.is_file()} == snap     # the run folder untouched
    assert h["applied_to"]["charge"] == -1 and h["n_triggered"] == 1
    assert sorted(os.listdir(out)) == ["tables"]                              # no ledger copy, no ledger rows
    t = pd.read_csv(out / "tables" / "isotope_led.csv")
    assert t.loc[0, "iso_led_formulas"].startswith("Cl2I-")


def test_the_batch_calls_the_stage_only_through_the_switch():
    src = open(os.path.join(os.path.dirname(IL.__file__), "assign_batch.py")).read()
    assert src.count("_IL.batch_hook(") == 1 and src.count("_IL.check_switch()") == 1
    assert '"isotope_led":' not in src                                       # batch_summary carries nothing of it
