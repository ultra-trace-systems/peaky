"""The TOF error model (assignment.tof_error): one S/N-aware sigma for the mass gate, the scorer and the search
window. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment import ledger as L
from peaky.assignment import passes as P
from peaky.assignment import residual as R
from peaky.assignment import tof_error as TE
from peaky.assignment.passes import core as PC

MODEL = {"k": 16.0, "s_ion": 1.0, "first": 100.0, "last": 400.0, "growth": 0.03, "cap": 2.0, "z_accept": 2.0,
         "z_pattern": 4.0}


def _cfg(klass="tof", model=MODEL, sigma=1.0, mu=0.0):
    cfg = P.PassConfig(height_cutoff_cps=1.0)
    cfg.cal_mu, cfg.cal_sigma = mu, sigma
    cfg.instrument_class = klass
    cfg.tof_error = dict(model) if model else None
    return cfg


# --------------------------------------------------------------------------- the sigma
def test_sigma_eff_shape_cap_and_growth():
    assert TE.sigma_eff(MODEL, 250.0, 100.0) == pytest.approx(np.hypot(1.0, 1.6))
    assert TE.sigma_eff(MODEL, 250.0, 30.0) == pytest.approx(2.0)                 # capped
    assert TE.sigma_eff(MODEL, 250.0, None) == pytest.approx(1.0)                 # no S/N: the floor terms
    assert TE.sigma_eff(MODEL, 450.0, 1e9) == pytest.approx(np.hypot(1.0, 1.5), rel=1e-3)   # 50 Da past the span
    assert TE.sigma_eff(MODEL, 500.0, 1e9) == pytest.approx(2.0)                           # 100 Da past: capped
    assert TE.sigma_eff(None, 250.0, 100.0) is None


def test_snr_floor_is_derived_from_k_and_cap():
    assert TE.snr_min(MODEL) == pytest.approx((16.0 / 4.0) ** 2)
    assert not TE.widened(MODEL, 15.0) and TE.widened(MODEL, 16.5)
    assert not TE.widened(MODEL, float("nan")) and not TE.widened(MODEL, None)


def test_gate_sigma_never_tighter_and_floor_keeps_base():
    for snr in (8.0, 20.0, 50.0, 100.0, 1000.0, 1e6):
        assert TE.gate_sigma(1.0, MODEL, 250.0, snr) >= 1.0
    assert TE.gate_sigma(1.0, MODEL, 250.0, 100.0) == pytest.approx(np.hypot(1.0, 1.6))
    assert TE.gate_sigma(1.0, MODEL, 250.0, 5.0) == 1.0                           # under the S/N floor
    assert TE.gate_sigma(4.0, MODEL, 250.0, 30.0) == 4.0                          # a wider calibration stands
    assert TE.gate_sigma(None, MODEL, 250.0, 30.0) is None


def test_cal_sigma_at_unchanged_off_tof_or_without_model_or_snr():
    """The Orbitrap / unknown-class path and a TOF run without a model read exactly the calibrated sigma."""
    for cfg in (_cfg("orbitrap"), _cfg(None), _cfg("tof", None)):
        assert PC.cal_sigma_at(cfg, 250.0, 40.0) == 1.0
        assert PC.z_of(2.5, cfg, 250.0, 40.0) == pytest.approx(2.5)
    tof = _cfg()
    assert PC.cal_sigma_at(tof, 250.0) == 1.0 and PC.cal_sigma_at(tof, 250.0, None) == 1.0
    assert PC.z_of(2.5, tof, 250.0, 40.0) == pytest.approx(2.5 / 2.0)              # capped at 2 ppm


def test_line_sigma_for_the_scorer():
    assert TE.line_sigma(3.04, None, [200.0, 201.0], [50.0, 5.0]) == 3.04          # the call as before
    out = TE.line_sigma(1.0, MODEL, np.array([200.0, 201.0, 202.0]), np.array([100.0, 5.0, np.nan]))
    assert out[0] == pytest.approx(np.hypot(1.0, 1.6)) and out[1] == 1.0 and out[2] == 1.0
    assert TE.search_ppm(MODEL) == pytest.approx(4.0 * 2.0) and TE.search_ppm(None) is None   # z_pattern x cap


def test_the_cap_keeps_both_bands_inside_their_bounds():
    """The z_accept band never past BAND_MAX_PPM, the pattern band never past the TOF grid: the audit's outer clear
    stays reachable inside what the scorer proposes, and the search never widens the class grid."""
    assert TE.SIGMA_CAP_PPM * 2.0 <= TE.BAND_MAX_PPM
    assert TE.model_cap(2.0, 4.0, 8.0) == pytest.approx(2.0)
    assert TE.model_cap(2.0, 4.0, 6.0) == pytest.approx(1.5)                       # a narrower grid
    assert TE.model_cap(2.5, 4.0, None) == pytest.approx(1.6)                      # a wider z_accept
    model, rec = TE.build({"k": 20.0, "why": "measured"}, _axis_info(), z_accept=2.0, z_pattern=4.0, grid_ppm=8.0)
    assert model["cap"] == pytest.approx(2.0) and model["z_pattern"] == 4.0
    assert TE.search_ppm(model) <= 8.0 + 1e-9
    for snr in (20.0, 30.0, 100.0, 1e4):
        for mz in (150.0, 400.0, 900.0):
            assert 2.0 * TE.gate_sigma(1.0, model, mz, snr) <= TE.BAND_MAX_PPM + 1e-9
            assert 4.0 * TE.gate_sigma(1.0, model, mz, snr) <= 8.0 + 1e-9


# --------------------------------------------------------------------------- k
def _links(k=16.0, n_spec=5, n_lines=120, seed=1, neighbour_ppm=None):
    rng = np.random.default_rng(seed)
    rows = []
    offs = rng.normal(0, 1.0, n_spec)                       # each spectrum's own offset
    for j in range(n_lines):
        mz0 = 150.0 + 3.0 * j + 0.37
        snr = float(np.exp(rng.uniform(np.log(25), np.log(250))))
        for s in range(n_spec):
            d = offs[s] + rng.normal(0, k / np.sqrt(snr))
            rows.append(dict(sample_item_id=f"s{s}", mz=mz0 * (1 + d * 1e-6), signal_to_noise=snr, height=snr))
            if neighbour_ppm is not None:
                dn = offs[s] + rng.normal(0, k / np.sqrt(snr))
                rows.append(dict(sample_item_id=f"s{s}", mz=mz0 * (1 + (neighbour_ppm + dn) * 1e-6),
                                 signal_to_noise=snr, height=snr))
    return pd.DataFrame(rows)


def test_estimate_k_recovers_the_constant_deterministically():
    ts = _links()
    a = TE.estimate_k(ts, 100.0)
    assert a["why"] == "measured" and a["k"] == pytest.approx(16.0, abs=1.5)
    assert a["k_lo"] <= a["k"] <= a["k_hi"] and a["n_spectra"] == 5
    assert TE.estimate_k(ts, 100.0) == a                                       # the same batch, the same record


def test_estimate_k_drops_unisolated_lines_and_needs_three_spectra():
    crowded = _links(neighbour_ppm=50.0)                    # a second peak 50 ppm away: inside one FWHM (100 ppm)
    assert TE.estimate_k(crowded, 100.0)["k"] is None
    assert TE.estimate_k(crowded, 20.0)["k"] == pytest.approx(16.0, abs=1.5)   # narrower lines: isolated again
    two = _links(n_spec=2)
    rec = TE.estimate_k(two, 100.0)
    assert rec["k"] is None and "spectra" in rec["why"]


def test_snr_tracks_height():
    ts = _links()
    assert TE.snr_tracks_height(ts)[0]
    ts = ts.assign(signal_to_noise=np.random.default_rng(0).uniform(1, 10, len(ts)))
    assert not TE.snr_tracks_height(ts)[0]


# --------------------------------------------------------------------------- s_ion and the model
def _axis_info(self_sigma=1.2):
    applied = {"model": "self-calibrated tof3", "a": 0.0, "first": 100.0, "last": 400.0, "growth": 0.03,
               "scope": "self-calibrated", "self_sigma": self_sigma, "self_cal": [[200.0, 0.1], [300.0, -0.1]]}
    return {"applied": True, "tof_axis": {"fitted": True, "applied": applied}}


def test_build_needs_k_an_applied_axis_and_a_real_snr_column():
    k = {"k": 18.0, "k_lo": 17.0, "k_hi": 19.0, "why": "measured"}
    model, rec = TE.build(k, _axis_info())
    assert model["s_ion"] == 1.2 and rec["s_ion_source"] == TE.SOURCE_SELF and model["cap"] == TE.SIGMA_CAP_PPM
    assert model["snr_min"] == pytest.approx((18.0 / (2.0 * TE.SIGMA_CAP_PPM)) ** 2, rel=1e-3)
    assert TE.build({"k": None, "why": "x"}, _axis_info())[0] is None
    assert TE.build(k, {"applied": False})[0] is None
    m, r = TE.build(k, _axis_info(), snr_ok=False)
    assert m is None and "track height" in r["why"]


def test_reference_loo_fallback():
    m = np.array([110.0, 130.0, 150.0, 170.0, 190.0, 210.0, 230.0])
    y = np.array([1.0, 1.3, 0.8, 1.1, 0.9, 1.2, 1.0])
    t = pd.DataFrame({"mz_theory": m, "offset_ppm": y, "sigma_ppm": 0.5, "tof_axis_kept": True})
    s, n = TE.reference_loo(t, {"model": "constant"})
    assert n == 7 and 0.05 < s < 0.6
    info = {"applied": True, "tof_axis": {"fitted": True, "applied": {"model": "constant", "first": 110.0,
                                                                       "last": 230.0, "growth": 0.03}}}
    model, rec = TE.build({"k": 18.0, "why": "measured"}, info, t)
    assert model["s_ion"] == pytest.approx(s) and rec["s_ion_source"] == TE.SOURCE_REF
    assert TE.reference_loo(t.iloc[:3], {"model": "constant"})[0] is None


# --------------------------------------------------------------------------- the gate readers
def _ledger(snr=40.0):
    led = L.new_ledger(pd.DataFrame({"peak_id": ["a", "b", "p", "c13"],
                                     "mz": [250.0, 300.0, 350.0, 351.00335],
                                     "height": [1.0, 5.0, 100.0, 11.0],
                                     "signal_to_noise": [snr, 400.0, 2000.0, 200.0]}))
    L.commit_assignment(led, "a", neutral_formula="C9H14O7", adduct="[M+NO3]-", ion_score=0.72, ppm_error=2.5,
                        pass_no=1, method="cheminfo+grid", confidence="Low", commentary="weak, 2.5 ppm off")
    L.commit_assignment(led, "p", neutral_formula="C10H16O8", adduct="[M+NO3]-", ion_formula="C10H16NO11-",
                        ion_score=0.95, ppm_error=0.1, pass_no=1, method="cheminfo+grid", confidence="Good",
                        commentary="bright parent")
    L.commit_assignment(led, "c13", neutral_formula="C14H8O6", adduct="[M+NO3]-", ion_score=0.72, ppm_error=2.5,
                        pass_no=1, method="cheminfo+grid", confidence="Low", commentary="on the parent's 13C line")
    return led


def test_audit_keeps_a_weak_reading_at_its_own_precision_on_tof_only():
    led = _ledger()
    P.audit_mass_gate(led, _cfg(), log=lambda *a: None)
    assert L.role_of(led, "a") == L.ROLE_M0                      # 2.5 ppm at S/N 40: z 1.25 on TOF
    led = _ledger()
    P.audit_mass_gate(led, _cfg("orbitrap"), log=lambda *a: None)
    assert L.role_of(led, "a") == L.ROLE_UNEXPLAINED             # z 2.5 at the calibrated sigma


def test_a_committed_parents_13c_line_is_never_restored_by_the_wider_band():
    led = _ledger()
    cfg = _cfg()
    assert PC.iso_line_of_committed(led, 351.00335, 11.0, exclude="c13")
    assert PC.peak_snr(led, "c13", cfg) is None and PC.peak_snr(led, "a", cfg) == 40.0
    P.audit_mass_gate(led, cfg, log=lambda *a: None)
    assert L.role_of(led, "c13") == L.ROLE_UNEXPLAINED           # judged at the calibrated sigma: cleared
    assert PC.peak_snr(led, "a", _cfg("orbitrap")) is None       # no lookup off a TOF model


def test_pass4_acceptance_reads_the_snr():
    cfg = _cfg()
    assert R._accept(0.8, 2.5, False, cfg, 250.0, 40.0)[0]
    assert not R._accept(0.8, 2.5, False, cfg, 250.0, None)[0]
    assert not R._accept(0.8, 2.5, False, _cfg("orbitrap"), 250.0, 40.0)[0]


def _arb(pid="a", ppm=2.5):
    return {"winners": pd.DataFrame([{"peak_id": pid, "neutral": "C9H14O7", "ion_formula": "C9H14NO10-",
                                      "adduct": "[M+NO3]-", "ion_score": 0.72, "compound_score": 0.72,
                                      "raw_score": 0.72, "eff_score": 0.72, "ppm_error": ppm, "n_iso": 0,
                                      "tied": False, "alternatives": [], "sample_peak_mz": 250.0}]),
            "iso_children": pd.DataFrame()}


def test_commit_gate_and_the_series_band_on_tof():
    def fresh():
        return L.new_ledger(pd.DataFrame({"peak_id": ["a"], "mz": [250.0], "height": [1.0],
                                          "signal_to_noise": [40.0]}))
    led = fresh()
    s = P.commit_winners(led, _arb(), pass_no=2, method="cheminfo+grid", context="clean-chamber", cfg=_cfg(),
                         lock=False, min_raw_score=0.5)
    assert L.role_of(led, "a") == L.ROLE_M0, s                   # z 1.25 at S/N 40
    led = fresh()
    P.commit_winners(led, _arb(), pass_no=2, method="cheminfo+grid", context="clean-chamber",
                     cfg=_cfg("orbitrap"), lock=False, min_raw_score=0.5)
    assert L.role_of(led, "a") == L.ROLE_UNEXPLAINED             # z 2.5, no pattern
    # a series proposal buys the 2..4 sigma band off a TOF model; with the model it must sit inside 2 sigma
    led = fresh().assign(signal_to_noise=1e6)
    P.commit_winners(led, _arb(ppm=3.5), pass_no=2, method="gka-series", context="clean-chamber",
                     cfg=_cfg(), lock=False, min_raw_score=0.5)
    assert L.role_of(led, "a") == L.ROLE_UNEXPLAINED             # z 3.5 at sigma 1.0: refused on the TOF model
    led = fresh().assign(signal_to_noise=1e6)
    P.commit_winners(led, _arb(ppm=3.5), pass_no=2, method="gka-series", context="clean-chamber",
                     cfg=_cfg("tof", None), lock=False, min_raw_score=0.5)
    assert L.role_of(led, "a") == L.ROLE_M0                      # no model: the band as before


def test_speculative_residual_demotion_reads_the_same_sigma():
    from peaky.assignment import cleanup as CL
    led = L.new_ledger(pd.DataFrame({"peak_id": ["a"], "mz": [250.0], "height": [1.0], "signal_to_noise": [40.0]}))
    L.commit_assignment(led, "a", neutral_formula="C9H14O7", adduct="[M+NO3]-", ion_score=0.8, ppm_error=2.5,
                        pass_no=4, method="residual:deep-series", confidence="Low", commentary="pass 4")
    led["tier"] = "Assigned"
    CL.demote_speculative_residual(led, _cfg(), log=lambda *a: None)
    assert led.loc[0, "tier"] == "Assigned"
    CL.demote_speculative_residual(led, _cfg("orbitrap"), log=lambda *a: None)
    assert led.loc[0, "tier"] == "Candidate"


def test_a_strong_chain_commit_keeps_the_pattern_band_on_tof():
    """The audit never clears a High / Good row, so on a TOF model a series proposal graded Good keeps the 2..4-sigma
    band in commit_winners (passes.chain_buys_band); a weak one does not."""
    cfg = _cfg(model=dict(MODEL, s_ion=0.3), sigma=0.5)           # the band at the calibrated 0.5 ppm
    def fresh():
        return L.new_ledger(pd.DataFrame({"peak_id": ["a"], "mz": [250.0], "height": [1.0],
                                          "signal_to_noise": [1e6]}))
    strong = _arb(ppm=1.5)
    strong["winners"].loc[0, ["raw_score", "ion_score", "compound_score", "eff_score"]] = 0.95
    assert PC.chain_buys_band(cfg, 0.95, 1.5, 0, False, 250.0)
    assert not PC.chain_buys_band(cfg, 0.72, 1.5, 0, False, 250.0)
    assert PC.chain_buys_band(_cfg("orbitrap"), 0.55, 9.0, 0, False, 250.0)        # off a TOF model: always
    led = fresh()
    P.commit_winners(led, strong, pass_no=2, method="gka-series", context="clean-chamber", cfg=cfg,
                     lock=False, min_raw_score=0.5)
    assert L.role_of(led, "a") == L.ROLE_M0                      # z 3.0, Good: the band kept
    led = fresh()
    P.commit_winners(led, _arb(ppm=1.5), pass_no=2, method="gka-series", context="clean-chamber", cfg=cfg,
                     lock=False, min_raw_score=0.5)
    assert L.role_of(led, "a") == L.ROLE_UNEXPLAINED             # z 3.0, Low: refused, as the audit would clear it


def _series_ledger():
    from peaky.chem import chemistry as C
    mz = C.ion_mz("C10H16O5", "[M-H]-")
    led = L.new_ledger(pd.DataFrame({"peak_id": ["A1", "A2", "S1"],
                                     "mz": [C.ion_mz("C10H16O4", "[M-H]-"), C.ion_mz("C10H16O6", "[M-H]-"), mz],
                                     "height": [1e5, 1e5, 2e3], "signal_to_noise": [5e4, 5e4, 1e6]}))
    for pid, f in (("A1", "C10H16O4"), ("A2", "C10H16O6")):
        L.commit_assignment(led, pid, neutral_formula=f, adduct="[M-H]-", ion_score=0.97, pass_no=1, method="x",
                            confidence="High", commentary="anchor")
    return led, mz


@pytest.mark.parametrize("klass,model,score,committed", [
    ("tof", None, 0.75, 1),          # no model: two supporting anchors buy the band, as before
    ("tof", MODEL, 0.75, 0),         # the model: a weak deep-series commit at z 2.3 is one the audit clears
    ("tof", MODEL, 0.85, 0),         # Good needs |ppm| <= 2 x cfg.ppm: 2.3 ppm grades Low -- refused
    ("orbitrap", MODEL, 0.75, 1),    # off a TOF the model is never read
])
def test_pass4_deep_series_buys_the_band_only_where_the_audit_keeps_it(klass, model, score, committed):
    from peaky.chem import contexts as X
    led, mz = _series_ledger()

    def scorer(client, sample_id, formulas, *, mechanism_ids=None, **kw):
        if "C10H16O5" not in formulas:
            return pd.DataFrame()
        ion = "C10H15O5-"
        return pd.DataFrame([dict(compound_formula="C10H16O5", compound_score=score, compound_category=2,
                                  ion_formula=ion, ion_score=score, ion_category=2, mechanism_id="m",
                                  isotope_formula=ion, iso_label="M0", is_base=True, theo_mz=mz, rel_abundance=1.0,
                                  iso_score=0.9, iso_category=2, sample_peak_id="S1", sample_peak_mz=mz,
                                  sample_peak_intensity=2e3, ppm_error=2.3, abundance_error=0.0)])
    cfg = _cfg(klass, model)
    cfg.height_cutoff_cps = 100
    out = R.stage_b_series(None, "SID", led, X.get_context("ambient-air"), cfg, ["[M-H]-"], reagent="Br",
                           score_fn=scorer, log=lambda *_: None)
    assert out["committed"] == committed, out


def test_reading_sigma_is_the_gates_on_tof_and_the_constant_elsewhere():
    led = _ledger()
    orb = _cfg("orbitrap")
    orb.cal_a, orb.cal_b, orb.cal_sigma_trend = 0.0, 0.1, 0.4          # a fitted trend: the reader keeps its base
    assert PC.reading_sigma(orb, 1.0, 250.0, led, "a") == 1.0
    assert PC.reading_sigma(_cfg("tof", None), 0.7, 250.0, led, "a") == 0.7
    tof = _cfg()
    assert PC.reading_sigma(tof, 1.0, 250.0, led, "a") == pytest.approx(PC.cal_sigma_at(tof, 250.0, 40.0))
    assert PC.reading_sigma(tof, 1.0, 351.00335, led, "c13") == 1.0      # the 13C-line guard


@pytest.mark.parametrize("klass,model,recovered", [("tof", MODEL, 1), ("tof", None, 0), ("orbitrap", MODEL, 0)])
def test_the_halogen_isotope_recovery_reads_the_gates_sigma(klass, model, recovered):
    from peaky.assignment import cleanup as CU
    from peaky.chem import chemistry as C
    from peaky.chem import contexts as X
    mz = C.neutral_mass("C5H10O3") + C.ADDUCT_SHIFTS["[M+Br]-"]
    led = L.new_ledger(pd.DataFrame([("p", mz, 1.0e4, 100.0), ("twin", mz + CU.BR, 9.6e3, 96.0),
                                     ("noise", 150.0, 5e3, 50.0)],
                                    columns=["peak_id", "mz", "height", "signal_to_noise"]))

    def score(client, sid, formulas, *, allow_partial=True, mechanism_ids=None):
        return pd.DataFrame([{"ion_formula": "C5H10BrO3-", "ion_score": 0.74, "ppm_error": -1.5,
                              "sample_peak_id": "p", "sample_peak_mz": mz, "sample_peak_intensity": 1.0e4}]
                            if "C5H10O3" in formulas else [])
    cfg = _cfg(klass, model, sigma=0.3)
    cfg.height_cutoff_cps, cfg.mechanism_ids = 10.0, None
    out = CU.recover_isotope_gated(None, "S", led, X.get_context("ambient-air"), cfg, score_fn=score,
                                   log=lambda *a: None)
    assert out["recovered"] == recovered                         # z 5 at 0.3 ppm; z 0.8 at S/N 100 on the model


def test_the_arbitration_penalty_reads_the_ledgers_snr_and_the_13c_guard():
    """With the ledger the off-trend penalty uses the gate's S/N (peak_snr), so a committed M0's 13C line read as an
    M0 is penalised at the calibrated sigma; without the ledger the scorer's sample_peak_snr; off a TOF never."""
    led = _ledger()
    def scored(pid, mz):
        ion = "C14H8NO9-"
        return pd.DataFrame([dict(compound_formula="C14H8O6", compound_score=0.72, ion_formula=ion,
                                  ion_score=0.72, mechanism_id="[M+NO3]-", isotope_formula=ion, iso_label="M0",
                                  is_base=True, theo_mz=mz, rel_abundance=1.0, iso_score=0.9, sample_peak_id=pid,
                                  sample_peak_mz=mz, sample_peak_intensity=11.0, sample_peak_snr=200.0,
                                  ppm_error=3.5, abundance_error=0.0)])
    def pen(cfg, pid, mz, ledger):
        w = P.arbitrate(scored(pid, mz), cfg, ledger=ledger)["winners"]
        return float(w.iloc[0]["eff_score"]) if len(w) else None
    tof = _cfg()
    guarded = pen(tof, "c13", 351.00335, led)                    # the 13C line: z 3.5 at sigma 1 -> penalised
    free = pen(tof, "c13", 351.00335, None)                      # the scorer's S/N 200: sigma 1.6 -> z 2.2
    assert guarded is not None and free is not None and guarded < free
    assert pen(_cfg("orbitrap"), "c13", 351.00335, led) == pytest.approx(guarded)


def test_a_poisson_fallback_sample_scores_without_the_model():
    from peaky.io import io_mascope as IO
    IO.set_tof_error("S-pois", MODEL)
    IO.set_tof_error("S-col", MODEL)
    saved = dict(IO._SCORING_CACHE)
    try:
        IO._SCORING_CACHE["S-pois"] = (None, {"snr_source": IO.SNR_SOURCE_POISSON})
        IO._SCORING_CACHE["S-col"] = (None, {"snr_source": IO.SNR_SOURCE_SERVER})
        assert IO._tof_error_for_scoring("S-pois") is None
        assert IO._tof_error_for_scoring("S-col") == MODEL
        assert IO._tof_error_for_scoring("S-none") is None
    finally:
        IO._SCORING_CACHE.clear()
        IO._SCORING_CACHE.update(saved)
        IO.set_tof_error("S-pois", None)
        IO.set_tof_error("S-col", None)


# --------------------------------------------------------------------------- the batch wiring
class _RP:
    def fwhm(self, m):
        return m * 100e-6                                        # 100 ppm lines


def test_the_batch_stamps_a_model_on_a_tof_batch_only():
    from peaky.batch import assign_batch as AB
    ts = _links(k=18.0)
    k = TE.estimate_k(ts, 100.0)
    assert k["k"] is not None
    orb = _cfg("orbitrap", None)
    assert AB._tof_error_model(orb, ts, _axis_info(), None, _RP(), lambda *a: None) is None
    assert orb.tof_error is None                                 # untouched: no key, no model
    unk = _cfg(None, None)
    assert AB._tof_error_model(unk, ts, _axis_info(), None, _RP(), lambda *a: None) is None
    tof = _cfg("tof", None)
    rec = AB._tof_error_model(tof, ts, _axis_info(), None, _RP(), lambda *a: None)
    assert rec["why"] == "built" and tof.tof_error is not None
    assert tof.tof_error["cap"] == pytest.approx(2.0) and tof.tof_error["k"] == pytest.approx(k["k"])
    bad = _cfg("tof", dict(MODEL))                               # an S/N column that does not track height
    rec = AB._tof_error_model(bad, ts.assign(signal_to_noise=np.random.default_rng(0).uniform(1, 10, len(ts))),
                              _axis_info(), None, _RP(), lambda *a: None)
    assert bad.tof_error is None and "track height" in rec["why"]
