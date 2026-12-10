"""Post-merge rules: the stamped-series budget, the unassigned traces, the noise curve and the
ratio test (synthetic series only)."""
import numpy as np
import pandas as pd
import pytest

from peaky.batch import budget_ts as BT
from peaky.batch import ratiotest as RT
from peaky.batch import r3 as R3
from peaky.chem.resolution import Resolution

RNG = np.random.default_rng(7)
N = 600                                        # spectra
HOURS = np.arange(N) / 10.0                    # 10 spectra per hour, 60 hours


def _curve(a=1.0, b=0.01):
    return RT.NoiseCurve(a=a, b=b)


def _noisy(h_true, a=1.0, b=0.01, rng=RNG):
    """Log-normal measurement noise with the curve's per-line variance."""
    var = a ** 2 / h_true + 0.5 * b ** 2
    return h_true * 10 ** (rng.normal(0, np.sqrt(var)))


def _varying_parent(lo=2e3, hi=2e5, rng=RNG):
    # a slow diel-like swing over two decades plus a random walk
    t = HOURS
    base = np.log10(lo) + (np.log10(hi) - np.log10(lo)) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 24))
    return 10 ** (base + np.cumsum(rng.normal(0, 0.01, N)))


# ---- the ratio test --------------------------------------------------------------------

def test_exact_multiple_passes():
    hp_true = _varying_parent()
    hp, hl = _noisy(hp_true), _noisy(0.05 * hp_true)
    st = RT.proportional(hl, hp, HOURS, _curve(), RT.Tolerance(beta=0.1, f=3.0))
    assert st["verdict"] == RT.PASS
    assert abs(st["beta"] - 1) < 0.05
    assert st["k"] == pytest.approx(0.05, rel=0.05)


def test_independent_line_fails():
    hp_true = _varying_parent()
    other = _varying_parent(lo=1e3, hi=1e4)[::-1]
    st = RT.proportional(_noisy(other), _noisy(hp_true), HOURS, _curve(), RT.Tolerance(beta=0.1, f=3.0))
    assert st["verdict"] == RT.FAIL


def test_flat_parent_is_untestable():
    hp_true = np.full(N, 5e4)
    hp, hl = _noisy(hp_true), _noisy(0.05 * hp_true)
    st = RT.proportional(hl, hp, HOURS, _curve(), RT.Tolerance())
    assert st["verdict"] == RT.UNTESTABLE


def test_power_three_halves_fails_and_power_law_passes():
    hp_true = _varying_parent(lo=1e3, hi=1e5)
    hl_true = 1e-4 * hp_true ** 1.5
    hp, hl = _noisy(hp_true), _noisy(hl_true)
    tol = RT.Tolerance(beta=0.1, f=3.0)
    assert RT.proportional(hl, hp, HOURS, _curve(), tol)["verdict"] == RT.FAIL
    pl = RT.power_law(hl, hp, HOURS, _curve(), tol, beta_range=(1.0, 9.0))
    assert pl["verdict"] == RT.PASS
    assert pl["beta"] == pytest.approx(1.5, abs=0.05)


def test_eiv_correction_undoes_regression_dilution():
    """A parent whose own noise is a large share of its variance: plain OLS dilutes the
    slope toward 0; the EIV-corrected beta stays at 1."""
    rng = np.random.default_rng(11)
    a = 3.0
    hp_true = 10 ** (4 + 0.05 * np.sin(2 * np.pi * HOURS / 24))      # +-12 % swing
    hp, hl = _noisy(hp_true, a=a, rng=rng), _noisy(0.5 * hp_true, a=a, rng=rng)
    x, y = np.log10(hp), np.log10(hl)
    ols = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    st = RT.statistics(hl, hp, HOURS, _curve(a=a))
    assert ols < 0.9
    assert abs(st["beta"] - 1) < abs(ols - 1)


def test_common_mode_removed_makes_shared_drift_untestable():
    """Two unrelated flat lines that only share the instrument's sensitivity drift hold a
    constant ratio; read after the common mode, the parent has no own variation."""
    drift = 10 ** (0.5 * np.sin(2 * np.pi * HOURS / 24))
    hp, hl = _noisy(2e4 * drift), _noisy(1e4 * drift)
    cm = np.log10(drift)
    tol = RT.Tolerance(beta=0.1, f=3.0)
    assert RT.proportional(hl, hp, HOURS, _curve(), tol)["verdict"] == RT.PASS
    assert RT.proportional(hl, hp, HOURS, _curve(), tol, common=cm)["verdict"] == RT.UNTESTABLE


def test_hourly_structure_fails_a_drifting_ratio():
    hp_true = _varying_parent()
    ratio = 0.05 * 10 ** (0.15 * np.sin(2 * np.pi * HOURS / 7.3))   # the ratio wanders by hours
    hp, hl = _noisy(hp_true), _noisy(ratio * hp_true)
    st = RT.statistics(hl, hp, HOURS, _curve())
    assert st["f_hour"] > 5
    assert RT.verdict(st, RT.Tolerance(beta=0.5, f=3.0)) == RT.FAIL


def test_too_few_spectra_untestable():
    st = RT.proportional(np.ones(10), np.ones(10), np.arange(10.0), _curve(), RT.Tolerance())
    assert st["verdict"] == RT.UNTESTABLE


def test_calibrate_from_pairs_and_default():
    rows = [{"n": 100, "n_blocks": 20, "beta": 1 + d, "se": 0.02, "reliability": 0.9, "f_hour": 1 + abs(d) * 10}
            for d in np.linspace(-0.2, 0.2, 40)]
    tol = RT.calibrate(rows)
    assert tol.source == "13C pairs"
    assert 0.18 <= tol.beta <= 0.2
    assert RT.calibrate(rows[:5]).source.startswith("default")


# ---- the noise curve -------------------------------------------------------------------

def _pairs(a, b, n_ions=80, n_spec=300, rng=None):
    rng = rng or np.random.default_rng(3)
    rows = []
    for i in range(n_ions):
        h0 = 10 ** rng.uniform(3, 6)
        r = 0.011 * (i % 20 + 1)
        for s in range(n_spec):
            h12 = h0 * 10 ** rng.uniform(-0.5, 0.5)
            h13_true = r * h12
            sd = np.sqrt(a ** 2 / h13_true + b ** 2)
            rows.append((s, f"ion{i}", h12, h13_true * 10 ** rng.normal(0, sd)))
    return pd.DataFrame(rows, columns=["spec", "ion", "h12", "h13"])


def test_noise_curve_recovers_a_and_b():
    c = RT.noise_curve(_pairs(a=1.5, b=0.02))
    assert c.source == "fit"
    assert c.a == pytest.approx(1.5, rel=0.15)
    assert c.b == pytest.approx(0.02, rel=0.15)
    assert c.flag is None


def test_noise_curve_falls_back_with_few_ions_and_flags():
    c = RT.noise_curve(_pairs(a=1.5, b=0.02, n_ions=3), height_sn=(np.full(10, 1e4), np.full(10, 100.0)))
    assert c.source == "fallback"
    assert c.b == RT.FALLBACK_B
    assert "fallback" in c.flag
    assert c.a == pytest.approx(np.sqrt(1e4 / 1e4) / np.log(10), rel=1e-6)


# ---- the 13C pairs, the budget and the traces ------------------------------------------

def _stamp():
    """Two spectra-sets: one committed ion with its 13C line, one unknown persistent trace,
    one unknown line at the 13C slot of an ion held by another reading."""
    rows = []
    for s in range(60):
        t = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=10 * s)
        rows += [
            {"sample_item_id": f"s{s}", "datetime_utc": t, "mz": 200.0, "height": 1e5, "role": "M0",
             "tier": "Assigned", "ion_formula": "C10H16O4-", "iso_label": None, "signal_to_noise": 500.0},
            {"sample_item_id": f"s{s}", "datetime_utc": t, "mz": 201.003355, "height": 1.1e4, "role": None,
             "tier": None, "ion_formula": None, "iso_label": None, "signal_to_noise": 50.0},
            {"sample_item_id": f"s{s}", "datetime_utc": t, "mz": 150.0 + 1e-5 * (s % 3), "height": 3e3,
             "role": None, "tier": None, "ion_formula": None, "iso_label": None, "signal_to_noise": 10.0},
            {"sample_item_id": f"s{s}", "datetime_utc": t, "mz": 120.0, "height": 2e3, "role": "M0",
             "tier": "Candidate", "ion_formula": "C5H4O4-", "iso_label": None, "signal_to_noise": 10.0},
            {"sample_item_id": f"s{s}", "datetime_utc": t, "mz": 121.003355, "height": 50.0, "role": "reagent",
             "tier": None, "ion_formula": "X-", "iso_label": None, "signal_to_noise": 2.0},
        ]
        if s < 20:      # a rare unknown: not persistent
            rows.append({"sample_item_id": f"s{s}", "datetime_utc": t, "mz": 300.0, "height": 1e3, "role": None,
                         "tier": None, "ion_formula": None, "iso_label": None, "signal_to_noise": 5.0})
    return pd.DataFrame(rows)


def test_c13_pairs_skip_a_slot_owned_by_another_ion():
    ts = _stamp()
    spec, hours = RT.spectrum_index(ts)
    p = RT.c13_pairs(ts, spec, resolution=Resolution.from_r(150000))
    assert set(p.ion) == {"C10H16O4-"}
    assert len(p) == 60
    assert p.h13.iloc[0] == pytest.approx(1.1e4)


def test_budget_role_only_and_origin_split():
    ts = _stamp()
    b = BT.table(ts).set_index("class")
    assert b.loc["M0 Assigned", "peaks"] == 60
    assert b.loc["M0 Candidate", "peaks"] == 60
    assert b.loc["reagent", "peaks"] == 60
    assert b.loc["unassigned", "peaks"] == 60 + 60 + 20
    assert b.peak_share.sum() == pytest.approx(1.0)
    ts["origin"] = None
    ts["origin_basis"] = None
    sel = ts.mz.between(149.9, 150.1)
    ts.loc[sel, "origin"] = "artefact"
    ts.loc[sel, "origin_basis"] = "side band"
    b2 = BT.table(ts).set_index("class")
    assert b2.loc["artefact / side band", "peaks"] == 60
    assert b2.loc["unassigned", "peaks"] == 80


def test_trace_join_at_half_fwhm():
    res = Resolution.from_r(100000)              # FWHM(200) = 2 mDa -> half = 1 mDa
    mz = np.sort(np.r_[200.0 + RNG.normal(0, 5e-5, 200), 200.0015 + RNG.normal(0, 5e-5, 200)])
    tid = BT.trace_ids(mz, resolution=res)
    assert len(np.unique(tid)) == 2              # 1.5 mDa apart: two lines
    tid3 = BT.trace_ids(mz, resolution=None)     # 3 ppm = 0.6 mDa gap rule: also two here
    assert len(np.unique(tid3)) == 2


def test_persistent_unknowns_presence_and_covary():
    ts = _stamp()
    spec, hours = RT.spectrum_index(ts)
    pu = BT.persistent_unknowns(ts, spec, hours, resolution=Resolution.from_r(150000))
    assert sorted(np.round(pu.mz, 3)) == [150.0, 201.003]       # 300.0 is in 1/3 of the spectra
    assert (pu.presence == 1.0).all()


def test_r3_measure_record_changes_nothing():
    ts = _stamp()
    before = ts.copy()
    m = R3.measure(ts, Resolution.from_r(150000))
    pd.testing.assert_frame_equal(ts, before)
    assert m["record"]["n_persistent_unknowns"] == 2
    assert m["record"]["unassigned_peak_share"] == pytest.approx(140 / len(ts))


# ---- the batch hook ---------------------------------------------------------------------

def test_the_batch_writes_the_r3_tables_and_keeps_its_merged_ledger(tmp_path, monkeypatch):
    """The end-of-run hook writes the three tables and the summary record; the merged ledger
    stays byte-identical to the golden the parent commit wrote."""
    import json
    from pathlib import Path
    from tests.test_evidence_outputs import _run_batch
    _run_batch(tmp_path, monkeypatch)
    for f in ("budget_ts.csv", "unassigned_traces.csv", "ratio_calibration.csv", "nonanalyte_ions.csv"):
        assert (tmp_path / "tables" / f).exists()
    s = json.load(open(tmp_path / "tables" / "r3_record.json"))
    assert s["n_spectra"] > 0 and "noise" in s
    b = pd.read_csv(tmp_path / "tables" / "budget_ts.csv")
    assert b.peak_share.sum() == pytest.approx(1.0)
    golden = Path(__file__).parent / "fixtures" / "unidentified" / "merged_ledger_evidence_batch.csv"
    assert (tmp_path / "merged_ledger.csv").read_bytes() == golden.read_bytes()
