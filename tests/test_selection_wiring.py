"""The selection's width model wired through assign_batch.run.

tests/test_observables.py covers the stages one by one. This file covers what only a
run shows: the model `run` measures (here declared: R ~ 8 000, a TOF) reaches the
cover, the episode stage, the episode row flag and both residual calls; the records
in batch_summary say which unit each stage counted in; residual_bins.csv keys
`covered_by` on the observable and keeps `bin` a 6 ppm bin; an implausible model
(R(200) = 323) falls back to bins and is flagged. Synthetic batch, stubbed assign
and IO, no network.

The batch (17 spectra, 10 min apart): background ions everywhere; an ion at m/z 152
in every spectrum, its centroid jittering over five 6 ppm bins (one observable);
three exclusive 20-ion blocks held by pairs a_i / b_i (the cover takes a0, a1, a2 at
k_max 3); a plume ion E at m/z 450 in three consecutive spectra e0-e2 read at -20 /
0 / +20 ppm (three bins in one spectrum each -> no episode; one observable in three
-> an episode); an ion R at m/z 400 in z1 (-10 ppm) and z2 (+10 ppm) only (two bins
of prevalence 1, gated out; one observable of prevalence 2 -> the residual stage's
only target)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky.assignment import assign as A  # noqa: E402
from peaky.assignment import ledger as L  # noqa: E402
from peaky.assignment import tiers as T  # noqa: E402
from peaky.batch import assign_batch as AB  # noqa: E402
from peaky.batch import sampling as SS  # noqa: E402
from peaky.batch import timeseries as TS  # noqa: E402
from peaky.chem import chemistry as C  # noqa: E402
from peaky.chem.resolution import Resolution  # noqa: E402
from peaky.io import io_mascope as IO  # noqa: E402

R_TOF = 8000.0
F = "C10H16O5"
T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
JIT = [-13.0, -6.5, 0.0, 6.5, 13.0]
E_READ = {"e0": (-20.0, 6000.0), "e1": (0.0, 600.0), "e2": (20.0, 600.0)}
R_READ = {"z1": (-10.0, 5000.0), "z2": (10.0, 3000.0)}
ORDER = ["a0", "b0", "a1", "b1", "a2", "b2", "f0", "f1", "e0", "e1", "e2", "f2", "f3", "z1", "f4", "z2", "f5"]


def _ppm(m, p):
    return m * (1 + p * 1e-6)


def _batch():
    rows = []
    for i, sid in enumerate(ORDER):
        t = T0 + pd.Timedelta(minutes=10 * i)
        mzh = [(105.0 + 10.0 * k, 1000.0) for k in range(10)]            # background
        mzh.append((_ppm(152.0, JIT[i % 5]), 2000.0))                    # the jittering ion
        mzh += [(600.0 + 3.0 * k, 10.0) for k in range(30)]              # faint rows: edge = 10
        if sid[0] in "ab":
            blk = int(sid[1])
            mzh += [(300.0 + 25.0 * blk + k, 1000.0) for k in range(20)]
        if sid in E_READ:
            mzh.append((_ppm(450.0, E_READ[sid][0]), E_READ[sid][1]))
        if sid in R_READ:
            mzh.append((_ppm(400.0, R_READ[sid][0]), R_READ[sid][1]))
        rows += [dict(sample_item_id=sid, sample_item_name=f"n_{sid}", datetime_utc=t, mz=float(m),
                      height=float(h), peak_id=f"{sid}_{j}", signal_to_noise=float(h) / 2.0)
                 for j, (m, h) in enumerate(mzh)]
    return pd.DataFrame(rows)


PK = _batch()
E_FAR = _ppm(450.0, 20.0)       # a synthetic ledger row (no peak id) on E's +20 ppm reading


def _with_comb(pk):
    """`pk` plus, in every spectrum, a crowded stretch at m/z 500-520 whose picks sit 0.5-1.5
    HWHM apart at R 2 000 (a plausible TOF): for a model at R 2 000 the resolution hole is full."""
    rng = np.random.default_rng(77)
    extra = []
    for sid in ORDER:
        sub = pk[pk["sample_item_id"] == sid]
        m, j = 500.0, 0
        while m < 520.0:
            extra.append(dict(sample_item_id=sid, sample_item_name=f"n_{sid}",
                              datetime_utc=sub["datetime_utc"].iloc[0], mz=m, height=800.0,
                              peak_id=f"{sid}_c{j}", signal_to_noise=400.0))
            m += 0.5 * m / 2000.0 * rng.uniform(0.5, 1.5)
            j += 1
    return pd.concat([pk, pd.DataFrame(extra)], ignore_index=True)


_CUR = {"pk": PK}               # the table the stubbed IO and assign serve


def _fake_assign(sid, context="ambient-air", **kw):
    """assign.run stand-in: the file's own peaks (with their server peak ids), one
    committed M0, and in the episode files one synthetic row without a peak id."""
    PK = _CUR["pk"]
    sub = PK[PK["sample_item_id"] == sid]
    tab = pd.concat([pd.DataFrame([("p1", C.ion_mz(F, "[M-H]-"), 1.0e5)], columns=["peak_id", "mz", "height"]),
                     sub[["peak_id", "mz", "height"]]], ignore_index=True)
    led = L.new_ledger(tab)
    if sid in E_READ:
        extra = L.new_ledger(pd.DataFrame({"peak_id": [np.nan], "mz": [E_FAR], "height": [50.0]}))
        led = pd.concat([led, extra], ignore_index=True)
    L.commit_assignment(led, "p1", neutral_formula=F, adduct="[M-H]-", ion_formula="C10H15O5-",
                        ion_score=0.9, compound_score=0.9, ppm_error=0.1, pass_no=1,
                        method="cheminfo+grid", confidence="High", commentary="stub")
    T.apply_tiers(led)
    return {"ledger": led, "stats": {"noise_edge_cps": 10.0, "height_gate_cps": 10.0,
                                     "degeneracy_cal": {"mu": 0.0, "sigma": 3.0}},
            "plausibility_audit": [], "summaries": {}, "problems": []}


@pytest.fixture
def run_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks",
                        lambda client, sid, use_cache=True: _CUR["pk"][_CUR["pk"]["sample_item_id"] == sid])
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", _fake_assign)

    def _run(resolving_power, name, pk=None, **kw):
        pk = PK if pk is None else pk
        _CUR["pk"] = pk
        d = tmp_path / name
        d.mkdir()
        try:
            AB.run(peaks=pk, ts_peaks=pk, reagent="Br", batch="wiring batch", out_dir=str(d),
                   k_min=2, k_max=3, min_gain=0.0, n_jobs=1, resolving_power=resolving_power,
                   log=lambda *a: None, **kw)
        finally:
            _CUR["pk"] = PK
        summ = json.load(open(d / "batch_summary.json"))
        return d, summ
    return _run


def test_a_measured_tof_model_reaches_every_selection_stage(run_batch):
    d, summ = run_batch(R_TOF, "tof")
    sel = summ["selection"]
    rp = Resolution.from_r(R_TOF)
    # the cover counted observables (the jittering ion is ONE unit, not five)
    expect = SS.select_cover_samples(PK, k_min=2, k_max=3, min_gain=0.0, resolution=rp).attrs["selection"]
    assert sel["unit"] == "observable" and sel["n_bins"] == expect["n_bins"]
    assert sel["n_bins"] < SS.select_cover_samples(PK, k_min=2, k_max=3, min_gain=0.0).attrs["selection"]["n_bins"]
    assert sel["width_model"]["trusted"] and "width_model_untrusted" not in sel
    # the episode stage found E (one observable in three spectra) and assigned its files
    ep = sel["episodes"]
    assert ep["unit"] == "observable" and ep["n_episodic_bins"] == 1
    assert {"e0", "e1", "e2"} <= set(summ["sample_ids"])
    # the residual stage targeted R (one observable, prevalence 2) and assigned z1 for it
    r = sel["residual"]
    assert r["unit"] == "observable" and r["n_bins_residual"] == 1 and r["sample_ids"] == ["z1"]
    assert sel["units"] == {"cover": "observable", "episodes": "observable", "residual": "observable"}
    # the brightness record rides in the selection block (the scorer's S/N, per sample)
    assert sel["brightness"]["source"] == SS.BRIGHT_SOURCE_SERVER
    assert sel["brightness"]["n_rows"] == len(PK)


def test_residual_bins_csv_keys_covered_by_on_the_observable(run_batch):
    d, _summ = run_batch(R_TOF, "tof_csv")
    rb = pd.read_csv(d / "tables" / "residual_bins.csv")
    assert len(rb) == 1 and "observable" in rb.columns
    row = rb.iloc[0]
    assert row["covered_by"] == "z1"
    # `bin` is the 6 ppm bin of build_matrix of R's brightest row (z1's), not the observable id
    b6 = TS.bin_ids(PK, tol_ppm=SS.BATCH_TOL_PPM)
    z1_r = int(np.flatnonzero((PK["sample_item_id"] == "z1").to_numpy()
                              & (np.abs(PK["mz"].to_numpy() - 400.0) < 0.1))[0])
    assert int(row["bin"]) == int(b6[z1_r]) and int(row["bin"]) != int(row["observable"])
    assert row["mz_lo"] == pytest.approx(_ppm(400.0, -10.0)) and row["mz_hi"] == pytest.approx(_ppm(400.0, 10.0))


def test_episode_rows_are_flagged_by_unit_membership(run_batch):
    d, _summ = run_batch(R_TOF, "tof_flags")
    led = pd.read_csv(d / "per_file" / "e0_ledger.csv")
    e_row = led[led["peak_id"] == "e0_41"]                       # E's own reading in e0, by peak id
    assert len(e_row) == 1 and bool(e_row["episode"].iloc[0])
    syn = led[led["peak_id"].isna() & (np.abs(led["mz"] - E_FAR) < 1e-6)]
    # on E's observable (its span over the batch) though ~35 ppm from its centroid: flagged
    assert len(syn) == 1 and bool(syn["episode"].iloc[0])
    assert not led.loc[led["peak_id"] == "p1", "episode"].any()


def test_an_implausible_width_model_falls_back_to_bins_and_is_flagged(run_batch):
    r323 = Resolution(coef=(200 / 323.0) / 200 ** 0.5, exponent=0.5)
    d, summ = run_batch(r323, "r323")
    sel = summ["selection"]
    assert sel["unit"] == "bin"
    assert "outside the plausible tof range" in sel["width_model_untrusted"]
    assert sel["width_model"]["trusted"] is False and sel["width_model"]["r_at_200"] == pytest.approx(323.0, abs=0.5)
    # every stage on bins: E is three one-spectrum bins (no episode), R two one-spectrum bins; the
    # jittering ion's five sub-bins, each in every 5th spectrum, now read as episodic. Under THE
    # COVERAGE RULE a bin bright in ONE spectrum is in the universe (prevalence >= 1): E's three and
    # R's two are residual targets, single-spectrum, each held where it is bright
    assert sel["episodes"]["unit"] == "bin" and sel["episodes"]["n_episodic_bins"] == 5
    assert not any(449 < m < 451 for e in sel["episodes"]["episodes"] for m in e["bins_mz"])
    assert sel["residual"]["unit"] == "bin" and sel["residual"]["n_bins_residual"] == 5
    assert sel["residual"]["by_class"]["single"] == 5 and sel["rule"]["rule_holds"] is True
    assert sel["units"] == {"cover": "bin", "episodes": "bin", "residual": "bin"}
    # the per-file runs keep the model as given (the guard only steers the selection)
    assert summ["resolution"]["coef"] == pytest.approx(r323.coef)


def test_the_guard_reads_the_batchs_own_peaks(run_batch):
    # R 2 000 is inside the plausible TOF range, so only the batch's own spacing can
    # refuse it -- here its crowded stretch fills the resolution hole. The guard must be handed the
    # table; the record (measured quantity and bar) lands in selection.width_model
    pk2 = _with_comb(PK)
    _d, summ = run_batch(2000.0, "comb", pk=pk2)
    sel = summ["selection"]
    wm = sel["width_model"]
    assert sel["unit"] == "bin" and wm["trusted"] is False
    assert "resolution hole" in sel["width_model_untrusted"] and "outside" not in sel["width_model_untrusted"]
    assert wm["hole_ratio"] > wm["hole_max"] == SS.WIDTH_HOLE_MAX and wm["n_hole_ref"] >= SS.WIDTH_HOLE_MIN_PEAKS
    assert wm["n_spectra"] == len(ORDER) and wm["tol_ppm"] == SS.BATCH_TOL_PPM   # the run's tolerance
    # the same batch at its plausible R 8 000: trusted, the hole read and recorded
    _d, summ8 = run_batch(R_TOF, "comb8", pk=pk2)
    wm8 = summ8["selection"]["width_model"]
    assert wm8["trusted"] and summ8["selection"]["unit"] == "observable"
    assert {"hole_ratio", "hole_max", "n_hole_ref", "n_active", "same_spectrum_merge_share"} <= set(wm8)


def test_the_merge_is_handed_the_selections_model(run_batch, monkeypatch):
    # the merge cuts clusters holding two resolved readings of one file by the selection's clump
    # rule (assign_batch.align(resolution=)): run hands it the trusted model, and None when untrusted
    seen = []
    real = AB.align

    def spy(per_file, **kw):
        seen.append(kw.get("resolution"))
        return real(per_file, **kw)
    monkeypatch.setattr(AB, "align", spy)
    run_batch(R_TOF, "merge_tof")
    assert seen and all(r is not None for r in seen)
    assert TS.observable_fwhm(np.array([200.0]), seen[-1])[0] == pytest.approx(200.0 / R_TOF)
    seen.clear()
    r323 = Resolution(coef=(200 / 323.0) / 200 ** 0.5, exponent=0.5)
    run_batch(r323, "merge_r323")
    assert seen and all(r is None for r in seen)


def test_brightness_is_recorded_for_a_callers_own_sample_ids(run_batch):
    # selection.brightness was written on the cover branch only; a pooled run or a
    # caller's own list (sample_ids=) records it too
    _d, summ = run_batch(R_TOF, "given", sample_ids=["a0", "b1"], selection_meta={"method": "given"})
    sel = summ["selection"]
    assert sel["method"] == "given" and sel["brightness"]["n_rows"] == len(PK)
    assert sel["brightness"]["source"] == SS.BRIGHT_SOURCE_SERVER


def test_no_model_is_bins_without_a_flag(run_batch):
    _d, summ = run_batch("none", "none")
    sel = summ["selection"]
    assert sel["unit"] == "bin" and "width_model_untrusted" not in sel
    assert sel["width_model"]["reason"] == "no width model"


def test_trace_first_residual_scope_is_unit_membership():
    # R's observable spans -10..+10 ppm around m/z 400, brightest at -10 ppm (centroid ~ -2.5 ppm).
    # A residual file's M0 read at +10 ppm is ON the unit (kept) though > 6 ppm from the centroid.
    rb = SS.residual_universe(PK, assigned=[s for s in ORDER if s not in R_READ], min_sn=5.0,
                              resolution=Resolution.from_r(R_TOF))
    row = rb[(rb["bin_mz"] > 399) & (rb["bin_mz"] < 401)].iloc[0]
    centre = float(row["bin_mz"])
    plus10 = _ppm(400.0, 10.0)
    assert abs(plus10 - centre) / centre * 1e6 > SS.BATCH_TOL_PPM
    scope = (rb["mz_lo"].to_numpy(), rb["mz_hi"].to_numpy())
    m0 = pd.Series([plus10, _ppm(400.0, -10.0), _ppm(400.0, 40.0), 450.0])
    assert AB._residual_scope_keep(m0, scope, SS.BATCH_TOL_PPM).tolist() == [True, True, False, False]


def _with_bands(pk, skip=("f5",)):
    """`pk` plus, in every spectrum but `skip`, 60 picks over m/z 200-275 (three 25 Th bands of 20)
    whose heights spread two decades and whose S/N tracks them: those spectra the bands decide;
    the skipped one has too few qualifying bands to judge its own column."""
    rng = np.random.default_rng(91)
    extra = []
    for sid in ORDER:
        if sid in skip:
            continue
        t = pk.loc[pk["sample_item_id"] == sid, "datetime_utc"].iloc[0]
        for j in range(60):
            h = float(10 ** rng.uniform(1.0, 3.0))
            extra.append(dict(sample_item_id=sid, sample_item_name=f"n_{sid}", datetime_utc=t,
                              mz=200.0 + 25.0 * (j // 20) + rng.uniform(0.5, 24.5), height=h,
                              peak_id=f"{sid}_w{j}", signal_to_noise=h / 2.0))
    return pd.concat([pk, pd.DataFrame(extra)], ignore_index=True)


def test_the_batch_snr_verdict_reaches_the_per_file_scorer(run_batch, monkeypatch):
    # a file that cannot judge its own S/N column is judged by the batch's banded
    # verdict -- in the brightness record AND in the per-file scorer (io_mascope registry), so
    # selection and scoring agree; the registry is this run's only and is cleared when it returns
    seen = {}

    def spy(sid, context="ambient-air", **kw):
        seen[sid] = IO.batch_snr_verdict(sid)
        return _fake_assign(sid, context=context, **kw)
    monkeypatch.setattr(A, "run", spy)
    pk = _with_bands(PK)
    _d, summ = run_batch(R_TOF, "batch_snr", pk=pk, sample_ids=["a0", "f5"], selection_meta={"method": "given"})
    br = summ["selection"]["brightness"]
    assert br["decided_by"]["band"] == len(ORDER) - 1 and br["decided_by"]["batch"] == 1
    bv = br["batch_verdict"]
    assert bv["source"] == SS.BRIGHT_SOURCE_SERVER and bv["n_samples"] == len(ORDER) - 1
    assert seen["f5"] == bv and seen["a0"] == bv              # registered for the run's samples
    assert IO.batch_snr_verdict("f5") is None                 # ... and cleared when it returned


def test_the_worker_gets_the_batch_snr_verdict():
    bv = {"source": "server", "spearman": 0.8, "n_samples": 5}
    try:
        AB._worker_init("ambient-air", [], {}, None, None, None, (["x1", "x2"], bv))
        assert IO.batch_snr_verdict("x1") == bv and IO.batch_snr_verdict("x2") == bv
        AB._worker_init("ambient-air", [], {}, None, None, None)
        assert IO.batch_snr_verdict("x1") is None
    finally:
        IO.clear_batch_snr_verdict()
        IO.clear_axis_correction()


# --- the verdict never outlives its run (try/finally), stale ones go ----

def test_a_failed_run_clears_the_verdict_it_registered(run_batch, monkeypatch):
    # the registration sits inside a try/finally (assign_batch._clears_batch_snr_verdict): a run that
    # raises after registering clears its samples' verdict; another run's entry is kept
    seen = {}

    def boom(sid, context="ambient-air", **kw):
        seen[sid] = IO.batch_snr_verdict(sid)
        raise RuntimeError("assign failed")
    monkeypatch.setattr(A, "run", boom)
    other = {"source": "poisson_fallback", "spearman": 0.2, "n_samples": 4}
    IO.set_batch_snr_verdict(["another-run"], other)
    try:
        with pytest.raises(RuntimeError, match="assign failed"):
            run_batch(R_TOF, "boom", pk=_with_bands(PK), sample_ids=["a0", "f5"], selection_meta={"method": "given"})
        assert seen and all(v is not None and v["source"] == "server" for v in seen.values())
        assert all(IO.batch_snr_verdict(s) is None for s in ORDER)
        assert IO.batch_snr_verdict("another-run") == other
    finally:
        IO.clear_batch_snr_verdict()


def test_a_stale_verdict_is_cleared_when_a_run_starts(run_batch, monkeypatch):
    # PK has no qualifying bands anywhere: no batch verdict forms, nothing is registered -- so a
    # verdict left on one of its samples by an earlier run must be gone before any file is scored
    seen = {}

    def spy(sid, context="ambient-air", **kw):
        seen[sid] = IO.batch_snr_verdict(sid)
        return _fake_assign(sid, context=context, **kw)
    monkeypatch.setattr(A, "run", spy)
    IO.set_batch_snr_verdict(["f5", "another-run"], {"source": "poisson_fallback", "spearman": 0.2, "n_samples": 4})
    try:
        _d, summ = run_batch(R_TOF, "stale", sample_ids=["a0", "f5"], selection_meta={"method": "given"})
        assert summ["selection"]["brightness"]["batch_verdict"]["source"] is None
        assert "f5" in seen and all(v is None for v in seen.values())     # (+ the residual stage's files)
        assert IO.batch_snr_verdict("another-run") is not None       # not this run's sample
    finally:
        IO.clear_batch_snr_verdict()


def test_a_run_without_a_time_series_clears_the_ids_it_registered(monkeypatch, tmp_path):
    # the verdict is registered for the ids of the table the brightness read -- here a per-peak
    # `peaks=` with no ts_peaks, so the axis ids are empty: the run must clear the REGISTERED ids
    pk = _with_bands(PK)
    seen = {}

    def spy(sid, context="ambient-air", **kw):
        seen[sid] = IO.batch_snr_verdict(sid)
        return _fake_assign(sid, context=context, **kw)
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks",
                        lambda client, sid, use_cache=True: pk[pk["sample_item_id"] == sid])
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", spy)
    _CUR["pk"] = pk
    try:
        AB.run(peaks=pk, ts_peaks=None, reagent="Br", batch="wiring batch", out_dir=str(tmp_path / "nots"),
               sample_ids=["a0", "f5"], selection_meta={"method": "given"}, residual=False,
               n_jobs=1, resolving_power=R_TOF, log=lambda *a: None)
        assert seen["f5"] is not None and seen["f5"]["source"] == "server"
        assert all(IO.batch_snr_verdict(s) is None for s in ORDER)
    finally:
        _CUR["pk"] = PK
        IO.clear_batch_snr_verdict()


def test_the_wrapper_keeps_runs_signature_and_source():
    import inspect
    assert "batch_snr_args" in inspect.getsource(AB.run)
    assert inspect.signature(AB.run).parameters["k_max"].default == SS.K_MAX


# --- the episode picks run TARGETED on their own units and their episode's -----------

def test_episode_picks_are_targeted_on_their_episode_and_the_cover_runs_full(run_batch, monkeypatch):
    """Every episode file is handed target spans holding its episodic unit E (m/z 450); also the
    episode files that hold E after the first one (they newly hold nothing: their targets are the
    episode's units, episodic_spans); the cover files are full runs."""
    calls = {}

    def spy(sid, context="ambient-air", **kw):
        calls[sid] = kw.get("target_windows")
        return _fake_assign(sid, context=context, **kw)
    monkeypatch.setattr(A, "run", spy)
    d, summ = run_batch(R_TOF, "targeted_episodes")
    from peaky.assignment import targeted as TG
    assert {"e0", "e1", "e2"} <= set(calls)
    for sid in ("e0", "e1", "e2"):
        assert calls[sid] is not None, sid
        sp = TG._target_array(calls[sid])
        on_e = (sp[:, 0] * (1 - 25e-6) <= 450.0) & (450.0 <= sp[:, 1] * (1 + 25e-6))
        assert on_e.any(), (sid, sp)
    cover = [s for s in calls if s[0] in "ab"]
    assert cover and all(calls[s] is None for s in cover), {s: calls[s] for s in cover}
    rec = summ["selection"]["targeted"]
    stages = {p["sample_id"]: p["stage"] for p in rec["picks"]}
    assert {stages.get(s) for s in ("e0", "e1", "e2")} == {"episodes"}
    # the episode files after the first newly hold nothing: their targets are the episode's units
    by = {p["sample_id"]: p for p in rec["picks"]}
    assert any(by[s]["n_targets"] == 0 and by[s]["n_episode_units"] >= 1 for s in ("e1", "e2")), by
