"""THE COVERAGE RULE (batch/sampling.py module note).

Every unit (observable, else 6 ppm bin) that reaches S/N 5 (`BRIGHT_SN`, the line scorer's S/N:
sampling.brightness) in ANY spectrum is held -- bright in an assigned spectrum -- or named with
the reason it is not. Synthetic tables only; the run-level test drives assign_batch.run with a
stubbed assign and a fake server client (no network). Each test names what it fails without.
"""
import functools
import json
import types

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import assign as A
from peaky.assignment import ledger as L
from peaky.assignment import tiers as T
from peaky.batch import assign_batch as AB
from peaky.batch import sampling as SS
from peaky.chem import chemistry as C
from peaky.io import io_mascope as IO
from peaky.io import local_scoring as LS

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")


def _table(spec, *, sn_per_cps=0.5, minutes=10, faint=(20.0, 30), edges=None):
    """spec: sample id -> {m/z: height (or (height, S/N))}; samples `minutes` apart. Every sample also
    carries `faint[1]` faint rows at `faint[0]` cps (its noise edge; `edges` {sample id -> cps}
    overrides it per sample) at S/N 1. S/N = height x `sn_per_cps` unless a (height, S/N) pair is given."""
    rows = []
    for i, (sid, mzh) in enumerate(spec.items()):
        t = T0 + pd.Timedelta(minutes=minutes * i)
        fh = (edges or {}).get(sid, faint[0])
        items = list(mzh.items()) + [(700.0 + 3.0 * k, (fh, 1.0)) for k in range(faint[1])]
        for j, (mz, v) in enumerate(items):
            h, sn = (v if isinstance(v, tuple) else (v, v * sn_per_cps))
            rows.append(dict(sample_item_id=sid, sample_item_name=f"n_{sid}", datetime_utc=t, mz=float(mz),
                             height=float(h), signal_to_noise=float(sn), peak_id=f"{sid}_{j}"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- the universe
def test_the_universe_is_every_unit_bright_somewhere_with_its_class():
    # S/N = height / 2: 100 cps is S/N 50 (bright), 8 cps S/N 4 (not)
    spec = {f"s{i:02d}": {200.0: 100.0, 300.0: 8.0} for i in range(30)}          # persistent; 300 never bright
    for i in (10, 11, 12):
        spec[f"s{i:02d}"][400.0] = 100.0                                          # an episode (3 spectra)
    spec["s20"][500.0] = 100.0                                                    # one spectrum
    spec["s25"][600.0] = (100.0, np.nan)                                          # no S/N: not bright
    t = _table(spec)
    rule = SS.bright_rule(t)
    u = rule.universe.set_index(rule.universe["unit_mz"].round(0).rename("mz0"))
    assert sorted(u.index) == [200.0, 400.0, 500.0]
    assert (u.loc[200.0, "klass"], u.loc[400.0, "klass"], u.loc[500.0, "klass"]) == (
        SS.RULE_PERSISTENT, SS.RULE_EPISODE, SS.RULE_SINGLE)
    assert bool(u.loc[500.0, "single_spectrum"]) and u.loc[500.0, "sample_at_max"] == "s20"
    assert rule.meta["by_class"] == {"persistent": 1, "episode": 1, "single": 1}
    # held = bright in an assigned spectrum (score_rule v3's definition)
    assert rule.held(["s10"]).tolist() == [True, True, False]           # ascending m/z: 200, 400, 500


def test_present_below_the_bar_is_not_held():
    t = _table({"a": {200.0: 100.0, 400.0: 8.0}, "b": {200.0: 100.0, 400.0: 100.0}})
    rule = SS.bright_rule(t)
    held = dict(zip(rule.universe["unit_mz"].round(0), rule.held(["a"])))
    assert held == {200.0: True, 400.0: False}
    assert dict(zip(rule.universe["unit_mz"].round(0), rule.present(["a"]))) == {200.0: True, 400.0: True}


def test_the_class_follows_the_rule_scorer():
    # one spectrum; two adjacent (one gap allowed); a run that is too long; scattered
    assert SS.rule_class(np.array([5]), n_max=19) == SS.RULE_SINGLE
    assert SS.rule_class(np.array([5, 7]), n_max=19) == SS.RULE_EPISODE           # one missing spectrum
    assert SS.rule_class(np.array([5, 8]), n_max=19) == SS.RULE_PERSISTENT        # two missing: no run
    assert SS.rule_class(np.arange(20), n_max=19) == SS.RULE_PERSISTENT
    assert SS.rule_class(np.arange(19), n_max=19) == SS.RULE_EPISODE


# ------------------------------------------------------------------------------- the residual stage
def _single_spectrum_batch():
    """Cover files c0/c1 hold the persistent ions; X (m/z 450) is bright in ONE spectrum (z3) and
    present, faint, in c0 -- so it is in no assigned spectrum at S/N 5."""
    spec = {sid: {200.0 + k: 100.0 for k in range(10)} for sid in ("c0", "c1", "z1", "z2", "z3", "z4")}
    spec["c0"][450.0] = 8.0                    # S/N 4: present, not bright
    spec["z3"][450.0] = 40.0                   # S/N 20: bright here only
    return _table(spec)


def test_a_single_spectrum_bright_ion_becomes_a_target_and_is_held():
    t = _single_spectrum_batch()
    rule = SS.bright_rule(t)
    ru = SS.residual_universe(t, assigned=["c0", "c1"], rule=rule)
    assert ru["bin_mz"].round(0).tolist() == [450.0]
    assert ru["single_spectrum"].tolist() == [True] and ru.attrs["residual"]["n_present_only"] == 1
    sel = SS.select_residual_cover(t, ru, rule=rule)
    assert sel["sample_item_id"].tolist() == ["z3"]
    assert sel.attrs["selection"]["n_single_spectrum_only_picks"] == 1
    rec, tab = SS.coverage_rule_record(rule, {"cover": ["c0", "c1"], "residual": ["z3"]},
                                       residual_bins=ru, residual_sel=sel)
    assert rec["rule_holds"] is True and len(tab) == 0
    assert rec["held"]["cover"]["n"] == 10 and rec["held"]["residual"]["n"] == 11
    assert rec["single_spectrum_only_picks"] == {"cover": 0, "residual": 1}


def test_a_cap_that_binds_is_flagged_with_the_unit_and_the_cost():
    spec = {sid: {200.0: 100.0} for sid in ("c0", "y1", "y2")}
    spec["y1"][450.0] = 40.0
    spec["y2"][460.0] = 40.0
    t = _table(spec)
    rule = SS.bright_rule(t)
    ru = SS.residual_universe(t, assigned=["c0"], rule=rule)
    sel = SS.select_residual_cover(t, ru, rule=rule, k_max=1)
    m = sel.attrs["selection"]
    assert m["stop_reason"] == SS.STOP_KMAX and m["n_left_by_cap"] == 1
    assert "does not hold" in SS.residual_cap_warning(m)
    rec, tab = SS.coverage_rule_record(rule, {"cover": ["c0"], "residual": sel["sample_item_id"].tolist()},
                                       residual_bins=ru, residual_sel=sel,
                                       caps={"residual": {"k_max": 1, "stop_reason": m["stop_reason"]}},
                                       s_per_spectrum_job=360.0, n_jobs=2)
    assert rec["rule_holds"] is False and rec["cap_bound"] == ["residual"]
    assert tab["reason"].tolist() == [SS.REASON_CAP] and tab["unit_mz"].round(0).tolist() == [460.0]
    assert rec["estimate"]["extra_spectra"] == 1 and rec["estimate"]["wall"]["wall_s"] == 180.0
    # no cap (the default): the same batch holds every unit
    sel2 = SS.select_residual_cover(t, ru, rule=rule)
    assert sel2.attrs["selection"]["k_max"] is None and sel2["sample_item_id"].tolist() == ["y1", "y2"]
    assert "rule" in SS.describe_rule(rec) and "NOT held 1" in SS.describe_rule(rec)


def test_each_not_held_unit_gets_one_named_reason():
    spec = {sid: {200.0: 100.0} for sid in ("c0", "y1", "y2", "y3")}
    spec["y1"][450.0] = 40.0                   # explained by the stamp
    spec["y2"][460.0] = 40.0                   # under an absolute floor
    spec["y3"][470.0] = 40.0                   # bright only where its file's gate refuses it
    t = _table(spec)
    rule = SS.bright_rule(t)
    stamped = (t["mz"] == 450.0).to_numpy()
    ru = SS.residual_universe(t, assigned=["c0"], rule=rule, stamped=stamped, min_cps=30.0)
    assert ru["bin_mz"].round(0).tolist() == [460.0, 470.0]   # both reach 30 cps (max 40)
    ru = SS.residual_universe(t, assigned=["c0"], rule=rule, stamped=stamped, min_cps=41.0)
    sel = SS.select_residual_cover(t, ru, rule=rule, min_height={"y3": 1e6})
    rec, tab = SS.coverage_rule_record(rule, {"cover": ["c0"], "residual": []}, residual_bins=ru,
                                       residual_sel=sel)
    got = dict(zip(tab["unit_mz"].round(0), tab["reason"]))
    assert got[450.0] == SS.REASON_STAMP and got[460.0] == SS.REASON_MIN_CPS
    # 470 is under the 41-cps floor as well (its max is 40): one reason, the first that applies
    assert got[470.0] == SS.REASON_MIN_CPS
    ru2 = SS.residual_universe(t, assigned=["c0"], rule=rule, stamped=stamped)
    sel2 = SS.select_residual_cover(t, ru2, rule=rule, min_height={"y3": 1e6})
    rec2, tab2 = SS.coverage_rule_record(rule, {"cover": ["c0"], "residual": sel2["sample_item_id"].tolist()},
                                         residual_bins=ru2, residual_sel=sel2)
    assert dict(zip(tab2["unit_mz"].round(0), tab2["reason"])) == {450.0: SS.REASON_STAMP,
                                                                    470.0: SS.REASON_NOT_ASSIGNABLE}
    rec3, tab3 = SS.coverage_rule_record(rule, {"cover": ["c0"]}, residual_reason=SS.REASON_RESIDUAL_OFF)
    assert set(tab3["reason"]) == {SS.REASON_RESIDUAL_OFF} and rec3["not_held"]["n"] == 3
    assert rec3["estimate"]["extra_spectra"] == 3 and rec3["estimate"]["wall"] is None


# ------------------------------------------------------------------------------- the episode stage
def _episode_table(sn_at_peak, height_at_peak):
    """40 spectra, a unit present in s10-s12 only (peak in s11): the batch's edge 20 cps (its lift's
    baseline), s11's own edge 200 cps (its edge multiple), and its S/N set apart from both, as on a
    TOF whose S/N does not follow the edge multiple."""
    spec = {f"s{i:02d}": {200.0: (1000.0, 500.0)} for i in range(40)}
    spec["s10"][450.0] = (height_at_peak / 2, sn_at_peak / 2)
    spec["s11"][450.0] = (height_at_peak, sn_at_peak)
    spec["s12"][450.0] = (height_at_peak / 2, sn_at_peak / 2)
    return _table(spec, edges={"s11": 200.0})


@pytest.mark.parametrize("sn,height,episodic,qualifies", [
    (6.0, 300.0, True, True),      # lift 15 but 1.5x its spectrum's edge: the old 3x edge bar dropped it
    (4.0, 1000.0, True, False),    # 5x its edge (the old rule's qualifying bar) but S/N 4: detected, not bright
    (2.0, 1000.0, False, False),   # S/N 2 at its peak: not even detected
])
def test_an_episode_is_judged_on_brightness(sn, height, episodic, qualifies):
    t = _episode_table(sn, height)
    u = SS.episode_universe(t)
    rows = u[(u["bin_mz"] > 449) & (u["bin_mz"] < 451)]
    assert (len(rows) == 1) is episodic
    if episodic:
        assert float(rows["max_sn"].iloc[0]) == sn and bool(rows["qualifies"].iloc[0]) is qualifies
    sel = SS.select_episode_samples(t, u, assigned=[])
    assert ("s11" in sel["sample_item_id"].tolist()) is qualifies
    assert u.attrs["episode_meta"]["min_sn"] == SS.BRIGHT_SN and u.attrs["episode_meta"]["bright_sn"] == 3.0


# ------------------------------------------------------------------------------- slices: brightness
def test_a_slice_takes_its_files_verdict():
    rng = np.random.default_rng(5)
    n = 1200
    mz = rng.uniform(100, 700, n)
    h = 10 ** rng.uniform(1, 3, n)
    # file P: a column that is no S/N (random) -> the scorer's counting S/N; file Q: S/N tracks height
    p = pd.DataFrame({"sample_item_id": "P", "mz": mz, "height": h, "signal_to_noise": 10 ** rng.uniform(0, 2, n),
                      "peak_id": [f"p{i}" for i in range(n)]})
    q = p.assign(sample_item_id="Q", signal_to_noise=h / 3.0, peak_id=[f"q{i}" for i in range(n)])
    sl_p = p.iloc[:50].assign(sample_item_id="P@0-1800", parent_sample_item_id="P", height=p["height"].iloc[:50] * 2,
                              signal_to_noise=999.0)
    sl_q = q.iloc[:50].assign(sample_item_id="Q@0-1800", parent_sample_item_id="Q", signal_to_noise=7.0)
    t = pd.concat([p, q, sl_p, sl_q], ignore_index=True)
    sn, rec = SS.brightness(t)
    assert rec["n_samples"] == 2 and rec["n_virtual_samples"] == 2           # slices never enter the verdict
    assert rec["virtual_by_source"] == {LS.SNR_SOURCE_POISSON: 1, LS.SNR_SOURCE_SERVER: 1}
    vp = (t["sample_item_id"] == "P@0-1800").to_numpy()
    from peaky.assignment.passes.config import noise_edge
    hp = t.loc[vp, "height"].to_numpy()
    np.testing.assert_allclose(sn[vp].to_numpy(), LS.poisson_snr(hp, noise_edge(hp)))
    assert (sn[(t["sample_item_id"] == "Q@0-1800").to_numpy()] == 7.0).all()
    # judged on its own, the P slice's column would have been taken at its word (too few peaks)
    assert LS.assess_snr(t[vp])["source"] == LS.SNR_SOURCE_SERVER


# ------------------------------------------------------------------------------- slices: the run
FILE_S = 5400.0          # the long file: 90 min -> three 30-min slices
SCAN = np.arange(0.0, FILE_S, 60.0)
F = "C10H16O5"


class _FakeLong:
    """The server's samples resource for the long file "L": its whole read (the batch table's rows of
    L, S/N = the file's) and time-ranged reads (window heights; the S/N column stays the file's, as the
    server does). Every peak's time series exists already. X (peak L_x, m/z 450) is there only in the
    first 30 min, at ~3x its file mean, with a file S/N of 4: S/N 4 x 2.9 x sqrt(1/3) = 6.7 in that slice."""

    def __init__(self, file_rows):
        self.f = file_rows.set_index("peak_id")
        self.series = {pid: np.full(len(SCAN), float(r["height"])) for pid, r in self.f.iterrows()}
        self.series["L_x"] = np.where(SCAN < 1800, 3.0 * float(self.f.loc["L_x", "height"]), 0.0)
        self.reads = []

    def get_peaks(self, sample_id, *, matches=True, t_min=None, t_max=None, **kw):
        assert sample_id == "L"
        self.reads.append((t_min, t_max))
        if t_min is None and t_max is None:
            h = [float(self.f.loc[p, "height"]) for p in self.f.index]
        else:
            m = (SCAN >= (-np.inf if t_min is None else t_min)) & (SCAN <= (np.inf if t_max is None else t_max))
            h = [float(self.series[p][m].mean()) for p in self.f.index]
        df = pd.DataFrame({"sample_item_id": "L", "peak_id": list(self.f.index), "mz": self.f["mz"].to_numpy(),
                           "sparsity": 0.0, "signal_to_noise": self.f["signal_to_noise"].to_numpy(),
                           "area": [x / 100 for x in h], "height": h})
        df.attrs["warnings"] = []
        return df


def _long_file_batch():
    """Six 10-min files and the 90-min file L, each with ten persistent ions (S/N 500) and faint picks
    (S/N 1); L also holds X in its average at S/N 4 -- bright nowhere in the averages, bright in L's
    first slice."""
    rows = []
    for i, sid in enumerate(["f0", "f1", "f2", "f3", "f4", "f5", "L"]):
        t = T0 + pd.Timedelta(hours=2 * i)
        items = [(200.0 + 10 * k, 1000.0, 500.0) for k in range(10)]
        items += [(700.0 + 3.0 * k, 2.0 if sid == "L" else 20.0, 1.0) for k in range(30)]
        if sid == "L":
            items.append((450.0, 6.0, 4.0))
        for j, (mz, h, sn) in enumerate(items):
            pid = "L_x" if (sid == "L" and mz == 450.0) else f"{sid}_{j}"
            rows.append(dict(sample_item_id=sid, sample_item_name=f"n_{sid}", datetime_utc=t, mz=mz, height=h,
                             signal_to_noise=sn, peak_id=pid, t0=0.0, t1=FILE_S if sid == "L" else 600.0))
    return pd.DataFrame(rows)


def test_a_slice_bright_unit_selects_the_virtual_sample_and_assigns_it_from_its_table(monkeypatch, tmp_path):
    pk = _long_file_batch()
    fake = _FakeLong(pk[pk["sample_item_id"] == "L"][["peak_id", "mz", "height", "signal_to_noise"]])
    seen = {}

    def fake_assign(sid, context="ambient-air", peaks=None, scoring=None, **kw):
        tab = peaks if peaks is not None else pk[pk["sample_item_id"] == sid]
        seen[sid] = {"peaks": None if peaks is None else peaks.copy(), "scoring": scoring}
        led = L.new_ledger(pd.concat([pd.DataFrame([("p1", C.ion_mz(F, "[M-H]-"), 1.0e5)],
                                                   columns=["peak_id", "mz", "height"]),
                                      tab[["peak_id", "mz", "height"]]], ignore_index=True))
        L.commit_assignment(led, "p1", neutral_formula=F, adduct="[M-H]-", ion_formula="C10H15O5-",
                            ion_score=0.9, compound_score=0.9, ppm_error=0.1, pass_no=1,
                            method="cheminfo+grid", confidence="High", commentary="stub")
        T.apply_tiers(led)
        return {"ledger": led, "stats": {"noise_edge_cps": 20.0, "height_gate_cps": 20.0,
                                         "degeneracy_cal": {"mu": 0.0, "sigma": 3.0}},
                "plausibility_audit": [], "summaries": {}, "problems": []}

    snap = {"sigma_ppm": 3.0, "mu_ppm": 0.1, "mz_tolerance_ppm": 15.0, "sigma_source": "fitted",
            "mu_source": "fitted"}
    monkeypatch.setattr(IO, "connect", lambda *a, **k: types.SimpleNamespace(samples=fake))
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pk[pk["sample_item_id"] == sid])
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(IO, "scoring_snapshot", lambda client, sid, peaks=None: dict(snap, parent=sid))
    monkeypatch.setattr(IO, "fetch_slice_peaks", functools.partial(IO.fetch_slice_peaks, cache_root=tmp_path / "c",
                                                                   pause_s=0))
    monkeypatch.setattr(A, "run", fake_assign)
    out = tmp_path / "run"
    AB.run(peaks=pk, ts_peaks=pk, reagent="Br", batch="slice batch", out_dir=str(out), k_min=1, k_max=2,
           min_gain=0.0, n_jobs=1, resolving_power="none", log=lambda *a: None)
    summ = json.load(open(out / "batch_summary.json"))
    sel = summ["selection"]
    assert sel["slices"]["n_files_sliced"] == 1 and sel["slices"]["n_slices"] == 3
    assert sel["slices"]["wired_into_selection"] is True
    r = sel["residual"]
    assert r["virtual_sample_ids"] == ["L@0-1800"] and r["sample_ids"] == ["L@0-1800"]
    # X is in L's average (the cover's first pick) at S/N 4: present, not held; bright only in the slice
    assert r["n_present_only"] == 1 and r["by_class"]["single"] == 1
    # the slice was assigned from its own table, at the brightness the selection read, scored at
    # its file's snapshot
    got = seen["L@0-1800"]
    assert got["peaks"] is not None and set(got["peaks"]["sample_item_id"]) == {"L@0-1800"}
    x = got["peaks"].set_index("peak_id").loc["L_x"]
    from peaky.batch import slices as SL
    want = SL.slice_sn(4.0, float(x["height"]), 6.0, 1800.0, FILE_S - 0.0)
    assert x["signal_to_noise"] == pytest.approx(want) and x["signal_to_noise"] > SS.BRIGHT_SN
    assert x["signal_to_noise_slice"] == pytest.approx(x["signal_to_noise"])
    assert got["scoring"]["parent"] == "L"
    # the ledger rows carry the parent id and the slice window
    led = pd.read_csv(out / "per_file" / "L@0-1800_ledger.csv")
    assert set(led["parent_sample_item_id"]) == {"L"}
    assert set(led["slice_t0"]) == {0} and set(led["slice_t1"]) == {1800}
    # the coverage rule holds, the slice counted as a single-spectrum-only pick
    rule = sel["rule"]
    assert rule["rule_holds"] is True and rule["single_spectrum_only_picks"]["residual"] == 1
    # it counts FILES: the three slices add brightness evidence to L, never spectra
    assert rule["n_spectra"] == 7 and rule["n_virtual_samples"] == 3
    # the slices were read after the cover and the episode stage, for L only, with an estimate (G)
    sl = sel["slices"]
    assert sl["candidates"]["files"] == ["L"] and sl["estimate"]["n_peaks"] == 41
    assert sl["estimate"]["server_s_lo"] == 41 * 2.0 and sl["estimate"]["server_s_hi"] == 41 * 7.0
    # the slice's run admits at the brightness the selection read (A)
    assert x["brightness_sn"] == pytest.approx(x["signal_to_noise"])
    # only the long file is read (the fake serves "L" alone), never past its end
    assert all(rd[1] is None or rd[1] <= FILE_S + 1 for rd in fake.reads)


def test_slicing_off_reads_the_file_averages_only(monkeypatch, tmp_path):
    pk = _long_file_batch()
    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pk[pk["sample_item_id"] == sid])
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(IO, "fetch_slice_peaks", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    monkeypatch.setattr(A, "run", lambda sid, **kw: (_ for _ in ()).throw(SystemExit("assign")))
    with pytest.raises(SystemExit):
        AB.run(peaks=pk, ts_peaks=pk, reagent="Br", batch="slice batch", out_dir=str(tmp_path / "off"), k_min=1,
               k_max=2, min_gain=0.0, n_jobs=1, resolving_power="none", slice_above=0, log=lambda *a: None)


# ------------------------------------------------------------------------------- Orbitrap unchanged
def test_an_orbitrap_batch_where_nothing_new_is_bright_selects_as_before():
    """Flat noise (S/N = height / 20, the noise edge 20 cps): the S/N equals the edge multiple the
    stages read before, every bright ion is held by the cover, so the selection is the edge rule's
    and the residual stage adds nothing."""
    rng = np.random.default_rng(3)
    spec = {}
    for i in range(24):
        sid = f"o{i:02d}"
        spec[sid] = {200.0 + k: (2000.0, 100.0) for k in range(15)}
        for k in rng.choice(40, 8, replace=False):          # rare ions: dim everywhere
            spec[sid][400.0 + k] = (60.0, 3.0)
    for i in (8, 9, 10):                                     # an episode, bright
        spec[f"o{i:02d}"][500.0] = (400.0, 20.0)
    t = _table(spec, faint=(20.0, 30))
    t.loc[t["mz"] >= 700, "signal_to_noise"] = 1.0
    no_sn = t.drop(columns=["signal_to_noise"])
    cover = SS.select_cover_sample_ids(t, k_min=2)
    assert cover == SS.select_cover_sample_ids(no_sn, k_min=2)
    u, u_old = SS.episode_universe(t), SS.episode_universe(no_sn)
    e, e_old = (SS.select_episode_samples(x, y, assigned=cover) for x, y in ((t, u), (no_sn, u_old)))
    assert e["sample_item_id"].tolist() == e_old["sample_item_id"].tolist() != []
    assigned = cover + e["sample_item_id"].tolist()
    rule = SS.bright_rule(t)
    ru = SS.residual_universe(t, assigned=assigned, rule=rule)
    assert len(ru) == 0 and ru.attrs["residual"]["n_held"] == ru.attrs["residual"]["n_universe"]
    assert len(SS.select_residual_cover(t, ru, rule=rule)) == 0
    rec, _ = SS.coverage_rule_record(rule, {"cover": cover, "episodes": e["sample_item_id"].tolist(),
                                            "residual": []}, residual_bins=ru)
    assert rec["rule_holds"] is True and rec["spectra_added"]["residual"] == 0
