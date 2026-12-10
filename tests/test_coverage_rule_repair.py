"""THE COVERAGE RULE, repaired: one admissibility rule for the per-file gate and the
selection, held = bright AND admissible in one row, a file and its slices are ONE file, slices read
only where they could matter, a slice without the local scorer is skipped and named, the
single-spectrum tag on the rows. Synthetic tables only; run-level tests stub assign and the server.
Each test names what it fails without.
"""
import functools
import json
import types

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import admission as ADM
from peaky.assignment import assign as A
from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment import tiers as T
from peaky.assignment.passes import PassConfig
from peaky.assignment.passes.config import noise_edge
from peaky.batch import assign_batch as AB
from peaky.batch import sampling as SS
from peaky.batch import slices as SL
from peaky.batch import unidentified as UN
from peaky.chem import chemistry as C
from peaky.io import io_mascope as IO
from peaky.io import local_scoring as LS

from tests.test_coverage_rule import F, FILE_S, _FakeLong, _long_file_batch, _table


# ------------------------------------------------------------------------------- A: one rule
def test_the_admission_paths_are_additive_and_ordered():
    h = np.array([100.0, 10.0, 10.0, 10.0, np.nan, 10.0])
    sn = np.array([1.0, 6.0, 1.0, np.nan, 9.0, 1.0])
    occ = np.array([0.0, 0.0, 0.9, 0.9, 0.0, np.nan])
    lab = ADM.admit_labels(h, gate_cps=50.0, brightness=sn, bright_sn=5.0, occurrence=occ, occurrence_threshold=0.5)
    assert lab.tolist() == ["height", "brightness", "occurrence", "occurrence", "brightness", ""]
    # the brightness path off: the S/N 6 row is refused; a NaN gate binds nothing
    off = ADM.admit_labels(h, gate_cps=50.0, brightness=sn, bright_sn=None, occurrence=occ, occurrence_threshold=0.5)
    assert off.tolist() == ["height", "", "occurrence", "occurrence", "", ""]
    assert ADM.admit_labels(h, gate_cps=np.nan).tolist() == ["height"] * 6
    # the occurrence lookup is asked only for the rows the first two paths left out
    asked = []

    def occ_fn(mask):
        asked.append(np.flatnonzero(mask).tolist())
        return occ[mask]
    ADM.admit_labels(h, gate_cps=50.0, brightness=sn, bright_sn=5.0, occurrence=occ_fn, occurrence_threshold=0.5)
    assert asked == [[2, 3, 5]]


def test_the_ledger_gate_admits_by_brightness_and_admissible_agrees():
    led = L.new_ledger(pd.DataFrame({"peak_id": ["a", "b", "c"], "mz": [200.0, 300.0, 400.0],
                                     "height": [100.0, 10.0, 10.0]}))
    led[ADM.BRIGHTNESS_COL] = [1.0, 6.0, 4.0]
    cfg = PassConfig(height_cutoff_cps=50.0)
    rec = ADM.stamp_admission(led, cfg, None)
    assert led["admitted_by"].tolist() == ["height", "brightness", ""]
    assert (rec["height"], rec["brightness"], rec["rejected"], rec["bright_sn"]) == (1, 1, 1, 5.0)
    assert ADM.admissible(led, cfg).tolist() == [True, True, False]
    cfg_off = PassConfig(height_cutoff_cps=50.0, admit_bright_sn=None)
    ADM.stamp_admission(led, cfg_off, None)
    assert led["admitted_by"].tolist() == ["height", "", ""] and ADM.admissible(led, cfg_off).tolist() == [
        True, False, False]


def test_the_default_bright_bar_is_the_rules():
    assert PassConfig().admit_bright_sn == SS.BRIGHT_SN


def _mixed_batch():
    """24 spectra: 'srv*' carry a S/N that tracks height (S/N = h / 4); 'poi*' a column that is no S/N
    (random) -> the counting S/N; 'few' has one band only (cannot judge its column: the batch verdict).
    Each holds a recurrent weak ion (in every spectrum, below the gate) and dim noise picks."""
    rng = np.random.default_rng(7)
    rows = []
    sids = [f"srv{i:02d}" for i in range(12)] + [f"poi{i:02d}" for i in range(11)] + ["few"]
    for k, sid in enumerate(sids):
        n = 800 if sid != "few" else 40
        lo, hi = (100.0, 700.0) if sid != "few" else (300.0, 320.0)
        mz = rng.uniform(lo, hi, n)
        h = 10 ** rng.uniform(0.3, 3.0, n)
        if sid.startswith("poi"):
            snv = 10 ** rng.uniform(-1, 2, n)
        else:
            snv = h / 4.0
        for j in range(n):
            rows.append((sid, mz[j], h[j], snv[j], f"{sid}_{j}"))
        rows.append((sid, 555.5551, 3.0, 0.75, f"{sid}_rec"))          # recurrent, weak, not bright
    t = pd.DataFrame(rows, columns=["sample_item_id", "mz", "height", "signal_to_noise", "peak_id"])
    t["datetime_utc"] = pd.Timestamp("2026-01-01", tz="UTC")
    return t


def test_the_files_own_run_and_the_selection_admit_the_same_rows():
    """THE shared function: each file's run (its ledger, ledger_brightness with the batch verdict
    registered for it, its own gate, the batch's occurrence table) gives every row the label the
    selection's admissible_rows gives it."""
    t = _mixed_batch()
    sn, rec = SS.brightness(t)
    assert set(rec["samples_by_source"]) == {LS.SNR_SOURCE_SERVER, LS.SNR_SOURCE_POISSON}
    assert rec["decided_by"].get(LS.SNR_DECIDED_BATCH) == 1          # 'few' took the batch verdict
    occ = ADM.bin_occurrence(t)
    cfg0 = PassConfig(height_cutoff_x_edge=20.0)
    thr = ADM.resolve_threshold(cfg0, occ)
    assert thr is not None
    gate = SS.file_gate_cps(t, x_edge=20.0)
    sel = SS.admissible_rows(t, brightness=sn.to_numpy(), gate=gate, bright_sn=5.0, occurrence_table=occ,
                             occurrence_threshold=thr)
    assert {"height", "brightness", "occurrence", ""} <= set(sel.tolist())
    for sid, g in t.groupby("sample_item_id"):
        led = L.new_ledger(g.drop(columns=["sample_item_id"]))
        led[ADM.BRIGHTNESS_COL] = SS.ledger_brightness(led, batch_verdict=rec["batch_verdict"])[0]
        cfg = PassConfig(height_cutoff_x_edge=20.0)
        cfg.noise_edge_cps = noise_edge(led["height"])
        ADM.stamp_admission(led, cfg, occ)
        mine = dict(zip(led["peak_id"], led["admitted_by"]))
        theirs = dict(zip(g["peak_id"], sel[g.index.to_numpy()]))
        assert mine == theirs, sid
        np.testing.assert_allclose(led.set_index("peak_id").loc[g["peak_id"], ADM.BRIGHTNESS_COL].to_numpy(),
                                   sn[g.index].to_numpy())


def test_an_offline_run_stamps_the_brightness_and_admits_by_it():
    """assign.run stamps `brightness_sn` (sampling.ledger_brightness) before the gate: a peak under the
    height gate at S/N 8 is admitted by brightness; a slice table's carried brightness is taken as is."""
    peaks = pd.DataFrame({"peak_id": ["p1", "p2", "p3"], "mz": [61.98837, 124.98402, 160.99819],
                          "height": [5e4, 2e2, 1e2], "area": [5e4, 2e2, 1e2],
                          "signal_to_noise": [400.0, 8.0, 1.0]})
    cfg = PassConfig(height_cutoff_cps=1e4)
    res = A.run("offline-bright", peaks=peaks, cfg=cfg, adducts=["[M-H]-"], use_cache=False, log=lambda *a: None)
    led = res["ledger"].set_index("peak_id")
    assert led.loc["p2", ADM.BRIGHTNESS_COL] == 8.0 and led.loc["p2", "admitted_by"] == "brightness"
    assert led.loc["p3", "admitted_by"] == "" and res["stats"]["admitted"]["brightness"] == 1
    given = peaks.assign(**{ADM.BRIGHTNESS_COL: [400.0, 1.0, 9.0]})
    res2 = A.run("offline-bright2", peaks=given, cfg=PassConfig(height_cutoff_cps=1e4), adducts=["[M-H]-"],
                 use_cache=False, log=lambda *a: None)
    led2 = res2["ledger"].set_index("peak_id")
    assert led2.loc["p3", "admitted_by"] == "brightness" and led2.loc["p2", "admitted_by"] == ""


# ------------------------------------------------------------------------------- B: held
def _gate_of(t, x=20.0):
    return SS.file_gate_cps(t, x_edge=x)


def test_held_needs_a_bright_row_the_file_admits():
    """X is bright (S/N 25) in the cover spectrum a but under a's gate there (20x a 20-cps edge), with the
    brightness path OFF: not held -- a target, covered in b where its row is tall. With the path ON it is
    held in a. Without the admissibility in `held`, a holds it and the residual stage never targets it."""
    spec = {"a": {300.0: 1e6, 450.0: (50.0, 25.0)}, "b": {300.0: 1e6, 450.0: (900.0, 450.0)}}
    t = _table(spec, sn_per_cps=0.5)
    sn, _ = SS.brightness(t)
    adm_off = SS.admissible_rows(t, brightness=sn, gate=_gate_of(t), bright_sn=None) != ""
    adm_on = SS.admissible_rows(t, brightness=sn, gate=_gate_of(t), bright_sn=5.0) != ""
    x = None
    for adm, want in ((adm_off, False), (adm_on, True)):
        rule = SS.bright_rule(t, brightness=sn, admissible=adm)
        x = int(rule.universe["unit_mz"].sub(450).abs().idxmin())
        assert bool(rule.held(["a"])[x]) is want
    rule = SS.bright_rule(t, brightness=sn, admissible=adm_off)
    ru = SS.residual_universe(t, assigned=["a"], rule=rule)
    assert ru["bin_mz"].round(0).tolist() == [450.0]
    sel = SS.select_residual_cover(t, ru, rule=rule)
    assert sel["sample_item_id"].tolist() == ["b"]
    rec, tab = SS.coverage_rule_record(rule, {"cover": ["a"], "residual": ["b"]}, residual_bins=ru, residual_sel=sel)
    assert rec["held"]["cover"]["n"] == 1 and rec["rule_holds"] is True and rec["admissible_given"] is True


def test_the_residual_cover_reads_sn_and_height_off_one_row():
    """In z1 the target has two rows: one bright but under the gate, one tall but dim. No ONE row is
    bright and admissible, so z1 does not count (a sample's best S/N and best height, taken apart,
    would have counted it); z2's single row is both."""
    spec = {"c0": {200.0: 1e6}, "z1": {200.0: 1e6, 450.0: (50.0, 25.0), 450.0005: (900.0, 2.0)},
            "z2": {200.0: 1e6, 450.0: (500.0, 12.0)}}
    t = _table(spec, sn_per_cps=0.5)
    sn, _ = SS.brightness(t)
    adm = SS.admissible_rows(t, brightness=sn, gate=_gate_of(t), bright_sn=None) != ""
    rule = SS.bright_rule(t, brightness=sn, admissible=adm)
    ru = SS.residual_universe(t, assigned=["c0"], rule=rule)
    assert ru["bin_mz"].round(0).tolist() == [450.0]
    sel = SS.select_residual_cover(t, ru, rule=rule, frac_of_max=0.0)
    assert sel["sample_item_id"].tolist() == ["z2"]
    # ... and with the same split given as a per-sample min_height (same row too)
    sel2 = SS.select_residual_cover(t, ru, brightness=sn, min_height=_gate_of(t), frac_of_max=0.0)
    assert sel2["sample_item_id"].tolist() == ["z2"]


def test_a_recurrent_unit_under_the_gate_is_admissible_not_unassignable():
    """X is bright only where it sits under its file's gate, the brightness path off -- but it recurs
    (persistence path): its rows are admissible, so it is held/covered, never 'no_bright_spectrum_assignable'."""
    spec = {f"s{i:02d}": {200.0: 1e6, 450.0: (30.0, 1.0)} for i in range(12)}
    spec["s05"][450.0] = (40.0, 20.0)                     # bright here, 2x its 20-cps edge (gate 20x)
    t = _table(spec, sn_per_cps=0.5)
    sn, _ = SS.brightness(t)
    occ = ADM.bin_occurrence(t)
    for thr, want_reason in ((0.5, None), (None, SS.REASON_NOT_ASSIGNABLE)):
        adm = SS.admissible_rows(t, brightness=sn, gate=_gate_of(t), bright_sn=None, occurrence_table=occ,
                                 occurrence_threshold=thr) != ""
        rule = SS.bright_rule(t, brightness=sn, admissible=adm)
        ru = SS.residual_universe(t, assigned=["s00"], rule=rule)
        sel = SS.select_residual_cover(t, ru, rule=rule)
        rec, tab = SS.coverage_rule_record(rule, {"cover": ["s00"], "residual": sel["sample_item_id"].tolist()},
                                           residual_bins=ru, residual_sel=sel)
        got = dict(zip(tab["unit_mz"].round(0), tab["reason"]))
        assert got.get(450.0) == want_reason, thr


def test_a_target_is_covered_where_it_stands_at_half_its_maximum():
    """X peaks at S/N 40 in b; in a it is S/N 6 (bright, but < 50 % of 40) beside Y (S/N 40, a only).
    frac_of_max sends X to b: two picks; without it a would take both."""
    spec = {"c0": {200.0: 1e6}, "a": {200.0: 1e6, 450.0: (12.0, 6.0), 460.0: (80.0, 40.0)},
            "b": {200.0: 1e6, 450.0: (80.0, 40.0)}}
    t = _table(spec)
    rule = SS.bright_rule(t)
    ru = SS.residual_universe(t, assigned=["c0"], rule=rule)
    sel = SS.select_residual_cover(t, ru, rule=rule)
    assert sel["sample_item_id"].tolist() == ["a", "b"]
    x = int(ru.loc[ru["bin_mz"].sub(450).abs().idxmin(), "bin"])
    assert sel.attrs["covered_by"][x] == "b"
    assert SS.select_residual_cover(t, ru, rule=rule, frac_of_max=0.0)["sample_item_id"].tolist() == ["a"]


# ------------------------------------------------------------------------------- H: one definition
def test_a_single_spectrum_only_pick_has_one_definition():
    """z1 newly holds a single-spectrum unit AND an episode unit -- not single-only, in the record
    and in the selection attrs; z9 newly holds only a single one -- single-only, in both."""
    spec = {f"s{i:02d}": {200.0: 100.0} for i in range(6)}
    spec["z1"] = {200.0: 100.0, 450.0: 40.0, 470.0: 40.0}
    spec["z2"] = {200.0: 100.0, 470.0: 40.0}                   # 470: an episode (z1, z2 adjacent)
    spec["z9"] = {200.0: 100.0, 480.0: 40.0}
    t = _table(spec)
    rule = SS.bright_rule(t)
    ru = SS.residual_universe(t, assigned=["s00"], rule=rule)
    sel = SS.select_residual_cover(t, ru, rule=rule)
    assert sel["sample_item_id"].tolist() == ["z1", "z9"]
    rec, _ = SS.coverage_rule_record(rule, {"cover": ["s00"], "residual": sel["sample_item_id"].tolist()},
                                     residual_bins=ru, residual_sel=sel)
    assert rec["single_spectrum_only_picks"]["residual"] == 1
    assert sel.attrs["selection"]["n_single_spectrum_only_picks"] == 1
    single = rule.universe["single_spectrum"].to_numpy()
    assert SS.single_spectrum_only(single & False, single) is False


# ------------------------------------------------------------------------------- D: files, not spectra
def _file_and_slice():
    rows = []
    for i, sid in enumerate(["f0", "f1", "L"]):
        t = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=2 * i)
        for k in range(30):
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=700.0 + 3 * k, height=20.0, signal_to_noise=1.0,
                             peak_id=f"{sid}_{k}"))
        if sid == "L":
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=450.0, height=60.0, signal_to_noise=6.0,
                             peak_id="x"))
    src = pd.DataFrame(rows)
    sl = src[src.sample_item_id == "L"].assign(sample_item_id="L@0-1800", parent_sample_item_id="L", slice_t0=0,
                                                slice_t1=1800)
    sl.loc[sl.mz == 450.0, ["height", "signal_to_noise"]] = [180.0, 11.0]
    return src, sl


def test_a_unit_bright_in_a_file_and_its_own_slice_is_single():
    """The file and its slice are one file: n_bright 1, class single; the rule counts 3 files."""
    src, sl = _file_and_slice()
    tab = AB._rule_table(src, sl)
    sn, _ = SS.brightness(tab)
    rule = SS.bright_rule(tab, brightness=sn)
    u = rule.universe[rule.universe.unit_mz.sub(450).abs() < 0.01].iloc[0]
    assert (int(u["n_bright"]), u["klass"], bool(u["single_spectrum"])) == (1, SS.RULE_SINGLE, True)
    assert u["sample_at_max"] == "L@0-1800" and int(u["n_present"]) == 1
    assert rule.meta["n_spectra"] == 3 and rule.meta["n_virtual_samples"] == 1
    # held by the slice (bright there), by the file average (bright there too)
    assert bool(rule.held(["L@0-1800"])[0]) and bool(rule.held(["L"])[0])


def test_a_slice_whose_file_is_absent_is_its_own_file_and_does_not_crash():
    """A slice row naming a parent that is not in the table is judged and counted on its own."""
    src, sl = _file_and_slice()
    tab = pd.concat([src[src.sample_item_id != "L"].assign(parent_sample_item_id=None), sl], ignore_index=True)
    sn, rec = SS.brightness(tab)
    assert rec["n_virtual_samples"] == 0 and rec["n_samples"] == 3
    rule = SS.bright_rule(tab, brightness=sn)
    assert rule.meta["n_spectra"] == 3 and rule.meta["n_virtual_samples"] == 0
    assert SS.file_ids(tab)["L@0-1800"] == "L@0-1800"


# ------------------------------------------------------------------------------- C: the merge
def _m0(sid, mz, nf, ad, tier="Assigned", score=0.9, b=10.0, parent=None):
    d = pd.DataFrame([dict(mz=mz, neutral_formula=nf, adduct=ad, tier=tier, ion_score=score, brightness_sn=b,
                           height=b * 10)])
    if parent is not None:
        d["parent_sample_item_id"] = parent
    return d


def test_a_file_and_its_slice_are_one_file_in_the_merge():
    """L read in its average and in its slice adds ONE file and one vote; the reading kept is the
    brighter one (the slice's), recorded; a second file agreeing must be another file (f0)."""
    mz = C.ion_mz(F, "[M-H]-")
    pf = {"L": _m0("L", mz, F, "[M-H]-", tier="Candidate", score=0.7, b=4.0),
          "L@0-1800": _m0("L@0-1800", mz, F, "[M-H]-", b=12.0, parent="L")}
    merged, jitter = AB.align(pf)
    r = merged.iloc[0]
    assert int(r["n_files"]) == 1 and r["srcs"] == "L@0-1800" and r["tier"] == "Assigned"
    assert r["slice_readings"] == "L: L@0-1800 over L"
    assert len(jitter) == 2                                  # every reading stays in the jitter table
    # a second FILE agreeing: f0
    pf["f0"] = _m0("f0", mz, F, "[M-H]-", b=8.0)
    merged, _ = AB.align(pf)
    assert int(merged.iloc[0]["n_files"]) == 2 and merged.iloc[0]["srcs"] == "L@0-1800,f0"
    # the slice's other reading cannot out-vote the file: L reads G in its average (brighter), its slice F
    pf2 = {"L": _m0("L", mz, "C9H12O6", "[M-H]-", b=20.0),
           "L@0-1800": _m0("L@0-1800", mz + 1e-5, F, "[M-H]-", b=12.0, parent="L"),
           "f0": _m0("f0", mz, "C9H12O6", "[M-H]-", b=8.0)}
    merged, _ = AB.align(pf2)
    r = merged.iloc[0]
    assert r["neutral_formula"] == "C9H12O6" and int(r["n_files"]) == 2 and r["alternatives"] == ""
    # the single-spectrum flag: any reading's row flagged flags the merged row -- a dropped slice
    # reading's too (the unit's class is the batch's)
    pf3 = {"L": _m0("L", mz, F, "[M-H]-", b=20.0).assign(single_spectrum=False),
           "L@0-1800": _m0("L@0-1800", mz, F, "[M-H]-", b=12.0, parent="L").assign(single_spectrum=True)}
    r3 = AB.align(pf3)[0].iloc[0]
    assert r3["srcs"] == "L" and bool(r3["single_spectrum"]) is True
    r4 = AB.align({"a": _m0("a", mz, F, "[M-H]-").assign(single_spectrum=True),
                   "b": _m0("b", mz, F, "[M-H]-").assign(single_spectrum=False)})[0].iloc[0]
    assert bool(r4["single_spectrum"]) is True
    r5 = AB.align({"a": _m0("a", mz, F, "[M-H]-").assign(single_spectrum=False)})[0].iloc[0]
    assert bool(r5["single_spectrum"]) is False
    # no slice anywhere: no slice_readings column (a run without slices is unchanged)
    assert "slice_readings" not in AB.align({"a": _m0("a", mz, F, "[M-H]-"), "b": _m0("b", mz, F, "[M-H]-")})[0]


def test_the_evidence_counts_a_slice_as_its_file():
    """The vote's pooled evidence (evidence._level_pairs) counts a file and its slice as one file."""
    f = pd.DataFrame({"role": ["M0"], "neutral_formula": [F], "adduct": ["[M-H]-"], "mz": [C.ion_mz(F, "[M-H]-")],
                      "tier": ["Assigned"], "peak_id": ["p1"]})
    lv = EV._level_pairs({"L": f, "L@0-1800": f.copy()}, with_files=True)
    assert lv["n_files"].tolist() == [1]
    lv2 = EV._level_pairs({"L": f, "f0": f.copy()}, with_files=True)
    assert lv2["n_files"].tolist() == [2]


# ------------------------------------------------------------------------------- the run
def _stub_run(monkeypatch, tmp_path, pk, *, local=True, fail_fetch=False, residual=True, seen=None,
              cover_inputs=None):
    fake = _FakeLong(pk[pk["sample_item_id"] == "L"][["peak_id", "mz", "height", "signal_to_noise"]])
    seen = {} if seen is None else seen

    def fake_assign(sid, context="ambient-air", peaks=None, scoring=None, **kw):
        tab = peaks if peaks is not None else pk[pk["sample_item_id"] == sid]
        seen[sid] = {"peaks": None if peaks is None else peaks.copy(), "cfg": kw.get("cfg"),
                     "target_windows": kw.get("target_windows")}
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
    monkeypatch.setattr(IO, "_local_scoring_enabled", lambda: local)
    if fail_fetch:
        def boom(*a, **k):
            raise RuntimeError("server down")
        monkeypatch.setattr(IO, "fetch_slice_peaks", boom)
    else:
        monkeypatch.setattr(IO, "fetch_slice_peaks", functools.partial(IO.fetch_slice_peaks, cache_root=tmp_path / "c",
                                                                       pause_s=0))
    if cover_inputs is not None:
        real = SS.select_cover_samples

        def spy(src, **kw):
            cover_inputs.append(sorted(map(str, pd.unique(src["sample_item_id"]))))
            return real(src, **kw)
        monkeypatch.setattr(SS, "select_cover_samples", spy)
    monkeypatch.setattr(A, "run", fake_assign)
    out = tmp_path / "run"
    AB.run(peaks=pk, ts_peaks=pk, reagent="Br", batch="slice batch", out_dir=str(out), k_min=1, k_max=2,
           min_gain=0.0, n_jobs=1, resolving_power="none", residual=residual, log=lambda *a: None)
    return out, seen, fake


def test_without_the_local_scorer_a_slice_is_skipped_and_named(monkeypatch, tmp_path):
    """E: PEAKY_LOCAL_SCORING=0 -- the slice that alone holds X is never picked (no crash), X is named
    'slice_needs_local_scoring' and the rule does not hold."""
    out, seen, _ = _stub_run(monkeypatch, tmp_path, _long_file_batch(), local=False)
    sel = json.load(open(out / "batch_summary.json"))["selection"]
    assert "L@0-1800" not in seen and sel["residual"]["sample_ids"] == []
    assert sel["residual"]["n_blocked"] == 1 and sel["residual"]["skipped_slices"]["L@0-1800"] == SS.REASON_SLICE_LOCAL
    rule = sel["rule"]
    assert rule["rule_holds"] is False and rule["not_held"]["by_reason"] == {SS.REASON_SLICE_LOCAL: 1}
    tab = pd.read_csv(out / "tables" / "rule_not_held.csv")
    assert tab["reason"].tolist() == [SS.REASON_SLICE_LOCAL]


def test_a_failed_slice_read_breaks_the_rule_with_the_reason(monkeypatch, tmp_path):
    """G: a slice read that fails leaves the rule on the file averages -- rule_holds False, said why."""
    out, seen, _ = _stub_run(monkeypatch, tmp_path, _long_file_batch(), fail_fetch=True)
    sel = json.load(open(out / "batch_summary.json"))["selection"]
    assert sel["slices"]["incomplete"] is True and "server down" in sel["slices"]["skipped"]
    assert sel["rule"]["rule_holds"] is False and "server down" in sel["rule"]["slices_incomplete"]
    assert sel["rule"]["not_held"]["n"] == 0                  # nothing named: the averages hold what they see


def test_slices_are_read_after_the_cover_only_when_the_residual_stage_runs(monkeypatch, tmp_path):
    """The cover (and the episodes) never see a slice; with the residual stage off nothing is read."""
    covers = []
    out, seen, fake = _stub_run(monkeypatch, tmp_path, _long_file_batch(), cover_inputs=covers)
    assert covers and not any(SL.is_virtual_id(s) for c in covers for s in c)
    assert fake.reads                                          # the slices were read (after the cover)
    covers2 = []
    out2, _, fake2 = _stub_run(monkeypatch, tmp_path / "off", _long_file_batch(), residual=False, cover_inputs=covers2)
    assert fake2.reads == [] and "slices" not in json.load(open(out2 / "batch_summary.json"))["selection"]


def test_only_long_files_whose_peaks_could_brighten_are_read():
    """G: a long file whose not-held peaks cannot reach S/N 5 in any slice (S/N_file x sqrt(L / l) < 5) is
    left out; one with such a peak is read; a file whose column is no S/N is read whatever its peaks."""
    pk = _long_file_batch()
    pk2 = pk[pk.sample_item_id == "L"].assign(sample_item_id="M", peak_id=lambda d: "M" + d["peak_id"])
    pk2.loc[pk2.mz == 450.0, "signal_to_noise"] = 2.0          # 2 x sqrt(3) = 3.5 < 5
    t = pd.concat([pk, pk2], ignore_index=True)
    sn, rec = SS.brightness(t)
    rule = SS.bright_rule(t, brightness=sn)
    plan = SL.plan_slices(t.drop_duplicates("sample_item_id"), slice_above=60, slice_min=30)
    held = rule.held(["f0"])
    want, crec = AB._slice_candidates(plan, table=t, rule=rule, sn=sn.to_numpy(), held=held, bright_sn=5.0,
                                      batch_verdict=rec["batch_verdict"])
    assert want == ["L"] and crec["left_out"] == ["M"]
    assert crec["per_file"]["L"]["n_could_brighten"] == 1 and crec["per_file"]["M"]["n_could_brighten"] == 0
    assert crec["per_file"]["L"]["sqrt_L_over_l"] == pytest.approx(3 ** 0.5, abs=1e-3)
    assert crec["estimate"]["n_peaks"] == 41 and crec["estimate"]["files"] == 1
    # a file judged at the counting S/N cannot be bounded from its table: read
    want2, _ = AB._slice_candidates(plan, table=t, rule=rule, sn=sn.to_numpy(), held=held, bright_sn=5.0,
                                    batch_verdict={"source": LS.SNR_SOURCE_POISSON, "spearman": 0.1, "n_samples": 9})
    assert "L" in want2


def test_single_spectrum_rows_are_tagged_and_carried(monkeypatch, tmp_path):
    """F: the per-file ledger rows on a single-spectrum unit carry single_spectrum=True (here X in L's
    average and in its slice), the merged row and the unidentified-lines table read it."""
    out, seen, _ = _stub_run(monkeypatch, tmp_path, _long_file_batch())
    led_l = pd.read_csv(out / "per_file" / "L_ledger.csv")
    assert bool(led_l.loc[led_l["peak_id"] == "L_x", "single_spectrum"].iloc[0])
    assert not led_l.loc[led_l["peak_id"] != "L_x", "single_spectrum"].any()
    led_s = pd.read_csv(out / "per_file" / "L@0-1800_ledger.csv")
    assert bool(led_s.loc[led_s["peak_id"] == "L_x", "single_spectrum"].iloc[0])
    m = pd.read_csv(out / "merged_ledger.csv")
    assert "single_spectrum" in m.columns
    # the unidentified table: an unexplained bright row flagged single_spectrum
    led = pd.DataFrame({"peak_id": ["u1"], "mz": [333.3], "height": [1e5], "role": ["unexplained"],
                        "single_spectrum": [True]})
    tab = UN.build({"s1": led}, {"s1": {"noise_edge_cps": 10.0}}, pd.DataFrame(columns=["mz", "tier"]),
                   tol_ppm=6.0, offsets={})
    assert "single_spectrum" in tab.columns and bool(tab["single_spectrum"].iloc[0])


# ------------------------------------------------------------------------------- slices and the residual stage
def test_trace_first_keeps_its_residual_cap():
    assert AB._residual_cap(None, trace_first=True) == AB.TRACE_FIRST_RESIDUAL_K_MAX == 10
    assert AB._residual_cap(None, trace_first=False) is None
    assert AB._residual_cap(3, trace_first=True) == 3


def test_the_wall_per_spectrum_is_per_job():
    assert AB._s_per_spectrum_job(600.0, 2, 10) == 120.0
    assert AB._s_per_spectrum_job(600.0, 8, 4) == 600.0          # 4 files on 8 jobs: 4 ran at once
    assert AB._s_per_spectrum_job(600.0, 1, 10) == 60.0


# ------------------------------------------------------------------------------- targeted assignment of a slice
def test_a_selected_slice_runs_targeted_on_the_unit_it_was_picked_for(monkeypatch, tmp_path):
    """The slice picked for X (bright only in L's first slice) is assigned TARGETED, its target spans
    holding X (m/z 450) and nothing the cover holds; the cover files run full; --no-targeted: full."""
    from peaky.assignment import targeted as TG
    out, seen, _ = _stub_run(monkeypatch, tmp_path, _long_file_batch())
    assert "L@0-1800" in seen
    tw = seen["L@0-1800"]["target_windows"]
    assert tw is not None
    sp = TG.target_spans(tw)
    assert ((sp[:, 0] <= 450.0) & (450.0 <= sp[:, 1])).any() and not ((sp[:, 0] <= 200.0) & (200.0 <= sp[:, 1])).any()
    assert all(v["target_windows"] is None for k, v in seen.items() if not SL.is_virtual_id(k)), seen.keys()
    rec = json.load(open(out / "batch_summary.json"))["selection"]["targeted"]
    assert [p["sample_id"] for p in rec["picks"]] == ["L@0-1800"]
