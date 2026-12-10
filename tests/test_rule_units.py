"""tables/rule_units.csv: THE COVERAGE RULE's whole bright universe, one row per unit, with who holds
it, at which stage, whether only targeted picks hold it, why it is not held, and the persistent
unit a stray single sits next to (sampling.rule_units_table; docs/SAMPLING.md §3g)."""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from peaky.batch import sampling as SS
from tests.test_targeted import _BG, staged  # noqa: F401 -- the staged-batch fixture

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")


def _universe_table():
    """25 background files b00..b24 hold P (m/z 200, persistent); picks e0 (episode stage, full run),
    r0 (residual, targeted on 450), r1 (residual, full run), the slice L@0-1800 of the long file L
    (residual, targeted on 480); z is never selected. S/N = height / 2 (100 cps: S/N 50; 8 cps: S/N 4).

      200      P, persistent; r0 holds it bright too, outside r0's targets
      250      bright in e0 only
      450      bright in r0 only, r0's target
      460      bright in r0 (not its target) and r1
      470      bright in r0 only, outside r0's targets (a pick that holds a unit outside its scope)
      480      bright in the slice only (present, faint, in L's average)
      300      bright in z only: not held
      200.010  bright in z only, P absent in z, 50 ppm from P: a stray single of P
      199.990  bright in b05 only, P present in b05: a single, not a stray
      200.030  bright in z only, 150 ppm from P: beyond 1.5 HWHM, not a stray"""
    spec = {f"b{i:02d}": {200.0: 100.0} for i in range(25)}
    spec["b05"][199.990] = 100.0
    spec["e0"] = {250.0: 100.0}
    spec["r0"] = {200.0: 100.0, 450.0: 100.0, 460.0: 100.0, 470.0: 100.0}
    spec["r1"] = {460.0: 100.0}
    spec["z"] = {300.0: 100.0, 200.010: 100.0, 200.030: 100.0}
    spec["L"] = {480.0: 8.0}
    rows = []
    for i, (sid, mzh) in enumerate(spec.items()):
        t = T0 + pd.Timedelta(minutes=10 * i)
        for j, (mz, h) in enumerate(mzh.items()):
            rows.append(dict(sample_item_id=sid, datetime_utc=t, mz=float(mz), height=float(h),
                             signal_to_noise=h / 2.0, peak_id=f"{sid}_{j}", parent_sample_item_id=None))
    rows.append(dict(sample_item_id="L@0-1800", datetime_utc=T0 + pd.Timedelta(minutes=10 * (len(spec) - 1)),
                     mz=480.0, height=100.0, signal_to_noise=50.0, peak_id="Ls_0", parent_sample_item_id="L"))
    return pd.DataFrame(rows)


_STAGES = {"cover": ["b00", "b01"], "episodes": ["e0"], "residual": ["r0", "r1", "L@0-1800"]}
_SPANS = {"r0": np.array([[449.99, 450.01]]), "L@0-1800": np.array([[479.99, 480.01, 479.0, 481.0]])}


def _built(resolution=10_000.0, spans=_SPANS):
    t = _universe_table()
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    rec, nh = SS.coverage_rule_record(rule, _STAGES, residual_reason=SS.REASON_RESIDUAL_OFF)
    tab = SS.rule_units_table(rule, _STAGES, nh, peaks=t, target_spans=spans, resolution=resolution)
    return rule, nh, tab


def _row(tab, mz):
    r = tab[np.isclose(tab["unit_mz"], mz, atol=1e-4)]
    assert len(r) == 1, (mz, tab[["unit_mz"]])
    return r.iloc[0]


def test_one_row_per_universe_unit_in_ascending_mz_with_the_universe_columns():
    rule, nh, tab = _built()
    assert list(tab.columns) == SS.RULE_UNITS_COLS
    assert tab["unit"].tolist() == rule.universe["unit"].tolist()
    assert tab["unit_mz"].is_monotonic_increasing
    for c in SS.RULE_UNIVERSE_COLS:
        pd.testing.assert_series_equal(tab[c].reset_index(drop=True), rule.universe[c].reset_index(drop=True),
                                       check_names=False)


def test_holders_stages_and_targeted():
    rule, nh, tab = _built()
    got = {round(float(r["unit_mz"]), 3): (bool(r["held"]), r["held_by"], r["held_stage"], bool(r["targeted"]))
           for _, r in tab.iterrows()}
    # P: the cover files; r0 holds it bright too, but outside its targets it does not speak for the batch
    assert got[200.0] == (True, "b00;b01", "cover", False)
    assert got[250.0] == (True, "e0", "episode", False)
    assert got[450.0] == (True, "r0", "residual", True)
    # r0 is bright on 460 but 460 is not its target: the full-run pick r1 holds it
    assert got[460.0] == (True, "r1", "residual", False)
    # a slice keeps its own id and its stage reads 'slice'
    assert got[480.0] == (True, "L@0-1800", "slice", True)
    # 470: held by today's rule through r0 alone, outside r0's targets -- named, never hidden
    assert got[470.0] == (True, "r0", "residual", False)
    assert tab.attrs["n_held_outside_scope"] == 1
    # held is THE rule's held: the same mask as BrightRule.held over every selected spectrum
    every = [s for ids in _STAGES.values() for s in ids]
    assert tab["held"].tolist() == rule.held(every).tolist()


def test_not_held_rows_carry_the_reason_of_rule_not_held():
    rule, nh, tab = _built()
    miss = tab[~tab["held"]]
    assert miss["unit"].tolist() == nh["unit"].tolist()
    assert miss["not_held_reason"].tolist() == nh["reason"].tolist() == [SS.REASON_RESIDUAL_OFF] * len(nh)
    assert set(np.round(miss["unit_mz"], 3)) == {300.0, 200.01, 199.99, 200.03}
    held = tab[tab["held"]]
    assert (held["not_held_reason"] == "").all()
    assert (miss["held_by"] == "").all() and (miss["held_stage"] == "").all() and not miss["targeted"].any()
    # a not-held table that disagrees with the rule is a bug, not a row to write
    with pytest.raises(ValueError):
        SS.rule_units_table(rule, _STAGES, nh.iloc[1:], peaks=_universe_table(), target_spans=_SPANS)


def test_stray_of_names_the_nearest_persistent_unit_within_1_5_hwhm_absent_from_the_reading_s_spectrum():
    rule, nh, tab = _built(resolution=10_000.0)        # FWHM(200) = 0.02 Th: 1.5 HWHM = 0.015 Th = 75 ppm
    p_unit = int(_row(tab, 200.0)["unit"])
    assert _row(tab, 200.010)["stray_of"] == p_unit
    assert pd.isna(_row(tab, 199.990)["stray_of"])     # P is present in the single's spectrum
    assert pd.isna(_row(tab, 200.030)["stray_of"])     # 150 ppm: beyond 1.5 HWHM
    assert pd.isna(_row(tab, 300.0)["stray_of"])       # no persistent neighbour
    assert tab.loc[tab["klass"] != SS.RULE_SINGLE, "stray_of"].isna().all()
    # a narrower model: 0.75 HWHM-wide no more -> no stray
    _, _, tab2 = _built(resolution=40_000.0)           # 1.5 HWHM = 0.00375 Th at m/z 200
    assert tab2["stray_of"].isna().all()


def test_without_a_trusted_width_model_stray_of_stays_empty():
    _, _, tab = _built(resolution=None)
    assert tab["stray_of"].isna().all()


def test_the_csv_writes_empty_cells_for_no_holder_reason_or_stray():
    _, _, tab = _built()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rule_units.csv")
        tab.to_csv(p, index=False)
        back = pd.read_csv(p, keep_default_na=False)
    r = back[np.isclose(back["unit_mz"], 300.0)].iloc[0]
    assert (r["held_by"], r["held_stage"], r["stray_of"]) == ("", "", "")
    assert back[np.isclose(back["unit_mz"], 200.01)].iloc[0]["stray_of"] != ""


def test_trace_first_names_its_first_stage():
    t = _universe_table()
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    st = {"cover": ["b00"], "residual": ["r1"]}
    _, nh = SS.coverage_rule_record(rule, st, residual_reason=SS.REASON_RESIDUAL_OFF)
    tab = SS.rule_units_table(rule, st, nh, peaks=t, trace_first=True)
    assert _row(tab, 200.0)["held_stage"] == "trace-first"
    assert _row(tab, 460.0)["held_stage"] == "residual"


def test_an_empty_universe_writes_the_header():
    t = _universe_table().assign(signal_to_noise=1.0)
    rule = SS.bright_rule(t, brightness=t["signal_to_noise"].to_numpy())
    _, nh = SS.coverage_rule_record(rule, _STAGES)
    tab = SS.rule_units_table(rule, _STAGES, nh, peaks=t)
    assert list(tab.columns) == SS.RULE_UNITS_COLS and len(tab) == 0


# --------------------------------------------------------------------------- the staged batch writes it
@pytest.mark.parametrize("residual", [True, False])
def test_assign_batch_writes_rule_units_beside_rule_not_held(staged, residual):
    """The staged batch with S/N = height / 50: the background is bright everywhere, also in the targeted
    residual picks z1 / z2, which hold it outside their targets."""
    from tests.test_targeted import _table
    tab = _table()
    tab["signal_to_noise"] = tab["height"] / 50.0
    assert (tab.loc[(tab["sample_item_id"] == "z1") & tab["mz"].isin(_BG), "signal_to_noise"] >= SS.BRIGHT_SN).all()
    with tempfile.TemporaryDirectory() as d:
        summ = staged(d, tab=tab, residual=residual)
        units = pd.read_csv(os.path.join(d, "tables", "rule_units.csv"), keep_default_na=False)
        nh = pd.read_csv(os.path.join(d, "tables", "rule_not_held.csv"))
        assert list(units.columns) == SS.RULE_UNITS_COLS
        assert len(units) == summ["selection"]["rule"]["n_universe"]
        held = units["held"].astype(str) == "True"
        miss = units[~held]
        assert miss["unit"].tolist() == nh["unit"].tolist()
        assert miss["not_held_reason"].tolist() == nh["reason"].tolist()
        assert int(held.sum()) == list(summ["selection"]["rule"]["held"].values())[-1]["n"]
        assert (units.loc[held, "held_by"] != "").all()
        bg = units[units["unit_mz"].round(0).isin(_BG)]
        # the background: held by the cover only (the targeted residual picks hold it bright, outside scope)
        assert len(bg) and (bg["held_stage"] == "cover").all()
        assert (bg["held_by"] == "a0;a1").all() and not bg["targeted"].astype(str).eq("True").any()
        if residual:
            assert len(nh) == 0
            r500 = units[units["unit_mz"].round(0) == 500.0].iloc[0]
            assert r500["held_stage"] == "residual" and "z1" in r500["held_by"].split(";")
            assert str(r500["targeted"]) == "True"
        else:
            assert len(nh) and set(nh["reason"]) == {SS.REASON_RESIDUAL_OFF}
