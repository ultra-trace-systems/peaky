"""levels.sameair: the other reagent channel of the same TOF on the same air -- hourly residual series (common mode
removed), the cross fact's calibrated bar and text, the registration anchors (offset from the files' positions,
occurrence from the trace, the heavy twin by its height) and the axis refitted with them. Synthetic, offline."""
import json

import numpy as np
import pandas as pd
import pytest

from peaky.assignment.levels import sameair as SA
from peaky.batch import tofaxis as TA
from peaky.chem import chemistry as C

ACIDS = [f"C{k}H{2 * k - 2}O4" for k in range(3, 13)]
HOURS = 48


def _ts(neutrals, adducts, *, seed, own=None, trend=None, per_hour=3, mz_ppm=0.0, twin=None):
    """A batch time series: per_hour spectra an hour over HOURS hours; each (neutral, adduct) M0 trace = a common
    trend + the neutral's own walk (shared across channels when ``own`` is given) + noise. ``twin`` = {adduct: ratio}
    adds a heavy-twin peak at M0 + the Br shift with that height ratio."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-09-01", tz="UTC")
    trend = trend if trend is not None else np.cumsum(rng.normal(0, 0.5, HOURS))
    rows = []
    for n in neutrals:
        w = own[n] if own is not None else np.cumsum(rng.normal(0, 0.3, HOURS))
        for a in adducts:
            mz0 = C.ion_mz(n, a) * (1 + mz_ppm * 1e-6)
            for h in range(HOURS):
                for k in range(per_hour):
                    sid = f"s{h}_{k}"
                    ht = float(np.exp(10 + trend[h] + w[h] + rng.normal(0, 0.05)))
                    rows.append(dict(sample_item_id=sid, datetime_utc=t0 + pd.Timedelta(hours=h, minutes=10 * k),
                                     role="M0", neutral_formula=n, adduct=a, height=ht, mz=mz0))
                    if twin and a in twin:
                        rows.append(dict(sample_item_id=sid, datetime_utc=t0 + pd.Timedelta(hours=h, minutes=10 * k),
                                         role="iso_child", neutral_formula=None, adduct=None, height=ht * twin[a],
                                         mz=mz0 + SA.TWIN_SHIFT["Br"]))
    return pd.DataFrame(rows)


def _walks(neutrals, seed=11):
    rng = np.random.default_rng(seed)
    return {n: np.cumsum(rng.normal(0, 0.3, HOURS)) for n in neutrals}


def test_hourly_residuals_take_away_the_common_mode():
    ts = _ts(ACIDS[:3], ["[M-H]-"], seed=1)
    s = SA.hourly_cm(ts)
    assert set(s) == {(n, "[M-H]-") for n in ACIDS[:3]} and len(next(iter(s.values()))) == HOURS
    # per hour the residuals of all series sum to ~0 around the median: the trend is gone
    M = pd.concat(s.values(), axis=1)
    assert float(M.median(axis=1).abs().max()) < 0.3
    assert SA.hourly_cm(ts.drop(columns=["datetime_utc"])) is None


def test_the_cross_bar_is_calibrated_against_formula_neighbours_and_lifts_shared_signal_only():
    own = _walks(ACIDS)
    me = SA.hourly_cm(_ts(ACIDS, ["[M-H]-", "[M+Br]-"], seed=2, own=own))
    partner = SA.SameAir.from_frames("nitrate run", "NO3", _ts(ACIDS, ["[M+NO3]-"], seed=3, own=own))
    cal = SA.calibration(me, "[M+Br]-", partner)
    assert cal["n"] == len(ACIDS) and cal["bar"] == SA.RT.ROUTE_FACT_GRID[0]
    keys = [("C5H8O4", "[M-H]-"), ("C5H8O4", "[M+Br]-"), ("C5H9NO5", "[M-H]-")]
    f = SA.cross_facts(keys, me, "[M+Br]-", partner, cal)
    assert f[0].startswith("same neutral through the other reagent (nitrate run: C5H8O4 [M+NO3]-)") and f[1] and not f[2]
    # independent walks in the partner: no bar, no fact
    alone = SA.SameAir.from_frames("nitrate run", "NO3", _ts(ACIDS, ["[M+NO3]-"], seed=3))
    cal2 = SA.calibration(me, "[M+Br]-", alone)
    assert cal2["bar"] is None and not any(SA.cross_facts(keys, me, "[M+Br]-", alone, cal2))
    assert SA.calibration_text(cal2).startswith("no same-air bar")


def test_registration_anchors_and_the_refitted_axis():
    neu = ACIDS[4:]                                        # C7..C12 diacids: [M+Br]- at m/z ~238-308
    own = _walks(neu, seed=5)
    me_ts = _ts(neu, ["[M+Br]-"], seed=6, own=own, mz_ppm=1.0, twin={"[M+Br]-": 0.95})
    me = SA.hourly_cm(me_ts)
    levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+NO3]-", evidence_level="4b"))
    partner = SA.SameAir.from_frames("nitrate run", "NO3", _ts(neu, ["[M+NO3]-"], seed=7, own=own), levels=levels)
    pf = {f"f{i}": pd.DataFrame(dict(role="M0", neutral_formula=neu, adduct="[M+Br]-",
                                     mz=[C.ion_mz(n, "[M+Br]-") * (1 + (1.0 + 0.3 * (i - 1)) * 1e-6) for n in neu]))
          for i in range(3)}
    A = SA.anchor_rows(me_ts, pf, me, "[M+Br]-", partner, 0.5)
    assert len(A) == len(neu) and (A.source == SA.ANCHOR_SOURCE).all() and A.twin_ok.all()
    assert A.offset_ppm.to_numpy() == pytest.approx(1.0, abs=0.01) and (A.occurrence == 1.0).all()
    # a too-weak twin (a non-Br ion at the cluster's mass) is refused; fewer than ANCHOR_MIN_FILES files: no anchor
    weak = _ts(neu, ["[M+Br]-"], seed=6, own=own, mz_ppm=1.0, twin={"[M+Br]-": 0.2})
    assert not SA.anchor_rows(weak, pf, me, "[M+Br]-", partner, 0.5).twin_ok.any()
    assert SA.anchor_rows(me_ts, dict(list(pf.items())[:2]), me, "[M+Br]-", partner, 0.5).empty
    # a partner pair below 4b is no anchor
    p5 = SA.SameAir.from_frames("nitrate run", "NO3", _ts(neu, ["[M+NO3]-"], seed=7, own=own),
                                levels=levels.assign(evidence_level="5a"))
    assert SA.anchor_rows(me_ts, pf, me, "[M+Br]-", p5, 0.5).empty
    # the refit: reference ions to m/z 200 at +1 ppm, the anchors carry the span to the top anchor
    mz = np.linspace(80, 200, 8)
    ref = pd.DataFrame(dict(mz_theory=mz, offset_ppm=1.0, sigma_ppm=0.5, occurrence=1.0, height=1.0, found=True,
                            source="reagent"))
    ax, t = SA.register_axis(ref, A)
    assert ax.last == pytest.approx(A.mz_theory.max()) and ax.a == pytest.approx(1.0, abs=0.2)
    assert (t.loc[t.source == SA.ANCHOR_SOURCE, "tof_axis_use"] == "").all()
    ax0, _ = TA.fit_from_table(ref)
    assert ax0.last == pytest.approx(200.0) and ax0.extrapolated(250.0) and not ax.extrapolated(250.0)


def test_a_partner_pair_below_its_first_anchor_is_no_registration_anchor():
    """The 5a ceiling left the below-the-first-anchor side (tof_below_span), but a position the partner's axis
    does not calibrate still anchors nothing: the registration reads tof_extrapolated OR tof_below_span."""
    neu = ACIDS[4:]
    own = _walks(neu, seed=5)
    me_ts = _ts(neu, ["[M+Br]-"], seed=6, own=own, mz_ppm=1.0, twin={"[M+Br]-": 0.95})
    me = SA.hourly_cm(me_ts)
    pf = {f"f{i}": pd.DataFrame(dict(role="M0", neutral_formula=neu, adduct="[M+Br]-",
                                     mz=[C.ion_mz(n, "[M+Br]-") * (1 + (1.0 + 0.3 * (i - 1)) * 1e-6) for n in neu]))
          for i in range(3)}

    def partner(**flags):
        levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+NO3]-", evidence_level="4b", **flags))
        return SA.SameAir.from_frames("nitrate run", "NO3", _ts(neu, ["[M+NO3]-"], seed=7, own=own), levels=levels)

    assert len(SA.anchor_rows(me_ts, pf, me, "[M+Br]-", partner(tof_extrapolated=False, tof_below_span=False),
                              0.5)) == len(neu)
    assert SA.anchor_rows(me_ts, pf, me, "[M+Br]-", partner(tof_extrapolated=False, tof_below_span=True), 0.5).empty
    assert SA.anchor_rows(me_ts, pf, me, "[M+Br]-", partner(tof_extrapolated="True", tof_below_span="False"),
                          0.5).empty


def test_a_partner_pair_above_its_last_anchor_is_no_registration_anchor():
    """The 5a ceiling left the above-the-last-anchor side too (tof_above_span, 2026-11-16), but the registration
    still takes no anchor there: it reads tof_extrapolated, tof_below_span OR tof_above_span."""
    neu = ACIDS[4:]
    own = _walks(neu, seed=5)
    me_ts = _ts(neu, ["[M+Br]-"], seed=6, own=own, mz_ppm=1.0, twin={"[M+Br]-": 0.95})
    me = SA.hourly_cm(me_ts)
    pf = {f"f{i}": pd.DataFrame(dict(role="M0", neutral_formula=neu, adduct="[M+Br]-",
                                     mz=[C.ion_mz(n, "[M+Br]-") * (1 + (1.0 + 0.3 * (i - 1)) * 1e-6) for n in neu]))
          for i in range(3)}

    def partner(**flags):
        levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+NO3]-", evidence_level="4b", **flags))
        return SA.SameAir.from_frames("nitrate run", "NO3", _ts(neu, ["[M+NO3]-"], seed=7, own=own), levels=levels)

    none = dict(tof_extrapolated=False, tof_below_span=False, tof_above_span=False)
    assert len(SA.anchor_rows(me_ts, pf, me, "[M+Br]-", partner(**none), 0.5)) == len(neu)
    assert SA.anchor_rows(me_ts, pf, me, "[M+Br]-", partner(**dict(none, tof_above_span="True")), 0.5).empty


def test_a_partner_read_from_its_run_dir_keeps_the_above_span_flag(tmp_path):
    """from_run_dir keeps tof_above_span from the partner's levels table (else its high pairs would anchor)."""
    run = tmp_path / "run"
    (run / "per_file").mkdir(parents=True)
    (run / "batch_summary.json").write_text(json.dumps({"reagent": "NO3"}))
    lv = pd.DataFrame(dict(neutral_formula=["C2H2O4"], adduct=["[M+NO3]-"], evidence_level=["4b"],
                           tof_extrapolated=["False"], tof_below_span=["False"], tof_above_span=["True"], mz=["150"]))
    p = run / "levels_pairs.csv"
    lv.to_csv(p, index=False)
    sa = SA.SameAir.from_run_dir(str(run), levels=str(p))
    assert "tof_above_span" in sa.levels.columns


# --------------------------------------------------------------------------- through level_source
def _ledgers(rows, n_files=3, ppm=1.0):
    from tests.test_levels_tof_facts import _ledger
    return {f"f{i}": _ledger(rows, ppm=ppm) for i in range(n_files)}


def test_the_same_neutral_through_the_other_reagent_lifts_a_pinned_tof_pair_to_4a():
    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import source as SRC
    from tests.test_levels_tof import TOF, _summary
    own = _walks(ACIDS, seed=21)
    me_ts = _ts(ACIDS, ["[M-H]-"], seed=22, own=own)        # no cluster here: no route fact possible
    partner = SA.SameAir.from_frames("bromide run", "Br", _ts(ACIDS, ["[M+Br]-"], seed=23, own=own))
    src = EV.source_from_frames(_ledgers([(n, "[M-H]-") for n in ACIDS], ppm=0.0),
                                run_inputs=SRC.RunInputs(summary=_summary(TOF), ts=me_ts), mode="run")
    out = EV.level_source(src, same_air=partner).set_index(["neutral_formula", "adduct"])
    r = out.loc[("C5H8O4", "[M-H]-")]
    assert r.evidence_level == "4a" and "same neutral through the other reagent (bromide run" in r.positive_fact
    assert r.tof_route_fact == "" and src.same_air_record["bar"] is not None
    # without the partner: no fact, 4b
    src2 = EV.source_from_frames(_ledgers([(n, "[M-H]-") for n in ACIDS], ppm=0.0),
                                 run_inputs=SRC.RunInputs(summary=_summary(TOF), ts=me_ts), mode="run")
    assert EV.level_source(src2).set_index(["neutral_formula", "adduct"]).loc[("C5H8O4", "[M-H]-"), "evidence_level"] == "4b"


def test_registration_refits_the_source_axis_with_the_partner_anchors():
    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import context as CX
    from peaky.assignment.levels import source as SRC
    from tests.test_levels_tof import TOF, _summary
    neu = ACIDS[4:]                                          # [M+NO3]- at m/z ~222-292
    own = _walks(neu, seed=31)
    me_ts = _ts(neu, ["[M+NO3]-"], seed=32, own=own, mz_ppm=0.4)
    levels = pd.DataFrame(dict(neutral_formula=neu, adduct="[M+Br]-", evidence_level="4b"))
    partner = SA.SameAir.from_frames("bromide run", "Br", _ts(neu, ["[M+Br]-"], seed=33, own=own), levels=levels)
    s = _summary(TOF)
    ref_mz = np.linspace(80, 200, 8)
    table = pd.DataFrame(dict(mz_theory=ref_mz, offset_ppm=0.4, sigma_ppm=0.5, occurrence=1.0, height=1.0,
                              found=True, source="reagent"))
    s["mass_axis"] = {"tof_axis": {"fitted": True, **TA.fit_from_table(table)[0].as_dict()}}
    src = EV.source_from_frames(_ledgers([(n, "[M+NO3]-") for n in neu], ppm=0.4),
                                run_inputs=SRC.RunInputs(summary=s, ts=me_ts), mode="run")
    assert CX.tof_axis_of(src.summary).extrapolated(260.0)
    out = EV.level_source(src, same_air=partner, axis_table=table)
    ax = CX.tof_axis_of(src.summary)
    reg = src.summary["mass_axis"]["tof_axis"]["registered"]
    assert reg["n_used"] == len(neu) and reg["last_before"] == pytest.approx(200.0) and not ax.extrapolated(260.0)
    assert not out["tof_extrapolated"].any()


def test_registration_extends_the_axis_and_never_reshapes_its_interior():
    mz = np.linspace(80, 250, 9)
    ref = pd.DataFrame(dict(mz_theory=mz, offset_ppm=1.0, sigma_ppm=0.5, occurrence=1.0, height=1.0, found=True,
                            source="reagent"))
    inside = pd.DataFrame(dict(mz_theory=[150.0, 170.0, 190.0, 210.0], offset_ppm=4.0, sigma_ppm=0.6, occurrence=1.0,
                               height=np.nan, found=True, twin_ok=True, source=SA.ANCHOR_SOURCE))
    ax0, _ = TA.fit_from_table(ref)
    ax, _t = SA.register_axis(ref, inside)
    assert ax.as_dict() == ax0.as_dict()                       # interior anchors leave the reference fit alone
    beyond = inside.assign(mz_theory=[240.0, 260.0, 280.0, 300.0], offset_ppm=1.2)
    ax2, t2 = SA.register_axis(ref, beyond)
    assert ax2.last == pytest.approx(300.0) and ax2.a == pytest.approx(1.0, abs=0.3)
    assert set(t2.loc[t2.source == SA.ANCHOR_SOURCE, "mz_theory"]) == {240.0, 260.0, 280.0, 300.0}


def test_the_acid_twin_opens_a_tof_bromide_cluster_split_over_the_minimum_carbon_rule():
    """C4H8O2.Br- is the deprotonated C4H9BrO2 -- kept out of the space by bromine's minimum-carbon rule, yet the
    same ion: on a TOF it opens the split. A saturated neutral's twin (C4H10O.Br-: C4H11BrO, DBE -1) is no molecule
    and opens nothing."""
    from peaky.assignment import evidence as EV
    from peaky.assignment.levels import source as SRC
    from tests.test_levels_tof import TOF, _summary
    from tests.test_levels_tof_facts import _ledger
    s = _summary(TOF)
    s["reagent"] = "Br"
    out = EV.level_source(EV.source_from_frames({"f1": _ledger([("C4H8O2", "[M+Br]-"), ("C4H10O", "[M+Br]-")])},
                                                run_inputs=SRC.RunInputs(summary=s), mode="adapted"))
    out = out.set_index(["neutral_formula", "adduct"])
    r = out.loc[("C4H8O2", "[M+Br]-")]
    assert not r.split_pinned and "C4H9BrO2 [M-H]-" in r.split_how
    assert out.loc[("C4H10O", "[M+Br]-"), "split_pinned"]
