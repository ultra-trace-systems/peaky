"""The acid-cluster side channel end to end (assignment/acid_clusters.py): the
chemistry declaration, assign.run's routing of a decomposition side channel, the
pass-3 commit (case a) and the late relabel (case b) printing ONE reading per ion
in an open TOF file, never displacing another ion, never on a closed file or an
Orbitrap / unknown-class run, the same-ion bookkeeping of tiers / levels / merge,
the pass-7 certificate and the batch records. Synthetic frames and offline runs."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import acid_clusters as AC
from peaky.assignment import assign as A
from peaky.assignment import certified_neutral as CN
from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment import tiers as TI
from peaky.assignment.levels import context as CX
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import space as SP
from peaky.assignment.passes import config as PCfg
from peaky.assignment.passes import core as PC
from peaky.assignment.passes import directors as D
from peaky.batch import assign_batch as AB
from peaky.chem import chemistry as C
from peaky.chem import profiles as P
from peaky.io import io_mascope as IO

from test_acid_cluster_gate import ANCHORS, CH, NO3, _cfg, _ledger

D13 = 1.0033548378


@pytest.fixture(autouse=True)
def _forget_offline_samples():
    yield
    for sid in list(IO._OFFLINE):
        if sid.startswith("acid-"):
            IO.unregister_offline_sample(sid)


# --------------------------------------------------------------------------- the declaration
def test_the_channel_is_the_same_ion_as_the_organonitrate_reading_and_no_server_mechanism():
    for y in ("C10H16O3", "C5H8O4", "C20H30O9"):
        z = AC._add(y, "HNO3")
        assert C.ion_mz(y, CH) == pytest.approx(C.ion_mz(z, NO3), abs=1e-9)
        assert C.ion_mz(y, CH) == pytest.approx(C.ion_mz(AC._add(y, "HNO3", 2), "[M-H]-"), abs=1e-9)
    assert C.ion_mz("C10H16O3", CH) == pytest.approx(309.0939, abs=1e-4)     # the pinonic acid cluster
    assert CH not in IO.ADDUCT_TO_MECH and C.ACID_CLUSTER_CHANNELS[CH] == ("HNO3", NO3)
    assert C.adduct_group(CH) == {"H": 1, "N": 2, "O": 6}
    assert PC._mech_to_adduct({"ion_formula": "C10H17N2O9-", "compound_formula": "C10H16O3"}) == CH


def test_one_ion_key_in_tiers_levels_and_the_merge():
    y, z = "C10H16O3", "C10H17NO6"
    assert TI._ion_counts(y, CH) == TI._ion_counts(z, NO3) == TI._ion_counts("C10H18N2O9", "[M-H]-")
    assert SP.ion_counts_of(y, CH) == SP.ion_counts_of(z, NO3)
    assert RT.ion_key(y, CH) == RT.ion_key(z, NO3)
    assert AB._ion_key(y, CH) == AB._ion_key(z, NO3) == "C10H17N2O9-"
    # the tier engine drops the organonitrate as a same-ion decomposition, never a competitor
    kept, n = TI._drop_decomposition_aliases({"neutral_formula": y, "adduct": CH},
                                             [{"formula": z, "adduct": NO3}, {"formula": "C11H21O8", "adduct": NO3}])
    assert n == 1 and kept == [{"formula": "C11H21O8", "adduct": NO3}]


# --------------------------------------------------------------------------- assign.run routing
NO3_MZ = [C.ion_mz("C5H8O4", NO3), C.ion_mz("C5H8O4", "[M-H]-"), 140.2]


def _offline(sid, adducts, mzs, cfg):
    tbl = pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(mzs))], "mz": mzs,
                        "height": [5e4, 2e4, 1e4, 300.0, 200.0][:len(mzs)]})
    lines: list = []
    out = A.run(sid, "ambient-air", cfg=cfg, peaks=tbl, adducts=list(adducts), use_cache=False,
                log=lines.append, resolving_power=None)
    return out, lines


def test_assign_run_routes_the_declared_acid_cluster_past_the_mechanism_check():
    cfg = PCfg.PassConfig()
    P.apply_side_channels(cfg, P.NO3)
    out, lines = _offline("acid-route", P.NO3.adducts, NO3_MZ, cfg)
    assert cfg.acid_cluster_channels == (CH,)
    assert not any("no server mechanism" in ln for ln in lines)
    assert any("acid cluster(s) ['[M+HNO3+NO3]-'] to pass 3" in ln for ln in lines)
    assert any("adducts=['[M+NO3]-', '[M-H]-']" in ln for ln in lines)       # never a scored channel
    assert CH not in str(cfg.mechanism_ids) and IO.ADDUCT_TO_MECH[NO3] in IO._OFFLINE["acid-route"][1]
    rec = out["stats"]["acid_clusters"]
    assert rec["channel"] == CH and not rec["acted"]               # no class (offline, no width model)
    assert out["stats"]["side_channels"] == []                     # recorded, not opened
    # closed by an explicit empty choice: no record, no gate
    off = PCfg.PassConfig()
    P.apply_side_channels(off, P.NO3, explicit=())
    out, lines = _offline("acid-route-off", P.NO3.adducts, NO3_MZ, off)
    assert off.acid_cluster_channels == () and out["stats"]["acid_clusters"] is None
    assert not any("acid-cluster" in ln for ln in lines)


def test_no_acid_cluster_on_a_run_without_the_base_channel():
    br = [78.9183, 80.9163, C.ion_mz("C5H8O4", "[M+Br]-")]
    cfg = PCfg.PassConfig(side_channels=(CH,))
    out, lines = _offline("acid-br", P.BR.adducts, br, cfg)
    assert cfg.acid_cluster_channels == () and out["stats"]["acid_clusters"] is None
    assert any("[M+HNO3+NO3]- skipped (base channel [M+NO3]- not a run channel)" in ln for ln in lines)
    # the bromide profile declares none
    assert P.apply_side_channels(PCfg.PassConfig(), P.BR) == ()


# --------------------------------------------------------------------------- the resolver
def _scorer(rows):
    """A fake scorer: for each proposed x, the [M+NO3]- base row on the peak `rows[x]` gives (and an [M-H]- row
    of x on no peak, which the resolver must ignore)."""
    def fn(client, sid, formulas, mechanism_ids=None):
        out = []
        for x in formulas:
            if x not in rows:
                continue
            pid, score = rows[x]
            ion = C.format_formula({k: v for k, v in {**C.parse_formula(x),
                                                      "N": C.parse_formula(x).get("N", 0) + 1,
                                                      "O": C.parse_formula(x)["O"] + 3}.items()}) + "-"
            out.append(dict(compound_formula=x, ion_formula=ion, is_base=True, ion_score=score, compound_score=score,
                            iso_score=np.nan, sample_peak_id=pid, ppm_error=0.4, theo_mz=0.0, iso_label="M0"))
            out.append(dict(compound_formula=x, ion_formula=AC._add(x, "H", -1) + "-", is_base=True, ion_score=0.99,
                            compound_score=0.99, iso_score=np.nan, sample_peak_id=None, ppm_error=0.1,
                            theo_mz=0.0, iso_label="M0"))
        return pd.DataFrame(out)
    return fn


def _commit(led, pid, n, a, *, tier="Assigned", method="cheminfo+grid"):
    L.commit_assignment(led, pid, neutral_formula=n, adduct=a, ion_formula=AB._ion_key(n, a), ion_score=0.88,
                        compound_score=0.88, ppm_error=0.7, pass_no=1, method=method, confidence="Good",
                        commentary="x")
    led.loc[led["peak_id"] == pid, "tier"] = tier


def _open_file(klass="tof"):
    led = _ledger(partner_of=ANCHORS[:10])
    cfg = _cfg(klass)
    rec, state = AC.gate(led, cfg, CH)
    return led, cfg, rec, state


def _row(led, pid):
    return led.loc[led["peak_id"] == pid].iloc[0]


def test_an_unexplained_partner_is_committed_as_the_anchors_cluster():
    led, cfg, rec, state = _open_file()
    y, x = ANCHORS[0], AC._add(ANCHORS[0], "HNO3")
    s = AC.commit_partners(None, "s", led, cfg, rec, state, score_fn=_scorer({x: ("q0", 0.9)}), log=lambda *_: None)
    assert s["committed"] == 1 and rec["committed"] == 1
    r = _row(led, "q0")
    assert (r["neutral_formula"], r["adduct"], r["method"], r["pass_no"]) == (y, CH, "cluster:HNO3", 3)
    alts = json.loads(r["alternatives"])
    assert alts[0]["formula"] == x and alts[0]["adduct"] == NO3 and "same ion" in alts[0]["note"]
    assert "anchor" in r["commentary"] and "decoys" in r["commentary"]
    assert rec["readings"][0]["how"] == "committed" and rec["unscored"] == 9      # the others were not scored


def test_the_scorer_must_read_the_pairs_own_partner_and_score_above_the_series_bar():
    led, cfg, rec, state = _open_file()
    x0, x1 = AC._add(ANCHORS[0], "HNO3"), AC._add(ANCHORS[1], "HNO3")
    s = AC.commit_partners(None, "s", led, cfg, rec, state,
                           score_fn=_scorer({x0: ("q5", 0.9), x1: ("q1", cfg.series_min_score - 0.05)}),
                           log=lambda *_: None)
    assert s["committed"] == 0
    assert _row(led, "q0")["role"] == L.ROLE_UNEXPLAINED and _row(led, "q1")["role"] == L.ROLE_UNEXPLAINED


def test_a_partner_committed_to_another_ion_is_never_displaced():
    led, cfg, rec, state = _open_file()
    _commit(led, "q0", "C24H32O12", "[M-H]-")
    x = AC._add(ANCHORS[0], "HNO3")
    AC.commit_partners(None, "s", led, cfg, rec, state, score_fn=_scorer({x: ("q0", 0.9)}), log=lambda *_: None)
    AC.relabel_partners(led, rec, state, log=lambda *_: None)
    r = _row(led, "q0")
    assert (r["neutral_formula"], r["adduct"]) == ("C24H32O12", "[M-H]-") and rec["conflicts"] == 1


def test_a_committed_organonitrate_reading_is_relabelled_ion_score_and_tier_unchanged():
    led, cfg, rec, state = _open_file()
    y = ANCHORS[2]
    z = AC._add(y, "HNO3")
    _commit(led, "q2", z, NO3)
    before = _row(led, "q2")
    out = AC.relabel_partners(led, rec, state, log=lambda *_: None)
    r = _row(led, "q2")
    assert out["relabelled"] == 1 and (r["neutral_formula"], r["adduct"]) == (y, CH)
    for col in ("ion_formula", "ion_score", "ppm_error", "tier", "pass_no", "method", "mz"):
        assert r[col] == before[col], col
    assert AB._ion_key(r["neutral_formula"], r["adduct"]) == AB._ion_key(z, NO3)
    assert json.loads(r["alternatives"])[-1]["formula"] == z and f"Ion identical to {z} {NO3}" in r["commentary"]
    # (Y + 2 HNO3) [M-H]- -- the same ion -- takes the same reading
    led2, cfg2, rec2, state2 = _open_file()
    _commit(led2, "q3", AC._add(ANCHORS[3], "HNO3", 2), "[M-H]-")
    AC.relabel_partners(led2, rec2, state2, log=lambda *_: None)
    assert tuple(_row(led2, "q3")[["neutral_formula", "adduct"]]) == (ANCHORS[3], CH)


def test_a_relabel_restamps_the_rows_satellites_and_the_ledger_stays_valid():
    """The relabelled row's 13C child names its parent by the new identity (ledger invariant I2)."""
    y = ANCHORS[2]
    z = AC._add(y, "HNO3")
    led = _ledger(partner_of=ANCHORS[:10], extra=[(C.ion_mz(z, NO3) + D13, 1e3)])
    rec, state = AC.gate(led, _cfg("tof"), CH)
    _commit(led, "q2", z, NO3)
    L.attach_isotopologue(led, "x0", "q2", iso_label="13C")
    assert L.validate(led) == []
    out = AC.relabel_partners(led, rec, state, log=lambda *_: None)
    assert out["relabelled"] == 1 and tuple(_row(led, "q2")[["neutral_formula", "adduct"]]) == (y, CH)
    kid = _row(led, "x0")
    assert kid["role"] == L.ROLE_ISO and kid["parent_peak_id"] == "q2"
    assert (kid["parent_neutral_formula"], kid["parent_adduct"]) == (y, CH)
    assert L.validate(led) == []


def test_cases_a_and_b_print_the_same_reading_in_one_file():
    """One file, one rule: the ion pass 1 reached (committed as the organonitrate) and the ion it did not
    (unexplained) both read as the anchor's cluster -- the reading does not depend on pass order."""
    led, cfg, rec, state = _open_file()
    _commit(led, "q1", AC._add(ANCHORS[1], "HNO3"), NO3)
    x0 = AC._add(ANCHORS[0], "HNO3")
    AC.commit_partners(None, "s", led, cfg, rec, state, score_fn=_scorer({x0: ("q0", 0.9)}), log=lambda *_: None)
    AC.relabel_partners(led, rec, state, log=lambda *_: None)
    for pid, y in (("q0", ANCHORS[0]), ("q1", ANCHORS[1])):
        r = _row(led, pid)
        assert (r["neutral_formula"], r["adduct"]) == (y, CH), pid
        assert json.loads(r["alternatives"])[-1] == {**json.loads(r["alternatives"])[-1],
                                                     "formula": AC._add(y, "HNO3"), "adduct": NO3}
    assert rec["committed"] == 1 and rec["relabelled"] == 1 and rec["conflicts"] == 0


def test_the_cluster_reading_needs_its_anchor():
    """No anchor, no cluster: a peak at a would-be cluster of a neutral the file never committed on [M+NO3]-
    (a +-CH2 homolog of an anchor, say) is neither committed nor relabelled -- no homolog bridge for nitrate."""
    y = ANCHORS[0]
    hom = AC._add(y, "CH2")
    led = _ledger(partner_of=ANCHORS[:10], extra=[(C.ion_mz(hom, CH), 1e4)])
    cfg = _cfg()
    rec, state = AC.gate(led, cfg, CH)
    assert hom not in state["partners"]
    seen = []

    def fn(client, sid, formulas, mechanism_ids=None):
        seen.extend(formulas)
        return pd.DataFrame()
    AC.commit_partners(None, "s", led, cfg, rec, state, score_fn=fn, log=lambda *_: None)
    assert AC._add(hom, "HNO3") not in seen and seen == sorted(AC._add(a, "HNO3") for a in ANCHORS[:10])
    _commit(led, "x0", AC._add(hom, "HNO3"), NO3)
    AC.relabel_partners(led, rec, state, log=lambda *_: None)
    assert tuple(_row(led, "x0")[["neutral_formula", "adduct"]]) == (AC._add(hom, "HNO3"), NO3)
    # an anchor that left the base channel by the relabel stage takes no cluster either
    led2, cfg2, rec2, state2 = _open_file()
    _commit(led2, "q4", AC._add(ANCHORS[4], "HNO3"), NO3)
    led2.loc[led2["peak_id"] == "a4", "role"] = L.ROLE_UNEXPLAINED
    AC.relabel_partners(led2, rec2, state2, log=lambda *_: None)
    assert _row(led2, "q4")["adduct"] == NO3


def test_the_bromide_hx_resolver_keeps_its_homolog_bridge(monkeypatch):
    """The halide resolver is unchanged: it still proposes the +-CH2 homologs of its anchors."""
    y = "C5H8O4"
    led = L.new_ledger(pd.DataFrame({"peak_id": ["a", "h"], "mz": [C.ion_mz(y, "[M+Br]-"),
                                                                  C.ion_mz(AC._add(AC._add(y, "CH2"), "HBr"), "[M+Br]-")],
                                     "height": [5e4, 1e4]}))
    _commit(led, "a", y, "[M+Br]-")
    seen = []
    monkeypatch.setattr(IO, "score_candidates", lambda c, s, f, mechanism_ids=None: seen.extend(f) or pd.DataFrame())
    from peaky.chem import contexts as X
    prof = X.run_profile(X.get_context("ambient-air"), reagent="Br", instrument_class=None)
    D._resolve_hx_clusters(None, "s", led, prof, PCfg.PassConfig(height_cutoff_cps=10.0), "Br", "HBr",
                           log=lambda *_: None)
    assert AC._add(AC._add(y, "CH2"), "HBr") in seen


def test_a_closed_file_and_an_orbitrap_or_unknown_class_change_no_row():
    led = _ledger(partner_of=ANCHORS[:2])          # 2 pairs: closed
    _commit(led, "q1", AC._add(ANCHORS[1], "HNO3"), NO3)
    cfg = _cfg()
    rec, state = AC.gate(led, cfg, CH)
    snap = led.to_csv(index=False)
    assert not rec["open"]
    AC.commit_partners(None, "s", led, cfg, rec, state, score_fn=_scorer({}), log=lambda *_: None)
    AC.relabel_partners(led, rec, state, log=lambda *_: None)
    assert led.to_csv(index=False) == snap
    for klass in ("orbitrap", None):
        led, cfg, rec, state = _open_file(klass)
        _commit(led, "q1", AC._add(ANCHORS[1], "HNO3"), NO3)
        snap = led.to_csv(index=False)
        assert rec["open"] and not rec["acted"]
        AC.commit_partners(None, "s", led, cfg, rec, state,
                           score_fn=_scorer({AC._add(ANCHORS[0], "HNO3"): ("q0", 0.9)}), log=lambda *_: None)
        AC.relabel_partners(led, rec, state, log=lambda *_: None)
        assert led.to_csv(index=False) == snap, klass


def test_after_the_existing_nitrate_relabel_the_organonitrate_twin_takes_the_cluster_reading():
    """Order: the TOF commit-time rule first re-reads (Y + 2 HNO3) [M-H]- as (Y + HNO3) [M+NO3]-
    (`_nitrate_cluster_reading`); in an open file the late relabel then reads that as Y's cluster."""
    y = ANCHORS[5]
    z, z2 = AC._add(y, "HNO3"), AC._add(y, "HNO3", 2)
    led, cfg, rec, state = _open_file()
    from peaky.chem import contexts as X
    prof = X.run_profile(X.get_context("clean-chamber"), reagent="NO3", instrument_class="tof")
    w = PC._prefer_adduct_reading(pd.Series({"neutral": z2, "adduct": "[M-H]-"}), cfg, prof)
    assert (w["neutral"], w["adduct"]) == (z, NO3)
    _commit(led, "q5", w["neutral"], w["adduct"])
    AC.relabel_partners(led, rec, state, log=lambda *_: None)
    assert tuple(_row(led, "q5")[["neutral_formula", "adduct"]]) == (y, CH)


# --------------------------------------------------------------------------- tiers / levels
def _measured(rows):
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                     "mz": [C.ion_mz(n, a) for n, a in rows], "height": [1e5] * len(rows)}))
    for i, (n, a) in enumerate(rows):
        _commit(led, f"p{i}", n, a)
    led["__file"] = "f1"
    return EV._measure(led, halogen=None).set_index(["neutral_formula", "adduct"])


def test_a_cluster_row_is_never_a_second_channel_and_reads_ion_only():
    f = _measured([("C10H16O4", NO3), ("C10H16O4", CH)])
    assert bool(f.loc[("C10H16O4", CH), "ion_only"])                # levelled as an ion-only reading: <= 4b
    assert not bool(f.loc[("C10H16O4", NO3), "chan2"])              # never Y's second channel ...
    assert not bool(f.loc[("C10H16O4", NO3), "branch"])             # ... nor its acid branch
    g = _measured([("C10H16O4", NO3), ("C10H16O4", "[M-H]-")])
    assert bool(g.loc[("C10H16O4", NO3), "chan2"])                  # a real second channel still counts


def test_the_tier_channel_count_leaves_the_cluster_out():
    """A tied anchor stays Candidate beside its own cluster row (the cluster is no second ionization channel),
    while a real [M-H]- reading of the same neutral corroborates it."""
    def tiers(rows):
        led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                         "mz": [C.ion_mz(n, a) for n, a in rows], "height": [1e5] * len(rows)}))
        for i, (n, a) in enumerate(rows):
            L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=f"{n}-", ion_score=0.9,
                                compound_score=0.9, ppm_error=0.1, pass_no=1, method="cheminfo+grid",
                                confidence="Good", commentary="x", tied=True)
        return TI.compute_tiers(led, cfg=PCfg.PassConfig(height_cutoff_cps=10.0), cal=None).set_index("peak_id")
    alone = tiers([("C10H16O4", NO3)])
    with_cluster = tiers([("C10H16O4", NO3), ("C10H16O4", CH)])
    with_mh = tiers([("C10H16O4", NO3), ("C10H16O4", "[M-H]-")])
    assert alone.at["p0", "tier"] == with_cluster.at["p0", "tier"] == "Candidate"
    assert "second ionization channel" not in str(with_cluster.at["p0", "tier_reason"])
    assert with_mh.at["p0", "tier"] == "Assigned" and "second ionization channel" in with_mh.at["p0", "tier_reason"]


def test_a_tied_cluster_row_does_not_borrow_its_anchors_two_channels():
    """Y on [M+NO3]- and [M-H]- is two channels of Y, not of the cluster ion: a tied Y [M+HNO3+NO3]- row stays
    Candidate, the tier the same ion read as the organonitrate (Y+HNO3) [M+NO3]- gets on a tie."""
    def tiers(rows):
        led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                         "mz": [C.ion_mz(n, a) for n, a in rows], "height": [1e5] * len(rows)}))
        for i, (n, a) in enumerate(rows):
            L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=f"{n}-", ion_score=0.9,
                                compound_score=0.9, ppm_error=0.1, pass_no=1, method="cheminfo+grid",
                                confidence="Good", commentary="x", tied=True)
        return TI.compute_tiers(led, cfg=PCfg.PassConfig(height_cutoff_cps=10.0), cal=None).set_index("peak_id")
    y = "C10H16O3"
    t = tiers([(y, NO3), (y, "[M-H]-"), (y, CH)])
    assert t.at["p0", "tier"] == t.at["p1", "tier"] == "Assigned"           # Y's own two channels still count
    assert t.at["p2", "tier"] == "Candidate"
    assert "second ionization channel" not in str(t.at["p2", "tier_reason"])
    organonitrate = tiers([(y, NO3), (y, "[M-H]-"), (AC._add(y, "HNO3"), NO3)])
    assert organonitrate.at["p2", "tier"] == t.at["p2", "tier"]


def test_a_committed_cluster_row_never_widens_the_run_wide_levels_grid():
    """One acting file's cluster rows do not put the channel into the run's decomposition grid or run channels
    on a run without a fitted TOF axis; only the TOF twin rule adds it, once."""
    import importlib
    T = importlib.import_module("test_levels_tof")
    led = T._file([("C10H16O6", NO3), ("C10H16O3", NO3), ("C10H16O3", CH)])
    orbi = T._summary(T.ORBI)
    ctx = CX.build_run_context(orbi, {"f1": led}, CX.run_windows(orbi, {"f1": led}), nmin=1)
    assert CH not in ctx.decomp_adducts and CH not in ctx.run_channels
    tof = T._summary(T.TOF)
    ctx_t = CX.build_run_context(tof, {"f1": led}, CX.run_windows(tof, {"f1": led}), nmin=1)
    assert ctx_t.decomp_adducts.count(CH) == 1


def test_levels_decompositions_do_not_read_the_record_an_orbitrap_stays_identical():
    """The decomposition list is the TOF twin rule's alone (TOF_TWIN_ADDUCTS, on a fitted TOF axis): an
    opened-but-not-acted record on an Orbitrap run changes nothing the levels read."""
    import importlib
    T = importlib.import_module("test_levels_tof")
    led = T._file([("C10H16O6", NO3), ("C10H17NO9", NO3)])
    base = T._summary(T.ORBI)
    rec = dict(AC.gate(_ledger(partner_of=ANCHORS[:10]), _cfg("orbitrap"), CH)[0])
    with_rec = dict(base, acid_clusters={"files_open": 1, "files_acted": 0},
                    per_file=[dict(base["per_file"][0], acid_clusters=rec)])
    a = CX.build_run_context(base, {"f1": led}, CX.run_windows(base, {"f1": led}), nmin=1)
    b = CX.build_run_context(with_rec, {"f1": led}, CX.run_windows(with_rec, {"f1": led}), nmin=1)
    assert a.decomp_adducts == b.decomp_adducts and CH not in b.decomp_adducts
    tof = CX.build_run_context(T._summary(T.TOF), {"f1": led}, CX.run_windows(T._summary(T.TOF), {"f1": led}), nmin=1)
    assert tof.decomp_adducts.count(CH) == 1                        # the TOF twin rule, once


# --------------------------------------------------------------------------- pass 7
def test_y_and_its_cluster_never_form_a_two_channel_certificate():
    """[M+HNO3+NO3]- is no run channel (assign.run keeps it out of the adducts every pass scores), so
    Y [M+NO3]- and Y [M+HNO3+NO3]- are never two channels of a pass-7 certificate for Y."""
    adducts = list(P.NO3.adducts)
    assert CH not in {a for a, _n, _o in CN.channel_offsets(adducts, "NO3")}
    y = "C10H16O5"
    peaks = pd.DataFrame({"peak_id": ["a", "c"], "mz": [C.ion_mz(y, NO3), C.ion_mz(y, CH)], "height": [1e4, 1e4]})
    certs = CN.find_certificates(peaks, CN.channel_offsets(adducts, "NO3"))
    ym = C.neutral_mass(y)
    assert not any(abs(c.core_mass - ym) < 0.003 for c in certs)


# --------------------------------------------------------------------------- merge and batch records
def _m0(n, a, tier="Candidate"):
    return dict(mz=C.ion_mz(n, a), neutral_formula=n, adduct=a, tier=tier, ion_score=0.8, admitted_by="height",
                occurrence=1.0)


def test_the_merge_keeps_one_row_per_ion_and_counts_the_cluster_files():
    y, z = "C10H16O3", "C10H17NO6"
    per = {"f1": pd.DataFrame([_m0(z, NO3)]), "f2": pd.DataFrame([_m0(y, CH)]), "f3": pd.DataFrame([_m0(y, CH)])}
    merged, _j = AB.align(per)
    assert len(merged) == 1
    r = merged.iloc[0]
    assert (r["neutral_formula"], r["adduct"]) == (y, CH) and int(r["n_files_cluster"]) == 2
    assert f"{z} {NO3} x1" in r["alternatives"] and bool(r["ion_agree"])
    # no cluster reading anywhere: no column (an Orbitrap or closed batch's merged ledger is unchanged)
    plain, _j = AB.align({"f1": pd.DataFrame([_m0(z, NO3)])})
    assert "n_files_cluster" not in plain.columns


def test_the_run_summary_pools_the_per_file_records():
    led, cfg, rec, _state = _open_file()
    closed = AC.gate(_ledger(partner_of=ANCHORS[:2]), cfg, CH)[0]
    per_stats = [{"sample_id": "f1", "acid_clusters": AC.public(rec), "side_channels": [CH]},
                 {"sample_id": "f2", "acid_clusters": AC.public(closed), "side_channels": []},
                 {"sample_id": "f3"}]
    s = AC.run_summary(per_stats, (CH,), "profile NO3")
    assert s["files_total"] == 2 and s["files_open"] == 1 and s["files_acted"] == 1
    assert s["obs"] == rec["obs"] + closed["obs"] and s["requested"] == [CH] and s["source"] == "profile NO3"
    assert s["thresholds"]["spec_min"] == AC.SPEC_MIN and s["curve"]["0"] == s["obs"]
    for k in ("channel", "acid", "base", "n_anchors", "obs", "decoy_mean", "decoy_max", "rank", "p", "spec",
              "siblings", "open", "acted", "window", "committed", "relabelled", "conflicts"):
        assert k in rec, k
    assert AC.run_summary([{"sample_id": "f1"}], (), "x") is None


def test_a_reading_the_later_stages_cleared_is_not_counted_as_final():
    led, cfg, rec, _state = _open_file()
    rec = dict(rec, readings=[{"neutral": "C10H16O3", "mz": 309.09, "peak_id": "gone", "how": "committed"}])
    pub = AC.public(rec, led)
    assert pub["readings"][0]["kept"] is False
    assert pub["final"] == int(((led["role"] == L.ROLE_M0) & (led["adduct"] == CH)).sum())
    assert "final" not in AC.public(rec) and AC.public(None, led) is None


def test_an_offline_tof_run_opens_acts_and_records_the_channel():
    """End to end on one synthetic TOF nitrate file: the gate opens, every partner reads as its anchor's
    cluster (committed in pass 3 or relabelled late), the stats list the channel as opened; the same file on
    an Orbitrap-class run opens the gate, acts on nothing, and its ledger equals the closed run's."""
    rows = []
    for i, y in enumerate(ANCHORS):
        h, nc = 5e4 - 1000 * i, C.parse_formula(y)["C"]
        rows += [(C.ion_mz(y, NO3), h), (C.ion_mz(y, NO3) + D13, h * 0.0107 * nc)]
        if i < 10:
            hp = 1.2e4 - 300 * i
            rows += [(C.ion_mz(y, CH), hp), (C.ion_mz(y, CH) + D13, hp * 0.0107 * nc)]
    rows += [(150.3 + 7.13 * k, 400.0) for k in range(12)]
    tbl = pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))], "mz": [r[0] for r in rows],
                        "height": [r[1] for r in rows]})

    def run(sid, klass, side=None):
        cfg = PCfg.PassConfig(height_cutoff_cps=1000.0)
        cfg.instrument_class = klass
        P.apply_side_channels(cfg, P.NO3, explicit=side)
        return A.run(sid, "ambient-air", cfg=cfg, peaks=tbl, adducts=list(P.NO3.adducts), use_cache=False,
                     log=lambda *_: None, resolving_power=None)

    out = run("acid-e2e-tof", "tof")
    rec, led = out["stats"]["acid_clusters"], out["ledger"]
    assert rec["open"] and rec["acted"] and out["stats"]["side_channels"] == [CH]
    m0 = led[led["role"] == L.ROLE_M0]
    clu = m0[m0["adduct"] == CH]
    assert set(clu["neutral_formula"]) == set(ANCHORS[:10]) and rec["committed"] + rec["relabelled"] == 10
    # the record counts what remains in the ledger, not only what pass 3 and the relabel did
    assert rec["final"] == len(clu) and all(r["kept"] for r in rec["readings"])
    assert not ((m0["adduct"] == NO3) & m0["neutral_formula"].isin([AC._add(y, "HNO3") for y in ANCHORS])).any()
    orbi, closed = run("acid-e2e-orbi", "orbitrap"), run("acid-e2e-orbi-closed", "orbitrap", side=())
    assert orbi["stats"]["acid_clusters"]["open"] and not orbi["stats"]["acid_clusters"]["acted"]
    assert orbi["stats"]["side_channels"] == []
    assert orbi["ledger"].to_csv(index=False) == closed["ledger"].to_csv(index=False)


def test_the_batch_records_the_per_file_opening_and_counts_only_acting_files(tmp_path, monkeypatch):
    """batch_summary: per_file[].acid_clusters carries each file's gate record, `acid_clusters` pools them,
    `side_channels_files` counts only the files that acted; the merged ledger keeps one row per ion with the
    other reading in `alternatives` and the cluster files in `n_files_cluster`."""
    y, z = "C10H16O6", "C10H17NO9"
    n = 6
    t0 = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
    ts = pd.DataFrame([dict(sample_item_id=f"s{k}", sample_item_name=f"n{k}", datetime_utc=t0 + pd.Timedelta(hours=k),
                            mz=float(m), height=float(h))
                       for k in range(n) for m, h in ((C.ion_mz(y, NO3), 3e4 + 1e3 * k), (C.ion_mz(y, CH), 6e3 + 300 * k),
                                                      *((300.0 + j, 500.0) for j in range(20)))])
    led_open, cfg_open, rec_open, _s = _open_file()
    rec_closed = AC.gate(_ledger(partner_of=ANCHORS[:2]), cfg_open, CH)[0]

    def fake_assign(sid, context="ambient-air", **kw):
        acting = int(sid[1:]) % 2 == 0
        rows = [(y, NO3), (y, CH) if acting else (z, NO3)]
        led = L.new_ledger(pd.DataFrame([{"peak_id": f"p{i}", "mz": C.ion_mz(a, b), "height": 1e4}
                                         for i, (a, b) in enumerate(rows)]))
        for i, (a, b) in enumerate(rows):
            _commit(led, f"p{i}", a, b)
        led["below_assignability"] = False
        rec = AC.public(rec_open if acting else rec_closed)
        return {"ledger": led, "stats": {"noise_edge_cps": 4.0, "height_gate_cps": 10.0,
                                         "side_channels": [CH] if acting else [], "acid_clusters": rec,
                                         "degeneracy_cal": {"mu": 0.0, "sigma": 0.3}},
                "plausibility_audit": [], "summaries": {}, "problems": []}

    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["A"], "mz": [300.1], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", fake_assign)
    AB.run(peaks=ts, ts_peaks=ts, reagent="NO3", batch="test batch", out_dir=str(tmp_path), k_min=n, k_max=n,
           min_gain=0.0, n_jobs=1, residual=False, resolving_power=100_000, log=lambda *a: None)
    summ = json.load(open(tmp_path / "batch_summary.json"))
    files = summ["per_file"]
    acting = [pf for pf in files if pf["acid_clusters"]["acted"]]
    assert acting and len(acting) < len(files)
    assert summ["side_channels_files"] == {CH: len(acting)} and summ["side_channels_requested"] == [CH]
    ac = summ["acid_clusters"]
    assert ac["files_total"] == len(files) and ac["files_acted"] == len(acting) and ac["files_open"] == len(acting)
    assert ac["channel"] == CH and ac["thresholds"]["n_min"] == AC.N_MIN and ac["source"] == "profile NO3"
    merged = pd.read_csv(tmp_path / "merged_ledger.csv")
    one = merged[merged["mz"].sub(C.ion_mz(y, CH)).abs() < 0.002]
    assert len(one) == 1 and int(one["n_files_cluster"].iloc[0]) == len(acting)
    other = f"{z} {NO3}" if one["adduct"].iloc[0] == CH else f"{y} {CH}"
    assert other in str(one["alternatives"].iloc[0])
