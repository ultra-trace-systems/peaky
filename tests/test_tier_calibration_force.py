"""The forced same-reagent lend of a calibration json (`--tier-calibration-force`).

A calibration json of the batch's own reagent, polarity and instrument class but
another scan range is lent ('lent') only when the transfer check accepts the
batch's own core scatter (calfile.transfer). The force flag lends it even when
that check refuses, and records the refusal as overridden. It never lends across
reagents, never overrides a reagent / polarity / class mismatch or an unusable
json, never touches the 'campaign' branch or a file that calibrates on its own
or on the batch's pooled core, and never lends a json whose own core contradicts
its stated reagent or polarity (a relabelled json: `content_check`). The
per-m/z-bin flatness reading of the receiving files' Assigned rows is a warning
only: it never changes a level. Without the flag nothing changes.

Synthetic ledgers only. Run: pytest tests/test_tier_calibration_force.py -q
"""

from __future__ import annotations

import copy
import filecmp
import json
import os

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import calfile as CF
from peaky.assignment import ledger as L
from peaky.assignment import tiers as T
from peaky.assignment.passes import PassConfig
from peaky.chem import chemistry as C
from tests.test_tier_calibration_input import DAY, _record, _run

KW = dict(reagent="Br", polarity="-", instrument_class="orbitrap", scan_range=[40.0, 600.0], days=[DAY, DAY])
#: a receiving scatter the transfer check refuses on its row count (12 rows < RECV_MIN_ROWS)
THIN = {"sigma": 0.08, "n_rows": 12, "n_ions": 3, "n_files": 4}
#: ... on its ratio (0.3 / 0.07 = 4.3x)
WIDE = {"sigma": 0.3, "n_rows": 60, "n_ions": 10, "n_files": 3}
#: ... and one it accepts
GOOD = {"sigma": 0.08, "n_rows": 60, "n_ions": 10, "n_files": 3}


def _neutral(ion, adduct):
    """The neutral an ion formula and its adduct name (the ion minus the adduct's group)."""
    cnt = dict(C.parse_formula(str(ion)[:-1]))
    group = C.ADDUCT_GROUPS.get(adduct)
    for el, n in (group if group is not None else C.adduct_delta(adduct, labelled=True)).items():
        cnt[el] = cnt.get(el, 0) - n
    return C.format_formula({k: v for k, v in cnt.items() if v})


def _core(ions):
    """A json core list: [(ion formula with its charge sign, adduct[, neutral])]; the neutral is the ion
    minus the adduct unless given."""
    return [{"ion": t[0], "neutral_formula": t[2] if len(t) > 2 else _neutral(t[0], t[1]), "adduct": t[1],
             "mz": 100.0 + k, "ppm": 0.0, "sid": "l0"} for k, t in enumerate(ions)]


GENUINE = [("C4H5O3-", "[M-H]-"), ("C5H7O3-", "[M-H]-"), ("C3H4O3Br-", "[M+Br]-")]
#: a positive-polarity core of another reagent (protonated / reagent-cluster / ammonium readings)
FOREIGN = [("C3H8NO+", "[M+H]+"), ("C4H12N3O2+", "[M+(CH4N2O)H]+"), ("C6H14NO+", "[M+NH4]+")]


def _rec(ions=GENUINE, **kw):
    r = _record(scan_range=(128.0, 600.0), **kw)
    r["core"] = dict(r["core"], ions=_core(ions))
    return dict(r, _sha256="f" * 64)


def _relabelled(**kw):
    """A positive json of another reagent with its header relabelled to the batch's reagent, polarity and
    a 128-600 scan range: every metadata check passes."""
    r = _record(reagent="Ur", polarity="+", scan_range=(43.0, 500.0), **kw)
    r["core"] = dict(r["core"], ions=_core(FOREIGN))
    r = copy.deepcopy(r)
    r.update(reagent="Br", polarity="-", scan_range=[128.0, 600.0])
    return dict(r, _sha256="r" * 64)


# --------------------------------------------------------------------------- choose
def test_a_refused_same_reagent_lend_is_lent_with_the_force_and_the_refusal_is_recorded_as_overridden():
    for recv, failed in ((THIN, ["rows", "ions"]), (WIDE, ["ratio"])):
        det0, det = {}, {}
        src0, why0 = CF.choose(_rec(), recv=recv, detail=det0, **KW)
        assert src0 is None and "is not lent" in why0
        src, why = CF.choose(_rec(), recv=recv, detail=det, force=True, **KW)
        assert (src, why) == (T.CAL_SOURCE_LENT, None)
        assert det["overridden"] is True and det["overridden_by"] == CF.FORCE_FLAG
        assert det["verdict"] == why0.split("is not lent: ", 1)[1]
        assert det["failed"] == failed and det["content_check"]["verdict"] == "passed"
        # the check's own numbers are kept beside the verdict
        for k in ("lender_raw_median", "recv_sigma", "n_rows", "n_ions", "n_files", "max_ratio"):
            assert det[k] == det0[k]
        assert det["ratio_measured"] == pytest.approx(recv["sigma"] / 0.07, abs=1e-3)


def test_a_json_with_no_lender_scatter_is_also_forced_and_says_which_condition_failed():
    det = {}
    src, _ = CF.choose(_rec(raw=None), recv=GOOD, detail=det, force=True, **KW)
    assert src == T.CAL_SOURCE_LENT and det["failed"] == ["lender_scatter"] and det["ratio_measured"] is None


def test_the_force_never_lends_across_reagents():
    """Another reagent: refused with and without --tier-calibration-lent, its transfer check passing or not; the
    reason says the force does not apply across reagents."""
    other = dict(_rec(), reagent="NO3")
    for lent_ok in (False, True):
        for recv in (THIN, GOOD):
            src, why = CF.choose(other, recv=recv, lent_ok=lent_ok, force=True, **KW)
            plain = CF.choose(other, recv=recv, lent_ok=lent_ok, **KW)
            if lent_ok and recv is GOOD:
                assert src == plain[0] == T.CAL_SOURCE_LENT and why is None      # an ordinary cross-reagent lend
                continue
            assert src is None and why.startswith(plain[1])
            assert "does not apply across reagents" in why


@pytest.mark.parametrize("change", [dict(polarity="+"), dict(klass="tof"), dict(usable=False)])
def test_a_polarity_class_or_usability_mismatch_is_still_refused_with_the_same_reason(change):
    rec = _rec(**change)
    assert CF.choose(rec, recv=THIN, force=True, **KW) == CF.choose(rec, recv=THIN, **KW)
    assert CF.choose(rec, recv=THIN, force=True, **KW)[0] is None


def test_the_campaign_branch_and_a_passing_lend_are_the_same_with_the_force():
    camp = dict(_rec(), scan_range=[40.0, 600.0])
    for rec, recv in ((camp, THIN), (_rec(), GOOD)):
        d0, d1 = {}, {}
        assert CF.choose(rec, recv=recv, detail=d0, **KW) == CF.choose(rec, recv=recv, detail=d1, force=True, **KW)
        assert d0 == d1 and "overridden" not in d1


# --------------------------------------------------------------------------- the content guard
def test_a_relabelled_json_is_refused_by_the_forced_lend():
    """Every metadata check passes and the transfer check refuses: without the force nothing is lent (the transfer
    check), with the force nothing is lent either (the json's own core contradicts its header)."""
    rec = _relabelled()
    assert CF.choose(rec, recv=THIN, **KW)[0] is None
    det = {}
    src, why = CF.choose(rec, recv=THIN, detail=det, force=True, **KW)
    assert src is None and "the calibration json's core does not match its stated reagent/polarity" in why
    assert "charge" in why and "adduct" in why and "overridden" not in det
    assert CF.content_check(rec) is not None and CF.content_check(_rec()) is None


def test_each_part_of_the_content_guard_refuses_on_its_own():
    # (a) the right adducts, the wrong charge sign -- on the LAST row too: every ion is read
    for rows in ([("C4H5O3+", "[M-H]-")] + GENUINE, GENUINE + [("C4H5O3+", "[M-H]-")]):
        f = CF.content_failures(_rec(ions=rows))
        assert "a" in f and "b" not in f and "e" not in f and "charge" in f["a"]
    # (b) the right charge sign, an adduct the reagent cannot form
    f = CF.content_failures(_rec(ions=[("C4H5O3I-", "[M+I]-")] + GENUINE))
    assert set(f) == {"b"} and "adduct" in f["b"]
    # (d) charge and adduct allowed, but the ion is not the neutral combined with the adduct
    f = CF.content_failures(_rec(ions=GENUINE + [("C3H8NO-", "[M-H]-", "C3H7NO")]))
    assert set(f) == {"d"} and "1 of 4" in f["d"] and "C3H8NO-" in f["d"]
    # (d) reads the charge too: the right elements under an adduct of the other sign
    assert CF._row_consistent({"ion": "C4H5O3-", "neutral_formula": "C4H6O3", "adduct": "[M-H]-"})
    assert not CF._row_consistent({"ion": "C4H5O3+", "neutral_formula": "C4H6O3", "adduct": "[M-H]-"})
    # the record names the checks that failed
    rc = CF.content_record(_relabelled())
    assert rc["verdict"] == "refused" and rc["failed"] == ["a", "b"] and rc["n_formula_consistent"] == 3
    # nothing to check
    assert "no core ions" in CF.content_check(_rec(ions=[]))
    # an unknown reagent cannot be checked
    assert "reagent" in CF.content_check(dict(_rec(), reagent="nosuchreagent"))


def test_the_guard_refuses_a_relabel_that_flips_the_ion_signs_and_reads_every_row_as_deprotonated():
    """A json of another reagent with its header relabelled AND every core ion's sign flipped and every adduct
    set to '[M-H]-': (a) and (b) pass, the formula check (d) refuses -- the ion of a protonated or clustered
    reading is not its neutral minus a proton."""
    rec = _relabelled()
    rec["core"] = dict(rec["core"], ions=[dict(i, ion=i["ion"][:-1] + "-", adduct="[M-H]-")
                                          for i in rec["core"]["ions"]])
    f = CF.content_failures(rec)
    assert set(f) == {"d"} and "3 of 3" in f["d"]
    src, why = CF.choose(rec, recv=THIN, force=True, **KW)
    assert src is None and "the forced lend is refused" in why and "neutral" in why


def test_the_formula_check_keeps_the_labelled_atom_apart_and_the_record_counts_the_consistent_rows():
    """(d) compares compositions with the labelled atom as its own element: an ion that names plain N where its
    labelled adduct puts ^N (or ^N where the neutral and a plain adduct have N) is not its neutral plus its
    adduct. The record counts the rows that are, not the core size."""
    lab_neutral = _neutral("C3H4O7^N-", "[M+^NO3]-")
    assert CF._row_consistent({"ion": "C3H4O7^N-", "neutral_formula": lab_neutral, "adduct": "[M+^NO3]-"})
    assert not CF._row_consistent({"ion": "C3H4O7N-", "neutral_formula": lab_neutral, "adduct": "[M+^NO3]-"})
    assert CF._row_consistent({"ion": "C3H5NO3-", "neutral_formula": "C3H6NO3", "adduct": "[M-H]-"})
    assert not CF._row_consistent({"ion": "C3H5^NO3-", "neutral_formula": "C3H6NO3", "adduct": "[M-H]-"})
    rows = LABELLED + [("C3H4O7N-", "[M+^NO3]-", lab_neutral)]
    f = CF.content_failures(_rec(ions=rows, reagent="NO3_15N"))
    assert set(f) == {"d"} and "1 of 5" in f["d"]
    rc = CF.content_record(_rec(ions=GENUINE + [("C3H8NO-", "[M-H]-", "C3H7NO")]))
    assert rc["n_core"] == 4 and rc["n_formula_consistent"] == 3 and rc["verdict"] == "refused"


N15 = dict(reagent="NO3_15N")
LABELLED = [("C3H4O7^N-", "[M+^NO3]-"), ("C4H6O7^N-", "[M+^NO3]-"), ("C5H5O4-", "[M-H]-"), ("C6H9O3-", "[M-H]-")]


def test_a_labelled_reagents_core_must_carry_its_label():
    """(e): under an isotope-labelled reagent at least one core row sits on a labelled channel; the
    unlabelled twin channel stays allowed; the labelled fraction is recorded."""
    assert CF.content_check(_rec(ions=LABELLED, **N15)) is None
    rc = CF.content_record(_rec(ions=LABELLED + [("C3H4O7N-", "[M+NO3]-")], **N15))
    assert rc["verdict"] == "passed" and rc["n_labelled"] == 2 and rc["labelled_fraction"] == pytest.approx(0.4)
    # a deprotonation-only core under the labelled reagent: refused
    f = CF.content_failures(_rec(ions=LABELLED[2:], **N15))
    assert set(f) == {"e"} and "labelled" in f["e"]
    # the unlabelled (14N) twin of the genuine core relabelled as the labelled reagent: refused
    strip = [(ion.replace("^", ""), ad.replace("^", "")) for ion, ad in LABELLED]
    f = CF.content_failures(_rec(ions=strip, **N15))
    assert set(f) == {"e"}
    src, why = CF.choose(_rec(ions=strip, **N15), recv=THIN, force=True, **dict(KW, reagent="NO3_15N"))
    assert src is None and "labelled" in why
    # the label is read from the adduct, not the ion: a labelled neutral read on an unlabelled channel ([M-H]-)
    # carries '^' in its ion but sits on no labelled channel
    hidden = [("C3H4^NO3-", "[M-H]-"), ("C5H5O4-", "[M-H]-")]
    assert set(CF.content_failures(_rec(ions=hidden, **N15))) == {"e"}
    # an unlabelled reagent needs no label; its record says so
    rc = CF.content_record(_rec())
    assert rc["verdict"] == "passed" and rc["labelled_fraction"] is None


def test_the_receiver_overlap_is_recorded_and_never_a_gate():
    """(c): the json's core (neutral, adduct) pairs found among the receiver's Assigned pairs, out of the core
    size, stored in the content_check record of a forced lend; no overlap at all still lends."""
    rec = _rec()
    pairs = {(_neutral(*GENUINE[0]), "[M-H]-"), ("C9H9O9", "[M-H]-")}
    det = {}
    assert CF.choose(rec, recv=THIN, detail=det, force=True, receiver_pairs=pairs, **KW)[0] == T.CAL_SOURCE_LENT
    assert det["content_check"]["receiver_overlap"] == {"n": 1, "of": 3, "fraction": pytest.approx(1 / 3, abs=1e-4)}
    det = {}
    assert CF.choose(rec, recv=THIN, detail=det, force=True, receiver_pairs=set(), **KW)[0] == T.CAL_SOURCE_LENT
    assert det["content_check"]["receiver_overlap"]["n"] == 0 and det["content_check"]["verdict"] == "passed"
    # not given: not recorded
    det = {}
    CF.choose(rec, recv=THIN, detail=det, force=True, **KW)
    assert det["content_check"]["receiver_overlap"] is None
    # the receiver's pairs are its files' Assigned M0 readings
    led = _flat_ledger().assign(neutral_formula="C4H6O3", adduct="[M-H]-")
    led.loc[0, "neutral_formula"] = "C5H8O3"
    led.loc[1, "tier"] = "Candidate"
    led.loc[1, "neutral_formula"] = "C3H4O3"
    led.loc[2, "role"] = L.ROLE_ISO                                     # an Assigned isotope child: not an M0 reading
    led.loc[2, "neutral_formula"] = "C7H8O3"
    assert CF.assigned_pairs({"a": led, "b": None}) == {("C4H6O3", "[M-H]-"), ("C5H8O3", "[M-H]-")}


def test_a_scan_mixed_same_reagent_json_is_forceable():
    """The same-reagent lent branch covers a json pooled over mixed scan ranges as well as one of another scan
    range: both are forced."""
    mixed = dict(_rec(), scan_range=[40.0, 600.0], scan_mixed=True)
    assert CF.choose(mixed, recv=THIN, **KW)[0] is None
    det = {}
    assert CF.choose(mixed, recv=THIN, detail=det, force=True, **KW) == (T.CAL_SOURCE_LENT, None)
    assert det["overridden"] is True and "mixed scan ranges" not in str(det.get("verdict"))


def test_the_reagents_side_channels_and_the_unlabelled_twin_of_a_labelled_channel_pass():
    ur = dict(_rec(ions=FOREIGN), reagent="Ur", polarity="+")
    assert CF.content_check(ur) is None                         # [M+NH4]+ is a side channel of the reagent
    lab = dict(_rec(ions=[("C4H5O3-", "[M-H]-"), ("C2H3^NO6-", "[M+^NO3]-"), ("C2H3NO6-", "[M+NO3]-")]),
               reagent="NO3_15N")
    assert CF.content_check(lab) is None                        # the labelled reagent's unlabelled impurity twin
    assert CF.content_check(dict(lab, reagent="Br")) is not None


def test_the_content_guard_runs_only_on_the_forced_path():
    """No-flag outputs stay as they were: a relabelled json reaches the transfer check exactly as before (its
    reason is the transfer check's), and on a passing receiver it is lent without the force, as before."""
    rec = _relabelled()
    _, why = CF.choose(rec, recv=THIN, **KW)
    assert "is not measurable" in why and "does not match" not in why
    assert CF.choose(rec, recv=GOOD, **KW) == (T.CAL_SOURCE_LENT, None)


# --------------------------------------------------------------------------- the flatness warning
def _flat_ledger(shift=0.0):
    """60 rows at 0 ppm in (100, 130], 30 at +0.1 in (130, 160], 40 at +0.3 in (0, 100], 10 at +0.6 in (200, 250]:
    the file centre (median) is +0.1, so the bins sit at -0.1, 0, +0.2 and +0.5 about it."""
    rows = ([(100.5 + k * 0.4, 0.0) for k in range(60)] + [(131.0 + k * 0.5, 0.1) for k in range(30)]
            + [(50.0 + k, 0.3) for k in range(40)] + [(210.0 + k, 0.6) for k in range(10)])
    return pd.DataFrame({"role": L.ROLE_M0, "tier": T.TIER_ASSIGNED, "mz": [r[0] for r in rows],
                         "ppm_error": [r[1] + shift for r in rows]})


def test_the_flatness_warning_reads_bins_of_30_rows_about_each_files_own_centre():
    fl = CF.flatness({"a": _flat_ledger(), "b": _flat_ledger(1.0)}, sigma=0.15)
    assert fl["n_files"] == 2 and fl["n_rows"] == 280 and fl["sigma"] == 0.15
    assert [w["bin"] for w in fl["warnings"]] == ["(0, 100]"]          # +0.2 > 0.15
    w = fl["warnings"][0]
    assert w["median"] == pytest.approx(0.2) and w["n"] == 80
    assert fl["bins"]["(100, 130]"] == [120, pytest.approx(-0.1)]      # under the width: no warning
    assert "(200, 250]" not in fl["bins"]                               # 20 rows: not read
    assert fl["outside_frac"] == pytest.approx(20 / 280, abs=1e-5)      # the +0.5 rows past 3 x 0.15
    assert fl["half_window"] == pytest.approx(0.45) and fl["worst_bin"][0] == "(0, 100]"
    # each bin's scatter is about the bin's own median: bins of one offset each have none, however far off centre
    assert all(v["scatter"] == pytest.approx(0.0) for v in fl["bin_scatter"].values())
    assert fl["scatter_warnings"] == []
    # a wider width: no warning
    assert CF.flatness({"a": _flat_ledger()}, sigma=0.25)["warnings"] == []
    # a file below CENTRE_MIN_ROWS Assigned rows has no centre and is not read
    assert CF.flatness({"a": _flat_ledger().head(5)}, sigma=0.15)["n_files"] == 0


def test_the_flatness_reads_the_rows_on_the_carried_scale(monkeypatch):
    """With the batch axis model's edge carry, each row's ppm is read less the carry at its m/z: a carry
    that accounts for the (0, 100] offset clears that bin's warning."""
    led = _flat_ledger()
    assert [w["bin"] for w in CF.flatness({"a": led}, sigma=0.15)["warnings"]] == ["(0, 100]"]
    monkeypatch.setattr(CF.MC, "edge_carry_at", lambda carry, mz: np.where(np.asarray(mz) <= 100.0, 0.2, 0.0))
    assert CF.flatness({"a": led}, sigma=0.15, carry={"reach_da": 1.0})["warnings"] == []
    assert [w["bin"] for w in CF.flatness({"a": led}, sigma=0.15, carry=None)["warnings"]] == ["(0, 100]"]


def test_the_flatness_lists_the_lent_files_it_did_not_read():
    """A lent file with fewer than CENTRE_MIN_ROWS Assigned M0 rows is not read; the record lists it with its
    row count and says its centre is the json's mu."""
    from peaky.assignment import calpool as CP
    thin = _flat_ledger().head(CP.CENTRE_MIN_ROWS - 1)
    fl = CF.flatness({"a": _flat_ledger(), "t": thin, "z": None}, sigma=0.15)
    nr = fl["not_read"]
    assert fl["n_files"] == 1 and nr["n_files"] == 2 and nr["files"] == {"t": CP.CENTRE_MIN_ROWS - 1, "z": 0}
    assert "mu" in nr["centre"]
    assert CF.flatness({"a": _flat_ledger()}, sigma=0.15)["not_read"] == {"n_files": 0, "files": {},
                                                                          "centre": nr["centre"]}
    # that IS the centre the lend gives such a file: the json's mu
    pool = CF.as_pool(_rec(mu=-0.7), T.CAL_SOURCE_LENT)
    cal, word = CP.lent_calibration(pool, thin["ppm_error"])
    assert float(cal[0]) == -0.7
    assert any("not read" in x and "1 lent file" not in x and "2 lent file" in x for x in CF.flatness_text(fl))


def _wide_ledger(spread):
    """60 rows in (100, 130], alternating +-spread about 0; 60 rows in (130, 160] at 0."""
    rows = [(100.5 + k * 0.4, spread * (1 if k % 2 else -1)) for k in range(60)] + [(131.0 + k * 0.4, 0.0)
                                                                                   for k in range(60)]
    return pd.DataFrame({"role": L.ROLE_M0, "tier": T.TIER_ASSIGNED, "mz": [r[0] for r in rows],
                         "ppm_error": [r[1] for r in rows]})


def test_the_flatness_records_each_bins_robust_scatter_and_warns_past_the_transfer_ratio():
    """Per bin: the robust scatter (MAD x 1.4826 of the per-file-centred rows) and the bin's outside fraction;
    a SCATTER WARNING when a read bin's scatter exceeds RECV_X x the lent sigma. Medians alone cannot see it:
    the wide bin's median sits on the centre."""
    sig = 0.15
    fl = CF.flatness({"a": _wide_ledger(0.4)}, sigma=sig)
    assert fl["warnings"] == []                                         # every bin median is ~0
    sc = fl["bin_scatter"]["(100, 130]"]
    assert sc["scatter"] == pytest.approx(1.4826 * 0.4, abs=1e-3) and sc["outside_frac"] == 0.0
    assert fl["bin_scatter"]["(130, 160]"]["scatter"] == pytest.approx(0.0)
    assert fl["scatter_max_ratio"] == CF.RECV_X
    assert [w["bin"] for w in fl["scatter_warnings"]] == ["(100, 130]"]
    w = fl["scatter_warnings"][0]
    assert w["n"] == 60 and w["scatter"] == pytest.approx(1.4826 * 0.4, abs=1e-3)
    assert any(x.startswith("SCATTER WARNING: m/z bin (100, 130]") for x in CF.flatness_text(fl))
    # past the window: the outside fraction
    assert CF.flatness({"a": _wide_ledger(0.6)}, sigma=sig)["bin_scatter"]["(100, 130]"]["outside_frac"] == 1.0
    # at most RECV_X x sigma: no warning (0.15 x 1.4826 = 0.222 <= 0.225)
    assert CF.flatness({"a": _wide_ledger(0.15)}, sigma=sig)["scatter_warnings"] == []
    # a bin under FLAT_BIN_MIN rows is not read
    assert CF.flatness({"a": _wide_ledger(0.4).iloc[31:]}, sigma=sig)["scatter_warnings"] == []


def test_the_scatter_warning_threshold_is_strictly_past_the_transfer_ratio():
    """The scatter warning reuses the transfer check's RECV_X (1.5): a bin between 1.5x and 2x the lent sigma
    warns; a bin exactly at 1.5x does not (strictly beyond)."""
    sig = 0.15
    # 1.4826 x 0.18 = 0.267: past 1.5 x 0.15 = 0.225, under 2 x 0.15 = 0.3
    fl = CF.flatness({"a": _wide_ledger(0.18)}, sigma=sig)
    assert 1.5 * sig < fl["bin_scatter"]["(100, 130]"]["scatter"] < 2.0 * sig
    assert [w["bin"] for w in fl["scatter_warnings"]] == ["(100, 130]"]
    # exactly at the threshold: the bin's scatter (1.4826 x s, the rows +-s about a 0 median) == RECV_X x sigma
    s = 0.2
    scatter = 1.4826 * float(np.median(np.abs(np.array([s, -s]))))
    sigma = scatter / CF.RECV_X
    for _ in range(8):
        if CF.RECV_X * sigma == scatter:
            break
        sigma = np.nextafter(sigma, np.inf if CF.RECV_X * sigma < scatter else -np.inf)
    assert CF.RECV_X * float(sigma) == scatter
    fl = CF.flatness({"a": _wide_ledger(s)}, sigma=float(sigma))
    assert fl["bin_scatter"]["(100, 130]"]["scatter"] == pytest.approx(scatter, abs=1e-4)   # stored rounded
    assert fl["scatter_warnings"] == []


# --------------------------------------------------------------------------- the offline re-level
def _forced_relevel(tmp_path, monkeypatch, *, force=True, rec=None, lines=None, out=None):
    run = tmp_path / "run"
    if not run.exists():
        _run(run, monkeypatch)                                           # 4 files, 3 core rows each: refused
    rec = rec if rec is not None else _rec()
    p = str(tmp_path / f"cal_{rec['_sha256'][:4]}.json")
    CF.write({k: v for k, v in rec.items() if not k.startswith("_")}, p)
    out = tmp_path / (out or ("forced" if force else "plain"))
    r = CF.relevel_run(str(run), CF.load(p), out_dir=str(out), force=force,
                       log=(lines.append if lines is not None else (lambda *a: None)))
    return run, out, r


def test_relevel_with_the_force_lends_and_records_the_overridden_verdict(tmp_path, monkeypatch):
    run, out, r = _forced_relevel(tmp_path, monkeypatch)
    assert r["read_as"] == "lent" and r["force_flag"] is True and r["reason"] is None
    s = json.load(open(out / "batch_summary.json"))
    lc = s["levels_calibration"]
    assert lc["source"] == "lent" and lc["file"]["read_as"] == "lent" and lc["file"]["forced"] is True
    t = lc["file"]["transfer"]
    assert t["overridden"] is True and "is not measurable" in t["verdict"] and "rows" in t["failed"]
    assert set(lc["file"]["flatness"]) >= {"warnings", "outside_frac", "bins", "sigma"}
    assert all(p["tier_calibration"] == "lent" for p in s["per_file"])
    assert s["levels_not_assessed_reason"] is None
    man = json.load(open(out / "run_manifest.json"))
    assert man["input"]["tier_calibration"]["force_flag"] is True and man["relevel"]["force_flag"] is True
    lv = pd.read_csv(out / "tables" / "evidence_levels.csv", keep_default_na=False)
    assert lv["evidence_level"].isin(["3c", "4a", "4b", "5a", "5b"]).any()


def test_relevel_without_the_force_writes_no_new_key(tmp_path, monkeypatch):
    run, out, r = _forced_relevel(tmp_path, monkeypatch, force=False)
    assert r["read_as"] is None and "force_flag" not in r
    s = json.load(open(out / "batch_summary.json"))
    assert "forced" not in s["levels_calibration"]["file"] and "flatness" not in s["levels_calibration"]["file"]
    assert "overridden" not in s["levels_calibration"]["file"]["transfer"]
    man = json.load(open(out / "run_manifest.json"))
    assert "force_flag" not in man["input"]["tier_calibration"] and "force_flag" not in man["relevel"]


def test_the_forced_window_levels_as_an_ordinary_lend_of_the_same_window_and_the_warning_moves_no_level(
        tmp_path, monkeypatch):
    """The forced lend is the same window an accepting transfer check lends: the level table and the merged
    ledger are those of a no-flag re-level whose transfer check is stubbed to pass. A flatness reading full of
    warnings changes neither."""
    run, out, _ = _forced_relevel(tmp_path, monkeypatch)
    real = CF.transfer
    monkeypatch.setattr(CF, "transfer", lambda rec, recv: (None, real(rec, recv)[1]))
    _, plain, r = _forced_relevel(tmp_path, monkeypatch, force=False)
    assert r["read_as"] == "lent"
    monkeypatch.setattr(CF, "transfer", real)
    loud = {"sigma": 0.3, "warnings": [{"bin": "(0, 100]", "median": 9.0, "n": 999}], "outside_frac": 1.0}
    monkeypatch.setattr(CF, "flatness", lambda *a, **k: dict(loud))
    r2 = CF.relevel_run(str(run), CF.load(str(tmp_path / "cal_ffff.json")), out_dir=str(tmp_path / "loud"),
                        force=True, log=lambda *a: None)
    assert r2["read_as"] == "lent"
    s = json.load(open(tmp_path / "loud" / "batch_summary.json"))
    assert s["levels_calibration"]["file"]["flatness"]["warnings"][0]["median"] == 9.0
    for f in ("tables/evidence_levels.csv", "merged_ledger.csv"):
        assert filecmp.cmp(out / f, plain / f, shallow=False), f
        assert filecmp.cmp(out / f, tmp_path / "loud" / f, shallow=False), f


def test_relevel_with_the_force_refuses_a_relabelled_json(tmp_path, monkeypatch):
    run, out, r = _forced_relevel(tmp_path, monkeypatch, rec=_relabelled())
    assert r["read_as"] is None and "does not match its stated reagent/polarity" in r["reason"]
    _, plain, _ = _forced_relevel(tmp_path, monkeypatch, force=False)
    assert filecmp.cmp(out / "tables" / "evidence_levels.csv", plain / "tables" / "evidence_levels.csv",
                       shallow=False)


def test_relevel_with_the_force_leaves_a_file_that_calibrated_alone(tmp_path, monkeypatch):
    """No file needs the json: the force is not applied. The levels, the merged ledger AND the record read
    exactly as a no-flag re-level's, apart from the force_flag that records the flag itself; no FORCED line."""
    run = tmp_path / "run"
    _run(run, monkeypatch, calibrated=True, iso_rows=16)
    lines = []
    _, out, r = _forced_relevel(tmp_path, monkeypatch, lines=lines)
    _, plain, r0 = _forced_relevel(tmp_path, monkeypatch, force=False)
    CF.relevel_run(str(run), None, out_dir=str(tmp_path / "none"), log=lambda *a: None)
    s = json.load(open(out / "batch_summary.json"))
    assert all(p["tier_calibration"] == "per_file" for p in s["per_file"])
    for f in ("tables/evidence_levels.csv", "merged_ledger.csv"):
        assert filecmp.cmp(out / f, tmp_path / "none" / f, shallow=False), f
        assert filecmp.cmp(out / f, plain / f, shallow=False), f
    assert r["force_flag"] is True and r["read_as"] is None
    assert {k: v for k, v in r.items() if k != "force_flag"} == r0
    s0 = json.load(open(plain / "batch_summary.json"))
    s["relevel"].pop("force_flag")
    assert s == s0
    lc = s["levels_calibration"]["file"]
    assert "forced" not in lc and "flatness" not in lc and "overridden" not in lc["transfer"]
    assert not any("FORCED" in x for x in lines)
    m, m0 = (json.load(open(d / "run_manifest.json")) for d in (out, plain))
    assert m["relevel"].pop("force_flag") is True and m["input"]["tier_calibration"].pop("force_flag") is True
    assert m["relevel"] == m0["relevel"] and m["input"] == m0["input"]


def _lend_inputs():
    """A two-file run: 'a' needs the json (no calibration of its own) and reads GENUINE[0]'s pair only; 'b'
    calibrated alone and reads all three GENUINE pairs."""
    a = _flat_ledger().assign(neutral_formula=_neutral(*GENUINE[0]), adduct=GENUINE[0][1])
    b = _flat_ledger().assign(neutral_formula=[_neutral(*GENUINE[k % 3]) for k in range(140)],
                              adduct=[GENUINE[k % 3][1] for k in range(140)])
    summary = {"per_file": [{"sample_id": "a", "degeneracy_cal": None},
                            {"sample_id": "b", "degeneracy_cal": {"mu": 0.0, "sigma": 0.1}}], "mass_axis": {}}
    return summary, {"a": a, "b": b}


def test_the_lend_reads_the_receiver_overlap_on_the_files_that_need_the_json(monkeypatch):
    """The re-level's content record compares the json's core with the Assigned readings of the files the lend
    goes to, not those of a file that calibrated alone."""
    monkeypatch.setattr(CF, "receiving_scatter", lambda *a, **k: dict(THIN))
    summary, per_file = _lend_inputs()
    facts = dict(KW)
    _, src, why, _ = CF.lend_to_summary(summary, per_file, _rec(), lent_ok=False, facts=facts, force=True)
    assert (src, why) == (T.CAL_SOURCE_LENT, None) and facts["forced"] is True
    assert facts["transfer"]["content_check"]["receiver_overlap"] == {"n": 1, "of": 3,
                                                                     "fraction": pytest.approx(1 / 3, abs=1e-4)}


def test_a_passing_lend_or_a_campaign_read_sets_no_forced_key_under_the_flag(monkeypatch):
    """facts['forced'] (and its flatness) only when the force overrode a refusal: a passing transfer check or a
    campaign read under the flag records neither."""
    summary, per_file = _lend_inputs()
    monkeypatch.setattr(CF, "receiving_scatter", lambda *a, **k: dict(GOOD))
    for rec in (_rec(), dict(_rec(), scan_range=[40.0, 600.0])):
        facts = dict(KW)
        _, src, why, _ = CF.lend_to_summary(summary, per_file, rec, lent_ok=False, facts=facts, force=True)
        assert src in (T.CAL_SOURCE_LENT, T.CAL_SOURCE_CAMPAIGN) and why is None
        assert "forced" not in facts and "flatness" not in facts
    monkeypatch.setattr(CF, "receiving_scatter", lambda *a, **k: dict(THIN))
    facts = dict(KW)
    _, src, _, _ = CF.lend_to_summary(summary, per_file, dict(_rec(), scan_range=[40.0, 600.0]), lent_ok=False,
                                      facts=facts, force=True)
    assert src == T.CAL_SOURCE_CAMPAIGN and "forced" not in facts


def test_relevel_with_the_force_logs_the_override_and_each_warning(tmp_path, monkeypatch):
    lines = []
    _forced_relevel(tmp_path, monkeypatch, lines=lines)
    forced = [x for x in lines if x.startswith(f"[relevel] FORCED ({CF.FORCE_FLAG})")]
    assert len(forced) == 1 and "is not measurable" in forced[0]
    assert any(x.startswith("[relevel] flatness") for x in lines)
    loud = {"sigma": 0.15, "n_rows": 9, "n_files": 1, "half_window": 0.45, "outside_frac": 0.5, "worst_bin": None,
            "warnings": [{"bin": "(0, 100]", "median": 9.0, "n": 99}],
            "scatter_warnings": [{"bin": "(100, 130]", "scatter": 0.5, "n": 60}], "scatter_max_ratio": CF.RECV_X,
            "not_read": {"n_files": 0, "files": {}, "centre": "x"}}
    monkeypatch.setattr(CF, "flatness", lambda *a, **k: dict(loud))
    lines.clear()
    _forced_relevel(tmp_path, monkeypatch, lines=lines, out="loud")
    assert any(x.startswith("[relevel] WARNING: m/z bin (0, 100]: median +9.000") for x in lines)
    assert any(x.startswith("[relevel] SCATTER WARNING: m/z bin (100, 130]") for x in lines)


def test_the_relevel_cli_says_forced_only_when_the_refusal_was_overridden(monkeypatch, capsys):
    from peaky import cli
    p = cli.build_parser()
    monkeypatch.setattr(CF, "load", lambda path: {"_path": path})
    args = p.parse_args(["relevel", "r", "--out", "o", "--tier-calibration", "c.json", "--tier-calibration-force"])
    for read_as, transfer, says in (("lent", {"overridden": True}, True), ("campaign", None, False),
                                    ("lent", {"ratio": 1.0}, False), (None, {"ratio": 3.0}, False)):
        monkeypatch.setattr(CF, "relevel_run", lambda run, rec, **kw: {
            "n_pairs": 0, "read_as": read_as, "reason": None, "force_flag": True, "transfer": transfer})
        cli.cmd_relevel(args)
        assert ("FORCED" in capsys.readouterr().out) is says, (read_as, transfer)


# --------------------------------------------------------------------------- the batch path
def test_the_batch_path_forces_the_lend_through_its_file_pool(tmp_path, monkeypatch):
    lines = []
    rec = dict(_rec(), _force=True)
    summ = _run(tmp_path / "f", monkeypatch, record=rec, lines=lines)
    lc = summ["levels_calibration"]
    assert lc["source"] == "lent" and lc["file"]["read_as"] == "lent" and lc["file"]["forced"] is True
    assert lc["file"]["transfer"]["overridden"] is True
    fl = lc["file"]["flatness"]
    # the batch path reads the cover files (the ones that need the json when it decides)
    assert fl["n_files"] >= 1 and fl["n_rows"] > 0 and fl["sigma"] == 0.3 and "bin_scatter" in fl
    assert lc["file"]["transfer"]["content_check"]["receiver_overlap"]["of"] == 3
    assert all(p["tier_calibration"] == "lent" for p in summ["per_file"])
    assert sum(x.startswith(f"[calpool] WARNING: FORCED ({CF.FORCE_FLAG})") for x in lines) == 1
    assert any(x.startswith("[calpool] flatness") for x in lines)
    plain = _run(tmp_path / "p", monkeypatch, record=_rec())
    assert plain["levels_calibration"]["source"] == "none" and "forced" not in plain["levels_calibration"]["file"]
    loud = {"sigma": 0.3, "n_rows": 9, "n_files": 1, "half_window": 0.9, "outside_frac": 0.5, "worst_bin": None,
            "warnings": [{"bin": "(0, 100]", "median": 9.0, "n": 99}],
            "scatter_warnings": [{"bin": "(100, 130]", "scatter": 0.5, "n": 60}], "scatter_max_ratio": CF.RECV_X,
            "not_read": {"n_files": 0, "files": {}, "centre": "x"}}
    monkeypatch.setattr(CF, "flatness", lambda *a, **k: dict(loud))
    lines.clear()
    summ = _run(tmp_path / "w", monkeypatch, record=rec, lines=lines)
    assert summ["levels_calibration"]["file"]["flatness"]["warnings"][0]["median"] == 9.0
    assert any(x.startswith("[calpool] WARNING: m/z bin (0, 100]: median +9.000") for x in lines)
    assert any(x.startswith("[calpool] SCATTER WARNING: m/z bin (100, 130]") for x in lines)
    bad = _run(tmp_path / "r", monkeypatch, record=dict(_relabelled(), _force=True))
    assert bad["levels_calibration"]["source"] == "none"
    assert "does not match its stated reagent/polarity" in bad["levels_calibration"]["file"]["reason"]


def test_the_pipeline_config_and_the_manifest_record_the_force(tmp_path):
    from peaky import pipeline as PL
    from peaky.reporting import provenance as PV
    p = str(tmp_path / "c.json")
    CF.write({k: v for k, v in _rec().items() if not k.startswith("_")}, p)
    cfg = PL.tier_calibration_config(PassConfig(), p, force=True, log=lambda *a: None)
    assert cfg.tier_calibration["_force"] is True and cfg.tier_calibration_lent is False
    man = PV.build_manifest(run_dir=str(tmp_path), batch_name="b", dataset=None, sample_ids=[], reagent="Br",
                            cfg=cfg)
    assert man["input"]["tier_calibration"]["force_flag"] is True and man["config"]["tier_calibration"]["force_flag"]
    plain = PV.build_manifest(run_dir=str(tmp_path), batch_name="b", dataset=None, sample_ids=[], reagent="Br",
                              cfg=PL.tier_calibration_config(PassConfig(), p, log=lambda *a: None))
    assert "force_flag" not in plain["input"]["tier_calibration"]
    assert "force_flag" not in plain["config"]["tier_calibration"]
    with pytest.raises(ValueError, match="--tier-calibration-force needs --tier-calibration"):
        PL.tier_calibration_config(PassConfig(), None, force=True)


# --------------------------------------------------------------------------- the CLI
def test_the_cli_takes_the_flag_on_batch_pool_and_relevel_and_hands_it_on(tmp_path, monkeypatch):
    from peaky import cli
    from peaky import pipeline as PL
    p = cli.build_parser()
    for cmd in (["batch", "--batch", "b"], ["pool", "--batches", "b.*"], ["relevel", "r", "--out", "o"]):
        a = p.parse_args(cmd + ["--tier-calibration", "c.json", "--tier-calibration-force"])
        assert a.tier_calibration_force is True
        assert p.parse_args(cmd).tier_calibration_force is False
    got = {}

    class _Stop(Exception):
        pass

    def fake(**kw):
        got.clear()
        got.update(kw)
        raise _Stop
    monkeypatch.setattr(cli, "_require_creds", lambda: None)
    monkeypatch.setattr(PL, "run_batch", fake)
    monkeypatch.setattr(PL, "run_pooled_batches", fake)
    with pytest.raises(_Stop):
        cli.cmd_batch(p.parse_args(["batch", "--batch", "B", "--tier-calibration", "c.json",
                                    "--tier-calibration-force", "--no-progress"]))
    assert got["tier_calibration_force"] is True
    with pytest.raises(_Stop):
        cli.cmd_batch(p.parse_args(["batch", "--batch", "B", "--no-progress"]))
    assert "tier_calibration_force" not in got                # no-flag calls are the calls they were
    with pytest.raises(_Stop):
        cli.cmd_pool(p.parse_args(["pool", "--batches", "B.*", "--tier-calibration", "c.json",
                                   "--tier-calibration-force", "--no-progress"]))
    assert got["tier_calibration_force"] is True
    seen = {}
    monkeypatch.setattr(CF, "relevel_run", lambda run, rec, **kw: seen.update(kw) or
                        {"n_pairs": 0, "read_as": "lent", "reason": None})
    monkeypatch.setattr(CF, "load", lambda path: {"_path": path})
    cli.cmd_relevel(p.parse_args(["relevel", "r", "--out", "o", "--tier-calibration", "c.json",
                                  "--tier-calibration-force"]))
    assert seen["force"] is True
    with pytest.raises(SystemExit, match="--tier-calibration-force needs --tier-calibration"):
        cli.cmd_relevel(p.parse_args(["relevel", "r", "--out", "o", "--tier-calibration-force"]))


def test_the_flag_and_the_guard_are_documented():
    from peaky import cli
    h = cli.build_parser()._subparsers._group_actions[0].choices["relevel"].format_help()
    assert "--tier-calibration-force" in h and "overridden" in h
