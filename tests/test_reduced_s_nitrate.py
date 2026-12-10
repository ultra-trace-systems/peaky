"""The nitrate source's reduced-sulfur route (organosulfur_34s_anion): S1 at any O on [M-H]-, on its own 34S line.

* ambient air declares an isotope-gated family, claimed last: S1 with any O (O0 up) on [M-H]- alone, no
  run channel beside it; the pass-1 grid stays CHO(N), the context budget and the element spaces unchanged;
* on a run whose own channels hold the nitrate cluster channel, on an Orbitrap-class axis, a reduced-S
  [M-H]- reading whose 34S line is seen commits; one whose line is missing is never even read, and one whose
  line is untestable is refused (no untestable hold on this family: nothing else stands in for the sulfur);
* on a bromide run of the same context, a TOF run, or a run whose own channels were never stamped, the family
  is neither held nor claimed, and pass 3 reads as before;
* organosulfate claims, commits and enumerates exactly as without the new family;
* the target gate (0.5-2x the S1 line) can admit a peak the winner gate then refuses (a 7 % partner fits S2);
* "unexplained only" covers the winner, not its 34S partner: a partner base read as a Good / Low M0 is taken
  over as the winner's 34S line (the shared child-displacement rule); a High, locked or stronger one stays.

Every fixture is synthetic.

Run: pytest tests/test_reduced_s_nitrate.py -q
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pandas as pd

from peaky import ledger as L
from peaky import passes as P
from peaky.assignment import degeneracy as DG
from peaky.assignment.passes import directors as D
from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from peaky.chem import isotopes as ISO

QUIET = dict(log=lambda *a: None)
FAM = "organosulfur_34s_anion"
AIR = X.get_context("ambient-air")
AIR_BEFORE = dataclasses.replace(AIR, pass3_families=tuple(f for f in AIR.pass3_families if f != FAM))
R34 = ISO.R_34S_PER_S            # ~0.045 per S
NO3_RUN = ("[M-H]-", "[M+NO3]-")
BR_RUN = ("[M-H]-", "[M+Br]-")

RS = "C6H10O2S"                  # a sulfanyl keto acid stand-in: reduced S, O2
RS0 = "C7H12S"                   # a cyclic thioether stand-in: S1 O0 ([M-H]- only as a test shape)
RS_DIM = "C8H14OS"               # a thio-alcohol stand-in, read on a dim peak
OS = "C4H8O5S"                   # an organosulfate stand-in, S1 O5

FLOOR = 100.0
DIM = 1000.0                     # 34S predicted at ~44 cps: under 2x the floor (untestable)
BRIGHT = 2e5                     # 34S predicted at ~8500 cps: testable


def _ion(f):
    return C.ion_mz(f, "[M-H]-")


def _ledger(rows):
    return L.new_ledger(pd.DataFrame(rows, columns=["peak_id", "mz", "height"]))


ION = {RS: "C6H9O2S-", RS0: "C7H11S-", RS_DIM: "C8H13OS-", OS: "C4H7O5S-"}   # each [M-H]- ion


def _winner_rows(formulas):
    base = dict(ion_score=0.9, ion_score_massfree=None, compound_score=0.9, raw_score=0.9, eff_score=0.9,
                eff_margin=0.2, ppm_error=0.1, n_iso=1, tied=False, alternatives=[])
    return [dict(base, peak_id=p, neutral=n, adduct="[M-H]-", ion_formula=ION[n]) for p, n in formulas]


def _cfg(klass="orbitrap", run=NO3_RUN):
    cfg = P.PassConfig(height_cutoff_cps=FLOOR)
    cfg.instrument_class = klass
    cfg.run_adducts = tuple(run)
    return cfg


def _box(ranges):
    """Which family a grid box is: the anion family adds S1 to the grid's O box (from O0),
    organosulfate S1 at O3-6; every other family no S."""
    if ranges["S"] == (1, 1):
        return "anion" if ranges["O"][0] == 0 else "organosulfate"
    return "other"


def _run(monkeypatch, led, readings, *, prof=AIR, cfg=None, run_adducts=NO3_RUN, phase="all", carried=None,
         kids=None):
    """run_pass3 with the grid, the scorer and the arbitration stubbed: each family's box returns the
    formulas `readings` maps to it, and the arbitration names, for each formula scored, the peak
    `readings[box][formula]` (the box last enumerated: each family enumerates, then scores and
    arbitrates), with the isotope children `kids[box]` ([(child, parent, label)]) of its winners.
    Returns ({box: [(sorted mzs, adducts, ranges)]}, the pass's result)."""
    seen: dict = {}
    state = {"box": None}

    def fake_enum(client, mzs, mech_ids, ranges, cfg_, adducts, **kw):
        box = state["box"] = _box(ranges)
        seen.setdefault(box, []).append((sorted(mzs), list(adducts), dict(ranges)))
        return set(readings.get(box, {}))

    def fake_score(client, sid, formulas, **kw):
        return pd.DataFrame({"f": list(formulas)})

    def fake_arb(scored, cfg_, profile, **kw):
        want = set(scored["f"])
        rows = [(pid, f) for f, pid in readings.get(state["box"], {}).items() if f in want]
        won = {pid for pid, _f in rows}
        ch = [(c, p, lab, 0.9) for c, p, lab in (kids or {}).get(state["box"], ()) if p in won]
        return {"winners": pd.DataFrame(_winner_rows(rows)),
                "iso_children": pd.DataFrame(ch, columns=["peak_id", "parent_peak_id", "iso_label", "iso_score"])}

    monkeypatch.setattr(D, "_enumerate", fake_enum)
    monkeypatch.setattr(D, "_mech_ids_for", lambda client, adducts: [])
    monkeypatch.setattr(D.IO, "score_candidates", fake_score)
    monkeypatch.setattr(D, "arbitrate", fake_arb)
    out = D.run_pass3(None, "s", led, prof, None, cfg or _cfg(), list(run_adducts), reagent=None,
                      phase=phase, carried=carried, **QUIET)
    return seen, out


# --------------------------------------------------------------------------- the family and the context
def test_ambient_air_declares_the_anion_family_last_and_gated():
    fam = X.CONTAMINANT_FAMILIES[FAM]
    assert fam["add"] == {"S": (1, 1)}                      # S1, the O box left to the grid (from O0)
    assert fam["adducts"] == ("[M-H]-",) and fam["run_adducts"] == ()
    assert X.family_iso_gate(FAM) == "S" and not X.family_iso_gate_untestable(FAM)
    assert X.family_run_channels(FAM) == ("[M+NO3]-", "[M+^NO3]-")
    assert AIR.pass3_families[-1] == FAM
    assert AIR.pass3_families[:-1] == ("organosulfate", "nitrate", "siloxane", "amine")
    assert AIR.max_S == 1                                   # the context budget is unchanged
    # the other gated families name no run channels; the other contexts do not declare this one
    for f in ("organosulfur_34s", "organochlorine", "organosulfate", "nope"):
        assert X.family_run_channels(f) == ()
    for name in ("uronium", "easyic", "ammonium-15n", "chamber", "clean-chamber", "indoor-air", "water"):
        assert FAM not in X.get_context(name).pass3_families, name
    # organosulfate's own box is untouched
    assert X.CONTAMINANT_FAMILIES["organosulfate"] == {
        "add": {"S": (1, 1), "O": (3, 6)}, "adducts": ("[M-H]-",),
        "note": "R-OSO3H organosulfate / sulfate ester"}


def test_the_pass1_grid_and_the_element_space_are_unchanged():
    assert D.build_ranges(AIR, None, include_N=True)["S"] == (0, 0)          # pass 1: CHO(N) only
    r = D.build_ranges(AIR, None, include_N=True, extra_elements=X.CONTAMINANT_FAMILIES[FAM]["add"])
    assert r["S"] == (1, 1) and r["O"][0] == 0
    assert DG.space_profiles(AIR, (FAM,)) == [AIR]                         # a gated family opens no space
    # the manifest / levels family list: the declaration alone does not name it (a run where it cannot run
    # records what it recorded before the family existed); only a committed row of it does
    assert DG.opened_families(AIR, "Br") == DG.opened_families(AIR_BEFORE, "Br")
    assert DG.opened_families(AIR, None) == DG.opened_families(AIR_BEFORE, None)
    assert X.filter_by_profile(RS, AIR)[0] and X.filter_by_profile(RS0, AIR)[0]


def test_the_family_runs_only_on_a_nitrate_runs_own_channels_on_an_orbitrap():
    assert D._gated_family_runs(FAM, _cfg())
    assert D._gated_family_runs(FAM, _cfg(run=("[M-H]-", "[M+^NO3]-")))
    assert not D._gated_family_runs(FAM, _cfg(run=BR_RUN))                  # a bromide run of the context
    assert not D._gated_family_runs(FAM, _cfg(run=()))                      # channels never stamped
    for klass in ("tof", None):
        assert not D._gated_family_runs(FAM, _cfg(klass))
    trace = _cfg()
    trace.trace_sample = True
    assert not D._gated_family_runs(FAM, trace)
    # a gated family without run channels is not touched by the guard
    assert D._gated_family_runs("organosulfur_34s", _cfg(run=BR_RUN))


def test_the_gate_reads_the_34s_partner_at_one_sulfur_and_lifts_nothing():
    mc = _ion(RS)
    led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, R34 * BRIGHT), ("d", _ion(RS_DIM), DIM)])
    g = D._iso_gate_targets(led, led[led["peak_id"].isin(["c", "d"])], FAM, "S", AIR,
                            SimpleNamespace(instrument_class="orbitrap", trace_sample=False, height_cutoff=FLOOR))
    assert g["pids"] == {"c"} and g["label"] == "34S" and not g["untestable_ok"]
    assert g["profile"] is AIR                                              # S <= 1 already: nothing lifted


# --------------------------------------------------------------------------- the commit
def test_a_reduced_s_anion_with_its_34s_line_is_committed(monkeypatch):
    mc, m0 = _ion(RS), _ion(RS0)
    led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, R34 * BRIGHT),
                   ("z", m0, BRIGHT), ("z34", m0 + ISO.D_34S, 1.1 * R34 * BRIGHT)])
    seen, _ = _run(monkeypatch, led, {"anion": {RS: "c", RS0: "z"}})
    (mzs, adducts, ranges), = seen["anion"]
    assert mzs == sorted([mc, m0])                                          # only the peaks with a 34S partner
    assert adducts == ["[M-H]-"]                                            # never the run's [M+NO3]-
    by = led.set_index("peak_id")
    for pid, f in (("c", RS), ("z", RS0)):
        assert by.at[pid, "role"] == L.ROLE_M0
        assert by.at[pid, "neutral_formula"] == f and by.at[pid, "method"] == f"contaminant:{FAM}"


def test_without_its_34s_line_it_is_not_committed(monkeypatch):
    """A bright reading whose 34S line is testable and absent is never read (no partner); a dim one,
    whose line is untestable, is not read either -- unlike the positive source's family, this one has no
    untestable hold."""
    mc, md = _ion(RS), _ion(RS_DIM)
    led = _ledger([("c", mc, BRIGHT), ("d", md, DIM)])
    seen, _ = _run(monkeypatch, led, {"anion": {RS: "c", RS_DIM: "d"}})
    assert "anion" not in seen
    assert (led["role"] == L.ROLE_UNEXPLAINED).all()


def test_a_winner_whose_own_line_does_not_fit_one_sulfur_is_refused():
    """The winner check on its own: a peak admitted on a partner whose line then reads 0.3x the S1
    prediction, and a dim winner with no line at all, are both refused (the blocked reading names the
    family's own-line verdict)."""
    from peaky.assignment import blocked as BL
    mc, md = _ion(RS), _ion(RS_DIM)
    led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, 0.3 * R34 * BRIGHT), ("d", md, DIM)])
    g = D._iso_gate_targets(led, led[led["peak_id"].isin(["c", "d"])], FAM, "S", AIR,
                            SimpleNamespace(instrument_class="orbitrap", trace_sample=False, height_cutoff=FLOOR))
    g["pids"] |= {"c", "d"}                                                  # as if each had shown a partner
    arb = {"winners": pd.DataFrame(_winner_rows([("c", RS), ("d", RS_DIM)])),
           "iso_children": pd.DataFrame({"peak_id": ["c34"], "parent_peak_id": ["c"]})}
    BL.start()
    try:
        out = D._iso_gate_winners(led, arb, g, log=lambda *a: None, fam_key=FAM)
        BL.stamp(led, log=lambda *a: None)
    finally:
        BL.stop()
    assert not len(out["winners"]) and not len(out["iso_children"])
    by = led.set_index("peak_id")
    assert by.at["d", "blocked_by"].startswith(f"iso_gate:{FAM}: no 34S line within")    # untestable: refused
    assert by.at["c", "blocked_by"].startswith(f"iso_gate:{FAM}: 34S line at")         # 0.3x: outside the band
    assert by.at["d", "blocked_reading"].startswith(f"{RS_DIM} [M-H]-")


def test_the_family_claims_in_the_late_phase(monkeypatch):
    mc = _ion(RS)
    led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, R34 * BRIGHT)])
    seen, out = _run(monkeypatch, led, {"anion": {RS: "c"}}, phase="curated")
    assert "anion" not in seen and "_carry" in out
    assert (led["role"] == L.ROLE_UNEXPLAINED).all()
    carry = out["_carry"]
    carry["evidence"] = carry["evidence"].iloc[0:0]                          # no GKA structure at all
    seen, _ = _run(monkeypatch, led, {"anion": {RS: "c"}}, phase="series", carried=carry)
    assert [m for m, _a, _r in seen["anion"]] == [[mc]]
    assert led.set_index("peak_id").at["c", "method"] == f"contaminant:{FAM}"


def test_in_run_a_partner_the_target_gate_admits_can_still_fail_the_winner_gate(monkeypatch):
    """The two gates read different bands: the target gate admits a partner at 0.5-2x the one-sulfur
    prediction (7 % of the parent: inside 2.2-8.9 %), the winner gate asks the line to fit S1 better than
    S2 -- at 7 % it fits S2 (8.9 %) better than S1 (4.4 %), so the enumerated, scored winner is refused
    and the peak and its partner stay unexplained."""
    from peaky.assignment import blocked as BL
    mc = _ion(RS)
    led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, 0.07 * BRIGHT)])
    BL.start()
    try:
        seen, _ = _run(monkeypatch, led, {"anion": {RS: "c"}}, kids={"anion": [("c34", "c", "34S")]})
        BL.stamp(led, log=lambda *a: None)
    finally:
        BL.stop()
    (mzs, _a, _r), = seen["anion"]
    assert mzs == [mc]                                                      # the target gate admitted it
    by = led.set_index("peak_id")
    assert by.at["c", "role"] == L.ROLE_UNEXPLAINED and by.at["c34", "role"] == L.ROLE_UNEXPLAINED
    assert by.at["c", "blocked_by"].startswith(f"iso_gate:{FAM}: 34S line at 0.070x the parent fits S2")


def _partner_m0(led, pid, *, confidence, ion_score, locked=False):
    """`pid` read by base as an M0 of its own (a CHO stand-in), before pass 3."""
    L.commit_assignment(led, pid, neutral_formula="C9H8O2", adduct="[M-H]-", ion_formula="C9H7O2-",
                        ion_score=ion_score, compound_score=ion_score, ppm_error=0.4, pass_no=1,
                        method="grid", confidence=confidence, commentary="base reading")
    if locked:
        L.lock_peaks(led, [pid])


def test_the_family_takes_over_a_partner_base_read_as_its_own_m0(monkeypatch):
    """`claim_unexplained_only` covers the WINNER's peak, not its 34S partner: a partner line base had
    committed as an M0 of its own is taken over as the winner's 34S isotopologue through the shared
    child-displacement rule (core.commit_winners), when the partner sits at +1.995796 within the own-line
    window at the 34S ratio and its own reading is Good / Low (not High, not locked) with an ion score not
    above the winner's. Otherwise the partner keeps its M0 and the winner commits without that child."""
    mc = _ion(RS)
    cases = {
        "good, weaker": (dict(confidence="Good", ion_score=0.6), True),
        "low, weaker": (dict(confidence="Low", ion_score=0.5), True),
        "good, equal": (dict(confidence="Good", ion_score=0.9), True),       # parent >= child displaces
        "high": (dict(confidence="High", ion_score=0.6), False),
        "good, stronger": (dict(confidence="Good", ion_score=0.95), False),
        "locked": (dict(confidence="Good", ion_score=0.6, locked=True), False),
    }
    for name, (kw, taken) in cases.items():
        led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, R34 * BRIGHT)])
        _partner_m0(led, "c34", **kw)
        _run(monkeypatch, led, {"anion": {RS: "c"}}, kids={"anion": [("c34", "c", "34S")]})
        by = led.set_index("peak_id")
        assert by.at["c", "role"] == L.ROLE_M0 and by.at["c", "method"] == f"contaminant:{FAM}", name
        if taken:
            assert by.at["c34", "role"] == L.ROLE_ISO and by.at["c34", "parent_peak_id"] == "c", name
            assert str(by.at["c34", "commentary"]).startswith("DISPLACED to 34S isotopologue of 'c'"), name
        else:
            assert by.at["c34", "role"] == L.ROLE_M0 and by.at["c34", "neutral_formula"] == "C9H8O2", name


# --------------------------------------------------------------------------- everywhere else: as before
def test_off_a_nitrate_orbitrap_run_the_family_is_neither_held_nor_claimed(monkeypatch):
    mc = _ion(RS)
    for cfg, run in ((_cfg(run=BR_RUN), BR_RUN), (_cfg("tof"), NO3_RUN), (_cfg(None), NO3_RUN),
                     (_cfg(run=()), NO3_RUN)):
        led = _ledger([("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, R34 * BRIGHT)])
        seen, out = _run(monkeypatch, led, {"anion": {RS: "c"}}, cfg=cfg, run_adducts=run)
        assert "anion" not in seen, (cfg.instrument_class, cfg.run_adducts)
        assert (led["role"] == L.ROLE_UNEXPLAINED).all()
        # the late phase with no series evidence returns early, exactly as before the family existed
        empty = pd.DataFrame(columns=["unit", "mass", "n_links", "significant", "action"])
        seen, out = _run(monkeypatch, led, {"anion": {RS: "c"}}, cfg=cfg, run_adducts=run, phase="series",
                         carried={"evidence": empty})
        assert out == {"committed": 0, "locked": 0, "iso_attached": 0} and not seen


def test_organosulfate_is_unchanged(monkeypatch):
    """The same file with and without the new family: organosulfate enumerates the same peaks in the same
    box on the same channels and commits the same row; the anion family takes only what it left."""
    mo, mc = _ion(OS), _ion(RS)
    rows = [("o", mo, BRIGHT), ("o34", mo + ISO.D_34S, R34 * BRIGHT),
            ("c", mc, BRIGHT), ("c34", mc + ISO.D_34S, R34 * BRIGHT)]
    readings = {"organosulfate": {OS: "o"}, "anion": {RS: "c", OS: "o"}}
    out = {}
    for name, prof in (("before", AIR_BEFORE), ("after", AIR)):
        led = _ledger(rows)
        seen, _ = _run(monkeypatch, led, readings, prof=prof)
        out[name] = (seen, led.set_index("peak_id"))
    (s0, by0), (s1, by1) = out["before"], out["after"]
    assert s0["organosulfate"] == s1["organosulfate"]
    (_m, ads, rng), = s1["organosulfate"]
    assert set(ads) == {"[M-H]-", "[M+NO3]-"} and rng["O"] == (3, 6)
    for by in (by0, by1):
        assert by.at["o", "neutral_formula"] == OS and by.at["o", "method"] == "contaminant:organosulfate"
    assert by0.at["c", "role"] == L.ROLE_UNEXPLAINED and "anion" not in s0
    assert by1.at["c", "method"] == f"contaminant:{FAM}"
    for col in ("role", "neutral_formula", "method", "confidence"):
        assert by0.at["o", col] == by1.at["o", col], col
