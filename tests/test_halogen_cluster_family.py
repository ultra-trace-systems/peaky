"""The whole-cluster halogen family (part (b)) on the assignment side: the run-time dispatch in pass 3, the
alternatives it lists (F3), the VK exemption on the assignment side, the b4 / b5 / gated-read
substitutions and the R3 tier rule. Every fixture is synthetic ("naled-like", "urea-like" channels);
the HC0 reads themselves are halclusters' (tests/test_halclusters.py) and are planted here as the worker
state or a stubbed exact-ion test.

Run: pytest tests/test_halogen_cluster_family.py -q
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from peaky import ledger as L
from peaky import passes as P
from peaky.assignment import tiers as T
from peaky.assignment.passes import directors as D
from peaky.batch import halclusters as HC
from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from peaky.chem import isotopes as ISO

QUIET = dict(log=lambda *a: None)
URO = X.get_context("uronium")
AIR = X.get_context("ambient-air")
UREA = "[M+(CH4N2O)H]+"
ADDUCTS = ["[M+H]+", UREA, "[M+Na]+", "[M+NH4]+"]

NALED_LIKE = "C4H7Br2Cl2O4P"           # (H+X)/C 2.75: over the urea-like context's 2.6 upper bound
S1_VAR = "C8H12Br2Cl2O2S"             # same halogen set, an S backbone: passes the HC0 set test ('left')
S2_VAR = "C7H10Br2Cl2O2S2"            # same set, S2: the stubbed HC0 set test fails it ('excluded')
FOUR_TYPES = "C9H14Br2Cl2N2S"         # N, S, Cl, Br: refused by the heteroatom-type rule, another ion
SAME_ION = "C5H11Br2Cl2N2O5P"         # [M+H]+ of the same ion as NALED_LIKE [M+urea H]+ (N, P, Cl, Br)
MZ = C.ion_mz(NALED_LIKE, UREA)
H0 = 1e5


@pytest.fixture(autouse=True)
def _no_state(monkeypatch):
    for k in HC.SWITCH_ENV.values():
        monkeypatch.delenv(k, raising=False)
    HC.clear_table()
    yield
    HC.clear_table()


def _target(mz=MZ, n_br=2, n_cl=2, score=0.62, n20=8):
    return dict(mz=float(mz), n_cl=n_cl, n_br=n_br, set=f"Br{n_br}Cl{n_cl}", score=score, n20=n20)


def _install(*targets):
    HC.set_table(HC.Dispatch(targets=tuple(targets) or (_target(),), parents={}, res={}, charge=1,
                             switches=HC.switches()))


def _ion(f, a):
    return C.format_formula(T._ion_counts(f, a)) + a[-1]


def _srow(compound, adduct, pid, *, score, label="M0", base=True, mz=MZ):
    ion = _ion(compound, adduct)
    return dict(compound_formula=compound, compound_score=score, compound_category=2, ion_formula=ion,
                ion_score=score, ion_category=2, mechanism_id="m", isotope_formula=ion, iso_label=label,
                is_base=base, theo_mz=mz, rel_abundance=1.0, iso_score=score, iso_category=2,
                sample_peak_id=pid, sample_peak_mz=mz, sample_peak_intensity=H0, ppm_error=0.3,
                abundance_error=0.0)


SCORED = pd.DataFrame([
    _srow(NALED_LIKE, UREA, "t", score=0.95),
    _srow(S1_VAR, "[M+H]+", "t", score=0.90),
    _srow(S2_VAR, "[M+H]+", "t", score=0.97),
    _srow(FOUR_TYPES, "[M+H]+", "t", score=0.96),
    _srow(SAME_ION, "[M+H]+", "t", score=0.94),
])


def _led():
    """The target peak with its own 81Br / 37Cl / 34S lines (the commit contract reads them) and a peak off
    every target."""
    rows = [("t", MZ, H0), ("t81", MZ + ISO.D_81BR, 2 * ISO.R_81BR_PER_BR * H0),
            ("t37", MZ + ISO.D_37CL, 2 * ISO.R_37CL_PER_CL * H0), ("t34", MZ + ISO.D_34S, ISO.R_34S_PER_S * H0),
            ("o", 250.1, H0)]
    return L.new_ledger(pd.DataFrame(rows, columns=["peak_id", "mz", "height"]))


def _hc0_stub(mz, counts, tol_ppm=1.0):
    return {"state": "F" if counts.get("S", 0) >= 2 else "P", "score": 0.5, "m2_testable": True}


def _run(monkeypatch, led, *, prof=URO, klass="orbitrap", enum=None):
    seen = []

    def fake_enum(client, mzs, mech_ids, ranges, cfg, adducts, **kw):
        if ranges["Br"][1] > 0:
            seen.append((sorted(mzs), dict(ranges)))
            return set(enum if enum is not None else (NALED_LIKE, S1_VAR, S2_VAR, FOUR_TYPES, SAME_ION))
        return set()

    monkeypatch.setattr(D, "_enumerate", fake_enum)
    monkeypatch.setattr(D, "_mech_ids_for", lambda client, adducts: [])
    monkeypatch.setattr(D.IO, "score_candidates",
                        lambda client, sid, formulas, **k: SCORED[SCORED["compound_formula"].isin(formulas)])
    monkeypatch.setattr(HC, "ion_test", _hc0_stub)
    cfg = P.PassConfig(height_cutoff_cps=1.0)
    cfg.instrument_class = klass
    D.run_pass3(None, "s", led, prof, None, cfg, ADDUCTS, reagent=None, **QUIET)
    return seen


# --------------------------------------------------------------------------- dispatch
def test_t12_no_dispatched_target_runs_nothing(monkeypatch):
    led = _led()
    assert _run(monkeypatch, led) == []
    assert (led["method"].astype(str) != T.HALCLUSTER_METHOD).all()


def test_t12_inserted_only_on_a_whole_cluster_context_and_an_orbitrap(monkeypatch):
    _install()
    assert _run(monkeypatch, _led(), prof=AIR) == []
    assert _run(monkeypatch, _led(), klass="tof") == []
    assert _run(monkeypatch, _led(), klass=None) == []
    seen = _run(monkeypatch, _led())
    assert len(seen) == 1 and seen[0][0] == [MZ]                     # only the peak on the target
    rng = seen[0][1]
    assert rng["Br"] == (2, 2) and rng["Cl"] == (2, 2)               # the target's own set, exactly
    assert rng["S"] == (0, URO.max_S) and rng["P"] == (0, URO.max_P) and rng["Si"] == (0, URO.max_Si)
    assert rng["F"] == (0, 0)


def test_t12_the_family_claims_first_among_the_gated_families_in_the_late_phase(monkeypatch):
    _install()
    logs = []
    monkeypatch.setattr(D, "_enumerate", lambda *a, **k: set())
    monkeypatch.setattr(D, "_mech_ids_for", lambda client, adducts: [])
    cfg = P.PassConfig(height_cutoff_cps=1.0)
    cfg.instrument_class = "orbitrap"
    D.run_pass3(None, "s", _led(), URO, None, cfg, ADDUCTS, reagent=None, phase="curated", log=logs.append)
    held = [m for m in logs if "isotope-gated families held" in m]
    assert held and held[0].split(": ", 1)[1].startswith("halogen_cluster, ")


# --------------------------------------------------------------------------- the alternatives (F3)
def _alts(led, pid="t"):
    return json.loads(led.set_index("peak_id").at[pid, "alternatives"])


def test_t19_f3_the_commit_lists_every_reading_with_its_hc0_status(monkeypatch):
    monkeypatch.setenv("PEAKY_HC0_VK", "1")
    _install()
    led = _led()
    _run(monkeypatch, led)
    by = led.set_index("peak_id")
    assert by.at["t", "role"] == L.ROLE_M0
    assert by.at["t", "neutral_formula"] == NALED_LIKE and by.at["t", "adduct"] == UREA
    assert by.at["t", "method"] == T.HALCLUSTER_METHOD
    st = {a["formula"]: a["hc0_status"] for a in _alts(led)}
    assert st == {NALED_LIKE: T.HC0_WINNER, S1_VAR: T.HC0_LEFT, S2_VAR: T.HC0_EXCLUDED,
                  FOUR_TYPES: T.HC0_HETTYPES, SAME_ION: T.HC0_SAME_ION}
    assert _alts(led)[0]["hc0_status"] == T.HC0_WINNER                # the winner's own entry first
    het = next(a for a in _alts(led) if a["hc0_status"] == T.HC0_HETTYPES)
    assert het["ion"] == _ion(FOUR_TYPES, "[M+H]+")
    want = (C.ion_mz(FOUR_TYPES, "[M+H]+") - MZ) * 1e3
    assert het["delta_mda"] == pytest.approx(want, abs=1e-3)
    assert all(a["eff_score"] is not None for a in _alts(led))       # every reading carries its score
    # the better-scored excluded and refused readings never won
    assert by.at["t", "neutral_formula"] not in (S2_VAR, FOUR_TYPES)


def test_vk_a_the_exemption_decides_whether_the_naled_like_reading_commits(monkeypatch):
    """VK-a in miniature: with PEAKY_HC0_VK off the over-2.6 reading is refused by the context filter and
    the next eligible reading takes the line; on, the naled-like reading commits."""
    _install()
    led = _led()
    _run(monkeypatch, led)
    by = led.set_index("peak_id")
    assert by.at["t", "neutral_formula"] == S1_VAR
    assert NALED_LIKE not in {a["formula"] for a in _alts(led)}
    monkeypatch.setenv("PEAKY_HC0_VK", "1")
    led = _led()
    _run(monkeypatch, led)
    assert led.set_index("peak_id").at["t", "neutral_formula"] == NALED_LIKE


def test_no_reading_passing_the_hc0_set_test_commits_nothing(monkeypatch):
    monkeypatch.setenv("PEAKY_HC0_VK", "1")
    _install()
    led = _led()
    _run(monkeypatch, led, enum=(S2_VAR, FOUR_TYPES))
    assert led.set_index("peak_id").at["t", "role"] == L.ROLE_UNEXPLAINED


def test_a_reading_of_another_halogen_set_is_excluded(monkeypatch):
    """A target read Br1Cl2 at the line: the Br2Cl2 readings are not its set."""
    monkeypatch.setenv("PEAKY_HC0_VK", "1")
    _install(_target(n_br=1, n_cl=2))
    led = _led()
    seen = _run(monkeypatch, led, enum=(NALED_LIKE, S1_VAR))
    assert seen[0][1]["Br"] == (1, 1)
    assert led.set_index("peak_id").at["t", "role"] == L.ROLE_UNEXPLAINED


# --------------------------------------------------------------------------- b4: the off-budget demote
ORBI_CFG = P.PassConfig(height_cutoff_cps=1.0)
ORBI_CFG.instrument_class = "orbitrap"


def _budget_led(method=T.HALCLUSTER_METHOD, *, br_line=True):
    """One committed naled-like row on the urea-like channel; its 37Cl line is blended into the 81Br one
    (no own 37Cl line), its 81Br line at the Br2 prediction."""
    rows = [dict(peak_id="p0", mz=MZ, height=2e4, role="M0", tier="Assigned", neutral_formula=NALED_LIKE,
                 adduct=UREA, ion_formula="", method=method, below_assignability=False, isotopologues="[]",
                 degeneracy_note="", commentary="", confidence="Good (halogen_cluster)")]
    if br_line:
        rows.append(dict(peak_id="i0", mz=MZ + ISO.D_81BR, height=2 * ISO.R_81BR_PER_BR * 2e4, role="unexplained",
                         tier=None, neutral_formula=None, adduct=None, ion_formula=None, method=None,
                         below_assignability=False, isotopologues=None, degeneracy_note=None, commentary=None,
                         confidence=None))
    return pd.DataFrame(rows)


def test_b4_the_hc0_target_pass_is_the_own_line_of_both_halogens():
    from peaky.assignment import plausibility as PL
    _install()
    led = _budget_led()
    out = PL.demote_off_budget(led, context=URO, cfg=ORBI_CFG, **QUIET)
    assert out["budget_iso_kept"] == 1 and out["budget_demoted"] == 0
    assert led.loc[0, "tier"] == "Assigned"
    c = led.loc[0, "commentary"]
    assert "on its own isotope lines" in c and "whole-cluster HC0 read Br2Cl2, score 0.62, n20 8" in c


@pytest.mark.parametrize("case", ["no state", "other family", "other set"])
def test_b4_without_the_target_pass_the_row_is_a_lead(case):
    from peaky.assignment import plausibility as PL
    if case == "other set":
        _install(_target(n_br=1, n_cl=2))
    elif case == "other family":
        _install()
    led = _budget_led("contaminant:organochlorine" if case == "other family" else T.HALCLUSTER_METHOD)
    out = PL.demote_off_budget(led, context=URO, cfg=ORBI_CFG, **QUIET)
    assert out["budget_demoted"] == 1 and led.loc[0, "lead_by"] == "off_budget"


# --------------------------------------------------------------------------- tiers: b5, gated, blanket, R3
TIER_CFG = P.PassConfig(height_cutoff_cps=1000.0, instrument_type="orbi")
TIER_CFG.instrument_class = "orbitrap"
OWN = T.OWN_CAL


def _win(neutral=NALED_LIKE, adduct=UREA, eff=0.9):
    return {"formula": neutral, "adduct": adduct, "ion_score": 0.93, "raw_score": 0.93, "eff_score": eff,
            "ppm": 0.2, "hc0_status": T.HC0_WINNER}


def _tier_led(neutral=NALED_LIKE, adduct=UREA, *, alts="winner", kid=False, h=2e4, method=T.HALCLUSTER_METHOD,
              ppm=0.2, br_line=True, **cols):
    """One committed pass-3 row at its exact m/z (+ its 81Br line at the ion's first-order ratio, a 13C
    child), with `alternatives` (the winner's own entry by default) and any extra ledger columns."""
    m0 = C.ion_mz(neutral, adduct)
    ion = T._ion_counts(neutral, adduct)
    peaks = [("A", m0, h)]
    if br_line and ion.get("Br"):
        peaks.append(("A81", m0 + ISO.D_81BR, ion["Br"] * ISO.R_81BR_PER_BR * h))
    if kid:
        peaks.append(("A13", m0 + ISO.D_13C_EXACT, 0.05 * h))
    led = L.new_ledger(pd.DataFrame(peaks, columns=["peak_id", "mz", "height"]))
    L.commit_assignment(led, "A", neutral_formula=neutral, adduct=adduct, ion_formula="", ion_score=0.93,
                        compound_score=0.93, eff_score=0.9, eff_margin=0.3, tied=False, ppm_error=ppm, pass_no=3,
                        method=method, confidence="Good (halogen_cluster)", commentary="Pass 3",
                        alternatives=([_win(neutral, adduct)] if alts == "winner" else (alts or [])),
                        isotopologues=([{"label": "13C", "score": 0.9, "peak_id": "A13"}] if kid else []))
    if kid:
        L.attach_isotopologue(led, "A13", "A", iso_label="13C", iso_match_score=0.9)
    i = led.index[led["peak_id"] == "A"]
    for k, v in cols.items():
        led.loc[i, k] = v
    return led


def _tier(led, cal=OWN, split=None):
    out = T.compute_tiers(led, cfg=TIER_CFG, profile=URO, cal=cal, _split_rows=split)
    return out.set_index("peak_id").loc["A"]


def _on(monkeypatch, neutral=NALED_LIKE, adduct=UREA, tier="1", **tkw):
    monkeypatch.setenv("PEAKY_HC0_TIER", tier)
    ion = T._ion_counts(neutral, adduct)
    _install(_target(mz=C.ion_mz(neutral, adduct), n_br=ion.get("Br", 0), n_cl=ion.get("Cl", 0), **tkw))


R3_NOTE = ("mono-isotopic P rule answered by the whole-cluster HC0 read Br2Cl2 (score 0.62, n20 8; no "
           "alternative left after the HC0 set test)")
MONO_P = "mono-isotopic P with no cross-channel / series corroboration"


def test_t19_r3_a_target_pass_with_no_alternative_left_answers_the_mono_p_rule(monkeypatch):
    _on(monkeypatch)
    t = _tier(_tier_led())
    assert t["tier"] == T.TIER_ASSIGNED, t["tier_reason"]
    assert t["tier_reason"].endswith(R3_NOTE)
    assert "Br2Cl2 on its whole blended cluster (HC0 score 0.62, n20 8; formula decided among 0 listed " \
           "alternatives)" in t["tier_reason"]
    assert "mixed Br/Cl" not in t["tier_reason"] and t["tier_reason"].count("answered by") == 1


def test_t19_r3_is_off_by_default_and_with_the_switch_at_0(monkeypatch):
    for v in ("0", ""):
        _on(monkeypatch, tier=v)
        t = _tier(_tier_led())
        assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith(MONO_P), t["tier_reason"]


def test_t19_r3_a_left_s_variant_keeps_the_rule_and_ties(monkeypatch):
    _on(monkeypatch)
    left = dict(_win(S1_VAR, "[M+H]+", eff=0.88), hc0_status=T.HC0_LEFT)
    t = _tier(_tier_led(alts=[_win(), left]))
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith(MONO_P)
    t = _tier(_tier_led(alts=[_win(), left], kid=True))                # corroborated: the tie decides
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith(f"near-tie: best alternative ({S1_VAR})")


def test_t19_r3_fails_closed_without_worker_state(monkeypatch):
    monkeypatch.setenv("PEAKY_HC0_TIER", "1")
    t = _tier(_tier_led())
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith(MONO_P)


@pytest.mark.parametrize("cell", [float("nan"), "{not json", "[]"])
def test_t19_r3_fails_closed_on_missing_unparsable_or_empty_alternatives(monkeypatch, cell):
    _on(monkeypatch)
    led = _tier_led()
    led.loc[led["peak_id"] == "A", "alternatives"] = cell
    t = _tier(led)
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith(MONO_P)


def test_t19_r3_leaves_a_p_row_of_any_other_route_alone(monkeypatch):
    _on(monkeypatch)
    for m in ("certified:multi-channel", "contaminant:halogen_dbp"):
        t = _tier(_tier_led(method=m, alts=[]))
        assert t["tier"] == T.TIER_CANDIDATE and "answered by" not in t["tier_reason"], (m, t["tier_reason"])


@pytest.mark.parametrize("case", ["z-tail", "blended", "persist-only", "Si", "background", "mass_degenerate",
                                  "reagent_n"])
def test_t19_r3_lifts_no_other_gate(monkeypatch, case):
    """A (b) row R3 answers the mono-P rule for, which another gate catches, stays Candidate with that
    gate's reason (`corroborated` is never set)."""
    neutral, adduct, cal, kw = NALED_LIKE, UREA, OWN, {}
    if case == "z-tail":
        cal, kw = (0.0, 0.05), {"ppm": 0.5}
    elif case == "blended":
        kw = dict(resolvability="blended", sep_hwhm=0.5, d_crit_hwhm=1.0)
    elif case == "persist-only":
        kw = dict(admitted_by="occurrence")
    elif case == "Si":
        neutral = "C6H11Br2Cl2O4PSi"
    elif case == "background":
        adduct = "[M+CO3]-"
    elif case == "mass_degenerate":
        kw = dict(degeneracy_density=5)
    elif case == "reagent_n":
        neutral = "C6H10Br2Cl2N3O4P"                                      # N3 on the urea-like channel ...
        kw = dict(alts=[_win(neutral), dict(_win("C7H14Br2Cl2N5O5P", "[M+H]+", 0.88),  # ... and N5 as [M+H]+
                                            hc0_status=T.HC0_SAME_ION)])
    want = {"z-tail": "mass error +0.50 ppm", "blended": "blended peak:", "persist-only": "persistent-weak:",
            "Si": "Si1 ", "background": "background air-ion channel [M+CO3]-", "mass_degenerate": "mass-degenerate:",
            "reagent_n": T.REAGENT_N_RICH_MARK}[case]
    _on(monkeypatch, neutral, adduct)
    t = _tier(_tier_led(neutral, adduct, **kw), cal=cal)
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith(want), t["tier_reason"]
    assert "answered by" not in t["tier_reason"]


def test_t19_r3_lifts_no_isobar_cap_in_the_split_aware_call(monkeypatch):
    """cap_n acts in the split-aware call only (the isobar is an open split, never a tier cap): there the
    (b) row R3 answers the mono-P rule for is Candidate with the isobar's reason."""
    _on(monkeypatch)
    alts = [_win(), dict(_win(SAME_ION, "[M+H]+", 0.88), hc0_status=T.HC0_SAME_ION)]
    t = _tier(_tier_led(alts=alts), split={"A"})
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith("reagent-N isobar unresolved:")


def test_t19_density_catches_a_non_p_family_row_whatever_the_state(monkeypatch):
    br1cl1 = "C9H15BrClNO3"
    _on(monkeypatch, br1cl1, "[M+H]+")
    left = dict(_win(br1cl1.replace("O3", "O2S"), "[M+H]+", eff=0.83), hc0_status=T.HC0_LEFT)
    t = _tier(_tier_led(br1cl1, "[M+H]+", alts=[_win(br1cl1, "[M+H]+"), left]))
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith("1 alternative(s) within 0.1"), \
        t["tier_reason"]


def test_t19_twin_untestable_is_never_lifted(monkeypatch):
    """The branch keeps its rule on a Br row of another route with R3 on, worker state present and a
    target at its line. A (b) row never reaches it with R3 answering the mono-P rule (b5 reads the same
    pass, so its twin is `supported`); without a pass at its line it keeps its per-file reads."""
    br1 = "C10H13BrO2"
    _on(monkeypatch, br1, "[M+H]+")
    t = _tier(_tier_led(br1, "[M+H]+", method="contaminant:halogen_dbp", alts=[], h=1500.0, br_line=False))
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith("Br1 untestable at this intensity"), \
        t["tier_reason"]
    _install(_target(mz=300.0))                                         # a target elsewhere: no pass at the line
    t = _tier(_tier_led(br_line=False))                                 # ... and no own 81Br line on the file
    assert t["tier"] == T.TIER_CANDIDATE and "count refuted by its isotope envelope" in t["tier_reason"]
    assert "whole-cluster" not in t["tier_reason"]


# --------------------------------------------------------------------------- b5, the blanket
def test_t12_b5_the_twin_of_a_b_row_is_its_hc0_target_pass(monkeypatch):
    """No 81Br line on the file (the per-file read refutes the Br count), the HC0 target pass supports it."""
    led = _tier_led(br_line=False)
    t = _tier(led)                                                      # no state: the per-file read
    assert t["tier"] == T.TIER_CANDIDATE and "count refuted by its isotope envelope" in t["tier_reason"]
    assert "whole-cluster" not in t["tier_reason"]
    _on(monkeypatch)
    t = _tier(_tier_led(br_line=False))
    assert t["tier"] == T.TIER_ASSIGNED and "Br2Cl2 on its whole blended cluster" in t["tier_reason"]
    # a planted HC0 failure for the set: refuted, in the pass's words
    _install(_target(n_br=1, n_cl=2))
    t = _tier(_tier_led())
    assert t["tier"] == T.TIER_CANDIDATE
    assert t["tier_reason"] == ("Br2Cl2 count refuted by its isotope envelope: whole-cluster HC0 read Br1Cl2, "
                                "score 0.62, n20 8")


def test_t12_the_mixed_blanket_is_skipped_for_the_family_only(monkeypatch):
    br1cl1 = "C9H15BrClNO3"
    _on(monkeypatch, br1cl1, "[M+H]+")
    t = _tier(_tier_led(br1cl1, "[M+H]+", alts=[_win(br1cl1, "[M+H]+")]))
    assert t["tier"] == T.TIER_ASSIGNED and "mixed" not in t["tier_reason"], t["tier_reason"]
    t = _tier(_tier_led(br1cl1, "[M+H]+", method="certified:multi-channel", alts=[]))
    assert t["tier"] == T.TIER_CANDIDATE and t["tier_reason"].startswith("mixed Br/Cl halogenation")


def test_t12_no_candidate_cap_of_its_own():
    import inspect
    for mod in (T, D):
        assert "HALCLUSTER_HOLD" not in inspect.getsource(mod)


# --------------------------------------------------------------------------- F3 in tier_reason
def test_t19_f3_a_refused_reading_is_noted_and_never_tied(monkeypatch):
    _on(monkeypatch)
    ref = dict(_win(FOUR_TYPES, "[M+H]+", eff=0.95), hc0_status=T.HC0_HETTYPES,
               ion=C.format_formula(T._ion_counts(FOUR_TYPES, "[M+H]+")) + "+", delta_mda=-0.075)
    t = _tier(_tier_led(alts=[_win(), ref]))
    assert t["tier"] == T.TIER_ASSIGNED, t["tier_reason"]                # a better-scored refused reading ties nothing
    assert t["tier_reason"].endswith(
        f"; {ref['ion']} (-0.075 mDa) removed by the heteroatom-type rule, not by data")
    assert t["candidate_density"] == 1


# --------------------------------------------------------------------------- R4 on the assignment side
def test_t19_r4_a_held_or_associated_target_gets_no_row(monkeypatch):
    monkeypatch.setenv("PEAKY_HC0_VK", "1")
    for kw in ({"held": (MZ,)}, {"associated": (MZ,)}):
        HC.set_table(HC.Dispatch(targets=(), parents={}, res={}, charge=1, switches=HC.switches(), **kw))
        led = _led()
        assert _run(monkeypatch, led) == []
        assert led.set_index("peak_id").at["t", "role"] == L.ROLE_UNEXPLAINED


def test_t19_no_proof_wording_on_the_assignment_side():
    import inspect
    from peaky.assignment import plausibility as PL
    import re
    for mod in (T, D, PL):
        assert not re.search(r"\bproven\b", inspect.getsource(mod))


def test_t19_r3_is_never_evaluated_for_a_non_family_row_with_alternatives(monkeypatch):
    """R3's family check on its own: a P row of another route, at a line whose HC0 target pass holds for its ion's
    set and with non-empty alternatives (no `left` entry), never reaches the target pass or R3; the family row
    does. (Today the mixed Br/Cl blanket would also keep such a row Candidate; this test does not rely on it.)"""
    _on(monkeypatch)
    seen = []
    _tp, _r3 = T._hc0_target_pass, T._r3_whole_cluster

    def tp(r, formula, counts):
        out = _tp(r, formula, counts)
        seen.append(("tp", formula, out is not None))
        return out

    def r3(t, alts):
        out = _r3(t, alts)
        seen.append(("r3", None, out))
        return out
    monkeypatch.setattr(T, "_hc0_target_pass", tp)
    monkeypatch.setattr(T, "_r3_whole_cluster", r3)
    for m in ("certified:multi-channel", "contaminant:halogen_dbp"):
        seen.clear()
        t = _tier(_tier_led(method=m, alts=[_win()]))
        assert seen == [], (m, seen)
        assert t["tier"] == T.TIER_CANDIDATE and "answered by" not in t["tier_reason"], (m, t["tier_reason"])
    seen.clear()
    t = _tier(_tier_led(alts=[_win()]))                                  # control: the family row reads R3 = True
    assert ("tp", NALED_LIKE, True) in seen and ("r3", None, True) in seen, seen
    assert t["tier"] == T.TIER_ASSIGNED and t["tier_reason"].endswith(R3_NOTE)
