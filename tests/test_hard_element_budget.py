"""The hard element budget and the series anchors' budget.

  * ContextProfile.hard_element_budget -- a context that declares what the gas
    supply can make (clean-chamber) binds every proposer to its element spaces;
  * degeneracy.run_budget_check -- the budget as a predicate over the context
    plus the families it opens, a curated formula always kept;
  * passes.hard_budget_check / anchor_budget_check -- who applies it: the hard
    budget class-free, the anchor check also on a TOF-class run, neither on an
    Orbitrap or unknown-class run on an ordinary budget;
  * pass 6 (ladder gap-fill) and pass 4 (deep series) -- an off-budget,
    non-curated anchor seeds nothing there; a hard budget refuses the rung too;
  * plausibility.clear_off_hard_budget and the element-evidence stage -- the
    backstop that clears what any other route stored past a hard budget.

Synthetic ledgers and fake scorers; nothing is read from disk.

Run: pytest tests/test_hard_element_budget.py -q
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from peaky import ladders as LAD
from peaky import ledger as L
from peaky import passes as P
from peaky.assignment import degeneracy as DG
from peaky.assignment import plausibility as PL
from peaky.assignment import residual as RD
from peaky.chem import chemistry as C
from peaky.chem import contexts as X

AIR = X.get_context("ambient-air")
CLEAN = X.get_context("clean-chamber")
NOLOG = dict(log=lambda *a: None)

S2_ANCHOR = "C11H23NO2S2"       # an S2 reading of a two-channel pair (off the ambient S1 budget)
S2_RUNG = "C11H23NO3S2"         # its +O rung


def _cfg(klass=None, **kw):
    c = P.PassConfig(height_cutoff_cps=100.0)
    c.instrument_class = klass
    c.cal_mu, c.cal_sigma = 0.0, 0.5
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# --------------------------------------------------------------------------- the context flag
def test_only_a_context_that_declares_its_supply_has_a_hard_budget():
    assert CLEAN.hard_element_budget is True
    for name in ("ambient-air", "chamber", "indoor-air"):
        assert X.get_context(name).hard_element_budget is False, name


def test_the_budget_predicate_reads_the_spaces_and_spares_a_curated_formula():
    chk = DG.run_budget_check(CLEAN)
    assert chk("C10H16O5") == (True, None)
    keep, why = chk("C10H16O5S")
    assert not keep and why == "S=1 > 0"
    assert chk("C10H16O5S2")[0] is False
    assert DG.run_budget_check(CLEAN, curated={"C10H16O5S"})("C10H16O5S")[0]
    # a family that lifts a zero cap opens its space (organosulfate: S1)
    assert DG.run_budget_check(CLEAN, families=("organosulfate",))("C10H16O8S")[0]
    assert not DG.run_budget_check(CLEAN, families=("organosulfate",))("C10H16O8S2")[0]


def test_who_applies_the_budget():
    # a hard budget: class-free
    for klass in (None, "orbitrap", "tof"):
        assert P.hard_budget_check(CLEAN, _cfg(klass)) is not None
        assert P.anchor_budget_check(L.new_ledger(pd.DataFrame({"peak_id": [], "mz": [], "height": []})),
                                     CLEAN, _cfg(klass)) is not None
    # an ordinary budget: no hard check anywhere; the anchor check on a TOF only
    led = L.new_ledger(pd.DataFrame({"peak_id": ["a"], "mz": [200.0], "height": [1.0]}))
    for klass in (None, "orbitrap", "tof"):
        assert P.hard_budget_check(AIR, _cfg(klass)) is None
    assert P.anchor_budget_check(led, AIR, _cfg(None)) is None
    assert P.anchor_budget_check(led, AIR, _cfg("orbitrap")) is None
    chk = P.anchor_budget_check(led, AIR, _cfg("tof"))
    assert chk(S2_ANCHOR)[0] is False and chk("C10H16O5S")[0] is True
    # a trace-first sample of a TOF batch keeps the batch's class
    assert P.anchor_budget_check(led, AIR, _cfg("tof", trace_sample=True)) is not None
    # a curated anchor passes
    assert P.anchor_budget_check(led, AIR, _cfg("tof", reflist_formulas=frozenset({S2_ANCHOR})))(S2_ANCHOR)[0]


# --------------------------------------------------------------------------- pass 6
def _ladder_file(anchor=S2_ANCHOR, rung=S2_RUNG):
    a_mz, g_mz = C.ion_mz(anchor, "[M-H]-"), C.ion_mz(rung, "[M-H]-")
    led = L.new_ledger(pd.DataFrame({"peak_id": ["anc", "gap", "far"], "mz": [a_mz, g_mz, 600.0],
                                     "height": [5000.0, 2000.0, 500.0]}))
    ion = C.format_formula({**C.parse_formula(anchor), "H": C.parse_formula(anchor)["H"] - 1}) + "-"
    L.commit_assignment(led, "anc", neutral_formula=anchor, adduct="[M-H]-", ion_formula=ion,
                        ion_score=0.8, compound_score=0.8, ppm_error=0.4, pass_no=7,
                        method="certified:multi-channel", confidence="Low (certified)", commentary="anchor")
    rion = C.format_formula({**C.parse_formula(rung), "H": C.parse_formula(rung)["H"] - 1}) + "-"

    def score(client, sid, formulas, mechanism_ids=None, **kw):
        if rung not in formulas:
            return pd.DataFrame()
        return pd.DataFrame([{"is_base": True, "sample_peak_id": "gap", "sample_peak_mz": g_mz,
                              "compound_formula": rung, "ion_formula": rion, "ion_score": 0.95,
                              "compound_score": 0.95, "ppm_error": 0.3, "iso_label": "M0", "iso_score": None}])
    return led, score


def test_pass6_an_off_budget_anchor_seeds_nothing_on_a_tof():
    led, score = _ladder_file()
    out = LAD.run_ladder_gapfill(None, "S", led, AIR, _cfg(None), ["[M-H]-"], score_fn=score, **NOLOG)
    assert out["committed"] == 1 and "anchors_off_budget" not in out, out      # unknown class: as before
    led, score = _ladder_file()
    out = LAD.run_ladder_gapfill(None, "S", led, AIR, _cfg("tof"), ["[M-H]-"], score_fn=score, **NOLOG)
    assert out["committed"] == 0 and out["anchors_off_budget"] == 1, out
    assert L.role_of(led, "gap") == L.ROLE_UNEXPLAINED
    # curated, the anchor seeds its ladder on the TOF too (the ambient budget binds the anchor only)
    led, score = _ladder_file()
    out = LAD.run_ladder_gapfill(None, "S", led, AIR, _cfg("tof", reflist_formulas=frozenset({S2_ANCHOR})),
                                 ["[M-H]-"], score_fn=score, **NOLOG)
    assert out["committed"] == 1, out


def test_pass6_a_hard_budget_refuses_the_rung_of_a_curated_anchor():
    led, score = _ladder_file()
    out = LAD.run_ladder_gapfill(None, "S", led, CLEAN, _cfg(None, reflist_formulas=frozenset({S2_ANCHOR})),
                                 ["[M-H]-"], score_fn=score, **NOLOG)
    assert out["committed"] == 0 and "anchors_off_budget" not in out, out
    # an in-budget CHO ladder is untouched by the hard budget
    led, score = _ladder_file("C10H16O5", "C10H16O6")
    out = LAD.run_ladder_gapfill(None, "S", led, CLEAN, _cfg("tof"), ["[M-H]-"], score_fn=score, **NOLOG)
    assert out["committed"] == 1, out


# --------------------------------------------------------------------------- pass 4 (deep series)
def test_pass4_an_off_budget_anchor_seeds_no_series_on_a_tof():
    led, _ = _ladder_file()
    empty = lambda *a, **k: pd.DataFrame()      # noqa: E731
    out = RD.stage_b_series(None, "S", led, AIR, _cfg("tof"), ["[M-H]-"], reagent=None, score_fn=empty, **NOLOG)
    assert out.get("anchors_off_budget") == 1, out
    out = RD.stage_b_series(None, "S", led, AIR, _cfg("orbitrap"), ["[M-H]-"], reagent=None, score_fn=empty,
                            **NOLOG)
    assert "anchors_off_budget" not in out, out


# --------------------------------------------------------------------------- the backstop
def _commit(led, pid, neutral, *, method="ladder:gapfill", locked=False):
    L.commit_assignment(led, pid, neutral_formula=neutral, adduct="[M-H]-", ion_formula=None, ion_score=0.8,
                        ppm_error=0.2, pass_no=6, method=method, confidence="Low", commentary="t")
    if locked:
        L.lock_peaks(led, [pid])


def _backstop_file():
    led = L.new_ledger(pd.DataFrame({"peak_id": list("abcde"), "mz": [200.0, 250.0, 300.0, 350.0, 400.0],
                                     "height": [1e4] * 5}))
    _commit(led, "a", "C10H16O5")                              # in budget
    _commit(led, "b", "C9H16O2S2")                             # off budget: cleared
    _commit(led, "c", "C2HF3O2", method="known:perfluoroacid")  # a pass-0 row: exempt
    _commit(led, "d", "C8H12O4S")                              # curated below
    _commit(led, "e", "C7H10O3S2", locked=True)                # locked: kept, counted
    return led


def test_the_backstop_clears_what_a_hard_budget_forbids():
    led = _backstop_file()
    audit: list = []
    chk = P.hard_budget_check(CLEAN, _cfg(None, reflist_formulas=frozenset({"C8H12O4S"})))
    out = PL.clear_off_hard_budget(led, check=chk, label="clean-chamber", audit=audit, **NOLOG)
    assert out == {"hard_budget_cleared": 1, "hard_budget_locked_kept": 1}, out
    roles = dict(zip(led["peak_id"], led["role"]))
    assert roles["b"] == L.ROLE_UNEXPLAINED
    assert all(roles[p] == L.ROLE_M0 for p in "acde")
    com = led.set_index("peak_id").loc["b", "commentary"]
    assert com.startswith("CLEARED (hard element budget: C9H16O2S2 outside the clean-chamber element budget")
    assert len(audit) == 1 and audit[0]["neutral_formula"] == "C9H16O2S2"
    # an ordinary budget: no check, nothing touched
    led = _backstop_file()
    assert PL.clear_off_hard_budget(led, check=None, **NOLOG) == {"hard_budget_cleared": 0,
                                                                   "hard_budget_locked_kept": 0}
    assert (led["role"] == L.ROLE_M0).sum() == 5


def _st(profile, klass=None):
    from peaky.assignment import assign as A   # noqa: F401 -- the stage under test
    return SimpleNamespace(led=_backstop_file(), profile=profile, cfg=_cfg(klass), resolving_power=None,
                           scoring=None, plaus_audit=[], log=lambda *a: None, reagent=None)


def test_the_element_evidence_stage_runs_the_backstop_on_a_hard_budget_only():
    from peaky.assignment import assign as A
    st = _st(CLEAN)
    out = A._stage_element_evidence(st)
    assert out["hard_budget_cleared"] == 2, out           # b, and d (not curated here)
    st = _st(AIR, "orbitrap")
    out = A._stage_element_evidence(st)
    assert "hard_budget_cleared" not in out, out
