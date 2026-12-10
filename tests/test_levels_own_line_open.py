"""The own-line opening: on a urea (uronium) or an EasyIC run, chlorine, which the context budgets at zero, opens for
ONE row on that ion's own measured 37Cl line, with no table and no batch-level gate (levels.split.own_line_open,
called by split_core when the HC0 opening gives none).

The rule (Orbitrap-class runs; level option ``own_line_open``, default on): the committed neutral is not a plausible
decomposition only because it carries chlorine over the budget of its space; the run is the urea reagent profile on
its uronium context or the EasyIC profile on its easyic context (a composed profile: one of its components on that
component's own context), which declares the 37Cl-gated organochlorine family (contexts.family_iso_gate); the count
is at most that family's ceiling, the chlorine is the neutral's own (the adduct brings none) and the ion's own 37Cl
line is matched in band (committed_matched / committed_matched_lines); the own lines do not contradict the reading.
Then the row's split is decided in its own opened space (Space.opened), exactly as an HC0 opening, and the row
anchors nothing. The search grid is unchanged: the context's max_Cl stays 0. No other element (S on its 34S line
included), reagent profile or context opens this way, whatever families a context declares; bromine opens only by
its own level-only route on the same runs (option br_own_line_open, tests/test_levels_br_own_line_open.py): the Br
tests here run with it off, the chlorine-only rule. Synthetic formulas on the uronium and EasyIC profiles; offline."""
import dataclasses
from types import SimpleNamespace

import pandas as pd
import pytest

from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import hc0 as HC0
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.chem import chemistry as C
from peaky.chem import contexts as X

UR = ["[M+H]+", "[M+(CH4N2O)H]+"]
CL1 = dict(neutral_formula="C8H9ClO2", adduct="[M+H]+", committed_matched="C,Cl",
           committed_matched_lines="13C|37Cl")
CL2 = dict(neutral_formula="C9H10Cl2O", adduct="[M+H]+", committed_matched="C,Cl",
           committed_matched_lines="13C|37Cl|13C+37Cl|2x37Cl")
CLOSED_WHY = "committed neutral not plausible (Cl1 over the uronium element budget (Cl<=0))"


class _Ctx:
    """The slice of a RunContext the decision reads, on the uronium profile; ``decompositions`` takes the row's
    opening as RunContext.decompositions does."""

    def __init__(self, context="uronium", tof=False, reagent="Ur", adducts=UR):
        self.space = SP.Space(reagent, context, [], ())
        self.decomp_adducts = list(adducts)
        self.engine_channels = list(adducts)
        self.labelled = False
        self.alien = frozenset()
        self.tof_axis = object() if tof else None

    def decompositions(self, counts, n, a, adducts=None, *, opened=None):
        sp = self.space if opened is None else self.space.opened(opened.els, opened.min_c,
                                                                 vk_sets=getattr(opened, "vk_sets", frozenset()))
        return SP.decompositions(sp, counts, n, a, self.decomp_adducts if adducts is None else adducts)


class _NoLists:
    def hits(self, neutral):
        return []

    def mode_flag(self, *a):
        return ""

    def context(self, hits):
        return ""

    def context_source(self, hits):
        return "registry: pass-0 registry (positive)"


ROW = dict(ion="", height=1e5, n_files_obs=3, iso_veto=False, label_veto=False, lowconf=False, below=False,
           ion_only=False, tied=False, committed_contradicted=False, committed_reasons="", no_comp_info=False,
           ion_only_reading=False, lead_fact=False, committed_matched="", committed_matched_lines="",
           committed_plausible=False, n_excl_iso=0, n_competitors=0)


def _prepared(rows, *, opts=None, ctx=None):
    ctx = ctx or _Ctx()
    P = pd.DataFrame([{**ROW, "mz": C.ion_mz(r["neutral_formula"], r["adduct"]), **r} for r in rows])
    cm = pd.DataFrame(columns=list(CP.COMP_COLUMNS))
    led = pd.DataFrame(dict(role="M0", neutral_formula=P["neutral_formula"], adduct=P["adduct"], method="grid",
                            height=1e5, mz=P["mz"]))
    S = DC.Prepared(name="t", P=P, comps=cm, pf={"f1": led}, ctx=ctx, lists=_NoLists(), ts=None, tol_ppm=1.0,
                    pol="positive", run_classes=DC.run_classes_of(ctx.engine_channels), below={},
                    alien=frozenset(), arm=False, skip_m0=frozenset(), gate=None, lead_by={})
    S.level_options = opts
    return S


def _level(S):
    res = DC.inpass(S, None)
    texts = DC.inpass_texts(S, res)
    rec = DC.records(S, res, texts, DC.relevel(S, res))
    rec["claim"] = rec["evidence_level"].map(SC.claim_class)
    return rec


def _one(row, **kw):
    return _level(_prepared([row], **kw)).iloc[0]


def _r(row):
    """A pair row as split_core reads it."""
    return SimpleNamespace(**{**ROW, "mz": C.ion_mz(row["neutral_formula"], row["adduct"]), "mz_trace": None, **row})


def _split_ns(row, *, tof=False, opts=None):
    S = SimpleNamespace(ctx=_Ctx(tof=tof), level_options=opts or {}, gate=None, alien=frozenset(), pol="positive")
    return SPL.split_core(S, _r(row), UR)


def _assert_closed(r):
    assert r.evidence_level == "4c" and not r.split_pinned and r.element_opened == ""
    assert r.split_how.startswith("committed neutral not plausible (")


# --------------------------------------------------------------------------- the grid is unchanged
def test_the_search_grid_keeps_chlorine_closed_on_the_urea_profile():
    """Only the split-level space test opens, per row: the context's Cl cap stays 0 and the run's space refuses the
    chlorinated neutral before any row opens it (the grid, the degeneracy count and step 1 are untouched)."""
    prof = X.get_context("uronium")
    assert (prof.max_Cl, prof.max_F, prof.max_Br) == (0, 0, 0)
    sp = SP.Space("Ur", "uronium", [], ())
    assert sp.space_reason(CL1["neutral_formula"]) == "Cl1 over the uronium element budget (Cl<=0)"
    assert X.family_iso_gate("organochlorine") == "Cl" and "organochlorine" in prof.pass3_families


def test_the_option_defaults_on():
    assert NM.LEVEL_OPTIONS_DEFAULT["own_line_open"] == "on"
    assert NM.options({"own_line_open": "off"})["own_line_open"] == "off"


# --------------------------------------------------------------------------- the row opens on its own line
def test_a_cl1_neutral_opens_on_its_own_37cl_line():
    r = _one(CL1)
    assert r.split_pinned and r.evidence_level == "4a"
    assert r.element_opened == "Cl1 via own line"
    assert r.split_how == "only decomposition [element opened by its own line: Cl1 (own 37Cl line in band)]"
    assert r.inpass_why == DC.OPENED_WHY                       # an opened row anchors nothing
    assert r.positive_fact.startswith("ion: own in-band isotope line(s) 13C|37Cl")


def test_the_opening_carries_the_ion_s_own_count():
    r = _one(CL2)
    assert r.split_pinned and r.element_opened == "Cl2 via own line"
    assert "element opened by its own line: Cl2 (own 37Cl line in band)" in r.split_how


def test_the_opened_space_is_the_row_s_alone():
    """Two rows: the opened one and a CHO row on the same run; the base space still refuses the Cl neutral after
    the opening (a fresh opened copy, the base memo untouched)."""
    S = _prepared([CL1, dict(neutral_formula="C8H10O2", adduct="[M+H]+", committed_matched="C",
                             committed_matched_lines="13C")])
    rec = _level(S).set_index("neutral_formula")
    assert rec.loc["C8H9ClO2", "element_opened"] == "Cl1 via own line"
    assert rec.loc["C8H10O2", "element_opened"] == ""
    assert S.ctx.space.space_reason("C8H9ClO2") == "Cl1 over the uronium element budget (Cl<=0)"


# --------------------------------------------------------------------------- no batch gate
def test_no_opening_waits_for_the_batch_level_g6(monkeypatch):
    """The run's HC0 table is refused (G6 not passed): the HC0 opening gives none, the own line still opens."""
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, "HC0 table refused (g6): nothing opens"))
    S = _prepared([CL1])
    S.hc0 = object()
    r = _level(S).iloc[0]
    assert r.split_pinned and r.element_opened == "Cl1 via own line"


def test_an_hc0_opening_is_kept_when_the_table_opens_the_row(monkeypatch):
    op = HC0.Opened(els=(("Cl", 1),), min_c=8, text="element opened by its own pattern: Cl1 (test table)",
                    set_text="Cl", route="Cl:SP2", via_text="Cl1 via SP2")
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (op, ""))
    S = _prepared([CL1])
    S.hc0 = object()
    r = _level(S).iloc[0]
    assert r.element_opened == "Cl1 via SP2" and "(test table)" in r.split_how


# --------------------------------------------------------------------------- nothing opens
def test_without_the_own_37cl_line_nothing_opens():
    r = _one(dict(CL1, committed_matched="C", committed_matched_lines="13C"))
    _assert_closed(r)
    assert r.split_how.startswith(CLOSED_WHY)


def test_a_combined_line_alone_is_not_the_own_37cl_line():
    r = _one(dict(CL1, committed_matched="C,Cl", committed_matched_lines="13C|13C+37Cl"))
    _assert_closed(r)


def test_the_option_off_restores_the_closed_budget():
    r = _one(CL1, opts={"own_line_open": "off"})
    _assert_closed(r)
    assert r.split_how.startswith(CLOSED_WHY)


def test_a_count_over_the_family_ceiling_stays_closed():
    """organochlorine enumerates Cl1-3: a Cl4 reading never opens on its own line."""
    r = _one(dict(neutral_formula="C10H8Cl4O2", adduct="[M+H]+", committed_matched="C,Cl",
                  committed_matched_lines="13C|37Cl|2x37Cl"))
    _assert_closed(r)


def test_fluorine_never_opens():
    """F has no minor isotope line: no own-line route, whatever the row claims."""
    r = _one(dict(neutral_formula="C8H9FO2", adduct="[M+H]+", committed_matched="C,F",
                  committed_matched_lines="13C|19F"))
    _assert_closed(r)
    assert r.split_how.startswith("committed neutral not plausible (F1 over the uronium element budget (F<=0))")


def test_every_over_budget_element_needs_its_own_route():
    """A Br + Cl neutral with br_own_line_open off: Cl has its own line, Br has no own-line route -- nothing opens
    (an opening of Cl alone would leave the neutral implausible)."""
    r = _one(dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                  committed_matched_lines="13C|37Cl|81Br"), opts={"br_own_line_open": "off"})
    _assert_closed(r)


def test_a_context_without_the_gated_family_opens_nothing():
    prof = X.get_context("uronium")
    plain = dataclasses.replace(prof, pass3_families=tuple(f for f in prof.pass3_families
                                                           if f not in ("organochlorine",)))
    r = _one(CL1, ctx=_Ctx(context=plain))
    _assert_closed(r)


def test_a_contradicted_reading_opens_nothing():
    r = _one(dict(CL1, committed_contradicted=True, committed_reasons="37Cl line 0.2x its prediction"))
    assert r.evidence_level == "5b" and r.element_opened == ""


def test_a_tof_run_opens_nothing():
    pinned, how, _plaus, _lab, gi = _split_ns(CL1, tof=True)
    assert not pinned and gi.get("opened") is None and how.startswith(CLOSED_WHY)


def test_the_orbitrap_split_core_opens_the_same_row():
    pinned, how, _plaus, _lab, gi = _split_ns(CL1)
    assert pinned and how == "only decomposition"
    op = gi["opened"]
    assert op.els == (("Cl", 1),) and op.min_c == 8 and op.via_text == "Cl1 via own line"
    assert op.ion_hal == () and op.vk_sets == frozenset()          # no HC0 set: rule 2 and the VK exemption idle


# ------------------------------------------------------------- only a batch-level HC0 refusal falls back
def _with_table(tmp_path, *, n_cl=2, g6="passed", line_at=None):
    """S with a synthetic HC0 table (tests/test_row_open.py's interface) for the CL2 row."""
    from tests.test_row_open import KEY, _line, _row, _table
    n, a = CL2["neutral_formula"], CL2["adduct"]
    mz = round(C.ion_mz(n, a), 5)
    T = HC0.load(None, KEY, table_dir=_table(tmp_path, [_line(mz if line_at is None else line_at, n_Cl=n_cl)],
                                              [_row(mz, n, a)], g6=g6))
    S = _prepared([CL2])
    S.hc0 = T
    return S


def test_hc0_a_table_refused_as_a_whole_lets_the_own_line_decide(tmp_path):
    r = _level(_with_table(tmp_path, g6="not run")).iloc[0]
    assert r.split_pinned and r.element_opened == "Cl2 via own line"


def test_hc0_a_row_level_count_mismatch_keeps_the_row_closed(tmp_path):
    """G6 passed, the row's own HC0 line reads Cl1 while the row commits Cl2: the HC0 refusal binds, the 37Cl line
    opens nothing (split open, 4c), and the record says why."""
    r = _level(_with_table(tmp_path, n_cl=1)).iloc[0]
    assert r.evidence_level == "4c" and not r.split_pinned and r.element_opened == ""
    assert r.split_how.startswith("committed neutral not plausible (Cl2 over the uronium element budget (Cl<=0))")
    assert r.split_how.endswith("[own line: the HC0 table refused this row (own pattern reads Cl1, row commits Cl2)]")


def test_hc0_no_hc0_line_at_the_ion_is_a_row_level_refusal(tmp_path):
    r = _level(_with_table(tmp_path, line_at=150.0)).iloc[0]
    assert not r.split_pinned and r.element_opened == ""
    assert "[own line: the HC0 table refused this row (no HC0 line at the ion)]" in r.split_how


ROW_LEVEL_TAGS = ["own pattern reads Cl1, row commits Cl2", "HC0 null hit for Cl", "own ion fails its HC0 test",
                  "HC0 partner position occupied", "HC0 row evidence inconsistent",
                  "HC0 line is an associated line (301.1): it opens nothing",
                  "HC0 line is a child or has a lighter sibling (M0 clause)", "HC0 gate fallback fails",
                  "two or more HC0 lines in the window: no opening", "HC0 line below 5 spectra at S/N >= 20",
                  "own-ion test absent (no HC0 row evidence)", "HC0 Cl count not pinned"]


@pytest.mark.parametrize("tag", ROW_LEVEL_TAGS)
def test_hc0_every_row_level_hc0_refusal_keeps_the_row_closed(monkeypatch, tag):
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, tag))
    S = _prepared([CL1])
    S.hc0 = object()
    r = _level(S).iloc[0]
    _assert_closed(r)
    assert r.split_how.endswith(f"[own line: the HC0 table refused this row ({tag})]")


@pytest.mark.parametrize("tag", ["HC0 table refused (g6): nothing opens", "HC0 table refused (untestable_as_pass "
                                 "false): nothing opens", "no HC0 record"])
def test_hc0_every_batch_level_refusal_falls_back(monkeypatch, tag):
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, tag))
    S = _prepared([CL1])
    S.hc0 = object()
    assert _level(S).iloc[0].element_opened == "Cl1 via own line"


def test_hc0_the_refusal_class():
    assert SPL.hc0_refusal_class("no HC0 record") == SPL.HC0_REFUSED_BATCH
    assert SPL.hc0_refusal_class("HC0 table refused (g6): nothing opens") == SPL.HC0_REFUSED_BATCH
    for t in ROW_LEVEL_TAGS + ["no HC0 line at the ion", ""]:
        assert SPL.hc0_refusal_class(t) == SPL.HC0_REFUSED_ROW, t


# --------------------------------------------------------------------------- row_open = off opens nothing at all
def test_row_open_off_opens_nothing_by_the_own_line_either():
    r = _one(CL1, opts={"row_open": "off"})
    _assert_closed(r)
    assert r.split_how.startswith(CLOSED_WHY) and "[own line:" not in r.split_how


# ------------------------------------------------------------- Cl >= 2 needs its 2x37Cl line where testable
def test_a_testable_2x37cl_line_out_of_band_keeps_a_cl2_row_closed():
    r = _one(dict(CL2, committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl|2x37Cl"))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Cl2: own 2x37Cl line testable but not in band]")


def test_an_untestable_2x37cl_line_does_not_hold_the_opening():
    r = _one(dict(CL2, committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl"))
    assert r.split_pinned and r.element_opened == "Cl2 via own line; Cl count not verified (2x37Cl not testable)"


def test_one_chlorine_needs_no_2x37cl_line():
    r = _one(dict(CL1, committed_tested_lines="13C|37Cl|2x37Cl"))
    assert r.element_opened == "Cl1 via own line"


def test_pass_b_writes_the_tested_lines():
    from peaky.assignment.levels import lines as LN
    assert CP.PASS_B_COLUMNS[-1] == "committed_tested_lines"
    recs = [dict(L=dict(label="37Cl"), n_test_x=3), dict(L=dict(label="2x37Cl"), n_test_x=1)]
    assert LN.tested_labels(recs, 2) == ["37Cl"]


# --------------------------------------------------------------------------- the reason a Cl row stays closed
def test_the_record_says_why_a_cl_row_stays_closed():
    r = _one(dict(CL1, committed_matched="C", committed_matched_lines="13C"))
    assert r.split_how.endswith("[own line: Cl: own 37Cl line not in band]")
    r = _one(dict(neutral_formula="C10H8Cl4O2", adduct="[M+H]+", committed_matched="C,Cl",
                  committed_matched_lines="13C|37Cl|2x37Cl"))
    assert r.split_how.endswith("[own line: Cl4 over the gated family's ceiling (Cl<=3)]")
    r = _one(dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
                  committed_matched_lines="13C|37Cl|81Br"), opts={"br_own_line_open": "off"})
    assert r.split_how.endswith("[own line: Br: no own-line route (chlorine only)]")


def test_a_fluorine_row_carries_no_own_line_note():
    r = _one(dict(neutral_formula="C8H9FO2", adduct="[M+H]+", committed_matched="C,F",
                  committed_matched_lines="13C|19F"))
    assert "[own line:" not in r.split_how


# ------------------------------------------ a count >= 2 opened without its double line says so
UNVERIFIED = "Cl count not verified (2x37Cl not testable)"


def test_an_untestable_2x37cl_line_is_written_into_the_opening_note():
    """A Cl2 reading opens on its single 37Cl line because the 2x37Cl line was not testable: the level is the same,
    the opening note (split_how) and element_opened say the count is not verified."""
    r = _one(dict(CL2, committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl"))
    assert r.split_pinned and r.evidence_level == "4a"
    assert r.element_opened == f"Cl2 via own line; {UNVERIFIED}"
    assert r.split_how == f"only decomposition [element opened by its own line: Cl2 (own 37Cl line in band); {UNVERIFIED}]"


def test_no_tested_lines_column_is_not_testable_either():
    r = _one(dict(CL2, committed_matched_lines="13C|37Cl"))
    assert r.split_pinned and r.element_opened == f"Cl2 via own line; {UNVERIFIED}"


def test_a_seen_2x37cl_line_and_a_single_chlorine_carry_no_caveat():
    for row in (CL2, dict(CL2, committed_tested_lines="13C|37Cl|2x37Cl"), dict(CL1, committed_tested_lines="13C|37Cl")):
        r = _one(row)
        assert r.split_pinned and UNVERIFIED not in r.split_how and UNVERIFIED not in r.element_opened, row
    assert SPL.own_line_unverified("Cl", 1, set(), set()) == ""
    assert SPL.own_line_unverified("Cl", 3, {"37Cl"}, {"37Cl"}) == UNVERIFIED
    assert SPL.own_line_unverified("S", 2, set(), {"34S"}) == ""                   # chlorine only


def test_the_caveat_does_not_change_the_level():
    a = _one(dict(CL2, committed_matched_lines="13C|37Cl"))
    b = _one(CL2)
    assert (a.evidence_level, a.split_pinned, a.claim) == (b.evidence_level, b.split_pinned, b.claim)


# --------------------------------------- the on | off options (own_line_open, series_name_hold, br_own_line_open)
@pytest.mark.parametrize("key", ["own_line_open", "series_name_hold", "br_own_line_open"])
@pytest.mark.parametrize("val,want", [("on", "on"), ("off", "off"), ("OFF", "off"), (" On ", "on")])
def test_the_on_off_options_accept_on_and_off_in_any_case(key, val, want):
    assert NM.options({key: val})[key] == want


@pytest.mark.parametrize("key", ["own_line_open", "series_name_hold", "br_own_line_open"])
@pytest.mark.parametrize("val", ["0", "false", "no", "of", "", "yes", "true"])
def test_any_other_value_is_refused(key, val):
    with pytest.raises(ValueError, match=rf"level option {key}=.* refused: it takes on or off"):
        NM.options({key: val})


@pytest.mark.parametrize("key", ["own_line_open", "series_name_hold", "br_own_line_open"])
def test_the_cli_refuses_a_bad_value_before_the_run(key):
    from peaky import cli
    with pytest.raises(SystemExit, match=rf"\[level-options\] level option {key}='false' refused"):
        cli._level_options_arg(SimpleNamespace(level_options=f"row_open=on,{key}=false"))
    assert cli._level_options_arg(SimpleNamespace(level_options=f"{key}=OFF")) == {key: "OFF"}


@pytest.mark.parametrize("key", ["own_line_open", "series_name_hold", "br_own_line_open"])
def test_a_refused_value_stops_the_levels(key):
    """The level record reads the options through levels.naming.options: a run handed a bad value stops."""
    with pytest.raises(ValueError, match=key):
        _level(_prepared([CL1], opts={key: "disabled"}))


# --------------------------------------------- the re-plausibility refusal and the TOF guard
IMPLAUSIBLE_CL = dict(neutral_formula="C3H3ClO6", adduct="[M+H]+", committed_matched="C,Cl",
                      committed_matched_lines="13C|37Cl")


def test_a_row_its_opened_space_still_refuses_gets_no_element_opened():
    """Cl1 is the budget refusal, but the opened space still refuses the neutral (O/C 2.0): nothing opens, the
    record says why, and no element_opened is written."""
    sp = SP.Space("Ur", "uronium", [], ())
    ok, why = sp.opened((("Cl", 1),), 3).plausible_neutral({"C": 3, "H": 3, "Cl": 1, "O": 6})
    assert not ok and why.startswith("context filter: O/C=")
    r = _one(IMPLAUSIBLE_CL)
    _assert_closed(r)
    assert r.split_how.endswith(f"[own line: still not plausible with Cl1 open: {why}]")
    pinned, _how, _plaus, _lab, gi = _split_ns(IMPLAUSIBLE_CL)
    assert not pinned and gi.get("opened") is None


def test_a_tof_run_carries_no_hc0_refusal_note(monkeypatch):
    """On a TOF run neither opening runs: the record must not say the HC0 table refused the row (row_open gives no
    refusal class there), even with a table that would refuse it on the row's own evidence."""
    monkeypatch.setattr(HC0, "open_row", lambda T, **kw: (None, "HC0 null hit for Cl"))
    for row in (CL1, dict(CL1, committed_matched="C", committed_matched_lines="13C")):
        S = _prepared([row], ctx=_Ctx(tof=True))
        S.hc0 = object()
        r = _level(S).iloc[0]
        _assert_closed(r)
        assert "the HC0 table refused this row" not in r.split_how and "[own line:" not in r.split_how
        pinned, how, _plaus, _lab, gi = _split_ns(row, tof=True)
        assert not pinned and "own_line_closed" not in gi and "[own line:" not in how


# --------------------------------------------------------------- the double line's label: the one levels.lines writes
# committed_matched_lines / committed_tested_lines (pass B) join the labels of the candidate lines (lines.cand_lines:
# '2x37Cl', '2x34S', by lines.tag_text), on the vote and on the stamped-series test alike (isoseries.line_facts judges
# the same ctx.lines); a per-file ledger's isotopologue label may spell the same line '37Cl2' (isotopes.parse_label_part
# reads both), but that spelling never reaches these columns
def _real_labels(n, a="[M+H]+", res=120000.0):
    from peaky.assignment.levels import lines as LN
    cnt = SP.ion_counts_of(n, a)
    mz = C.ion_mz(n, a)
    return LN.cand_lines(cnt, mz / res, 0.0, 0.98)


@pytest.mark.parametrize("n, el", [("C9H10Cl2O", "Cl"), ("C6H5Cl3O2", "Cl")])
@pytest.mark.parametrize("res", [120000.0, 60000.0])
def test_label_the_double_line_is_spelled_as_lines_writes_it(n, el, res):
    from peaky.assignment.levels import lines as LN
    L = _real_labels(n, res=res)
    testable = [x["label"] for x in L if x["testable"]]
    assert SPL.OWN_LINE_LABEL[el] in testable and SPL.OWN_LINE_LABEL2[el] in testable, testable
    assert f"{SPL.OWN_LINE_LABEL[el]}2" not in {x["label"] for x in L}          # no '37Cl2' line label
    # pass B's tested lines: the labels as written (lines.tested_labels), a TOF's view keeps the spelling
    recs = [dict(L=x, n_test_x=3) for x in L if x["testable"]]
    assert SPL.OWN_LINE_LABEL2[el] in LN.tested_labels(recs, 2)
    assert [x["label"] for x in LN.tof_lines(L)] == [x["label"] for x in L]


def test_label_a_cl2_row_with_the_real_line_labels():
    """CL2 with its committed lines as levels.lines writes them: the double line testable and missing keeps the row
    closed; in band, it opens (count verified)."""
    labs = [x["label"] for x in _real_labels(CL2["neutral_formula"]) if x["testable"]]
    assert "2x37Cl" in labs
    tested = "|".join(labs)
    r = _one(dict(CL2, committed_matched_lines="13C|37Cl|13C+37Cl", committed_tested_lines=tested))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Cl2: own 2x37Cl line testable but not in band]")
    r = _one(dict(CL2, committed_matched_lines="|".join(x for x in labs if "18O" not in x),
                  committed_tested_lines=tested))
    assert r.split_pinned and r.element_opened == "Cl2 via own line"


# --------------------------------------------------------------- the scope: urea (uronium) runs, chlorine only
# The opening is held to one scope whatever families a context declares: the urea reagent profile on its uronium
# context, chlorine on its own 37Cl line. A row outside it is not considered: no opening and no note, its split text
# the one without the rule.
SULFUR2 = dict(neutral_formula="C6H10O4S2", committed_matched="C,S", committed_matched_lines="13C|34S|2x34S",
          committed_tested_lines="13C|34S|2x34S")


def _with_family(label, fam):
    prof = X.get_context(label)
    return dataclasses.replace(prof, pass3_families=tuple(prof.pass3_families) + (fam,))


def _nitrate_one(row, context):
    from tests import test_levels_decide as TD
    S = TD._prepared([row])
    S.ctx.space = SP.Space("NO3", context, [], ())
    return TD._level(S).iloc[0]


def test_scope_the_shipped_spaces():
    assert SPL.OWN_LINE_SCOPE == {"Ur": "uronium", "EasyIC": "easyic"}
    for sp in (SP.Space("Ur", "uronium", [], ()), SP.Space("EasyIC", "easyic", [], ())):
        assert SPL.own_line_in_scope(sp) and SPL.own_line_elements(sp) == {"Cl": 3}, sp.prof.name
    for sp in (SP.Space("Ur", "easyic", [], ()), SP.Space("EasyIC", "uronium", [], ()),
               SP.Space("NH4_14N", "uronium", [], ()), SP.Space("NO3", "ambient-air", [], ()),
               SP.Space("NO3_15N", X.get_context("ambient-air"), [], ()), SP.Space("Br", "ambient-air", [], ()),
               SP.Space("I", "ambient-air", [], ()),
               SP.Space("NO3", _with_family("ambient-air", "organosulfur_34s"), [], ()),
               SP.Space("NO3", _with_family("ambient-air", "organochlorine"), [], ())):
        assert not SPL.own_line_in_scope(sp), (sp.prof.name, sp.ctx.label)
        assert SPL.own_line_elements(sp) == {}, (sp.prof.name, sp.ctx.label)
    assert set(SPL.OWN_LINE_LABEL) == set(SPL.OWN_LINE_LABEL2) == {"Cl"}


def test_scope_composed_profiles_follow_their_components_and_the_run_s_context():
    """A composed profile is in scope when one of its components is a scope profile on that component's own context:
    urea + NH4 (either order) on their shared uronium context is in, as the urea profile alone; EasyIC + urea composes
    to the mixed context (two contexts: ambient-air) and is out; given either component's own context it is in."""
    from peaky.chem import profiles as PR
    for name in ("Ur+NH4_14N", "NH4_14N+Ur"):
        assert PR.resolve(name).context == "uronium"
        assert SPL.own_line_elements(SP.Space(name, "uronium", [], ())) == {"Cl": 3}, name
    for name in ("EasyIC+Ur", "Ur+EasyIC"):
        assert PR.resolve(name).context == "ambient-air"
        assert not SPL.own_line_in_scope(SP.Space(name, PR.resolve(name).context, [], ()))
        for ctx in ("uronium", "easyic"):
            assert SPL.own_line_in_scope(SP.Space(name, ctx, [], ())), (name, ctx)
    assert not SPL.own_line_in_scope(SP.Space("EasyIC+NH4_14N", "uronium", [], ()))


def test_scope_an_ammonium_component_follows_the_run_s_context_and_ammonium_alone_stays_out():
    """The scope follows the run's context: an ammonium component composed with the urea profile on a urea
    (uronium) run, or with the EasyIC profile on an EasyIC run, is in scope (the opening still needs the ion's own
    37Cl line); an ammonium profile alone (14N or 15N) is out on any context."""
    for name, ctx in (("NH4_15N+Ur", "uronium"), ("Ur+NH4_15N", "uronium"), ("NH4_14N+Ur", "uronium"),
                      ("EasyIC+NH4_14N", "easyic"), ("NH4_14N+EasyIC", "easyic")):
        sp = SP.Space(name, ctx, [], ())
        assert SPL.own_line_in_scope(sp) and SPL.own_line_elements(sp) == {"Cl": 3}, (name, ctx)
    for name, ctx in (("NH4_14N", "uronium"), ("NH4_14N", "easyic"), ("NH4_15N", "ammonium-15n"),
                      ("NH4_15N", "uronium"), ("EasyIC+NH4_14N", "uronium"), ("NH4_15N+Ur", "ammonium-15n")):
        sp = SP.Space(name, ctx, [], ())
        assert not SPL.own_line_in_scope(sp) and SPL.own_line_elements(sp) == {}, (name, ctx)


def test_scope_a_negative_context_declaring_a_34s_family_opens_nothing_and_writes_no_note():
    """A nitrate context that declares the 34S-gated sulfur family (as another context may): an S2 neutral over the
    context's S budget with its own 34S and 2x34S lines in band neither opens nor gets a note -- the record is the
    one the plain context gives."""
    row = dict(SULFUR2, adduct="[M-H]-")
    plain = _nitrate_one(row, "ambient-air")
    gated = _nitrate_one(row, _with_family("ambient-air", "organosulfur_34s"))
    assert plain.split_how.startswith("committed neutral not plausible (S2 over the ")
    assert gated.element_opened == "" and not gated.split_pinned and "[own line" not in gated.split_how
    for c in ("evidence_level", "split_pinned", "split_how", "element_opened", "evidence", "would_lift", "tags"):
        assert str(getattr(gated, c)) == str(getattr(plain, c)), c


def test_scope_a_negative_context_declaring_the_37cl_family_opens_nothing_either():
    """A nitrate context with chlorine over its budget (Cl3 > Cl<=2) and the 37Cl-gated family declared: no opening,
    no note."""
    row = dict(neutral_formula="C6H5Cl3O2", adduct="[M-H]-", committed_matched="C,Cl",
               committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl")
    plain = _nitrate_one(row, "ambient-air")
    gated = _nitrate_one(row, _with_family("ambient-air", "organochlorine"))
    assert gated.element_opened == "" and "[own line" not in gated.split_how
    assert gated.split_how == plain.split_how and gated.evidence_level == plain.evidence_level


def test_scope_the_urea_profile_on_another_profile_s_context_opens_no_chlorine():
    """The urea profile on the easyic context (Cl budgeted at zero, the 37Cl-gated family declared, but not the urea
    profile's own context), a Cl1 row with its own 37Cl line in band: no opening, no note."""
    r = _one(CL1, ctx=_Ctx(context="easyic"))
    _assert_closed(r)
    assert r.split_how.startswith("committed neutral not plausible (Cl1 over the easyic element budget (Cl<=0))")
    assert "[own line" not in r.split_how


def test_scope_a_urea_sulfur_row_on_its_34s_line_opens_nothing():
    """The uronium context with its S budget below an S2 neutral (the 34S-gated family declared, ceiling S<=2): the
    S2 row with its own 34S / 2x34S lines in band neither opens nor gets a note."""
    prof = dataclasses.replace(X.get_context("uronium"), max_S=1)
    assert X.family_iso_gate("organosulfur_34s") == "S" and "organosulfur_34s" in prof.pass3_families
    r = _one(dict(SULFUR2, adduct="[M+H]+"), ctx=_Ctx(context=prof))
    _assert_closed(r)
    assert r.split_how.startswith("committed neutral not plausible (S2 over the ") and "[own line" not in r.split_how


def test_a_urea_chlorine_row_whose_sulfur_is_over_budget_too_names_the_routes():
    """A urea Cl1 S2 row (the uronium context with its S budget at 1, its 34S-gated family declared): chlorine is the
    reason the row is considered, sulfur has no own-line route; the note names the scope, not the context."""
    prof = dataclasses.replace(X.get_context("uronium"), max_S=1)
    r = _one(dict(neutral_formula="C8H9ClO2S2", adduct="[M+H]+", committed_matched="C,Cl,S",
                  committed_matched_lines="13C|37Cl|34S|2x34S"), ctx=_Ctx(context=prof))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: S: no own-line route (chlorine and bromine only)]")


def test_scope_urea_chlorine_rows_still_open():
    for row, opened in ((CL1, "Cl1 via own line"), (CL2, "Cl2 via own line")):
        r = _one(row)
        assert r.split_pinned and r.element_opened == opened


# --------------------------------------------------------------- notes: a shared own line, a count read to two
CL1_UREA = dict(CL1, adduct="[M+(CH4N2O)H]+")                       # C8H9ClO2 + urea: the ion of ...
CL1_AS_H = dict(CL1, neutral_formula="C9H13ClN2O3")                 # ... this [M+H]+ reading too
SHARED = "[own line shared: the same 37Cl line opens 2 rows (readings of one ion)]"


def test_one_37cl_line_that_opens_two_readings_of_one_ion_says_so_on_both():
    assert SP.ion_counts_of(CL1_UREA["neutral_formula"], CL1_UREA["adduct"]) == \
        SP.ion_counts_of(CL1_AS_H["neutral_formula"], CL1_AS_H["adduct"])
    rec = _level(_prepared([CL1_UREA, CL1_AS_H]))
    for r in rec.itertuples():
        assert r.element_opened == "Cl1 via own line", r
        assert r.split_how.endswith(SHARED), r.split_how
    alone = _one(CL1_UREA)
    assert alone.element_opened == "Cl1 via own line" and "own line shared" not in alone.split_how


def test_rows_of_two_ions_share_no_line():
    rec = _level(_prepared([CL1, dict(CL1, neutral_formula="C9H11ClO2")]))
    assert not any("own line shared" in h for h in rec["split_how"])


def test_the_shared_note_reads_only_own_line_openings():
    """An HC0 opening of the same ion is not the own line's: no shared note."""
    op = HC0.Opened(els=(("Cl", 1),), min_c=8, text="element opened by its own pattern: Cl1 (test table)",
                    set_text="Cl", route="Cl:SP2", via_text="Cl1 via SP2")
    own = HC0.Opened(els=(("Cl", 1),), min_c=8, text="t", set_text="Cl", route="Cl:own line", via_text="v")
    sp = [dict(how="a", gi=dict(opened=op)), dict(how="b", gi=dict(opened=own))]
    SPL.own_line_shared([("ion",), ("ion",)], sp)
    assert [x["how"] for x in sp] == ["a", "b"]
    sp = [dict(how="a", gi=dict(opened=own)), dict(how="b", gi=dict(opened=own)), dict(how="c", gi={})]
    SPL.own_line_shared([("ion",), ("ion",), ("ion",)], sp)
    assert [x["how"] for x in sp] == ["a " + SHARED, "b " + SHARED, "c"]


CL3 = dict(neutral_formula="C6H5Cl3O2", adduct="[M+H]+", committed_matched="C,Cl",
           committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl")
READ_TO_2 = "Cl3 count verified to Cl2 only (2x37Cl seen, 3x37Cl not testable)"


def test_a_cl3_opened_on_a_seen_2x37cl_line_says_the_count_is_read_to_two():
    r = _one(CL3)
    assert r.split_pinned and r.element_opened == f"Cl3 via own line; {READ_TO_2}"
    assert r.split_how.endswith(f"(own 37Cl line in band); {READ_TO_2}]")
    seen3 = _one(dict(CL3, committed_matched_lines="13C|37Cl|2x37Cl|3x37Cl"))
    assert seen3.element_opened == "Cl3 via own line" and seen3.evidence_level == r.evidence_level
    assert SPL.own_line_unverified("Cl", 3, {"2x37Cl"}, {"37Cl", "2x37Cl"}) == READ_TO_2
    assert SPL.own_line_unverified("Cl", 2, {"2x37Cl"}, {"37Cl", "2x37Cl"}) == ""


# --------------------------------------------------------------- --level-options: unknown keys are refused
@pytest.mark.parametrize("text, why", [("own_line_opn=off", "unknown option(s) 'own_line_opn'"),
                                       ("row_open=on,bogus=1", "unknown option(s) 'bogus'"),
                                       ("own_line_open", "'own_line_open' is not k=v"),
                                       (" =off", "unknown option(s) ''")])
def test_the_cli_refuses_an_unknown_level_option(text, why):
    from peaky import cli
    with pytest.raises(SystemExit, match=r"\[level-options\] " + __import__("re").escape(why)):
        cli._level_options_arg(SimpleNamespace(level_options=text))


def test_the_cli_takes_every_known_level_option():
    from peaky import cli
    text = ",".join(f"{k}={v}" for k, v in NM.LEVEL_OPTIONS_DEFAULT.items())
    assert cli._level_options_arg(SimpleNamespace(level_options=text)) == dict(NM.LEVEL_OPTIONS_DEFAULT)
    assert cli._level_options_arg(SimpleNamespace(level_options=None)) == {}
    assert cli._level_options_arg(SimpleNamespace(level_options="")) == {}


# --------------------------------------------------------------------------- the EasyIC profile: chlorine only
EASYIC = ["[M]+.", "[M-H]+", "[M-CH3]+", "[M+H]+"]


def _easy(context="easyic", **kw):
    return _Ctx(context=context, reagent="EasyIC", adducts=EASYIC, **kw)


def _easy_s1():
    """The easyic context with its S budget at 1 (its 34S-gated family declared, ceiling S<=2)."""
    return dataclasses.replace(X.get_context("easyic"), max_S=1)


BR1 = dict(neutral_formula="C8H9BrO2", adduct="[M+H]+", committed_matched="C,Br", committed_matched_lines="13C|81Br")
CL1BR1 = dict(neutral_formula="C8H8BrClO2", adduct="[M+H]+", committed_matched="C,Br,Cl",
              committed_matched_lines="13C|37Cl|81Br")
CL1S2 = dict(neutral_formula="C8H9ClO2S2", adduct="[M+H]+", committed_matched="C,Cl,S",
             committed_matched_lines="13C|37Cl|34S|2x34S")


def test_easyic_the_context_budgets_chlorine_at_zero_and_declares_the_37cl_family():
    prof = X.get_context("easyic")
    assert (prof.max_Cl, prof.max_Br) == (0, 0) and "organochlorine" in prof.pass3_families
    assert SP.Space("EasyIC", "easyic", [], ()).space_reason(CL1["neutral_formula"]) == \
        "Cl1 over the easyic element budget (Cl<=0)"


@pytest.mark.parametrize("row, opened", [(CL1, "Cl1 via own line"), (CL2, "Cl2 via own line")])
def test_easyic_a_cl_row_opens_on_its_own_37cl_line(row, opened):
    """As on the urea profile: the row's split is decided in its own opened space and the opening is recorded in
    element_opened and in split_how. On EasyIC's channels the opened space reads the ion several ways (the committed
    [M+H]+ reading among them: [M]+., [M-H]+ and [M-CH3]+ of other chlorinated neutrals), so the split stays open
    (4c) -- the opening only lets the committed reading be judged."""
    r = _one(row, ctx=_easy())
    assert r.element_opened == opened
    k = opened[2]
    assert r.split_how.endswith(f" [element opened by its own line: Cl{k} (own 37Cl line in band)]")
    assert not r.split_how.startswith("committed neutral not plausible (")
    assert f"{row['neutral_formula']} [M+H]+" in r.split_how.split(" [element opened", 1)[0]
    assert not r.split_pinned and r.evidence_level == "4c"
    shut = _one(row, ctx=_easy(), opts={"own_line_open": "off"})
    assert shut.element_opened == "" and shut.split_how.startswith("committed neutral not plausible (Cl")


def test_easyic_opens_as_the_urea_profile_on_the_same_row():
    """The opening (element_opened, the split note) is the urea profile's on the same [M+H]+ row."""
    for row in (CL1, CL2, CL3):
        e, u = _one(row, ctx=_easy()), _one(row)
        assert e.element_opened == u.element_opened != ""
        assert e.split_how.split(" [element opened", 1)[1] == u.split_how.split(" [element opened", 1)[1]


def test_easyic_a_sulfur_row_on_its_34s_line_stays_closed():
    """S2 over the S budget with its own 34S / 2x34S lines in band: no opening and, as on the urea profile, no note
    (sulfur alone is not considered)."""
    r = _one(dict(SULFUR2, adduct="[M+H]+"), ctx=_easy(context=_easy_s1()))
    _assert_closed(r)
    assert r.split_how.startswith("committed neutral not plausible (S2 over the ") and "[own line" not in r.split_how


def test_easyic_a_chlorine_row_whose_sulfur_is_over_budget_too_stays_closed_with_the_close_note():
    r = _one(CL1S2, ctx=_easy(context=_easy_s1()))
    _assert_closed(r)
    assert r.split_how.endswith("[own line: S: no own-line route (chlorine and bromine only)]")


def test_easyic_a_bromine_row_stays_closed():
    """With br_own_line_open off bromine has no own-line route (chlorine only): a Br1 row with its 81Br line in band
    stays closed with no note (bromine alone is not considered); a Cl + Br row stays closed with the close note. With
    the option on (its default) bromine is considered on its merged lines: rows with no merged-line record stay closed
    and say so."""
    off = {"br_own_line_open": "off"}
    r = _one(BR1, ctx=_easy(), opts=off)
    _assert_closed(r)
    assert r.split_how.startswith("committed neutral not plausible (Br1 over the easyic element budget (Br<=0))")
    assert "[own line" not in r.split_how
    m = _one(CL1BR1, ctx=_easy(), opts=off)
    _assert_closed(m)
    assert m.split_how.endswith("[own line: Br: no own-line route (chlorine only)]")
    r = _one(BR1, ctx=_easy())
    _assert_closed(r)
    assert r.split_how.endswith("[own line: Br1: own M+2 line not in band (no line record)]")
    m = _one(CL1BR1, ctx=_easy())
    _assert_closed(m)
    assert m.split_how.endswith("[own line: Br1Cl1: own M+2 line not in band (no line record)]")


def test_easyic_a_tof_run_opens_nothing():
    S = SimpleNamespace(ctx=_easy(tof=True), level_options={}, gate=None, alien=frozenset(), pol="positive")
    pinned, how, _plaus, _lab, gi = SPL.split_core(S, _r(CL1), EASYIC)
    assert not pinned and gi.get("opened") is None and "own line" not in how


EASY_ROWS = [CL1, CL2, CL3, dict(CL1, neutral_formula="C9H11ClO2", committed_matched="C",
                                 committed_matched_lines="13C"), BR1, CL1BR1,
             dict(neutral_formula="C8H10O2", adduct="[M+H]+", committed_matched="C", committed_matched_lines="13C")]


@pytest.mark.parametrize("context", ["easyic", "s1"])
def test_easyic_option_off_is_the_record_without_the_opening(monkeypatch, context):
    """own_line_open = off on an EasyIC run: every column of every row equals the record the run gives when the
    EasyIC profile is out of the scope (the urea profile alone), and no row carries an own-line text."""
    ctx = (lambda: _easy(context=_easy_s1())) if context == "s1" else _easy
    rows = EASY_ROWS + ([CL1S2, dict(SULFUR2, adduct="[M+H]+")] if context == "s1" else [])
    off = _as_text(_level(_prepared(rows, ctx=ctx(), opts={"own_line_open": "off"})))
    on = _level(_prepared(rows, ctx=ctx()))
    assert (on["element_opened"] != "").any()                        # the option matters on these rows
    monkeypatch.setattr(SPL, "OWN_LINE_SCOPE", {"Ur": "uronium"})
    out = _as_text(_level(_prepared(rows, ctx=ctx())))
    assert list(off.columns) == list(out.columns)
    for c in off.columns:
        assert off[c].tolist() == out[c].tolist(), c
    assert not off["split_how"].str.contains("own line").any() and (off["element_opened"] == "").all()


def _as_text(rec: pd.DataFrame) -> pd.DataFrame:
    import io
    buf = io.StringIO()
    rec.to_csv(buf, index=False)
    return pd.read_csv(io.StringIO(buf.getvalue()), keep_default_na=False, dtype=str)


def test_a_nitrate_chlorine_row_stays_closed_whatever_the_option():
    """The nitrate context with the 37Cl-gated family declared and chlorine over its budget: closed, no note, the
    option on or off."""
    from tests import test_levels_decide as TD
    row = dict(neutral_formula="C6H5Cl3O2", adduct="[M-H]-", committed_matched="C,Cl",
               committed_matched_lines="13C|37Cl|2x37Cl", committed_tested_lines="13C|37Cl|2x37Cl")
    got = []
    for opts in (None, {"own_line_open": "off"}):
        S = TD._prepared([row])
        S.ctx.space = SP.Space("NO3", _with_family("ambient-air", "organochlorine"), [], ())
        S.level_options = opts
        r = TD._level(S).iloc[0]
        assert r.element_opened == "" and "[own line" not in r.split_how
        assert r.split_how.startswith("committed neutral not plausible (Cl3 over the ")
        got.append((r.evidence_level, r.split_how, r.would_lift))
    assert got[0] == got[1]


# --------------------------------------------------------------- one count rule for every chlorine count
COUNT_ROWS = {   # k: (neutral, the count lines up to k)
    1: ("C8H9ClO2", ["37Cl"]),
    2: ("C9H10Cl2O", ["37Cl", "2x37Cl"]),
    3: ("C6H5Cl3O2", ["37Cl", "2x37Cl", "3x37Cl"]),
}


@pytest.mark.parametrize("k", [1, 2, 3])
def test_count_every_own_line_testable_and_absent_closes_whatever_the_count(k):
    """THE count rule: any of the row's own count lines (37Cl, 2x37Cl, 3x37Cl ... up to its count) that was testable
    and is not in band keeps the row closed, with that line in the close note -- Cl1, Cl2 and Cl3 alike."""
    n, labs = COUNT_ROWS[k]
    for gone in labs:
        seen = [x for x in labs if x != gone]
        r = _one(dict(neutral_formula=n, adduct="[M+H]+", committed_matched="C,Cl" if "37Cl" in seen else "C",
                      committed_matched_lines="|".join(["13C"] + seen),
                      committed_tested_lines="|".join(["13C"] + labs)))
        _assert_closed(r)
        want = "Cl: own 37Cl line not in band" if gone == "37Cl" else f"Cl{k}: own {gone} line testable but not in band"
        assert r.split_how.endswith(f"[own line: {want}]"), (k, gone, r.split_how)
    full = _one(dict(neutral_formula=n, adduct="[M+H]+", committed_matched="C,Cl",
                     committed_matched_lines="|".join(["13C"] + labs), committed_tested_lines="|".join(["13C"] + labs)))
    assert full.split_pinned and full.element_opened == f"Cl{k} via own line"


def test_count_a_cl3_with_its_3x37cl_line_testable_and_absent_stays_closed_like_a_cl2():
    """Cl3 with 3x37Cl testable and absent closes as Cl2 with 2x37Cl testable and absent does (it used to open at
    4a with 'count verified to Cl2 only')."""
    cl3 = _one(dict(CL3, committed_tested_lines="13C|37Cl|2x37Cl|3x37Cl"))
    cl2 = _one(dict(CL2, committed_matched_lines="13C|37Cl", committed_tested_lines="13C|37Cl|2x37Cl"))
    for r in (cl3, cl2):
        _assert_closed(r)
    assert cl3.split_how.endswith("[own line: Cl3: own 3x37Cl line testable but not in band]")
    assert SPL.own_line_count_closed("Cl", 3, {"2x37Cl", "3x37Cl"}, {"37Cl", "2x37Cl"}) == \
        "Cl3: own 3x37Cl line testable but not in band"
    assert SPL.own_line_count_closed("Cl", 3, {"2x37Cl"}, {"37Cl", "2x37Cl"}) == ""
    assert SPL.own_line_count_closed("Cl", 1, {"2x37Cl"}, {"37Cl"}) == ""


def test_count_an_untestable_count_line_notes_how_far_the_count_is_read():
    assert SPL.own_line_unverified("Cl", 2, {"37Cl"}, {"37Cl"}) == UNVERIFIED
    assert SPL.own_line_unverified("Cl", 3, {"37Cl"}, {"37Cl"}) == UNVERIFIED
    assert SPL.own_line_unverified("Cl", 3, {"37Cl", "2x37Cl"}, {"37Cl", "2x37Cl"}) == READ_TO_2
    assert SPL.own_line_unverified("Cl", 3, set(), {"37Cl", "2x37Cl", "3x37Cl"}) == ""
    assert [SPL.own_line_count_label("Cl", j) for j in (1, 2, 3)] == ["37Cl", "2x37Cl", "3x37Cl"]


# ------------------------------------------------- the anchor-shift guard: a pair committed on a non-mono line
SHIFT_NOTE = "committed peak is not the mono line (+2.00 Da from it; its own lines are read off the shifted anchor)"


@pytest.mark.parametrize("row", [CL1, CL2, CL3], ids=["Cl1", "Cl2", "Cl3"])
def test_anchor_a_pair_committed_on_its_plus_2_line_stays_closed_with_the_reason(row):
    """A pair committed on a peak 0.3 Da or more from its mono ion (its +2 line) has its own lines labelled off that
    peak: no own line opens it, whatever its labels say; the close note gives that reason (split.anchor_shift_closed,
    the guard every own-line route shares)."""
    mz = C.ion_mz(row["neutral_formula"], row["adduct"]) + 1.997
    r = _one(dict(row, mz=mz))
    _assert_closed(r)
    assert r.split_how.endswith(f"[own line: {SPL.ANCHOR_SHIFT_CLOSED} (+2.00 Da from it; its own lines are read "
                                "off the shifted anchor)]")
    on_mono = _one(row)
    assert on_mono.split_pinned and on_mono.element_opened.startswith("Cl")


def test_anchor_the_shared_guard():
    n, a = "C9H10Cl2O", "[M+H]+"
    m0 = C.ion_mz(n, a)
    assert SPL.anchor_shift_closed(m0, n, a) == ""
    assert SPL.anchor_shift_closed(m0 + 0.29, n, a) == ""
    assert SPL.anchor_shift_closed(m0 + 2.0, n, a) == SHIFT_NOTE
    assert SPL.anchor_shift_closed(m0 - 1.0, n, a).startswith(f"{SPL.ANCHOR_SHIFT_CLOSED} (-1.00 Da")
    assert SPL.anchor_shift_closed(float("nan"), n, a) == "" and SPL.anchor_shift_closed(None, n, a) == ""
    assert SPL.anchor_shift_closed(m0 + 2.0, n, "[M+X]+") == ""          # no ion m/z: nothing to judge


def test_anchor_the_guard_follows_the_option_and_the_scope():
    """The guard is part of the own-line route: with the option off, or out of scope, the row is as before (no note)."""
    row = dict(CL1, mz=C.ion_mz(CL1["neutral_formula"], "[M+H]+") + 2.0)
    off = _one(row, opts={"own_line_open": "off"})
    assert "[own line:" not in off.split_how
    nit = _one(row, ctx=_Ctx(context="easyic"))
    assert "[own line:" not in nit.split_how
