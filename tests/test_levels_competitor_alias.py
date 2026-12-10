"""The alias rule of step 1: a competitor is an ION.

One ion formula met as two readings -- a nitrate cluster X [M+NO3]- and the covalent X+HNO3 [M-H]- -- is one
competitor, named by the reading that sorts first (competitors.alt_order). The tests that read the ion alone (its
lines, its carbon) hold for every reading; the label twin (k) reads the adduct as well and can rule out the cluster
reading while saying nothing about the covalent one. The ion is excluded only when EVERY reading is excluded
(competitors.alias_rule), so which spelling names it no longer decides whether it is excluded. The rule can only
keep a competitor, never drop one. The competitor row records each reading's outcome (alias_readings) and, where the
named reading is excluded and another stands, which reading keeps the ion (why). scripts/level_ledger.py restates the
rule from alias_readings (level_ledger.alias_status). Synthetic, offline; the label twin is stubbed (the labelled
run's twin probe is tested in its own files)."""
import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import space as SP
from tests.test_levels_orbi_carry import MU, MU2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import level_ledger as LL  # noqa: E402

from tests.test_levels_competitor_scores import MU3  # noqa: E402 -- a third file's window centre
TWIN_NOTE = "15N twin (+0.997, >= q_lo x) absent or too low in 3/3 files"
# the pinned fixture's two 5b rows (C14H2F17NO, C7H4F13N3O6 [M+NO3]-) each keep one such ion: its covalent
# spelling sorts first ('2' < 'F')
FIX_A = ("C22H2F12N2O4", "C22HF12NO")       # (covalent [M-H]-, cluster [M+NO3]-)
FIX_B = ("C21H2F10N2O4", "C21HF10NO")
# the other order: the cluster spelling sorts first ('H16' < 'H17')
CLU_FIRST = ("C10H17NO6", "C10H16O3")


def _twin_on_clusters(ctx, pair, cand, nmin):
    """The label twin as a labelled run with the twin absent reads it: every [M+NO3]- reading is ruled out."""
    return TWIN_NOTE if cand.get("adduct") == "[M+NO3]-" else ""


def _ion_only_tests_silent(monkeypatch):
    """The fixture-like ions are C21 / C22 on the synthetic C9 peak: their 13C line could never fit it. As on the
    fixture rows (where the ion-only tests leave the ion), (a) and (c) say nothing here, so only the twin decides."""
    monkeypatch.setattr(LN, "contradiction_a", lambda recs, nmin: [])
    monkeypatch.setattr(LN, "carbon_test", lambda ctx, key, counts: (None, ""))


def _setup(monkeypatch, pair_):
    monkeypatch.setattr(LN, "twin_test", _twin_on_clusters)
    if pair_ in (FIX_A, FIX_B):
        _ion_only_tests_silent(monkeypatch)


def _case(cov, clu):
    """The ion read as the covalent cluster partner in f1 and as the cluster in f2 (both in window)."""
    assert SP.ion_counts_of(cov, "[M-H]-") == SP.ion_counts_of(clu, "[M+NO3]-")
    return {"f1": [(dict(formula=cov, adduct="[M-H]-", ppm=MU, ion_score=0.8), False)],
            "f2": [(dict(formula=clu, adduct="[M+NO3]-", ppm=MU2, ion_score=0.9), False)]}


def _run(alts_by_file, order, committed=None):
    """Pass A + B over three files met in ``order``: (the competitor rows, the pass-B row). ``committed``: the
    committed neutral ([M-H]-; default ABOVE[0])."""
    from tests.test_levels_orbi_carry import ABOVE, _ctx, _pair
    ctx = _ctx(mus=(("f1", MU), ("f2", MU2), ("f3", MU3)))
    alts = [(dict(a), t, f) for f in order for a, t in alts_by_file.get(f, [])]
    committed = committed or ABOVE[0]
    pr = _pair(ctx, committed, alts)
    pairs = {pr["key"]: pr}
    q1 = CP._q1_serial(ctx, pairs, 1)
    facts = pd.DataFrame([dict(neutral_formula=committed, adduct="[M-H]-", ion_only=False, lead=False)])
    rows, comps = CP.pass_b(ctx, facts, pairs, q1)
    return comps, rows.iloc[0]


def _the(comps, *names):
    m = comps["competitor"].isin([f"{names[0]} [M-H]-", f"{names[1]} [M+NO3]-"])
    assert int(m.sum()) == 1, comps[["competitor", "status"]]
    return comps[m].iloc[0]


def test_the_column_is_appended():
    assert CP.COMP_COLUMNS[-1] == "alias_readings"


@pytest.mark.parametrize("pair_", [FIX_A, FIX_B, CLU_FIRST], ids=["fixture_a", "fixture_b", "cluster_first"])
def test_an_ion_stays_while_one_reading_stands_in_every_file_order(monkeypatch, pair_):
    """The label twin rules out the cluster reading only: the ion stays, whichever spelling names it and in every
    order of the files; the row lists both readings and names the one that keeps it."""
    _setup(monkeypatch, pair_)
    cov, clu = pair_
    named = min(f"{cov} [M-H]-", f"{clu} [M+NO3]-", key=lambda s: (s.split(" ")[0], s.split(" ")[1]))
    got = set()
    for order in itertools.permutations(("f1", "f2", "f3")):
        comps, row = _run(_case(cov, clu), order)
        r = _the(comps, cov, clu)
        got.add((r.competitor, r.status, r.alias_readings, r.why, row["n_excl_iso"], row["n_left"],
                 row["competitors_left"]))
    assert len(got) == 1, got
    name, status, alias, why, n_excl, n_left, left = got.pop()
    assert name == named and status == "left" and name in left.split("; ")
    want = {f"{clu} [M+NO3]-: excluded (label twin)", f"{cov} [M-H]-: stands"}
    assert set(alias.split(" | ")) == want and alias.split(" | ")[0].startswith(named + ": ")
    if named.endswith("[M+NO3]-"):          # the named reading is the excluded one: the row says which keeps it
        assert f"the ion stays as {cov} [M-H]- (the label twin excludes {named} only: {TWIN_NOTE})" in why
    else:
        assert "the ion stays as" not in why
    assert LL.alias_status(status, alias) == "left"


def test_without_the_rule_the_cluster_named_ion_was_excluded(monkeypatch):
    """The base behaviour the rule changes (the mutant: the rule switched off): the ion named by its cluster
    spelling was excluded by the twin, the same ion named by its covalent spelling stayed."""
    _setup(monkeypatch, FIX_A)
    monkeypatch.setattr(CP, "alias_rule", lambda *a, **k: None)
    comps, row = _run(_case(*CLU_FIRST), ("f1", "f2", "f3"))
    assert _the(comps, *CLU_FIRST).status == "excluded" and row["n_excl_iso"] == 1
    comps, _row = _run(_case(*FIX_A), ("f1", "f2", "f3"))
    assert _the(comps, *FIX_A).status == "left"


@pytest.mark.parametrize("pair_", [FIX_A, FIX_B, CLU_FIRST], ids=["fixture_a", "fixture_b", "cluster_first"])
def test_with_the_rule_both_spellings_give_one_outcome(monkeypatch, pair_):
    _setup(monkeypatch, pair_)
    comps, row = _run(_case(*pair_), ("f2", "f1", "f3"))
    assert (_the(comps, *pair_).status, int(row["n_excl_iso"])) == ("left", 0)


def test_every_reading_excluded_excludes_the_ion(monkeypatch):
    """A test that rules out both readings excludes the ion; the rule keeps nothing then."""
    monkeypatch.setattr(LN, "twin_test", lambda ctx, pair, cand, nmin: TWIN_NOTE)
    for order in (("f1", "f2", "f3"), ("f3", "f2", "f1")):
        comps, row = _run(_case(*CLU_FIRST), order)
        r = _the(comps, *CLU_FIRST)
        assert r.status == "excluded" and r.why.startswith("label twin: ")
        assert r.alias_readings == (f"{CLU_FIRST[1]} [M+NO3]-: excluded (label twin) | "
                                    f"{CLU_FIRST[0]} [M-H]-: excluded (label twin)")
        assert LL.alias_status(r.status, r.alias_readings) == "excluded"


def test_a_shared_test_excludes_every_reading(monkeypatch):
    """(c) reads the ion's carbon, so it rules out every reading at once: the ion is excluded and each reading is
    written as excluded (no twin note: the shared reason is the row's why)."""
    monkeypatch.setattr(LN, "twin_test", _twin_on_clusters)
    real = LN.carbon_test

    def c_against_competitors(ctx, key, counts):
        if counts == SP.ion_counts_of(CLU_FIRST[0], "[M-H]-"):
            return "contradicts", "13C reads 3.0 C for 10 (test)"
        return real(ctx, key, counts)
    monkeypatch.setattr(LN, "carbon_test", c_against_competitors)
    comps, _row = _run(_case(*CLU_FIRST), ("f1", "f2", "f3"))
    r = _the(comps, *CLU_FIRST)
    assert r.status == "excluded" and "iso(c): 13C reads 3.0 C" in r.why
    assert r.alias_readings == f"{CLU_FIRST[1]} [M+NO3]-: excluded | {CLU_FIRST[0]} [M-H]-: excluded"


def test_an_ion_met_as_one_reading_writes_no_alias_and_keeps_the_twin(monkeypatch):
    monkeypatch.setattr(LN, "twin_test", _twin_on_clusters)
    case = {"f2": [(dict(formula=CLU_FIRST[1], adduct="[M+NO3]-", ppm=MU2, ion_score=0.9), False)]}
    comps, _row = _run(case, ("f1", "f2", "f3"))
    r = comps[comps["competitor"] == f"{CLU_FIRST[1]} [M+NO3]-"].iloc[0]
    assert r.status == "excluded" and r.alias_readings == "" and r.why.startswith("label twin: ")


#: one ion C10H17N2O9- read three ways: covalent [M-H]-, nitrate cluster [M+NO3]-, dimer cluster [M+HNO3+NO3]-
TRI = ("C10H18N2O9", "C10H17NO6", "C10H16O3")
DIMER = "[M+HNO3+NO3]-"


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_the_committed_ions_own_alias_readings_never_become_its_competitors(monkeypatch, tied):
    """The committed ion C10H18N2O9 [M-H]- met as its own cluster readings (C10H17NO6 [M+NO3]-,
    C10H16O3 [M+HNO3+NO3]-, in window, tied or not) beside one other ion met as two readings: the committed ion's
    readings are no competitor and no alias of one (a tied one is a split tie); the other ion is the only competitor,
    in every file order."""
    _ion_only_tests_silent(monkeypatch)
    monkeypatch.setattr(LN, "twin_test", _twin_on_clusters)
    assert SP.ion_counts_of(TRI[0], "[M-H]-") == SP.ion_counts_of(TRI[1], "[M+NO3]-") \
        == SP.ion_counts_of(TRI[2], DIMER)
    case = {"f1": [(dict(formula=TRI[1], adduct="[M+NO3]-", ppm=MU, ion_score=0.8), tied)],
            "f2": [(dict(formula=TRI[2], adduct=DIMER, ppm=MU2, ion_score=0.8), tied)],
            "f3": [(dict(formula=CLU_FIRST[1], adduct="[M+NO3]-", ppm=MU3, ion_score=0.8), False),
                   (dict(formula=CLU_FIRST[0], adduct="[M-H]-", ppm=MU3, ion_score=0.8), False)]}
    own = (f"{TRI[1]} [M+NO3]-", f"{TRI[2]} {DIMER}", f"{TRI[0]} [M-H]-")
    for order in itertools.permutations(("f1", "f2", "f3")):
        comps, row = _run(case, order, committed=TRI[0])
        assert list(comps["competitor"]) == [f"{CLU_FIRST[1]} [M+NO3]-"], comps[["competitor", "alias_readings"]]
        assert not any(o in str(a) for o in own for a in comps["alias_readings"])
        assert int(row["n_competitors"]) == 1 and int(row["n_comp_alt"]) == 1
        assert int(row["n_tie_same"]) == (2 if tied else 0)
        assert row["competitors_left"] == f"{CLU_FIRST[1]} [M+NO3]-"


def test_a_labelled_reading_of_the_same_ion_key_is_no_alias(monkeypatch):
    """C10H16O3 [M+^NO3]- has the key of C10H16O3 [M+NO3]- (the key folds the label) but other element counts: it is
    not the same ion read another way, so it keeps nothing. The twin rules out the [M+NO3]- reading: the competitor
    is excluded and writes no alias readings, in every file order."""
    monkeypatch.setattr(LN, "twin_test", _twin_on_clusters)
    lab, plain = (CLU_FIRST[1], "[M+^NO3]-"), (CLU_FIRST[1], "[M+NO3]-")
    assert SP.ion_counts_of(*lab) != SP.ion_counts_of(*plain)
    case = {"f1": [(dict(formula=lab[0], adduct=lab[1], ppm=MU, ion_score=0.8), False)],
            "f2": [(dict(formula=plain[0], adduct=plain[1], ppm=MU2, ion_score=0.9), False)]}
    for order in itertools.permutations(("f1", "f2", "f3")):
        comps, row = _run(case, order)
        r = comps[comps["competitor"] == f"{plain[0]} {plain[1]}"]
        assert len(r) == 1, comps[["competitor", "status", "alias_readings"]]
        r = r.iloc[0]
        assert r.status == "excluded" and r.alias_readings == "" and r.why.startswith("label twin: ")
        assert "^NO3" not in str(r.why)
        assert int(row["n_excl_iso"]) == 1 and int(row["n_left"]) == 0
        assert LL.alias_status(r.status, r.alias_readings) == "excluded"


def test_the_rule_only_keeps(monkeypatch):
    """Over every twin outcome of the two readings: the ion is excluded with the rule only when it is excluded
    without it (it can only keep a competitor, never drop one), and with the rule only when both readings are."""
    _ion_only_tests_silent(monkeypatch)
    for bad in (set(), {"[M+NO3]-"}, {"[M-H]-"}, {"[M+NO3]-", "[M-H]-"}):
        def twin(ctx, pair, cand, nmin, bad=bad):
            return TWIN_NOTE if cand.get("adduct") in bad else ""
        monkeypatch.setattr(LN, "twin_test", twin)
        for p in (FIX_A, CLU_FIRST):
            with_rule = _the(_run(_case(*p), ("f1", "f2", "f3"))[0], *p).status
            with monkeypatch.context() as m:
                m.setattr(CP, "alias_rule", lambda *a, **k: None)
                base = _the(_run(_case(*p), ("f1", "f2", "f3"))[0], *p).status
            assert not (with_rule == "excluded" and base == "left")
            assert (with_rule == "excluded") == (bad == {"[M+NO3]-", "[M-H]-"})


# --------------------------------------------------------------------------- engine == script
def _level_of(comps, key):
    from tests.test_level_ledger import _prepared, both
    row = dict(neutral_formula=key[0], adduct=key[1], committed_matched="C", committed_matched_lines="13C")
    S = _prepared([row])
    cm = comps.copy()
    S.comps = cm
    P = S.P
    m = (cm["neutral_formula"] == key[0]) & (cm["adduct"] == key[1])
    P["n_competitors"] = [int(m.sum())]
    P["n_excl_iso"] = [int((m & (cm["status"] == "excluded")).sum())]
    return both(S).iloc[0]


@pytest.mark.parametrize("pair_", [FIX_A, CLU_FIRST], ids=["covalent_first", "cluster_first"])
@pytest.mark.parametrize("order", [("f1", "f2", "f3"), ("f3", "f2", "f1")])
def test_engine_and_script_alike_on_the_pass_b_rows(monkeypatch, pair_, order):
    """The decision over the real pass-B competitor rows: the engine (row status) and the script (alias_readings)
    give the same level, would-lift and competitors_left; the kept ion holds the row at 5a."""
    from tests.test_levels_orbi_carry import ABOVE
    _setup(monkeypatch, pair_)
    comps, _row = _run(_case(*pair_), order)
    r = _level_of(comps, (ABOVE[0], "[M-H]-"))
    assert r.evidence_level == "5a"
    assert _the(comps, *pair_).competitor in r.competitors_left


def test_the_script_reads_the_rule_not_the_status():
    """The script restates the rule from alias_readings: a row whose status disagrees with its readings makes the
    script and the engine differ (so the engine == script tests above test the rule, not a copied status)."""
    from tests.test_level_ledger import _prepared, both
    key = ("C10H16O4", "[M-H]-")
    row = dict(neutral_formula=key[0], adduct=key[1], committed_matched="C", committed_matched_lines="13C")
    alias = "C10H16O3 [M+NO3]-: excluded (label twin) | C10H17NO6 [M-H]-: stands"
    for status, ok in (("left", True), ("excluded", False)):
        S = _prepared([row], comps=[(*key, "C10H16O3", "[M+NO3]-", status)])
        S.comps["alias_readings"] = [alias]
        if ok:
            assert both(S).iloc[0].evidence_level == "5a"
        else:
            with pytest.raises(AssertionError):
                both(S)
    assert LL.alias_status("left", "") == "left" and LL.alias_status("excluded", float("nan")) == "excluded"
    assert LL.alias_status("excluded", "A [M-H]-: excluded | B [M+NO3]-: excluded (label twin)") == "excluded"
    assert LL.alias_status("uncounted", alias) == "uncounted"
