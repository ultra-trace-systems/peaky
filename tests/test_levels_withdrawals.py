"""The post-merge isotope-line withdrawals on the evidence scale.

batch/r3.py `after_merge` withdraws a merged reading that is another trace's isotope line and records it in
tables/r3_withdrawals.csv (action 'withdraw'). The pooled pair still has its per-file rows, so without a veto the
level step would level it from them. Mirroring the merged-ledger isotopologue strip (check 'SAT'),
iso_checks.withdrawal_veto_rows turns each withdrawn (neutral, adduct) into an isotope-check veto (check 'WD'); the
level step adds it to the batch's iso_checks table, and the pooled pair reads 5b with rejected_by
contradicted_isotopologue_of_other. Synthetic withdrawal tables, offline; r3.py itself is not touched.
"""
import inspect

import pandas as pd

from peaky.assignment.levels import decide as DC
from peaky.batch import assign_batch as AB
from peaky.batch import iso_checks as IC
from tests.test_levels_decide import ACID, _one


def _table(tmp_path, rows):
    cols = ["neutral_formula", "adduct", "tier", "ion_formula", "mz", "spacing", "parent_mz", "parent_ion",
            "parent_role", "k", "verdict", "action", "note"]
    pd.DataFrame(rows, columns=cols).to_csv(tmp_path / "r3_withdrawals.csv", index=False)
    return str(tmp_path)


WD_ROW = ["C10H16O4", "[M-H]-", "Assigned", "C10H15O4-", 199.0976, "13C", 198.0943, "C9H11N2O3-", "M0", 0.11,
          "pass", "withdraw", ""]
KEPT_ROW = ["C9H14O4", "[M-H]-", "Candidate", "C9H13O4-", 185.0819, "18O", 183.0777, "C8H11O4-", "M0", 0.9,
            "out of bound", "kept", ""]


def test_a_withdrawn_reading_becomes_an_isotope_check_veto(tmp_path):
    v = IC.withdrawal_veto_rows(_table(tmp_path, [WD_ROW, KEPT_ROW]))
    assert list(v.columns) == list(IC.TABLE_COLUMNS)
    assert len(v) == 1
    r = v.iloc[0]
    assert (r.neutral_formula, r.adduct, r.check, bool(r.veto)) == ("C10H16O4", "[M-H]-", "WD", True)
    assert r.instrument == "orbitrap" and r.line == "13C" and r.ion == "C10H15O4-"
    assert r.note.startswith("isotope line of another trace (13C line of C9H11N2O3- at m/z 198.0943)")
    assert IC.veto(v) == {("C10H16O4", "[M-H]-"): f"{IC.CHECK_NAME['WD']}: {r.note}"}


def test_mutant_no_table_or_no_withdrawal_gives_no_veto(tmp_path):
    assert IC.withdrawal_veto_rows(str(tmp_path)).empty                       # no table: the rule did not run
    assert IC.withdrawal_veto_rows(_table(tmp_path, [KEPT_ROW])).empty         # kept only
    (tmp_path / "r3_withdrawals.csv").write_text("")
    assert IC.withdrawal_veto_rows(str(tmp_path)).empty                       # an empty file


def test_the_veto_note_splits_into_the_wd_check_and_maps_to_its_token(tmp_path):
    v = IC.withdrawal_veto_rows(_table(tmp_path, [WD_ROW]))
    note = IC.veto(v)[("C10H16O4", "[M-H]-")]
    assert [c for c, _n in IC.veto_checks(note)] == ["WD"]
    assert DC.ISO_CHECK_TOKEN["WD"] == "contradicted_isotopologue_of_other"


def test_the_pooled_pair_reads_5b_contradicted_isotopologue_of_other(tmp_path):
    v = IC.withdrawal_veto_rows(_table(tmp_path, [WD_ROW]))
    note = IC.veto(v)[("C10H16O4", "[M-H]-")]
    r = _one(dict(ACID, iso_veto=True, iso_note=note))
    assert r.evidence_level == "5b"
    assert r.rejected_by == "contradicted_isotopologue_of_other"
    assert r.rejected_note.startswith("isotope line of another trace")
    assert _one(dict(ACID)).evidence_level != "5b"                            # mutant: no veto, no 5b


def test_the_summary_counts_the_withdrawals_apart_from_the_tests(tmp_path):
    v = IC.withdrawal_veto_rows(_table(tmp_path, [WD_ROW]))
    s = IC.summary(v, klass="orbitrap")
    assert s["tested"] == 0 and s["WD"] == {"vetoed": 1} and s["vetoed_pairs"] == 1


def test_the_level_step_adds_the_withdrawal_vetoes_beside_the_sat_strip():
    src = inspect.getsource(AB)
    i_sat = src.index("_sat_veto = _IC.veto_rows(")
    i_wd = src.index("_IC.withdrawal_veto_rows(TAB)")
    i_csv = src.index('iso_table.to_csv(os.path.join(TAB, "iso_checks.csv")')
    assert i_sat < i_wd < i_csv
