"""Final merged rows sharing one identity are MARKED, never joined (assign_batch.mark_dup_identities).

The merge cuts one ion's readings into two rows when the m/z gap between two groups of files is
wider than its window, and a batch-level re-read can land on an identity another row holds. The
mark names each identity's principal row (lock first, then tier, files, score, m/z) and, on every
other row, the principal's m/z, the gap, and whether the gap is inside the width model's HWHM
('same line'), beyond it ('resolved') or unknown. No other column changes. Synthetic only.

Run: pytest tests/test_dup_identity_mark.py -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from peaky.assignment.mass_only import KNOWN_DECIDED
from peaky.batch import assign_batch as AB

MZ = 233.0667
R = 5000.0          # a constant resolving power: HWHM = m / R / 2 = 100 ppm


def _rows(mz, tier="Candidate", score=0.9, nf="C9H14O7", ad="[M-H]-"):
    return pd.DataFrame({"mz": [mz], "neutral_formula": [nf], "adduct": [ad], "tier": [tier], "ion_score": [score]})


def _three_files():
    """f1, f2 read the ion at MZ; f3 at +14 ppm: two merged rows at a 6 ppm window."""
    return {"f1": _rows(MZ), "f2": _rows(MZ * (1 + 0.5e-6)), "f3": _rows(MZ * (1 + 14e-6), score=0.95)}


def test_two_rows_of_one_identity_inside_hwhm_are_one_line_and_nothing_else_changes():
    merged, _ = AB.align(_three_files(), tol_ppm=6.0)
    assert len(merged) == 2
    out, summ = AB.mark_dup_identities(merged, resolution=R, log=None)
    assert len(out) == 2
    pd.testing.assert_frame_equal(out[merged.columns], merged)        # the mark adds columns only
    p = out[out[AB.DUP_OF].isna()]
    d = out[out[AB.DUP_OF].notna()]
    assert len(p) == 1 and int(p["n_files"].iloc[0]) == 2                # more files: the principal
    assert d[AB.DUP_OF].iloc[0] == p["mz"].iloc[0] and 13.0 < d[AB.DUP_GAP].iloc[0] < 15.0
    assert d[AB.DUP_KIND].iloc[0] == AB.DUP_SAME_LINE and p[AB.DUP_KIND].isna().all()
    assert summ["n_identities"] == 1 and summ["n_rows"] == 2 and summ["same_line"] == 1
    assert summ["resolved"] == summ["unknown_width"] == 0
    r = summ["rows"][0]
    assert (r["neutral_formula"], r["adduct"]) == ("C9H14O7", "[M-H]-") and len(r["mz"]) == 2
    assert r["kind"] == [AB.DUP_SAME_LINE] and len(r["gap_ppm"]) == 1


def test_a_pair_beyond_hwhm_is_resolved_and_without_a_width_model_unknown():
    m = pd.DataFrame({"mz": [MZ, MZ * (1 + 300e-6)], "neutral_formula": ["C9H14O7"] * 2, "adduct": ["[M-H]-"] * 2,
                      "tier": ["Candidate"] * 2, "ion_score": [0.9, 0.9], "n_files": [3, 1]})
    out, summ = AB.mark_dup_identities(m, resolution=R, log=None)
    assert out[AB.DUP_KIND].tolist()[1] == AB.DUP_RESOLVED and summ["resolved"] == 1
    out, summ = AB.mark_dup_identities(m, resolution=None, log=None)
    assert out[AB.DUP_KIND].tolist()[1] == AB.DUP_UNKNOWN_WIDTH and summ["unknown_width"] == 1


def test_the_principal_is_chosen_by_evidence_lock_first_then_tier_then_files():
    lock = f"{KNOWN_DECIDED}: a listed acid (C9H14O7 [M-H]-) -- confirmed"
    m = pd.DataFrame({"mz": [MZ, MZ * (1 + 10e-6)], "neutral_formula": ["C9H14O7"] * 2, "adduct": ["[M-H]-"] * 2,
                      "tier": ["Assigned", "Candidate"], "ion_score": [0.99, 0.5], "n_files": [4, 3],
                      "tier_reason": [pd.NA, lock]})
    out, _ = AB.mark_dup_identities(m, resolution=R, log=None)
    assert out[AB.DUP_OF].isna().tolist() == [False, True]                # the locked row, though fewer files
    m2 = m.drop(columns="tier_reason")
    out, _ = AB.mark_dup_identities(m2, resolution=R, log=None)
    assert out[AB.DUP_OF].isna().tolist() == [True, False]                # no lock: the better tier
    m3 = m2.assign(tier=["Candidate", "Candidate"])
    out, _ = AB.mark_dup_identities(m3, resolution=R, log=None)
    assert out[AB.DUP_OF].isna().tolist() == [True, False]                # same tier: more files


def test_a_duplicate_made_by_a_late_re_read_is_marked():
    # an [M+NH4]+ reading re-read as the [M+H]+ of the amine lands on a row that already holds it
    m = pd.DataFrame({"mz": [90.0913, 90.0918], "neutral_formula": ["C4H11NO", "C4H8O"],
                      "adduct": ["[M+H]+", "[M+NH4]+"], "tier": ["Assigned", "Candidate"],
                      "ion_score": [0.9, 0.8], "n_files": [3, 2]})
    m.loc[1, ["neutral_formula", "adduct"]] = ["C4H11NO", "[M+H]+"]      # the re-read
    out, summ = AB.mark_dup_identities(m, resolution=R, log=None)
    assert summ["n_identities"] == 1 and out[AB.DUP_OF].notna().tolist() == [False, True]
    # ... and the mark runs after every step that relabels or removes a merged row
    text = Path(AB.__file__).read_text()
    at = text.index('merged, merge_gates["dup_identity"] = mark_dup_identities(')
    for step in ("cleanup.prefer_amine_over_ammonium(", "cleanup.relabel_reagent_n_adducts(",
                 '_merged_isotope_guard(merged, levels', "_EE.judge(", "_AX.batch_outputs(merged"):
        assert text.rindex(step, 0, at) < at, step
    assert at < text.index('merged.to_csv(os.path.join(out_dir, "merged_ledger.csv")')


def test_rows_without_a_real_formula_or_adduct_are_never_marked():
    m = pd.DataFrame({"mz": [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0],
                      "neutral_formula": [pd.NA, pd.NA, "None", "None", "", "", "C5H8O4", "C5H8O4"],
                      "adduct": ["[M-H]-", "[M-H]-", "[M-H]-", "[M-H]-", "[M-H]-", "[M-H]-", np.nan, "nan"],
                      "tier": ["Candidate"] * 8, "ion_score": [0.5] * 8, "n_files": [1] * 8})
    out, summ = AB.mark_dup_identities(m, resolution=R, log=None)
    assert out is m and summ["n_identities"] == 0 and AB.DUP_OF not in out.columns


def test_the_marks_do_not_depend_on_the_row_order():
    m = pd.DataFrame({"mz": [MZ, MZ * (1 + 8e-6), MZ * (1 + 20e-6), 301.1, 301.1 * (1 + 7e-6)],
                      "neutral_formula": ["C9H14O7"] * 3 + ["C12H22O9"] * 2, "adduct": ["[M-H]-"] * 5,
                      "tier": ["Candidate"] * 5, "ion_score": [0.9, 0.9, 0.9, 0.7, 0.7], "n_files": [1, 1, 1, 2, 2]})
    base, s0 = AB.mark_dup_identities(m, resolution=R, log=None)
    key = lambda f: f.sort_values("mz")[["mz", AB.DUP_OF, AB.DUP_GAP, AB.DUP_KIND]].reset_index(drop=True)
    for seed in range(5):
        sh = m.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        out, s1 = AB.mark_dup_identities(sh, resolution=R, log=None)
        pd.testing.assert_frame_equal(key(out), key(base))
        assert s1 == s0
    # full ties (same tier, files, score): the lower m/z is the principal
    assert base.loc[base["mz"] == MZ, AB.DUP_OF].isna().all()


def test_no_duplicate_no_change():
    m = pd.DataFrame({"mz": [200.0, 210.0], "neutral_formula": ["C8H10O6", "C8H12O6"], "adduct": ["[M-H]-"] * 2,
                      "tier": ["Assigned", "Candidate"], "ion_score": [0.9, 0.9], "n_files": [2, 2]})
    out, summ = AB.mark_dup_identities(m, resolution=R, log=None)
    assert out is m and summ == {"n_identities": 0, "n_rows": 0, "same_line": 0, "resolved": 0,
                                 "unknown_width": 0, "rows": []}


def test_a_gap_between_half_and_one_peak_width_is_resolved():
    # R = 5000: FWHM 200 ppm, HWHM 100 ppm; a 150 ppm gap is beyond half the width
    m = pd.DataFrame({"mz": [MZ, MZ * (1 + 150e-6)], "neutral_formula": ["C9H14O7"] * 2, "adduct": ["[M-H]-"] * 2,
                      "tier": ["Candidate"] * 2, "ion_score": [0.9, 0.9], "n_files": [3, 1]})
    out, summ = AB.mark_dup_identities(m, resolution=R, log=None)
    assert out[AB.DUP_KIND].tolist()[1] == AB.DUP_RESOLVED and summ["resolved"] == 1 and summ["same_line"] == 0
    # ... and 90 ppm, inside half the width, is one line
    out, _ = AB.mark_dup_identities(m.assign(mz=[MZ, MZ * (1 + 90e-6)]), resolution=R, log=None)
    assert out[AB.DUP_KIND].tolist()[1] == AB.DUP_SAME_LINE
