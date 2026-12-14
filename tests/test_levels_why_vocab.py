"""The one why_code list lives in levels/vocab.py; peaky.batch.why_codes re-exports it."""
from __future__ import annotations

import pytest

from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import vocab as V
from peaky.batch import why_codes as W


# --------------------------------------------------------------------------- the why_code list
RECONCILED = {
    1: ("contradicted_carbon_count", "contradicted_required_line_absent", "contradicted_line_too_high",
        "contradicted_isotopologue_of_other", "contradicted_label_twin", "contradicted_label_line",
        "contradicted_label_shadow", "contradicted_own_line_a", "contradicted_own_line_b",
        "contradicted_own_line_c", "contradicted_own_line_k", "absolute_mass_failed", "mass_gate",
        "score_below_bar", "ratio_test_failed", "ms2_contradicted"),
    2: ("chemistry_rule", "context_filter"),
    3: ("line_below_noise", "too_few_spectra", "too_few_shared_spectra", "one_spectrum", "occupied_slot",
        "c13_share_low", "scan_edge", "exempt_14N", "slot_guard", "no_lock_measured", "m0_is_heavy_line",
        "between_bars", "expected_detections_below_min", "blend", "no_trusted_axis", "no_axis",
        "element_not_in_reading", "ms2_coisolate"),
    4: ("nothing_enumerable", "outside_enumerable_space", "no_reading", "not_admitted", "never_searched",
        "no_counts", "setter_not_found", "below_consideration",
        "isotope_led_no_fit"),   # the isotope-led search ran and no ion fits (batch/isoled.py)
    5: ("low_confidence", "fluorine_ladder_incomplete", "axis_extrapolated", "silicon_unresolved",
        "off_axis_window"),
    6: ("gate_rejected", "no_true_hits", "too_few_true_pairs", "off_for_instrument_class", "unlabelled_run",
        "table_absent"),
}


def test_the_why_code_list_is_the_reconciled_one():
    assert V.GROUPS == RECONCILED
    assert "below_consideration" in V.WHY_CODES
    for gone in ("below_snr_count", "beyond_lock_reach", "iso_checks_no_veto_level_test_c_refutes"):
        assert gone not in V.WHY_CODES
    n = sum(len(t) for t in RECONCILED.values())
    assert len(V.WHY_CODES) == n                            # no token in two groups
    assert not V.WHY_CODES & (set(SC.LEVEL_ORDER) | set(SC.TRUNK_ORDER))   # tokens never name a level
    assert set(V.GROUP_MEANING) == set(V.GROUPS)
    assert sorted(g for gs in V.FIELD_GROUPS.values() for g in gs) == sorted(V.GROUPS)
    assert V.FIELD_GROUPS["ceilings"] == (5,) and 5 not in V.FIELD_GROUPS["rejected_by"]


def test_the_trace_lane_shim_re_exports_the_one_list():
    for name in ("GROUPS", "WHY_CODES", "NONE", "PASSED", "FAILED", "NOT_TESTABLE", "NOT_RUN", "MEASURED",
                 "RESULTS", "check", "check_result", "group"):
        assert getattr(W, name) is getattr(V, name), name
    assert W.group("below_consideration") == 4 and W.check("none") == "none"
    with pytest.raises(ValueError):
        W.check("below_snr_count")
