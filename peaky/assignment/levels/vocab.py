"""The closed why_code vocabulary: why a reading sits where it sits (THE list).

One closed list, every module imports it (``peaky.batch.why_codes`` re-exports it under the same names).
The token strings are exactly those of the reconciled why_code list
(``below_snr_count`` renamed ``below_consideration``; ``beyond_lock_reach`` removed with the
Orbitrap lock-reach cap; ``axis_extrapolated`` narrowed to an untrusted self-calibrated TOF axis
stretch). A record carries ONE why_code; a level row carries a ``|``-joined list of them, split over
``rejected_by`` (what argued against the reading) and ``untested`` (what could not be run), with the
5a ceilings in ``ceilings`` (group 5, never a rejection). Tokens state what happened, never a level.
An unknown token is an error (`check`).

Groups:
1 a measured test contradicted the reading; 2 a declared chemistry rule set it (not a measurement:
never counted as "contradicted" until it is ruled on); 3 a test applied but could not decide;
4 nothing to test; 5 a ceiling in force (never a rejection reason); 6 a rule is off for this batch.
"""
from __future__ import annotations

__version__ = "1.1.0"  # 1.1.0: + isotope_led_no_fit (group 4; batch/isoled.py); 1.0.0: the reconciled why_code list

GROUPS: dict[int, tuple[str, ...]] = {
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
        "no_counts", "setter_not_found", "below_consideration", "isotope_led_no_fit"),
    # group 5: `axis_extrapolated` means only an untrusted self-calibrated TOF axis stretch
    5: ("low_confidence", "fluorine_ladder_incomplete", "axis_extrapolated", "silicon_unresolved",
        "off_axis_window"),
    6: ("gate_rejected", "no_true_hits", "too_few_true_pairs", "off_for_instrument_class", "unlabelled_run",
        "table_absent"),
}

GROUP_MEANING = {
    1: "a measured test contradicted the reading",
    2: "a declared chemistry rule set it (not a measurement)",
    3: "a test applied but could not decide",
    4: "nothing to test",
    5: "a 5a ceiling in force (never a rejection reason)",
    6: "a rule is off for this batch",
}
#: which row field a group's tokens go in (one 5b, the row records why)
FIELD_GROUPS = {"rejected_by": (1, 2), "untested": (3, 4, 6), "ceilings": (5,)}

WHY_CODES: frozenset[str] = frozenset(t for ts in GROUPS.values() for t in ts)
NONE = "none"          # the cell value of a passed / measured result with nothing to add (not a token)

# result states (contract 1, section 3), written as full words
PASSED, FAILED, NOT_TESTABLE, NOT_RUN, MEASURED = "passed", "failed", "not testable", "not run", "measured"
RESULTS: frozenset[str] = frozenset({PASSED, FAILED, NOT_TESTABLE, NOT_RUN, MEASURED})


def check(token: str, *, allow_none: bool = True) -> str:
    """Return `token` if it is in the closed list (or the cell value 'none'); else ValueError."""
    if allow_none and token == NONE:
        return token
    if token not in WHY_CODES:
        raise ValueError(f"why_code {token!r} is not in the closed vocabulary")
    return token


def check_result(state: str) -> str:
    if state not in RESULTS:
        raise ValueError(f"result {state!r} is not one of {sorted(RESULTS)}")
    return state


def group(token: str) -> int:
    check(token, allow_none=False)
    return next(g for g, ts in GROUPS.items() if token in ts)
