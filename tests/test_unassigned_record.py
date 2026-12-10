"""The unassigned record (compact row) and the why_code shim, on small synthetic fixtures."""
import json

import numpy as np
import pandas as pd
import pytest

from peaky.batch import unassigned_record as UR
from peaky.batch import why_codes as W
from peaky.chem.chemistry import ion_mass, parse_formula

N_SPEC = 40


def _ion(f, charge=-1):
    return ion_mass(parse_formula(f.rstrip("+-")), charge)


def _ts(extra=None):
    """A stamp of N_SPEC spectra: ledger ions (M0) and unknown peaks (role None)."""
    rows = []
    t0 = pd.Timestamp("2026-06-01T00:00:00Z")

    def add(mz, h, sn, s, role=None, ion=None, origin=None, rule=None, pid=None):
        rows.append({"sample_item_id": f"s{s:02d}", "datetime_utc": t0 + pd.Timedelta(minutes=10 * s),
                     "peak_id": pid or f"p{len(rows)}", "mz": mz, "height": h, "signal_to_noise": sn,
                     "role": role, "ion_formula": ion, "ion_mz": _ion(ion) if ion else np.nan,
                     "tier": "Assigned" if role == "M0" else None, "origin": origin, "origin_rule": rule,
                     "dup_candidate": False})
    # ledger ions: a CH2 / O web, so the batch has true pairs for the series tolerance
    ladder = [f"C{c}H{2 * c - 1}O{o}-" for c in range(3, 10) for o in range(2, 8)]
    for s in range(N_SPEC):
        for k, ion in enumerate(ladder):    # a fixed per-ion mass error, so true pairs have a spread
            add(_ion(ion) * (1 + 0.1e-6 * ((k % 5) - 2)), 1e4, 100.0, s, role="M0", ion=ion)
        # A: a bright unknown, exactly C5H9O4- + OH
        add(_ion("C5H9O4-") + 17.002740, 5e3, 60.0, s, pid=f"A{s}")
        # B: a faint unknown, never above S/N 5
        add(301.5, 50.0, 2.0, s)
        # C: a labelled non-analyte trace
        add(250.25, 400.0, 9.0, s, origin="isotopologue", rule="library isotope line")
    for r in (extra or []):
        add(**r)
    return pd.DataFrame(rows)


def _ledgers():
    """Two per-file ledgers holding trace A's peaks: one pass-1 context refusal with a blocked
    reading and one alternative."""
    a = {"s00": pd.DataFrame({"peak_id": ["A0"], "role": ["unexplained"],
                              "pass1_outcome": ["pass1 context: 2 grid formula(s) in the window, all refused"],
                              "blocked_by": ["labeled:context:(H+X)/C 0.50<0.70"],
                              "blocked_reading": ["C12H6NO2S [M-H]- (C12H5NO2S-), score 0.42, ppm -0.74"],
                              "alternatives": [json.dumps([{"formula": "C6H10O5", "adduct": "[M-H]-"}])]}),
         "s01": pd.DataFrame({"peak_id": ["A1"], "role": ["unexplained"],
                              "pass1_outcome": ["pass1 below-tau: best C6H10O5 [M-H]- raw 0.4 < tau_low 0.7"],
                              "blocked_by": ["score<min_raw 0.40<0.70 (pass 1)"],
                              "blocked_reading": ["C6H10O5 [M-H]- (C6H9O5-), score 0.40, ppm -1.10"],
                              "alternatives": ["[]"]})}
    return a


# ---- the vocabulary shim ------------------------------------------------------------------

def test_shim_tokens_closed():
    for t in ("context_filter", "never_searched", "below_consideration", "table_absent", "too_few_true_pairs",
              "contradicted_own_line_c", "ms2_coisolate", "low_confidence"):
        assert W.check(t) == t
    assert W.check("none") == "none"
    with pytest.raises(ValueError):
        W.check("iso_checks_no_veto_level_test_c_refutes")     # removed in the reconciled list
    with pytest.raises(ValueError):
        W.check("made_up_token")
    for gone in ("below_snr_count", "beyond_lock_reach"):        # renamed / removed 2026-11-16
        with pytest.raises(ValueError):
            W.check(gone)
    with pytest.raises(ValueError):
        W.check("none", allow_none=False)
    with pytest.raises(ValueError):
        W.check_result("no_entry")
    assert W.group("context_filter") == 2 and W.group("low_confidence") == 5
    assert len(W.WHY_CODES) == sum(len(v) for v in W.GROUPS.values())    # no token in two groups


def test_ledger_text_maps_to_tokens():
    assert UR.why_of_pass1("pass1 no-grid: no CHO/CHON grid formula") == "nothing_enumerable"
    assert UR.why_of_pass1("pass1 below-tau: best C5H8O4 [M-H]- raw 0.3") == "score_below_bar"
    assert UR.why_of_pass1("pass1 context: 3 grid formula(s)") == "context_filter"
    assert UR.why_of_blocked("cleared:mass-gate: z=4 without pattern evidence") == "mass_gate"
    assert UR.why_of_blocked("no candidate in box (C0-40 ...)") == "nothing_enumerable"
    assert UR.why_of_blocked("labeled:O/C 1.2>1.0") == "context_filter"
    assert UR.why_of_blocked("cleared:isotope audit: 13C ratio") == "contradicted_carbon_count"
    assert UR.why_of_blocked("not admitted (below the height gate)") == "not_admitted"
    for t in ("x", "", "anything else"):
        W.check(UR.why_of_blocked(t)); W.check(UR.why_of_pass1(t))


# ---- the table ----------------------------------------------------------------------------

def test_one_row_per_considered_trace_and_below_count():
    out, hdr = UR.build(_ts())
    assert len(out) == 2                                     # A and C; B is below S/N 5
    assert out.record_id.is_unique
    assert hdr["n_below_sn5"] == 1 and hdr["n_rows"] == 2
    assert set(out.state) == {"unassigned", "nonanalyte"}
    c = out[out.state == "nonanalyte"].iloc[0]
    assert c.t_nonanalyte == "passed" and c.nonanalyte_rule == "library isotope line" and c.why_code == "none"


def test_no_ledgers_no_tables_reads_not_run_never_empty():
    out, hdr = UR.build(_ts())
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_formula_search == "not run" and a.why_formula_search == "table_absent"
    for f in UR.FAMILIES:
        assert a[f"t_{f}"] in W.RESULTS
        W.check(a[f"why_{f}"])
    assert not out.isna()[[c for c in out.columns if c.startswith(("t_", "why_"))]].any().any()
    assert a.tests_not_run.startswith("ms2;own_line_higher_sn;cross_mode")
    assert not a.all_definite


def test_ledger_outcomes_and_rejected_candidates():
    out, _ = UR.build(_ts(), ledgers=_ledgers())
    a = out[out.state == "unassigned"].iloc[0]
    assert a.n_files_ledger == 2
    assert a.t_formula_search == "failed" and a.why_formula_search in ("context_filter", "score_below_bar")
    assert a.t_later_passes == "failed"
    assert a.n_candidates_rejected == 2                    # C12H6NO2S and C6H10O5 (blocked, best, alternative)
    assert a.best_rejected.endswith("of 2 files")
    assert a.why_code == a.why_later_passes


def test_never_searched_when_ledgers_hold_no_row():
    out, _ = UR.build(_ts(), ledgers={"s00": pd.DataFrame({"peak_id": ["zz"], "role": ["M0"]})})
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_formula_search == "not testable" and a.why_code == "never_searched"


def test_series_link_is_a_field_only():
    ts = _ts()
    out, hdr = UR.build(ts)
    a = out[out.state == "unassigned"].iloc[0]
    assert hdr["series"]["n_true_pairs"] >= UR.MIN_TRUE_PAIRS
    assert a.t_series_link == "measured"
    assert a.series_n_partners >= 1
    # nearest partner by a library step; the record proposes no composition
    assert a.series_step_parity in ("odd", "even")
    assert abs(a.series_delta_ppm) <= hdr["series"]["pair_tol_ppm"]
    assert "composition" not in " ".join(out.columns)


def test_series_not_run_without_true_pairs():
    ts = _ts()
    ts = ts[(ts.role != "M0") | (ts.ion_formula == "C5H9O4-")]
    out, _ = UR.build(ts)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_series_link == "not run" and a.why_series_link == "too_few_true_pairs"


def test_tables_are_read_not_recomputed():
    ts = _ts()
    mz_a = float(ts[ts.peak_id == "A0"].mz.iloc[0])
    sources = {
        "unidentified": pd.DataFrame({"mz": [mz_a], "mz_corrected": [mz_a], "h_max": [5e3], "c13_count": [4.6],
                                      "s34_line": ["absent"], "cl37_line": ["absent"]}),
        "nonanalyte_ions": pd.DataFrame({"rule": ["library isotope line"], "mz_obs": [mz_a],
                                         "status": ["not coherent"]}),
        "r3_withdrawals": pd.DataFrame({"mz": [999.0], "action": ["kept"]}),
        "r3_solvent_clusters": pd.DataFrame({"mz": [mz_a], "status": ["refuted"]}),
        "pool15n": None,
        "unassigned_traces": pd.DataFrame({"mz": [mz_a], "h_med": [5e3], "behaviour": ["flat"],
                                           "covary_ion": ["C5H9O4-"], "covary_r": [0.9], "covary_n": [40]}),
    }
    out, hdr = UR.build(ts, sources=sources)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_isotope_lines == "measured" and float(a.c13_count) == 4.6
    assert a.t_nonanalyte == "failed" and a.why_nonanalyte == "ratio_test_failed"
    assert a.t_isotope_line_withdrawal == "not testable" and a.why_isotope_line_withdrawal == "no_reading"
    assert a.t_solvent_cluster == "failed"
    assert a.t_pool_15N == "not run" and a.why_pool_15N == "table_absent"
    assert a.t_covariation == "measured" and a.covary_ion == "C5H9O4-"
    assert hdr["sources"]["pool15n"] is False and hdr["sources"]["unidentified"] is True


def test_stamp_untouched(tmp_path):
    ts = _ts()
    before = pd.util.hash_pandas_object(ts, index=True).sum()
    tab = tmp_path / "tables"; tab.mkdir(); (tmp_path / "per_file").mkdir()
    for sid, led in _ledgers().items():
        led.to_csv(tmp_path / "per_file" / f"{sid}_ledger.csv", index=False)
    hdr = UR.write(str(tab), ts)
    assert hdr["ran"] and hdr["n_ledgers"] == 2
    assert pd.util.hash_pandas_object(ts, index=True).sum() == before
    t = pd.read_csv(tab / "unassigned_record.csv")
    assert len(t) == 2 and (tab / "unassigned_record.json").exists()


def test_optional_trace_tables_read_when_present():
    ts = _ts()
    mz_a = float(ts[ts.peak_id == "A0"].mz.iloc[0])
    out, hdr = UR.build(ts)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_crowding == "not run" and a.why_crowding == "table_absent" and a.isotope_line_of == "none"
    src = {"trace_neighbours": pd.DataFrame({"mz": [mz_a], "crowded": [True], "nb_mz": [mz_a + 0.002],
                                             "shift_toward_ppm": [0.3], "mass_disturbed": [True]}),
           "r3_trace_isotope_lines": pd.DataFrame({"mz": [mz_a], "parent_ion": ["C5H9O4-"], "parent_mz": [133.05],
                                                   "result": ["passed"]})}
    out, hdr = UR.build(ts, sources=src)
    a = out.iloc[(out.mz - mz_a).abs().argmin()]
    assert a.t_crowding == "measured" and bool(a.mass_disturbed) and a.shift_toward_ppm == 0.3
    assert a.state == "isotope_line" and a.isotope_line_of == "C5H9O4-"     # an analyte's line, not a non-analyte
    assert len(out) == 2                                    # labelling never removes a row


# ---- further cases ------------------------------------------------------

def _rows(sid, peak, **kw):
    d = {"peak_id": [peak], "role": ["unexplained"], "pass1_outcome": [None], "blocked_by": [None],
         "blocked_reading": [None], "alternatives": ["[]"]}
    d.update({k: [v] for k, v in kw.items()})
    return pd.DataFrame(d)


def test_m1_artifact_rows_are_searched_not_never_searched():
    led = {"s00": _rows("s00", "A0", role="artifact"), "s01": _rows("s01", "A1", role="iso_child")}
    out, _ = UR.build(_ts(), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.why_code == "no_reading" and a.why_code != "never_searched"
    assert a.file_roles == "artifact:1;iso_child:1" and bool(a.trace_searched)
    assert a.t_formula_search == "not testable"


def test_m2_best_rejected_is_highest_score_grouped_by_reading():
    led = {f"s{k:02d}": _rows(f"s{k:02d}", f"A{k}", blocked_by=f"labeled:context:(H+X)/C 0.5{k}<0.70",
                              blocked_reading=f"C12H6NO2S [M-H]- (C12H5NO2S-), score 0.4{k}, ppm -0.7{k}")
           for k in range(3)}
    # a fourth file names a lower-scoring reading twice as often in exact text
    led["s03"] = _rows("s03", "A3", blocked_by="score<min_raw 0.10<0.70 (pass 1)",
                       blocked_reading="C6H10O5 [M-H]- (C6H9O5-), score 0.10, ppm -2.00")
    out, _ = UR.build(_ts(), ledgers=led, sigma_ppm=0.3)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.best_rejected.startswith("C12H6NO2S [M-H]- (C12H5NO2S-), score 0.40-0.42, ppm -0.72")
    assert a.best_rejected.endswith("3 of 4 files")
    assert a.best_rejected_score == 0.42 and a.best_rejected_ppm == -0.72
    assert a.n_readings_inside_bound == 1                  # |ppm| <= 3 x 0.3: only the first reading


def test_m2_pass1_best_counts_when_nothing_blocked():
    led = {"s00": _rows("s00", "A0", pass1_outcome="pass1 below-tau: best C20H38O2 [M+H]+ raw 0.43 < tau_low 0.7")}
    out, _ = UR.build(_ts(), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.best_rejected.startswith("C20H38O2 [M+H]+, score 0.43")


def test_m3_isotope_line_of_unassigned_parent_names_its_mz():
    ts = _ts()
    mz_a = float(ts[ts.peak_id == "A0"].mz.iloc[0])
    src = {"r3_trace_isotope_lines": pd.DataFrame({"mz": [mz_a], "parent_ion": ["none"], "parent_mz": [149.05],
                                                   "result": ["passed"]})}
    out, hdr = UR.build(ts, sources=src)
    a = out.iloc[(out.mz - mz_a).abs().argmin()]
    assert a.isotope_line_of == "m/z 149.050000"
    assert a.state == "isotope_line" and a.why_code != "none" and hdr["n_isotope_line"] == 1


def test_m4_series_not_run_off_orbitrap():
    out, hdr = UR.build(_ts(), orbitrap=False)
    assert (out.t_series_link == "not run").all() and (out.why_series_link == "off_for_instrument_class").all()
    assert (out.series_n_partners == 0).all() and hdr["instrument_class"] == "not_orbitrap"
    out, hdr = UR.build(_ts(), orbitrap=True)
    assert hdr["instrument_class"] == "orbitrap" and (out.t_series_link == "measured").all()


def test_s1_measured_gates_are_not_chemistry_rule():
    assert UR.why_of_blocked("pass0:ppm 3.1>2.0") == "mass_gate"
    assert UR.why_of_blocked("iso_gate:organochlorine: no 37Cl partner") == "contradicted_required_line_absent"
    assert UR.why_of_blocked("cleared:batch isotopologue gate: the 13C line of X") == "contradicted_isotopologue_of_other"
    assert UR.why_of_blocked("own_line: 34S predicted 40 cps (3x the 12-cps gate), no line within 2 ppm") \
        == "contradicted_required_line_absent"
    assert UR.why_of_blocked("iso_gate:organosulfur_2s: 34S line at 1x the parent fits S1 as well as S2") == "between_bars"
    assert UR.mode_token(["score_below_bar", "chemistry_rule"]) == "score_below_bar"
    assert UR.mode_token(["chemistry_rule", "contradicted_isotopologue_of_other"]) == "contradicted_isotopologue_of_other"


def test_s2_table_present_without_row_is_not_testable():
    src = {"unidentified": pd.DataFrame({"mz": [999.0], "mz_corrected": [999.0], "h_max": [1.0], "c13_count": [1.0]}),
           "unassigned_traces": pd.DataFrame({"mz": [999.0], "h_med": [1.0], "covary_ion": ["X-"]})}
    out, _ = UR.build(_ts(), sources=src, ledgers=_ledgers())
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_isotope_lines == "not testable" and a.why_isotope_lines == "line_below_noise"
    assert a.t_covariation == "not testable" and a.why_covariation == "too_few_spectra"


def test_s_trace_searched_and_not_held_reason():
    out, _ = UR.build(_ts(), ledgers={"s05": pd.DataFrame({"peak_id": ["zz"], "role": ["M0"]})})
    a = out[out.state == "unassigned"].iloc[0]
    assert a.trace_searched is False or a.trace_searched == False      # noqa: E712
    assert a.not_held_reason == "peak_in_assigned_spectrum_without_ledger_row" and a.n_assigned_spectra_present == 1
    out, _ = UR.build(_ts(), ledgers={"zz": pd.DataFrame({"peak_id": ["zz"], "role": ["M0"]})})
    assert out[out.state == "unassigned"].iloc[0].not_held_reason == "no_peak_in_any_assigned_spectrum"


def test_s_pool_unlabelled_run():
    out, _ = UR.build(_ts(), sources={"pool15n": None, "r3_after_merge": {"ran": True}})
    assert (out.why_pool_15N == "unlabelled_run").all()
    out, _ = UR.build(_ts(), sources={"pool15n": None, "r3_after_merge": {"ran": True, "pool15n": {}}})
    assert (out.why_pool_15N == "table_absent").all()


def test_s3_failure_is_recorded_for_batch_summary(tmp_path, monkeypatch):
    from peaky.batch import r3 as R3
    tab = tmp_path / "tables"; tab.mkdir()

    def boom(*a, **k):
        raise RuntimeError("injected")
    monkeypatch.setattr(UR, "build", boom)
    monkeypatch.setattr(R3.NA, "label", lambda ts, *a, **k: (ts, pd.DataFrame(), {}))
    monkeypatch.setattr(R3, "write_tables", lambda *a, **k: {})
    monkeypatch.setattr(R3, "ratio_model", lambda *a, **k: (None, None))
    R3.finish(str(tab), _ts(), None, "x")
    st = UR.status(str(tab))
    assert st["ran"] is False and "injected" in st["error"]
    monkeypatch.setenv("PEAKY_UNASSIGNED_RECORD", "0")
    assert UR.status(str(tmp_path))["ran"] is False


# ---- the ledger join without peak_id (a pooled run's trimmed series) -------------------------

def _mz_of(ts, pid):
    return float(ts.loc[ts.peak_id == pid, "mz"].iloc[0])


def _ledgers_with_mz(ts):
    """`_ledgers()` with each row's m/z: the same centroid the stamp holds for that peak."""
    led = _ledgers()
    for d in led.values():
        d["mz"] = [_mz_of(ts, p) for p in d["peak_id"]]
    return led


def test_series_without_peak_id_joins_ledger_rows_by_mz():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.why_formula_search != "never_searched" and a.why_code != "never_searched"
    assert a.n_files_ledger == 2 and bool(a.trace_searched)
    assert a.best_rejected.startswith("C12H6NO2S [M-H]- (C12H5NO2S-), score 0.42")    # the candidate ...
    assert "gate labeled:context:(H+X)/C" in a.best_rejected                       # ... and its failing test
    assert a.t_formula_search == "failed" and a.t_later_passes == "failed"
    assert a.why_later_passes == "score_below_bar"         # one file each: the measured test wins the tie
    assert a.formula_search_join.startswith("m/z")
    assert hdr["join"]["ledger"]["method"] == "mz" and hdr["join"]["ledger"]["n_rows_joined"] == 2


def test_both_join_paths_give_the_same_record():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    led["s02"] = _rows("s02", "A2", role="unsearched").assign(mz=_mz_of(ts, "A2"))
    led["s03"] = _rows("s03", "C3", role="unexplained", pass1_outcome="pass1 no-grid: no CHO/CHON grid formula").assign(
        mz=_mz_of(ts, "p0"))     # a ledger ion's peak: no trace of the record
    exact, h1 = UR.build(ts, ledgers=led, sigma_ppm=0.3)
    by_mz, h2 = UR.build(ts.drop(columns="peak_id"), ledgers=led, sigma_ppm=0.3)
    assert h1["join"]["ledger"]["method"] == "peak_id" and h2["join"]["ledger"]["method"] == "mz"
    cols = [c for c in exact.columns if c != "formula_search_join"]
    pd.testing.assert_frame_equal(exact[cols], by_mz[cols])
    assert (exact.n_files_ledger > 0).any()


def test_ambiguous_mz_matches_are_never_evidence():
    eps = UR.LEDGER_JOIN_PPM * 0.4e-6
    ts = _ts()
    mz2, mz3 = _mz_of(ts, "A2"), _mz_of(ts, "A3")
    # a second stamped peak in spectrum s02 within the join tolerance of A2
    ts = _ts(extra=[{"mz": mz2 * (1 + eps), "h": 4e3, "sn": 50.0, "s": 2, "pid": "A2b"}])
    led = _ledgers_with_mz(ts)
    # s02: one ledger row that matches both stamped peaks -> ambiguous row
    led["s02"] = _rows("s02", "A2", blocked_by="labeled:O/C 1.2>1.0",
                       blocked_reading="C9H9N3 [M-H]- (C9H8N3-), score 0.90, ppm 0.10").assign(mz=mz2 * (1 + eps / 2))
    # s03: two ledger lines (two peak ids) that both match the one stamped peak A3 -> ambiguous peak
    led["s03"] = pd.concat([
        _rows("s03", "A3", blocked_by="labeled:O/C 1.2>1.0",
              blocked_reading="C8H7N3 [M-H]- (C8H6N3-), score 0.95, ppm 0.10").assign(mz=mz3),
        _rows("s03", "A3x", blocked_by="labeled:O/C 1.2>1.0",
              blocked_reading="C8H7N3 [M-H]- (C8H6N3-), score 0.95, ppm 0.10").assign(mz=mz3 * (1 + eps))],
        ignore_index=True)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.n_files_ledger == 2                              # s00, s01 only
    assert "C9H9N3" not in a.best_rejected and "C8H7N3" not in a.best_rejected
    j = hdr["join"]["ledger"]
    assert j["n_rows_ambiguous_ledger_row"] == 1              # the s02 row
    assert j["n_stamped_peaks_ambiguous"] == 1 and j["n_rows_ambiguous_stamped_peak"] == 2    # A3, its two rows
    assert j["tol_ppm"] == UR.LEDGER_JOIN_PPM


def test_not_joined_is_said_never_never_searched():
    ts = _ts().drop(columns="peak_id")
    out, hdr = UR.build(ts, ledgers=_ledgers())               # ledgers without an mz column
    a = out[out.state == "unassigned"].iloc[0]
    assert a.why_formula_search != "never_searched" and a.why_code != "never_searched"
    assert a.t_formula_search == "not run" and a.t_later_passes == "not run"
    assert a.formula_search_join.startswith("not joined: ")
    assert a.not_held_reason.startswith("not joined: ")
    assert a.why_formula_search != "table_absent" and a.why_code != "table_absent"    # the table exists
    assert a.trace_searched == "none"
    assert hdr["n_rows_not_joined"] == 2                    # trace A and the labelled trace C
    j = hdr["join"]["ledger"]
    assert j["method"] == "not joined" and "mz" in j["reason"]


def test_unsearched_rows_are_counted_and_given_no_invented_reason():
    ts = _ts()
    led = {"s00": _rows("s00", "A0", role="unsearched").assign(mz=_mz_of(ts, "A0")),
           "s01": _rows("s01", "A1", role="unsearched").assign(mz=_mz_of(ts, "A1"))}
    for t in (ts, ts.drop(columns="peak_id")):
        out, hdr = UR.build(t, ledgers=led)
        a = out[out.state == "unassigned"].iloc[0]
        assert a.not_held_reason == "not searched: no reason recorded (2 files)"
        assert a.n_files_unsearched == 2 and a.file_roles == "unsearched:2"
        assert a.why_code != "never_searched"
        assert hdr["n_rows_unsearched_only"] == 1 and hdr["join"]["ledger"]["n_rows_unsearched_joined"] == 2


def test_unsearched_rows_of_a_targeted_file_say_outside_its_search_windows():
    ts = _ts()
    led = {sid: _rows(sid, p, role="unsearched", targeted=True, in_target=False, merge_scope=False).assign(
        mz=_mz_of(ts, p)) for sid, p in (("s00", "A0"), ("s01", "A1"))}
    for t in (ts, ts.drop(columns="peak_id")):
        out, _ = UR.build(t, ledgers=led)
        a = out[out.state == "unassigned"].iloc[0]
        assert a.not_held_reason == "targeted file: outside its search windows (2 files)"
        assert "admitted" not in a.not_held_reason


def test_a_trace_with_one_searched_file_is_not_called_unsearched():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    led["s02"] = _rows("s02", "A2", role="unsearched").assign(mz=_mz_of(ts, "A2"))
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.not_held_reason == "none" and a.n_files_unsearched == 1
    assert hdr["n_rows_unsearched_only"] == 0


def test_rebuild_a_finished_run_into_another_folder(tmp_path):
    ts = _ts()
    run = tmp_path / "run"; (run / "tables").mkdir(parents=True); (run / "per_file").mkdir()
    for sid, led in _ledgers_with_mz(ts).items():
        led.to_csv(run / "per_file" / f"{sid}_ledger.csv", index=False)
    ts.drop(columns="peak_id").to_parquet(run / "per_file" / "_batch_ts.parquet")
    (run / "batch_summary.json").write_text(json.dumps({"mass_scale": {"sigma_ppm": 0.3},
                                                        "resolution": {"coef": 3.5e-7, "exponent": 1.5, "offset": 0.0},
                                                        "unassigned_record": {"instrument_class": "orbitrap"}}))
    (run / "tables" / "unassigned_record.json").write_text(json.dumps({"sources": {k: False for k in UR.SOURCES}}))
    before = sorted(p.name for p in (run / "tables").iterdir())
    for into in (run, run / "sub"):
        with pytest.raises(ValueError):
            UR.rebuild(str(run), str(into), log=lambda *a: None)
    hdr = UR.rebuild(str(run), str(tmp_path / "copy"), log=lambda *a: None)
    assert sorted(p.name for p in (run / "tables").iterdir()) == before       # the run folder is not written
    t = pd.read_csv(tmp_path / "copy" / "tables" / "unassigned_record.csv")
    a = t[t.state == "unassigned"].iloc[0]
    assert a.best_rejected.startswith("C12H6NO2S") and hdr["join"]["ledger"]["method"] == "mz"
    h = json.loads((tmp_path / "copy" / "tables" / "unassigned_record.json").read_text())
    assert h["rebuilt_from"]["inputs"]["sigma_ppm"] == 0.3 and h["instrument_class"] == "orbitrap"
    assert h["rebuilt_from"]["inputs"]["resolution"]["coef"] == 3.5e-7
    # the same record as the run itself writes with those inputs
    from peaky.chem.resolution import Resolution
    want, _ = UR.build(ts.drop(columns="peak_id"), ledgers=_ledgers_with_mz(ts), sigma_ppm=0.3, orbitrap=True,
                       resolution=Resolution.from_dict({"coef": 3.5e-7, "exponent": 1.5}),
                       sources=UR.load_sources(str(run / "tables")))
    assert len(t) == len(want) and list(t.best_rejected) == list(want.best_rejected)


# ---- merge scope, loud misses, the tolerance, edge paths -------------------------

def _targeted(sid, pid, mz, in_scope, **kw):
    return _rows(sid, pid, targeted=True, in_target=True, merge_scope=in_scope, **kw).assign(mz=mz)


@pytest.mark.parametrize("drop_pid", [False, True])
def test_a_targeted_files_reading_outside_its_merge_scope_is_not_evidence(drop_pid):
    ts = _ts()
    t = ts.drop(columns="peak_id") if drop_pid else ts
    rej = dict(pass1_outcome="pass1 below-tau: best C6H10O5 [M-H]- raw 0.4 < tau_low 0.7",
               blocked_by="score<min_raw 0.40<0.70 (pass 1)",
               blocked_reading="C6H10O5 [M-H]- (C6H9O5-), score 0.40, ppm -1.10")
    led = {"s00": _targeted("s00", "A0", _mz_of(ts, "A0"), False, **rej)}
    out, hdr = UR.build(t, ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.t_formula_search != "failed" and a.t_later_passes != "failed"
    assert a.best_rejected == "none" and a.n_candidates_rejected == 0
    assert a.n_files_outside_merge_scope == 1
    assert hdr["n_trace_files_outside_merge_scope_not_evidence"] == 1
    # an out-of-scope commit is not a pass either
    led = {"s00": _targeted("s00", "A0", _mz_of(ts, "A0"), False, role="M0")}
    a = UR.build(t, ledgers=led)[0].query("state == 'unassigned'").iloc[0]
    assert a.t_formula_search != "passed" and a.n_file_rows_committed == 0
    # in scope, the same reading is evidence
    led = {"s00": _targeted("s00", "A0", _mz_of(ts, "A0"), True, **rej)}
    a = UR.build(t, ledgers=led)[0].query("state == 'unassigned'").iloc[0]
    assert a.t_formula_search == "failed" and a.best_rejected.startswith("C6H10O5")
    assert a.n_files_outside_merge_scope == 0


def test_ledger_and_series_on_different_axes_is_said_not_joined():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    for d in led.values():
        d["mz"] = d["mz"] * (1 + 0.5e-6)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.why_formula_search != "never_searched" and a.formula_search_join.startswith("not joined: ")
    assert "disagree" in a.formula_search_join
    j = hdr["join"]["ledger"]
    assert j["method"] == "not joined" and "disagree" in j["files_not_joined"]["s00"]
    assert j["n_rows_no_stamped_peak_near"] == 0     # files not joined add nothing to the joined counts


def _with_neighbour():
    """Spectrum s00 holds A0 and a true neighbour 1 ppm above it."""
    ts = _ts()
    m = _mz_of(ts, "A0")
    return _ts(extra=[{"mz": m * (1 + 1e-6), "h": 4e3, "sn": 50.0, "s": 0, "pid": "N0"}]), m


def test_the_join_tolerance_is_pinned():
    ts, m = _with_neighbour()
    led = _ledgers_with_mz(ts)
    led["s00"]["mz"] = m * (1 + 1e-15)          # float noise: still the same centroid
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    j = hdr["join"]["ledger"]
    assert j["n_rows_ambiguous_ledger_row"] == 0    # the 1-ppm neighbour is outside the tolerance
    assert j["n_rows_no_stamped_peak"] == 0         # the noise is inside it
    assert j["n_rows_joined"] == 2 and 0 <= j["max_offset_ppm"] < 1e-6
    a = out.iloc[(out.mz - m).abs().argmin()]
    assert a.n_files_ledger == 2
    # a row 0.5 ppm off its peak is no match (and a lone file of such rows: no join at all)
    led["s00"]["mz"] = m * (1 + 0.5e-6)
    _, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    assert "s00" in hdr["join"]["ledger"]["files_not_joined"]


def test_header_counts_of_the_mz_join():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    led["s02"] = pd.concat([_rows("s02", "A2", role="unexplained").assign(mz=_mz_of(ts, "A2")),
                            _rows("s02", "p0", role="M0").assign(mz=_mz_of(ts, "p0"))] +
                           [_rows("s02", f"q{k}", role="M0").assign(mz=float(ts[ts.sample_item_id == "s02"].mz.iloc[k + 1]))
                            for k in range(9)], ignore_index=True)
    led["s03"] = pd.concat([_rows("s03", "A3", role="unexplained").assign(mz=_mz_of(ts, "A3"))] +
                           [_rows("s03", f"r{k}", role="M0").assign(mz=float(ts[ts.sample_item_id == "s03"].mz.iloc[k]))
                            for k in range(10)] +
                           [_rows("s03", "far", role="unexplained").assign(mz=999.0)], ignore_index=True)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    j = hdr["join"]["ledger"]
    assert j["n_rows_no_stamped_peak"] == 1                 # the row at 999 (1 of 12 in s03: below the miss bar)
    assert j["n_rows_on_peak_outside_record"] == 20         # the ledger ions' own peaks
    assert j["files_not_joined"] == {} and j["n_files_not_joined"] == 0
    assert hdr["n_rows_not_joined"] == 0 and j["max_offset_ppm"] == 0.0


def test_partial_not_joined_states_both_counts():
    ts = _ts()
    led = {"s00": _ledgers()["s00"],                        # no mz column
           "s01": _rows("s01", "p0", role="M0").assign(mz=_mz_of(ts, "p0"))}   # joined, no row on trace A
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.not_held_reason.startswith("not joined in 1 spectra")
    assert "1 joined spectra hold the peak with no ledger row" in a.not_held_reason
    assert a.formula_search_join == a.not_held_reason and a.trace_searched == "none"
    assert a.t_formula_search == "not run" and a.why_formula_search not in ("table_absent", "never_searched")
    j = hdr["join"]["ledger"]
    assert set(j["files_not_joined"]) == {"s00"} and "mz" in j["files_not_joined"]["s00"]
    assert hdr["n_rows_not_joined"] == 2                    # trace A and the labelled trace C


def test_series_with_peak_id_and_ledgers_with_mz_only_join_by_mz():
    ts = _ts()
    led = {k: v.drop(columns="peak_id") for k, v in _ledgers_with_mz(ts).items()}
    out, hdr = UR.build(ts, ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.n_files_ledger == 2 and a.best_rejected.startswith("C12H6NO2S")
    assert hdr["join"]["ledger"]["method"] == "mz"


def test_a_ledger_without_role_is_skipped_and_counted():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    led["s00"] = led["s00"].drop(columns="role")
    for t in (ts, ts.drop(columns="peak_id")):
        out, hdr = UR.build(t, ledgers=led)
        j = hdr["join"]["ledger"]
        assert "role" in j["files_not_joined"]["s00"]
        assert out[out.state == "unassigned"].iloc[0].n_files_ledger == 1


def test_two_float_noise_copies_of_one_ledger_row_are_one_line():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    d = led["s00"].drop(columns="peak_id")
    led["s00"] = pd.concat([d, d.assign(mz=d["mz"] * (1 + 1e-15))], ignore_index=True)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    assert hdr["join"]["ledger"]["n_stamped_peaks_ambiguous"] == 0
    assert out[out.state == "unassigned"].iloc[0].n_files_ledger == 2


def _ladder(ts, sid, n):
    """`n` ledger rows on the ledger ions' own peaks of spectrum `sid` (role M0)."""
    d = ts[(ts.sample_item_id == sid) & (ts.role == "M0")].head(n)
    return pd.concat([_rows(sid, p, role="M0").assign(mz=m) for p, m in zip(d.peak_id, d.mz)], ignore_index=True)


def test_rows_of_a_window_the_stamp_lacks_do_not_unjoin_the_ledger():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    far = pd.concat([_rows("s00", f"w{k}", role="unsearched").assign(mz=400.0 + 0.1 * k) for k in range(5)])
    led["s00"] = pd.concat([led["s00"], _ladder(ts, "s00", 14), far], ignore_index=True)   # 15 of 20 rows match
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    j = hdr["join"]["ledger"]
    assert j["files_not_joined"] == {} and j["n_rows_no_stamped_peak"] == 5 and j["n_rows_no_stamped_peak_near"] == 0
    assert out[out.state == "unassigned"].iloc[0].n_files_ledger == 2


# ---- far axis shifts, pinned constants, counters, rebuild guard ------------------

def _shift(led, ppm):
    return led.assign(mz=led["mz"] * (1 + ppm * 1e-6))


@pytest.mark.parametrize("ppm", [8.0, 20.0])
def test_a_file_shifted_far_off_the_axis_is_refused_and_joins_nothing(ppm):
    ts = _ts()
    led = _ledgers_with_mz(ts)
    led["s02"] = _shift(pd.concat([_rows("s02", "A2", role="unexplained", blocked_by="labeled:O/C 1.2>1.0",
                                         blocked_reading="C9H9N3 [M-H]- (C9H8N3-), score 0.90, ppm 0.10").assign(
        mz=_mz_of(ts, "A2")), _ladder(ts, "s02", 19)], ignore_index=True), ppm)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    j = hdr["join"]["ledger"]
    assert "too few of its rows match a stamped peak" in j["files_not_joined"]["s02"]
    a = out[out.state == "unassigned"].iloc[0]
    assert "C9H9N3" not in a.best_rejected and a.n_files_ledger == 2
    assert "not joined in 1 spectra" in a.formula_search_join


def test_every_file_shifted_far_off_the_axis_is_said_not_joined():
    ts = _ts()
    led = {k: _shift(pd.concat([v, _ladder(ts, k, 19)], ignore_index=True), 8.0)
           for k, v in _ledgers_with_mz(ts).items()}
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    j = hdr["join"]["ledger"]
    assert j["method"] == "not joined" and j["n_rows_joined"] == 0 and len(j["files_not_joined"]) == 2
    a = out[out.state == "unassigned"].iloc[0]
    assert a.why_formula_search != "never_searched" and a.not_held_reason.startswith("not joined")


def _near_miss_ledger(ts, n_off, ppm):
    """20 rows on spectrum s00's ledger-ion peaks, `n_off` of them moved `ppm` off their peak."""
    d = _ladder(ts, "s00", 20)
    d.loc[d.index[:n_off], "mz"] = d["mz"].iloc[:n_off] * (1 + ppm * 1e-6)
    return {"s00": d, "s01": _ledgers_with_mz(ts)["s01"]}


def test_the_axis_disagreement_share_and_probe_are_pinned():
    ts = _ts().drop(columns="peak_id")
    tsp = _ts()
    def refused(n_off, ppm):
        _, hdr = UR.build(ts, ledgers=_near_miss_ledger(tsp, n_off, ppm))
        return "s00" in hdr["join"]["ledger"]["files_not_joined"]
    assert not refused(2, 3.0)          # 10 %: not above the bar (the bar is ">")
    assert refused(3, 3.0)              # 15 % just off (3 ppm, inside the 5-ppm probe)
    assert not refused(1, 3.0)          # 5 %
    assert not refused(3, 20.0)         # 20 ppm off is no "just off" (outside the probe), and 85 % still match
    _, hdr = UR.build(ts, ledgers=_near_miss_ledger(tsp, 2, 3.0))
    assert hdr["join"]["ledger"]["n_rows_no_stamped_peak_near"] == 2


def test_a_partly_joined_trace_says_where_it_was_not_joined():
    ts = _ts()
    led = _ledgers_with_mz(ts)
    led["s02"] = _rows("s02", "A2", role="unexplained")            # no mz column
    out, _ = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    a = out[out.state == "unassigned"].iloc[0]
    assert a.n_files_ledger == 2
    assert a.formula_search_join == ("m/z within 0.1 ppm; not joined in 1 spectra (the series has no peak_id and "
                                     "the ledger no mz column)")


def _pid_at(ts, sid, mz):
    d = ts[(ts.sample_item_id == sid)]
    return d.peak_id.iloc[int((d.mz - mz).abs().argmin())]


@pytest.mark.parametrize("drop_pid", [False, True])
def test_out_of_scope_counters(drop_pid):
    ts = _ts()
    t = ts.drop(columns="peak_id") if drop_pid else ts
    c0 = _pid_at(ts, "s00", 250.25)
    led = {"s00": pd.concat([_targeted("s00", "A0", _mz_of(ts, "A0"), False, role="unexplained"),
                             _targeted("s00", c0, _mz_of(ts, c0), False, role="unexplained")], ignore_index=True),
           "s01": _targeted("s01", "A1", _mz_of(ts, "A1"), False, role="unexplained")}
    out, hdr = UR.build(t, ledgers=led)
    assert hdr["n_trace_files_outside_merge_scope_not_evidence"] == 3      # (A, s00), (C, s00), (A, s01)
    assert hdr["n_distinct_files_outside_merge_scope"] == 2
    assert hdr["join"]["ledger"]["n_rows_outside_merge_scope_joined"] == 3
    assert out[out.state == "unassigned"].iloc[0].n_files_outside_merge_scope == 2


@pytest.mark.parametrize("drop_pid", [False, True])
def test_a_file_with_an_in_scope_row_of_the_trace_is_not_counted_out_of_scope(drop_pid):
    ts = _ts()
    m = _mz_of(ts, "A0")
    ts = _ts(extra=[{"mz": m * (1 + 0.3e-6), "h": 4e3, "sn": 50.0, "s": 0, "pid": "A0b"}])   # same trace, own peak
    t = ts.drop(columns="peak_id") if drop_pid else ts
    led = {"s00": pd.concat([_targeted("s00", "A0", m, True, role="unexplained",
                                       pass1_outcome="pass1 no-grid: no CHO/CHON grid formula"),
                             _targeted("s00", "A0b", m * (1 + 0.3e-6), False, role="unexplained")], ignore_index=True)}
    out, _ = UR.build(t, ledgers=led)
    a = out.iloc[(out.mz - m).abs().argmin()]
    assert a.n_files_ledger == 1 and a.n_files_outside_merge_scope == 0 and a.t_formula_search == "failed"


def test_two_ledger_lines_without_peak_ids_on_one_peak_are_ambiguous():
    ts = _ts()
    m = _mz_of(ts, "A0")
    led = _ledgers_with_mz(ts)
    d = led["s00"].drop(columns="peak_id")
    led["s00"] = pd.concat([d, d.assign(mz=m * (1 + UR.LEDGER_JOIN_PPM * 0.5e-6))], ignore_index=True)
    out, hdr = UR.build(ts.drop(columns="peak_id"), ledgers=led)
    assert hdr["join"]["ledger"]["n_stamped_peaks_ambiguous"] == 1
    assert out[out.state == "unassigned"].iloc[0].n_files_ledger == 1


@pytest.mark.parametrize("cols", [{"targeted": True}, {"targeted": True, "in_target": True}])
def test_search_windows_are_claimed_only_where_the_ledger_says_so(cols):
    ts = _ts()
    led = {sid: _rows(sid, p, role="unsearched", **cols).assign(mz=_mz_of(ts, p)) for sid, p in (("s00", "A0"),)}
    a = UR.build(ts, ledgers=led)[0].query("state == 'unassigned'").iloc[0]
    assert a.not_held_reason == "not searched: no reason recorded (1 files)"


def test_an_unsearched_row_is_no_reading_whatever_it_carries():
    ts = _ts()
    led = {"s00": _rows("s00", "A0", role="unsearched", blocked_by="labeled:O/C 1.2>1.0",
                        blocked_reading="C9H9N3 [M-H]- (C9H8N3-), score 0.90, ppm 0.10",
                        alternatives=json.dumps([{"formula": "C6H10O5", "adduct": "[M-H]-"}])).assign(mz=_mz_of(ts, "A0"))}
    for t in (ts, ts.drop(columns="peak_id")):
        a = UR.build(t, ledgers=led)[0].query("state == 'unassigned'").iloc[0]
        assert a.t_later_passes != "failed" and a.n_candidates_rejected == 0 and a.best_rejected == "none"


def _run_folder(tmp_path, ts, header):
    run = tmp_path / "run"; (run / "tables").mkdir(parents=True); (run / "per_file").mkdir()
    for sid, led in _ledgers_with_mz(ts).items():
        led.to_csv(run / "per_file" / f"{sid}_ledger.csv", index=False)
    ts.drop(columns="peak_id").to_parquet(run / "per_file" / "_batch_ts.parquet")
    if header is not None:
        (run / "tables" / "unassigned_record.json").write_text(json.dumps(header))
    return run


def test_rebuild_refuses_a_folder_without_the_runs_tables(tmp_path):
    ts = _ts()
    for header in (None, {"sources": {"unidentified": True, "nonanalyte_ions": False}}):
        run = _run_folder(tmp_path, ts, header)
        with pytest.raises(UR.MissingTables, match="allow-missing-tables"):
            UR.rebuild(str(run), str(tmp_path / "copy"), log=lambda *a: None)
        assert not (tmp_path / "copy" / "tables" / "unassigned_record.csv").exists()
        hdr = UR.rebuild(str(run), str(tmp_path / "copy"), log=lambda *a: None, allow_missing_tables=True)
        assert hdr["rebuilt_from"]["missing_tables"]
        import shutil
        shutil.rmtree(tmp_path / "run"); shutil.rmtree(tmp_path / "copy")
    # the run's own tables present: no refusal
    run = _run_folder(tmp_path, ts, {"sources": {"unidentified": True}})
    pd.DataFrame({"mz": [999.0], "mz_corrected": [999.0]}).to_csv(run / "tables" / "unidentified.csv", index=False)
    assert UR.rebuild(str(run), str(tmp_path / "copy"), log=lambda *a: None)["ran"]
