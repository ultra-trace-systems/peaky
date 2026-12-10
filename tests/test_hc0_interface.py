"""The writer of hc0-level/3 (a superset of hc0-level/2): exact columns and keys, booleans, blank unpinned
counts, the is_target_b => SP2 assertion, g6 from G6_PASSED, and a vendored hc0-level/2 consumer (the levels
consumer of an earlier base, sha256 pinned) reading what the writer writes."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from peaky.batch import halclusters as HC
from tests.test_halclusters import BIOCIDE_CL2_LIKE, NALED_LIKE, R, _row, ion_mz, series

VENDORED = os.path.join(os.path.dirname(__file__), "fixtures", "hc0", "consumer_v2.py")
VENDORED_SHA256 = "493d8a7ee4a5183f351ce62da27c1c4fc91d938fac958a97e3a50df6295cebab"


def _consumer():
    with open(VENDORED, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == VENDORED_SHA256
    spec = importlib.util.spec_from_file_location("hc0_consumer_v2", VENDORED)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ref_ok():
    lines = pd.DataFrame(dict(mz=[100.0 + i for i in range(40)], n_null=22, null_req_Cl=0, null_req_Br=0,
                              null_req_S=0, null_req_Si=0, null_sp2=0, null_sp2_cl=0, null_sp2_br=0, null_target=0,
                              carry_Cl=True, carry_Br=False, carry_S=False, carry_Si=False, carry_hal2=False))
    pairs = pd.DataFrame(dict(mz1=[1.0], mz2=[61.032363], same_trials=[4000], same_hits=[0], indep_trials=[9000],
                              indep_hits=[0]))
    return HC.Reference(sets=[HC.RefSet("ref", ("r1",), lines, pairs, switches=HC.switches({}))], sha256="ab" * 32)


def _write(tmp_path, interface=HC.INTERFACE, f=BIOCIDE_CL2_LIKE, nf="C11H17Cl2NOS", g6=None, run_key="L1:x"):
    t = HC.build_table(series([(f, 200, ())]), [ion_mz(f)], resolution=R)
    M = pd.DataFrame([_row(ion_mz(f), nf, "[M+H]+")])
    ref = _ref_ok()
    own = HC.set_from_table("own", ["s1"], t, M)
    basis = HC.combine(ref, own, HC.switches({}))
    nul = HC.nulls(basis)
    ev, det = HC.row_evidence(t, M)
    d = tmp_path / ("v3" if interface == HC.INTERFACE else "v2")
    side = HC.write_interface(str(d), t, ev, nul, builder="retro", run_key=run_key, token=HC.run_token(str(d)),
                              reference=ref, live=HC.switches({}), interface=interface, g6=g6)
    HC.write_records(str(d), t, det, nul, live=HC.switches({}), basis=basis)
    return d, side


def test_v3_columns_and_keys_exact(tmp_path):
    d, side = _write(tmp_path)
    assert list(side) == HC.SIDE_KEYS
    assert list(pd.read_csv(d / "hc0_verdicts.csv").columns) == HC.LINE_COLS
    assert list(pd.read_csv(d / "hc0_row_evidence.csv").columns) == HC.ROW_COLS
    assert HC.LINE_COLS[:len(HC.LINE_COLS_V2)] == HC.LINE_COLS_V2 and HC.ROW_COLS[:8] == HC.ROW_COLS_V2
    assert set(side["route_null"]) == {"SP2_Cl", "SP2_Br", "V4"}
    assert set(side["row_null"]) == {"Cl", "S", "Si", "Br"}
    assert set(side["row_null"]["Cl"]) == {"a_class", "r_class", "r_tw"}
    assert side["row_null_reading"] == "a_class" == HC.ROW_NULL_READING_DEFAULT
    assert side["interface"] == "hc0-level/3" and side["untestable_as_pass"] is True
    assert side["hc0_version"] == f"{HC.__version__}+ref:{'ab' * 6}"
    assert side["switches"] == {"gate_area": "1", "vk": "0", "tier": "0", "assoc": "0"}
    assert side["run_token"] == HC.run_token(str(d)) and len(side["run_token"]) == 16
    v4 = side["route_null"]["V4"]
    assert set(v4["n_indep"]) == {"trials", "hits", "ub95"} and set(v4["per_pair"]) == {"pairs", "hits", "ub95"}
    sp = side["route_null"]["SP2_Cl"]
    assert set(sp["secondary"]) == {"trials", "hits", "ub95"} and set(sp["per_line"]) == {"lines", "hits", "ub95"}
    for f in ("hc0_detail.csv", "hc0_row_detail.csv", "hc0_null_detail.csv"):
        assert (d / f).is_file()


def test_v3_booleans_and_blank_unpinned(tmp_path):
    d, _ = _write(tmp_path)
    raw = pd.read_csv(d / "hc0_verdicts.csv", dtype=str, keep_default_na=False)
    for c in ("req_Cl", "req_Br", "lighter_sibling", "testable6", "is_target_b", "hal_separable", "sp2"):
        assert set(raw[c]) <= {"True", "False"}
    assert raw["n_Br"].iloc[0] == "" and raw["n_Cl"].iloc[0] == "2"
    ev = pd.read_csv(d / "hc0_row_evidence.csv", dtype=str, keep_default_na=False)
    assert ev["usable"].iloc[0] == "Cl" and ev["own_pass"].iloc[0] == "True" and ev["routes"].iloc[0] == "Cl:SP2"


def test_v2_subset_written_exactly(tmp_path):
    d, side = _write(tmp_path, interface=HC.INTERFACE_V2)
    assert list(side) == HC.SIDE_KEYS_V2 and side["interface"] == "hc0-level/2"
    assert list(pd.read_csv(d / "hc0_verdicts.csv").columns) == HC.LINE_COLS_V2
    assert list(pd.read_csv(d / "hc0_row_evidence.csv").columns) == HC.ROW_COLS_V2
    assert set(side["target_null"]) == {"trials", "hits", "ub95"}


def test_v3_is_a_superset_of_v2(tmp_path):
    d3, s3 = _write(tmp_path)
    d2, s2 = _write(tmp_path, interface=HC.INTERFACE_V2)
    for k in HC.SIDE_KEYS_V2:
        if k in ("interface", "run_key", "row_level_ub95"):
            continue
        if isinstance(s2[k], dict):
            assert {a: s3[k][a] for a in s2[k]} == s2[k]             # /3 carries every /2 field, plus records
        else:
            assert s3[k] == s2[k]
    assert {a: (1.0 if v is None else v) for a, v in s3["row_level_ub95"].items()} == s2["row_level_ub95"]
    a = pd.read_csv(d3 / "hc0_verdicts.csv", dtype=str, keep_default_na=False)
    b = pd.read_csv(d2 / "hc0_verdicts.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(a[HC.LINE_COLS_V2], b)


def test_vendored_v2_consumer_reads_the_writer(tmp_path):
    hc0 = _consumer()
    d, _ = _write(tmp_path, interface=HC.INTERFACE_V2, g6="passed")
    T = hc0.load(None, "L1:x", table_dir=str(d))
    assert T.refusal() == ""
    op, tag = hc0.open_row(T, mz=ion_mz(BIOCIDE_CL2_LIKE), neutral="C11H17Cl2NOS", adduct="[M+H]+",
                           ion_counts={"C": 11, "H": 18, "Cl": 2, "N": 1, "O": 1, "S": 1},
                           neutral_counts={"C": 11, "H": 17, "Cl": 2, "N": 1, "O": 1, "S": 1})
    assert tag == "" and op.els == (("Cl", 2),)
    with pytest.raises(hc0.HC0Error):
        hc0.load(None, "L1:other", table_dir=str(d))
    op, tag = hc0.open_row(T, mz=ion_mz(BIOCIDE_CL2_LIKE) + 0.02, neutral="C11H17Cl2NOS", adduct="[M+H]+",
                           ion_counts={"Cl": 2}, neutral_counts={"Cl": 2, "C": 11})
    assert op is None                                              # nothing opens off the line (a decoy offset)


def test_v3_loads_where_the_consumer_knows_it(tmp_path):
    """A /3 sidecar is refused by the /2-only consumer; read as /2 (interface string only) it opens the same."""
    hc0 = _consumer()
    d, _ = _write(tmp_path, g6="passed")
    with pytest.raises(hc0.HC0Error, match="interface"):
        hc0.load(None, "L1:x", table_dir=str(d))
    side = json.loads((d / "hc0_verdicts.json").read_text())
    side["interface"] = "hc0-level/2"
    (d / "hc0_verdicts.json").write_text(json.dumps(side))
    T = hc0.load(None, "L1:x", table_dir=str(d))
    op, tag = hc0.open_row(T, mz=ion_mz(BIOCIDE_CL2_LIKE), neutral="C11H17Cl2NOS", adduct="[M+H]+",
                           ion_counts={"C": 11, "H": 18, "Cl": 2, "N": 1, "O": 1, "S": 1},
                           neutral_counts={"C": 11, "H": 17, "Cl": 2, "N": 1, "O": 1, "S": 1})
    assert tag == "" and op.els == (("Cl", 2),)
    from peaky.assignment.levels import hc0 as live
    if "hc0-level/3" in getattr(live, "INTERFACES", ()):
        side["interface"] = "hc0-level/3"
        (d / "hc0_verdicts.json").write_text(json.dumps(side))
        assert live.load(None, "L1:x", table_dir=str(d)) is not None


def test_t16i_writer_asserts_target_implies_sp2(tmp_path):
    t = HC.build_table(series([(NALED_LIKE, 60, ())]), [ion_mz(NALED_LIKE)], resolution=R)
    assert bool(t.lines["is_target_b"].iloc[0]) and bool(t.lines["sp2"].iloc[0])
    t.lines.loc[0, "sp2"] = False
    with pytest.raises(HC.HC0Error, match="is_target_b without SP2"):
        HC.interface_lines(t)


def test_g6_passed_only_for_an_exact_version_and_switch_entry(monkeypatch):
    live = HC.switches({})
    assert HC.g6_status(live) == HC.g6_status(live, basis="carried") == "not run"
    monkeypatch.setitem(HC.G6_PASSED, HC.__version__, dict(live))
    assert HC.g6_status(live, basis="carried") == "passed"
    assert HC.g6_status(live, basis="own") == "refused: no reference set"         # own trials only
    assert HC.g6_status(dict(live, tier="1"), basis="carried") == "not run"
    assert HC.g6_status(live, version="9.9.9", basis="carried") == "not run"


def test_switch_defaults_and_explicit_values():
    assert HC.__version__ == "1.2.2"
    assert HC.switches({}) == {"gate_area": "1", "vk": "0", "tier": "0", "assoc": "0"}
    assert HC.switches({"PEAKY_HC0_ASSOC": "1", "PEAKY_POOL_GATE_AREA": "0"})["assoc"] == "1"
    with pytest.raises(ValueError, match="'0' or '1'"):
        HC.switches({"PEAKY_HC0_TIER": "yes"})
    assert HC.ROW_NULL_READING_DEFAULT == "a_class"


def test_lines_carrying_and_in_run_write(tmp_path, monkeypatch):
    monkeypatch.delenv("PEAKY_HC0_REFERENCE", raising=False)
    t = HC.build_table(series([(BIOCIDE_CL2_LIKE, 200, ())]), [ion_mz(BIOCIDE_CL2_LIKE)], resolution=R)
    out = HC.write_in_run(str(tmp_path), t, pd.DataFrame([_row(ion_mz(BIOCIDE_CL2_LIKE), "C11H17Cl2NOS", "[M+H]+")]),
                          sample_ids=["s1"], log=lambda *_: None)
    side = json.loads((tmp_path / "tables" / "hc0_verdicts.json").read_text())
    assert side["builder"] == "in-run" and side["run_key"] is None and side["g6"] == "not run"
    assert side["lines_carrying"]["Cl"] == 1 and side["row_null_basis"]["set"] == "own"
    assert side["run_token"] == HC.run_token(str(tmp_path))
    assert out["basis"].pattern == "own"


# the hc0-level/3 field lists, literal (the levels/hc0.py docstring is the field list; /3 = /2 + its additions).
# Pinned here rather than read from the writer's own constants, so a field the writer drops fails this test.
V2_SIDE_KEYS = ["interface", "hc0_version", "run_key", "builder", "untestable_as_pass", "g6", "row_level_ub95",
                "target_null", "lines_carrying"]
V3_SIDE_KEYS = V2_SIDE_KEYS + ["route_null", "row_null", "row_null_reading", "row_null_basis", "reference",
                               "switches", "run_token"]
V2_LINE_COLS = ["line_mz", "n20", "req_Cl", "n_Cl", "req_Br", "n_Br", "req_S", "n_S", "req_Si", "n_Si", "child_of",
                "lighter_sibling", "testable6", "p6", "gate_verdict", "null_req_Cl", "null_req_Br", "null_req_S",
                "null_req_Si", "is_target_b", "hal_separable"]
V3_LINE_COLS = V2_LINE_COLS + ["n_null", "sp2", "v4_partner", "associated_with"]
V2_ROW_COLS = ["line_mz", "neutral_formula", "adduct", "own_pass", "own_m2_testable", "c_v", "c_vi", "usable"]
V3_ROW_COLS = V2_ROW_COLS + ["routes"]


def test_v3_written_columns_and_keys_are_the_literal_field_lists(tmp_path):
    d, side = _write(tmp_path)
    assert list(side) == V3_SIDE_KEYS
    assert list(pd.read_csv(d / "hc0_verdicts.csv").columns) == V3_LINE_COLS
    assert list(pd.read_csv(d / "hc0_row_evidence.csv").columns) == V3_ROW_COLS
    d2, side2 = _write(tmp_path, interface="hc0-level/2")
    assert list(side2) == V2_SIDE_KEYS
    assert list(pd.read_csv(d2 / "hc0_verdicts.csv").columns) == V2_LINE_COLS
    assert list(pd.read_csv(d2 / "hc0_row_evidence.csv").columns) == V2_ROW_COLS
