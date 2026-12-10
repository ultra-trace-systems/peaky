"""The run-key stamp (S6) and its legacy key (reporting.run_identity's own, imported)."""
from __future__ import annotations

import json

from peaky.batch import halclusters as HC
from peaky.reporting import run_identity as RI

MANIFESTS = [
    {"created_utc": "2026-01-02T03:04:05Z", "code": {"package_version": "0.10.0", "git": {"commit": "abc"}},
     "input": {"batch": "urea-like", "tier_calibration": "x", "ts_parquet": "y"}, "config": {"a": 1}},
    {"created_utc": "2026-02-03T04:05:06Z", "code": {"package_version": "0.11.0"}, "input": {}, "config": None},
    {"created_utc": None, "code": {}, "input": {"run_key": "zz", "files": ["f1", "f2"]}, "config": {"b": [1, 2]}},
]
#: the keys `peaky run-key` derives for these manifests (computed once with reporting.run_identity)
EXPECTED = ["L1:b54a90f76b6198308cd42a599f86f22ba10828752f93d46678ddbe84ccef2dd0",
            "L1:605d3429399381e0658681200a77dc4702b73c89ab5926e963337d7723804223",
            "L1:89d5429ddbf78caf2c20f7b1648147af891b6ab6ddcaab0a1cd93be5be70cd99"]


def test_legacy_key_port_is_byte_identical():
    for m, k in zip(MANIFESTS, EXPECTED):
        assert HC.legacy_key(m) == RI.legacy_key(m) == k


def _sidecar(d):
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (d / "tables" / "hc0_verdicts.json").write_text(json.dumps({"interface": "hc0-level/3", "run_key": None}))


def test_stamp_fills_the_key_once_a_manifest_exists(tmp_path):
    _sidecar(tmp_path)
    assert HC.stamp_run_key(str(tmp_path)) is None
    assert json.loads((tmp_path / "tables" / "hc0_verdicts.json").read_text())["run_key"] is None
    (tmp_path / "run_manifest.json").write_text(json.dumps(MANIFESTS[0]))
    assert HC.stamp_run_key(str(tmp_path)) == EXPECTED[0] == RI.run_key(str(tmp_path))
    assert json.loads((tmp_path / "tables" / "hc0_verdicts.json").read_text())["run_key"] == EXPECTED[0]


def test_stamp_is_a_noop_without_a_sidecar(tmp_path):
    (tmp_path / "run_manifest.json").write_text(json.dumps(MANIFESTS[0]))
    assert HC.stamp_run_key(str(tmp_path)) is None
    assert not (tmp_path / "tables").exists()


def test_stamp_follows_run_identity_when_present(tmp_path):
    _sidecar(tmp_path)
    (tmp_path / "run_manifest.json").write_text(json.dumps(MANIFESTS[0]))
    (tmp_path / "run_identity.json").write_text(json.dumps({"schema": 1, "run_key": "k" * 64}))
    assert HC.stamp_run_key(str(tmp_path)) == "k" * 64 == RI.run_key(str(tmp_path))


def test_stamp_is_best_effort(tmp_path):
    _sidecar(tmp_path)
    (tmp_path / "run_manifest.json").write_text("{not json")
    seen = []
    assert HC.stamp_run_key(str(tmp_path), log=seen.append) is None and seen


def test_both_pipeline_entry_points_stamp_after_record_run():
    """S6 runs in run_batch and in run_pooled_batches, each right after its PV.record_run call (full replay goes
    through PL.run_batch)."""
    import ast
    import inspect
    import textwrap
    from peaky import pipeline as PL
    for fn in (PL.run_batch, PL.run_pooled_batches):
        body = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0].body
        calls = [ast.unparse(n.value.func) for n in body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
        assert "PV.record_run" in calls and "HC.stamp_run_key" in calls, fn.__name__
        assert calls.index("HC.stamp_run_key") == calls.index("PV.record_run") + 1, (fn.__name__, calls)


def test_the_stamp_reads_run_identitys_own_legacy_key():
    """The stamp derives the key with reporting.run_identity's own function and excluded keys (an import, not a
    copy), so an edit there can never leave every in-run sidecar keyed differently from `peaky run-key`."""
    assert HC.legacy_key is RI.legacy_key
    assert HC.LEGACY_INPUT_EXCLUDED is RI.LEGACY_INPUT_EXCLUDED
