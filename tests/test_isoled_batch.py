"""The isotope-led search through assign_batch.run (offline: the scorer and the server are stand-ins, as in
test_axis_bound_wiring): with $PEAKY_ISOTOPE_LED unset or "0" the run writes the same files with the same bytes
(batch_summary.json apart from its run time), with it "1" it only adds -- record columns and its own tables; the merged
ledger, the level tables and batch_summary keep their bytes. Synthetic data."""
from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from peaky.assignment import assign as A
from peaky.assignment import ledger as L
from peaky.batch import assign_batch as AB
from peaky.batch import isoled as IL
from peaky.chem import chemistry as C
from peaky.io import io_mascope as IO

ROWS = [("C10H16O4", "[M-H]-"), ("C9H14O4", "[M-H]-"), ("C8H12O4", "[M-H]-"), ("C20H32O10", "[M-H]-")]
ICL2 = C.ion_mass("Cl2I", -1)
D37 = IL.SPACING["Cl"]


def _batch(out, monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv(IL.SWITCH_ENV, raising=False)
    else:
        monkeypatch.setenv(IL.SWITCH_ENV, env_value)
    n = 6
    t0 = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
    rng = np.random.default_rng(3)
    rows = []
    for k in range(n):
        base = dict(sample_item_id=f"s{k}", sample_item_name=f"n{k}", datetime_utc=t0 + pd.Timedelta(hours=k))
        for j, (nn, a) in enumerate(ROWS):
            rows.append(dict(base, mz=float(C.ion_mz(nn, a)), height=float(2e4 + 1e3 * k + 10 * j), signal_to_noise=500.0))
        for j in range(20):
            rows.append(dict(base, mz=350.0 + j, height=500.0, signal_to_noise=20.0))
        h = float(3e4 * (1 + 0.3 * rng.standard_normal()) ** 2 + 1e3)        # an unassigned ICl2- line + its 37Cl
        rows.append(dict(base, mz=ICL2, height=h, signal_to_noise=h / 10))
        rows.append(dict(base, mz=ICL2 + D37, height=h * 2 * IL.PER_ATOM["Cl"], signal_to_noise=h * 0.064))
    ts = pd.DataFrame(rows)

    def fake_assign(sid, context="ambient-air", **kw):
        led = L.new_ledger(pd.DataFrame([{"peak_id": f"p{i}", "mz": C.ion_mz(nn, a), "height": 1e4}
                                         for i, (nn, a) in enumerate(ROWS)]))
        for i, (nn, a) in enumerate(ROWS):
            L.commit_assignment(led, f"p{i}", neutral_formula=nn, adduct=a, ion_formula=AB._ion_key(nn, a),
                                ion_score=0.88, compound_score=0.88, ppm_error=0.3, pass_no=1, method="cheminfo+grid",
                                confidence="Good", commentary="x")
            led.loc[led["peak_id"] == f"p{i}", "tier"] = "Assigned"
        led["below_assignability"] = False
        return {"ledger": led, "stats": {"noise_edge_cps": 4.0, "height_gate_cps": 10.0},
                "plausibility_audit": [], "summaries": {}, "problems": []}

    monkeypatch.setattr(IO, "connect", lambda *a, **k: "CLIENT")
    monkeypatch.setattr(IO, "fetch_peaks", lambda client, sid, use_cache=True: pd.DataFrame(
        {"peak_id": ["A"], "mz": [300.1], "height": [1.0e5]}))
    monkeypatch.setattr(IO, "estimate_offset", lambda raw: 0.0)
    monkeypatch.setattr(A, "run", fake_assign)
    AB.run(peaks=ts, ts_peaks=ts, reagent="NO3", batch="test batch", out_dir=str(out), k_min=n, k_max=n,
           min_gain=0.0, n_jobs=1, residual=False, resolving_power=120000, log=lambda *a: None)


def _tree(root) -> dict:
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = p
    return out


def _sha(p) -> str:
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _untimed(x):
    """A JSON record without its per-run fields: wall-clock (elapsed_s; the selection's measured `wall` estimate)
    and the HC0 sidecar's run identity (run_token, new on every run)."""
    if isinstance(x, dict):
        return {k: _untimed(v) for k, v in x.items() if k not in ("elapsed_s", "wall", "run_token")}
    if isinstance(x, list):
        return [_untimed(v) for v in x]
    return x


def _summary(p) -> dict:
    return _untimed(json.load(open(p)))


#: the JSON files that carry per-run fields (compared without them)
PER_RUN_JSON = ("batch_summary.json", os.path.join("tables", "hc0_verdicts.json"))


def test_switch_off_is_the_same_run_and_on_only_adds(tmp_path, monkeypatch):
    runs = {}
    for name, val in (("unset", None), ("zero", "0"), ("on", "1")):
        out = tmp_path / name
        out.mkdir()
        _batch(out, monkeypatch, val)
        runs[name] = _tree(out)
    off, zero, on = runs["unset"], runs["zero"], runs["on"]
    # off: "0" and unset write the same files with the same bytes (batch_summary apart from its run time)
    assert set(off) == set(zero)
    for rel in off:
        if rel in PER_RUN_JSON:
            assert _summary(off[rel]) == _summary(zero[rel]), rel
        else:
            assert _sha(off[rel]) == _sha(zero[rel]), rel
    assert "isotope_led" not in json.load(open(off["batch_summary.json"]))
    assert not any("isotope_led" in rel for rel in off)
    # on: the same files plus the stage's own tables; the record is the only file the off run wrote that changes:
    # the merged ledger, the level tables and batch_summary are untouched
    added = set(on) - set(off)
    assert added == {os.path.join("tables", f) for f in ("isotope_led.csv", "isotope_led.json",
                                                         "isotope_led_decoys.csv")}
    rec = os.path.join("tables", "unassigned_record.csv")
    changed = {rel for rel in off if rel not in PER_RUN_JSON and _sha(off[rel]) != _sha(on[rel])}
    assert changed == {rec}
    assert _sha(off["merged_ledger.csv"]) == _sha(on["merged_ledger.csv"])
    for rel in PER_RUN_JSON:
        assert _summary(off[rel]) == _summary(on[rel]), rel
    # the record: every old field's text unchanged, the isotope-led columns after them; ICl2- read
    r0 = list(csv.reader(open(off[rec], newline="")))
    r1 = list(csv.reader(open(on[rec], newline="")))
    assert [x[:len(r0[0])] for x in r1] == r0 and r1[0][len(r0[0]):] == IL.NEW_COLUMNS
    t = pd.read_csv(on[os.path.join("tables", "isotope_led.csv")])
    hit = t[(t["mz"] - ICL2).abs() < 1e-3]
    assert len(hit) == 1 and hit.iloc[0]["iso_led_formulas"].startswith("Cl2I-")
    # the batch's own mass window there does not separate 37Cl from 81Br: both searched, at most `several`
    assert hit.iloc[0]["iso_led_element"].startswith("37Cl")
    assert hit.iloc[0]["iso_led_outcome"] in ("single_formula", "candidate", "several")


def test_a_bad_switch_value_stops_the_run_before_any_work(tmp_path, monkeypatch):
    def no_work(*a, **k):
        raise AssertionError("the run started work")
    monkeypatch.setattr(IO, "connect", no_work)
    monkeypatch.setattr(A, "run", no_work)
    monkeypatch.setenv(IL.SWITCH_ENV, "yes")
    ts = pd.DataFrame({"sample_item_id": ["s0"], "datetime_utc": [pd.Timestamp("2025-10-01", tz="UTC")],
                       "mz": [100.0], "height": [1.0], "signal_to_noise": [10.0]})
    with pytest.raises(ValueError, match=IL.SWITCH_ENV):
        AB.run(peaks=ts, ts_peaks=ts, reagent="NO3", batch="test batch", out_dir=str(tmp_path), n_jobs=1,
               log=lambda *a: None)
