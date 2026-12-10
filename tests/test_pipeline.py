"""Offline tests for pipeline.py run-versioning helpers (deterministic via a
fixed datetime). Run: python3 tests/test_pipeline.py"""
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky import pipeline as PL  # noqa: E402
from peaky import profiles as P  # noqa: E402

PASS = FAIL = 0
def check(name, cond, detail=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok  {name}")
    else: FAIL += 1; print(f"FAIL  {name}  {detail}")


WHEN = datetime(2026, 6, 20, 14, 35, 12)   # naive -> assumed UTC

check("slugify: spaces/punct -> single dashes, trimmed",
      PL.slugify("Sample run (Ur+ CIMS)") == "Sample-run-Ur-CIMS",
      PL.slugify("Sample run (Ur+ CIMS)"))
check("slugify: empty -> 'run'", PL.slugify("  ") == "run")

folder, human = PL.run_stamp(WHEN)
check("run_stamp: folder stamp is ISO-UTC to the second (…Z)", folder == "2026-06-20T143512Z", folder)
check("run_stamp: human stamp is date + HH:MM UTC", human == "2026-06-20 14:35 UTC", human)
# a tz-aware time in another zone is converted to UTC (the whole point of the fix)
aware = datetime(2026, 6, 20, 16, 35, 12, tzinfo=timezone(timedelta(hours=2)))   # = 14:35 UTC
check("run_stamp: tz-aware input converts to UTC", PL.run_stamp(aware)[0] == "2026-06-20T143512Z",
      PL.run_stamp(aware))

rid = PL.run_id("Sample run (Ur+ CIMS)", WHEN)
check("run_id: slug + ISO-UTC stamp", rid == "Sample-run-Ur-CIMS_2026-06-20T143512Z", rid)

with tempfile.TemporaryDirectory() as d:
    rd = PL.make_run_dir(d, "Sample run (Br- CIMS)", WHEN)
    check("make_run_dir: creates a fresh per-run folder", os.path.isdir(rd), rd)
    check("make_run_dir: folder basename == run_id (id locates the folder)",
          os.path.basename(rd) == PL.run_id("Sample run (Br- CIMS)", WHEN),
          os.path.basename(rd))
    check("make_run_dir: name carries the batch, the date AND the UTC time",
          "Sample-run-Br-CIMS" in os.path.basename(rd)
          and "2026-06-20" in os.path.basename(rd) and "143512Z" in os.path.basename(rd))

# RunContext / make_run_context: one `when` -> consistent folder / id / cover stamp
with tempfile.TemporaryDirectory() as d:
    ctx = PL.make_run_context(d, "Sample run (Br- CIMS)", P.BR, when=WHEN)
    check("make_run_context: run_id == folder basename == run_id(when)",
          ctx.run_id == os.path.basename(ctx.out_dir) == PL.run_id("Sample run (Br- CIMS)", WHEN),
          ctx.run_id)
    check("make_run_context: tag/label from the profile",
          ctx.tag == "Br" and ctx.label == P.BR.label, (ctx.tag, ctx.label))
    check("make_run_context: generated is the UTC human stamp",
          ctx.generated == "2026-06-20 14:35 UTC", ctx.generated)
    check("make_run_context: out_dir created, profile attached",
          os.path.isdir(ctx.out_dir) and ctx.profile is P.BR)

# ---------------------------------------------------------------------------
# the batch + pooled entry points resolve the height-gate multiple ONCE, from
# the profile, onto the cfg they hand to the assignment AND fingerprint in the
# manifest. The expensive halves (assign, report, provenance) are stubbed, so
# this reads back exactly what the pipeline handed over.
# ---------------------------------------------------------------------------
import pandas as pd  # noqa: E402

from peaky.batch import assign_batch as _AB  # noqa: E402
from peaky.batch import sampling as _SS  # noqa: E402
from peaky.assignment import passes as _PA  # noqa: E402
from peaky.io import io_mascope as _IO  # noqa: E402
from peaky.reporting import provenance as _PV  # noqa: E402

_snap = (dict(P.PROFILES), dict(P._BY_ALIAS))
P.register(P.ReagentProfile(
    name="TofP", label="tof picker", polarity="-", adducts=["[M-H]-"],
    normaliser="tic", reagent_ion_re=None, ranges="C0-10 H0-20",
    detect_adduct=None, height_cutoff_x_edge=5.0))
_savedf = {"ab": _AB.run, "gen": PL.generate_report, "rec": _PV.record_run,
           "connect": _IO.connect}
_got: dict = {}


# run_batch settles `batch` against the server's batch listing before anything
# else (io_mascope.resolve_batch), so the pipeline needs a client that lists one:
# batch "B" in dataset "D". No network.
class _FakeBatches:
    def list(self, dataset=None):   # noqa: A001
        return pd.DataFrame({"sample_batch_id": ["B-id"], "sample_batch_name": ["B"]})


class _FakeClient:
    batches = _FakeBatches()


def _fake_ab(**kw):
    _got["ab"] = kw
    # stand in for what the assign does to the cfg it is handed: fit and stamp a
    # mass calibration on it (passes.calibrate).
    kw["cfg"].cal_mu, kw["cfg"].cal_sigma = -2.45, 0.30
    return {"summary": {}, "sample_ids": []}


_AB.run = _fake_ab
PL.generate_report = lambda ctx, ts, **kw: {}
_PV.record_run = lambda **kw: _got.__setitem__("rec", kw)
_IO.connect = lambda *a, **k: _FakeClient()
_TS = pd.DataFrame({"sample_item_id": ["s1", "s1", "s2", "s2"],
                    "mz": [100.0, 200.0, 100.0, 300.0], "height": [5.0] * 4,
                    "signal_to_noise": [9.0] * 4,
                    "sample_batch_name": ["b1", "b1", "b2", "b2"]})
try:
    with tempfile.TemporaryDirectory() as d:
        PL.run_batch(batch="B", dataset="D", reagent="TofP", base_out=d, ts=_TS,
                     when=WHEN, do_report=False, log=lambda *a: None)
        check("run_batch hands assign_batch a cfg carrying the profile's multiple",
              _got["ab"]["cfg"].height_cutoff_x_edge == 5.0, _got["ab"].get("cfg"))
        # the fingerprint is a SNAPSHOT of the resolved configuration: same knobs,
        # but nothing the assign derived from the data (a manifest that absorbed a
        # fitted cal_mu would vary with the sample, not the config).
        check("run_batch fingerprints that cfg's resolved knobs",
              _got["rec"]["cfg"].height_cutoff_x_edge == 5.0
              and _got["rec"]["cfg"] is not _got["ab"]["cfg"],
              _got["rec"].get("cfg"))
        check("run_batch does NOT fingerprint a calibration fitted during the run",
              _got["rec"]["cfg"].cal_mu is None
              and _got["ab"]["cfg"].cal_mu == -2.45,
              (_got["rec"]["cfg"].cal_mu, _got["ab"]["cfg"].cal_mu))
        # the residual stage's knobs reach assign_batch.run, defaults = sampling's
        check("run_batch forwards the residual knobs (defaults = sampling.RESIDUAL_*)",
              _got["ab"]["residual"] == _SS.RESIDUAL_DEFAULT
              and _got["ab"]["bright_sn"] == _SS.BRIGHT_SN
              and _got["ab"]["residual_min_cps"] is None
              and _got["ab"]["residual_k_max"] == _SS.RESIDUAL_K_MAX,
              {k: v for k, v in _got["ab"].items() if k.startswith("residual")})
    with tempfile.TemporaryDirectory() as d:
        _got.clear()
        PL.run_batch(batch="B", dataset="D", reagent="TofP", base_out=d, ts=_TS,
                     when=WHEN, do_report=False, log=lambda *a: None,
                     residual=False, residual_k_max=3, residual_min_cps=800.0,
                     bright_sn=7.0)
        check("run_batch forwards explicit residual knobs unchanged",
              (_got["ab"]["residual"], _got["ab"]["residual_k_max"],
               _got["ab"]["residual_min_cps"], _got["ab"]["bright_sn"])
              == (False, 3, 800.0, 7.0),
              {k: v for k, v in _got["ab"].items() if k.startswith("residual")})
        # the episode stage's switch and budget reach assign_batch.run, defaults = sampling's
        check("run_batch forwards the episode knobs (defaults = sampling.EPISODE_DEFAULT / no cap)",
              _got["ab"]["episodes"] is _SS.EPISODE_DEFAULT
              and _got["ab"]["k_episode_max"] is None
              and _got["ab"]["episode_evidence"] == "promote-only",
              {k: _got["ab"].get(k) for k in ("episodes", "k_episode_max", "episode_evidence")})
    with tempfile.TemporaryDirectory() as d:
        _got.clear()
        PL.run_batch(batch="B", dataset="D", reagent="TofP", base_out=d, ts=_TS,
                     when=WHEN, do_report=False, log=lambda *a: None,
                     episodes=False, k_episode_max=3, episode_evidence="strict")
        check("run_batch forwards explicit episode knobs unchanged",
              (_got["ab"]["episodes"], _got["ab"]["k_episode_max"],
               _got["ab"]["episode_evidence"]) == (False, 3, "strict"),
              {k: _got["ab"].get(k) for k in ("episodes", "k_episode_max")})
    # ONE cfg per run: the gate knobs (gate_config) and the profile's multiple
    # (apply_height_cutoff_x_edge) are stamped on the SAME object, which is what
    # reaches the per-sample runs and, as a snapshot, the manifest. A second cfg
    # built after gate_config would silently drop the admission knobs.
    with tempfile.TemporaryDirectory() as d:
        _got.clear()
        PL.run_batch(batch="B", dataset="D", reagent="TofP", base_out=d, ts=_TS,
                     when=WHEN, do_report=False, log=lambda *a: None,
                     occurrence_min=0.42, height_cutoff_cps=7.0)
        check("run_batch: gate knobs AND the profile multiple ride one cfg into the assign",
              _got["ab"]["cfg"].occurrence_min == 0.42
              and _got["ab"]["cfg"].height_cutoff_cps == 7.0
              and _got["ab"]["cfg"].height_cutoff_x_edge == 5.0,
              _got["ab"].get("cfg"))
        check("run_batch: the manifest fingerprints those same gate knobs",
              _got["rec"]["cfg"].occurrence_min == 0.42
              and _got["rec"]["cfg"].height_cutoff_cps == 7.0
              and _got["rec"]["cfg"].height_cutoff_x_edge == 5.0,
              _got["rec"].get("cfg"))
    with tempfile.TemporaryDirectory() as d:
        _got.clear()
        PL.run_pooled_batches(batches="b.*", dataset="D", reagent="TofP", base_out=d,
                              ts=_TS, when=WHEN, do_report=False,
                              per_group_reports=False, occurrence_min=0.42,
                              log=lambda *a: None)
        check("run_pooled_batches resolves the same multiple onto its cfg",
              _got["ab"]["cfg"].height_cutoff_x_edge == 5.0
              and _got["rec"]["cfg"].height_cutoff_x_edge == 5.0
              and _got["rec"]["cfg"].cal_mu is None, _got["ab"].get("cfg"))
        check("run_pooled_batches: the gate knob rides that same cfg, assign + manifest",
              _got["ab"]["cfg"].occurrence_min == 0.42
              and _got["rec"]["cfg"].occurrence_min == 0.42, _got["ab"].get("cfg"))
        # the trimmed time series the pool hands on keeps the server's S/N (the brightness
        # the selection reads, sampling.brightness)
        check("run_pooled_batches: the trimmed time series keeps signal_to_noise",
              "signal_to_noise" in _got["ab"]["ts_peaks"].columns
              and "signal_to_noise" in _got["ab"]["peaks"].columns,
              list(_got["ab"]["ts_peaks"].columns))
        check("run_pooled_batches forwards the residual knobs too",
              _got["ab"]["residual"] == _SS.RESIDUAL_DEFAULT
              and _got["ab"]["residual_k_max"] == _SS.RESIDUAL_K_MAX,
              {k: v for k, v in _got["ab"].items() if k.startswith("residual")})
    # the pooled path writes its own selection table: the residual picks AB.run
    # hands back are appended, numbered on, labelled with their group and named
    _prov = pd.DataFrame({"sample_item_id": ["s1"], "datetime_utc": [pd.NaT],
                          "sample_item_name": ["one"], "tic": [10.0], "n_peaks": [2],
                          "pick": [1], "role": ["cover"], "bins_new": [2], "coverage": [0.7],
                          "sample_batch_name": ["b1"]})
    _rsel = pd.DataFrame({"sample_item_id": ["s2"], "tic": [5.0], "n_peaks": [2],
                          "pick": [1], "role": ["residual"], "bins_new": [1], "coverage": [1.0]})
    _tsn = _TS.assign(sample_item_name=_TS["sample_item_id"].map({"s1": "one", "s2": "two"}))
    _all = PL._with_residual_picks(_prov, {"residual_samples": _rsel}, _tsn, "sample_batch_name")
    check("_with_residual_picks: appends the residual picks, numbered on, grouped and named",
          len(_all) == 2 and _all["pick"].tolist() == [1, 2]
          and _all["role"].tolist() == ["cover", "residual"]
          and _all["sample_batch_name"].tolist() == ["b1", "b2"]
          and _all["sample_item_name"].tolist() == ["one", "two"], _all.to_dict("records"))
    check("_with_residual_picks: nothing to append -> the table untouched",
          PL._with_residual_picks(_prov, {"residual_samples": None}, _tsn, "sample_batch_name") is _prov
          and PL._with_residual_picks(_prov, {}, _tsn, "sample_batch_name") is _prov)
    # an explicit cfg multiple beats the profile through the pipeline too -- at
    # the value (1.0) that is also the package default, so "explicit" cannot be
    # inferred from the number alone.
    with tempfile.TemporaryDirectory() as d:
        _got.clear()
        PL.run_batch(batch="B", dataset="D", reagent="TofP", base_out=d, ts=_TS,
                     when=WHEN, do_report=False, log=lambda *a: None,
                     cfg=_PA.PassConfig(height_cutoff_x_edge=1.0))
        check("run_batch: an explicit 1.0 outranks a profile that says 5.0",
              _got["ab"]["cfg"].height_cutoff_x_edge == 1.0
              and _got["rec"]["cfg"].height_cutoff_x_edge == 1.0,
              _got["ab"]["cfg"].height_cutoff_x_edge)
    # a bundled profile has no opinion -> the package default, unchanged
    with tempfile.TemporaryDirectory() as d:
        _got.clear()
        PL.run_batch(batch="B", dataset="D", reagent="Br", base_out=d, ts=_TS,
                     when=WHEN, do_report=False, log=lambda *a: None)
        check("a bundled profile leaves the package POLICY in place ('auto': assign_batch "
              "derives the multiple from the batch, or falls back to 1x)",
              _got["ab"]["cfg"].height_cutoff_x_edge == "auto"
              and _got["ab"]["cfg"].height_cutoff_x_edge_resolved == 1.0)
    # pipeline.run (the selection-only entry point) reports the same resolution
    check("pipeline.run reports the gate multiple its assign stage would use",
          PL.run(peaks=_TS, reagent="TofP")["height_cutoff_x_edge"] == 5.0
          and PL.run(peaks=_TS, reagent="Br")["height_cutoff_x_edge"] == "auto")
finally:
    _AB.run, PL.generate_report, _PV.record_run, _IO.connect = (
        _savedf["ab"], _savedf["gen"], _savedf["rec"], _savedf["connect"])
    P.PROFILES.clear(); P.PROFILES.update(_snap[0])
    P._BY_ALIAS.clear(); P._BY_ALIAS.update(_snap[1])


def test_all():
    assert FAIL == 0, f"{FAIL} checks failed"


if __name__ == "__main__":
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
