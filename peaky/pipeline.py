"""Pipeline spine — `run(batch, reagent)` instead of a copy-pasted script per
dataset. Resolves a reagent profile, loads the batch (SDK or a cached parquet),
and dispatches the requested stages, all parameterised by the profile.

This is the thin orchestrator the rest of agent-peaky hangs off. Stage functions
live in their own modules and are called with profile params — nothing reagent-
or batch-specific is hardcoded here.

Stages: 'matrix' (TS intensity matrix) is wired; 'assign' / 'cluster' / 'validate'
are folded in as their scratch logic is consolidated into the package.
"""
from __future__ import annotations

import copy
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from peaky.io import io_mascope as IO
from peaky.io import replay as RP
from peaky import paths as PT
from peaky.chem import profiles as P
from peaky.batch import sampling as SS
from peaky.batch import episode_evidence as EE
from peaky.batch import slices as SL
from peaky.batch import timeseries as TS
from peaky.batch import topup as TU
from peaky.batch import halclusters as HC
from peaky.batch import iso_checks as IC

__version__ = "0.7.5"  # 0.7.5: run_batch and run_pooled_batches record the profile-only channels their profile opened (run manifest input.profile_channels); 0.7.4: the pool area store is taken whenever the series has areas and P is on (no roster column: a pooled series carries none) with its fingerprint deferred to the run (GateArea.defer_fingerprint; the run seals it for an Orbitrap-class batch, releases it otherwise); 0.7.3: run_batch and run_pooled_batches refuse a bad halogen-cluster switch value at their start (halclusters.check_switches); 0.7.2: the pooled run keeps a float32 area store for the isotopologue gate (P; gate_area=) and both entry points stamp the HC0 sidecar's run key after record_run (S6); 0.7.1: the pooled episode stage is off by default (episodes = sampling.EPISODE_POOL_DEFAULT; run_batch keeps EPISODE_DEFAULT); 0.7.0: the evidence top-up stage (evidence_topup: pool on, batch off; topup picks in the selection table); 0.6.0: the pooled run's episode stage (episodes / k_episode_max / k_episode_group_max / episode_scope; assign_batch episode_groups=); 0.5.5: the pooled series holds its group / name columns as categories; 0.5.4: the pooled run cuts its series to the columns read after the selection (pool_series_columns), freeing the loader's other columns before the assignment
#                        0.5.3 merged: tier_calibration_force 0.5.2 + heap trim 0.5.2 (the heap trimmed after the series read and between the report phases)
#                        0.5.1 merged: 0.4.1 + replay 0.5.0
                       # replay 0.5.0: run_batch keeps its arguments and binds the record dir when recording (peaky/io/replay.py)
                       # 0.4.1: `targeted` (the extra picks run targeted, assignment/targeted.py) to run_batch / pool
                       # TOF 0.3.3 (merged): + the hard element budget switch
                       # 0.4.0: bright_sn replaces residual_min_x_edge / episode_min_x_edge (the coverage rule's S/N);
                       #   residual_k_max None; the slice knobs reach assign_batch.run (wired into the selection)
                       # 0.3.3: the pooled run's trimmed time series keeps the server's signal_to_noise (TS_COLS);
                       # 0.3.2: the manifest switches record the episode evidence's mode (--episode-evidence);
                       # 0.3.1: the manifest counts record context_flags and the isotopologue gate;
                       # 0.3.0: presence set-cover sample selection (one selector, batch + pool)

# Content-stable epoch for SOURCE_DATE_EPOCH. NOT the run time: figures, workbooks
# and the ledger are a PURE FUNCTION of the input data, so their embedded metadata
# timestamps must be constant — a re-run of the same data, whenever it happens,
# yields byte-identical figures/tables. The RUN time reaches output only as visible
# text (PDF cover "generated" + Report ID), the run-folder name, and run_manifest.json.
# 315532800 = 1980-01-01T00:00:00Z (also the zip-format mtime floor the xlsx writer needs).
CONTENT_EPOCH = 315532800

STAGES = ("matrix", "assign", "cluster", "validate")

# The columns a pooled run keeps of its time series before handing it to the
# assignment (the worker-side parquet stays small; each file's own peaks are
# fetched per file). `signal_to_noise` is the server's S/N, the brightness the
# selection reads (sampling.brightness): dropping it would silently turn the
# brightness of a pooled run into the legacy edge multiple.
TS_COLS = ("sample_item_id", "mz", "height", "datetime_utc", "signal_to_noise")


# ---------------------------------------------------------------------------
# run versioning: every set of outputs goes in its OWN timestamped folder so a
# re-run never overwrites a previous one. The folder name = the run id = the
# batch slug + date + time, and that same id is stamped on the report cover.
# Timestamps are in UTC (explicitly marked Z / "UTC") — the run environment's
# local clock can differ from the user's, so UTC is unambiguous for sharing.
# Pass `when` explicitly (one now() per run) so folder/id/cover all agree.
# ---------------------------------------------------------------------------
def slugify(name: str) -> str:
    """Filesystem-safe batch slug: 'Sample run (Ur+ CIMS)' -> 'Sample-run-Ur-CIMS'."""
    return re.sub(r"[^0-9A-Za-z]+", "-", str(name)).strip("-") or "run"


def run_stamp(when: datetime | None = None) -> tuple[str, str]:
    """(folder stamp 'YYYY-MM-DDTHHMMSSZ', human 'YYYY-MM-DD HH:MM UTC') in UTC.
    `when`: None -> now (UTC); a tz-aware datetime is converted to UTC; a naive
    datetime is assumed to already be UTC."""
    if when is None:
        when = datetime.now(timezone.utc)
    elif when.tzinfo is not None:
        when = when.astimezone(timezone.utc)
    return when.strftime("%Y-%m-%dT%H%M%SZ"), when.strftime("%Y-%m-%d %H:%M UTC")


def run_id(batch_name: str, when: datetime | None = None) -> str:
    """Versioned run id = batch slug + timestamp; also the output folder's name."""
    return f"{slugify(batch_name)}_{run_stamp(when)[0]}"


def stamp_source_date_epoch(when=None) -> str:
    """Export the FIXED ``CONTENT_EPOCH`` as ``SOURCE_DATE_EPOCH`` so every renderer
    stamps a constant time, not ``now()`` and not the run time. matplotlib reads it
    for PNG/PDF metadata and the xlsx writer reads it via ``cluster._resolve_when``;
    this is matplotlib's ONLY reproducible-stamp hook. Pinning it to a constant makes
    figures, workbooks and tables a PURE FUNCTION OF THE INPUT DATA — the same data
    re-run at any time yields byte-identical figures/tables. Run time is NOT carried
    here; it reaches output only as visible PDF-cover text + the Report ID + the
    run-folder name. `when` is accepted for back-compat but IGNORED. Returns the epoch."""
    epoch = str(CONTENT_EPOCH)
    os.environ["SOURCE_DATE_EPOCH"] = epoch
    return epoch


def make_run_dir(base: str, batch_name: str, when: datetime | None = None) -> str:
    """Create and return a fresh per-run output folder `base/<run_id>`."""
    d = os.path.join(os.path.expanduser(base), run_id(batch_name, when))
    os.makedirs(d, exist_ok=True)
    return d


def load(*, batch: str | None = None, dataset: str | None = None,
         peaks: "str | pd.DataFrame | None" = None, save_path: str | None = None,
         client=None) -> pd.DataFrame:
    """Get the batch peak time-series — from a parquet/DataFrame if given (offline,
    cached), else fetched from Mascope via the SDK. Always one row per PHYSICAL
    peak: Mascope hands back one row per target MATCH, which
    `TS.collapse_peak_matches` folds back down (it is a no-op on a clean frame, so
    an already-collapsed parquet is returned untouched). `batch` is a batch id or
    name (io_mascope.resolve_batch settles it; an ambiguous name raises rather
    than pooling its siblings). `client` reuses an open connection."""
    if peaks is not None:
        got = pd.read_parquet(os.path.expanduser(peaks)) if isinstance(peaks, str) else peaks
        return TS.collapse_peak_matches(got)
    if not (batch and dataset):
        raise ValueError("need peaks=, or both batch= and dataset=")
    if client is None:
        client = IO.connect()
    return TS.collapse_peak_matches(
        IO.fetch_batch_peaks(client, dataset, batch, save_path=save_path))


def run(*, batch: str | None = None, dataset: str | None = None,
        peaks: "str | pd.DataFrame | None" = None, reagent: str = "auto",
        stages: tuple = ("matrix",), out_dir: str | None = None,
        k_min: int = SS.K_MIN, k_max: int = SS.K_MAX,
        min_gain: float = SS.MIN_GAIN) -> dict:
    """Run the pipeline on one batch.

    Returns a dict with at least {profile, peaks, n_samples, assign_samples}
    plus per-stage outputs. Pass reagent by name ('Br'/'Ur') or 'auto' to detect
    from the data.

    THE RULE (always computed, regardless of stages): `assign_samples` is the
    presence-cover subset to assign + merge -- the greedy set-cover over the
    batch's m/z bins with a marginal-gain stop (see sampling.py); its
    `.attrs['selection']` carries the achieved coverage and stop reason.
    `assign_sample_ids` is the bare id list. Assignment runs on these, not on a
    single averaged file, so the merged peak list covers analytes that only
    appear at part of the run.
    """
    pk = load(batch=batch, dataset=dataset, peaks=peaks)
    prof = P.resolve(reagent, pk)
    n_samples = pk["sample_item_id"].nunique() if "sample_item_id" in pk.columns else None
    assign_samples = SS.select_cover_samples(pk, k_min=k_min, k_max=k_max,
                                             min_gain=min_gain, tol_ppm=SS.BATCH_TOL_PPM)
    out: dict = {"profile": prof, "peaks": pk, "n_samples": n_samples,
                 # the height gate the assign stage will use on every selected
                 # sample: the profile's own multiple of that sample's noise edge
                 # when it carries one, else the package default.
                 "height_cutoff_x_edge": P.resolve_height_cutoff_x_edge(profile=prof),
                 "assign_samples": assign_samples,
                 "assign_sample_ids": assign_samples["sample_item_id"].tolist()
                 if "sample_item_id" in assign_samples.columns else [],
                 "stages": tuple(stages)}

    if "matrix" in stages:
        mat, bin_mz = TS.build_matrix(pk)
        out["matrix"] = mat
        out["bin_mz"] = bin_mz

    # 'assign' / 'cluster' / 'validate' are added as the scratch modules
    # (cluster_*, isotope_validate) are consolidated into the package against
    # isotopes.py. Flag clearly until then rather than silently no-op. NOTE the
    # 'assign' stage's sample SELECTION is already live (assign_samples above);
    # what remains is to run assign.run per selected id and merge the ledgers.
    todo = [s for s in stages if s in ("assign", "cluster", "validate")]
    if todo:
        out["pending_stages"] = todo
        if n_samples and n_samples < 12 and "cluster" in todo:
            out["cluster_warning"] = (f"{n_samples} samples < 12: temporal clustering "
                                      "unreliable; isotope/coverage layer preferred")

    if out_dir:
        os.makedirs(os.path.expanduser(out_dir), exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# RunContext + the batch pipeline (assign -> cluster -> Van Krevelen -> report).
# Replaces the out-of-repo run_peaky.py orchestrator and its PEAKY_* env-var +
# subprocess threading: ONE object carries the run's identity (out_dir / run_id /
# generated stamp / batch / profile) into every stage as a plain argument.
# ---------------------------------------------------------------------------
@dataclass
class RunContext:
    out_dir: str                 # the versioned run folder (holds all artifacts)
    batch_name: str
    tag: str                     # filename token (e.g. the profile name)
    label: str                   # display label for figure/report titles
    when: datetime
    run_id: str                  # == folder basename; stamped on the report cover
    generated: str               # human stamp 'YYYY-MM-DD HH:MM UTC'
    profile: object = None       # ReagentProfile
    dataset: str | None = None
    ts_path: str | None = None   # parquet the report reads for the event TIC
    batch_id: str | None = None  # the server id behind batch_name (None for a
                                 # pool label or an offline report)


def make_run_context(base_out: str, batch_name: str, profile, *, when=None,
                     tag=None, label=None, dataset=None, batch_id=None) -> RunContext:
    """Create a fresh timestamped run folder and the context that identifies it.
    Pass ONE `when` per run so folder / run_id / cover stamp all agree.
    `batch_name` is the DISPLAY name (it slugs the folder and titles the cover);
    a run addressed by id passes the resolved name here and the id as `batch_id`."""
    when = when or datetime.now(timezone.utc)
    return RunContext(
        out_dir=make_run_dir(base_out, batch_name, when), batch_name=batch_name,
        tag=tag or profile.name, label=label or profile.label, when=when,
        run_id=run_id(batch_name, when), generated=run_stamp(when)[1],
        profile=profile, dataset=dataset, batch_id=batch_id)


def _report_ts(ctx: RunContext, ts, res):
    """The time series the cluster and Van Krevelen figures read: the assign
    stage's axis-corrected one when it corrected the axis (batch_summary
    ['mass_axis']['applied']), else `ts`. The run's recorded input
    (ctx.ts_path, which provenance hashes) is what the run was given: the series
    fetched live (written to data/ here, uncorrected, so generate_report does not
    store the corrected copy), or the caller's parquet as given -- a fed-back
    corrected one included, which the run restored before use. The PDF's coverage and batch-max tables read that recorded
    input, matching it to the ledger within 8 ppm, which a correction (capped at
    massqc.MAX_CORRECTION_PPM for the reference wave, assign_batch.
    LOCK_MAX_CORRECTION_PPM for the lock model) stays inside; a band-step frame need
    not, and past REPORT_FRAME_CORRECTED_TS_PPM the tables read the corrected series
    instead (`_report_ts_path`, and `_group_report_ts_path` for a pool's per-group
    reports, which otherwise read their raw slices)."""
    ax = (((res or {}).get("summary") or {}).get("mass_axis") or {}) if isinstance(res, dict) else {}
    got = res.get("ts_peaks") if isinstance(res, dict) else None
    if not ax.get("applied") or got is None:
        return ts
    if ctx.ts_path is None:
        ctx.ts_path = os.path.join(PT.run_paths(ctx.out_dir).ensure().data,
                                   f"{ctx.tag}_ts.parquet")
        TS.collapse_peak_matches(ts).to_parquet(ctx.ts_path)
    return got


#: The PDF's coverage and batch-max tables match the ledger to the time series they
#: are handed within 8 ppm (pdf_report.load_context). A band-step frame
#: (batch.axisframe) is not capped like the lock model and the reference wave, so
#: a frame whose correction passes this (ppm) anywhere hands the report the
#: CORRECTED series (`_report_ts_path`); the run's recorded input stays the raw one.
REPORT_FRAME_CORRECTED_TS_PPM = 4.0


def _frame_reach_ppm(ax: dict) -> float:
    """The largest |correction| (ppm) a run's mass_axis record says it applied: the
    model's own maximum over its reach (`max_abs_ppm`) and the shifts the peaks
    took (`shift_ppm` min / max), whichever is larger; 0 when nothing is recorded."""
    vals = [ax.get("max_abs_ppm")]
    sh = ax.get("shift_ppm") or {}
    vals += [sh.get("min"), sh.get("max")]
    nums = [abs(float(v)) for v in vals if v is not None and np.isfinite(float(v))]
    return max(nums) if nums else 0.0


def _report_ts_path(ctx: RunContext, res, log=print) -> str | None:
    """The parquet the PDF's coverage and batch-max tables read (pdf_report.build's
    `ts_path`) when it is NOT the run's recorded input: the axis-corrected series,
    written to data/<tag>_ts_corrected.parquet, when the assign stage applied a
    band-step frame (batch_summary['mass_axis']['model'] == 'frame') whose
    correction passes REPORT_FRAME_CORRECTED_TS_PPM anywhere -- the tables match the
    ledger (on the corrected axis) to the series within 8 ppm, which a lock model
    (capped at 7 ppm) or a reference wave (4 ppm) stays inside and a frame need
    not. None otherwise: the report reads ctx.ts_path as before, and ctx.ts_path
    (the recorded, provenance-hashed input) is never changed here."""
    ax = (((res or {}).get("summary") or {}).get("mass_axis") or {}) if isinstance(res, dict) else {}
    got = res.get("ts_peaks") if isinstance(res, dict) else None
    if not ax.get("applied") or ax.get("model") != "frame" or got is None:
        return None
    reach = _frame_reach_ppm(ax)
    if reach <= REPORT_FRAME_CORRECTED_TS_PPM:
        return None
    path = os.path.join(PT.run_paths(ctx.out_dir).ensure().data, f"{ctx.tag}_ts_corrected.parquet")
    TS.collapse_peak_matches(got).to_parquet(path)
    log(f"[report] the band-step frame reaches {reach:.1f} ppm (above {REPORT_FRAME_CORRECTED_TS_PPM:g}): "
        f"the report's coverage and batch-max tables read the corrected series ({path}); the run's "
        "recorded input stays the raw one")
    return path


def _group_report_ts_path(gctx: RunContext, res, sample_ids, log=print) -> str | None:
    """A pool's per-group counterpart of `_report_ts_path`: the group's slice of the
    pool's corrected series, written to the GROUP's data/<tag>_ts_corrected.parquet,
    when the pool applied a band-step frame past REPORT_FRAME_CORRECTED_TS_PPM (a
    one-batch pool is corrected like a batch; the per-group reports read the group's
    slice of the merged ledger, on the corrected axis, against this series). None
    otherwise: the group's report reads its raw slice as before."""
    ax = (((res or {}).get("summary") or {}).get("mass_axis") or {}) if isinstance(res, dict) else {}
    got = res.get("ts_peaks") if isinstance(res, dict) else None
    if not ax.get("applied") or ax.get("model") != "frame" or got is None or "sample_item_id" not in got.columns:
        return None
    if _frame_reach_ppm(ax) <= REPORT_FRAME_CORRECTED_TS_PPM:
        return None
    ids = {str(s) for s in sample_ids}
    part = got[got["sample_item_id"].astype(str).isin(ids)]
    path = os.path.join(PT.run_paths(gctx.out_dir).ensure().data, f"{gctx.tag}_ts_corrected.parquet")
    TS.collapse_peak_matches(part).to_parquet(path)
    log(f"[report] group {gctx.batch_name!r}: its coverage and batch-max tables read its slice of the pool's "
        f"corrected series ({path})")
    return path


def _axis_fingerprint_inputs(summ: dict | None) -> dict | None:
    """The manifest's `input.axis_fingerprints`: per sample item the served axis
    fingerprint document's sha1, status and mode id, read off
    batch_summary['mass_axis']['frame']['documents'] -- ONLY the items whose document
    was read (a sha1 exists). None, so no key, when no document was read
    (`--axis-fingerprints off`, a TOF, a hold, a server that serves none)."""
    docs = ((((summ or {}).get("mass_axis") or {}).get("frame") or {}).get("documents") or {})
    out = {str(sid): {"sha1": d.get("sha1"), "status": d.get("status"), "mode_id": d.get("mode_id")}
           for sid, d in docs.items() if isinstance(d, dict) and d.get("sha1")}
    return out or None


#: per calibration group, what the manifest and the run registry keep of its record
_MANIFEST_GROUP_KEYS = ("index", "n_members", "mode_id", "k_range", "n_bands", "n_measured", "n_unmeasured",
                        "h_max_ppm", "s_spread_max_ppm", "reach_mz")


def _manifest_mass_axis(ax):
    """batch_summary['mass_axis'] as the manifest's counts carry it, and so every
    index.jsonl row: the record as it is, except a band-step frame's, which grows by
    kilobytes per item -- `frame` (the documents, the groups' band tables, both fits,
    the gate, the items) is summarised to `held`, the gate's `passed` / `failed`,
    `n_items`, `n_usable`, per group its size, reach and largest step, `source` and
    `refreshed`; an applied frame's `wave` (the composite, every item's band table) to
    its model, policy, inner lock model and item count. batch_summary.json keeps the
    full record. A record without a frame is carried as recorded, the same object."""
    if not isinstance(ax, dict):
        return ax
    fr, wave = ax.get("frame"), ax.get("wave")
    framed = isinstance(wave, dict) and wave.get("model") == "frame"
    if not isinstance(fr, dict) and not framed:
        return ax
    out = dict(ax)
    if isinstance(fr, dict):
        docs = fr.get("documents") if isinstance(fr.get("documents"), dict) else {}
        usable = sum(1 for d in docs.values() if isinstance(d, dict) and d.get("usable"))
        groups = [g for g in (fr.get("groups") or []) if isinstance(g, dict)]
        slim = {"held": fr.get("held"), "n_items": fr.get("n_items", len(docs)),
                "n_usable": fr.get("n_usable", usable), "n_groups": fr.get("n_groups", len(groups)),
                "groups": [dict({k: g[k] for k in _MANIFEST_GROUP_KEYS if k in g},
                                zone_khz=(g.get("grid") or {}).get("zone_khz")) for g in groups],
                "source": fr.get("source")}
        if isinstance(fr.get("gate"), dict):
            slim["gate"] = {"passed": fr["gate"].get("passed"), "failed": list(fr["gate"].get("failed") or [])}
        if fr.get("refreshed"):
            slim["refreshed"] = True
        out["frame"] = slim
    if framed:
        out["wave"] = {"model": "frame", "version": wave.get("version"), "policy": wave.get("policy"),
                       "inner": wave.get("inner"), "n_items": len(wave.get("items") or {})}
    return out


def generate_report(ctx: RunContext, ts, *, subject: str | None = None,
                    do_cluster=True, do_vk=True, do_report=True, log=print,
                    report_ts_path: str | None = None) -> dict:
    """Offline generation half: cluster figures + Van Krevelen + the PDF report,
    from the merged / per-file ledgers already in `ctx.out_dir` and the batch time
    series. No network. Same artifacts the run_clusters / run_vankrevelen /
    run_report scratch chain produced, but in-process via the RunContext."""
    from peaky.reporting import analyte_viz as V
    from peaky.batch import clustering as CLU
    from peaky.reporting import pdf_report as R
    from peaky.batch.assign_batch import _release_heap     # freed memory back between the phases

    # `report_ts_path`: the parquet the PDF's coverage / batch-max tables read
    # instead of ctx.ts_path (`_report_ts_path`: the corrected series of a run that
    # applied a band-step frame past REPORT_FRAME_CORRECTED_TS_PPM); None -> ctx.ts_path.
    # Pin figures/PDF/workbooks to a FIXED content epoch (not the run time) so the
    # scientific content is byte-identical regardless of WHEN it's run. The run time
    # appears only as cover text + Report ID (ctx.generated / ctx.run_id below).
    stamp_source_date_epoch()

    if isinstance(ts, str):
        ctx.ts_path = os.path.expanduser(ts)        # reference an existing parquet, never copy
        ts = pd.read_parquet(ctx.ts_path)
    ts = TS.collapse_peak_matches(ts, log=log)
    if ctx.ts_path is None:
        # ts was fetched live (no on-disk source) — keep ONE copy with the run, in
        # data/, so the report/provenance can read it. (When the caller passed a
        # parquet path, run_batch points ctx.ts_path at it instead of copying.)
        ctx.ts_path = os.path.join(PT.run_paths(ctx.out_dir).ensure().data,
                                   f"{ctx.tag}_ts.parquet")
        ts.to_parquet(ctx.ts_path)

    out: dict = {"ctx": ctx}
    if do_cluster:
        log("[phase] cluster")
        out["cluster"] = CLU.cluster_batch(ctx.out_dir, ts, ctx.profile,
                                           tag=ctx.tag, label=ctx.label, log=log)
        _release_heap()
    if do_vk:
        log("[phase] vankrevelen")
        out["vk"] = V.van_krevelen_batch(ctx.out_dir, ts, ctx.profile, tag=ctx.tag,
                                         label=ctx.label, batch_name=ctx.batch_name,
                                         subject=subject, log=log)
        _release_heap()
    if do_report:
        log("[phase] report")
        out["report_pdf"] = R.build(ctx.out_dir, tag=ctx.tag, label=ctx.label,
                                     ts_path=report_ts_path or ctx.ts_path, batch_name=ctx.batch_name,
                                     dataset=ctx.dataset,
                                     run_id=ctx.run_id, generated=ctx.generated)
        log(f"[report] wrote {out['report_pdf']}")
        # also emit a size-reduced companion for emailing (optional deps; no-op if
        # absent or already small). The full report above is left untouched so it
        # stays byte-for-byte deterministic.
        small = R.compress_pdf(out["report_pdf"], log=log)
        if small:
            out["report_pdf_small"] = small
            log(f"[report] compressed -> {small} ({os.path.getsize(small) / 1e6:.1f} MB)")
    return out


def _switch_record(summ: dict) -> dict:
    """The provenance counts of the run's switches that live outside PassConfig:
    the context profile's run-level switches (`context_flags`), whether its
    element budget is hard (`hard_element_budget`, present only when it is), whether the
    merged-ledger isotopologue gate ran or why not (`isotopologue_gate`), and the
    episode evidence's mode (`episode_evidence`: --episode-evidence; it changes the
    merged ledger, so two runs differing only in it must say so)."""
    gate = ((summ or {}).get("merge_gates") or {}).get("isotopologue") or {}
    out = {"context_flags": (summ or {}).get("context_flags"),
           "isotopologue_gate": {"ran": bool(gate.get("ran", False)), "skipped": gate.get("skipped")},
           "episode_evidence": (summ or {}).get("episode_evidence_mode")}
    if (summ or {}).get("hard_element_budget"):
        # the context's hard element budget (only when set: a run on an ordinary
        # budget records what it always did)
        out["hard_element_budget"] = True
    strict = ((summ or {}).get("evidence_levels") or {}).get("cross_set_strict")
    if isinstance(strict, dict) and strict.get("on"):
        # --cross-set-strict and its scope (only when on: a run without it records what it always did)
        out["cross_set_strict"] = {"on": True, "scope": strict.get("scope") or "row"}
    return out


def _profile_channels(prof) -> list[str]:
    """The profile-only channels (io_mascope.PROFILE_ONLY_ADDUCTS) `prof` opens as
    analyte channels, for the run manifest's input (provenance.build_manifest)."""
    return [a for a in (prof.adducts or ()) if a in IO.PROFILE_ONLY_ADDUCTS]


@RP.capture_args
def run_batch(*, batch: str, dataset: str | None = None, reagent: str = "auto",
              base_out: str, ts=None, when=None, subject: str | None = None,
              amine_r_min: float = 0.6, do_report=True, config: str | None = None,
              k_min: int = SS.K_MIN, k_max: int = SS.K_MAX,
              min_gain: float = SS.MIN_GAIN, residual: bool = SS.RESIDUAL_DEFAULT,
              bright_sn: float = SS.BRIGHT_SN, targeted: bool = SS.TARGETED_DEFAULT,
              residual_min_cps: float | None = None,
              residual_k_max: int | None = SS.RESIDUAL_K_MAX,
              episodes: bool = SS.EPISODE_DEFAULT,
              k_episode_max: int | None = SS.K_EPISODE_MAX, episode_evidence: str = EE.MODE,
              occurrence_min: float | None = None,
              height_cutoff_x_edge: float | None = None,
              height_cutoff_cps: float | None = None,
              side_channels=None,
              tof_flag_mz: float | None = None,
              mass_axis: str = "auto", lists=None,
              axis_fingerprints: str = "auto", axis_fingerprint_dir: str | None = None,
              tier_calibration: str | None = None, tier_calibration_lent: bool = False,
              tier_calibration_force: bool = False,
              slice_above: float = SL.SLICE_ABOVE_MIN, slice_min: float = SL.SLICE_MIN,
              refresh_slice_cache: bool = False,
              evidence_topup: bool = TU.BATCH_DEFAULT, evidence_topup_tof: bool = False,
              n_jobs: int | None = None, log=print, **assign_kw) -> dict:
    """Full batch pipeline in ONE call: sample-subset ASSIGN (live match_compounds)
    -> merge -> cluster figures -> Van Krevelen -> PDF report, into one versioned run
    folder. `batch` is a batch id or name: it is settled ONCE, up front (exact id >
    exact name > unique substring; an ambiguous name raises before any run folder
    exists), the id addresses every server call and the display name titles the
    run folder, the report cover and the manifest. `ts` is the full-batch
    per-sample peak time series (DataFrame or parquet path); if None it is fetched
    live and reused for selection, the amine gate and clustering.

    The assigned subset is the greedy presence set-cover over the batch's m/z bins
    (sampling.select_cover_samples): `k_min`/`k_max`/`min_gain` tune the stop rule;
    the achieved coverage + stop reason land in batch_summary.json['selection'].
    THE COVERAGE RULE (sampling module note): every unit at S/N >= `bright_sn` (5) in
    any spectrum is held in an assigned spectrum where it is bright, or named with
    its reason (batch_summary.json['selection']['rule'], tables/rule_not_held.csv).
    With `residual` (the default) a second, targeted selection follows the cover's
    merge: the bright units held by no assigned file, unexplained by the stamp and
    not confirmed sidelobes (and >= `residual_min_cps` at their maximum, when given)
    are each assigned where they are bright (sampling.residual_universe /
    select_residual_cover; `residual_k_max` = an optional safety cap, none by
    default); the block lands in batch_summary.json['selection']['residual'].
    With `episodes` (the default) the episode stage runs right after the cover
    (sampling.episode_universe / select_episode_samples): every short bright
    episode gets its peak file and up to two neighbours, and every episodic unit
    peaking at S/N >= `bright_sn` its own peak
    spectrum (no budget; `k_episode_max` = an optional safety cap); the
    record lands in
    batch_summary.json['selection']['episodes'] and tables/episodes.csv.
    `occurrence_min` / `height_cutoff_x_edge` / `height_cutoff_cps` set the admission
    gate on the run's PassConfig. None leaves each knob UNSET, which is not the same
    as a value: `occurrence_min` then keeps the PassConfig default ('auto' = the
    batch-derived threshold; 0 = brightness only), `height_cutoff_x_edge` falls
    through to the reagent profile's own multiple and only then to the package
    default, and `height_cutoff_cps` means no absolute override.
    `side_channels` (a list of adducts, () = every one closed) is the
    `--side-channels` choice; None leaves the reagent profile's declared side
    channels (`ReagentProfile.side_channels`) in force.
    `tof_flag_mz` sets PassConfig.tof_flag_mz, the m/z at which the TOF
    mass-only flag's reason switches (None keeps the config's; see
    assignment/mass_only.py).
    `mass_axis` ('auto' / 'off') is assign_batch.run's: measure the batch's m/z
    axis against the reagent's reference ions and, on an Orbitrap, correct an
    axis error before anything is assigned. The cluster and Van Krevelen figures
    then read the corrected time series (`_report_ts`); the run's recorded input
    (ctx.ts_path) stays the uncorrected one. `axis_fingerprints` ('auto' /
    'refresh' / 'off') and `axis_fingerprint_dir` are assign_batch.run's too:
    whether the items' served Orbitrap axis fingerprints are read in front of the
    lock model ('refresh': from the server again, past the cached copies), and a
    directory of `<sample id>.json` documents to read instead of the server. A
    run that applied the band-step frame past REPORT_FRAME_CORRECTED_TS_PPM also
    hands the PDF's coverage / batch-max tables the corrected series
    (data/<tag>_ts_corrected.parquet, `_report_ts_path`), and the manifest records
    the documents read (`input.axis_fingerprints`: sha1, status, mode per item).
    `tier_calibration` (a calibration json, `peaky calibration pool`) is loaded
    onto the run's PassConfig (`tier_calibration_config`): lent only to a file
    neither its own core nor the batch's pooled core calibrates, as 'campaign' or
    'lent' (`tier_calibration_lent`: across reagents too), its sha256 in the
    manifest (`input.tier_calibration`; assignment/calfile.py).
    `tier_calibration_force` (`--tier-calibration-force`): a same-reagent lent
    window is lent even when the transfer check refuses, the refusal recorded as
    overridden (calfile.choose; never across reagents).
    `slice_above` / `slice_min` (minutes; `--slice-above` / `--slice-min`, 0 =
    off) are the long-file time-slice knobs (batch/slices.py), and
    `refresh_slice_cache` (`--refresh-slice-cache`) asks the slice fetcher to
    discard its per-sample caches: a file longer than `slice_above` joins the
    coverage rule as `slice_min` slices beside its average (assign_batch.run);
    recorded in the run manifest (`extra.slicing`) and in
    batch_summary.json['selection']['slices'].
    Returns {ctx, assign, cluster, vk, report_pdf}."""
    from peaky.batch import assign_batch as AB

    HC.check_switches()                       # a bad halogen-cluster switch value stops here, before any work
    slicing = SL.config_record(slice_above, slice_min, refresh_cache=refresh_slice_cache)     # a bad value stops here, before any work
    cfg = gate_config(assign_kw.pop("cfg", None), occurrence_min=occurrence_min,
                      height_cutoff_x_edge=height_cutoff_x_edge,
                      height_cutoff_cps=height_cutoff_cps)
    tof_flag_config(cfg, tof_flag_mz)
    tier_calibration_config(cfg, tier_calibration, tier_calibration_lent, force=tier_calibration_force, log=log)
    assign_kw["cfg"] = cfg

    t_start = time.time()          # whole-pipeline wall clock -> returned elapsed_s
    # Settle the batch ONCE, before anything is fetched or written: the id goes
    # to every server call below (the time series, the roster) and the display
    # name to the run folder / cover / manifest, so a run addressed by id still
    # reads as its batch. A parquet-fed run resolves too -- the assign stage
    # fetches the roster live regardless, and its folder deserves a name.
    client = IO.connect()
    rb = IO.resolve_batch(client, batch, dataset=dataset)
    if rb.name != batch:
        log(f"[batch] batch {batch!r} resolved to {rb.name!r} (id {rb.id})")
    ts_src = None
    if isinstance(ts, str):
        ts_src = os.path.expanduser(ts)            # an on-disk parquet we can reference
        ts = pd.read_parquet(ts_src)
    if ts is None:
        log("[phase] fetch")
        log(f"[batch] fetching full-batch time series for {rb.name!r} ...")
        ts = load(batch=rb.id, dataset=dataset, client=client)
    ts = TS.collapse_peak_matches(ts, log=log)
    # a series fed back from a run that corrected its axis goes back to the
    # server's axis first (assign_batch.restore_axis), before anything trims it
    ts = AB.restore_axis(ts, log=log)
    AB._release_heap()      # the reader's and the collapse's freed buffers back to the system (no frame changes)
    prof = P.resolve(reagent, ts, config=config)
    # One height-gate multiple for the whole run, stamped on the SAME cfg the
    # gate knobs above went onto -- the one the assignment and the provenance
    # manifest below both use (assign_batch.run re-resolves it onto that cfg
    # and logs it once).
    P.apply_height_cutoff_x_edge(cfg, prof)
    P.apply_ion_only_channels(cfg, prof)      # the profile's ion-only channels, same rule
    P.apply_side_channels(cfg, prof, explicit=side_channels)   # declared side channels, a flag outranks them
    # The manifest fingerprints a snapshot taken HERE, before the assign runs: it
    # pins the run to the configuration it was GIVEN, never to what the assign
    # fitted from the data (the calibrated cal_mu/cal_sigma land on this same cfg
    # -- see PassConfig.RUNTIME_FIELDS, which drops them from the fingerprint too).
    cfg_snapshot = copy.deepcopy(cfg)
    ctx = make_run_context(base_out, rb.name, prof, when=when, dataset=dataset,
                           batch_id=rb.id)
    if ts_src:
        ctx.ts_path = ts_src     # reference the caller's parquet; don't re-copy it into the run dir
    log(f"[batch] {ctx.run_id} -> {ctx.out_dir}")
    RP.bind_run_dir(ctx.out_dir, log=log)     # recording (off by default) lands in <run dir>/replay/

    log("[phase] assign")
    try:
        res = AB.run(batch=rb.id, dataset=dataset, reagent=prof.name,
                     out_dir=ctx.out_dir, ts_peaks=ts, amine_r_min=amine_r_min,
                     k_min=k_min, k_max=k_max, min_gain=min_gain,
                     residual=residual, bright_sn=bright_sn, targeted=targeted,
                     residual_min_cps=residual_min_cps, residual_k_max=residual_k_max,
                     episodes=episodes,
                     k_episode_max=k_episode_max, episode_evidence=episode_evidence,
                     slice_above=slice_above, slice_min=slice_min, refresh_slice_cache=refresh_slice_cache,
                     evidence_topup=evidence_topup, evidence_topup_tof=evidence_topup_tof,
                     mass_axis=mass_axis, lists=lists, axis_fingerprints=axis_fingerprints,
                     axis_fingerprint_dir=axis_fingerprint_dir, n_jobs=n_jobs, log=log, **assign_kw)
    finally:
        # never outlive the run, a failed one included; this run's samples only
        IO.clear_axis_correction(ts["sample_item_id"].astype(str).unique())
        IO.clear_batch_snr_verdict(ts["sample_item_id"].astype(str).unique())
    gen = generate_report(ctx, _report_ts(ctx, ts, res), subject=subject,
                          do_report=do_report, log=log,
                          report_ts_path=_report_ts_path(ctx, res, log=log) if do_report else None)

    # provenance: pin this run to its exact code + input-data hash + config +
    # output hash, and append it to the cross-run registry. Best-effort (never
    # fatal). Runs LAST so ts_path / merged_ledger.csv exist to be hashed.
    from peaky.reporting import provenance as PV
    log("[phase] provenance")
    summ = res.get("summary", {}) if isinstance(res, dict) else {}
    PV.record_run(
        run_dir=ctx.out_dir, base_out=os.path.expanduser(base_out),
        batch_name=rb.name, batch_id=rb.id, dataset=dataset,
        sample_ids=(res.get("sample_ids") if isinstance(res, dict) else None),
        reagent=prof.name, cfg=cfg_snapshot,   # carries the resolved x_edge
        ts_path=ctx.ts_path, lists=summ.get("lists"),
        # the profile-only channels this profile opened ([M]-.): publish reads them
        profile_channels=_profile_channels(prof),
        # the served axis-fingerprint documents the run read (sha1 / status / mode
        # per item), an input like the series; no key when none was read
        axis_fingerprints=_axis_fingerprint_inputs(summ),
        counts={"merged_M0": summ.get("merged_M0"),
                "merged_tiers": summ.get("merged_tiers"),
                # the claim each merged row's level supports, beside its tier
                # ({claim: n} over evidence.CLAIM_KEYS)
                "merged_claims": (summ.get("claims") or {}).get("merged"),
                "n_samples": summ.get("n_files"),
                "selection": summ.get("selection"),
                # the admission gate as RESOLVED for this run (knob, threshold,
                # n_peaks, n_persistent_peaks, n_persistent_traces, n_spectra,
                # tol_ppm) -- the config fingerprint keeps only the knob, so the
                # derived threshold lives here next to the other run-derived
                # counts; likewise the batch-derived brightness floor (`gate`) and
                # the trace reconciliation of the merged ledger (`traces`)
                "admission": summ.get("admission"),
                "gate": summ.get("gate"), "traces": summ.get("traces"),
                # the batch's mass scale: measured scatter + the merge / stamping
                # windows sized from it (a run-derived count, like the admission
                # threshold: the config fingerprint holds only the binning knob)
                "mass_scale": summ.get("mass_scale"),
                # the m/z-axis measurement and the correction it applied
                # (assign_batch.measure_axis; the mode is the --mass-axis knob); a
                # band-step frame's record summarised (batch_summary keeps it whole)
                "mass_axis": _manifest_mass_axis(summ.get("mass_axis")),
                # the run-level switches of the context profile and whether the
                # merged-ledger isotopologue gate ran (a run kwarg, not a
                # PassConfig field: the fingerprint alone cannot tell them apart)
                **_switch_record(summ),
                # the TOF mass-only flag's tallies (threshold, Assigned / flagged
                # below and at or above it); the threshold knob is in the config
                "tof_flag": summ.get("tof_flag")},
        # Keyed by sample: a batch run describes many, and what publishes into
        # Mascope is one sample's run, which has to say what scored it.
        # the long-file slicing knobs as given (assign_batch.run reads them: the coverage rule's slices)
        extra={"pattern_scoring": summ.get("pattern_scoring") or {}, "slicing": slicing},
        created_utc=ctx.when.isoformat(), log=log)
    # S6: the HC0 sidecar takes the run's key now that the manifest exists (no sidecar: a no-op)
    HC.stamp_run_key(ctx.out_dir, log=log)
    elapsed = round(time.time() - t_start, 1)
    log(f"[batch] pipeline finished in {elapsed:.1f}s "
        f"(assign {summ.get('elapsed_s', '?')}s)")
    return {"ctx": ctx, "assign": res, "elapsed_s": elapsed, **gen}


def gate_config(cfg=None, *, occurrence_min=None, height_cutoff_x_edge=None,
                height_cutoff_cps=None):
    """The run's PassConfig with the admission-gate knobs applied. `occurrence_min`
    is 'auto' (the batch-derived threshold), a number, or 0 (path off); None keeps
    the config default. `height_cutoff_x_edge` is 'auto' (derived from the batch),
    a number, or None (unset: the profile's value, else the 'auto' policy);
    `height_cutoff_cps` a number or None."""
    from peaky.assignment import passes as PA
    cfg = cfg or PA.PassConfig()
    if occurrence_min is not None:
        if isinstance(occurrence_min, str):
            if occurrence_min.strip().lower() != "auto":
                raise ValueError(f"occurrence_min must be 'auto' or a number, got {occurrence_min!r}")
            cfg.occurrence_min = "auto"
        else:
            cfg.occurrence_min = float(occurrence_min)
    if height_cutoff_x_edge is not None:
        from peaky.assignment.passes.config import AUTO_HEIGHT_CUTOFF_X_EDGE, is_auto_x_edge
        if isinstance(height_cutoff_x_edge, str) and not is_auto_x_edge(height_cutoff_x_edge):
            raise ValueError("height_cutoff_x_edge must be 'auto' or a number, "
                             f"got {height_cutoff_x_edge!r}")
        cfg.height_cutoff_x_edge = (AUTO_HEIGHT_CUTOFF_X_EDGE if is_auto_x_edge(height_cutoff_x_edge)
                                    else float(height_cutoff_x_edge))
    if height_cutoff_cps is not None:
        cfg.height_cutoff_cps = float(height_cutoff_cps)
    return cfg


def tier_calibration_config(cfg, path=None, lent: bool = False, *, force: bool = False, log=print):
    """Put the calibration json at `path` (`--tier-calibration`, assignment/calfile.py;
    loaded and checked, its sha256 recorded) on the run's PassConfig, and the
    explicit cross-reagent lending switch (`--tier-calibration-lent`). `force`
    (`--tier-calibration-force`, the forced same-reagent lend, calfile.choose) is
    carried as the loaded record's private `_force` key -- like its `_sha256` and
    `_path`, never written to a json, and absent without the flag, so a run without
    it hands every stage the config it had. None leaves the config as it is; `lent`
    or `force` without a path is refused. Returns cfg."""
    if path is None:
        if lent:
            raise ValueError("--tier-calibration-lent needs --tier-calibration PATH")
        if force:
            raise ValueError("--tier-calibration-force needs --tier-calibration PATH")
        return cfg
    from peaky.assignment import calfile as CF
    rec = CF.load(path)
    if force:
        rec["_force"] = True
    cfg.tier_calibration = rec
    cfg.tier_calibration_lent = bool(lent)
    log(f"[batch] tier calibration file {rec['_path']} (sha256 {rec['_sha256'][:12]}; {rec.get('source')}, "
        f"reagent {rec.get('reagent')}, scan range {rec.get('scan_range')}, usable {rec.get('usable')})"
        + ("; cross-reagent lending allowed" if lent else "")
        + (f"; forced same-reagent lend ({CF.FORCE_FLAG})" if force else ""))
    return cfg


def tof_flag_config(cfg, tof_flag_mz=None):
    """Put `tof_flag_mz` (an m/z above 0) on the run's PassConfig as the TOF
    mass-only flag's threshold; None keeps the config's own. Returns cfg."""
    if tof_flag_mz is not None:
        from peaky.assignment import mass_only as MO
        cfg.tof_flag_mz = MO.check_threshold(tof_flag_mz)
    return cfg


def pool_name(batches_regex: str) -> str:
    """A readable run-folder label from a pooling regex: strip metacharacters,
    collapse whitespace, tag as pooled. `'HR-CIMS 100-500.*zone'` ->
    `'HR-CIMS 100-500 zone (pooled)'`."""
    base = re.sub(r"[.*+^$()\[\]{}\\?|]", " ", batches_regex)
    base = re.sub(r"\s+", " ", base).strip()
    return f"{base} (pooled)" if base else "pooled-batches"


def _with_residual_picks(prov: pd.DataFrame, res, ts: pd.DataFrame,
                         group_by: str) -> pd.DataFrame:
    """The pooled selection table plus the episode stage's picks (assign_batch.run
    returns them as `episode_samples`, role 'episode'), then the residual stage's
    (`residual_samples`, role 'residual') and the evidence top-up's (`topup_samples`, role
    'topup', with `topup_lines`; a re-run file keeps its row and gains its `topup_lines`),
    each numbered on after the rows before it
    and labelled with their group -- the same rows `assign_batch.run` appends to
    tables/selected_samples.csv on the single-batch path. Unchanged when the stages
    picked nothing (or were off)."""
    for key in ("episode_samples", "residual_samples", "topup_samples"):
        prov = _with_stage_picks(prov, res.get(key) if isinstance(res, dict) else None, ts, group_by)
    reruns = (res.get("topup_reruns") or {}) if isinstance(res, dict) else {}
    if reruns:
        # an evidence top-up re-run keeps its row (its role) and names the lines it was re-run for
        prov = prov.copy()
        prov["topup_lines"] = [reruns.get(str(s_), v) for s_, v in
                               zip(prov["sample_item_id"],
                                   prov["topup_lines"] if "topup_lines" in prov.columns else [np.nan] * len(prov))]
    return prov


def _with_stage_picks(prov: pd.DataFrame, rsel, ts: pd.DataFrame, group_by: str) -> pd.DataFrame:
    """`prov` plus one stage's picks `rsel` (numbered on, with their group and name); `prov`
    itself when there are none."""
    if rsel is None or not len(rsel):
        return prov
    rsel = rsel.copy()
    rsel["pick"] = np.arange(len(prov) + 1, len(prov) + 1 + len(rsel))
    by_sample = ts.drop_duplicates("sample_item_id").set_index("sample_item_id")
    g = by_sample[group_by].reindex(rsel["sample_item_id"])
    rsel[group_by] = g.astype(str).where(g.notna(), SS.UNGROUPED).to_numpy()
    # the trimmed table AB.run selected from carries no names; the pooled one does
    if "sample_item_name" in by_sample.columns and "sample_item_name" not in rsel.columns:
        rsel["sample_item_name"] = by_sample["sample_item_name"].reindex(
            rsel["sample_item_id"]).to_numpy()
    return pd.concat([prov, rsel], ignore_index=True)


def pool_series_columns(ts_cols, group_by: str, columns) -> list:
    """The columns of the pooled table that `run_pooled_batches` reads after its selection: the TS
    columns (the assignment, the reports' series, the per-group slices, the run's sample ids), the
    group column (the per-group reports, the residual picks' groups) and `sample_item_name` when the
    table has it (the residual picks' names, `_with_residual_picks`), in that order."""
    cols = set(columns)
    keep = [c for c in ts_cols if c in cols] + [group_by]
    if "sample_item_name" in cols:
        keep.append("sample_item_name")
    return list(dict.fromkeys(keep))


def pool_topup_line(rec: dict) -> str:
    """The pooled run's one log line for the evidence top-up (batch_summary selection.evidence_topup)."""
    if rec.get("skipped"):
        return f"[pool] evidence top-up: skipped ({rec['skipped']})"
    return (f"[pool] evidence top-up: {rec.get('n_short', 0)} short line(s), {rec.get('n_short_with_candidate', 0)} "
            f"with a pool file; {rec.get('n_files_new', 0)} new + {rec.get('n_files_rerun', 0)} re-run file(s), "
            f"{rec.get('n_line_reads', 0)} line reads over {len(rec.get('rounds') or [])} round(s); "
            f"{rec.get('n_reached', 0)} reached {rec.get('nmin')} testable files, {rec.get('n_exhausted', 0)} exhausted, "
            f"{rec.get('n_memory_guard', 0)} held by the memory guard, {rec.get('n_no_progress', 0)} stalled (no "
            f"progress), {rec.get('n_cap', 0)} at the loop backstop, {rec.get('n_unnamed', 0)} unnamed "
            f"(stop={rec.get('stop_reason')})")


#: rows above which a pool-wide episode pass ('pool' / 'both' scope) is called out as a memory risk:
#: that pass runs one `episode_universe` over EVERY pool row (sampling.pool_episode_universe), about 5x
#: the 'group' scope's peak in a synthetic 200k-row test (~0.7 kB per pool row against ~0.15 kB)
POOL_SCOPE_ROWS_WARN = 2_000_000


def pool_episode_scope_note(n_rows: int, scope: str, *, episodes: bool = True) -> str | None:
    """The run log's memory warning for a pool-wide episode pass: None for scope 'group' (the
    default), the stage off, or a pool of at most POOL_SCOPE_ROWS_WARN rows; else one line naming
    the rows and the rough peak the pass adds (~0.7 kB per row, synthetic measure)."""
    if not episodes or scope not in ("pool", "both") or int(n_rows) <= POOL_SCOPE_ROWS_WARN:
        return None
    return (f"[pool] WARNING: --episode-scope {scope} runs one episode universe over all {int(n_rows):,} pool rows "
            f"(roughly {int(n_rows) * 0.7e3 / 1e9:.1f} GB extra at its peak, about 5x the 'group' scope); "
            "use 'group' on a pool this size unless an episode crosses groups")


def pool_sample_groups(ts: pd.DataFrame, group_by: str) -> dict:
    """{sample id (str) -> its group (str)} over the pooled table: the group of the sample's first
    row, `sampling.UNGROUPED` where it has none (the pooled episode stage's `episode_groups`)."""
    first = ts.groupby("sample_item_id", observed=True, sort=True)[group_by].first()
    return {str(k): (SS.UNGROUPED if pd.isna(v) else str(v)) for k, v in first.items()}


def _slim_pool_series(ts: pd.DataFrame, ts_cols, group_by: str) -> pd.DataFrame:
    """The pooled table cut to `pool_series_columns`, the kept columns COPIED with their dtypes, index
    and attrs, so no block of the loader's frame stays referenced and its other columns are freed
    with it. The frame itself when it holds nothing else. The two label columns outside the TS
    columns (the group column, sample_item_name) are held as categories when they are string
    columns (`_compact_labels`): the run reads them only as text, per sample or per group."""
    keep = pool_series_columns(ts_cols, group_by, ts.columns)
    if len(keep) == ts.shape[1]:
        return ts
    return _compact_labels(ts[keep].copy(deep=True), [c for c in keep if c not in set(ts_cols)])


def _compact_labels(ts: pd.DataFrame, cols) -> pd.DataFrame:
    """`ts` with each of `cols` that is a string column re-held as a categorical of the same strings
    (a small int code per row instead of the string). Its two readers after the selection read the
    same values from it: `astype(str)` (missing stays missing, 'nan' stays the string 'nan') and
    `to_numpy()` (the strings, missing as NaN) -- the per-group report slices and the residual
    picks' group and name (`_with_residual_picks`). A column of any other dtype is left as it is."""
    for c in cols:
        if c in ts.columns and isinstance(ts[c].dtype, pd.StringDtype) and ts[c].dtype.na_value is np.nan:
            ts[c] = ts[c].astype("category")
    return ts


def _write_selected_samples(run_dir: str, prov) -> None:
    """Emit tables/selected_samples.csv (the report's assigned-samples section
    reads it). The pooled path passes sample_ids= to assign_batch.run, which skips
    that module's own writer, so we write the union provenance here instead."""
    tab = PT.run_paths(run_dir).ensure().tables
    prov.to_csv(os.path.join(tab, "selected_samples.csv"), index=False)


def _stage_pool_child(pool_dir: str, child_dir: str, group_prov) -> None:
    """Populate a per-group report folder from the finished pool run: the shared
    unified ledger + per-file ledgers + batch summary, plus this group's own
    selected-samples table. ONE place that knows what a report needs from a run
    folder, so a new report input is added here rather than silently missed."""
    import shutil
    for name in ("merged_ledger.csv", "batch_summary.json"):
        src = os.path.join(pool_dir, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(child_dir, name))
    pf_src = os.path.join(pool_dir, "per_file")
    if os.path.isdir(pf_src):
        shutil.copytree(pf_src, os.path.join(child_dir, "per_file"), dirs_exist_ok=True)
    _write_selected_samples(child_dir, group_prov)


def run_pooled_batches(*, batches: str, dataset: str | None = None,
                       reagent: str = "auto", base_out: str,
                       out_name: str | None = None,
                       group_by: str = "sample_batch_name", ts=None, when=None,
                       subject: str | None = None, amine_r_min: float = 0.6,
                       do_report: bool = True, per_group_reports: bool = True,
                       config: str | None = None, k_min: int = SS.K_MIN,
                       k_max: int = SS.K_MAX, min_gain: float = SS.MIN_GAIN,
                       residual: bool = SS.RESIDUAL_DEFAULT,
                       bright_sn: float = SS.BRIGHT_SN, targeted: bool = SS.TARGETED_DEFAULT,
                       residual_min_cps: float | None = None,
                       residual_k_max: int | None = SS.RESIDUAL_K_MAX,
                       episodes: bool = SS.EPISODE_POOL_DEFAULT,
                       k_episode_max: int | None = SS.K_EPISODE_MAX,
                       k_episode_group_max: int | None = SS.K_EPISODE_GROUP_MAX,
                       episode_scope: str = SS.POOL_EPISODE_SCOPE,
                       episode_evidence: str = EE.MODE,
                       episode_full_search: bool = False,
                       evidence_topup: bool = TU.POOL_DEFAULT, evidence_topup_tof: bool = False,
                       occurrence_min: float | None = None,
                       height_cutoff_x_edge: float | None = None,
                       height_cutoff_cps: float | None = None,
                       side_channels=None,
                       tof_flag_mz: float | None = None,
                       mass_axis: str = "auto",
                       axis_fingerprints: str = "auto", axis_fingerprint_dir: str | None = None,
                       tier_calibration: str | None = None, tier_calibration_lent: bool = False,
                       tier_calibration_force: bool = False,
                       n_jobs: int | None = None, log=print, **assign_kw) -> dict:
    """Pool the batches matching `batches` (a regex over batch names) into ONE
    unified ledger, then emit a whole-pool report plus one report per group.

    The value: for a campaign split into many batches of the SAME chemistry (e.g.
    per-zone / per-segment batches of one mode x range), a single unified ledger is the
    right peak list -- every analyte present ANYWHERE is discovered once, and each
    group's own time series is then read against that shared list. Selection is ONE
    greedy presence set-cover over the pooled table (`sampling.select_cover_samples`
    with `group_col`): because the objective is presence, not brightness, a loud
    group cannot hog the picks, and the per-group achieved coverage is recorded in
    `batch_summary.json['selection']['coverage_by_group']` so a starved group would
    be visible. `A.run` fetches each selected sample's peaks from the server itself;
    the pooled `ts` only drives selection, clustering and the amine gate, so it is
    trimmed to the TS columns for the workers.

    `side_channels` is the `--side-channels` choice, as in `run_batch`; so are
    `mass_axis`, `axis_fingerprints` and `axis_fingerprint_dir` (a pool of several
    batches is measured but not corrected, so its fingerprints are not read; a
    one-batch pool behaves like a batch).

    THE POOLED EPISODE STAGE (sampling module note; `episodes`, OFF by default --
    `sampling.EPISODE_POOL_DEFAULT`, unlike `run_batch`'s `EPISODE_DEFAULT`; `episodes=True`
    / `peaky pool --episodes` turns it on): right after the cover, each group's short bright episodes (the
    group's own universe, as its batch's; `episode_scope` 'group', the default --
    'pool' / 'both' add the whole pool's own) get their peak files and neighbours,
    assigned, targeted and flagged as a batch's episode picks are;
    `k_episode_group_max` caps the files added per group and `k_episode_max` the
    pool's total (both None by default: each group as its batch). The picks are
    listed in tables/selected_samples.csv (role 'episode', with their group), the
    record is batch_summary.json['selection']['episodes'] (`by_group`: the per-group
    counts) and tables/episodes.csv. `episodes=False` (the default) gives the pool
    without the stage, byte for byte. The picks are targeted as a batch's are (the units each
    newly holds plus its episodes' units); `episode_full_search=True` assigns them in
    full instead (a line the cover already holds -- not episodic, not newly held --
    is then read in the episode files too, at a full file's cost each).

    `group_by` is the column that splits the pool (default `sample_batch_name`: one
    group per matched batch). Per-group reports share the unified `merged_ledger.csv`
    + `per_file/` (copied in) and re-cluster on that group's TS slice only.

    Returns {ctx, assign, groups, group_runs, selection, cluster, vk, report_pdf}.
    """
    from peaky.batch import assign_batch as AB

    HC.check_switches()                       # a bad halogen-cluster switch value stops here, before any work
    t_start = time.time()                        # whole-pipeline wall clock
    cfg = gate_config(assign_kw.pop("cfg", None), occurrence_min=occurrence_min,
                      height_cutoff_x_edge=height_cutoff_x_edge,
                      height_cutoff_cps=height_cutoff_cps)
    tof_flag_config(cfg, tof_flag_mz)
    tier_calibration_config(cfg, tier_calibration, tier_calibration_lent, force=tier_calibration_force, log=log)
    assign_kw["cfg"] = cfg
    when = when or datetime.now(timezone.utc)     # ONE stamp: pool + every group ctx agree
    if isinstance(ts, str):
        ts = pd.read_parquet(os.path.expanduser(ts))
    if ts is None:
        log("[phase] fetch")
        log(f"[pool] loading pooled TS for /{batches}/ in {dataset!r} ...")
        ts = IO.fetch_pooled_peaks(IO.connect(), dataset, batches)
    ts = TS.collapse_peak_matches(ts, log=log)
    # a series fed back from a run that corrected its axis goes back to the
    # server's axis first (assign_batch.restore_axis), before anything trims it
    ts = AB.restore_axis(ts, log=log)
    # P (L0): the pool isotopologue gate's float32 area store, taken here -- the slim series below
    # carries no `area` (TS_COLS) -- whenever the series has areas and PEAKY_POOL_GATE_AREA is on. No
    # roster column decides it (a pooled series carries no `instrument_type`): the run keeps it only
    # for a batch it MEASURES Orbitrap-class and releases it at its class step otherwise (assign_batch.run)
    gate_area = IC.pool_gate_area(ts, log=log)
    AB._release_heap()      # the reader's and the collapse's freed buffers back to the system (no frame changes)
    # the reagent on the FULL pooled table, as run_batch does: auto-detect reads
    # the server's ionization_mechanism column, which the ts_cols trim below drops
    prof = P.resolve(reagent, ts, config=config)
    if group_by not in ts.columns:
        raise ValueError(f"group_by {group_by!r} not in pooled peaks "
                         f"(got {list(ts.columns)[:8]})")
    n_ungrouped = int(ts[group_by].isna().sum())
    if n_ungrouped:
        log(f"[pool] WARNING: {n_ungrouped} peak rows have no {group_by!r} value "
            f"-- their samples still count for selection (their bins are real), "
            f"but they group under {SS.UNGROUPED!r} and get no per-group report")
    log(f"[pool] {len(ts):,} peak rows, {ts['sample_item_id'].nunique()} samples, "
        f"{ts[group_by].nunique()} groups by {group_by!r}")

    log("[phase] select")
    prov = SS.select_cover_samples(ts, group_col=group_by, k_min=k_min, k_max=k_max,
                                   min_gain=min_gain, tol_ppm=SS.BATCH_TOL_PPM)
    selection = dict(prov.attrs.get("selection", {}))
    union = prov["sample_item_id"].tolist()
    # every group gets a report, picked-from or not (a group can be fully covered
    # by another group's samples); sorted so the order is stable across runs.
    groups = sorted(ts[group_by].dropna().astype(str).unique())
    log(f"[pool] {SS.describe(selection)}")
    log("[pool] per group: " + "; ".join(
        f"{g}: {selection.get('picks_by_group', {}).get(g, 0)} picks, "
        f"{selection.get('coverage_by_group', {}).get(g, 0):.0%} of its bins covered"
        for g in groups))
    _warn = SS.k_max_warning(selection)
    if _warn:
        log(f"[pool] WARNING: {_warn}")

    # trim to the TS columns so the worker-side parquet stays small (A.run fetches
    # each sample's assignment peaks itself; ts only drives selection/cluster/amine).
    ts_cols = [c for c in TS_COLS if c in ts.columns]
    # same one-multiple-per-run rule as run_batch, onto the same cfg (see there)
    P.apply_height_cutoff_x_edge(cfg, prof)
    P.apply_ion_only_channels(cfg, prof)
    P.apply_side_channels(cfg, prof, explicit=side_channels)
    cfg_snapshot = copy.deepcopy(cfg)        # pre-assign, as in run_batch (see there)
    pool_label = out_name or pool_name(batches)
    ctx = make_run_context(base_out, pool_label, prof, when=when, dataset=dataset)
    log(f"[pool] {ctx.run_id} -> {ctx.out_dir}")
    prov.to_csv(os.path.join(ctx.out_dir, "selection_provenance.csv"), index=False)

    # batch= carries the pool identity: it names batch_summary AND -- with the
    # dataset name -- is what reflists.resolve_context_tags reads to unlock
    # chemistry-specific reference lists (a pool or dataset named e.g.
    # 'apinene ...' -> the monoterpene list).
    log("[phase] assign")
    # one wave per pool would correct each batch by the others' axis: a pool of
    # several batches is measured as one but not corrected
    n_batches = (ts["sample_batch_name"].nunique() if "sample_batch_name" in ts.columns
                 else len(groups))
    hold = (f"a pool of {n_batches} batches may sit on {n_batches} axes: measured as one, "
            "not corrected (correct each with `peaky batch`)") if n_batches > 1 else None
    # every later reader of the pooled table reads these columns only: the loader's other
    # columns (most of its bytes) are not held through the assignment and the reports
    ts = _slim_pool_series(ts, ts_cols, group_by)
    if gate_area is not None:
        # P (L1): the store is read only against the frame it was cut for (index + sample id); the
        # fingerprint of that frame is taken by the run once it has measured an Orbitrap class (seal)
        gate_area.defer_fingerprint(ts)
    AB._release_heap()
    # the pooled episode stage reads each sample's group (assign_batch.run, episode_groups=);
    # off, nothing of it reaches the assignment and the pool is the pool without the stage
    ep_kw = ({"episode_groups": pool_sample_groups(ts, group_by), "k_episode_max": k_episode_max,
              "k_episode_group_max": k_episode_group_max, "episode_scope": episode_scope,
              **({"episode_targeted": False} if episode_full_search else {})}
             if episodes else {})
    _scope_note = pool_episode_scope_note(len(ts), episode_scope, episodes=episodes)
    if _scope_note:
        log(_scope_note)
    try:
        res = AB.run(peaks=ts[ts_cols], ts_peaks=ts[ts_cols], reagent=prof.name,
                     batch=pool_label, dataset=dataset, sample_ids=union,
                     selection_meta=selection, episodes=episodes, episode_evidence=episode_evidence,
                     **ep_kw, evidence_topup=evidence_topup, evidence_topup_tof=evidence_topup_tof,
                     residual=residual, bright_sn=bright_sn, targeted=targeted,
                     residual_min_cps=residual_min_cps, residual_k_max=residual_k_max,
                     out_dir=ctx.out_dir, amine_r_min=amine_r_min, mass_axis=mass_axis,
                     mass_axis_hold=hold, axis_fingerprints=axis_fingerprints,
                     axis_fingerprint_dir=axis_fingerprint_dir, n_jobs=n_jobs, log=log,
                     **({"gate_area": gate_area} if gate_area is not None else {}), **assign_kw)
    finally:
        # never outlive the run, a failed one included; this run's samples only
        IO.clear_axis_correction(ts["sample_item_id"].astype(str).unique())
        IO.clear_batch_snr_verdict(ts["sample_item_id"].astype(str).unique())
    gate_area = None
    # the report's selected-samples section reads tables/selected_samples.csv;
    # the sample_ids= path skips AB.run's own writer, so emit it from the union prov
    # -- plus the residual stage's picks, which AB.run hands back (the pooled table
    # carries the group column, so they can be labelled and listed per group too).
    prov = _with_residual_picks(prov, res, ts, group_by)
    _write_selected_samples(ctx.out_dir, prov)
    _ep = ((res.get("summary") or {}).get("selection") or {}).get("episodes") if isinstance(res, dict) else None
    if episodes and isinstance(_ep, dict):
        log(f"[pool] episode stage: {_ep.get('k', 0)} file(s) added over {_ep.get('n_episodes', 0)} episode(s) "
            f"(cap {_ep.get('k_max')} total, {_ep.get('k_group_max')} per group; stop={_ep.get('stop_reason')}); "
            "per group: " + "; ".join(f"{g}: {r.get('k', 0)} added, {r.get('n_episodes', 0)} episode(s)"
                                      for g, r in (_ep.get("by_group") or {}).items()))
    _tu = ((res.get("summary") or {}).get("selection") or {}).get("evidence_topup") if isinstance(res, dict) else None
    if evidence_topup and isinstance(_tu, dict):
        log(pool_topup_line(_tu))
    gen = generate_report(ctx, _report_ts(ctx, ts[ts_cols], res), subject=subject,
                          do_report=do_report, log=log,
                          report_ts_path=_report_ts_path(ctx, res, log=log) if do_report else None)

    group_runs = []
    if per_group_reports:
        gcol = ts[group_by].astype(str)
        for g in groups:
            dfg = ts.loc[gcol == g, ts_cols]           # label-safe slice on ts itself
            gctx = make_run_context(base_out, g, prof, when=when, dataset=dataset)
            _stage_pool_child(ctx.out_dir, gctx.out_dir,
                              prov[prov[group_by].astype(str) == g])
            # a pool that applied a band-step frame past the report's 8-ppm match: the
            # group's tables read its slice of the corrected series (its merged ledger,
            # staged above, is on the corrected axis); else its raw slice, as before
            gpath = (_group_report_ts_path(gctx, res, dfg["sample_item_id"].unique(), log=log)
                     if do_report and "sample_item_id" in dfg.columns else None)
            generate_report(gctx, dfg, subject=subject, do_report=do_report, log=log, report_ts_path=gpath)
            group_runs.append(gctx.out_dir)
            log(f"[pool] group {g!r} report -> {gctx.out_dir}")

    # provenance parity with run_batch: pin the pool run to its code/data/config/output.
    from peaky.reporting import provenance as PV
    log("[phase] provenance")
    summ = res.get("summary", {}) if isinstance(res, dict) else {}
    PV.record_run(
        run_dir=ctx.out_dir, base_out=os.path.expanduser(base_out),
        batch_name=pool_label, dataset=dataset, sample_ids=union, reagent=prof.name,
        cfg=cfg_snapshot, ts_path=ctx.ts_path,       # carries the resolved x_edge
        lists=summ.get("lists"),
        profile_channels=_profile_channels(prof),
        axis_fingerprints=_axis_fingerprint_inputs(summ),
        counts={"merged_M0": summ.get("merged_M0"),
                "merged_tiers": summ.get("merged_tiers"),
                # the claim each merged row's level supports, beside its tier
                # ({claim: n} over evidence.CLAIM_KEYS)
                "merged_claims": (summ.get("claims") or {}).get("merged"),
                "n_samples": summ.get("n_files"), "n_groups": len(groups),
                "selection": summ.get("selection"),
                "admission": summ.get("admission"),
                "gate": summ.get("gate"), "traces": summ.get("traces"),
                # the batch's mass scale: measured scatter + the merge / stamping
                # windows sized from it (a run-derived count, like the admission
                # threshold: the config fingerprint holds only the binning knob)
                "mass_scale": summ.get("mass_scale"),
                "mass_axis": _manifest_mass_axis(summ.get("mass_axis")),
                **_switch_record(summ),
                "tof_flag": summ.get("tof_flag")},
        extra={"pattern_scoring": summ.get("pattern_scoring") or {}},
        created_utc=ctx.when.isoformat(), log=log)
    HC.stamp_run_key(ctx.out_dir, log=log)       # S6, as in run_batch
    elapsed = round(time.time() - t_start, 1)
    log(f"[pool] pipeline finished in {elapsed:.1f}s "
        f"(assign {summ.get('elapsed_s', '?')}s)")
    return {"ctx": ctx, "assign": res, "groups": groups, "group_runs": group_runs,
            "selection": prov, "elapsed_s": elapsed, **gen}
