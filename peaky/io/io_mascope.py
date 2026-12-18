"""The ONLY module that talks to Mascope.

It wraps the mascope-sdk MascopeClient and exposes exactly the operations the
pipeline needs:

  * connect()                  -- build a client from ~/.mascope/.env
  * fetch_peaks()              -- pull + cache the raw peak table
  * resolve_mechanism_ids()    -- ionization name -> id
  * query_candidates()         -- cheminfo formula enumerator for one m/z
  * score_candidates()         -- match_compounds -> flat per-isotopologue table
  * fetch_ms2_summary/_spectra/_ms1(), fetch_sample_record() -- one sample's MS2
                                  payloads (Mascope >= 1.8), read into tables by
                                  peaky/ms2/sources.py
  * fetch_ms2_timeseries(), fetch_file_metadata(), fetch_sample_files() -- the
                                  per-scan MS2 source's: a group's scan times, a
                                  raw file's per-scan trailers and centroids, an
                                  instrument's file listing (peaky/ms2/scans.py)
  * timeseries_status(), ensure_peak_timeseries(), fetch_window_peaks(),
    fetch_slice_peaks()     -- long files read in time slices (batch/slices.py):
                                  which peaks lack a per-scan time series, computing
                                  them one peak at a time with a resumable ledger,
                                  the time-ranged reads of each slice (caches keyed
                                  on the server's peak list, one run per sample)

The scoring oracle is Mascope: match_compounds returns a compound -> ion ->
isotopologue tree, every node carrying its own match_score and (for isotopes)
the attributed sample_peak_id. flatten_match_tree() turns that tree into a flat
table and is a PURE function, unit-tested offline against a captured fixture.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from peaky.io.replay import ReplayGuardedCache as _GuardedCache

__version__ = "0.11.0"  # 0.11.0: [M]-. joins ADDUCT_TO_MECH as a PROFILE_ONLY_ADDUCTS channel (never detected, never a mass-error anchor);
#                          0.10.3: scoring_for_sample lets a dropped connection through inside a batch's per-file retry (io.netwait);
#                          sample_state_restorer (the retried file starts from the per-sample state before its first attempt)
#                          0.10.2: merge fix: fetch_slice_peaks' key holds each sliced sample's axis correction.
#                          0.10.1: merged: 0.9.2 + replay 0.10.0. The slice fetchers
#                          (fetch_slice_peaks whole, keyed on the slice plan; fetch_window_peaks, ensure_peak_timeseries,
#                          timeseries_status) are @recorded: a replay serves their answers and never reads the slice cache.
#                          replay 0.10.0: + record / replay (peaky/io/replay.py): connect() serves $PEAKY_REPLAY_DIR /
#                          records under $PEAKY_RECORD_DIR, fetch_peaks / fetch_axis_fingerprint
#                          answers are recorded past their disk caches, fetch_spectrum.
#                          0.9.2: merge: the decoy arm's batch S/N verdict + the registry's thread note (0.8.3 on the
#                          brightness branch) onto the slice fetchers.
#                          TOF 0.8.1 (merged): + the TOF error model per sample (set_tof_error), off on a Poisson-fallback S/N.
#                          0.9.1: the slice caches keyed on the server's peak list (peak_list_fingerprint; a
#                          re-pick discards them), atomic cache writes, a per-sample lock, a 403 stops a
#                          time-series run, a 500 is ledgered failed-transient, slice m/z axis-corrected.
#                          0.9.0: + the time-slice fetchers (timeseries_status,
#                          ensure_peak_timeseries with its per-peak ledger, fetch_window_peaks,
#                          fetch_slice_peaks; batch/slices.py).
#                          0.8.3: a stand-in (decoy arm) reads the batch S/N verdict its measured sample was judged
#                          by, or one registered under its own id; the registry's thread note (one process, MCP threads)
#                          0.8.2: set_batch_snr_verdict: a sample that cannot judge its S/N column takes the batch's
#                          banded verdict in its snapshot (snr_decided_by 'batch'), never its file-wide rho
#                          0.8.1: the snapshot records how the S/N column was judged (snr_decided_by, snr_spearman_file /
#                          _band: local_scoring.assess_snr reads it within m/z bands).
#                          0.8.0: + the per-scan MS2 fetchers: fetch_file_metadata (a raw file's /metadata), fetch_sample_files (the file listing,
#                          FileListTruncated at its page cap), fetch_ms2_timeseries. 0.7.0: + the MS2 fetchers (fetch_ms2_*; a refused summary is typed,
#                          MS2SummaryRefused; an HTTP error is retried by its status
#                          only: an MS2 500, the API's own 403 and the MS2 compute
#                          504 are final) + server_error_text / is_sample_error /
#                          is_api_403 / is_ms2_compute_timeout. 0.6.0: modern (datasets-based)
#                          servers only; a batch is settled
#                          ONCE (exact id > exact name > unique substring) and the
#                          time series is loaded by that exact name (resolve_batch);
#                          the peaks read carries signal_to_noise and the sample
#                          carries a fitted PatternScoring

# Credential .env search order. The long-running MCP server holds a STALE in-memory
# token and 401s; the SDK reads the live file, so always load from disk.
# Precedence: --env / $MASCOPE_ENV > a PROJECT-LOCAL .env (the repo root, next to
# pyproject.toml/the package — clone-and-go — or the current dir) > the home
# locations (~/.mascope/.env is the canonical shared one).
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../peaky (the PACKAGE dir)
# The clone root is the PARENT of the package dir (paths.PKG_ROOT's parent) --
# that is where pyproject.toml and the repo-root .env live. Deriving it from
# _PKG_DIR keeps it right for an editable install (where the package dir sits
# inside the clone) without importing peaky.paths (a cycle: paths is imported
# by peaky.io's siblings).
_REPO_ENV = os.path.join(os.path.dirname(_PKG_DIR), ".env")              # repo-root/.env (editable install)
CANONICAL_ENV = "~/.mascope/.env"
ENV_SEARCH = [_REPO_ENV, ".env", CANONICAL_ENV, "~/mascope-mcp/.env",
              "~/.claude/skills/mascope-sdk/.env"]
CACHE_ROOT = Path(os.path.expanduser("~/.mascope-assign-cache"))

#: The fit score every candidate is scored with. Stamped on a published run so
#: a v1 reference and a v2 one are told apart in the store rather than by date.
SCORE_VERSION = 2

#: Anchors below which no offset is claimed either. A median and a robust spread
#: are not the same measurement: the spread needs a distribution
#: (`MASS_ACCURACY_MIN_ANCHORS`), the median needs fewer points. Discarding the
#: offset because the width could not be fitted is not the cautious choice it
#: looks like - it asserts the instrument sits on calibration, which on a source
#: that sits 1.2 ppm low charges that error to every candidate and to none of its
#: rivals equally, since the rival with the compensating error then scores best.
#:
#: Five, not three, and the reason is what an anchor can be. An anchor is a peak
#: the server matched to a known species within the instrument's MATCHING window,
#: which on a TOF is 15 ppm - five times its accuracy - so a mis-match sits in
#: the set looking like a measurement. Three anchors, two of them mis-matched to
#: the same wrong species, put the median on the mis-match: on a bromide TOF that
#: produced an offset of -10.4 ppm for a source the engine measures within 0.3
#: ppm of calibration. Two bad anchors cannot carry a median of five.
MIN_OFFSET_ANCHORS = 5

#: Per-sample `(PatternScoring, snapshot)`, keyed by sample id (see
#: `scoring_for_sample` and `scoring_snapshot`). This and the per-sample caches below
#: are emptied when a replay begins and refuse, during one, an entry from before it
#: (replay.ReplayGuardedCache, clear_replay_caches).
_SCORING_CACHE: dict = _GuardedCache("_SCORING_CACHE")

#: Per-sample mass-dependent scoring centre (C42): a `masscal.MassTrend` the
#: sample's own calibration accepted (`set_scoring_trend`, from assign.run) or
#: its stand-in inherited with a measured sample's snapshot. Candidates of a
#: sample listed here are scored against the trend's centre at each line's m/z
#: instead of the snapshot's one offset. `_SCORING_TREND_INHERITED` holds the
#: ids whose trend came with the snapshot, which a new run keeps.
_SCORING_TREND: dict = _GuardedCache("_SCORING_TREND")
_SCORING_TREND_INHERITED: set = set()

#: Per-sample isotope-line scoring (assignment/iso_response.py): {"col": "area" | "height", "resp": a fitted
#: response dict or None}. assign.run records it for every run (`PassConfig.iso_response`; "height" when off):
#: the local scorer reads every line's ratio by `col` and, with a response, matches a minor C / O line in
#: the band [the response's lower end at the line's expected S/N, its natural share] (iso_response.band).
#: Absent: height, against the natural abundance. A TOF-class run adds "tof" (`set_tof_lines`): its width model,
#: detection edge and M+1 model, under which the local scorer reads its minor lines as a TOF shows them
#: (local_scoring.score_candidates_local `tof_lines`, assignment/tof_m1.py).
#: `_ISO_SCORING_INHERITED` holds the ids whose scoring came with a stand-in's snapshot, which a new run keeps.
_ISO_SCORING: dict = _GuardedCache("_ISO_SCORING")
_ISO_SCORING_INHERITED: set = set()

#: The batch's m/z-axis correction (`peaky batch --mass-axis`): a
#: `batch.axislock.AxisModel`, a `wave.WaveFit` (batch.massqc.correction) or, under
#: a band-step frame (batch.axisframe), the sample's own `FrameItem`, per sample id. `fetch_peaks` hands
#: back every listed sample's peak table (an offline one included) with `mz`
#: corrected by it in its scope (massqc.apply_correction); the disk cache keeps
#: the server's m/z. assign_batch.run sets it for its own samples, hands it to
#: each spawned worker and clears those samples when it returns; the pipeline
#: clears them again whether the run returned or raised. Keyed by sample, so a
#: run never clears another run's samples (the MCP server runs jobs on threads of
#: one process); runs that SHARE samples share their correction and its clears --
#: a single-sample job on a sample of a batch that is running is served that
#: batch's correction, and loses its cached scoring when the batch clears it.
_AXIS: dict = {}

#: The batch's banded S/N verdict (local_scoring.assess_snr_batch's summary['batch_verdict']), per sample
#: id: a sample whose own peak table cannot judge its S/N column (fewer than 3 qualifying m/z bands or
#: too few peaks; local_scoring module note, TOO FEW BANDS) is judged by it in its scoring snapshot,
#: exactly as the selection's brightness judged it. assign_batch.run sets it for its own samples after
#: the brightness record, hands it to each spawned worker and clears those samples when it exits, by
#: any route (returned or raised: assign_batch._clears_batch_snr_verdict); the pipeline clears them again.
#: Absent: such a sample keeps its server column unjudged.
#: THREADS: the registry is one dict per PROCESS, keyed by sample id, like `_AXIS`. The MCP server runs
#: jobs on threads of one process, so two jobs see each other's entries: runs on DISJOINT samples never
#: interfere (each sets and clears its own ids only), but a single-sample job on a sample of a batch that
#: is running is judged by that batch's verdict, and loses it -- and its cached scoring -- when the batch
#: clears it. A per-run key would need the run id threaded through every scorer call (scoring_for_sample
#: knows only the sample); the shared-sample case is the axis correction's too and is accepted the same way.
_BATCH_SNR: dict = {}

#: Per-sample SELF-CENTRE (assignment/selfcentre.py): `{"mu_ppm": float, ...the
#: measurement}` for an anchorless Orbitrap sample the batch's axis did not reach,
#: whose own backbone (chosen without the mass term) put its centre off zero.
#: `scoring_for_sample` scores such a sample at it (`mu_source` "self") instead of
#: an assumed zero; a sample with its own anchors or an axis correction never reads
#: it. Set by the sample's own run (assign.run), forgotten by its next run, by a
#: re-registration and with the batch's axis correction.
_SELF_CENTRE: dict = _GuardedCache("_SELF_CENTRE")


def set_axis_correction(sample_ids, wave) -> None:
    """Correct the m/z of every peak table `fetch_peaks` serves for `sample_ids`
    by `wave` (a `batch.wave.WaveFit`, a `batch.axislock.AxisModel`, a
    `batch.axisframe.FrameSet`, or any one's `as_dict`; None clears them). A frame
    is per item: each sample is served its own `FrameItem` (`FrameSet.for_item`),
    and a sample the frame does not hold is served uncorrected, with a warning
    (the frame is all-or-nothing over a batch, so this names a caller's mistake).
    Replaces those samples' previous correction, and drops their cached scoring
    and scoring trend, which were read off the other axis."""
    from peaky.batch.massqc import fit_from_record
    ids = [str(s) for s in sample_ids]
    clear_axis_correction(ids)
    if wave is None:
        return
    fit = fit_from_record(wave)
    if hasattr(fit, "for_item"):              # a band-step frame: one map per item
        for sid in ids:
            try:
                _AXIS[sid] = fit.for_item(sid)
            except KeyError:
                from loguru import logger
                logger.warning("sample {}: the batch's axis frame holds no map for it; its "
                               "peaks are served on the server's axis", sid)
        return
    for sid in ids:
        _AXIS[sid] = fit


def clear_axis_correction(sample_ids=None) -> None:
    """Forget the axis correction of `sample_ids` (every sample when None), with
    the scoring cached and the trend and self-centre fitted on the corrected axis."""
    ids = list(_AXIS) if sample_ids is None else [str(s) for s in sample_ids]
    for sid in ids:
        _AXIS.pop(sid, None)
        _SCORING_CACHE.pop(sid, None)
        reset_scoring_trend(sid)
        _SELF_CENTRE.pop(sid, None)


def set_batch_snr_verdict(sample_ids, verdict) -> None:
    """Judge the S/N column of `sample_ids` that cannot judge themselves by the
    batch's banded `verdict` (local_scoring.batch_verdict_of; None or a verdict
    without a source clears them). Drops those samples' cached scoring, whose
    snapshot recorded the earlier verdict."""
    from peaky.io import local_scoring
    ids = [str(s) for s in sample_ids]
    clear_batch_snr_verdict(ids)
    if local_scoring._usable_batch_verdict(verdict) is None:
        return
    for sid in ids:
        _BATCH_SNR[sid] = dict(verdict)


def clear_batch_snr_verdict(sample_ids=None) -> None:
    """Forget the batch S/N verdict of `sample_ids` (every sample when None) and their cached scoring."""
    ids = list(_BATCH_SNR) if sample_ids is None else [str(s) for s in sample_ids]
    for sid in ids:
        _BATCH_SNR.pop(sid, None)
        _SCORING_CACHE.pop(sid, None)


def batch_snr_verdict(sample_id):
    """The batch S/N verdict registered for this sample, or None."""
    return _BATCH_SNR.get(str(sample_id)) if sample_id is not None else None


def clear_replay_caches() -> None:
    """Empty the per-sample module caches a run fills from server answers (the scoring and its
    snapshot, the trend, the isotope scoring, the self-centre, and which of them a stand-in
    inherited): called by replay when a replay begins, so nothing an earlier live read of this
    process left here stands in for the record. The axis correction and the registered offline
    samples are a run's inputs, not server answers, and are kept."""
    _SCORING_CACHE.clear()
    _SCORING_TREND.clear()
    _SCORING_TREND_INHERITED.clear()
    _ISO_SCORING.clear()
    _ISO_SCORING_INHERITED.clear()
    _SELF_CENTRE.clear()


#: the per-sample stores one run of a sample reads and writes (sample_state_restorer)
_PER_SAMPLE_STORES = ("_SCORING_CACHE", "_SCORING_TREND", "_ISO_SCORING", "_SELF_CENTRE", "_TOF_ERROR",
                      "_ISO_MERGE", "_ISO_ABSENCE_PDET", "_ISO_ABSENCE_REAGENT_LINE", "_ISO_ABSENCE_COUNTS")
_PER_SAMPLE_FLAGS = ("_SCORING_TREND_INHERITED", "_ISO_SCORING_INHERITED")


def sample_state_restorer(sample_id):
    """Take the sample's per-sample module state now (its cached scoring and snapshot, trend, isotope
    scoring, self-centre, TOF error model, and which of them a stand-in inherited) and return a
    callable that puts exactly that state back: what a file re-run after a dropped connection
    (io.netwait.run_file_with_one_retry `reset`) starts from, so nothing its failed attempt left here
    (a scoring read while the record was unreadable) stands in for a fresh read. Reads only; a run
    that never calls the restorer is unchanged. The replay cache guard's generation of each entry is
    kept with it, so a restored entry is served under exactly the rule it was before."""
    import copy as _copy
    sid = str(sample_id)
    mod = globals()
    saved = {}
    for name in _PER_SAMPLE_STORES:
        store = mod[name]
        if dict.__contains__(store, sid):
            val = dict.__getitem__(store, sid)
            try:
                val = _copy.deepcopy(val)
            except Exception:                    # noqa: BLE001 -- an uncopyable entry is kept as is
                pass
            saved[name] = (True, val, getattr(store, "_gen", {}).get(sid))
        else:
            saved[name] = (False, None, None)
    flags = {name: sid in mod[name] for name in _PER_SAMPLE_FLAGS}

    def restore() -> None:
        for name, (present, val, gen) in saved.items():
            store = mod[name]
            if present:
                dict.__setitem__(store, sid, val)
                if hasattr(store, "_gen"):
                    store._gen[sid] = gen
            else:
                dict.pop(store, sid, None)
                if hasattr(store, "_gen"):
                    store._gen.pop(sid, None)
        for name, held in flags.items():
            (mod[name].add if held else mod[name].discard)(sid)
    return restore


def axis_correction(sample_id: str):
    """The correction (AxisModel / WaveFit / FrameItem) applied to this sample's m/z, or None."""
    return _AXIS.get(str(sample_id))


#: The served axis-fingerprint document's cache file, named for the schema version
#: this reader knows (batch.axisframe.VERSION): a reader of version 2 reads a fresh copy.
AXIS_FINGERPRINT_CACHE = "axis_fingerprint.v1.json"
#: The document statuses that are final for a file and so worth caching: `ok` (a
#: table of band anomalies) and `no_fingerprint` (the file was read and has none).
#: `missing`, `unavailable` and `error` can change once the server's backfill runs
#: or the raw file is restored, so they are fetched again on every run.
AXIS_FINGERPRINT_CACHED_STATUSES = ("ok", "no_fingerprint")
_AXIS_FINGERPRINT_ROUTE = "samples/{sid}/axis_fingerprint"


from peaky.io import replay as _RP  # noqa: E402 -- record / replay of the answers below


@_RP.recorded("fetch_axis_fingerprint", key=lambda client, sample_id, **_: str(sample_id),
              logs=True, lenient_default=None)
def fetch_axis_fingerprint(client, sample_id, *, use_cache: bool = True, cache_root: Path = CACHE_ROOT,
                           directory: str | None = None, log=None):
    """The Orbitrap axis-fingerprint document Mascope serves for a sample item
    (schema `mascope.axis_fingerprint`: per acquisition mode the band grid and the
    per-band spacing anomaly `s`, with an `item` block for the sample; read by
    batch.axisframe), or None when there is none to read -- NEVER raises into a
    batch: a fingerprint is a refinement, and every reason it is not there is
    logged (`log`, else loguru) and answered with None. The SDK's
    `client.samples.get_axis_fingerprint` (mascope-sdk >= 2026.10.28) is used
    when the installed SDK has it, else the SDK's generic GET of the same route,
    so an older SDK still reads a current server; a 404 (an older server, a file
    that is not an Orbitrap's), a sample the token may not read, a network error
    -- any exception -- is None with its reason (the server's message without its
    address, `server_error_text`). The served JSON is cached at
    `<cache_root>/<sample id>/axis_fingerprint.v1.json` (the documents whose
    status is final, AXIS_FINGERPRINT_CACHED_STATUSES, and whose fields have the
    schema's shape, batch.axisframe.document_shape_why: a malformed one is handed
    back for the reader to refuse and asked for again on the next run) and read
    from there first when `use_cache`; a cached copy of the wrong shape is fetched
    again. With `directory`, `<directory>/<sample id>.json` is read instead and
    the server is never asked (offline runs, documents computed locally, tests);
    a missing or unreadable file is None."""
    import json
    from peaky.batch.axisframe import document_shape_why
    sid = str(sample_id)

    def say(msg):
        if log is not None:
            log(f"[axis-fingerprint] {msg}")
        else:
            from loguru import logger
            logger.info("[axis-fingerprint] {}", msg)

    if directory is not None:
        path = Path(os.path.expanduser(str(directory))) / f"{sid}.json"
        try:
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
        except FileNotFoundError:
            say(f"sample {sid}: no {path.name} in {directory}")
            return None
        except Exception as exc:                 # noqa: BLE001 -- a bad file is a reason, not a stop
            say(f"sample {sid}: {path} unreadable ({type(exc).__name__}: {exc})")
            return None
        if not isinstance(doc, dict):
            say(f"sample {sid}: {path} holds no document object")
            return None
        return doc
    cdir = Path(cache_root) / sid
    cfile = cdir / AXIS_FINGERPRINT_CACHE
    if use_cache and cfile.exists():
        try:
            with open(cfile, encoding="utf-8") as fh:
                doc = json.load(fh)
            if document_shape_why(doc) is None:
                return doc
        except Exception:                        # noqa: BLE001 -- a spoilt cache file is fetched again
            pass
    if client is None:
        say(f"sample {sid}: no server connection, no document")
        return None
    samples = getattr(client, "samples", None)
    try:
        if callable(getattr(samples, "get_axis_fingerprint", None)):
            doc = samples.get_axis_fingerprint(sid)
        elif callable(getattr(samples, "_get", None)):
            # an SDK before 2026.10.28 has no method for the route; its generic GET
            # reads the same document from a server that serves it
            doc = samples._get(_AXIS_FINGERPRINT_ROUTE.format(sid=sid))
        else:
            say(f"sample {sid}: the client has no samples resource to read the route with")
            return None
    except Exception as exc:                     # noqa: BLE001 -- NotFoundError (404), auth, network: all one answer
        say(f"sample {sid}: no document served ({type(exc).__name__}: {server_error_text(exc)})")
        return None
    if not isinstance(doc, dict):
        say(f"sample {sid}: the server answered with {type(doc).__name__}, not a document")
        return None
    final = doc.get("status") in AXIS_FINGERPRINT_CACHED_STATUSES
    shape = document_shape_why(doc) if final else None
    if shape is not None:
        say(f"sample {sid}: document not cached ({shape})")
    elif final:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            with open(cfile, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
        except Exception as exc:                 # noqa: BLE001 -- the cache is a convenience
            say(f"sample {sid}: document not cached ({type(exc).__name__}: {exc})")
    return doc


def axis_fingerprint_source(client, directory: str | None = None) -> str:
    """How `fetch_axis_fingerprint` reads documents with this client: 'directory',
    'sdk' (the SDK's own method), 'route' (an older SDK's generic GET of the route)
    or 'none' (no client). Recorded in a run's summary when documents are read."""
    if directory is not None:
        return "directory"
    if client is None:
        return "none"
    samples = getattr(client, "samples", None)
    if callable(getattr(samples, "get_axis_fingerprint", None)):
        return "sdk"
    if callable(getattr(samples, "_get", None)):
        return "route"
    return "none"


def axis_edge_carry(sample_id: str) -> dict | None:
    """The EDGE CARRY this sample's lines are scored under (masscal.edge_carry_at): the
    record its batch axis model carries (AxisModel.edge_carry, granted to a sub-ppm
    model by assign_batch._lock_model), else -- a stand-in registered with a measured
    sample's snapshot (a decoy arm) -- the one that snapshot recorded; None otherwise
    (no axis correction, a reference wave, a model applied at 1 ppm or more)."""
    sid = str(sample_id)
    fit = _AXIS.get(sid)
    if fit is not None:
        rec = getattr(fit, "edge_carry", None)
        return dict(rec) if rec else None
    given = _OFFLINE_SCORING.get(sid) if sid in _OFFLINE else None
    if isinstance(given, dict) and given.get("axis_edge_carry"):
        # the record's own keys (the snapshot adds the sample's `share` and `anchors`)
        return {k: v for k, v in given["axis_edge_carry"].items() if k in _CARRY_KEYS}
    return None


#: the keys of an edge-carry record (axislock.AxisModel.edge_carry_record)
_CARRY_KEYS = ("reach_da", "slack_ppm", "below", "above")


def _carry_share(rec, peaks) -> float | None:
    """The share of `peaks`' m/z whose scoring centre the edge carry moves, rounded."""
    from peaky.assignment.masscal import edge_carry_at
    if not rec or peaks is None or "mz" not in getattr(peaks, "columns", ()):
        return None
    if "peak_id" in peaks.columns:          # the raw table has one row per server match
        peaks = peaks.drop_duplicates("peak_id")
    mz = pd.to_numeric(peaks["mz"], errors="coerce").dropna().to_numpy(dtype=float)
    if not len(mz):
        return None
    return round(float(np.mean(edge_carry_at(rec, mz) != 0)), 4)


def set_self_centre(sample_id: str, record: dict) -> None:
    """Score this sample at its own centre from now on (`record["mu_ppm"]`, the
    self-centre measurement of assignment/selfcentre.py; the snapshot keeps the
    rest under `self_centre`). Read only while the sample has fewer than
    MIN_OFFSET_ANCHORS anchors and no axis correction; drops the cached scoring."""
    _SELF_CENTRE[str(sample_id)] = dict(record)
    _SCORING_CACHE.pop(str(sample_id), None)


def self_centre(sample_id: str) -> dict | None:
    """The sample's self-centre record, or None."""
    rec = _SELF_CENTRE.get(str(sample_id))
    return dict(rec) if rec is not None else None


def reset_self_centre(sample_id: str) -> None:
    """Forget the self-centre the sample's previous run set (a new run measures
    its own); drops the cached scoring when there was one."""
    if _SELF_CENTRE.pop(str(sample_id), None) is not None:
        _SCORING_CACHE.pop(str(sample_id), None)


def _trend_record(trend) -> dict:
    return {"a": round(float(trend.a), 6), "b": round(float(trend.b), 6),
            "sigma": round(float(trend.sigma), 6), "n": int(trend.n),
            "mz_lo": None if trend.mz_lo is None else round(float(trend.mz_lo), 4),
            "mz_hi": None if trend.mz_hi is None else round(float(trend.mz_hi), 4)}


def _trend_from_record(rec: dict):
    from peaky.assignment.masscal import MassTrend
    return MassTrend(float(rec["a"]), float(rec["b"]), float(rec.get("sigma") or 0.0),
                     int(rec.get("n") or 0),
                     None if rec.get("mz_lo") is None else float(rec["mz_lo"]),
                     None if rec.get("mz_hi") is None else float(rec["mz_hi"]))


def set_scoring_trend(sample_id: str, trend) -> None:
    """Score this sample's candidates against `trend` (a `masscal.MassTrend`)
    from now on, and record it in the sample's scoring snapshot (`mu_source`
    "trend", the fit under `trend`) so a run's record and every stand-in that
    inherits the snapshot (a decoy arm) are judged at the same centre."""
    _SCORING_TREND[sample_id] = trend
    if sample_id in _SCORING_CACHE:
        scoring, snap = _SCORING_CACHE[sample_id]
        snap = dict(snap)
        snap["mu_source"] = "trend"
        snap["trend"] = _trend_record(trend)
        _SCORING_CACHE[sample_id] = (scoring, snap)


def scoring_trend(sample_id: str):
    """The sample's mass-dependent scoring centre, or None (constant offset)."""
    return _SCORING_TREND.get(sample_id)


# The TOF batch's mass-error model per sample (assignment.tof_error; PassConfig.tof_error): the local scorer judges
# each matched line's mass term at max(the sample's scoring sigma, the model's sigma for that line's m/z and S/N), and
# emits the sample peak's S/N for the arbitration's off-trend penalty. Set by assign.run (in the worker that runs the
# sample, from the cfg it was handed), so no worker plumbing; absent: the scorer's call is the one it made before.
_TOF_ERROR: dict = {}


def set_tof_error(sample_id: str, model: dict | None) -> None:
    """Score `sample_id`'s lines under the TOF error model `model` from now on (None forgets it)."""
    if model:
        _TOF_ERROR[str(sample_id)] = dict(model)
    else:
        _TOF_ERROR.pop(str(sample_id), None)


def tof_error_of(sample_id: str) -> dict | None:
    """The TOF error model `set_tof_error` registered for the sample, else None."""
    return _TOF_ERROR.get(str(sample_id))


# The predicted-line merge per sample (local_scoring.merge_lines, module note "Unresolved fine structure"):
# {"resolution": the run's width model (as_dict) or None -- the scorer then merges at its conservative default
# width --, "width_source": "model" | "default"}. Set by assign.run (`_iso_merge_record`) when the run merges
# (PassConfig.iso_merge), cleared (None) when it does not; absent: every predicted line is matched on its own.
_ISO_MERGE: dict = {}


def set_iso_merge(sample_id: str, rec: dict | None) -> None:
    """Merge the predicted lines one picked peak holds when scoring `sample_id` from now on, at `rec`'s width
    (None forgets it: every line matched on its own)."""
    if rec is not None:
        _ISO_MERGE[str(sample_id)] = dict(rec)
    else:
        _ISO_MERGE.pop(str(sample_id), None)


def iso_merge_of(sample_id: str) -> dict | None:
    """The merge record `set_iso_merge` registered for the sample, else None."""
    return _ISO_MERGE.get(str(sample_id))


# The two optional readings of an absent predicted line per sample (local_scoring module note "Two optional
# readings of an absent predicted line"): (a) {"S50", "beta"} -- a charged absent line weighted by its detection
# probability (an Orbitrap-class run, PassConfig.iso_absence_pdet); (b) {"resolution": the run's width model
# (as_dict) or None} -- the reagent's own halogen line left out under a taller unmatched neighbour (a TOF-class run,
# PassConfig.iso_absence_reagent_line). Set by assign.run when the switch is on and the class is the one it acts on,
# cleared (None) otherwise; absent: the fit's charge as before.
_ISO_ABSENCE_PDET: dict = {}
_ISO_ABSENCE_REAGENT_LINE: dict = {}


def set_iso_absence_pdet(sample_id: str, rec: dict | None) -> None:
    """Weight the lines the fit charges as absent by their detection probability when scoring `sample_id` from
    now on (None forgets it)."""
    if rec is not None:
        _ISO_ABSENCE_PDET[str(sample_id)] = dict(rec)
    else:
        _ISO_ABSENCE_PDET.pop(str(sample_id), None)


def iso_absence_pdet_of(sample_id: str) -> dict | None:
    """The record `set_iso_absence_pdet` registered for the sample, else None."""
    return _ISO_ABSENCE_PDET.get(str(sample_id))


def set_iso_absence_reagent_line(sample_id: str, rec: dict | None) -> None:
    """Leave the reagent's own halogen line out under a taller unmatched neighbour when scoring `sample_id` from
    now on, at `rec`'s width (None forgets it)."""
    if rec is not None:
        _ISO_ABSENCE_REAGENT_LINE[str(sample_id)] = dict(rec)
    else:
        _ISO_ABSENCE_REAGENT_LINE.pop(str(sample_id), None)


def iso_absence_reagent_line_of(sample_id: str) -> dict | None:
    """The record `set_iso_absence_reagent_line` registered for the sample, else None."""
    return _ISO_ABSENCE_REAGENT_LINE.get(str(sample_id))


# Per sample: the distinct lines -- (ion formula, mechanism, isotope label) -- the two readings touched over every
# local scorer call of the sample's run (a candidate scored again in a later pass counts once): "applied" (a line
# that took a p_det), "below_half" (... with p_det < 0.5), "examined" (a finite iso_reagent_line_share) and
# "relieved" (left out in at least one call). Filled after each scorer call while a record is set; emptied when the
# run starts (reset_iso_absence_counts), read when the file's stats are written (iso_absence_counts_of).
_ISO_ABSENCE_COUNTS: dict = {}
ISO_ABSENCE_COUNT_KEYS = ("applied", "below_half", "examined", "relieved")


def reset_iso_absence_counts(sample_id: str) -> None:
    """Forget the lines counted for `sample_id` (a run of it starts)."""
    _ISO_ABSENCE_COUNTS.pop(str(sample_id), None)


def _note_iso_absence_counts(sample_id: str, rows: pd.DataFrame) -> None:
    """Add the lines one scorer call's rows show under the two readings to the sample's counts (no-op on rows
    without either reading's columns)."""
    has_a = "iso_pdet_weight" in rows.columns
    has_b = "iso_reagent_line_share" in rows.columns
    if not (has_a or has_b) or rows.empty:
        return
    acc = _ISO_ABSENCE_COUNTS.setdefault(str(sample_id), {k: set() for k in ISO_ABSENCE_COUNT_KEYS})
    keys = list(zip(rows["ion_formula"].astype(str), rows["mechanism_id"].astype(str),
                    rows["iso_label"].astype(str)))
    if has_a:
        p = pd.to_numeric(rows["iso_pdet_weight"], errors="coerce").to_numpy(dtype=float)
        for key, v in zip(keys, p):
            if np.isfinite(v):
                acc["applied"].add(key)
                if v < 0.5:
                    acc["below_half"].add(key)
    if has_b:
        s = pd.to_numeric(rows["iso_reagent_line_share"], errors="coerce").to_numpy(dtype=float)
        out = (rows["iso_reagent_line_left_out"].to_numpy(dtype=bool)
               if "iso_reagent_line_left_out" in rows.columns else np.zeros(len(rows), bool))
        for key, v, o in zip(keys, s, out):
            if np.isfinite(v):
                acc["examined"].add(key)
            if o:
                acc["relieved"].add(key)


def iso_absence_counts_of(sample_id: str) -> dict:
    """{key: number of distinct lines} for the sample's run so far (ISO_ABSENCE_COUNT_KEYS; 0 where none)."""
    acc = _ISO_ABSENCE_COUNTS.get(str(sample_id)) or {}
    return {k: int(len(acc.get(k, ()))) for k in ISO_ABSENCE_COUNT_KEYS}


def _tof_error_for_scoring(sample_id: str) -> dict | None:
    """The model the local scorer applies to the sample's lines: `tof_error_of`, except on a sample whose S/N column
    the snapshot replaced by the counting-statistics stand-in (`snr_source` "poisson_fallback", peaks_for_scoring):
    the model's k was measured on the column's scale, so on the stand-in k / sqrt(S/N) means nothing and the scorer
    keeps its own width (the gate, reading the ledger's column, is unaffected)."""
    model = tof_error_of(sample_id)
    if not model:
        return None
    snap = _SCORING_CACHE.get(sample_id, (None, None))[1] or {}
    return None if snap.get("snr_source") == SNR_SOURCE_POISSON else model


def reset_scoring_trend(sample_id: str) -> None:
    """Forget a trend the sample's OWN calibration set (a new run of it fits its
    own); a trend inherited with a stand-in's snapshot stays."""
    if sample_id in _SCORING_TREND_INHERITED:
        return
    if _SCORING_TREND.pop(sample_id, None) is not None:
        # the cached snapshot names the trend; the next scoring_for_sample
        # recomputes it from the (cached) peaks
        _SCORING_CACHE.pop(sample_id, None)


def set_iso_scoring(sample_id: str, *, col: str = "area", resp: dict | None = None) -> None:
    """Score this sample's isotope lines by `col` and against the response `resp` from now on (the
    sample's scoring snapshot records both, `iso_scoring`)."""
    _ISO_SCORING[sample_id] = {"col": col, "resp": resp}


def set_tof_lines(sample_id: str, rec: dict | None) -> None:
    """Read this sample's minor isotope lines as a TOF shows them from now on: `rec` = {"resolution": the
    run's width model (as_dict) or None, "edge": its detection edge, "m1": its M+1 model (tof_m1.fit) or
    None for the prior}; None removes it. Kept in the sample's isotope-line record (a stand-in judged at
    the sample's snapshot inherits it), whose `col` / `resp` are left as they are."""
    iso = dict(_ISO_SCORING.get(sample_id) or {"col": "height", "resp": None})
    if rec is None:
        iso.pop("tof", None)
    else:
        iso["tof"] = dict(rec)
    _ISO_SCORING[sample_id] = iso


def iso_scoring(sample_id: str) -> dict | None:
    """The sample's isotope-line scoring ({"col", "resp"}), or None (height, unscaled)."""
    return _ISO_SCORING.get(sample_id)


def iso_scoring_inherited(sample_id: str) -> bool:
    """Did the sample's isotope-line scoring come with a stand-in's snapshot (a decoy arm)?"""
    return sample_id in _ISO_SCORING_INHERITED


def reset_iso_scoring(sample_id: str) -> None:
    """Forget the isotope-line scoring the sample's OWN run set; one inherited with a stand-in's snapshot stays."""
    if sample_id not in _ISO_SCORING_INHERITED:
        _ISO_SCORING.pop(sample_id, None)


def _find_env(explicit: str | None = None) -> str:
    # precedence: explicit arg (e.g. CLI --env) > $MASCOPE_ENV > the search list.
    head = [explicit] if explicit else ([os.environ["MASCOPE_ENV"]]
                                        if os.environ.get("MASCOPE_ENV") else [])
    for cand in head + ENV_SEARCH:
        p = os.path.expanduser(cand)
        if os.path.exists(p):
            return p
    # last resort: walk up from the cwd for a project-local .env (clone-and-go)
    try:
        from dotenv import find_dotenv
        found = find_dotenv(usecwd=True)
        if found:
            return found
    except Exception:
        pass
    return os.path.expanduser(CANONICAL_ENV)
MATCH_BATCH = 200   # match_compounds times out above ~500

# Default server-side match parameters. mz_tolerance is INTEGER ppm.
DEFAULT_MATCH_PARAMS = {
    "mz_tolerance": 5,
    "isotope_ratio_tolerance": 0.2,
    "peak_min_intensity": 0.0,
    "min_isotope_abundance": 0.15,
    "min_isotope_correlation": 0.7,
    "probable_match_threshold": 0.8,
    "possible_match_threshold": 0.4,
}

# bracketed heavy-isotope tokens, e.g. [13C], [13C]2, [81Br], [18O], [37Cl]
_ISO_TOKEN = re.compile(r"\[(\d+[A-Z][a-z]?)\](\d*)")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------
#: The service an API token is presented as (the `X-Service-Name` header). The
#: server checks it against the service the token was minted for: a Jupyter
#: Notebooks token is `mascope_sdk`, an AI Agent token (Mascope >= 1.13, Settings
#: -> API Access Tokens) is `ai-agent`. Set $MASCOPE_SERVICE_NAME beside the token
#: in the .env; a token presented under another service's name answers 401.
DEFAULT_SERVICE_NAME = "mascope_sdk"


def service_name() -> str:
    """The service name every request presents ($MASCOPE_SERVICE_NAME, else
    `mascope_sdk`). Read after the .env is loaded."""
    return (os.environ.get("MASCOPE_SERVICE_NAME") or "").strip() or DEFAULT_SERVICE_NAME


def transport_kwargs(client) -> dict:
    """The keyword arguments a raw `mascope_sdk._http` call needs to present the
    client's own connection settings: its SSL verification and its service name
    (an `ai-agent` token sent as `mascope_sdk` answers 401)."""
    kw = {}
    if getattr(client, "_verify_ssl", None) is not None:
        kw["verify_ssl"] = client._verify_ssl
    if getattr(client, "_service_name", None):
        kw["service_name"] = client._service_name
    return kw


def connect(env_path: str | None = None, workspace: str | None = None):
    """Build a MascopeClient from the .env (MASCOPE_URL, MASCOPE_ACCESS_TOKEN,
    and MASCOPE_SERVICE_NAME for a token minted for another service than
    `mascope_sdk`, e.g. an AI Agent token: `ai-agent`).
    Searches a project-local .env (repo root or cwd) then the home locations, or
    $MASCOPE_ENV, unless env_path is given. Process env vars of the same name also
    work directly. The Mascope WORKSPACE is selected by `workspace` (name /
    substring / id) or $MASCOPE_WORKSPACE; with neither, the SDK auto-selects only
    when the token sees exactly one workspace (else use `peaky list workspaces`)."""
    replayed = _RP.replay_client_from_env()      # $PEAKY_REPLAY_DIR: served from a record, no .env read
    if replayed is not None:
        return replayed
    from dotenv import load_dotenv
    path = _find_env(env_path)
    load_dotenv(path)
    url = os.environ.get("MASCOPE_URL")
    tok = os.environ.get("MASCOPE_ACCESS_TOKEN")
    if not url or not tok:
        raise RuntimeError(
            f"MASCOPE_URL / MASCOPE_ACCESS_TOKEN not found (looked in {path}). "
            "Copy .env.example to .env in the repo root (or ~/.mascope/.env) and fill "
            "it in, set $MASCOPE_ENV to your .env path, or export the two variables.")
    ws = workspace or os.environ.get("MASCOPE_WORKSPACE") or None
    from mascope_sdk import MascopeClient
    try:
        return _RP.maybe_record(   # $PEAKY_RECORD_DIR (off by default): every answer recorded
            MascopeClient(url=url, access_token=tok, workspace=ws, service_name=service_name()))
    except Exception as e:                       # noqa: BLE001 — friendlier guidance
        if not ws and "workspace" in str(e).lower():
            raise RuntimeError(
                "This Mascope server exposes multiple workspaces; pick one with "
                "`--workspace NAME` (or set MASCOPE_WORKSPACE). "
                "Run `peaky list workspaces` to see them.") from e
        raise


# Batch-name matching follows the SDK's unified contract (mascope-sdk >= 2026.8.12):
# a plain string is a case-insensitive LITERAL substring on every name filter
# (metacharacters like the ^ in '^Nitrate' or the parens in '(Ur+ CIMS)' carry no
# regex meaning), and only a compiled re.Pattern is a regex. Pass batch names RAW —
# pre-escaping them re-escapes the backslashes into literals that match nothing
# (it only still "works" via the SDK's deprecation shim, which re-reads a
# nothing-matching string as a regex under a DeprecationWarning).
#
# The SDK applies that substring rule DIFFERENTLY on the two calls a batch run
# makes. load_peaks (the time series) keeps EVERY batch whose name contains the
# string; samples.list (the roster) demands a UNIQUE match. A batch whose name is
# a prefix of its siblings' ("Site A Ur 122-600" beside "Site A Ur 122-600 11")
# therefore pooled three batches' peaks into one time series and then died at
# the roster with "Multiple batchs matching"; addressed by id, the roster
# resolved but the time series found nothing. resolve_batch() settles the batch
# ONCE -- exact id, else exact (casefolded) name, else a unique literal substring;
# anything ambiguous RAISES with the candidates -- and both fetchers go through
# it: the roster is asked by id, the time series by the resolved name with
# exact=True. The pool path (fetch_pooled_peaks) is the deliberate exception: a
# compiled regex there is MEANT to match many batches.


def list_workspaces() -> pd.DataFrame:
    """All workspaces the token can see, WITHOUT binding one — so it works as the
    first discovery step on a multi-workspace server (where building a
    workspace-scoped client would fail). Hits /api/workspaces via the SDK's raw
    http_get (verify_ssl defaults off, so a self-signed internal cert is fine).
    Powers `list workspaces`; columns include workspace_id / workspace_name."""
    from dotenv import load_dotenv
    from mascope_sdk._http import http_get
    load_dotenv(_find_env())
    url = os.environ.get("MASCOPE_URL")
    tok = os.environ.get("MASCOPE_ACCESS_TOKEN")
    if not url or not tok:
        raise RuntimeError("MASCOPE_URL / MASCOPE_ACCESS_TOKEN not found "
                           "(see `peaky setup`).")
    r = http_get(url, "workspaces", tok, timeout=(15, 60), service_name=service_name())
    data = (r.json() or {}).get("data", []) or []
    if not data:
        raise RuntimeError("no workspaces returned (check MASCOPE_URL / token)")
    return pd.DataFrame(data)


def list_datasets(client) -> pd.DataFrame:
    """All datasets visible to the token. Powers `list datasets` discovery."""
    ds = client.datasets.list()
    if ds is None or not len(ds):
        raise RuntimeError("no datasets returned (check MASCOPE_URL / token)")
    return ds


def list_batches(client, dataset: str | None = None) -> pd.DataFrame:
    """Sample batches (optionally in one dataset). Columns include
    `sample_batch_name` / `polarity` / `sample_batch_id` / `status`."""
    bs = client.batches.list(dataset=dataset)
    if bs is None or not len(bs):
        raise RuntimeError(
            f"no batches returned for dataset {dataset!r} (see `peaky list datasets`)")
    return bs


class ResolvedBatch(NamedTuple):
    """One batch, settled by `resolve_batch`: its server id, its display name, and
    which rule found it (`how`: 'id' / 'name' / 'substring'). `n_same_name` counts
    the batches in the listing that share its casefolded name -- 1 unless the
    dataset holds duplicates, which a loader that addresses batches by NAME
    (the SDK's load_peaks) cannot tell apart."""
    id: str
    name: str
    how: str
    n_same_name: int = 1


def _all_batches(client, dataset: str | None) -> pd.DataFrame:
    """The listing `resolve_batch` matches against: one dataset's batches when
    `dataset` is given (a name, substring or id -- the SDK settles it), else every
    dataset's, as the SDK's own samples.list does without a dataset. Only the
    listing calls are WAF-retried; the matching is not, because an error that
    quotes a batch name like 'HR-CIMS 100-500' would read as a transient 500."""
    if dataset is not None:
        bs = _with_waf_retry(lambda: client.batches.list(dataset=dataset))
        frames = [bs] if bs is not None and len(bs) else []
    else:
        ds = _with_waf_retry(lambda: client.datasets.list())
        if ds is None or not len(ds):
            raise RuntimeError("no datasets returned (check MASCOPE_URL / token)")
        frames = []
        for did in ds["dataset_id"].tolist():
            bs = _with_waf_retry(lambda did=did: client.batches.list(dataset=did))
            if bs is not None and len(bs):
                frames.append(bs)
    if not frames:
        where = f"dataset {dataset!r}" if dataset is not None else "any dataset"
        raise RuntimeError(f"no batches returned for {where} (see `peaky list batches`)")
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def resolve_batch(client, batch: str, *, dataset: str | None = None) -> ResolvedBatch:
    """Settle `batch` -- a batch id or a batch name -- to ONE batch.

    Precedence: an exact `sample_batch_id`; else an exact case-insensitive name;
    else a unique case-insensitive LITERAL substring (the SDK's own rule, kept as
    the last resort). Zero matches, or several, RAISE with the candidates: the
    resolver never picks one of several and never hands back a set. Same
    precedence as curate's resolve_batch_id.

    The exact-name step is what the SDK lacks: 'Site A Ur 122-600' is a substring
    of its sibling 'Site A Ur 122-600 11', so on the SDK alone it either pools the
    two (load_peaks) or is refused (samples.list); here the exact name wins
    outright, and the caller passes the id / the exact name on to the SDK."""
    if not isinstance(batch, str):
        raise TypeError(f"batch must be a batch id or name (str), got "
                        f"{type(batch).__name__}; a compiled pattern is the pool "
                        "path (fetch_pooled_peaks)")
    bs = _all_batches(client, dataset)
    names = bs["sample_batch_name"].astype(str)
    folded = names.str.casefold()
    where = f"in dataset {dataset!r}" if dataset is not None else "in any dataset"

    def _one(row, how):
        name = str(row["sample_batch_name"])
        return ResolvedBatch(id=str(row["sample_batch_id"]), name=name, how=how,
                             n_same_name=int((folded == name.casefold()).sum()))

    hit = bs[bs["sample_batch_id"].astype(str) == batch]
    if len(hit) == 1:
        return _one(hit.iloc[0], "id")
    hit, how = bs[folded == batch.casefold()], "name"
    if not len(hit):
        # the SDK's substring rule, verbatim (_name_mask with exact=False)
        hit, how = bs[names.str.contains(re.escape(batch), case=False, na=False)], "substring"
    if len(hit) == 1:
        return _one(hit.iloc[0], how)
    if not len(hit):
        avail = sorted(names.tolist())
        shown = ", ".join(repr(n) for n in avail[:30]) + (" ..." if len(avail) > 30 else "")
        raise ValueError(f"No batch matching {batch!r} {where}. "
                         f"Available batches: {shown}")
    opts = "; ".join(f"{n!r} (id {i})" for n, i in
                     zip(hit["sample_batch_name"], hit["sample_batch_id"]))
    if how == "name":
        raise ValueError(f"{len(hit)} batches {where} are named {batch!r}: {opts}. "
                         "Pass the batch id (`peaky list batches` shows it).")
    raise ValueError(f"Multiple batches matching {batch!r} {where}: {opts}. Pass the "
                     "exact name or the batch id (`peaky list batches` shows both).")


def fetch_batch_samples(client, batch: str, *, dataset: str | None = None,
                        drop_columns=None) -> pd.DataFrame:
    """Per-sample table for a batch (one row per sample). Carries `sample_item_id`,
    `sample_item_name`, `datetime_utc`, `tic`, `polarity`, ... — the sample
    roster, WITHOUT loading every peak. (Cover selection needs the per-PEAK table;
    this one cannot be binned -- see sampling.is_per_peak.) `batch` is a batch id
    or name, settled by `resolve_batch`; the SDK is then asked by ID, so a name
    that is a prefix of a sibling's no longer trips its unique-substring rule."""
    rb = resolve_batch(client, batch, dataset=dataset)
    sl = client.samples.list(batch=rb.id, dataset=dataset,
                             drop_columns=[] if drop_columns is None else drop_columns)
    if sl is None or not len(sl):
        raise RuntimeError(f"no samples for batch {rb.name!r} (id {rb.id}) "
                           f"in dataset {dataset!r}")
    return sl


# Cloudflare-WAF / origin-5xx / read-timeout signatures that CLEAR on retry. A
# Mascope origin behind Cloudflare throws these under burst load (521/522 origin
# down, 403 "Attention Required" WAF challenge, 429 rate-limit, gateway 5xx, read
# timeouts). Anything else (404, 422, auth, client bugs) must NOT be retried --
# it re-raises immediately so the real failure surfaces.
_TRANSIENT_SIGNS = ("403", "429", "500", "502", "503", "504", "521", "522",
                    "attention required", "timed out", "timeout",
                    "temporarily unavailable", "bad gateway")


def _is_transient(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(sig in s for sig in _TRANSIENT_SIGNS)


def _with_waf_retry(fn, *, tries: int = 4, base_delay: float = 2.0):
    """Call ``fn()``; on a transient WAF/5xx/timeout error back off (base_delay·2ⁿ:
    2s, 4s, 8s) and retry up to ``tries`` times. A NON-transient error re-raises
    immediately so the real failure surfaces unmasked. Tests pass
    ``base_delay=0`` to avoid real sleeps."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:
            # IncompleteLoad has already re-read its failed samples; it is final
            if isinstance(exc, IncompleteLoad) or not _is_transient(exc) or attempt == tries - 1:
                raise
            delay = base_delay * (2 ** attempt)
            try:
                from loguru import logger
                logger.warning(
                    f"transient server error ({type(exc).__name__}); "
                    f"retry {attempt + 1}/{tries - 1} in {delay:.0f}s")
            except Exception:
                pass
            time.sleep(delay)


class IncompleteLoad(RuntimeError):
    """A batch load the SDK marks as not whole (`attrs['complete']` False) after
    peaky re-read the samples it names: the time series would silently lack them."""


#: Concurrent sample reads of one SDK batch load ($PEAKY_LOAD_WORKERS; unset =
#: the SDK's own default, 8). Lower it for a server behind a WAF that blocks bursts.
def _load_workers() -> dict:
    v = (os.environ.get("PEAKY_LOAD_WORKERS") or "").strip()
    return {"max_workers": max(1, int(v))} if v.isdigit() else {}


def _failures_text(fails: list, n: int = 5) -> str:
    """The first `n` failure records of an SDK load as one line each."""
    out = []
    for f in fails[:n]:
        who = f.get("sample_item_name") or f.get("sample_item_id") or "?"
        out.append(f"{who}: {f.get('error_type', 'error')}: {str(f.get('error', ''))[:200]}")
    more = f" (+{len(fails) - n} more)" if len(fails) > n else ""
    return "; ".join(out) + more


def _load_peaks_whole(client, *, dataset: str, batches, what: str, tries: int = 3,
                      base_delay: float = 2.0):
    """`client.load_peaks` for `batches`, made whole.

    The SDK reads a batch's samples concurrently and, when some of those reads
    fail, returns the rest with `attrs['complete']` False and the failures in
    `attrs['failures']` (mascope-sdk >= 2026.10.20; an older SDK returned the
    same partial frame with only a log warning). A transient failure (a WAF
    page, a gateway 5xx, a timeout) is re-read for the failed samples only, up
    to `tries` times with back-off; anything else, or a sample that still fails,
    raises `IncompleteLoad` naming them. `batches` is an exact batch name (str)
    or a compiled pattern (the pooled load)."""
    kw = dict(confirm_above=None, **_load_workers())
    if isinstance(batches, str):
        frame = client.load_peaks(dataset=dataset, batches=batches, exact=True, **kw)
        batch_pat = re.compile(rf"^{re.escape(batches)}$", re.IGNORECASE)
    else:
        frame = client.load_peaks(dataset=dataset, batches=batches, **kw)
        batch_pat = batches
    for attempt in range(tries + 1):
        if frame is None or frame.attrs.get("complete", True):
            return frame
        fails = list(frame.attrs.get("failures") or [])
        if attempt == tries or not fails or not all(
                f.get("sample_item_id") and _is_transient(Exception(str(f.get("error", ""))))
                for f in fails):
            break
        ids = {f["sample_item_id"] for f in fails}
        names = sorted({str(f.get("sample_item_name") or "") for f in fails} - {""})
        if not names:
            break
        time.sleep(base_delay * (2 ** attempt))
        try:
            from loguru import logger
            logger.warning(f"{what}: {len(fails)} sample read(s) failed transiently; "
                           f"re-reading them ({attempt + 1}/{tries})")
        except Exception:
            pass
        sample_pat = re.compile("^(?:" + "|".join(re.escape(n) for n in names) + ")$")
        again = client.load_peaks(dataset=dataset, batches=batch_pat, samples=sample_pat, **kw)
        got = (again[again["sample_item_id"].isin(ids)]
               if again is not None and len(again) and "sample_item_id" in again else None)
        still = ([f for f in (again.attrs.get("failures") or []) if f.get("sample_item_id") in ids]
                 if again is not None else fails)
        seen = set(got["sample_item_id"]) if got is not None else set()
        still += [f for f in fails if f["sample_item_id"] not in seen
                  and f["sample_item_id"] not in {g.get("sample_item_id") for g in still}]
        attrs = dict(frame.attrs)
        if got is not None and len(got):
            frame = pd.concat([frame, got], ignore_index=True)
            seg = dict(attrs.get("segments") or {})
            seg.update({k: v for k, v in (again.attrs.get("segments") or {}).items() if k in ids})
            attrs["segments"] = seg
        attrs["failures"] = still
        attrs["complete"] = not still
        frame.attrs = attrs
    fails = list(frame.attrs.get("failures") or [])
    raise IncompleteLoad(f"{what}: {len(fails)} sample(s) could not be read -- "
                         f"{_failures_text(fails)}")


def fetch_batch_peaks(client, dataset: str, batch: str, *, save_path: str | None = None
                      ) -> pd.DataFrame:
    """Load the per-sample peak time-series for a whole batch (the TS / cluster /
    correlation layer). Distinct from fetch_peaks (one assignment sample). Uses the
    SDK batch loader (dataset=, not the deprecated workspace=). `batch` is a batch
    id or name, settled ONCE by `resolve_batch`; the loader is then asked for that
    exact name (exact=True), so a name that is a prefix of a sibling's selects one
    batch and never a silent pool of them. The loader addresses batches by NAME
    only, so a name several batches share is refused rather than pooled -- rename
    one of them, or hand the run a per-batch parquet."""
    rb = resolve_batch(client, batch, dataset=dataset)
    if rb.n_same_name > 1:
        raise RuntimeError(
            f"{rb.n_same_name} batches in dataset {dataset!r} are named {rb.name!r} "
            f"(id {rb.id} is one of them); the SDK time-series loader selects batches "
            "by name, so this batch's peaks cannot be isolated -- rename one of them, "
            "or pass the batch time series as a parquet (--ts)")
    # confirm_above=None: never prompt (non-interactive; batches can exceed 100
    # samples; mascope-sdk >= 2026.10.20 raises rather than load unasked). The
    # name must EQUAL the batch's, not merely occur in it. WAF-retry so a burst
    # 521/403 doesn't kill a long batch load; a load the SDK marks incomplete is
    # made whole or refused (`_load_peaks_whole`); non-transient errors propagate.
    peaks = _with_waf_retry(
        lambda: _load_peaks_whole(client, dataset=dataset, batches=rb.name,
                                  what=f"batch {rb.name!r}"))
    if peaks is None or len(peaks) == 0:
        raise RuntimeError(f"no peaks for batch {rb.name!r} (id {rb.id}) "
                           f"in dataset {dataset!r}")
    if save_path:
        peaks.to_parquet(os.path.expanduser(save_path))
    return peaks


def fetch_pooled_peaks(client, dataset: str, batches_regex: str, *,
                       save_path: str | None = None) -> pd.DataFrame:
    """Load the peak time-series of EVERY batch whose name matches `batches_regex`
    in ONE bulk call, pooling them into a single frame that keeps `sample_batch_name`
    so the caller can regroup. Unlike `fetch_batch_peaks`, the regex is compiled
    UN-escaped — the whole point is a multi-batch match (e.g.
    `'HR-CIMS 100-500.*zone'` pools the per-zone batches of one mode x range);
    the SDK treats a plain string as a literal substring, so only a compiled
    pattern keeps its regex meaning. WAF-retried; confirm_above=None so a large
    pool never prompts."""
    peaks = _with_waf_retry(
        lambda: _load_peaks_whole(client, dataset=dataset,
                                  batches=re.compile(batches_regex, re.IGNORECASE),
                                  what=f"pooled batches /{batches_regex}/"))
    if peaks is None or len(peaks) == 0:
        raise RuntimeError(
            f"no peaks matched /{batches_regex}/ in dataset {dataset!r}")
    if "sample_batch_name" not in peaks.columns:
        raise RuntimeError(
            "pooled load returned no 'sample_batch_name' column -- cannot regroup "
            f"(got {list(peaks.columns)[:8]})")
    if save_path:
        peaks.to_parquet(os.path.expanduser(save_path))
    return peaks


# ---------------------------------------------------------------------------
# MS2 (the tables are built by peaky/ms2/sources.py; see docs/MS2.md §10)
# ---------------------------------------------------------------------------
# Thin and uncached: one sample's MS2 is a few small JSON answers, read once per
# `peaky ms2` command. Every call goes through `_with_waf_retry`, but whether an
# HTTP error is retried is decided by its STATUS (`_MS2_RETRY_STATUS`), never by
# its text, whose URL quotes the sample id (an id can spell '403' or '500').

#: Server refusals of an MS2 summary a source can work around, matched in the
#: lower-cased error text. One known: on some files get_summary answers HTTP 400
#: "Multiple isolation widths found for MS2 scans" while get_averaged_centroids
#: still serves every spectrum (a 2026-09-11 monoterpene standard: six
#: activations of its one parent).
MS2_SUMMARY_REFUSALS = ("multiple isolation widths",)

#: HTTP statuses the MS2 calls retry with `_with_waf_retry`'s back-off: a
#: proxy's WAF block (403 -- not the API's own 403, `is_api_403`), a rate
#: limit, a gateway or origin-down answer (not the MS2 endpoints' own compute
#: timeout, `is_ms2_compute_timeout`). Every other HTTP answer is final. A 500
#: is final on the MS2 endpoints: the server answers it for a sample it cannot
#: read MS2 from (a non-Orbitrap file, an Orbitrap sample without its raw
#: file), the same way on every try. The sample record (`samples.get`) also
#: retries a 500, as every other peaky read does. Beneath this, the SDK's own
#: transport (mascope_sdk's http_get) re-sends a 429, 502, 503 or 504 -- the
#: MS2 compute timeout included -- and a connection failure up to four times
#: (2 / 4 / 8 s) before peaky sees it; a 403, 521 or 522 only peaky retries.
_MS2_RETRY_STATUS = (403, 429, 502, 503, 504, 521, 522)
_RECORD_RETRY_STATUS = _MS2_RETRY_STATUS + (500,)

#: HTTP statuses that answer for ONE sample (its request reached the server and
#: was refused) -- `is_sample_error`; so do the API's own 403 and the MS2
#: endpoints' compute timeout. Anything else (401, a proxy's 403, 429, a
#: gateway 5xx, a timeout, a dropped connection) is about the server or the
#: connection, and the next sample would fail the same way.
_SAMPLE_ERROR_STATUS = (400, 404, 409, 422, 500)

#: Signs of a proxy's HTML page (Cloudflare's WAF 'Attention Required', an
#: nginx error page) in an error's message, as opposed to the API's own JSON
#: answer, whose `error` text the SDK puts there.
_PROXY_PAGE_SIGNS = ("<html", "<!doctype", "attention required", "cloudflare")

_URL_SUFFIX = re.compile(r"\s*\(URL:.*\)\s*$", re.S)
_ANY_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\")]+", re.I)
_HOST_ARG = re.compile(r"\bhost='[^']*'")
#: urllib3 also names the host bare: "Failed to resolve '<host>'" (a DNS
#: failure), "Connection to <host> timed out" (a connect timeout), "hostname
#: '<host>' doesn't match" (TLS); and quotes the request path ("with url:
#: /api/samples/<id>/...").
_HOST_QUOTED = re.compile(r"\b(resolve|hostname)\s+'[^']*'", re.I)
_CONNECTION_TO = re.compile(r"\b(connection to)\s+\S+?(?=\s+timed out)", re.I)
_WITH_URL = re.compile(r"\b(with url:)\s*[^\s)]+", re.I)


def _api_message(exc: Exception) -> str:
    """The SDK's `message` (the API's own error text, or the start of a
    proxy's page), lower-cased and stripped; '' when there is none."""
    return str(getattr(exc, "message", None) or "").strip().lower()


def _is_proxy_page(msg: str) -> bool:
    return msg.startswith("<") or any(s in msg for s in _PROXY_PAGE_SIGNS)


def is_api_403(exc: Exception) -> bool:
    """True for an HTTP 403 the API itself answered (its JSON `error`, e.g.
    'You do not have permission to perform this action.'): the token may not
    read THIS sample, which is also how the server answers an unknown or stale
    sample id (ids change when a batch is re-created). Final for that sample,
    never retried. False for a proxy's HTML block page (Cloudflare's WAF
    'Attention Required'), which clears with time, and for a 403 with no text
    (the SDK's 'Unknown error'), which cannot be told apart from one."""
    if getattr(exc, "status_code", None) != 403:
        return False
    msg = _api_message(exc)
    return bool(msg) and not msg.startswith("unknown error") and not _is_proxy_page(msg)


def is_ms2_compute_timeout(exc: Exception) -> bool:
    """True for the MS2 endpoints' own HTTP 504 ('MS2 summary timed out after
    120s for sample', 'MS1 centroid extraction timed out after 120s'): the
    server gave up computing this sample's averages (a large file) and
    recomputes them from scratch on every request, so peaky adds no retry of
    its own and the answer is final for that sample. The SDK's transport has
    already sent it up to four times (it re-sends every 504), so one such
    answer can cost about four 120-s computations. False for a gateway's 504
    page, which is retried."""
    if getattr(exc, "status_code", None) != 504:
        return False
    msg = _api_message(exc)
    return "timed out after" in msg and not _is_proxy_page(msg)


def _connection_errors() -> tuple:
    """The SDK's connection failures (a DNS failure, a refused connection, a
    timeout -- `MascopeTimeoutError` subclasses `MascopeConnectionError`),
    raised after the SDK's own retries; none of them is an OSError."""
    from mascope_sdk.exceptions import MascopeConnectionError
    return (MascopeConnectionError,)


def _known_hosts(exc: Exception) -> set[str]:
    """The server's host as `exc` and the environment name it: the URL every
    SDK error carries (`url`) and the configured MASCOPE_URL."""
    hosts = set()
    for url in (getattr(exc, "url", None), os.environ.get("MASCOPE_URL")):
        if not isinstance(url, str) or not url.strip():
            continue
        url = url.strip()
        try:
            host = urlsplit(url if "://" in url else f"//{url}").hostname
        except ValueError:
            host = None
        if host and len(host) >= 3:
            hosts.add(host)
    return hosts


def server_error_text(exc: Exception) -> str:
    """`exc`'s message without the server's address: the SDK appends
    '(URL: https://<host>/api/samples/<id>/...)' to every error, and a
    connection error names the host in urllib3's words ("host='<host>'",
    "Failed to resolve '<host>'", "Connection to <host> timed out") and quotes
    the request path. '[HTTP 500] Failed to get ms2 summary. Unexpected error
    (ref: ...)' is what is left -- safe to print and to write into a table."""
    status = getattr(exc, "status_code", None)
    msg = getattr(exc, "message", None)
    if isinstance(msg, str) and msg:
        text = f"[HTTP {status}] {msg}" if status else msg
    else:
        text = str(exc)
    text = _URL_SUFFIX.sub("", text)
    text = _ANY_URL.sub("<url>", text)
    text = _HOST_ARG.sub("host='<host>'", text)
    text = _HOST_QUOTED.sub(r"\1 '<host>'", text)
    text = _CONNECTION_TO.sub(r"\1 <host>", text)
    text = _WITH_URL.sub(r"\1 <path>", text)
    for host in sorted(_known_hosts(exc), key=len, reverse=True):
        text = re.sub(rf"(?<![\w-]){re.escape(host)}(?![\w-])", "<host>", text, flags=re.I)
    return text.strip()


def is_sample_error(exc: Exception) -> bool:
    """True when `exc` is about one sample -- an HTTP 400 / 404 / 409 / 422 /
    500 answer, the API's own 403 (`is_api_403`: an unknown or stale id), the
    MS2 endpoints' compute timeout (`is_ms2_compute_timeout`), or a payload
    that could not be read -- so a loop over samples can record it and go on.
    False for 401, a proxy's 403, 429, a gateway 5xx, a timeout or a dropped
    connection (the SDK's `MascopeConnectionError`, or an OSError): the server
    or the connection failed, and asking for the next sample only extends a
    WAF block or waits on a server that is down."""
    status = getattr(exc, "status_code", None)
    if status is not None:
        return (status in _SAMPLE_ERROR_STATUS or is_api_403(exc)
                or is_ms2_compute_timeout(exc))
    return not isinstance(exc, (OSError, *_connection_errors()))


class MS2SummaryRefused(RuntimeError):
    """get_summary refused this sample with a known server defect
    (`MS2_SUMMARY_REFUSALS`). `reason` is the server's message WITHOUT the URL,
    which names the server's host and the sample -- safe to print and to write
    into a manifest."""

    def __init__(self, sample_id: str, reason: str):
        self.sample_id = str(sample_id)
        self.reason = reason
        super().__init__(f"MS2 summary refused by the server: {reason}")


def ms2_summary_refusal(exc: Exception) -> str | None:
    """The refusal's reason when `exc` is a known MS2-summary refusal (an HTTP
    400 whose text matches `MS2_SUMMARY_REFUSALS`), else None. The SDK raises
    it as a ValidationError, str() '[HTTP 400] Failed to get ms2 summary.
    Multiple isolation widths found for MS2 scans.. (URL: ...)'; the reason
    keeps only 'Multiple isolation widths found for MS2 scans'."""
    text = str(exc)
    status = getattr(exc, "status_code", None)
    if status != 400 and not text.startswith("[HTTP 400]"):
        return None
    msg = str(getattr(exc, "message", None) or text)
    if not any(sign in msg.lower() for sign in MS2_SUMMARY_REFUSALS):
        return None
    msg = _URL_SUFFIX.sub("", msg)                       # host + sample id
    msg = re.sub(r"^\[HTTP \d+\]\s*", "", msg)
    msg = re.sub(r"^failed to get ms2 summary\.\s*", "", msg, flags=re.I)
    return msg.strip().rstrip(".").strip() or "refused"


class _Final(NamedTuple):
    """An MS2 error handed out of the retry loop unretried (raised after it)."""
    exc: Exception


def _is_final(exc: Exception, retry_status: tuple) -> bool:
    """True when `exc` must not be retried by peaky: an HTTP answer whose
    status is not in `retry_status`, the API's own 403, the MS2 compute timeout
    (which the SDK has already re-sent, as it does every 504), or an SDK
    connection failure (the SDK has already made its own four attempts with
    back-off, and another four would only wait on a server that is down)."""
    status = getattr(exc, "status_code", None)
    if status is not None:
        return (status not in retry_status or is_api_403(exc)
                or is_ms2_compute_timeout(exc))
    return isinstance(exc, _connection_errors())


def _ms2_call(fn, sample_id: str, *, summary: bool = False,
              retry_status: tuple = _MS2_RETRY_STATUS):
    """`fn()` under `_with_waf_retry`, except that a final answer (`_is_final`)
    is handed back, not raised, so the retry loop never sees it -- and (for the
    summary) a known refusal, typed `MS2SummaryRefused`. The retry loop reads
    an error's text, which quotes the URL, whose sample id can spell a
    transient sign ('403', '500'); handing every final answer out by its
    status keeps an id from buying three useless retries."""
    def _call():
        try:
            return fn()
        except Exception as exc:                 # noqa: BLE001 -- typed below, else re-raised
            reason = ms2_summary_refusal(exc) if summary else None
            if reason is not None:
                return _Final(MS2SummaryRefused(sample_id, reason))
            if _is_final(exc, retry_status):
                return _Final(exc)
            raise

    out = _with_waf_retry(_call)
    if isinstance(out, _Final):
        raise out.exc
    return out


def fetch_ms2_summary(client, sample_id: str) -> dict | None:
    """`get_summary` of one sample: parents, one group per (parent, activation)
    with scan count, time range and HCD volts, the isolation width and the
    MS1 / MS2 scan counts (Mascope >= 1.8). An MS1-only sample answers a
    scaffold with ms2_scan_count 0; None when the server answers nothing (the
    SDK's "unavailable"). A known server refusal raises `MS2SummaryRefused`;
    a WAF block, a rate limit or a gateway error is retried with back-off
    (`_MS2_RETRY_STATUS`); any other error (an HTTP 400 / 401 / 404 / 500, the
    API's own 403, the server's compute timeout, a connection failure) is
    raised with no retry of peaky's own -- the SDK's transport has already
    re-sent a 504 or a connection failure up to four times."""
    return _ms2_call(lambda: client.samples.ms2(sample_id).get_summary(), sample_id,
                     summary=True)


def fetch_ms2_spectra(client, sample_id: str, *, by_activation: bool = True,
                      noise_threshold: float = 10.0) -> dict:
    """`get_averaged_centroids`: averaged MS2 centroid spectra, keyed
    '<parent m/z>@<activation>' ('137.1321@hcd1.00') with `by_activation`, else
    '<parent m/z>'. `noise_threshold` is the server's S/N floor (the SDK's
    default, 10). A server older than Mascope 1.8 ignores `by_activation` and
    answers per parent without 'activation' fields (sources.is_energy_averaged
    tells). {} when the server answers nothing; errors as `fetch_ms2_summary`."""
    out = _ms2_call(lambda: client.samples.ms2(sample_id).get_averaged_centroids(
        noise_threshold=float(noise_threshold), by_activation=bool(by_activation)), sample_id)
    return out or {}


def fetch_ms2_ms1(client, sample_id: str, *, ppm: int = 1) -> dict:
    """`get_ms1_centroids`: the sample's MS1 centroids over its whole range,
    binned at `ppm` (mz / intensity / resolution / signal_to_noise lists) -- the
    source of the isolation-window inventory. {} when the server answers
    nothing; errors as `fetch_ms2_summary` (sources.extract_sample keeps a
    sample's MS2 tables when this call fails for that sample)."""
    out = _ms2_call(lambda: client.samples.ms2(sample_id).get_ms1_centroids(ppm=int(ppm)),
                    sample_id)
    return out or {}


def fetch_sample_record(client, sample_id: str) -> dict:
    """The sample's own record (`samples.get`): name, polarity, `datetime_utc`,
    `instrument_type`, `sample_file_id` (its raw file, for the per-scan
    source), and the `t0` / `t1` / `length` the MS2 source reads a hidden
    tail from. {} when the server answers nothing. Retried as the MS2 calls
    are, plus an HTTP 500 (`_RECORD_RETRY_STATUS`); an unknown or stale id
    (the API's own 403, or a 404) is raised at once."""
    out = _ms2_call(lambda: client.samples.get(sample_id), sample_id,
                    retry_status=_RECORD_RETRY_STATUS)
    return out if isinstance(out, dict) else {}


def fetch_ms2_timeseries(client, sample_id: str, parent_mz: float, *, activation: str | None,
                         noise_threshold: float = 10.0) -> dict:
    """`get_timeseries` of one (parent, activation) group: its `time` list
    (ISO strings from the epoch, '1970-01-01T00:00:55.028905008': one per
    scan of the group), `mz_values` and `values`. The per-scan source reads
    only the times, which name the group's scans (`ms2.scans.assign_from_times`).
    `parent_mz` is the server's key (it answers nothing for a measured
    precursor that is not its key). `activation` None or '' asks for every
    activation of the parent (the SDK's default: the parameter is left out,
    never sent as the text 'None'). {} when the server answers nothing;
    errors as `fetch_ms2_summary`."""
    act = None if activation is None or str(activation).strip() == "" else str(activation)
    out = _ms2_call(lambda: client.samples.ms2(sample_id).get_timeseries(
        float(parent_mz), activation=act, noise_threshold=float(noise_threshold)),
        sample_id)
    return out if isinstance(out, dict) else {}


#: (connect, read) timeout of the `/metadata` request (s). The payload holds
#: every scan's trailer row and centroid list -- 6.7 MB / 8.6 MB / 19.8 MB for
#: our own Exploris 120 files of 140 / 233 / 434 scans -- and the server builds
#: it from the raw file on each request.
METADATA_TIMEOUT = (15, 300)
#: The file listing's timeout (s): one JSON page of `FILE_LIST_PAGE` files.
FILE_LIST_TIMEOUT = (15, 120)
#: The file listing is asked page by page (`page` from 0, `limit`), sorted by
#: the file id -- unique, so no file is skipped or repeated between pages as
#: one sorted by time (ties) could be: asked whole, a busy instrument's day
#: was one 3.5 MB answer, a month would be ~100 MB.
FILE_LIST_PAGE = 500
#: Between two pages (s), as between the per-scan time-series requests.
FILE_LIST_PAUSE_S = 1.0
#: At most this many pages (a server that ignores the paging answers the
#: whole range on every page: the first page that adds no new file ends it).
#: Every page full up to here means the range holds more files than were
#: read -- and, the pages sorted by the (random) file id, the ones left out
#: are anywhere in the range: `FileListTruncated`, never a silent subset.
FILE_LIST_MAX_PAGES = 200


class FileListTruncated(RuntimeError):
    """The file listing stopped at `FILE_LIST_MAX_PAGES` full pages: the range
    holds more files than were read, and the ones left out are anywhere in
    it (the pages are sorted by the random file id, not by time)."""


def _api_get(client, path: str, *, params: dict | None = None, timeout=FILE_LIST_TIMEOUT,
             body: bool = False):
    """GET `path` on the client's server with its token, through the SDK's
    own transport (`mascope_sdk._http.http_get`: its error types, its retries
    of a 429 / 502 / 503 / 504 and of a dropped connection) -> the answer's
    `data` (the whole JSON body when it has none, or with `body`: the
    listing's body also counts its files, `results`). For the server routes
    the SDK has no method for: a raw file's listing and its `/metadata`."""
    from mascope_sdk._http import http_get
    r = http_get(client.url, path, client.access_token, params=params, timeout=timeout,
                 **transport_kwargs(client))
    out = r.json()
    if body:
        return out
    return out.get("data", out) if isinstance(out, dict) else out


def fetch_file_metadata(client, sample_file_id: str) -> dict:
    """`GET sample/files/{id}/metadata` of one RAW FILE (not a sample item):
    `num_of_scans`, `stats_per_scan` (the instrument's trailer row of every
    scan the server reads as MS order 'Ms', keyed by the 1-based scan number),
    `stats_per_file` and `centroids_meta` (every scan's start time and
    centroids). The per-scan MS2 source (`peaky.ms2.scans`) is built on it.
    Large and slow (`METADATA_TIMEOUT`); retried as the MS2 calls are, and a
    final answer (an unknown file's 404, the API's own 403) is raised at once."""
    out = _ms2_call(lambda: _api_get(client, f"sample/files/{sample_file_id}/metadata",
                                     timeout=METADATA_TIMEOUT), sample_file_id)
    return out if isinstance(out, dict) else {}


def fetch_sample_files(client, *, instrument: str, since: str, until: str | None = None,
                       report: dict | None = None) -> list[dict]:
    """The raw files an instrument recorded in [since, until]
    (`GET sample/files?instrument=&datetime_min=&datetime_max=`; ISO times
    in UTC, compared with the files' `datetime_utc`): `sample_file_id`,
    `filename`, `datetime_utc`, `length`, `polarity` ('+-' when the server's
    reader found both -- e.g. a file whose scan filters it garbles),
    `instrument_type`, `processing_status` ('done', or e.g. 'needs_chemistry'
    for a file it could not build a sample from) and `processing_detail`.
    Asked page by page (`FILE_LIST_PAGE` files, sorted by id, `page` from 0,
    `FILE_LIST_PAUSE_S` apart) until a page comes back short or adds no new
    file; each file once, ordered by `datetime_utc` (then id). Each page is
    retried as the sample record is. `FILE_LIST_MAX_PAGES` full pages raise
    `FileListTruncated` (narrow the range). `report` (a dict, when given)
    receives `server_total` (the files the server counts in the range, its
    answer's `results`; None when it says none), `files` (read) and `pages`:
    fewer files than the server counts -- a file recorded while the pages
    were read can shift one past a page edge -- is the caller's to say."""
    base = {"instrument": str(instrument), "datetime_min": str(since)}
    if until:
        base["datetime_max"] = str(until)
    seen: dict[str, dict] = {}
    total = None
    for page in range(FILE_LIST_MAX_PAGES):
        if page:
            time.sleep(FILE_LIST_PAUSE_S)
        params = dict(base, sort="sample_file_id", order="asc", page=page, limit=FILE_LIST_PAGE)
        out = _ms2_call(lambda p=params: _api_get(client, "sample/files", params=p,
                                                  timeout=FILE_LIST_TIMEOUT, body=True),
                        str(instrument), retry_status=_RECORD_RETRY_STATUS)
        if isinstance(out, dict):
            n = out.get("results")
            total = int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else total
            out = out.get("data")
        rows = [r for r in (out or []) if isinstance(r, dict)]
        new = 0
        for r in rows:
            k = str(r.get("sample_file_id") or "")
            if k not in seen:
                seen[k] = r
                new += 1
        if len(rows) < FILE_LIST_PAGE or not new:
            break
    else:
        raise FileListTruncated(
            f"the file listing of {instrument} reached {FILE_LIST_MAX_PAGES} full pages of "
            f"{FILE_LIST_PAGE} files ({len(seen)} read"
            + (f" of the {total} the server counts" if total is not None else "")
            + "): the files left out lie anywhere in the range -- narrow --since / --until")
    if report is not None:
        report.update(server_total=total, files=len(seen), pages=page + 1)
    return sorted(seen.values(), key=lambda r: (str(r.get("datetime_utc") or ""),
                                                str(r.get("sample_file_id") or "")))


# ---------------------------------------------------------------------------
# Time slices of long files (batch/slices.py; docs/SAMPLING.md §3f)
# ---------------------------------------------------------------------------
# A time-ranged read of a sample's peaks (`get_peaks(t_min=, t_max=)`) is
# aggregated from each peak's per-scan time series and LEAVES OUT every peak
# whose series the server has not computed yet, warning "N peak(s) were
# excluded because their timeseries have not been computed yet". The SDK's
# `compute_peak_timeseries` asks /peaks with areas=heights=False to list them,
# which a server refuses (HTTP 400, measured 2026-11-14); the route that works
# is one `get_peak_timeseries(peak_id=...)` per missing peak (2-3 s each on an
# 18-h Orbitrap file, ~7 s on a 30-min TOF file), one at a time.
#
# The caches below are keyed on the server's CURRENT peak list of the sample
# (`peak_list_fingerprint`: the count and a hash of the sorted peak ids), read
# fresh on every call -- that whole-file read is also the file table each
# slice's S/N is scaled by, so it costs nothing extra. A re-pick on the server
# (new peak ids) discards the slice reads and the ledger lines of the peaks
# that vanished, and what is missing is computed again. The sample record
# carries no peak-processing time: its `sample_item_utc_modified` moves on every
# match (the server's match controller stamps it), which leaves the peaks as they
# were, so it is not part of the key. fetch_peaks' `peaks.v2` cache is not reused
# as the file list: it is a matches=True read (one row per server match),
# cached for good by design (an assignment rerun reads the table it read before),
# and the slice path needs the server's current list, which is one read anyway.

#: Seconds between two per-peak time-series requests, and between two slice
#: reads: one request at a time, with a breath between them.
TIMESERIES_PAUSE_S = 0.2

#: Per-sample ledger of the per-peak time-series requests (`<cache_root>/<sid>/`),
#: one JSON line per attempt; the last line of a peak wins.
TIMESERIES_LEDGER = "timeseries_ledger.v1.jsonl"

#: Per-sample cache of the slice reads (`<cache_root>/<sid>/<dir>/<t0>-<t1>.parquet`)
#: and the fingerprint of the peak list they were read under (`SLICE_FINGERPRINT`
#: in the same directory). `FILE_PEAKS_CACHE` is the pre-fingerprint copy of the
#: file read (slices 0.1.0); it is no longer written, and deleted with a
#: discarded cache.
SLICE_CACHE_DIR = "slices.v1"
SLICE_FINGERPRINT = "fingerprint.json"
FILE_PEAKS_CACHE = "file_peaks.v1.parquet"

#: Per-sample lock file (`<cache_root>/<sid>/`): one run at a time computes and
#: reads a sample's slices. A second run WAITS for it (polling every
#: `SLICE_LOCK_POLL_S`) rather than skipping: a skipped sample would hand the
#: selection a slice table without it, which reads as "no peak bright in any
#: slice" -- a silent recall loss -- whereas after the first run the second finds
#: everything cached and costs one read. The wait is bounded: `SLICE_LOCK_WAIT_S`
#: is 3x the measured first compute of the 18.2-h Orbitrap file (40 min), after
#: which the run stops with `SliceCacheBusy` naming the holder's pid.
SLICE_LOCK = "slices.lock"
SLICE_LOCK_WAIT_S = 2 * 3600.0
SLICE_LOCK_POLL_S = 5.0

#: Statuses of a per-peak request that answer for that ONE peak. A refusal
#: (400 / 404 / 409 / 422) is ledgered `refused` and not asked again unless
#: `retry_failed`; a 500 that outlasts the retries is ledgered `failed-transient`
#: and asked again on the next run. The API's own 403 is about the sample (the
#: token may not read it, or its id is stale), not about one peak: it stops the
#: run (`SlicePermissionError`) with nothing ledgered. Anything else (a dropped
#: connection, 401, a proxy block that outlasts the retries) stops the run too,
#: which resumes from the ledger.
_PEAK_REFUSED_STATUS = (400, 404, 409, 422)
_PEAK_TRANSIENT_STATUS = (500,)
LEDGER_REFUSED, LEDGER_TRANSIENT = "refused", "failed-transient"

_EXCLUDED = re.compile(r"(\d+)\s+peak\(s\)\s+were\s+excluded", re.I)


class SlicePermissionError(RuntimeError):
    """The server answered a sample's per-peak time-series request with its own
    HTTP 403: the token may not read this sample (or the id is stale). Raised
    for the sample, with nothing ledgered; `reason` has no server address."""

    def __init__(self, sample_id: str, reason: str):
        self.sample_id = str(sample_id)
        self.reason = reason
        super().__init__(f"the server refused the per-peak time series of sample {sample_id!r} with its own "
                         f"HTTP 403 ({reason}): the token may not read this sample, or its id is stale. "
                         "Nothing was recorded in the ledger; fix the access (or the id) and run again.")


class SliceCacheBusy(RuntimeError):
    """Another run held a sample's slice lock for longer than the wait."""


def excluded_peak_count(frame) -> int:
    """Peaks a time-ranged read left out for want of a time series, read off the
    server's warning in `frame.attrs['warnings']` (0 when it warned of none)."""
    warns = (getattr(frame, "attrs", None) or {}).get("warnings") or []
    n = 0
    for w in warns:
        m = _EXCLUDED.search(str(w))
        if m:
            n += int(m.group(1))
    return n


def _peaks_read(client, sample_id: str, **kw):
    """One matches-free peaks read of `sample_id` (time-ranged with t_min / t_max),
    retried by status like the sample record (`_RECORD_RETRY_STATUS`)."""
    return _ms2_call(lambda: client.samples.get_peaks(sample_id, matches=False, **kw), sample_id,
                     retry_status=_RECORD_RETRY_STATUS)


def _atomic_write(path: Path, write) -> None:
    """`write(tmp)` to a temporary file beside `path`, then `os.replace` it onto
    `path`: a run killed mid-write leaves the old file or none, never a
    truncated one under the final name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_cached_parquet(path: Path, log=print):
    """A cached parquet, or None (the file deleted) when it cannot be read -- a
    file cut by a crash before writes were atomic must not stop later runs."""
    try:
        return pd.read_parquet(path)
    except Exception as exc:              # noqa: BLE001 -- any unreadable cache is re-read from the server
        log(f"[slices] unreadable cache file {Path(path).name} ({type(exc).__name__}); reading it again")
        Path(path).unlink(missing_ok=True)
        return None


_HELD_LOCKS: dict = {}


@contextlib.contextmanager
def sample_cache_lock(cache_root: Path, sample_id: str, *, wait_s: float = SLICE_LOCK_WAIT_S,
                      poll_s: float | None = None, log=print):
    """Hold `<cache_root>/<sid>/SLICE_LOCK` (fcntl.flock, exclusive): one run at a
    time computes, reads and caches a sample's slices. Re-entrant within one
    thread (fetch_slice_peaks holds it around ensure_peak_timeseries). A held
    lock is waited for, polling every `poll_s`, up to `wait_s` seconds, then
    `SliceCacheBusy` (see SLICE_LOCK). `poll_s` None: SLICE_LOCK_POLL_S."""
    poll_s = SLICE_LOCK_POLL_S if poll_s is None else float(poll_s)
    path = Path(cache_root) / str(sample_id) / SLICE_LOCK
    key = (threading.get_ident(), str(path.absolute()))
    if key in _HELD_LOCKS:
        _HELD_LOCKS[key] += 1
        try:
            yield
        finally:
            _HELD_LOCKS[key] -= 1
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        t0, told = time.monotonic(), False
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                fh.seek(0)
                holder = fh.read().strip() or "unknown"
                waited = time.monotonic() - t0
                if waited >= wait_s:
                    raise SliceCacheBusy(
                        f"sample {sample_id!r}: another run (pid {holder}) has held its slice cache for "
                        f"{waited:.0f} s (the wait is {wait_s:.0f} s); run again when it has finished") from None
                if not told:
                    log(f"[slices] {sample_id}: another run (pid {holder}) is computing this sample's slices; "
                        f"waiting for it (up to {wait_s:.0f} s), then reading what it cached")
                    told = True
                time.sleep(max(0.0, min(poll_s, wait_s - waited)))
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        _HELD_LOCKS[key] = 1
        try:
            yield
        finally:
            _HELD_LOCKS.pop(key, None)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def peak_list_fingerprint(file_peaks: pd.DataFrame) -> dict:
    """The key of a sample's slice caches: the server's peak list as
    {'n_peaks', 'ids_sha256' (of the sorted unique peak ids, newline-joined)}."""
    ids = sorted(set(file_peaks["peak_id"].astype(str)))
    return {"n_peaks": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


def _write_ledger(path: Path, recs) -> None:
    _atomic_write(path, lambda tmp: Path(tmp).write_text("".join(json.dumps(r) + "\n" for r in recs)))


def _reconcile_slice_cache(cache_root: Path, sample_id: str, file_peaks: pd.DataFrame, *,
                           refresh: bool = False, log=print) -> dict:
    """Check a sample's slice cache against the server's current peak list.
    Same fingerprint: kept. Different (a re-pick), none on record (a cache
    from before the fingerprint, or no cache), or `refresh`: every cached slice
    read (and the legacy file-peaks copy) is deleted, the ledger loses the lines
    of the peaks that are no longer listed (with `refresh`, every refusal too),
    the new fingerprint is written, and -- when anything was discarded -- one
    line is logged. Returns {'cache': 'kept' | 'new' | 'changed' | 'refreshed',
    'fingerprint', 'n_vanished', 'n_discarded'}."""
    d = Path(cache_root) / str(sample_id)
    sdir = d / SLICE_CACHE_DIR
    fp_path = sdir / SLICE_FINGERPRINT
    fp = peak_list_fingerprint(file_peaks)
    ids = sorted(set(file_peaks["peak_id"].astype(str)))
    old = None
    if fp_path.exists():
        try:
            old = json.loads(fp_path.read_text())
        except ValueError:
            old = None
    same = (isinstance(old, dict) and old.get("n_peaks") == fp["n_peaks"]
            and old.get("ids_sha256") == fp["ids_sha256"])
    if same and not refresh:
        return {"cache": "kept", "fingerprint": fp, "n_vanished": 0, "n_discarded": 0}
    stale = sorted(sdir.glob("*.parquet")) if sdir.exists() else []
    legacy = d / FILE_PEAKS_CACHE
    had_legacy = legacy.exists()
    for f in stale:
        f.unlink(missing_ok=True)
    if had_legacy:
        legacy.unlink()
    keep = set(ids)
    ledger_path = d / TIMESERIES_LEDGER
    n_vanished = 0
    if ledger_path.exists():
        recs = list(_read_ledger(ledger_path).values())
        vanished = {r["peak_id"] for r in recs if r["peak_id"] not in keep}
        n_vanished = len(vanished)
        kept = [r for r in recs if r["peak_id"] in keep and (r.get("ok") or not refresh)]
        if len(kept) != len(recs):
            _write_ledger(ledger_path, kept)
    old_ids = set(old.get("peak_ids") or []) if isinstance(old, dict) else set()
    n_vanished = max(n_vanished, len(old_ids - keep))
    state = "refreshed" if refresh else ("changed" if isinstance(old, dict) else "new")
    if stale or had_legacy or n_vanished or state in ("changed", "refreshed"):
        why = ("a refresh was asked for" if refresh else
               f"the server's peak list changed ({old.get('n_peaks')} -> {fp['n_peaks']} peaks, "
               f"{len(old_ids - keep) if old_ids else n_vanished} gone, "
               f"{len(keep - old_ids) if old_ids else 'some'} new)" if isinstance(old, dict) else
               "the cache predates the peak-list fingerprint")
        log(f"[slices] {sample_id}: {why}; discarded {len(stale)} cached slice read(s) and the ledger lines "
            f"of {n_vanished} vanished peak(s){' and every refusal' if refresh else ''}; reading again")
    _atomic_write(fp_path, lambda tmp: Path(tmp).write_text(json.dumps(
        {**fp, "peak_ids": ids, "utc": pd.Timestamp.now(tz="UTC").isoformat()})))
    return {"cache": state, "fingerprint": fp, "n_vanished": n_vanished, "n_discarded": len(stale)}


@_RP.recorded("timeseries_status", key=lambda client, sample_id, **_: str(sample_id))
def timeseries_status(client, sample_id: str, *, file_peaks: pd.DataFrame | None = None) -> dict:
    """Which of a sample's peaks have a per-scan time series: the whole-file read
    lists them all, a time-ranged read over the whole file (t_min=0) only those
    with one. {'n_peaks', 'with', 'missing' (peak ids), 'n_excluded_warned' (the
    server's own count), 'file_peaks' (the whole read)}."""
    whole = file_peaks if file_peaks is not None else _peaks_read(client, sample_id)
    if whole is None or not len(whole):
        raise RuntimeError(f"no peaks returned for sample {sample_id!r}")
    ranged = _peaks_read(client, sample_id, t_min=0)
    every = list(dict.fromkeys(whole["peak_id"].astype(str)))
    have = set(ranged["peak_id"].astype(str)) if ranged is not None and len(ranged) else set()
    return {"n_peaks": len(every), "with": [p for p in every if p in have],
            "missing": [p for p in every if p not in have],
            "n_excluded_warned": excluded_peak_count(ranged), "file_peaks": whole}


def _read_ledger(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:            # a line cut by an interrupted write
                continue
            if isinstance(rec, dict) and rec.get("peak_id"):
                out[str(rec["peak_id"])] = rec
    return out


def _ledger_refused(rec: dict) -> bool:
    """A ledger line that records a refusal (not asked again without
    `retry_failed`). A failed line written before the statuses were split
    (no `status`) is a refusal unless its text is an HTTP 500."""
    if rec.get("ok"):
        return False
    status = rec.get("status")
    if status is None:
        return not str(rec.get("error") or "").startswith("[HTTP 500]")
    return status == LEDGER_REFUSED


def _peak_failure(exc: Exception) -> str | None:
    """`LEDGER_REFUSED` / `LEDGER_TRANSIENT` for an error that answers for one
    peak, None for one that must stop the run. The API's own 403 raises
    `SlicePermissionError` from the caller before this is asked."""
    status = getattr(exc, "status_code", None)
    if status in _PEAK_REFUSED_STATUS:
        return LEDGER_REFUSED
    if status in _PEAK_TRANSIENT_STATUS:
        return LEDGER_TRANSIENT
    return None


@_RP.recorded("ensure_peak_timeseries",
              key=lambda client, sample_id, *, retry_failed=False, **_: [str(sample_id), bool(retry_failed)])
def ensure_peak_timeseries(client, sample_id: str, *, cache_root: Path = CACHE_ROOT,
                           pause_s: float = TIMESERIES_PAUSE_S, retry_failed: bool = False,
                           file_peaks: pd.DataFrame | None = None, lock_wait_s: float = SLICE_LOCK_WAIT_S,
                           log=print) -> dict:
    """Have the server compute every per-scan peak time series `sample_id` lacks,
    so that a time-ranged read includes every peak of its averaged spectrum.

    Lists the peaks without one (`timeseries_status`), tries the SDK's
    `compute_peak_timeseries` and, when it raises (it does on a server that
    refuses its listing read), asks for them one `get_peak_timeseries` at a
    time, `pause_s` apart, each retried by status on a transient block. Every
    attempt goes into the ledger (`<cache_root>/<sid>/TIMESERIES_LEDGER`): a run
    that stops (a dropped connection, an outlasting block) is called again and
    goes on where it stopped -- the server's own list is the truth, so a peak
    computed is never asked for twice. A peak the server refuses (HTTP 400 /
    404 / 409 / 422) is ledgered `refused` and not asked again unless
    `retry_failed`; a 500 that outlasts the retries is ledgered
    `failed-transient` and asked again next time; the API's own 403 stops the
    run (`SlicePermissionError`), nothing ledgered. Runs under the sample's
    lock (`sample_cache_lock`). Returns a record: n_peaks, n_with_before,
    n_missing, route ('none' | 'sdk' | 'per_peak'), sdk_error, computed, failed
    (refused peak ids), failed_transient, skipped_failed, still_missing,
    seconds. `file_peaks`: the sample's whole read, when the caller has it
    (saves one request)."""
    with sample_cache_lock(cache_root, sample_id, wait_s=lock_wait_s, log=log):
        return _ensure_peak_timeseries(client, sample_id, cache_root=cache_root, pause_s=pause_s,
                                       retry_failed=retry_failed, file_peaks=file_peaks, log=log)


def _ensure_peak_timeseries(client, sample_id, *, cache_root, pause_s, retry_failed, file_peaks, log) -> dict:
    t_start = time.time()
    st = timeseries_status(client, sample_id, file_peaks=file_peaks)
    rec = {"n_peaks": st["n_peaks"], "n_with_before": len(st["with"]), "n_missing": len(st["missing"]),
           "route": "none", "sdk_error": None, "computed": 0, "failed": [], "failed_transient": [],
           "skipped_failed": 0}
    if not st["missing"]:
        return {**rec, "still_missing": 0, "seconds": round(time.time() - t_start, 1)}
    try:
        rec["computed"] = int(client.samples.compute_peak_timeseries(sample_id, peak_ids=list(st["missing"])) or 0)
        rec["route"] = "sdk"
    except Exception as exc:              # noqa: BLE001 -- the fallback below is the measured route
        rec["sdk_error"] = server_error_text(exc)[:200]
        log(f"[slices] {sample_id}: the SDK's compute_peak_timeseries failed ({rec['sdk_error']}); "
            "computing the time series one peak at a time")
        st = timeseries_status(client, sample_id, file_peaks=st["file_peaks"])   # it may have done some
        rec["route"] = "per_peak"
        ledger_path = Path(cache_root) / sample_id / TIMESERIES_LEDGER
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger = _read_ledger(ledger_path)
        todo = []
        for pid in st["missing"]:
            prev = ledger.get(pid)
            if prev is not None and _ledger_refused(prev) and not retry_failed:
                rec["skipped_failed"] += 1
                rec["failed"].append(pid)
                continue
            todo.append(pid)
        n_ok_ledger = sum(1 for p in todo if (ledger.get(p) or {}).get("ok"))
        if n_ok_ledger:
            log(f"[slices] {sample_id}: {n_ok_ledger} peak(s) the ledger records as computed are still "
                "excluded by the server; asking again")
        t_loop = time.time()
        with ledger_path.open("a") as fh:
            for i, pid in enumerate(todo):
                t1 = time.time()
                try:
                    _ms2_call(lambda pid=pid: client.samples.get_peak_timeseries(sample_id, peak_id=pid),
                              sample_id, retry_status=_RECORD_RETRY_STATUS)
                    line = {"peak_id": pid, "ok": True}
                    rec["computed"] += 1
                except Exception as exc:  # noqa: BLE001 -- one peak's refusal is recorded, the rest raises
                    if is_api_403(exc):
                        raise SlicePermissionError(sample_id, server_error_text(exc)[:200]) from exc
                    kind = _peak_failure(exc)
                    if kind is None:
                        raise
                    line = {"peak_id": pid, "ok": False, "status": kind, "error": server_error_text(exc)[:200]}
                    rec["failed" if kind == LEDGER_REFUSED else "failed_transient"].append(pid)
                line.update(s=round(time.time() - t1, 2), utc=pd.Timestamp.now(tz="UTC").isoformat())
                fh.write(json.dumps(line) + "\n")
                fh.flush()
                if (i + 1) % 50 == 0 or i + 1 == len(todo):
                    el = time.time() - t_loop
                    log(f"[slices] {sample_id}: time series {i + 1}/{len(todo)} "
                        f"({el:.0f} s, ~{el / (i + 1) * (len(todo) - i - 1):.0f} s left)")
                if pause_s and i + 1 < len(todo):
                    time.sleep(pause_s)
        if rec["failed_transient"]:
            log(f"[slices] {sample_id}: {len(rec['failed_transient'])} peak(s) answered HTTP 500 after the "
                "retries; recorded as failed-transient and asked again on the next run")
    end = timeseries_status(client, sample_id, file_peaks=st["file_peaks"])
    rec["still_missing"] = len(end["missing"])
    rec["seconds"] = round(time.time() - t_start, 1)
    return rec


def _slice_cache(cache_root: Path, sample_id: str, t0: int, t1: int) -> Path:
    return Path(cache_root) / sample_id / SLICE_CACHE_DIR / f"{int(t0)}-{int(t1)}.parquet"


@_RP.recorded("fetch_window_peaks", key=lambda client, sample_id, t0, t1, **_: [str(sample_id), int(t0), int(t1)])
def fetch_window_peaks(client, sample_id: str, t0: int, t1: int, *, cache_root: Path = CACHE_ROOT,
                       use_cache: bool = True, log=print):
    """The matches-free peaks of `sample_id` over [t0, t1] s (a time-ranged read,
    the server's m/z) and how many peaks the server left out of it for want of
    a time series. Cached under `<cache_root>/<sid>/SLICE_CACHE_DIR/` only when
    the server warned of nothing: a short read (or an empty one the SDK cannot
    vouch for, from a server that does not list its warnings) is read again
    next time. The write is atomic; an unreadable cache file is read again.
    The cache's validity against the server's peak list is the caller's
    (fetch_slice_peaks keys it on `peak_list_fingerprint`)."""
    w, n_out, _ = _window_read(client, sample_id, t0, t1, cache_root=cache_root, use_cache=use_cache, log=log)
    return w, n_out


def _window_read(client, sample_id, t0, t1, *, cache_root, use_cache, log):
    """fetch_window_peaks' (frame, n_excluded) plus whether the server was asked."""
    cfile = _slice_cache(cache_root, sample_id, t0, t1)
    if use_cache and cfile.exists():
        cached = _read_cached_parquet(cfile, log=log)
        if cached is not None:
            return cached, 0, False
    w = _peaks_read(client, sample_id, t_min=float(t0), t_max=float(t1))
    n_out = excluded_peak_count(w)
    warned = bool((getattr(w, "attrs", None) or {}).get("warnings"))
    if w is None:
        w = pd.DataFrame(columns=["peak_id", "mz", "height", "area", "signal_to_noise"])
    if not warned:
        frame = pd.DataFrame(w)
        _atomic_write(cfile, lambda tmp: frame.to_parquet(tmp))
    return w, n_out, True


def _slice_plan_key(client, plan, *, compute: bool = True, **_) -> dict:
    """fetch_slice_peaks' record key: the plan's sliced rows (every column, which slices.slice_rows
    reads, by column name; a value that is not a number, string or None by its repr), `compute`,
    and the axis correction registered for each sliced parent sample (`axis_correction`, which
    `_axis_corrected` applies to the answer's `mz`), digested as a merge-only key's state inputs
    are (replay._digest_canon; one that cannot be read enters as replay._unreadable, so the call
    misses). The cache, lock and pause knobs do not change the answer."""
    sliced = plan[plan["sliced"].astype(bool)] if len(plan) else plan
    cols = sorted(str(c) for c in sliced.columns)
    plain = (str, int, float, bool, type(None), np.generic)
    rows = [[r[c] if isinstance(r[c], plain) else repr(r[c]) for c in cols]
            for r in sliced.rename(columns=str).to_dict("records")]
    axis = {}
    if "parent_sample_item_id" in sliced.columns:
        for sid in sorted({str(s) for s in sliced["parent_sample_item_id"]}):
            try:
                axis[sid] = _RP._digest_canon(axis_correction(sid))
            except Exception as exc:             # noqa: BLE001 -- not readable: the call misses
                axis[sid] = _RP._unreadable(exc)
    return {"columns": cols, "rows": rows, "compute": bool(compute), "axis": axis}


@_RP.recorded("fetch_slice_peaks", key=_slice_plan_key)
def fetch_slice_peaks(client, plan: pd.DataFrame, *, cache_root: Path = CACHE_ROOT, compute: bool = True,
                      use_cache: bool = True, refresh: bool = False, pause_s: float = TIMESERIES_PAUSE_S,
                      retry_failed: bool = False, lock_wait_s: float = SLICE_LOCK_WAIT_S,
                      log=print) -> pd.DataFrame:
    """The per-peak table of every slice in `plan` (batch/slices.plan_slices; its
    unsliced rows are skipped), with the columns of a batch peak table
    (fetch_batch_peaks) -- `sample_item_id` the virtual id, `datetime_utc` the
    slice's start, `mz` / `height` / `area` of the window, `signal_to_noise` of
    the slice (slices.slice_rows) -- plus `parent_sample_item_id`, `slice_t0`,
    `slice_t1`, `height_file`, `signal_to_noise_file`, `sn_source`, `mz_server`.
    `mz` carries the parent sample's axis correction exactly as fetch_peaks
    applies it to the file's rows (`set_axis_correction`); `mz_server` is the
    server's m/z (what the caches hold).

    Per sliced sample, under its lock (`sample_cache_lock`; a second run on the
    same sample waits): its matches-free whole read (always from the server:
    it is the cache key, `peak_list_fingerprint`, and the file table the S/N
    is scaled by); a changed peak list or `refresh` discards the slice cache
    and the ledger lines of vanished peaks (`refresh`: every refusal too;
    `_reconcile_slice_cache`); then, with `compute` and any slice uncached,
    `ensure_peak_timeseries` (the slow part, once, resumable); then one
    time-ranged read per slice. A sample all of whose slices are cached under
    the current fingerprint costs one request. `attrs['slicing']` holds, per
    sample, the time-series record, the cache state and fingerprint,
    n_slices / n_slices_short (reads that still left peaks out) /
    max_excluded, `sn_source` (rows per S/N path, slices.SN_SOURCES) and
    `axis_corrected`."""
    from peaky.batch import slices as SL
    sliced = plan[plan["sliced"].astype(bool)] if len(plan) else plan
    out, record = [], {}
    for sid, grp in sliced.groupby("parent_sample_item_id", sort=False):
        sid = str(sid)
        with sample_cache_lock(cache_root, sid, wait_s=lock_wait_s, log=log):
            file_peaks = _peaks_read(client, sid)
            if file_peaks is None or not len(file_peaks):
                raise RuntimeError(f"no peaks returned for sample {sid!r}")
            cache = _reconcile_slice_cache(cache_root, sid, file_peaks, refresh=refresh, log=log)
            all_cached = use_cache and all(
                _slice_cache(cache_root, sid, a, b).exists() for a, b in zip(grp.slice_t0, grp.slice_t1))
            rec = {"n_slices": len(grp), "timeseries": None, "cache": cache["cache"],
                   "fingerprint": cache["fingerprint"], "n_vanished": cache["n_vanished"]}
            if compute and not all_cached:
                rec["timeseries"] = ensure_peak_timeseries(client, sid, cache_root=cache_root, pause_s=pause_s,
                                                           retry_failed=retry_failed or refresh,
                                                           file_peaks=file_peaks, lock_wait_s=lock_wait_s,
                                                           log=log)
            n_short, max_out, rows = 0, 0, []
            for i, sl in enumerate(grp.to_dict("records")):
                w, n_out, asked = _window_read(client, sid, sl["slice_t0"], sl["slice_t1"], cache_root=cache_root,
                                               use_cache=use_cache, log=log)
                n_short += bool(n_out)
                max_out = max(max_out, n_out)
                if len(w):
                    rows.append(SL.slice_rows(w, file_peaks, pd.Series(sl)))
                if pause_s and asked and i + 1 < len(grp):
                    time.sleep(pause_s)
        part = pd.concat(rows, ignore_index=True) if rows else None
        if part is not None:
            part.insert(part.columns.get_loc("mz") + 1, "mz_server", part["mz"].astype(float))
            part = _axis_corrected(sid, part)
            out.append(part)
        counts = SL.sn_source_counts(part if part is not None else pd.DataFrame())
        rec.update(n_slices_short=n_short, max_excluded=max_out, n_file_peaks=int(file_peaks["peak_id"].nunique()),
                   sn_source=counts, axis_corrected=axis_correction(sid) is not None)
        if n_short:
            log(f"[slices] {sid}: {n_short} of {len(grp)} slice reads left out up to {max_out} peak(s) "
                "without a time series" + ("" if compute else " (compute=False)"))
        if counts[SL.SN_UNMATCHED] or counts[SL.SN_WINDOW] or counts[SL.SN_NONE]:
            log(f"[slices] {sid}: slice S/N paths {counts} (unmatched / none rows carry NaN S/N)")
        record[sid] = rec
    table = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["sample_item_id", "sample_item_name", "datetime_utc", *SL.PEAK_COLS, "mz_server", "height_file",
                 "signal_to_noise_file", "sn_source", "parent_sample_item_id", "slice_t0", "slice_t1"])
    table.attrs["slicing"] = record
    return table

# ---------------------------------------------------------------------------
# Peaks
# ---------------------------------------------------------------------------
# --- offline samples ----------------------------------------------------------
# A sample that exists only in this process: a synthetic table (one peak per
# batch trace, batch.tracefirst) or a fixture. Registered here it is served by
# fetch_peaks without a server, and with `client=None` the mechanism lookups
# resolve to the names themselves for the channels the sample declares -- so
# assign.run(..., peaks=frame) runs the whole engine on the local scorer with no
# round trip at all.
_OFFLINE: dict[str, tuple[pd.DataFrame, frozenset]] = {}
# What an offline sample is scored at, when it stands in for a measured one
# (`register_offline_sample(scoring=)`): see `scoring_for_sample`.
_OFFLINE_SCORING: dict = {}


def register_offline_sample(sample_id: str, peaks: pd.DataFrame, mechanisms=(), *,
                            scoring=None) -> None:
    """Serve `peaks` as `sample_id` from now on (this process only); `mechanisms`
    are the mechanism names its channels use ('[M-H]-', '[M+NO3]-', ...; the
    legacy '-H+' spelling names the same channel).

    `scoring` is what the sample is judged at. An offline sample has no server
    record to name its instrument and usually no server matches to fit a width
    from, so without it `scoring_for_sample` falls back to the more forgiving
    class (a TOF's) at zero offset -- wrong for a table that stands in for a
    measured sample, such as a decoy arm of a scored run. Pass the measured
    sample's `pattern_scoring` snapshot (a run's batch summary records one per
    sample) or a `PatternScoring` to be judged exactly as it was, or an
    instrument class ('orbi' / 'tof') to be judged at that class's width.
    Registering again replaces the table and the scoring and forgets any
    scoring computed for the old table."""
    _check_offline_scoring(scoring)
    if isinstance(scoring, str):
        scoring = scoring.strip().lower()
    _OFFLINE[sample_id] = (peaks, frozenset(mechanisms))
    _OFFLINE_SCORING[sample_id] = scoring
    _SCORING_CACHE.pop(sample_id, None)
    _SELF_CENTRE.pop(sample_id, None)
    _SCORING_TREND.pop(sample_id, None)
    _SCORING_TREND_INHERITED.discard(sample_id)
    _ISO_SCORING.pop(sample_id, None)
    _ISO_SCORING_INHERITED.discard(sample_id)
    _ISO_MERGE.pop(sample_id, None)
    _ISO_ABSENCE_PDET.pop(sample_id, None)
    _ISO_ABSENCE_REAGENT_LINE.pop(sample_id, None)
    _ISO_ABSENCE_COUNTS.pop(sample_id, None)


def _check_offline_scoring(scoring) -> None:
    """Refuse a `register_offline_sample(scoring=)` that could not be scored at:
    a class other than 'orbi' / 'tof'; a snapshot or `PatternScoring` whose
    width, offset or window is not a finite real number (an unset width or
    offset of a `PatternScoring` is allowed: the library default / zero), whose
    width or window is not > 0, or whose abundance floor is not in [0, 1) (a
    snapshot may omit its floor: the library default); or any other type."""
    from numbers import Real

    from mascope_tools.composition import PatternScoring

    def num(v, name, *, optional=False):
        if v is None and optional:
            return None
        if isinstance(v, bool) or not isinstance(v, Real):        # text, None, a container: not a number
            raise ValueError(f"{name} is not a number: {v!r}")
        try:
            x = float(v)
        except (ValueError, OverflowError):
            raise ValueError(f"{name} is not a number: {v!r}") from None
        if not np.isfinite(x):
            raise ValueError(f"{name} is not finite: {v!r}")
        return x

    if scoring is None:
        return
    if isinstance(scoring, str):
        if scoring.strip().lower() not in ("orbi", "tof"):
            raise ValueError(f"an offline sample's instrument class is 'orbi' or 'tof', not {scoring!r}")
        return
    if isinstance(scoring, PatternScoring):
        sigma = num(scoring.sigma_ppm, "sigma_ppm", optional=True)
        num(scoring.mu_ppm, "mu_ppm", optional=True)
        window = num(scoring.mz_tolerance_ppm, "mz_tolerance_ppm")
        floor = num(scoring.abundance_floor, "abundance_floor")
    elif isinstance(scoring, dict):
        try:
            sigma = num(scoring.get("sigma_ppm"), "sigma_ppm")
            num(scoring.get("mu_ppm"), "mu_ppm")
            window = num(scoring.get("mz_tolerance_ppm"), "mz_tolerance_ppm")
            floor = num(scoring.get("abundance_floor"), "abundance_floor", optional=True)
        except ValueError as e:
            raise ValueError(f"a pattern_scoring snapshot to inherit needs finite numbers for sigma_ppm, "
                             f"mu_ppm and mz_tolerance_ppm, and abundance_floor if given: {e}") from None
    else:
        raise TypeError(f"an offline sample's scoring is a pattern_scoring snapshot, a PatternScoring or "
                        f"'orbi' / 'tof', not {type(scoring).__name__}")
    if (sigma is not None and sigma <= 0) or window <= 0:
        raise ValueError(f"an inherited width and window must be > 0: sigma {sigma}, window {window}")
    if floor is not None and not 0 <= floor < 1:
        raise ValueError(f"an inherited abundance floor is in [0, 1): {floor}")


def unregister_offline_sample(sample_id: str) -> None:
    _OFFLINE.pop(sample_id, None)
    _OFFLINE_SCORING.pop(sample_id, None)
    _SCORING_CACHE.pop(sample_id, None)
    _SELF_CENTRE.pop(sample_id, None)
    _SCORING_TREND.pop(sample_id, None)
    _SCORING_TREND_INHERITED.discard(sample_id)
    _ISO_SCORING.pop(sample_id, None)
    _ISO_SCORING_INHERITED.discard(sample_id)
    _ISO_MERGE.pop(sample_id, None)
    _ISO_ABSENCE_PDET.pop(sample_id, None)
    _ISO_ABSENCE_REAGENT_LINE.pop(sample_id, None)
    _ISO_ABSENCE_COUNTS.pop(sample_id, None)


def is_offline_sample(sample_id: str) -> bool:
    return sample_id in _OFFLINE


def _offline_mechanisms() -> set:
    return set().union(*(m for _, m in _OFFLINE.values())) if _OFFLINE else set()


def fetch_peaks(client, sample_id: str, *, use_cache: bool = True,
                cache_root: Path = CACHE_ROOT) -> pd.DataFrame:
    """Pull the raw peak table (with Mascope's own matches flattened in) and
    cache it. Returns the full multi-row-per-peak frame; dedup is the ledger's
    job. An offline sample (`register_offline_sample`) is served from memory.

    The cache file is versioned because the peaks payload gained the per-peak
    `signal_to_noise` the scorer judges a faint line by: a frame cached before
    the server sent it has no such column, and silently scoring without it is
    the difference between charging an absent isotopologue and excusing it.

    A sample under the batch's axis correction (`set_axis_correction`) comes
    back with its `mz` corrected; the cache always holds the server's m/z."""
    if sample_id in _OFFLINE:
        return _axis_corrected(sample_id, _OFFLINE[sample_id][0].copy())
    return _axis_corrected(sample_id, _server_peaks(client, sample_id, use_cache=use_cache,
                                                    cache_root=cache_root))


@_RP.recorded("fetch_peaks", key=lambda client, sample_id, **_: str(sample_id))
def _server_peaks(client, sample_id: str, *, use_cache: bool, cache_root: Path) -> pd.DataFrame:
    """The server's peak table (disk cache first), before any axis correction."""
    cdir = Path(cache_root) / sample_id
    cfile = cdir / "peaks.v2.parquet"
    if use_cache and cfile.exists():
        return pd.read_parquet(cfile)
    peaks = client.samples.get_peaks(sample_id=sample_id, matches=True)
    if peaks is None or len(peaks) == 0:
        raise RuntimeError(f"no peaks returned for sample {sample_id!r}")
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        peaks.to_parquet(cfile)
    except Exception:
        peaks.to_csv(cdir / "peaks.csv", index=False)
    return peaks


def fetch_spectrum(client, sample_id: str, mz_min: float, mz_max: float):
    """One window of a sample's raw profile (`samples.get_spectrum`): what the
    peak-width measurement reads (batch/tracefirst.measure_resolution)."""
    return client.samples.get_spectrum(sample_id, mz_min=mz_min, mz_max=mz_max)


def _scope_share(fit, peaks) -> float | None:
    """The share of `peaks`' m/z inside the axis correction's scope (massqc.in_scope),
    rounded; None without peaks."""
    from peaky.batch.massqc import in_scope
    if fit is None or peaks is None or "mz" not in getattr(peaks, "columns", ()):
        return None
    if "peak_id" in peaks.columns:          # the raw table has one row per server match
        peaks = peaks.drop_duplicates("peak_id")
    mz = pd.to_numeric(peaks["mz"], errors="coerce").dropna().to_numpy(dtype=float)
    if not len(mz):
        return None
    return round(float(np.mean(in_scope(fit, mz))), 4)


def _axis_corrected(sample_id: str, peaks: pd.DataFrame) -> pd.DataFrame:
    fit = _AXIS.get(str(sample_id))
    if fit is None or "mz" not in peaks.columns:
        return peaks
    from peaky.batch.massqc import apply_correction
    peaks = peaks.copy()
    peaks["mz"] = apply_correction(fit, peaks["mz"].to_numpy(dtype=float))
    return peaks


def resolve_mechanism_ids(client, names: list[str]) -> dict[str, str]:
    """Map ionization-mechanism names ('[M-H]-', '[M+Br]-') to their ids.

    A row is matched by the mechanism it names, not by its spelling: a server
    before Mascope 1.10 stores the legacy '-H+' and one from 1.10 on the
    standard '[M-H]-', and both answer for '[M-H]-'. The keys of the result
    are the names as they were asked.

    With no client (an offline sample) a name is its own id, and only the
    channels the registered offline samples declare resolve -- matched by the
    same key, so a sample declared in either spelling opens its channels; a
    side channel resolves only when the sample registered it too (assign.run
    registers the side channels the run opens), as on a server that does not
    list it otherwise."""
    if client is None:
        allowed = {_mechanism_key(m) for m in _offline_mechanisms()}
        return {n: n for n in names if _mechanism_key(n) in allowed}
    table = client.ionization.list()
    by_key = {_mechanism_key(r.ionization_mechanism): r.ionization_mechanism_id
              for r in table.itertuples()}
    out: dict[str, str] = {}
    for n in names:
        key = _mechanism_key(n)
        if key in by_key:
            out[n] = by_key[key]
    return out


# The adduct labels that have a server mechanism, each mapped to that
# mechanism's one spelling: the standard adduct notation, which Mascope stores
# and shows from 1.10 on and which the labels themselves are written in, so a
# value is its key canonicalised ('[M+(CH4N2O)H]+' is stored as
# '[M+CH4N2O+H]+'; test_io_mascope pins every value to `standard_notation`).
# A server before 1.10 stores the legacy '<operation><moiety><moiety charge>'
# spelling ('-H+' for '[M-H]-', '+' for '[M]+.'), so every lookup against a
# server row goes through `_mechanism_key`, which reads both, and never
# through this dict's keys or values directly.
ADDUCT_TO_MECH = {
    "[M-H]-": "[M-H]-",
    "[M+Br]-": "[M+Br]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M+I]-": "[M+I]-",
    "[M+NO3]-": "[M+NO3]-",
    "[M+^NO3]-": "[M+^NO3]-",          # ¹⁵N-labelled nitrate reagent cluster
    "[M+HSO4]-": "[M+HSO4]-",
    "[M+Br2]-": "[M+Br2]-",
    "[M+Br3]-": "[M+Br3]-",
    "[M+I2]-": "[M+I2]-",
    "[M+I3]-": "[M+I3]-",
    "[M+H]+": "[M+H]+",
    "[M+Na]+": "[M+Na]+",
    "[M+NH4]+": "[M+NH4]+",
    "[M+^NH4]+": "[M+^NH4]+",          # ¹⁵N-labelled ammonium reagent cluster
    "[M+CO3]-": "[M+CO3]-",
    "[M+(CH4N2O)H]+": "[M+CH4N2O+H]+",   # protonated-urea (uronium) adduct channel
    "[M+C3H7NH3]+": "[M+C3H7NH3]+",      # protonated-propylamine cluster channel
    # bare molecular cation (EasyIC⁺ fluoranthene charge transfer). The hydride-
    # abstraction twin [M-H]+ is a local-scoring channel (LOCAL_ONLY_ADDUCT_MECH)
    # and stays off this map (the [M-H+I2]- ruling).
    "[M]+.": "[M]+.",
    # electron attachment, the radical anion (Mascope >= 1.10 ships the mechanism
    # in this notation; a server's legacy bare '-' reads as it too). An ANALYTE
    # channel only for a profile that lists it in its adducts (the negative
    # fluoranthene source, profiles.LUMO_NEG); see PROFILE_ONLY_ADDUCTS.
    "[M]-.": "[M]-.",
}
MECH_TO_ADDUCT = {v: k for k, v in ADDUCT_TO_MECH.items()}

#: channels in ADDUCT_TO_MECH that open ONLY when a reagent profile lists them in
#: its `adducts`. [M]-. is the nitrate profiles' ION-ONLY line (never a grid
#: channel there) and a stray server stamp in any negative run; it joined the map
#: for the negative fluoranthene profile alone. So a sample's own [M]-. matches
#: name the channel for auto-detect (`recognised_adducts`, where the profile is a
#: WEAK signature) but never become a run channel by detection
#: (`detect_adducts`), never anchor the mass-error estimate (`_anchor_errors`:
#: the offset seeds of every other run stay what they were), and a side channel
#: never opens them (`--side-channels`, assign.run).
PROFILE_ONLY_ADDUCTS = frozenset({"[M]-."})


def _mechanism_key(name) -> str:
    """The spelling a server's mechanism is compared by: the standard adduct
    notation whichever notation the row is stored in ('-H+' and '[M-H]-' are
    one key), and the text itself where it reads as neither, so an unreadable
    row matches nothing rather than raising (`mascope_tools.composition.mechanism_key`)."""
    from mascope_tools.composition import mechanism_key

    return mechanism_key(str(name))

# POSITIVE-MODE ABSTRACTION CHANNELS -- local-scoring only.
#
# An abstraction ion is the neutral minus a RADICAL (H·, CH3·): hydride
# abstraction [M-H]+ and methyl loss [M-CH3]+. No server before Mascope 1.10
# holds an ionization mechanism for either (a deployment's positive set is
# [M]+., [M+H]+, [M+Na]+, [M+NH4]+, [M+^NH4]+ plus its cluster reagents), so
# they are not in ADDUCT_TO_MECH, which lists the channels a server can name;
# they reach the scorer as tagged tokens instead (LOCAL_MECH_PREFIX). The
# collision that used to keep them out for good is gone with the standard
# notation - the legacy spelling wrote deprotonation '-H+' too, so [M-H]+ and
# [M-H]- shared a name - and Mascope 1.10 ships both mechanisms with the rest,
# so joining the map, and with it the server's ids and the publish path, is
# the follow-up once main runs against that release alone.
#
# The local scorer reads the standard notation, so the two channels are
# spelled to it exactly as their labels are, and it already computes them,
# isotope envelope included: on the 2026-09-22 certified mixture C5H8 on
# [M-H]+ matches C5H7+ @67.0542 at 0.05 ppm with its ¹³C line, and
# C8H24O4Si4 on [M-CH3]+ matches C7H21O4Si4+ @281.0509 with BOTH the ²⁹Si and
# ³⁰Si satellites.
#
# Until that run, the channels were unreachable rather than unscorable: the
# adducts were in a profile and in ADDUCT_SHIFTS, but the mechanism plumbing is
# keyed on server ids, so ADDUCT_TO_MECH filtered them out before the scorer
# ever saw them. Every hydride analyte therefore lost its peak to the
# mass-identical [M+H]+ reading of the neutral two hydrogens lighter (acetone
# read as propenal, isoprene as cyclopentadiene, hexanal as C6H10O), and the
# siloxanes' quantifier ion was named as a neutral that does not exist.
LOCAL_ONLY_ADDUCT_MECH = {
    "[M-H]+": "[M-H]+",
    "[M-CH3]+": "[M-CH3]+",
}

#: An abstraction channel travels through the pipeline INSIDE
#: ``cfg.mechanism_ids``, tagged with this prefix, instead of as a parallel
#: argument. Fourteen call sites already thread `mechanism_ids=cfg.mechanism_ids`
#: from every pass; a second parameter would have to be added to each of them
#: (and to the two that call score_candidates directly), and the one that got
#: missed would silently lose the channel again. The tag is stripped in the two
#: places ids reach the SERVER (`_server_mech_ids`) and translated to a mechanism
#: name in the one place they reach the local scorer (`_mechanism_names`).
LOCAL_MECH_PREFIX = "local:"


def local_mechanism_tokens(adducts: list[str]) -> list[str]:
    """Tagged mechanism tokens for the abstraction channels among `adducts`.
    Empty unless a profile actually asks for one."""
    return [LOCAL_MECH_PREFIX + LOCAL_ONLY_ADDUCT_MECH[a]
            for a in adducts if a in LOCAL_ONLY_ADDUCT_MECH]


def _server_mech_ids(mechanism_ids: list[str] | None) -> list[str] | None:
    """The subset of `mechanism_ids` that are real deployment ids -- what may be
    sent to match_compounds / the cheminfo candidate query."""
    if not mechanism_ids:
        return mechanism_ids
    out = [m for m in mechanism_ids if not str(m).startswith(LOCAL_MECH_PREFIX)]
    return out or None


def _local_mech_names(mechanism_ids: list[str] | None) -> list[str]:
    """The abstraction-channel mechanism names carried in `mechanism_ids`."""
    return [str(m)[len(LOCAL_MECH_PREFIX):]
            for m in (mechanism_ids or []) if str(m).startswith(LOCAL_MECH_PREFIX)]


def recognised_adducts(peaks: pd.DataFrame) -> list[str]:
    """The adduct channels the sample's own peak matches name (the
    `ionization_mechanism` column, either notation), first-seen order; [] when
    there is no column or nothing in it maps to a known channel."""
    if peaks is None or "ionization_mechanism" not in peaks.columns:
        return []
    out: list[str] = []
    for name in peaks["ionization_mechanism"].dropna().unique():
        a = MECH_TO_ADDUCT.get(_mechanism_key(name))
        if a and a not in out:
            out.append(a)
    return out


def detect_adducts(peaks: pd.DataFrame) -> list[str]:
    """Infer the reagent/adduct system from the sample's own peak matches
    (the `ionization_mechanism` column). This is what makes a Br-CIMS sample
    get [M+Br]- offered as an interpretation instead of forcing Br into the
    neutral. Falls back to [M-H]- if nothing is recognised (see
    `recognised_adducts` for the list without that default). A channel that only
    a profile opens (PROFILE_ONLY_ADDUCTS) is never detected into the list."""
    return [a for a in recognised_adducts(peaks) if a not in PROFILE_ONLY_ADDUCTS] or ["[M-H]-"]


def sample_mass_errors(peaks: pd.DataFrame, *,
                       max_abs_ppm: float = 10.0, carry=None) -> list[float]:
    """The ppm mass errors of the sample's OWN server matches (base ions only).

    The sample's anchors: peaks Mascope already attributed to a known species,
    whose error against the theoretical mass is a measurement of this run's mass
    accuracy rather than of any assignment peaky makes. One collection feeds both
    readings of them - the rough offset the pre-calibration gates need, and the
    (mu, sigma) the fit score is judged at - so the two cannot drift apart.

    :param peaks: The raw peaks frame, matches flattened in.
    :param max_abs_ppm: Gross-outlier guard. The default is a compromise for the
        offset; a caller that knows the instrument class should pass its
        matching window, since an anchor outside that window is not a match.
    :param carry: The batch axis model's edge carry (`axis_edge_carry`): an anchor
        outside the model's scope within its reach sits on the measured axis while
        the rest are corrected, so its error is read on the carried scale (less
        the model's edge value, masscal.edge_carry_at) -- the scale the scorer adds
        the carry back on. None: every error as measured.
    :return: The errors in ppm, in the frame's order.
    """
    rows = _anchor_errors(peaks, max_abs_ppm)
    if carry and rows:
        from peaky.assignment.masscal import edge_carry_at
        shift = edge_carry_at(carry, np.array([m for _, m in rows], dtype=float))
        return [p - float(c) for (p, _), c in zip(rows, shift)]
    return [p for p, _ in rows]


def _anchor_errors(peaks: pd.DataFrame, max_abs_ppm: float) -> list[tuple[float, float]]:
    """(ppm error, m/z) of each anchor `sample_mass_errors` reads, in the frame's order."""
    from peaky.chem import chemistry as C
    cols = {"target_compound_formula", "ionization_mechanism", "mz"}
    if peaks is None or not cols <= set(peaks.columns):
        return []
    iso_col = "target_isotope_formula" in peaks.columns
    ppms: list[tuple[float, float]] = []
    for r in peaks.dropna(subset=["target_compound_formula", "mz",
                                  "ionization_mechanism"]).itertuples():
        if iso_col and "[" in str(getattr(r, "target_isotope_formula", "") or ""):
            continue                                 # heavy-isotope row, skip
        add = MECH_TO_ADDUCT.get(_mechanism_key(r.ionization_mechanism))
        if not add or add not in C.ADDUCT_SHIFTS or add in PROFILE_ONLY_ADDUCTS:
            continue
        try:
            theo = C.ion_mz(str(r.target_compound_formula), add)
        except Exception:
            continue
        p = (float(r.mz) - theo) / theo * 1e6
        if abs(p) <= max_abs_ppm:
            ppms.append((p, float(r.mz)))
    return ppms


def estimate_offset(peaks: pd.DataFrame, *, min_n: int = 8) -> float | None:
    """Rough median ppm mass-offset from the sample's OWN server matches (base
    ions only). The pass-1 self-calibration is the authoritative fit, but it runs
    AFTER pass 0 / pass 1 -- so a source with a large systematic offset (the
    instrument sits at e.g. -1.9 ppm) is blind to it in pass 0's |ppm|<=2 known-
    species gate, which then drops real contaminants whose on-trend mass is just
    past 2 ppm and lets pass 1 grab the peak with an off-trend mass-coincidence.
    This seeds those pre-calibration gates. None when too few matches to trust."""
    ppms = sorted(sample_mass_errors(peaks))
    if len(ppms) < min_n:
        return None
    n = len(ppms)
    return (ppms[n // 2] if n % 2 else (ppms[n // 2 - 1] + ppms[n // 2]) / 2)


def instrument_type_for(sample: dict | None) -> str | None:
    """The sample's instrument class, 'orbi' or 'tof'.

    The record's own field first - the class the reader wrote when it converted
    the file - then the instrument name and the file name, which is the order
    Mascope itself resolves it in. None when nothing says, and the caller then
    takes the more forgiving of the two class widths.
    """
    from peaky.io.publish import instrument_type_from_filename, resolve_instrument_type

    record = sample or {}
    declared = str(record.get("instrument_type") or "").strip().lower()
    if declared in ("orbi", "tof"):
        return declared
    if record.get("instrument"):
        kind = resolve_instrument_type(str(record["instrument"]))
        if kind:
            return kind
    if record.get("filename"):
        return instrument_type_from_filename(str(record["filename"]))
    return None


def scoring_for_sample(client, sample_id: str, peaks: pd.DataFrame | None = None,
                       *, refresh: bool = False):
    """What this sample's candidates are scored at: a `PatternScoring`.

    Three statements about the sample, each read the way Mascope's own engine
    reads it (`engine.pattern_scoring_for`), so that a reference run and an
    in-app run judge the same spectrum by the same measurement:

      * the width - the sample's own anchors fitted by the library's
        `fit_mass_accuracy`, widened for prediction and centroiding, falling
        back to the instrument class where too few anchors matched to measure
        anything. This is what a TOF needed: at the Orbitrap-shaped default a
        TOF's every candidate is several sigma out and scores near zero.
      * the offset - the same anchors' median, subtracted before a mass error is
        scored, so an instrument sitting at -1.5 ppm does not charge it to every
        candidate. Below MIN_OFFSET_ANCHORS: zero on peaks the batch's axis
        correction moved (`mu_source` "axis"), else the sample's own self-centre
        when its run measured one (`set_self_centre`, "self"), else an assumed
        zero. Under a sub-ppm batch axis model's edge carry (`axis_edge_carry`) a
        line outside the model's scope within its reach is scored at this offset
        plus the model's correction at the nearer end (`_score_candidates_local`);
        the offset itself, and every line in scope, are unchanged.
      * the window a predicted line may be matched in, the instrument class's.

    Cached per sample: the passes score many batches against one sample, and the
    fit is a property of the sample rather than of the batch.

    The pre-calibration pass gates keep their own, more conservative rule
    (`estimate_offset`, eight matches before it states an offset at all). They
    decide which candidates are considered rather than how a considered one
    scores, and widening that is a change to the search.

    An offline sample has no record and usually no anchors: registered with a
    `scoring` (`register_offline_sample`) it is judged at that -- a measured
    sample's snapshot or `PatternScoring` as it is (`sigma_source` /
    `mu_source` "inherited"), an instrument class as that class's width.
    """
    from mascope_tools.composition import (
        PatternScoring,
        fit_mass_accuracy,
        resolve_fallback_sigma_ppm,
        resolve_match_tolerance_ppm,
        scoring_sigma_ppm,
    )

    if not refresh and sample_id in _SCORING_CACHE:
        return _SCORING_CACHE[sample_id][0]
    given = _OFFLINE_SCORING.get(sample_id) if sample_id in _OFFLINE else None
    if given is not None and not isinstance(given, str):
        raw = fetch_peaks(client, sample_id) if peaks is None else peaks
        scoring, snapshot = _inherited_scoring(given, raw, sample_id)
        _SCORING_CACHE[sample_id] = (scoring, snapshot)
        if isinstance(given, dict) and given.get("trend"):
            # the measured sample was scored at its mass trend: so is its stand-in
            _SCORING_TREND[sample_id] = _trend_from_record(given["trend"])
            _SCORING_TREND_INHERITED.add(sample_id)
        if isinstance(given, dict):
            # the stand-in's isotope lines are read as the measured sample's were: by area / against its
            # response where its snapshot records that, else by height (a run that read them so, or one
            # recorded before the record existed)
            iso = given.get("iso_scoring")
            _ISO_SCORING[sample_id] = dict(iso) if isinstance(iso, dict) else {"col": "height", "resp": None}
            _ISO_SCORING_INHERITED.add(sample_id)
        return scoring
    try:
        record = client.samples.get(sample_id)
    except Exception as e:
        from peaky.io import netwait as _netwait
        if _netwait.propagates(e):
            raise       # a dropped connection in a file the batch re-runs (io.netwait): not "no record"
        record = None
    # an offline sample registered with an instrument class is judged at it
    kind = (given if isinstance(given, str)
            else instrument_type_for(record if isinstance(record, dict) else None))
    window = resolve_match_tolerance_ppm(kind)
    raw = fetch_peaks(client, sample_id) if peaks is None else peaks
    # An anchor outside the matching window is not a match at this instrument,
    # so it is not evidence about its accuracy either. Under the batch axis
    # model's edge carry an anchor just outside the model's scope is read on the
    # carried scale: the lines there are scored at this centre PLUS the carry.
    carry = axis_edge_carry(sample_id)
    anchors = sample_mass_errors(raw, max_abs_ppm=window, carry=carry)
    n_carried = 0
    if carry and anchors:          # the record: how many anchors the carry reached
        n_carried = int(np.count_nonzero(np.asarray(anchors) != np.asarray(
            sample_mass_errors(raw, max_abs_ppm=window))))
    mu, sigma = fit_mass_accuracy(anchors)
    if sigma is None and len(anchors) >= MIN_OFFSET_ANCHORS:
        # The fit reports no width and, with it, no offset. The width is
        # genuinely unmeasurable here; the offset is not.
        mu = float(np.median(anchors))
    # Below MIN_OFFSET_ANCHORS the offset is not the anchors'. Two measurements can
    # still stand for it: the batch's axis correction reached the sample (its peaks
    # are moved onto the model's axis, so zero is right where the model reaches:
    # "axis"), or the sample's own run measured its centre on a backbone chosen
    # without the mass term (assignment/selfcentre.py: "self").
    mu_source = "fitted" if len(anchors) >= MIN_OFFSET_ANCHORS else "assumed_zero"
    axis_fit = _AXIS.get(str(sample_id))
    own = _SELF_CENTRE.get(str(sample_id))
    if mu_source == "assumed_zero" and axis_fit is not None:
        mu_source = "axis"
    elif mu_source == "assumed_zero" and own is not None:
        mu, mu_source = float(own["mu_ppm"]), "self"
    if mu is None:
        # The library answers None for an offset it did not measure, and a
        # sample can have too few anchors even for the rule above - a TOF file
        # whose matches were just cleared has none at all. Scoring at zero is
        # the only honest reading of "no offset measured", and the snapshot
        # says `assumed_zero` so nothing downstream reads it as a measurement
        # (`axis` when the batch's axis correction moved the sample's peaks).
        mu = 0.0
    scoring = PatternScoring(
        sigma_ppm=scoring_sigma_ppm(sigma, resolve_fallback_sigma_ppm(kind)),
        mu_ppm=mu,
        mz_tolerance_ppm=window,
    )
    snapshot = {
        "score_version": SCORE_VERSION,
        "sigma_ppm": round(float(scoring.sigma_ppm), 4),
        "mu_ppm": round(float(scoring.mu_ppm), 4),
        # "fitted" means this sample measured its own width; "instrument_class"
        # means too few known ions matched to fit one and the class stood in.
        "sigma_source": "fitted" if sigma is not None else "instrument_class",
        # The offset stands on its own: a sample can measure one and not a width.
        # "fitted" (its own anchors), "axis" (none, but the batch's axis correction
        # moved its peaks), "self" (none, its own backbone's centre), else
        # "assumed_zero".
        "mu_source": mu_source,
        # an "axis" sample is scored at zero only where the model reached: the share
        # of its peaks inside the model's scope (the rest stay on the raw axis)
        **({"axis_scope_share": _scope_share(axis_fit, raw)} if mu_source == "axis" else {}),
        **({"self_centre": {k: v for k, v in own.items() if k != "mu_ppm"}}
           if mu_source == "self" else {}),
        # the batch axis model's edge carry (a sub-ppm model): a line outside its scope
        # within `reach_da` of its first / last lock is scored at this centre plus the
        # model's correction there; `share` the share of the file's peaks it reaches,
        # `anchors` how many of the anchors were read on the carried scale
        **({"axis_edge_carry": {**carry, "share": _carry_share(carry, raw), "anchors": n_carried}}
           if carry else {}),
        "fitted_anchors": len(anchors),
        "mz_tolerance_ppm": float(scoring.mz_tolerance_ppm),
        "abundance_floor": float(scoring.abundance_floor),
        "instrument_type": kind,
        # Whether any peak of this sample actually carries an estimate, not
        # whether the column is there: the endpoint sends the column with nulls
        # for a file that stores none, and the two are the difference between a
        # score that charges an absent line by the noise and one that charges it
        # by abundance alone.
        "has_signal_to_noise": bool(
            pd.to_numeric(raw["signal_to_noise"], errors="coerce").notna().any()
        )
        if "signal_to_noise" in getattr(raw, "columns", [])
        else False,
        **_snr_policy_keys(sample_id, raw),
    }
    _SCORING_CACHE[sample_id] = (scoring, snapshot)
    return scoring


# re-exported for callers that read a snapshot's `snr_source`
from peaky.io.local_scoring import (  # noqa: E402
    SNR_SOURCE_NONE, SNR_SOURCE_POISSON, SNR_SOURCE_SERVER,
)


def _inherited_batch_verdict(given) -> dict | None:
    """The batch S/N verdict a stand-in inherits with its measured sample's `pattern_scoring` snapshot
    `given`: the one that sample was judged by when its own table could not judge its column
    (`snr_decided_by` 'batch'), else None. A decoy arm is the measured table moved off its lines, so
    whether its column is a S/N is the measured sample's verdict."""
    from peaky.io import local_scoring

    if not isinstance(given, dict) or given.get("snr_decided_by") != local_scoring.SNR_DECIDED_BATCH:
        return None
    return local_scoring._usable_batch_verdict({"source": given.get("snr_source"),
                                                "spearman": given.get("snr_spearman"), "n_samples": None})


def _snr_policy_keys(sample_id, raw, inherited=None) -> dict:
    """The snapshot's record of WHAT signal-to-noise the sample's lines are
    judged at (C46): `snr_source` ("server" -- the table's own column; "none"
    -- no column, the score's no-SNR mode; "poisson_fallback" -- the column
    does not track height and the counting-statistics SNR h/sqrt(h+edge^2)
    stands in), `snr_spearman` (the Spearman of the column against height that
    decided: the median within 25 Th m/z bands, or the file-wide one when too
    few bands qualify -- local_scoring.assess_snr), `snr_decided_by` ('band' |
    'batch' | 'too_few_bands' | 'too_few_peaks' | 'none'), `snr_spearman_file` /
    `snr_spearman_band` (both readings), `snr_n` (peaks judged) and `snr_edge`
    (the detection edge the fallback uses). A sample whose table cannot judge
    its column reads the batch's verdict registered for it
    (`set_batch_snr_verdict`), as the selection's brightness does; a stand-in
    (`inherited` = its measured sample's snapshot, `_inherited_scoring`) with no
    verdict registered under its own id reads the one its measured sample was
    judged by (`_inherited_batch_verdict`), so a decoy arm and its real arm agree.
    `peaks_for_scoring` reads them back."""
    from loguru import logger

    from peaky.io import local_scoring

    bv = batch_snr_verdict(sample_id)
    if bv is None:
        bv = _inherited_batch_verdict(inherited)
    a = local_scoring.assess_snr(raw, batch_verdict=bv)
    if a["source"] == SNR_SOURCE_POISSON:
        logger.info("sample {}: the peak table's signal_to_noise does not track height "
                    "(Spearman {} by {} over {} peaks) -- lines judged at the counting-statistics "
                    "SNR h/sqrt(h + edge^2), edge {}",
                    sample_id or "<offline>", a["spearman"], a["decided_by"], a["n"],
                    None if a["edge"] is None else round(a["edge"], 4))
    return {"snr_source": a["source"], "snr_spearman": a["spearman"],
            "snr_decided_by": a["decided_by"], "snr_spearman_file": a["spearman_file"],
            "snr_spearman_band": a["spearman_band"],
            "snr_n": a["n"], "snr_edge": a["edge"]}


def peaks_for_scoring(sample_id: str, raw: pd.DataFrame) -> pd.DataFrame:
    """`raw` as the local scorer should read it: its own table, or a copy
    whose `signal_to_noise` is the counting-statistics SNR where the sample's
    snapshot says the column is not one (`snr_source` "poisson_fallback").
    Before `scoring_for_sample` has judged the sample, the table as it is."""
    from peaky.io import local_scoring

    snap = _SCORING_CACHE.get(sample_id, (None, None))[1] or {}
    if snap.get("snr_source") != SNR_SOURCE_POISSON:
        return raw
    return local_scoring.with_poisson_snr(raw, snap.get("snr_edge"))


def _has_snr(raw) -> bool:
    return (bool(pd.to_numeric(raw["signal_to_noise"], errors="coerce").notna().any())
            if "signal_to_noise" in getattr(raw, "columns", []) else False)


def _inherited_scoring(given, raw, sample_id=None):
    """(PatternScoring, snapshot) for an offline sample judged at another
    sample's measurement: `given` is that sample's `pattern_scoring` snapshot
    or a `PatternScoring`. The snapshot keeps the measurement's numbers and
    says it was inherited (`sigma_source` / `mu_source`, the originals under
    `inherited`); whether peaks carry a signal-to-noise is this table's own,
    judged as the measured sample's was where that table could not judge its
    column (the batch verdict: one registered under the stand-in's
    `sample_id`, else the snapshot's; `_snr_policy_keys`)."""
    from mascope_tools.composition import PatternScoring

    if isinstance(given, PatternScoring):
        scoring, src = given, {"sigma_source": None, "mu_source": None}
        if scoring.sigma_ppm is None or scoring.mu_ppm is None:
            # an unset width is the library's own default, as score_pattern_v2 reads it; an
            # unset offset is none measured, zero
            from mascope_tools.composition.heuristic_filter import FALLBACK_SIGMA_PPM
            scoring = PatternScoring(
                sigma_ppm=FALLBACK_SIGMA_PPM if scoring.sigma_ppm is None else scoring.sigma_ppm,
                mu_ppm=0.0 if scoring.mu_ppm is None else scoring.mu_ppm,
                mz_tolerance_ppm=scoring.mz_tolerance_ppm, abundance_floor=scoring.abundance_floor)
    else:
        src = dict(given)
        kw = {"sigma_ppm": float(src["sigma_ppm"]), "mu_ppm": float(src["mu_ppm"]),
              "mz_tolerance_ppm": float(src["mz_tolerance_ppm"])}
        if src.get("abundance_floor") is not None:
            kw["abundance_floor"] = float(src["abundance_floor"])
        scoring = PatternScoring(**kw)
    snapshot = {
        "score_version": SCORE_VERSION,
        "sigma_ppm": round(float(scoring.sigma_ppm), 4),
        "mu_ppm": round(float(scoring.mu_ppm), 4),
        "sigma_source": "inherited",
        "mu_source": "inherited",
        **({"trend": dict(src["trend"])} if src.get("trend") else {}),
        # the measured sample's edge carry: the stand-in's lines are scored under it too
        # (axis_edge_carry reads it back from the registered snapshot)
        **({"axis_edge_carry": dict(src["axis_edge_carry"])} if src.get("axis_edge_carry") else {}),
        "inherited": {"sigma_source": src.get("sigma_source"), "mu_source": src.get("mu_source"),
                      "fitted_anchors": src.get("fitted_anchors"),
                      "has_signal_to_noise": src.get("has_signal_to_noise"),
                      "snr_source": src.get("snr_source")},
        "fitted_anchors": 0,
        "mz_tolerance_ppm": float(scoring.mz_tolerance_ppm),
        "abundance_floor": float(scoring.abundance_floor),
        "instrument_type": src.get("instrument_type"),
        "has_signal_to_noise": _has_snr(raw),
        **_snr_policy_keys(sample_id, raw, inherited=given if isinstance(given, dict) else None),
    }
    return scoring, snapshot


def scoring_snapshot(client, sample_id: str, peaks: pd.DataFrame | None = None) -> dict:
    """What a run records about the width it judged a mass error against.

    The same keys the in-app engine stamps on its own run config, so a reader
    holding both runs of one sample can see whether they were judged alike -
    which is the first question about any disagreement between them.
    """
    scoring_for_sample(client, sample_id, peaks)
    snap = dict(_SCORING_CACHE[sample_id][1])
    # the isotope-line scoring in force (set_iso_scoring, or a stand-in's inherited one): its one record
    iso = _ISO_SCORING.get(sample_id)
    if iso:
        snap["iso_scoring"] = dict(iso)
    else:
        snap.pop("iso_scoring", None)
    return snap


def describe_scoring(scoring, *, instrument_type: str | None = None) -> str:
    """One line naming what a sample was judged at, for the run log."""
    return (f"sigma={scoring.sigma_ppm:.2f} ppm mu={scoring.mu_ppm:+.2f} ppm "
            f"window={scoring.mz_tolerance_ppm:.0f} ppm"
            + (f" instrument={instrument_type}" if instrument_type else ""))


# ---------------------------------------------------------------------------
# Candidate enumeration (cheminfo)
# ---------------------------------------------------------------------------
def query_candidates(client, mz: float, mechanism_ids: list[str], *,
                     formula_ranges: str, ppm: float = 5.0,
                     limit: int = 25) -> list[str]:
    """Return candidate NEUTRAL formulas for one m/z (deduped).

    cheminfo is a flaky endpoint (timeouts / 500s). A failure here must NOT kill
    the run: the local grid covers the same CHO/CHON formula space, so degrade
    to [] on any error and let the grid carry that m/z."""
    try:
        res = client.cheminfo.query_by_mz(
            mz=mz, ionization_mechanism_ids=_server_mech_ids(mechanism_ids),
            formula_ranges=formula_ranges, mz_tolerance=float(ppm), limit=limit) or []
    except Exception:
        return []
    out = []
    seen = set()
    for r in res:
        f = r.get("target_compound_formula")
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def query_candidates_bulk(client, mzs: list[float], mechanism_ids: list[str], *,
                          formula_ranges: str, ppm: float = 5.0, limit: int = 25,
                          workers: int = 12) -> dict[float, list[str]]:
    """Parallel cheminfo enumeration over many m/z."""
    def _one(mz):
        return mz, query_candidates(client, mz, mechanism_ids,
                                    formula_ranges=formula_ranges, ppm=ppm, limit=limit)
    out: dict[float, list[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for mz, cands in ex.map(_one, mzs):
            out[mz] = cands
    return out


# ---------------------------------------------------------------------------
# Scoring oracle (match_compounds) + PURE parser
# ---------------------------------------------------------------------------
def parse_isotope_label(isotope_formula: str) -> tuple[str, bool]:
    """('[13C]C3H5O2-') -> ('13C', False). Base (no heavy isotope) -> ('M0', True)."""
    toks = _ISO_TOKEN.findall(isotope_formula or "")
    if not toks:
        return "M0", True
    parts = []
    for sym, n in toks:
        parts.append(sym + (n if n and int(n) > 1 else ""))
    return "+".join(parts), False


def flatten_match_tree(tree: list[dict]) -> pd.DataFrame:
    """PURE: flatten match_compounds output into one row per
    (compound, ion, isotopologue). No network. Columns:

      compound_formula, compound_score, compound_category,
      ion_formula, ion_score, ion_category, mechanism_id,
      isotope_formula, iso_label, is_base, theo_mz, rel_abundance,
      iso_score, iso_category, sample_peak_id, sample_peak_mz,
      sample_peak_intensity, ppm_error, abundance_error
    """
    rows: list[dict] = []
    for comp in tree or []:
        cf = comp.get("target_compound_formula")
        cs = comp.get("match_score")
        cc = comp.get("match_category")
        for ion in comp.get("children", []) or []:
            ifl = ion.get("target_ion_formula")
            isc = ion.get("match_score")
            icat = ion.get("match_category")
            mech = ion.get("ionization_mechanism_id")
            ion_rows: list[dict] = []
            for iso in ion.get("children", []) or []:
                iso_f = iso.get("target_isotope_formula")
                label, is_base = parse_isotope_label(iso_f)
                theo = iso.get("mz")
                spk_mz = iso.get("sample_peak_mz")
                spk_int = iso.get("sample_peak_intensity") or 0.0
                spid = iso.get("sample_peak_id") or None
                # ppm is only meaningful for a GENUINELY matched isotope (a real
                # attributed peak). Unmatched/forced nodes carry sample_peak_mz ==
                # theoretical mz and zero intensity -> leave ppm undefined.
                matched = bool(spid) and float(spk_int) > 0 and spk_mz and float(spk_mz) > 0
                if matched and theo:
                    ppm = (float(spk_mz) - float(theo)) / float(theo) * 1e6
                else:
                    ppm = None
                ion_rows.append({
                    "compound_formula": cf, "compound_score": cs, "compound_category": cc,
                    "ion_formula": ifl, "ion_score": isc, "ion_category": icat,
                    "mechanism_id": mech,
                    "isotope_formula": iso_f, "iso_label": label, "is_base": is_base,
                    "theo_mz": theo, "rel_abundance": iso.get("relative_abundance"),
                    "iso_score": iso.get("match_score"), "iso_category": iso.get("match_category"),
                    "sample_peak_id": spid, "sample_peak_mz": spk_mz,
                    "sample_peak_intensity": iso.get("sample_peak_intensity"),
                    "ppm_error": ppm, "abundance_error": iso.get("match_abundance_error"),
                })
            # ISOTOPICALLY-LABELLED REAGENT (^N = ¹⁵N nitrate): the server models the
            # reagent N as natural-abundance, so it tags the all-light form as the M0
            # base (a PHANTOM at the ¹⁴N mass with NO signal) and the single-¹⁵N line
            # -- the ACTUAL monoisotopic ion, since the reagent is 100% ¹⁵N -- as a
            # '15N' isotopologue (is_base=False). Re-anchor the base onto that line so
            # the assignment passes (which commit only is_base peaks) see the real peak.
            if "^N" in str(ifl or ""):
                _reanchor_labelled_reagent(ion_rows, delta=0.997035, label="15N")
            rows.extend(ion_rows)
    return pd.DataFrame(rows)


def _reanchor_labelled_reagent(ion_rows: list[dict], *, delta: float, label: str) -> None:
    """Move is_base from the (phantom, signal-less) all-light M0 onto the single
    heavy-reagent-isotope line for a 100%-labelled reagent. In place. No-op unless
    the all-light base exists and a matching heavy line sits delta higher."""
    base = next((r for r in ion_rows if r.get("is_base")), None)
    if base is None or base.get("theo_mz") in (None, 0):
        return
    target = float(base["theo_mz"]) + delta
    cand = [r for r in ion_rows
            if r.get("iso_label") == label and r.get("theo_mz")]
    if not cand:
        return
    new_base = min(cand, key=lambda r: abs(float(r["theo_mz"]) - target))
    if abs(float(new_base["theo_mz"]) - target) > 0.01:
        return
    base["is_base"] = False
    new_base["is_base"] = True
    new_base["iso_label"] = "M0"


# concurrent match_compounds batches per process (I/O-bound; server-safe). Read
# from the env so the batch process pool can DIVIDE it across worker processes
# (N_procs * PEAKY_MATCH_WORKERS stays a bounded total load on the flaky server).
MATCH_WORKERS = max(1, int(os.environ.get("PEAKY_MATCH_WORKERS", "5")))


def _polarity_sign(pol) -> str | None:
    """Server polarity field -> '+' / '-' (tolerates '+'/'-', 'pos'/'neg', ±1)."""
    s = str(pol).strip().lower()
    if s in ("+", "pos", "positive", "1", "+1"):
        return "+"
    if s in ("-", "neg", "negative", "-1"):
        return "-"
    return None


def _mechanism_names(client, mechanism_ids: list[str] | None) -> list[str]:
    """Reverse-map resolved ionization-mechanism ids -> the mechanism strings
    the local scorer is handed: the standard adduct notation, whichever
    notation the server stores.

    A server before Mascope 1.10 stores the legacy spelling, whose trailing
    sign is the added or removed species' charge rather than the ion's: '-H+'
    (a proton removed) is the anion '[M-H]-', and '-H-' (a hydride removed) the
    cation '[M-H]+'. The library reads that spelling by its grammar since the
    release this branch pins, so the rewrite this function used to do - flip
    the trailing sign to the row's polarity - would now turn a deprotonation
    into a hydride abstraction; the row is converted with `standard_notation`
    instead, which is exact on every spelling the fleet stores. A row whose
    polarity column contradicts its spelling is read by the spelling, as the
    server reads it, and logged; a row that reads as neither notation is
    skipped, since the scorer could not parse it either."""
    if not mechanism_ids:
        return []
    # abstraction channels arrive already spelled for the local scorer (they have
    # no deployment id to reverse-map); they are the whole point of the tag.
    out_local = _local_mech_names(mechanism_ids)
    mechanism_ids = [m for m in mechanism_ids
                     if not str(m).startswith(LOCAL_MECH_PREFIX)]
    if not mechanism_ids:
        return out_local
    from loguru import logger
    from mascope_tools.composition import parse_mechanism
    from mascope_tools.composition.mechanism_notation import MechanismNotationError

    if client is None:
        # offline: the ids ARE the names, converted like a server row's (no
        # polarity column to cross-check): '-H+' is the anion '[M-H]-' under the
        # library's grammar, so the old sign flip to '-H-' would be a hydride loss
        out = []
        for m in mechanism_ids:
            try:
                std = parse_mechanism(str(m)).standard
            except MechanismNotationError as e:
                logger.warning("offline ionization mechanism {!r} is not scored "
                               "locally: {}", m, e)
                continue
            if std not in out:
                out.append(std)
        return out + [m for m in out_local if m not in out]
    table = client.ionization.list()
    id2 = {
        r.ionization_mechanism_id: (
            r.ionization_mechanism,
            r.ionization_mechanism_polarity,
        )
        for r in table.itertuples()
    }
    out = []
    for m in mechanism_ids:
        if m not in id2:
            continue
        name, pol = id2[m]
        try:
            parts = parse_mechanism(str(name))
        except MechanismNotationError as e:
            logger.warning("ionization mechanism {!r} (id {}) is not scored "
                           "locally: {}", name, m, e)
            continue
        sign = _polarity_sign(pol)
        if sign and sign != parts.polarity:
            logger.warning("ionization mechanism {!r} (id {}) is stored with "
                           "polarity {!r} but reads as {}; scored as it reads",
                           name, m, pol, parts.standard)
        out.append(parts.standard)
    return out + [m for m in out_local if m not in out]


def _local_scoring_enabled() -> bool:
    """Local scoring is the default; PEAKY_LOCAL_SCORING=0/false/no/off opts back
    to the network match_compounds path (the escape hatch)."""
    v = os.environ.get("PEAKY_LOCAL_SCORING")
    if v is None:
        return True
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def _score_candidates_local(client, sample_id, formulas, mechanism_ids):
    """Local, in-process scoring (no match_compounds round-trip) producing the same
    flat per-isotopologue schema as the backend path. Peaks from the cached
    fetch_peaks; channels from the reverse-mapped mechanism names; the sample's
    own fitted width, offset and class window from `scoring_for_sample`; a line
    outside a sub-ppm batch axis model's scope within its reach judged at that
    centre plus the model's edge (`axis_edge_carry`)."""
    from peaky.assignment.masscal import edge_carry_at
    from peaky.io import local_scoring

    raw = fetch_peaks(client, sample_id)          # cached; mz/height/peak_id/snr
    mechs = _mechanism_names(client, mechanism_ids)
    # The window is the instrument class's, so PEAKY_MATCH_PPM is gone: an
    # operator setting 15 for a TOF was saying what the class already knows,
    # and nothing said it for the width the mass is then scored against.
    scoring = scoring_for_sample(client, sample_id, raw)
    iso = iso_scoring(sample_id) or {}
    carry = axis_edge_carry(sample_id)
    out = local_scoring.score_candidates_local(
        peaks_for_scoring(sample_id, raw), formulas, mechanisms=mechs,
        scoring=scoring,
        centre=scoring_trend(sample_id),
        centre_offset=(lambda m, _rec=carry: edge_carry_at(_rec, m)) if carry else None,
        intensity_col=iso.get("col") or "height",
        iso_response=iso.get("resp"),
        tof_lines=iso.get("tof"),
        tof_error=_tof_error_for_scoring(sample_id),
        iso_merge=iso_merge_of(sample_id),
        iso_absence_pdet=iso_absence_pdet_of(sample_id),
        iso_absence_reagent_line=iso_absence_reagent_line_of(sample_id),
    )
    # the lines the two optional readings touched, counted per sample over the run (no-op when both are off)
    _note_iso_absence_counts(sample_id, out)
    out.attrs["match_batches"] = 0
    out.attrs["match_batch_failures"] = []
    out.attrs["match_formulas"] = len(formulas)
    return out


def score_candidates(client, sample_id: str, formulas: list[str], *,
                     match_params: dict | None = None,
                     mechanism_ids: list[str] | None = None,
                     batch: int = MATCH_BATCH,
                     workers: int = MATCH_WORKERS,
                     allow_partial: bool = False) -> pd.DataFrame:
    """Score candidate NEUTRAL formulas against the sample. Returns the flat
    per-isotopologue table (see flatten_match_tree). Batches are scored
    CONCURRENTLY -- match_compounds is network-bound, so the wall-clock for a
    many-batch pass (e.g. a wide heteroatom family) scales with the worker
    count, not the batch count.

    By default, any failed batch raises. A partial candidate universe is worse
    than a failed pass: it can make the ledger look clean while alternatives
    were never scored. Set allow_partial=True only for exploratory tooling; the
    returned frame then carries failure details in ``frame.attrs``.
    """
    formulas = sorted({f for f in formulas if f})
    if not formulas:
        return pd.DataFrame()
    # Local in-process scoring (mascope_tools) is now the DEFAULT: same scoring
    # maths run locally, ~2x faster, no 30k-row match trees, no timeout/OOM. The
    # network match_compounds path below stays as an escape hatch -- disable local
    # with PEAKY_LOCAL_SCORING=0 (or false/no/off). Validated full-pipeline on
    # Bromide (0.932 agreement) + Uronium; see docs/MASCOPE_TOOLS_INTEGRATION.md.
    if _local_scoring_enabled():
        return _score_candidates_local(client, sample_id, formulas, mechanism_ids)
    if _local_mech_names(mechanism_ids):
        # The escape hatch cannot reach the abstraction channels: they exist
        # only as local-scorer mechanism names (LOCAL_ONLY_ADDUCT_MECH). Say so
        # rather than silently dropping a profile's channel -- that silence is
        # what hid the hydride gap through eleven EasyIC batches.
        from loguru import logger
        logger.warning(
            "PEAKY_LOCAL_SCORING is off: the abstraction channels {} have no "
            "server mechanism and will NOT be scored this run",
            ", ".join(sorted(_local_mech_names(mechanism_ids))),
        )
    mechanism_ids = _server_mech_ids(mechanism_ids)
    mp = dict(DEFAULT_MATCH_PARAMS)
    if match_params:
        mp.update(match_params)
    mp["mz_tolerance"] = int(round(mp.get("mz_tolerance", 5)))  # server needs int ppm
    chunks = [formulas[i:i + batch] for i in range(0, len(formulas), batch)]

    def _score(chunk):
        try:
            tree = client.matching.match_compounds(
                sample_id=sample_id, formulas=chunk, match_params=mp,
                ionization_mechanism_ids=mechanism_ids)
        except Exception as e:
            return pd.DataFrame(), {
                "n_formulas": len(chunk),
                "first_formula": chunk[0] if chunk else None,
                "last_formula": chunk[-1] if chunk else None,
                "error_type": type(e).__name__,
                "error": str(e),
            }
        return flatten_match_tree(tree or []), None

    if len(chunks) == 1:
        results = [_score(chunks[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            results = list(ex.map(_score, chunks))
    frames = [r[0] for r in results]
    failures = [r[1] for r in results if r[1] is not None]
    if failures and not allow_partial:
        first = failures[0]
        raise RuntimeError(
            "match_compounds failed for "
            f"{len(failures)}/{len(chunks)} batches "
            f"({sum(f['n_formulas'] for f in failures)} formulas); "
            f"first failed chunk {first['first_formula']}..{first['last_formula']}: "
            f"{first['error_type']}: {first['error']}"
        )
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.attrs["match_batches"] = len(chunks)
    out.attrs["match_batch_failures"] = failures
    out.attrs["match_formulas"] = len(formulas)
    return out
