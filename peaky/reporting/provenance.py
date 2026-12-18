"""Run provenance + reproducibility index.

Every batch run writes a self-describing ``run_manifest.json`` into its run dir
(code identity + input-data hash + resolved config + output hash + counts) and
appends a compact one-line summary to a cross-run registry (``index.jsonl`` at
the out-dir root). Together these make a run REPRODUCIBLE (re-run the recorded
commit on data with the recorded ts_sha1 -> determinism tests guarantee the same
merged_ledger_sha1) and DISCOVERABLE (grep/df the registry to find or diff runs).

Pure-ish: only touches the filesystem and an optional `git` subprocess. No
network. Safe to call on a plain pip install (git_info degrades to {}).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, is_dataclass

__version__ = "0.1.8"  # 0.1.8: input.profile_channels: the profile-only channels the run's profile opened (no key otherwise); 0.1.7: the forced same-reagent lend: input.tier_calibration / config.tier_calibration force_flag
#                        0.1.6: a replay's folder is finished only once its manifest and registry row are written
#                        (replay.confirm_finished); a failure after finish_run marks it (replay.fail_run);
#                        0.1.5: under a replay a failure to record the run is raised (its outcome is written here);
#                        0.1.4: a replayed / recorded run's manifest and registry row carry `replay` (io/replay.py finish_run);
#                        0.1.3: input.tier_calibration: the calibration json a run read (path, sha256)


def _rel_or_abs(path: str | None, base: str) -> str | None:
    """A run-dir-relative path when `path` lives inside the run dir (e.g. a copied
    ``data/<tag>_ts.parquet``), else the absolute path (e.g. an external input TS
    referenced, not copied — see pipeline reference-not-copy). Either way ts_sha1
    pins the content, so the run stays reproducible regardless of where the TS sits."""
    if not path:
        return None
    p, b = os.path.abspath(os.path.expanduser(path)), os.path.abspath(base)
    return os.path.relpath(p, b) if p == b or p.startswith(b + os.sep) else p


def sha1_file(path: str, *, _buf: int = 1 << 20) -> str | None:
    """Streaming sha1 of a file (None if it does not exist)."""
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo_path: str) -> dict:
    """Best-effort git identity (commit / dirty / branch). Returns {} when the
    package is not a git checkout (e.g. a plain `pip install`) or git is absent."""
    def _git(*args: str) -> str:
        return subprocess.run(["git", "-C", repo_path, *args],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    try:
        commit = _git("rev-parse", "HEAD")
        if not commit:
            return {}
        return {"commit": commit,
                "dirty": bool(_git("status", "--porcelain")),
                "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or None}
    except Exception:
        return {}


def dep_versions(names=("mascope-sdk", "mascope-tools", "pandas", "numpy")) -> dict:
    """Versions of the dependencies a run's result depends on.

    `mascope-tools` is in the list because it IS the scorer: the fit score, the
    isotope prediction and the class widths a candidate is judged at all come
    from it, so a run's numbers are not reproducible without naming its version.
    """
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out


def build_manifest(*, run_dir: str, batch_name: str, dataset: str | None,
                   sample_ids, reagent: str, cfg, ts_path: str | None = None,
                   counts: dict | None = None, created_utc: str | None = None,
                   extra: dict | None = None, batch_id: str | None = None,
                   lists=None, axis_fingerprints: dict | None = None,
                   profile_channels=None) -> dict:
    """Assemble the reproducibility manifest for a finished run. Hashes the run's
    ts parquet (input) and merged_ledger.csv (output) so the run is pinned to its
    exact data + result alongside the exact code that produced it. `batch_name`
    is the batch's DISPLAY name; `batch_id` its server id when the run had one
    (None for a pool label), so a renamed batch stays traceable. `lists` is the
    run's reference-list record (`reflists.lists_record`: id, version, sha256,
    roles, pinned, how activated per active list) -- the list content the run
    read, pinned beside the code and the data.
    `axis_fingerprints` ({sample item id: {sha1, status, mode_id}}: the served
    Orbitrap axis-fingerprint documents the run read, batch.axisframe) is an
    input like the series and is recorded as `input.axis_fingerprints` only when
    given -- a run that read none carries no key, so its manifest is unchanged.
    `profile_channels` (the profile-only channels, io_mascope.PROFILE_ONLY_ADDUCTS,
    the run's profile opened as analyte channels) is recorded as
    `input.profile_channels` only when non-empty: `peaky publish` reads it to
    resolve their mechanism, whatever the profile's name (composed, or loaded
    from --reagent-config)."""
    import peaky                                # the real package version (peaky.__version__)
    from peaky.assignment import assign as A   # per-module versions + hashes (incl. assign's own)
    from peaky.assignment.passes import PassConfig
    from peaky.assignment.passes.config import AUTO_HEIGHT_CUTOFF_X_EDGE

    pkg_dir = os.path.dirname(__file__)
    cfg_d = asdict(cfg) if is_dataclass(cfg) else dict(cfg or {})
    # per-sample fields assign.run stamps at runtime (run-derived, not user knobs)
    # are declared on the config itself so the fingerprint can't drift from it
    for k in getattr(cfg, "RUNTIME_FIELDS", PassConfig.RUNTIME_FIELDS):
        cfg_d.pop(k, None)
    # `height_cutoff_x_edge` is None when UNSET, which resolves to the package
    # POLICY ('auto': derived per batch). Fingerprint the policy token, not the
    # absence and not the derived number -- the number is run-DERIVED (it comes
    # out of the batch's peaks, like the persistence threshold) and lives in the
    # `counts` block; hashing it would make two identical configurations
    # fingerprint differently on two batches. A number the caller set stays.
    if cfg_d.get("height_cutoff_x_edge") is None and "height_cutoff_x_edge" in cfg_d:
        cfg_d["height_cutoff_x_edge"] = AUTO_HEIGHT_CUTOFF_X_EDGE
    # the calibration file (--tier-calibration, assignment/calfile.py) is an input:
    # the fingerprint keeps its descriptor (sha256 of the file, source, reagent,
    # scan range, width, source runs), never the core ion list or its local path
    tier_cal = cfg_d.get("tier_calibration")
    if isinstance(tier_cal, dict):
        from peaky.assignment import calfile as _CF
        desc = _CF.descriptor(tier_cal)
        cfg_d["tier_calibration"] = {k: v for k, v in desc.items() if k != "path"}
        if tier_cal.get("_force"):
            # the forced same-reagent lend (--tier-calibration-force) reads the json differently: fingerprinted
            cfg_d["tier_calibration"]["force_flag"] = True
    merged = os.path.join(run_dir, "merged_ledger.csv")
    inputs = {
        "dataset": dataset,
        "batch_name": batch_name,
        "batch_id": batch_id,
        "reagent": reagent,
        "sample_ids": list(sample_ids or []),
        "ts_parquet": _rel_or_abs(ts_path, run_dir),
        "ts_sha1": sha1_file(ts_path) if ts_path else None,
    }
    if axis_fingerprints is not None:
        inputs["axis_fingerprints"] = dict(axis_fingerprints)
    if profile_channels:
        inputs["profile_channels"] = [str(a) for a in profile_channels]
    if isinstance(tier_cal, dict):
        # the calibration json read (--tier-calibration): where it was and its sha256
        inputs["tier_calibration"] = {"path": tier_cal.get("_path"), "sha256": tier_cal.get("_sha256"),
                                      "lent_flag": bool(cfg_d.get("tier_calibration_lent", False))}
        if tier_cal.get("_force"):
            inputs["tier_calibration"]["force_flag"] = True
    return {
        "run_id": os.path.basename(run_dir.rstrip("/")),
        "run_dir": run_dir,
        "created_utc": created_utc,
        "code": {
            "package_version": peaky.__version__,   # NOT A.__version__ (that is assign's
            "module_versions": A.module_versions(),  # own module version, kept below)
            "module_hashes": A._module_hashes(),
            "git": git_info(pkg_dir),
            "python": sys.version.split()[0],
            "deps": dep_versions(),
        },
        "input": inputs,
        "config": cfg_d,
        "lists": [dict(x) for x in (lists or [])],
        "output": {
            "merged_ledger_sha1": sha1_file(merged),
            "counts": counts or {},
        },
        **(extra or {}),
    }


def write_manifest(run_dir: str, manifest: dict) -> str:
    p = os.path.join(run_dir, "run_manifest.json")
    with open(p, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return p


def append_registry(index_path: str, manifest: dict) -> str:
    """Append a compact one-line summary of `manifest` to the JSONL registry
    (created if absent). One row per run; load with pandas.read_json(lines=True)."""
    git = manifest.get("code", {}).get("git", {})
    row = {
        "run_id": manifest.get("run_id"),
        "run_dir": manifest.get("run_dir"),
        "created_utc": manifest.get("created_utc"),
        "batch_name": manifest["input"]["batch_name"],
        "batch_id": manifest["input"].get("batch_id"),
        "dataset": manifest["input"]["dataset"],
        "reagent": manifest["input"]["reagent"],
        "n_samples": len(manifest["input"]["sample_ids"]),
        "commit": git.get("commit"),
        "dirty": git.get("dirty"),
        "package_version": manifest["code"]["package_version"],
        "ts_sha1": manifest["input"]["ts_sha1"],
        "merged_ledger_sha1": manifest["output"]["merged_ledger_sha1"],
        "counts": manifest["output"]["counts"],
    }
    if manifest.get("replay"):
        row["replay"] = manifest["replay"]     # a replayed run is not a live one (io/replay.py)
    index_path = os.path.expanduser(index_path)
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    with open(index_path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    return index_path


def record_run(*, run_dir: str, base_out: str, batch_name: str,
               dataset: str | None, sample_ids, reagent: str, cfg,
               ts_path: str | None = None, counts: dict | None = None,
               created_utc: str | None = None, batch_id: str | None = None,
               extra: dict | None = None, lists=None, axis_fingerprints: dict | None = None,
               profile_channels=None, log=print) -> dict:
    """Write the per-run manifest AND append the cross-run registry row. Returns
    the manifest. Never raises into the pipeline -- provenance must not break a
    completed run; failures are logged and swallowed -- except under a replay, whose
    outcome this writes (io/replay.py finish_run): there a failure is raised."""
    try:
        manifest = build_manifest(
            run_dir=run_dir, batch_name=batch_name, dataset=dataset,
            sample_ids=sample_ids, reagent=reagent, cfg=cfg, ts_path=ts_path,
            counts=counts, created_utc=created_utc, batch_id=batch_id,
            extra=extra, lists=lists, axis_fingerprints=axis_fingerprints,
            profile_channels=profile_channels)
        from peaky.io import replay as _replay
        marker = _replay.finish_run(run_dir, log=log)    # replay / record: the marker, batch_summary['replay']
        if marker:
            manifest["replay"] = marker
        write_manifest(run_dir, manifest)
        idx = append_registry(os.path.join(base_out, "index.jsonl"), manifest)
        _replay.confirm_finished(run_dir)                # a replay's folder is finished only now
        commit = (manifest["code"]["git"] or {}).get("commit") or "no-git"
        log(f"[provenance] run_manifest.json written; indexed in {idx} "
            f"(commit {commit[:9]}, ts_sha1 {str(manifest['input']['ts_sha1'])[:9]})")
        return manifest
    except Exception as e:    # provenance is best-effort, never fatal -- but for a replay
        log(f"[provenance] WARNING could not record run: {type(e).__name__}: {e}")
        from peaky.io import replay as _replay
        if _replay.replaying():
            # a replay's outcome (served / missed, the lists comparison) is written here: without
            # it the run cannot say it reproduced the record, so it does not finish as if it had
            _replay.fail_run(run_dir, f"its replay record could not be written: {type(e).__name__}: {e}")
            raise RuntimeError(f"replay: the run's replay record could not be written "
                               f"({type(e).__name__}: {e}); the outputs are not confirmed") from e
        return {}
