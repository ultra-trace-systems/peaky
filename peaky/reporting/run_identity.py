"""A run's stable identity: ``run_identity.json`` when the run wrote one, else the legacy
``L1:`` key derived from ``run_manifest.json`` fields that no relevel rewrites.

HC0 tables and reviews key on it. A run dir with neither file has no identity, and anything keyed on one is
refused there.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone

__version__ = "1.0.0"

IDENTITY_FILE = "run_identity.json"
#: manifest ``input`` keys a relevel may add or rewrite: never part of the legacy key
LEGACY_INPUT_EXCLUDED = ("tier_calibration", "ts_parquet", "run_key")


class NoIdentity(ValueError):
    """The run dir has neither run_identity.json nor run_manifest.json."""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def legacy_key(manifest: dict) -> str:
    """'L1:' + sha256 of {created_utc, code.package_version, code.git.commit, input minus the excluded keys, config}:
    the original run and every relevelled copy of it derive the same key."""
    code = manifest.get("code") or {}
    body = {"created_utc": manifest.get("created_utc"), "package_version": code.get("package_version"),
            "git_commit": (code.get("git") or {}).get("commit"),
            "input": {k: v for k, v in (manifest.get("input") or {}).items() if k not in LEGACY_INPUT_EXCLUDED},
            "config": manifest.get("config")}
    return "L1:" + hashlib.sha256(canonical(body).encode()).hexdigest()


def run_key_how(run_dir: str) -> tuple[str, str]:
    """(run_key, 'file' | 'legacy-manifest'). Raises NoIdentity."""
    p = os.path.join(run_dir, IDENTITY_FILE)
    if os.path.isfile(p):
        with open(p) as fh:
            return json.load(fh)["run_key"], "file"
    m = os.path.join(run_dir, "run_manifest.json")
    if os.path.isfile(m):
        with open(m) as fh:
            return legacy_key(json.load(fh)), "legacy-manifest"
    raise NoIdentity(f"{run_dir}: run has no identity (no {IDENTITY_FILE}, no run_manifest.json)")


def run_key(run_dir: str) -> str:
    return run_key_how(run_dir)[0]


def new_identity(*, input_: dict, config_sha256: str = "", peaky_version: str = "", git_commit: str = "") -> dict:
    """The record a run writes once, before its first pass: run_key = sha256 of the canonical body."""
    body = {"nonce": str(uuid.uuid4()), "created_utc": datetime.now(timezone.utc).isoformat(),
            "peaky_version": peaky_version, "git_commit": git_commit, "input": input_, "config_sha256": config_sha256}
    return {"schema": 1, "run_key": hashlib.sha256(canonical(body).encode()).hexdigest(), "body": body}


def write_identity(run_dir: str, record: dict) -> str:
    """Write run_identity.json once (an existing file is never overwritten)."""
    p = os.path.join(run_dir, IDENTITY_FILE)
    if os.path.isfile(p):
        return p
    os.makedirs(run_dir, exist_ok=True)
    with open(p, "w") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)
    return p


def copy_for_relevel(src_dir: str, out_dir: str) -> dict:
    """The relevelled dir's identity: the source's run_identity.json byte for byte, or for a legacy source a
    ``derived_from: legacy-manifest`` record carrying the same L1 key (written into the out dir only)."""
    import shutil
    key, how = run_key_how(src_dir)
    p = os.path.join(out_dir, IDENTITY_FILE)
    if how == "file":
        shutil.copy2(os.path.join(src_dir, IDENTITY_FILE), p)
    else:
        with open(p, "w") as fh:
            json.dump({"schema": 1, "run_key": key, "derived_from": "legacy-manifest"}, fh, indent=1, sort_keys=True)
    if run_key(out_dir) != key:
        raise ValueError("relevel would change the run key")
    return {"run_key": key, "how": how}
