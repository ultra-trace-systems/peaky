"""Record / replay of a run's server traffic.

A batch run reads the server through one client object (io_mascope.connect) and a
few io_mascope functions that sit in front of a disk cache (fetch_peaks,
fetch_axis_fingerprint). This module wraps both:

  * RecordingClient -- wraps the real client; every answer a call returns (or the
    error it raises) is written to a RECORD DIR, keyed by the call's name and its
    normalised arguments, with a content hash beside it.
  * ReplayClient    -- serves those answers from the record dir and opens no
    connection. A call the record does not hold is a MISS, and so is an attribute
    of the client the recorded run never read.
  * ReplayMiss      -- the strict miss. A BaseException, not an Exception: every
    `except Exception` on the server-call path (a fingerprint that is not served,
    a sample record that cannot be read, a profile window that fails) passes it
    through, so a replay never silently takes the fallback a live run took for a
    real failure. It stops the run.

Switched by environment variables, so spawned worker processes (assign_batch's
process pool) get the same client from their own io_mascope.connect():

  $PEAKY_REPLAY_DIR=<record dir>   connect() returns a ReplayClient; no .env is read
                                   (the CLI's credential check and its .env read for
                                   the output dir are skipped too).
  $PEAKY_RECORD_DIR=<dir> | auto   connect() wraps the real client in a RecordingClient.
                                   OFF unless set. `auto` records into <run dir>/replay/
                                   (bound when pipeline.run_batch creates the run folder).
                                   A process records AT MOST ONE run (and replays at most
                                   one, a bare connect() replay included): a later attempt
                                   is RecordExists (ReplayRefused); a process that recorded
                                   never replays and one that replayed never records. Once
                                   the run ends its RECORD.json says `ended` and every store,
                                   in any process, drops a write into it (Store._refused).
  $PEAKY_REPLAY_LENIENT=1          a miss raises ReplayMissError (an ordinary
                                   RuntimeError the run's own handlers treat as a failed
                                   call) and is counted instead of stopping the run.
  $PEAKY_REPLAY_STATE=<dir>        where every process of one replay writes its counts
                                   and misses (and, strict, the STOP flag that makes the
                                   other workers stop at their next call). Created by
                                   the run when not given.
  $PEAKY_RECORD_SESSION=<id>       the recording in progress (made when the record dir is first
                                   opened, inherited by workers; RECORD.json names it): a dir
                                   holding another session's record is refused (RecordExists).
  $PEAKY_REPLAY_MERGE_ONLY=1       (with a replay) each file's assignment is not rerun:
                                   assign.run's recorded result is served, and only the
                                   batch stages around it (selection, the pooled tier
                                   calibration, the merge, the figures) run.

A recording also keeps what steers the run besides its arguments: the PEAKY_*
environment switches it read (a secret-named one, or one whose value the scrub would
change, by its presence only) and the user's reference-list directory.
A replay applies them (`peaky replay`) or compares them (any other process): a
difference is a miss.

Under a replay the global disk cache is out of bounds: an audit hook refuses any
open, listing, rename or removal under io_mascope.CACHE_ROOT (ReplayCacheAccess), so
a cache function that is not recorded fails loudly instead of reading or rewriting
the machine's cache. io_mascope's per-sample module caches are emptied when a replay
begins and, while it runs, refuse an entry it did not put there (ReplayGuardedCache).

The record dir (docs/REPLAY.md):

  .gitignore                          '*' (git ignores the record dir wherever it is)
  RECORD.json                         format, peaky version, the code (version, source sha256),
                                      when recorded, session, run flag, its own sha256
  calls/<call>/<key>.meta.json        the call, its normalised arguments, the answer's
                                      file, kind and sha256
  calls/<call>/<key>.parquet|.json|.pkl[.gz]|.error.json   the answer (a DataFrame as
                                      parquet when that round-trips exactly, plain data as
                                      JSON, else pickled; a failure as its scrubbed text)
  signatures/<call>.json              the parameters the call was bound with (self-hashed)
  attrs/<path>.json                   what each client attribute the run touched was
                                      (self-hashed)
  user_lists/                         a copy of the user reference-list directory
  run_args.json                       the run's arguments, readable (local paths included;
                                      the replay reads the pickled answer `input.run_args`)
  stats/<pid>.json                    what recording cost each process

A record dir is TRUSTED input: it may hold pickles. Replay only records you made.
"""
from __future__ import annotations

import atexit
import copy
import dataclasses
import functools
import hashlib
import inspect
import io
import itertools
import json
import math
import os
import pickle
import re
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

__version__ = "0.6.8"  # 0.6.8: the wrapped pyarrow.parquet functions are set on their defining module too (they pickle by name), and the guard's reach is stated (single paths); 0.6.7: the cache guard checks the parquet entry points themselves (pandas / pyarrow open a parquet path without an `open` audit event); 0.6.6:_state_inputs reads the batch's HC0 worker state when a target existed before the associated-line test (halclusters.replay_state); 0.6.5: recorded_steering (the CLI keeps a record's own --list-roles on the env route); 0.6.4: serialize checks a frame's parquet read-back one column at a time (no second full frame); 0.6.3: $PEAKY_NET_WAIT_S (io.netwait: how long a file waits for the server) is OPS_ENV, not steering.
#                          0.6.2: $PEAKY_LEVEL_JOBS is a worker count (OPS_ENV), not steering; 0.6.1: merge fix: the merge-only key holds the batch S/N verdict (registered / inherited).
#                          0.6.0: a process records at most one run and replays at most one (RecordExists /
#                          ReplayRefused for a later one, whatever became of the first); every recording client is
#                          tied to its run (_RecRun): once it ends nothing it reads is written, and under a replay a
#                          read through it is a miss; RECORD.json is written before any other record file, and a DIR
#                          holding record files without one is refused; no corroborate source (None, [], set())
#                          is one form to the run-argument check.
#                          0.5.0: record format 5: the merge-only key keeps nullable dtypes, attrs as parquet keeps them,
#                          number and key types; RECORD.json names the code (a replay on other code says so); a
#                          header older than its answers is refused; every record dir holds a .gitignore of '*';
#                          a wider scrub and presence-only env (secret word anywhere, a value the scrub changes);
#                          a second run of one process never adds to a record; the env route checks the call's
#                          arguments; strict refuses a record without its environment; a replay is finished only
#                          once its manifest and registry row are written; SIGTERM stops the pool's workers;
#                          a run failing before bind_run_dir leaves no answers (auto buffer dropped, a DIR marked
#                          `failed`); file-input arguments compared by form (a corroborate set by its formulas);
#                          an unreadable merge-only state input is a miss; pool workers die with their parent and
#                          reaping kills the orphans OWNER's state dir names; SIGHUP caught like SIGTERM.
#                          0.4.0: record format 4: RECORD.json self-hashed (run flag, session); merge-only keys hold a
#                          list's whole content and an exact, per-call table digest; only path arguments blanked;
#                          secret-named switches by presence only; a wider scrub; --record refuses an existing
#                          record; strict refuses older records' merge-only results and dropped arguments; SIGTERM
#                          marks the folder, a SIGKILLed replay is found at the next start.
#                          0.3.0: record format 3: path-free merge-only keys (reference lists by id / version / hash,
#                          tables by content, the batch state assign.run reads), older records served by sample
#                          id with a note in the summary and the marker; a run's record must hold its env /
#                          lists / input files (hashed on record, compared on replay); one scrub for everything
#                          written; the cache guard on realpath, sqlite, and from the first import; aborts marked.
#                          0.2.0: record format 2: self-hashed signatures / attrs, scrubbed error text, the steering
#                          env and the user list dir recorded and applied / compared, unknown attributes
#                          miss, the cache guard, the merge-only key carries the call's arguments, the
#                          replay marker (finish_run) on every route. 0.1.0: RecordingClient, ReplayClient,
#                          ReplayMiss (a BaseException), the record-dir layout, the run-args capture

FORMAT = "peaky-replay/5"
#: formats this code reads. Format 1 has no hashes on its signatures / attrs and no recorded
#: environment or lists; formats 1 and 2 key a file's merge-only result by sample id alone
#: (1) or by a digest that carries the recording checkout's paths (2): a lenient merge-only
#: replay serves those by sample id, the call's arguments unchecked, and says so in its notes
#: and marker; a strict one refuses them (ReplayRefused). Format 3: path-free result keys, the user list copy under user_lists/, and
#: RECORD.json says a run made it (its environment / lists / arguments must be there).
#: Format 4: RECORD.json carries its own sha256 (the `run` flag and the session under it), and the
#: merge-only keys hold reference lists by their whole content and tables by an exact digest
#: (dtypes, index, values): a format-3 record's keys are not those, so it is an older record too.
#: Format 5: the keys keep a nullable dtype apart from its numpy twin, attrs as parquet keeps
#: them, a number's and a mapping key's type; RECORD.json names the code that made the record
#: (peaky version, a digest of the package source); every record dir holds a .gitignore of '*'.
#: A format-4 record's keys are not format 5's: an older record for merge-only.
KNOWN_FORMATS = ("peaky-replay/1", "peaky-replay/2", "peaky-replay/3", "peaky-replay/4", "peaky-replay/5")
#: the formats whose RECORD.json carries its own hash
_HASHED_HEADER = ("peaky-replay/4", "peaky-replay/5")
#: the record's copy of the user reference-list directory (format 2: lists/)
LISTS_SUBDIR = "user_lists"
ENV_REPLAY = "PEAKY_REPLAY_DIR"
ENV_RECORD = "PEAKY_RECORD_DIR"
ENV_LENIENT = "PEAKY_REPLAY_LENIENT"
ENV_STATE = "PEAKY_REPLAY_STATE"
ENV_MERGE_ONLY = "PEAKY_REPLAY_MERGE_ONLY"
#: the run folder of the replay in progress (set by bind_run_dir): where a strict stop leaves its marker
ENV_RUN_DIR = "PEAKY_REPLAY_RUN_DIR"
#: the recording in progress (set when its record dir is first opened; spawned workers inherit it):
#: a record dir whose RECORD.json names another session is another run's record, refused
ENV_RECORD_SESSION = "PEAKY_RECORD_SESSION"
REPLAY_ENV = (ENV_REPLAY, ENV_RECORD, ENV_LENIENT, ENV_STATE, ENV_MERGE_ONLY, ENV_RUN_DIR, ENV_RECORD_SESSION)
#: PEAKY_* variables that steer how the run is carried out, not what it computes: not compared
OPS_ENV = frozenset({"PEAKY_JOBS", "PEAKY_MATCH_WORKERS", "PEAKY_LOAD_WORKERS", "PEAKY_LEVEL_JOBS",
                     "PEAKY_OUTPUT_DIR", "PEAKY_PROGRESS", "PEAKY_PROGRESS_HOLD_S", "PEAKY_LISTS_DIR",
                     "PEAKY_NET_WAIT_S"}
                    | set(REPLAY_ENV))
#: $PEAKY_RECORD_DIR value that records into <run dir>/replay/
RECORD_AUTO = "auto"
#: the record dir's name inside a run folder (`auto`)
RUN_SUBDIR = "replay"
#: the marker a strict stop leaves in the replay's run folder
STOPPED_MARKER = "REPLAY_STOPPED.txt"

#: keyword arguments that steer the transport, not the answer: dropped from a call's key
IGNORED_KWARGS = frozenset({"max_workers", "confirm_above", "timeout", "progress",
                            "show_progress", "verbose"})
#: client attributes whose VALUE is never written to a record (credentials, addresses)
_SECRET = re.compile(r"token|secret|passw|cookie|auth|credential|session|key|url|host", re.I)
#: a served answer up to this size is kept in memory after its first (verified) read
_MEM_KEEP_BYTES = 32 * 1024 * 1024
#: a pickled answer above this size is gzipped (a frame parquet cannot carry exactly -- the batch
#: series' list-valued columns read back as arrays -- shrinks ~5x)
_GZIP_ABOVE_BYTES = 1024 * 1024
#: the user list directory is copied into the record up to this size (else only its hashes)
_LISTS_COPY_MAX_BYTES = 64 * 1024 * 1024
#: the mode a record's files are written with
_FILE_MODE = 0o644
#: the answers a recorded call hands back as data; anything else is a resource object
#: (a sub-client a call returns), proxied rather than stored
_DATA_TYPES = (str, bytes, int, float, bool, type(None), dict, list, tuple)


class ReplayMiss(BaseException):
    """A replayed call the record holds no answer for (strict mode). A
    BaseException so that `except Exception` handlers on the server-call path pass
    it through: a miss stops the run instead of turning into a fallback."""

    def __init__(self, call: str, detail: str = "", where: str = ""):
        super().__init__(call, detail, where)
        self.call, self.detail, self.where = call, detail, where

    def __str__(self) -> str:
        return (f"replay: no recorded answer for {self.call}({self.detail})"
                + (f" in {self.where}" if self.where else ""))


class ReplayCorrupt(BaseException):
    """A record whose bytes do not match the content hash stored with them, a record
    file that cannot be read, or a record format this code does not know. Raised in
    every mode."""


class ReplayCacheAccess(BaseException):
    """A replay touched the global disk cache (io_mascope.CACHE_ROOT): a cache
    function that is not recorded. Raised in every mode."""


class ReplayRefused(BaseException):
    """A replay that cannot keep the strict contract and is refused before it runs (an
    older record's merge-only results whose arguments cannot be checked, recorded
    arguments this code no longer takes): `--lenient` runs it and says what it could not
    check."""


class RecordExists(BaseException):
    """`--record DIR` (or $PEAKY_RECORD_DIR) names a dir that already holds another run's
    record: a record is written once, never added to by a later run (its first answers,
    arguments and environment would be the ones replayed)."""


class ReplayMissError(RuntimeError):
    """A miss in lenient mode: an ordinary error, so the run's handlers treat it as
    the failed call it stands for (and a call no handler guards still fails). Its
    text names the call only -- no arguments, no paths -- so no status-like digits
    in them read as a transient server error that is retried."""

    def __init__(self, message: str, call: str = "", detail: str = ""):
        super().__init__(message)
        self.call, self.detail = call, detail


class ReplayMissAttribute(ReplayMissError, AttributeError):
    """A lenient miss on a client attribute: an AttributeError too, so
    getattr(client, name, default) answers the default."""


class ReplayedError(RuntimeError):
    """A recorded call that RAISED on the live run, raised again on replay with the
    original (scrubbed) message, when its own type cannot be rebuilt (`type_name`
    the original exception's type, `status_code` its HTTP status when it had one)."""

    def __init__(self, message: str, type_name: str = "", status_code=None):
        super().__init__(message)
        self.type_name, self.status_code = type_name, status_code
        self.response = _Response(status_code)


class _Response:
    """What code that reads `exc.response.status_code` finds on a ReplayedError."""

    def __init__(self, status_code=None):
        self.status_code = status_code


# --------------------------------------------------------------------------- #
# normalisation: one key per (call, arguments), however the call was spelled
# --------------------------------------------------------------------------- #
def canon(v):
    """`v` as plain, order-stable JSON data: numbers as numbers (an integral float
    as an int, NaN / inf as strings), tuples and sets as lists (sets sorted), dict
    keys sorted, a dataclass as its fields, a compiled pattern as its pattern and
    flags, a frame or array as the sha256 of its bytes, anything else by repr."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return repr(v)
        return int(v) if v.is_integer() and abs(v) < 2 ** 53 else v
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return canon(v.item())
        if isinstance(v, np.ndarray):
            return {"ndarray_sha256": hashlib.sha256(v.tobytes()).hexdigest(), "shape": list(v.shape)}
    except ImportError:                          # pragma: no cover
        pass
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, re.Pattern):
        return {"re": v.pattern, "flags": int(v.flags)}
    if isinstance(v, dict):
        return {str(k): canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((canon(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True))
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {"dataclass": type(v).__qualname__,
                "fields": {f.name: canon(getattr(v, f.name, None)) for f in dataclasses.fields(v)}}
    try:
        import pandas as pd
        if isinstance(v, (pd.DataFrame, pd.Series)):
            h = pd.util.hash_pandas_object(v, index=True).values.tobytes()
            return {"frame_sha256": hashlib.sha256(h).hexdigest(), "len": int(len(v))}
    except ImportError:                          # pragma: no cover
        pass
    return {"repr": re.sub(r" at 0x[0-9a-f]+", "", repr(v))}


def signature_of(fn) -> list | None:
    """The parameters `fn` binds its arguments by: [{name, kind, default?}], the
    default in canonical form. None when the signature cannot be read."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    out = []
    for p in sig.parameters.values():
        d = {"name": p.name, "kind": p.kind.name}
        if p.default is not inspect.Parameter.empty:
            d["default"] = canon(p.default)
        out.append(d)
    return out


def normalize(params: list | None, args: tuple, kwargs: dict) -> dict:
    """The arguments of one call as {parameter name: canonical value}: positional
    arguments bound to their names by `params` (signature_of), a value equal to the
    parameter's default left out, and the transport knobs (IGNORED_KWARGS) dropped.
    Without `params`: {"*": [positional...], **keywords}. The same function builds
    the key on both sides, from the same recorded `params`, so `get(sid)`,
    `get(sample_id=sid)` and `get(sid, matches=True)` (True the default) are one key."""
    kw = {k: v for k, v in kwargs.items() if k not in IGNORED_KWARGS}
    if params is None:
        out = {k: canon(v) for k, v in kw.items()}
        if args:
            out["*"] = [canon(a) for a in args]
        return out
    out: dict = {}
    pos = [p for p in params if p["kind"] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
    if pos and pos[0]["name"] in ("self", "cls"):
        pos = pos[1:]
    rest = list(args)
    for p in pos:
        if not rest:
            break
        out[p["name"]] = canon(rest.pop(0))
    if rest:
        out["*"] = [canon(a) for a in rest]
    by_name = {p["name"]: p for p in params}
    for k, v in kw.items():
        out[k] = canon(v)
    for k in list(out):
        p = by_name.get(k)
        if p is not None and "default" in p and out[k] == p["default"]:
            del out[k]
    return out


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, default=str).encode()).hexdigest()


def key_of(call: str, norm: dict) -> str:
    """The answer's file stem: sha256 of the call and its normalised arguments."""
    return _sha_json({"call": call, "args": norm})[:24]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "_"


# --------------------------------------------------------------------------- #
# answers on disk
# --------------------------------------------------------------------------- #
def _frames_equal(a, b) -> bool:
    try:
        return (list(a.columns) == list(b.columns) and a.index.equals(b.index)
                and list(a.dtypes) == list(b.dtypes) and a.equals(b) and a.attrs == b.attrs)
    except Exception:                            # noqa: BLE001 -- not comparable: not exact
        return False


def _parquet_reads_back(value, data: bytes) -> bool:
    """`_frames_equal(value, pd.read_parquet(io.BytesIO(data)))`, read back one column at a time: the
    same verdict (column order, index, each column's dtype and values, attrs) without a second whole
    frame alive beside `value` (a batch's series is millions of rows). A frame whose column labels
    are not unique strings is read back whole, as before."""
    import pandas as pd
    cols = list(value.columns)
    if not cols or len(set(cols)) != len(cols) or not all(isinstance(c, str) for c in cols):
        return _frames_equal(value, pd.read_parquet(io.BytesIO(data)))
    try:
        import pyarrow.parquet as pq
        meta = pq.read_schema(io.BytesIO(data))
        first = None
        for c in cols:
            got = pd.read_parquet(io.BytesIO(data), columns=[c])
            if first is None:
                first = got
                if not (value.index.equals(got.index) and value.attrs == got.attrs):
                    return False
            if list(got.columns) != [c] or got[c].dtype != value[c].dtype or not value[[c]].equals(got):
                return False
            del got
        # the read-back's column order: the file's own (index columns aside)
        names = [n for n in meta.names if n in set(cols)]
        return names == cols and len(names) == len(cols)
    except Exception:                            # noqa: BLE001 -- not comparable: not exact
        return False


def _json_exact(v) -> bool:
    if v is None or isinstance(v, (bool, str, int)):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, list):
        return all(_json_exact(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) for k in v) and all(_json_exact(x) for x in v.values())
    return False


def _pickled(value, gzip_always: bool = False) -> tuple[str, bytes]:
    data = pickle.dumps(value, protocol=4)
    if gzip_always or len(data) > _GZIP_ABOVE_BYTES:
        import gzip
        return "pickle.gz", gzip.compress(data, compresslevel=6, mtime=0)
    return "pickle", data


def serialize(value) -> tuple[str, bytes]:
    """(kind, bytes): a DataFrame as parquet when it reads back identical (columns,
    index, dtypes, values, attrs), plain JSON data as JSON, anything else pickled
    (gzipped above 1 MB)."""
    try:
        import pandas as pd
        if isinstance(value, pd.DataFrame):
            try:
                buf = io.BytesIO()
                value.to_parquet(buf)
                data = buf.getvalue()
                if _parquet_reads_back(value, data):
                    return "parquet", data
            except Exception:                    # noqa: BLE001 -- not parquet-able: pickled below
                pass
    except ImportError:                          # pragma: no cover
        pass
    if _json_exact(value):
        return "json", json.dumps(value, ensure_ascii=False, sort_keys=False).encode()
    return _pickled(value)


def deserialize(kind: str, data: bytes):
    if kind == "pickle.gz":
        import gzip
        return pickle.loads(gzip.decompress(data))
    if kind == "parquet":
        import pandas as pd
        return pd.read_parquet(io.BytesIO(data))
    if kind in ("json", "error", "resource"):
        return json.loads(data.decode())
    if kind == "pickle":
        return pickle.loads(data)
    raise ReplayCorrupt(f"unknown answer kind {kind!r}")


_EXT = {"parquet": ".parquet", "json": ".json", "pickle": ".pkl", "pickle.gz": ".pkl.gz",
        "error": ".error.json", "resource": ".resource.json"}

#: a key name that says it holds a credential: token, secret, password, api key, session, cookie, auth ...
#: (access_token, access-token, x_access_token, X-Api-Key, Authorization, sessionid, db_dsn)
_SECRET_KEY = (r"[\w-]*(?:token|secret|passw(?:or)?d|passphrase|pwd|api[_-]?key|apikey|session|cookie|"
               r"credential|auth|bearer|dsn|jwt|signature|private[_-]?key|access[_-]?key)[\w-]*")
#: '=' as a query, a keyword, HTML (&#61;) or a JSON escape (\u003d) writes it
_EQ = r"\s*(?:=|&#61;|\\u003[dD])\s*"
#: a token-like query / form / keyword value: access_token=..., password='...', token = "..."
_TOKEN_ARG = re.compile(rf"(?<![\w-])({_SECRET_KEY})({_EQ})(?:(['\"])(?:\\.|(?!\3).)*\3|[^\s&'\",)]+)", re.I)
#: a short key name that holds a credential only as a whole word: key=..., pass=..., pw=...
_SHORT_KEY_ARG = re.compile(rf"(?<![\w-])(key|pass|pw)({_EQ})(?:(['\"])(?:\\.|(?!\3).)*\3|[^\s&'\",)]+)", re.I)
#: the same URL-encoded (access_token%3D...), up to the next encoded '&'
_TOKEN_ARG_ENC = re.compile(rf"({_SECRET_KEY})%3D(?:(?!%26)[^\s&'\"])+", re.I)
#: the same as a JSON / Python mapping item: "access_token": "...", 'x-api-key': '...'
_TOKEN_ITEM = re.compile(rf"([\"']{_SECRET_KEY}[\"']\s*:\s*)([\"'])(?:\\.|(?!\2).)*\2", re.I)
#: the same as a header or a YAML line: X-Api-Key: ..., Cookie: sid=..., token: ... (to the end of the line)
_TOKEN_LINE = re.compile(rf"(?<![\w\"'-])({_SECRET_KEY})(\s*:\s*)(?!\s*(?:(?:Bearer|Basic|Token)\s+)?<redacted>)"
                         rf"(['\"]?)[^\r\n'\"]+\3", re.I)
#: an Authorization header value (requests quotes it in InvalidHeader): Bearer / Basic / Token
_AUTH_VALUE = re.compile(r"\b(Bearer|Basic|Token)(\s*[=:]\s*|\s+|%20|\+)[^\s'\",;)]+", re.I)
#: a PEM private key block (to its end, or to the end of the text when cut short)
_PEM_KEY = re.compile(r"-----BEGIN[A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END[A-Z ]*PRIVATE KEY-----|\Z)")
#: a token of a well-known shape: GitHub (ghp_..., github_pat_...), Anthropic / OpenAI style (sk-...),
#: Slack (xoxb-...), an AWS access key id (AKIA...)
_KNOWN_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-[A-Za-z0-9_-]{16,}|"
                          r"xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})\b")
#: an e-mail address
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
#: a JSON web token, wherever it stands
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]*")
#: a URL-encoded URL (https%3A%2F%2Fhost%2F...)
_ENCODED_URL = re.compile(r"\b[a-z][a-z0-9+.-]*%3A%2F%2F[^\s'\"&)]+", re.I)
#: credentials before a host without a scheme: user:password@host
_USERINFO = re.compile(r"(?<![\w.-])[^\s/@:'\"(),=]+:[^\s/@'\"]+@[A-Za-z0-9.-]+")
#: a host named by keyword, a single label too: host=myserver, hostname: db1
_HOST_KW = re.compile(r"\b(host(?:name)?|server|netloc|addr(?:ess)?)(\s*[=:]\s*)(['\"]?)(?!<host>)[^\s,)'\"]+\3",
                      re.I)
#: a single-label host with a port (myserver:8443), or named before 'port N'
_LABEL_PORT = re.compile(r"(?<![\w.:/@<-])[A-Za-z][A-Za-z0-9-]*:\d{2,5}(?![\w.:])")
_LABEL_BEFORE_PORT = re.compile(r"(?<![\w.-])(?!<host>)[A-Za-z][\w.-]*(?=\s+port\s+\d+)", re.I)
#: an IPv4 address (with a port), a bracketed IPv6 one
_IP_HOST = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\w.])|"
                      r"\[(?:[0-9a-fA-F]{0,4}:){2,}[0-9a-fA-F]{0,4}\](?::\d+)?|"
                      # unbracketed IPv6: a '::' form (fe80::1) or all eight groups (a time has neither)
                      r"(?<![\w:])(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?::(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?"
                      r"(?![\w:])|(?<![\w:])(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}(?![\w:])")
#: a scheme-less host name (host.example, host.example:8443/path): two or more dotted labels
#: ending in a lowercase top-level label, optionally a port and a path
_BARE_HOST = re.compile(r"(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,24}(?::\d+)?(?:/[^\s'\")]*)?"
                        r"(?![\w-])")
#: the same in capitals, ending in a common network top-level label (MYSERVER.LOCAL, DB1.CORP.COM)
_BARE_HOST_UPPER = re.compile(r"(?<![\w@.-])(?:[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?\.)+"
                              r"(?:LOCAL|LAN|INTERNAL|INTRANET|CORP|HOME|COM|NET|ORG|IO|APP|DEV|EDU|GOV|FI|DE|UK|EU)"
                              r"(?::\d+)?(?![\w-])")


def scrub(text: str, exc: BaseException | None = None, *, env_hosts: bool = True) -> str:
    """`text` without the server's address and without credentials -- the one
    function everything written into a record from a failure or a log goes
    through: the SDK's '(URL: ...)' suffix, any URL (URL-encoded ones too),
    urllib3's host phrases, a quoted request path, token-like values (a query or
    keyword value, URL-encoded too, a JSON / mapping item, a header or YAML line,
    an Authorization value, a JWT), user:password@host, a host named by keyword
    (a single label too), an IP address, the host names `exc` and $MASCOPE_URL
    carry, and any other dotted host name."""
    from peaky.io import io_mascope as IO
    text = str(text)
    text = IO._URL_SUFFIX.sub("", text)
    text = _ENCODED_URL.sub("<url>", text)
    text = IO._ANY_URL.sub("<url>", text)
    text = IO._HOST_ARG.sub("host='<host>'", text)
    text = IO._HOST_QUOTED.sub(r"\1 '<host>'", text)
    text = IO._CONNECTION_TO.sub(r"\1 <host>", text)
    text = IO._WITH_URL.sub(r"\1 <path>", text)
    text = _PEM_KEY.sub("<redacted private key>", text)
    text = _JWT.sub("<redacted>", text)
    text = _KNOWN_TOKEN.sub("<redacted>", text)
    text = _AUTH_VALUE.sub(r"\1\2<redacted>", text)
    text = _TOKEN_ITEM.sub(r"\1\2<redacted>\2", text)
    text = _TOKEN_ARG_ENC.sub(r"\1%3D<redacted>", text)
    text = _TOKEN_ARG.sub(r"\1\2<redacted>", text)
    text = _SHORT_KEY_ARG.sub(r"\1\2<redacted>", text)
    text = _TOKEN_LINE.sub(r"\1\2\3<redacted>\3", text)
    text = _USERINFO.sub("<credentials>@<host>", text)
    text = _EMAIL.sub("<email>", text)
    text = _HOST_KW.sub(r"\1\2\3<host>\3", text)
    text = _IP_HOST.sub("<host>", text)
    text = _LABEL_PORT.sub("<host>", text)
    text = _LABEL_BEFORE_PORT.sub("<host>", text)
    hosts = IO._known_hosts(exc) if exc is not None else set()
    url = (os.environ.get("MASCOPE_URL") or "").strip() if env_hosts else ""
    if url:
        try:
            from urllib.parse import urlsplit
            h = urlsplit(url if "://" in url else f"//{url}").hostname
            if h:
                hosts.add(h)
        except ValueError:
            pass
    for host in sorted(hosts, key=len, reverse=True):
        text = re.sub(re.escape(host), "<host>", text, flags=re.I)
    text = _BARE_HOST.sub(_host_or_file, text)
    text = _BARE_HOST_UPPER.sub("<host>", text)
    return text.strip()


#: a dotted name whose last label is one of these is a file or a module, not a host
_FILE_LABELS = frozenset("parquet json csv tsv txt log py pyc pkl gz bz2 xz zip tar xlsx xls pdf png jpg svg "
                         "html md yaml yml toml lock env cfg ini h5 hdf5 npy npz sqlite db raw mzml meth".split())


def _host_or_file(m) -> str:
    t = m.group(0)
    head = t.split("/", 1)[0]
    if ":" not in head and "/" not in t and head.rsplit(".", 1)[-1] in _FILE_LABELS:
        return t
    return "<host>"


def _error_record(exc: BaseException) -> dict:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    t = type(exc)
    msg = getattr(exc, "message", None)
    return {"type": f"{t.__module__}.{t.__qualname__}",
            "message": scrub(msg if isinstance(msg, str) and msg else str(exc), exc),
            "text": scrub(str(exc), exc),
            "status_code": status if isinstance(status, int) else None}


def _rebuild_error(rec: dict) -> BaseException:
    """The recorded failure raised again: the SDK's own exception type when it can
    be rebuilt (so peaky's classifiers -- is_api_403, is_sample_error, _is_final --
    read it as on the live run), else a ReplayedError with the same text."""
    tname = str(rec.get("type") or "")
    status = rec.get("status_code")
    msg = rec.get("message") or rec.get("text") or ""
    mod, _, name = tname.rpartition(".")
    if mod.startswith("mascope_sdk"):
        try:
            import importlib
            cls = getattr(importlib.import_module(mod), name)
            from mascope_sdk.exceptions import MascopeAPIError, MascopeConnectionError
            if isinstance(cls, type) and issubclass(cls, MascopeAPIError):
                e = cls(msg, status_code=status)
            elif isinstance(cls, type) and issubclass(cls, MascopeConnectionError):
                e = cls(msg)
            else:
                e = None
            if e is not None:
                e.replayed = True
                return e
        except Exception:                        # noqa: BLE001 -- not rebuildable: the generic stand-in
            pass
    return ReplayedError(rec.get("text") or msg, tname, status)


def _copy_out(v):
    """A fresh copy of a served answer: callers mutate what they are handed."""
    try:
        import pandas as pd
        if isinstance(v, pd.DataFrame):
            out = v.copy(deep=True)
            out.attrs = copy.deepcopy(v.attrs)
            return out
    except ImportError:                          # pragma: no cover
        pass
    try:
        return copy.deepcopy(v)
    except Exception:                            # noqa: BLE001 -- an object deepcopy cannot take: as is
        return v


@functools.lru_cache(maxsize=1)
def _code_identity() -> tuple:
    try:
        import peaky
        ver = getattr(peaky, "__version__", None)
        root = Path(peaky.__file__).resolve().parent
    except Exception:                            # noqa: BLE001 -- no package to name: no identity
        return (None, None)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts or not p.is_file() or p.suffix in (".pyc", ".pyo"):
            continue
        try:
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
        except OSError:
            continue
    return (ver, h.hexdigest())


def code_identity() -> dict:
    """The code that runs: {peaky_version, source_sha256} -- the sha256 of every file of the
    installed peaky package (its relative path and content; ~10 ms, once per process). A record
    names the code that made it; a replay says when it runs other code (code_note)."""
    ver, sha = _code_identity()
    return {"peaky_version": ver, "source_sha256": sha}


def code_note(header: dict, merge_only: bool) -> str | None:
    """The note a replay carries when the code that runs is not the code that made the record (or
    the record does not say which code made it: format 4 and older). A merge-only replay serves
    each file's recorded result as THAT code computed it: the per-file code is not in the key."""
    rec = header.get("code") if isinstance(header.get("code"), dict) else None
    now = code_identity()
    served = ("each file's served result is the recorded code's, not this code's" if merge_only
              else "outputs may differ for that reason alone")
    if rec is None:
        return (f"the record does not name the code that made it (peaky {header.get('peaky_version')!r}); "
                f"this is peaky {now['peaky_version']!r}: {served}") if merge_only else None
    if rec.get("source_sha256") == now["source_sha256"]:
        return None
    return (f"this is not the code that made the record (peaky {rec.get('peaky_version')!r} source "
            f"{str(rec.get('source_sha256'))[:12]}, now {now['peaky_version']!r} "
            f"{str(now['source_sha256'])[:12]}): {served}")


def _checked_json(payload: dict) -> bytes:
    """`payload` with its own sha256 beside it (a signatures / attrs file)."""
    return json.dumps({**payload, "sha256": _sha_json(payload)}, indent=1).encode()


class Store:
    """One record dir. `root` None = an UNBOUND store that buffers what it is
    handed in memory until `bind(root)` (the `auto` mode: the run folder does not
    exist when the first answers arrive)."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else None
        self._buffer: dict = {}     # rel path -> bytes (unbound): the LAST write of a path wins
        self._lock = threading.Lock()
        self._kinds: dict = {}      # key -> kind written (or found) by this process
        self._sigs: dict = {}
        self._attrs: dict = {}
        self._mem: dict = {}        # replay: key -> (kind, value), verified once
        self._header_done = False
        self._format = None
        # the run that makes the record has ended (_end_run, in this process: `end`; in any process:
        # RECORD.json `ended`, re-read when the header file changes): no write lands from then on
        self._ended_local: str | None = None
        self._head_sig = None
        self._head_ended: str | None = None
        self._warned = False
        # what recording cost this process: answers written, their bytes, the seconds spent
        # serialising and writing them (stats/<pid>.json, written at exit)
        self.n_put = 0
        self.bytes_put = 0
        self.seconds_put = 0.0
        self._stats_hooked = False

    # -- writing ---------------------------------------------------------- #
    def _write(self, rel: str, data: bytes) -> None:
        if self.root is None:
            with self._lock:
                self._buffer[rel] = data
            return
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.chmod(tmp, _FILE_MODE)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _remove(self, rel: str) -> None:
        if self.root is None:
            with self._lock:
                self._buffer.pop(rel, None)
            return
        try:
            (self.root / rel).unlink()
        except OSError:
            pass

    def _exists(self, rel: str) -> bool:
        if self.root is None:
            return rel in self._buffer
        return (self.root / rel).exists()

    def _read(self, rel: str) -> bytes | None:
        if self.root is None:
            return self._buffer.get(rel)
        p = self.root / rel
        return p.read_bytes() if p.exists() else None

    def _header(self) -> None:
        if self._header_done:
            return
        self._header_done = True
        if not self._exists(".gitignore"):
            # a record holds server answers, run arguments with local paths, dataset / batch names:
            # git ignores all of it wherever it is made (a record dir inside a checkout too)
            self._write(".gitignore", b"# a peaky replay record: never commit it\n*\n")
        if not self._exists("RECORD.json"):
            code = code_identity()
            self._write("RECORD.json", _checked_json(
                {"format": FORMAT, "peaky_version": code.get("peaky_version"), "code": code,
                 "created_utc": datetime.now(timezone.utc).isoformat(),
                 "session": record_session()}))

    def header(self) -> dict:
        """RECORD.json, its own hash verified (format 4 on): ReplayCorrupt when it is unreadable,
        of an unknown format, or changed after it was written."""
        try:
            rec = json.loads(self._read("RECORD.json") or b"")
            if not isinstance(rec, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as exc:
            raise ReplayCorrupt(f"replay: {self.root}/RECORD.json is unreadable: {exc}") from None
        fmt = rec.get("format")
        if fmt not in KNOWN_FORMATS:
            raise ReplayCorrupt(f"replay: {self.root} is a record of format {fmt!r}; this code "
                                f"reads {', '.join(KNOWN_FORMATS)}")
        if fmt in _HASHED_HEADER:
            body = {k: v for k, v in rec.items() if k != "sha256"}
            if rec.get("sha256") != _sha_json(body):
                raise ReplayCorrupt(f"replay: {self.root}/RECORD.json does not match its content hash: the "
                                    "record was changed after it was written")
            return body
        return rec

    def mark_run(self) -> None:
        """RECORD.json says a run made the record (its environment, lists, input files and
        arguments must be in it), under its hash."""
        rec = self.header()
        if not rec.get("run"):
            self._write("RECORD.json", _checked_json({**rec, "run": True}))

    def end(self, how: str) -> None:
        """The run that makes this record ended (`how`): from now on no write of this store lands
        (_end_run; RECORD.json then says so for every other process: `ended`)."""
        self._ended_local = how

    def ended(self) -> str | None:
        """How the run that made this record ended, or None while it runs: this process's `end`, else
        RECORD.json's `ended` (or the older `failed`). The header is read again only when its file
        changes (mtime, size, inode), so the check is one stat() per write."""
        if self._ended_local is not None:
            return self._ended_local
        if self.root is None:
            return None
        p = self.root / "RECORD.json"
        try:
            s = p.stat()
        except OSError:
            return None
        sig = (s.st_mtime_ns, s.st_size, s.st_ino)
        if sig != self._head_sig:
            try:
                rec = json.loads(p.read_bytes())
                how = (rec.get("ended") or rec.get("failed")) if isinstance(rec, dict) else None
            except (OSError, ValueError):
                how = None
            self._head_sig, self._head_ended = sig, (str(how) if how else None)
        return self._head_ended

    def _refused(self, what: str) -> bool:
        """True (the write is dropped) when the record's run has ended, from whatever process: a
        record holds one run's answers, and a child started after its run ended, or a call that was
        in flight when it ended, adds nothing to it. Said once per store, on stderr."""
        how = self.ended()
        if how is None:
            return False
        with self._lock:
            warn, self._warned = not self._warned, True
        if warn:
            print(f"[replay] {self.root or 'the record'} holds a run that ended ({how}): {what} and whatever "
                  "else this process reads is not written (a record holds one run's answers)",
                  file=sys.stderr, flush=True)
        return True

    def bind(self, root) -> None:
        """Give an unbound store its directory and write out what it buffered (the
        last write of each path)."""
        with self._lock:
            if self.root is not None:
                return
            self.root = Path(root)
            buf, self._buffer = self._buffer, {}
        for rel, data in buf.items():
            self._write(rel, data)

    def note_signature(self, call: str, fn) -> list | None:
        with self._lock:
            if call in self._sigs:
                return self._sigs[call]
            params = signature_of(fn)
            self._sigs[call] = params
        rel = f"signatures/{_safe(call)}.json"
        if not self._refused(f"the signature of {call}") and not self._exists(rel):
            self._header()                        # nothing lands in a DIR before its RECORD.json
            self._write(rel, _checked_json({"call": call, "params": params}))
        return params

    def note_attr(self, path: str, kind: str, value=None) -> None:
        with self._lock:
            if path in self._attrs:
                return
            self._attrs[path] = kind
        rec = {"path": path, "kind": kind}
        if kind == "value":
            if _SECRET.search(path.rsplit(".", 1)[-1]) or not _json_exact(value):
                rec["kind"] = "withheld"
            else:
                rec["value"] = value
        rel = f"attrs/{_safe(path)}.json"
        if not self._refused(f"the attribute {path}") and not self._exists(rel):
            self._header()                        # nothing lands in a DIR before its RECORD.json
            self._write(rel, _checked_json(rec))

    def put(self, call: str, norm: dict, *, value=None, error: BaseException | None = None,
            kind: str | None = None, compress: bool = False) -> str:
        """Record one answer (or the error the call raised). An answer replaces a
        recorded error of the same key (a call that failed transiently and then
        succeeded, `_with_waf_retry` -- before the run folder exists too); an error
        never replaces an answer; of two answers the first is kept (a key's answer
        does not change within a run). Nothing is written once the record's run has ended
        (`_refused`: checked here, at write time, not when the call began). Returns the key."""
        key = key_of(call, norm)
        if self._refused(f"the answer of {call}"):
            return key
        new_kind = "error" if error is not None else kind
        with self._lock:
            had = self._kinds.get(key)
        if had is not None and (had != "error" or new_kind == "error"):
            return key
        base = f"calls/{_safe(call)}/{key}"
        if had is None and self._exists(base + ".meta.json"):
            try:
                old = json.loads(self._read(base + ".meta.json") or b"{}")
            except Exception:                    # noqa: BLE001 -- a broken meta is rewritten
                old = {"kind": "error"}
            if old.get("kind") != "error" or new_kind == "error":
                with self._lock:
                    self._kinds[key] = old.get("kind")
                return key
            had = "error"
        self._header()
        t0 = time.perf_counter()
        if error is not None:
            k, data = "error", json.dumps(_error_record(error)).encode()
        elif kind == "resource":
            k, data = "resource", json.dumps({"type": type(value).__name__}).encode()
        elif compress:
            k, data = _pickled(value, gzip_always=True)
        else:
            k, data = serialize(value)
        fname = f"{key}{_EXT[k]}"
        if self._refused(f"the answer of {call}"):      # the run ended while the answer was serialised
            return key
        self._write(f"calls/{_safe(call)}/{fname}", data)
        meta = {"format": FORMAT, "call": call, "args": norm, "kind": k, "file": fname,
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                "recorded_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()}
        self._write(base + ".meta.json", json.dumps(meta, indent=1, default=str).encode())
        if had == "error" and k != "error":
            self._remove(f"calls/{_safe(call)}/{key}{_EXT['error']}")     # the failure it replaces
        with self._lock:
            self._kinds[key] = k
            self.n_put += 1
            self.bytes_put += len(data)
            self.seconds_put += time.perf_counter() - t0
            hook = not self._stats_hooked
            self._stats_hooked = True
        if hook:
            atexit.register(self.write_stats)
        return key

    def write_stats(self) -> None:
        """stats/<pid>.json: what recording cost this process (answers, bytes, seconds)."""
        if self.root is None or not self.n_put:
            return
        try:
            self._write(f"stats/{os.getpid()}.json", json.dumps(
                {"pid": os.getpid(), "n_answers": self.n_put, "bytes": self.bytes_put,
                 "seconds": round(self.seconds_put, 3)}).encode())
        except OSError:
            pass

    # -- reading ---------------------------------------------------------- #
    def format(self) -> str:
        """The record's format (RECORD.json); ReplayCorrupt for an unknown one, or for a header
        older than the answers under it (_check_not_downgraded)."""
        if self._format is None:
            fmt = self.header()["format"]
            self._check_not_downgraded(fmt)
            self._format = fmt
        return self._format

    def _check_not_downgraded(self, fmt: str) -> None:
        """ReplayCorrupt when an answer's meta was written by a newer format than RECORD.json
        states: a header rewritten as an older, unhashed format would skip the header hash and
        the run record's environment check. One meta per call is read (they share a format)."""
        if self.root is None or not (self.root / "calls").is_dir():
            return
        rank = KNOWN_FORMATS.index(fmt)
        for d in sorted((self.root / "calls").iterdir()):
            metas = sorted(d.glob("*.meta.json")) if d.is_dir() else []
            if not metas:
                continue
            try:
                got = json.loads(metas[0].read_bytes()).get("format")
            except (OSError, ValueError, AttributeError):
                continue                          # an unreadable meta fails where it is served
            if got in KNOWN_FORMATS and KNOWN_FORMATS.index(got) > rank:
                raise ReplayCorrupt(f"replay: {self.root}/RECORD.json says {fmt} but {metas[0]} was written as "
                                    f"{got}: the header was rewritten after the record was made")

    def _checked(self, rel: str):
        """A signatures / attrs file, its self-hash verified (format 2). None when absent."""
        p = self.root / rel
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_bytes())
            if not isinstance(rec, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as exc:
            raise ReplayCorrupt(f"replay: the record file {p} is unreadable: {exc}") from None
        if self.format() != "peaky-replay/1":
            want = rec.pop("sha256", None)
            if want != _sha_json(rec):
                raise ReplayCorrupt(f"replay: the record file {p} does not match its content hash: "
                                    "the record was changed after it was written")
        return rec

    def signature(self, call: str):
        with self._lock:
            if call in self._sigs:
                return self._sigs[call]
        rec = self._checked(f"signatures/{_safe(call)}.json")
        params = rec.get("params") if rec is not None else None
        with self._lock:
            self._sigs[call] = params
        return params

    def attr(self, path: str) -> dict | None:
        with self._lock:
            if path in self._attrs:
                return self._attrs[path]
        rec = self._checked(f"attrs/{_safe(path)}.json")
        with self._lock:
            self._attrs[path] = rec
        return rec

    def get(self, call: str, norm: dict) -> tuple[str, str, object]:
        """(key, kind, answer) of a recorded call; KeyError when it is not there,
        ReplayCorrupt when its bytes do not match the hash recorded beside them."""
        key = key_of(call, norm)
        with self._lock:
            hit = self._mem.get(key)
        if hit is not None:
            return key, hit[0], hit[1]
        base = self.root / "calls" / _safe(call)
        mpath = base / f"{key}.meta.json"
        if not mpath.exists():
            raise KeyError(key)
        try:
            meta = json.loads(mpath.read_bytes())
            data = (base / meta["file"]).read_bytes()
        except (OSError, ValueError, KeyError) as exc:
            raise ReplayCorrupt(f"replay: the record of {call} ({mpath}) is unreadable: {exc}") from None
        got = hashlib.sha256(data).hexdigest()
        if got != meta.get("sha256"):
            raise ReplayCorrupt(f"replay: the recorded answer of {call} ({base / meta['file']}) does not "
                                f"match its content hash (sha256 {got[:12]} != recorded "
                                f"{str(meta.get('sha256'))[:12]}): the record was changed after it was written")
        value = deserialize(meta["kind"], data)
        if len(data) <= _MEM_KEEP_BYTES:          # a big answer (the batch series) is read once, not held
            with self._lock:
                self._mem[key] = (meta["kind"], value)
        return key, meta["kind"], value

    def recorded_args(self, call: str, key_value) -> list:
        """The recorded `args` digests of `call` under one `key` (a merge-only miss's
        diagnosis: the file was recorded, with another call)."""
        out = []
        for m in sorted((self.root / "calls" / _safe(call)).glob("*.meta.json")):
            try:
                a = json.loads(m.read_bytes()).get("args") or {}
            except (OSError, ValueError):
                continue
            if a.get("key") == key_value:
                out.append(a.get("args"))
        return out


# --------------------------------------------------------------------------- #
# what steers a run besides its arguments: the environment, the user list dir
# --------------------------------------------------------------------------- #
#: what a record keeps of a secret-named PEAKY_* variable: that it was set, never its value or a hash of it
PRESENT = "<set; value not recorded>"
#: a word that, anywhere in a variable's name, says it holds a credential
_SECRET_ENV_WORDS = ("TOKEN", "SECRET", "PASS", "PWD", "KEY", "BEARER", "AUTH", "CRED", "COOKIE", "SESSION", "DSN",
                     "JWT", "SIGNATURE", "PRIVATE")
#: name parts that hold one of those words and are not credentials (PEAKY_PASSES, PEAKY_AUTHOR)
_NOT_SECRET_PARTS = frozenset(w + s for w in ("PASS", "PASSIVE", "BYPASS", "COMPASS", "PASSAGE", "AUTHOR",
                                             "KEYWORD", "KEYBOARD", "KEYFRAME", "MONKEY", "HOCKEY", "TURKEY",
                                             "COMPAT", "SPAT") for s in ("", "S", "ES") if w + s != "PASS")
#: a value holding URL user-info (scheme://user:password@host, user:password@host)
_VALUE_USERINFO = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s@]*@|^[^\s/:@]+:[^\s/@]*@", re.I)


def secret_env_name(name: str) -> bool:
    """Whether a variable's name says it holds a credential: past PEAKY_, and leaving out the
    name parts that only look like one (_NOT_SECRET_PARTS: PASSES, AUTHOR, KEYWORDS ...), the
    name holds TOKEN, SECRET, PASS, PWD, KEY, BEARER, AUTH, CRED, COOKIE, SESSION, DSN, JWT,
    SIGNATURE or PRIVATE anywhere (PEAKY_DBPASSWORD, PEAKY_MYPASSWD, PEAKY_APIKEYS), or a part
    of it is or ends in PAT (PEAKY_PAT, PEAKY_GHPAT; not PATH or PATTERN)."""
    parts = [p for p in str(name).upper().split("_") if p]
    if parts[:1] == ["PEAKY"]:
        parts = parts[1:]
    parts = [p for p in parts if p not in _NOT_SECRET_PARTS]
    return any(w in p for p in parts for w in _SECRET_ENV_WORDS) or \
        any(p.endswith(("PAT", "PATS")) for p in parts)


def _secret_env(name: str, value: str) -> bool:
    """A secret-named variable, or one whose value holds URL user-info or anything else the
    scrub would remove (a credential, a URL, a host, a JWT, a 'password=' item)."""
    v = str(value)
    return secret_env_name(name) or bool(_VALUE_USERINFO.search(v)) or scrub(v, env_hosts=False) != v.strip()


def steering_env(environ=None) -> dict:
    """The PEAKY_* variables in `environ` that can change what a run computes (all
    but OPS_ENV): {name: value}. A secret-named one (secret_env_name), or one whose value
    the scrub would change (URL user-info, a URL, a host, a token, a 'password=' item), by its
    presence only (PRESENT): a record never holds its value or a hash of it, and a replay
    compares only that it is set."""
    environ = os.environ if environ is None else environ
    out = {}
    for k, v in sorted(environ.items()):
        if k.startswith("PEAKY_") and k not in OPS_ENV:
            out[k] = PRESENT if _secret_env(k, v) else v
    return out


def _user_lists_dir() -> str:
    from peaky.lists import lock as LK
    return LK.user_lists_dir()


def lists_dir_state(d: str | None = None) -> dict:
    """{existed, files: {name: sha256}, bytes} of the user reference-list directory
    (`d`, default the one the run reads: $PEAKY_LISTS_DIR else the default)."""
    d = d or _user_lists_dir()
    if not os.path.isdir(d):
        return {"existed": False, "files": {}, "bytes": 0}
    files, total = {}, 0
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if os.path.isfile(p) and (n.endswith(".json") or n == "catalog.lock"):
            data = Path(p).read_bytes()
            files[n] = hashlib.sha256(data).hexdigest()
            total += len(data)
    return {"existed": True, "files": files, "bytes": total}


def _record_environment(st: Store) -> None:
    """Record the steering env and the user list dir (a copy of its files when small)."""
    st.put("input.env", {}, value={"steering": steering_env(),
                                   "lists_dir_env": os.environ.get("PEAKY_LISTS_DIR")})
    d = _user_lists_dir()
    state = lists_dir_state(d)
    state["copied"] = bool(state["existed"] and state["bytes"] <= _LISTS_COPY_MAX_BYTES)
    if state["copied"]:
        for n in state["files"]:
            st._write(f"{LISTS_SUBDIR}/{n}", Path(d, n).read_bytes())
    st.put("input.lists", {}, value=state)
    st.put("input.files", {}, value=_PENDING.get("files") or {})


def _recorded(st: Store, call: str):
    try:
        return st.get(call, {})[2]
    except KeyError:
        return None


def is_run_record(st: Store) -> bool:
    """Whether a run made the record (bind_run_dir), so its environment, lists, input
    files and arguments must be in it. Format 4: RECORD.json's `run` flag, under the
    header's own hash. Format 3 (no hash on the header): the flag, or any of the inputs only
    a run records. Format 2: always (only a run recorded the environment; a record without
    it replays under --lenient only). Format 1 recorded none."""
    fmt = st.format()
    if fmt == "peaky-replay/1":
        return False
    if fmt == "peaky-replay/2":
        return True
    if st.header().get("run"):
        return True
    return fmt == "peaky-replay/3" and any(_has(st, c) for c in ("input.run_args", "input.env", "input.lists",
                                                                   "input.files"))


def _has(st: Store, call: str) -> bool:
    return (st.root / "calls" / _safe(call) / f"{key_of(call, {})}.meta.json").exists()


def _require_environment(st: Store, lenient: bool | None = None) -> tuple:
    """(input.env, input.lists) of a run's record; ReplayCorrupt when one is missing (a
    format-2 record without them: unless `lenient`, default $PEAKY_REPLAY_LENIENT).
    (None, None) for a record no run made (a format-1 record, a test's record)."""
    if not is_run_record(st):
        return None, None
    env, lists = _recorded(st, "input.env"), _recorded(st, "input.lists")
    if not isinstance(env, dict) or not isinstance(lists, dict):
        if st.format() == "peaky-replay/2":
            if _truthy(os.environ.get(ENV_LENIENT)) if lenient is None else lenient:
                return None, None
            raise ReplayCorrupt(f"replay: {st.root} is a format-2 record without a recorded environment / "
                                "reference lists (calls/input.env, calls/input.lists): nothing checks that this "
                                "machine's PEAKY_* switches and user lists are the run's; --lenient replays it "
                                "with this machine's and says so")
        raise ReplayCorrupt(f"replay: {st.root} is a run's record ({st.format()}) without its recorded "
                            "environment / reference lists (calls/input.env, calls/input.lists): the record "
                            "was changed after it was written")
    return env, lists


def recorded_steering(record_dir: str) -> dict | None:
    """The steering PEAKY_* switches a run's record holds ({name: value}; a secret one as PRESENT), or None when the
    record holds no environment (a format-1 record, one no run made) or cannot be read (the replay's own checks say
    why when it connects)."""
    try:
        env, _lists = _require_environment(Store(os.path.abspath(os.path.expanduser(record_dir))), lenient=True)
    except Exception:  # noqa: BLE001 -- connect() reports a damaged record
        return None
    return dict(env.get("steering") or {}) if isinstance(env, dict) else None


def no_environment_note(st: Store) -> str:
    """The note a replay of a record without a recorded environment carries."""
    return (f"format-{st.format().rsplit('/', 1)[-1]} record without a recorded environment / reference lists; "
            "this machine's were used")


def _lists_diff(want: dict, now: dict) -> str:
    names = sorted(set(want) | set(now))
    return ", ".join(f"{n} {str(want.get(n, '-'))[:8]}->{str(now.get(n, '-'))[:8]}"
                     for n in names if want.get(n) != now.get(n))


def environment_differences(st: Store) -> list:
    """How this process's steering env and user list dir differ from the record's
    (empty when they match, or when no run made the record: a format-1 record).
    ReplayCorrupt when a run's record lacks them."""
    out = []
    env, lists = _require_environment(st)
    if isinstance(env, dict):
        want, now = env.get("steering") or {}, steering_env()
        for k in sorted(set(want) | set(now)):
            if want.get(k) == PRESENT and k in now:
                continue                          # a recorded secret: compared by presence only
            if want.get(k) != now.get(k):
                out.append(f"${k}: recorded {want.get(k)!r}, now {now.get(k)!r}")
    if isinstance(lists, dict):
        now = lists_dir_state()
        if (lists.get("files") or {}) != now["files"]:      # an empty dir reads as no dir
            out.append(f"user reference lists differ from the record's ({_user_lists_dir()}): "
                       f"{_lists_diff(lists.get('files') or {}, now['files'])}")
    return out


# --------------------------------------------------------------------------- #
# the cache guard: a replay never touches the global disk cache
# --------------------------------------------------------------------------- #
_GUARD: dict = {"roots": (), "installed": False}
_PATH_EVENTS = {"open": (0,), "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.listdir": (0,),
                "os.scandir": (0,), "os.chmod": (0,), "os.truncate": (0,), "os.utime": (0,),
                "shutil.rmtree": (0,), "os.rename": (0, 1), "os.link": (0, 1), "os.symlink": (0, 1),
                "sqlite3.connect": (0,), "os.chdir": (0,)}


def _refuse_cache_path(event, p) -> None:
    """ReplayCacheAccess when ``p`` is a path under a guarded root: the one check of the audit hook and of
    the parquet entry points (`_guard_parquet`). Anything that is not a path passes."""
    roots = _GUARD["roots"]
    if not roots:
        return
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    if not isinstance(p, (str, os.PathLike)):
        return
    try:
        a = os.path.realpath(os.fspath(p))           # a symlink alias of the cache is the cache
    except (TypeError, ValueError, OSError):
        return
    for r in roots:
        if a == r or a.startswith(r + os.sep):
            raise ReplayCacheAccess(f"replay: {event} on {a} -- a replay may not touch the global "
                                    f"disk cache {r}; the function reading it must be recorded "
                                    "(peaky/io/replay.py: recorded)")


def _audit(event, args):
    if not _GUARD["roots"]:
        return
    idx = _PATH_EVENTS.get(event)
    if idx is None:
        return
    for i in idx:
        _refuse_cache_path(event, args[i] if i < len(args) else None)


def _guard_parquet() -> None:
    """The parquet entry points, checked themselves. A parquet path may be opened in pyarrow's own file
    layer, which raises no ``open`` audit event (pandas hands the path over as it is), so the audit hook
    alone does not see a read or a write of the disk cache through them. Wrapped once per process, with
    the audit hook: `pandas.read_parquet`, `DataFrame.to_parquet`, and pyarrow.parquet's `read_table`,
    `write_table`, `read_schema`, `read_metadata` and `ParquetFile`. Without guarded roots every wrapper
    is a pass-through; a file object or a buffer is never a path and passes. Only a single path handed to
    one of these entry points is checked: a list of paths, a dataset, or a writer object opened another way
    is not (peaky's cache code uses none of them)."""
    if _GUARD.get("parquet"):
        return
    import functools
    import pandas as pd

    def checked(fn, event, pos, name):
        @functools.wraps(fn)
        def wrapped(*a, **k):
            _refuse_cache_path(event, a[pos] if len(a) > pos else k.get(name))
            return fn(*a, **k)
        return wrapped

    pd.read_parquet = checked(pd.read_parquet, "pandas.read_parquet", 0, "path")
    pd.DataFrame.to_parquet = checked(pd.DataFrame.to_parquet, "DataFrame.to_parquet", 1, "path")
    try:
        import pyarrow.parquet as pq
    except Exception:                                # no pyarrow: pandas has no parquet engine to guard
        pq = None
    if pq is not None:
        core = getattr(pq, "core", None)
        for nm, pos, kw in (("read_table", 0, "source"), ("write_table", 1, "where"),
                            ("read_schema", 0, "where"), ("read_metadata", 0, "where")):
            if callable(getattr(pq, nm, None)):
                w = checked(getattr(pq, nm), f"pyarrow.parquet.{nm}", pos, kw)
                setattr(pq, nm, w)
                if core is not None and callable(getattr(core, nm, None)):
                    setattr(core, nm, w)             # the defining module too: the wrapper still pickles by name
        pf = getattr(pq, "ParquetFile", None)
        if pf is not None:
            pf.__init__ = checked(pf.__init__, "pyarrow.parquet.ParquetFile", 1, "source")
    _GUARD["parquet"] = True


#: io_mascope.CACHE_ROOT's default (the guard goes up before io_mascope is imported)
DEFAULT_CACHE_ROOT = "~/.mascope-assign-cache"


def guard_cache(roots=None) -> tuple:
    """Refuse, from now on in this process, every open / listing / rename / removal
    under the global disk cache (io_mascope.CACHE_ROOT): a replay serves cached
    answers from its record, so any access there is a cache function that is not
    recorded. One audit hook per process; `reset()` lifts the refusal."""
    if roots is None:
        roots = {os.path.expanduser(DEFAULT_CACHE_ROOT)}
        IO = sys.modules.get("peaky.io.io_mascope")
        if IO is not None and getattr(IO, "CACHE_ROOT", None) is not None:
            roots.add(os.fspath(IO.CACHE_ROOT))
    _GUARD["roots"] = tuple(sorted({os.path.realpath(os.fspath(r)) for r in roots}))
    if not _GUARD["installed"]:
        sys.addaudithook(_audit)
        _GUARD["installed"] = True
    _guard_parquet()
    return _GUARD["roots"]


def _cache_generation():
    """Which replay a module-cache entry set now belongs to: the process's replay while it runs
    (its token's generation); "replay-env" under $PEAKY_REPLAY_DIR outside one (before it began, or
    after it ended); None when no replay is on."""
    tok = _PROC.get("replay")
    if tok is not None and tok["ended"] is None:
        return tok["gen"]
    return "replay-env" if replaying() else None


class ReplayGuardedCache(dict):
    """An io_mascope module cache (per-sample scoring, trend, isotope scoring, self-centre) under the
    cache guard. A replay empties it when it begins (_clear_module_caches); while a replay is on, an
    entry is served only if this replay put it there: one from before (a live read of this process,
    a recording's server data) is ReplayCacheAccess, as a read of the disk cache is, never a silent
    answer. Outside a replay it is a plain dict."""

    __slots__ = ("_name", "_gen")

    def __init__(self, name: str = "cache"):
        super().__init__()
        self._name = name
        self._gen: dict = {}

    def __reduce__(self):                     # pickled / copied: built again, then filled
        return (self.__class__, (self._name,), None, None, iter(dict.items(self)))

    def _check(self, k) -> None:
        cur = _cache_generation()
        if cur is not None and dict.__contains__(self, k) and self._gen.get(k) != cur:
            raise ReplayCacheAccess(f"replay: io_mascope.{self._name}[{k!r}] was filled before this replay began "
                                    "(a live read, or a recording, of this process): a replay serves only its "
                                    "record, and starts with this cache empty")

    def __setitem__(self, k, v):
        dict.__setitem__(self, k, v)
        self._gen[k] = _cache_generation()

    def __getitem__(self, k):
        self._check(k)
        return dict.__getitem__(self, k)

    def __contains__(self, k):
        self._check(k)
        return dict.__contains__(self, k)

    def get(self, k, default=None):
        self._check(k)
        return dict.get(self, k, default)

    def setdefault(self, k, default=None):
        if k not in self:
            self[k] = default
        return dict.__getitem__(self, k)

    def __delitem__(self, k):
        self._gen.pop(k, None)
        dict.__delitem__(self, k)

    def pop(self, k, *default):
        self._gen.pop(k, None)
        return dict.pop(self, k, *default)

    def clear(self):
        self._gen.clear()
        dict.clear(self)

    def update(self, *a, **kw):
        for k, v in dict(*a, **kw).items():
            self[k] = v


# --------------------------------------------------------------------------- #
# recording
# --------------------------------------------------------------------------- #
_LOCAL = threading.local()


def _suppressed() -> bool:
    return getattr(_LOCAL, "depth", 0) > 0


class _Suppress:
    """Inside a recorded io_mascope function (`recorded`) the client calls it makes
    are not recorded again: the function's own answer stands for them."""

    def __enter__(self):
        _LOCAL.depth = getattr(_LOCAL, "depth", 0) + 1

    def __exit__(self, *exc):
        _LOCAL.depth -= 1
        return False


def _is_data(v) -> bool:
    if isinstance(v, _DATA_TYPES):
        return True
    mod = type(v).__module__ or ""
    return mod.startswith(("pandas", "numpy"))


class _RecRun:
    """The one recording run of this process (_recording_run): its record's store, and whether it
    is still open. Every recording client and node holds the run that made it; once the run ends
    (finished, failed or stopped) what they read is written nowhere (_live)."""

    def __init__(self, spec: str, store: Store, entered: bool):
        self.spec = spec              # RECORD_AUTO, or the record DIR's absolute path
        self.store = store
        self.entered = entered        # begun by the run entry (capture_args), not by a connect() alone
        self.bound = False            # bind_run_dir ran: a failure from here on leaves a run's record
        self.ended: str | None = None  # how the run ended: finished / failed: ... / stopped: ...


def _live(run: "_RecRun"):
    """The store a recording client writes to: its run's, while that run is open and is this
    process's recording run; else None -- the answer is written nowhere."""
    if run.ended is None and _PROC.get("record") is run:
        return run.store
    return None


def _stale_read(path: str, *, attribute: bool = False):
    """A recording client read under a replay. A process that recorded never replays (one role per
    process): ReplayRefused, lenient or not, and the server is not asked."""
    run = _PROC.get("record")
    raise ReplayRefused(f"{ONE_ROLE_RECORDED}: {'the attribute' if attribute else 'the call'} {path} was read "
                        "through a recording client under $PEAKY_REPLAY_DIR"
                        + (f" (its run, into {run.store.root or 'an unbound `auto` record'}, "
                           f"{run.ended or 'is running'})" if run is not None else ""))


class _RecNode:
    """A proxy over one object of the real client (the client itself, a resource
    like `samples`): attribute reads are noted, calls are recorded -- into the record of the
    run that made it, while that run is open."""

    def __init__(self, real, path: str, run: "_RecRun"):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_run", run)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        path = f"{self._path}.{name}" if self._path else name
        if replaying():
            return _stale_read(path, attribute=True)
        st = _live(self._run)
        note = st.note_attr if st is not None else (lambda *a: None)
        try:
            v = getattr(self._real, name)
        except AttributeError:
            note(path, "missing")
            raise
        if callable(v) and not isinstance(v, type):
            note(path, "call")
            return _RecCall(v, path, self._run)
        if _is_data(v):
            note(path, "value", v)
            return v
        note(path, "namespace")
        return _RecNode(v, path, self._run)

    def __repr__(self):
        return f"<recording {self._path or 'client'} -> {self._run.store.root or '(unbound)'}>"


class _RecCall:
    def __init__(self, fn, call: str, run: "_RecRun"):
        self._fn, self._call, self._run = fn, call, run

    def __call__(self, *args, **kwargs):
        if replaying():
            return _stale_read(self._call)
        st = None if _suppressed() else _live(self._run)
        if st is None:
            return self._fn(*args, **kwargs)
        params = st.note_signature(self._call, self._fn)
        norm = normalize(params, args, kwargs)
        try:
            out = self._fn(*args, **kwargs)
        except Exception as exc:
            st.put(self._call, norm, error=exc)
            raise
        if not _is_data(out):
            key = st.put(self._call, norm, value=out, kind="resource")
            return _RecNode(out, f"{self._call}({key})", self._run)
        st.put(self._call, norm, value=out)
        return out


class RecordingClient(_RecNode):
    """The real client, with every answer written to its run's record (see the module note)."""

    def __init__(self, real, run: "_RecRun"):
        super().__init__(real, "", run)

    @property
    def record_dir(self):
        return self._run.store.root


# --------------------------------------------------------------------------- #
# replaying
# --------------------------------------------------------------------------- #
def _state_dir() -> Path | None:
    s = (os.environ.get(ENV_STATE) or "").strip()
    return Path(s) if s else None


class _Runtime:
    """The per-process state of one replay: the store, the mode and the counts.
    The state dir is read from the environment at each write, so a runtime made
    before the run created one ($PEAKY_REPLAY_STATE, bind_run_dir) still reports."""

    def __init__(self, root, *, lenient: bool = False):
        self.store = Store(root)
        self.lenient = bool(lenient)
        self.n_served = 0
        self.n_miss = 0
        self.misses: list = []
        self._unwritten: list = []    # misses before the run made its state dir (an env-route call check)
        self._lock = threading.Lock()
        self._since_flush = 0
        self.ended: str | None = None    # the replay run this runtime served has ended (_end_replay)
        # at exit only into a state dir that still exists: `peaky replay` removes its own
        # after the run, and an exit-time write must not create it again
        atexit.register(self.flush, create=False)

    def check_stop(self, call: str) -> None:
        if self.ended is not None:
            # a client kept from a replay that ended: never served again, lenient or not
            raise ReplayMiss(call, "", f"a client of a replay that ended ({self.ended}): a process replays one "
                                       "run; start a new process")
        st = _state_dir()
        flag = st / "STOP" if st is not None else None
        if not self.lenient and flag is not None and flag.exists():
            raise ReplayMiss(call, "", f"stopped: another process of this replay missed "
                                       f"({flag.read_text(errors='replace').strip()[:200]})")

    def served(self) -> None:
        with self._lock:
            self.n_served += 1
            self._since_flush += 1
            due = self._since_flush >= 200
        if due:
            self.flush()

    def miss(self, call: str, norm: dict, *, attribute: bool = False, why: str = ""):
        detail = why or json.dumps(norm, sort_keys=True, default=str)
        short = detail if len(detail) <= 300 else detail[:297] + "..."
        with self._lock:
            self.n_miss += 1
            if len(self.misses) < 200:
                self.misses.append({"call": call, "args": short})
        mode = "lenient" if self.lenient else "strict"
        print(f"[replay] MISS ({mode}) {call}({short})", file=sys.stderr, flush=True)
        st = _state_dir()
        if st is None:
            with self._lock:
                self._unwritten.append({"call": call, "args": short})
        if st is not None:
            try:
                st.mkdir(parents=True, exist_ok=True)
                with open(st / f"misses-{os.getpid()}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"call": call, "args": short}) + "\n")
                if not self.lenient:
                    (st / "STOP").write_text(f"{call}({short})")
            except OSError:
                pass
        if not self.lenient:
            run_dir = (os.environ.get(ENV_RUN_DIR) or "").strip()
            if run_dir and os.path.isdir(run_dir):
                try:
                    with open(os.path.join(run_dir, STOPPED_MARKER), "a", encoding="utf-8") as fh:
                        fh.write(f"strict replay stopped: no recorded answer for {call}({short})\n"
                                 "this run folder is incomplete\n")
                except OSError:
                    pass
        self.flush()
        if self.lenient:
            cls = ReplayMissAttribute if attribute else ReplayMissError
            raise cls(f"replay (lenient): no recorded answer for {call}", call, short)
        raise ReplayMiss(call, short, str(self.store.root))

    def flush(self, create: bool = True) -> None:
        st = _state_dir()
        if st is None or not (create or st.is_dir()):
            return
        with self._lock:
            self._since_flush = 0
            rec = {"pid": os.getpid(), "n_served": self.n_served, "n_miss": self.n_miss}
            unwritten, self._unwritten = self._unwritten, []
        try:
            st.mkdir(parents=True, exist_ok=True)
            if unwritten:
                with open(st / f"misses-{os.getpid()}.jsonl", "a", encoding="utf-8") as fh:
                    fh.write("".join(json.dumps(m) + "\n" for m in unwritten))
            p = st / f"counts-{os.getpid()}-{id(self):x}.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, p)
        except OSError:
            pass

    def serve(self, call: str, norm: dict):
        self.check_stop(call)                     # an ended replay's client too
        try:
            key, kind, value = self.store.get(call, norm)
        except KeyError:
            return self.miss(call, norm)
        self.served()
        if kind == "error":
            raise _rebuild_error(value)
        if kind == "resource":
            return _ReplayNode(f"{call}({key})", self)
        return _copy_out(value)


class _ReplayNode:
    """One path of the replayed client: an attribute read answers what the record
    says the live client's attribute was (one the recorded run never read is a
    miss), a call is served from the record."""

    def __init__(self, path: str, rt: _Runtime):
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_rt", rt)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        path = f"{self._path}.{name}" if self._path else name
        if self._rt.ended is not None:
            self._rt.check_stop(path)             # raises: an ended replay's client
        rec = self._rt.store.attr(path)
        kind = (rec or {}).get("kind")
        if kind == "missing":
            raise AttributeError(name)
        if kind == "value":
            return rec.get("value")
        if kind in ("call", "namespace"):
            return _ReplayNode(path, self._rt)
        self._rt.check_stop(path)
        why = ("a value the record does not keep" if kind == "withheld"
               else "an attribute the recorded run never read")
        return self._rt.miss(path, {}, attribute=True, why=why)

    def __call__(self, *args, **kwargs):
        call = self._path
        params = self._rt.store.signature(call)
        return self._rt.serve(call, normalize(params, args, kwargs))

    def __repr__(self):
        return f"<replay {self._path or 'client'} <- {self._rt.store.root}>"


class ReplayClient(_ReplayNode):
    """The client of a replay: every answer from the record dir, no connection."""

    def __init__(self, rt: _Runtime):
        super().__init__("", rt)

    @property
    def record_dir(self):
        return self._rt.store.root

    def stats(self) -> dict:
        rt = self._rt
        return {"n_served": rt.n_served, "n_miss": rt.n_miss, "misses": list(rt.misses)}


# --------------------------------------------------------------------------- #
# io_mascope functions in front of a disk cache
# --------------------------------------------------------------------------- #
_NO_DEFAULT = object()


def recorded(call: str, key, *, logs: bool = False, lenient_default=_NO_DEFAULT):
    """Decorator for an io_mascope function `fn(client, ...)` whose answer may come
    from a disk cache rather than the client: with a RecordingClient its answer
    (cached or fetched) is recorded under `call` and `key(client, *args, **kw)`,
    and the client calls it makes are not recorded again; with a ReplayClient the
    recorded answer is served and `fn` never runs (so a replay never reads the
    global cache); with any other client `fn` runs as it always did.

    `logs`: what `fn` said through its `log=` argument is recorded with the answer
    and said again on replay (a fingerprint's 'no document served (...)' reason).
    `lenient_default`: what a lenient miss answers instead of raising (a function
    that never raises into a batch, as fetch_axis_fingerprint)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(client, *args, **kwargs):
            if isinstance(client, ReplayClient):
                norm = {"key": canon(key(client, *args, **kwargs))}
                try:
                    out = client._rt.serve(call, norm)
                except ReplayMissError:
                    if lenient_default is _NO_DEFAULT:
                        raise
                    log = kwargs.get("log")
                    if callable(log):
                        log(f"[replay] lenient miss: {call} {norm['key']} answered as {lenient_default!r}")
                    return lenient_default
                if logs and isinstance(out, dict) and out.get("_replay_logged"):
                    log = kwargs.get("log")
                    for line in out.get("log") or []:
                        if callable(log):
                            log(line)
                    return out.get("value")
                return out
            if isinstance(client, RecordingClient) and replaying():
                return _stale_read(call)
            st = _live(client._run) if isinstance(client, RecordingClient) and not _suppressed() else None
            if st is not None:
                norm = {"key": canon(key(client, *args, **kwargs))}
                said: list = []
                if logs and callable(kwargs.get("log")):
                    real_log = kwargs["log"]

                    def tee(msg, _real=real_log):
                        said.append(str(msg))
                        return _real(msg)
                    kwargs = {**kwargs, "log": tee}
                try:
                    with _Suppress():
                        out = fn(client, *args, **kwargs)
                except Exception as exc:
                    st.put(call, norm, error=exc)
                    raise
                st.put(call, norm, value=({"_replay_logged": True, "value": out,
                                                      "log": [scrub(x) for x in said]} if logs else out))
                return out
            return fn(client, *args, **kwargs)
        return wrapper
    return deco


#: what of assign.run's result the batch reads back (assign_batch: the serial loop, _assign_one,
#: and the targeted path's search windows)
RESULT_KEYS = ("ledger", "plausibility_audit", "stats", "pattern_scoring", "pool_inputs", "search_windows")
#: assign.run arguments left out of a merge-only result's key: the log sink only
_RESULT_KEY_SKIP = frozenset({"log"})
#: assign.run arguments that name a place on disk (a checkout or a run folder may move): their
#: value enters the key as "<path>" (set or not); every other string enters as it is
_PATH_ARGS = frozenset({"checkpoint_dir"})
#: the fields of a reference list (reflists.ReferenceList) that name where it was read from, not what
#: it holds: left out of its content hash (no other dataclass's fields are)
_LIST_PATH_FIELDS = frozenset({"directory", "source_file"})


def _plain(x):
    """A value of a non-fixed-width column (strings, lists, structs) as exact JSON data."""
    if isinstance(x, float):
        return x if math.isfinite(x) else {"float": repr(x)}
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, (list, tuple)):
        return [_plain(y) for y in x]
    if isinstance(x, dict):
        return {"dict": [[_plain(k), _plain(v)] for k, v in x.items()]}
    if isinstance(x, (bytes, bytearray)):
        return {"bytes": bytes(x).hex()}
    if hasattr(x, "isoformat"):
        return {type(x).__name__: x.isoformat()}
    return {type(x).__name__: str(x)}


def _tagged(x):
    """A value of a column arrow cannot type (mixed objects): JSON data that keeps its python type."""
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return {"ndarray": [_tagged(y) for y in x.tolist()]}
        if isinstance(x, np.generic):
            x = x.item()
    except ImportError:                          # pragma: no cover
        pass
    if isinstance(x, (list, tuple)):
        return {type(x).__name__: [_tagged(y) for y in x]}
    if isinstance(x, float):
        return {"float": repr(x)}
    if x is None or isinstance(x, str):
        return x
    return {type(x).__name__: repr(x)}


def _name_tag(n) -> list:
    """A column / index name with its type: column 1 and column "1" are not one name."""
    try:
        import numpy as np
        if isinstance(n, np.generic):
            n = n.item()
    except ImportError:                          # pragma: no cover
        pass
    if n is None or isinstance(n, str):
        return ["s", n]
    if isinstance(n, bool):
        return ["b", n]
    if isinstance(n, int):
        return ["i", str(n)]
    return [type(n).__name__, repr(n)]


def _arrow_type_tag(t) -> str:
    # parquet may hand a string / binary / list column back as its large_ twin: one type
    return re.sub(r"\blarge_", "", str(t))


def _loosen_struct(t):
    """`t` with every integer field of a struct (nested too) read as float64: a column of dicts
    comes back from parquet with a struct field that holds nulls as float64."""
    import pyarrow as pa
    if pa.types.is_struct(t):
        return pa.struct([pa.field(f.name, pa.float64() if pa.types.is_integer(f.type) else _loosen_struct(f.type))
                          for f in t])
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return pa.list_(_loosen_struct(t.value_type))
    return t


def _digest_arrow(h, arr) -> None:
    import numpy as np
    import pyarrow as pa
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    t = arr.type
    if "struct<" in str(t):
        loose = _loosen_struct(t)
        if loose != t:
            arr = arr.cast(loose, safe=False)
            t = arr.type
    h.update(b"T" + _arrow_type_tag(t).encode() + b"#" + str(len(arr)).encode())
    if pa.types.is_dictionary(t):
        _digest_arrow(h, arr.dictionary)
        _digest_arrow(h, arr.indices.cast(pa.int64()))
        return
    if arr.null_count:
        h.update(b"N" + np.packbits(arr.is_null().to_numpy(zero_copy_only=False)).tobytes())
    fixed = pa.types.is_boolean(t) or pa.types.is_integer(t) or pa.types.is_floating(t)
    if pa.types.is_temporal(t) and t.bit_width in (32, 64):
        arr = arr.view(pa.int64() if t.bit_width == 64 else pa.int32())     # exact: the stored integers
        fixed = True
    if fixed:
        if arr.null_count:
            arr = arr.fill_null(pa.scalar(False if pa.types.is_boolean(arr.type) else 0, arr.type))
        v = arr.to_numpy(zero_copy_only=False)
        if v.dtype.kind == "f":
            v = np.where(np.isnan(v), np.nan, v)                            # one NaN, whatever its payload
        h.update(b"V" + np.ascontiguousarray(v).tobytes())
    else:
        h.update(b"J" + json.dumps(_plain(arr.to_pylist()), separators=(",", ":")).encode())


def _pandas_dtype_tag(dtype) -> str:
    """What of a column's pandas dtype parquet keeps beyond its arrow type (the pandas metadata):
    a nullable integer / float / boolean (Int64 is not int64) and the NA string dtype (string is
    not str). Empty for every other dtype: its arrow type says it all (an object column of
    strings and a str column both read back as str)."""
    import pandas as pd
    if isinstance(dtype, pd.StringDtype):
        return "string" if dtype.na_value is pd.NA else ""
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and not isinstance(dtype, pd.CategoricalDtype) \
            and getattr(dtype, "kind", "") in ("i", "u", "f", "b"):
        return str(dtype)
    return ""


def _digest_column(h, col) -> None:
    """One column (or index level) as parquet would store it: its arrow type and values, and what
    the pandas metadata keeps of its dtype (_pandas_dtype_tag)."""
    import pyarrow as pa
    tag = _pandas_dtype_tag(col.dtype)
    if tag:
        h.update(b"D" + tag.encode())
    try:
        arr = pa.Array.from_pandas(col)
    except (pa.ArrowException, TypeError, ValueError):
        # a column arrow cannot type (mixed python objects): parquet cannot store it either, so
        # no worker reads it back; by python type and value
        h.update(b"P" + str(col.dtype).encode() + b"#" + str(len(col)).encode())
        h.update(json.dumps([_tagged(x) for x in col.tolist()], separators=(",", ":")).encode())
        return
    if col.dtype == object and pa.types.is_integer(arr.type) and arr.null_count:
        # an object column of ints with None: parquet stores int64 with nulls, and pandas reads
        # that back as float64 with NaN -- the digest reads it as the worker will
        arr = arr.cast(pa.float64())
    _digest_arrow(h, arr)


def frame_digest(df) -> str:
    """A content digest of a frame / series / array: the column and index names with their
    types, and per column (and index level) its type and exact values as parquet would store
    them (an int64 is not a float64, a naive time is not a UTC one, a category's order
    counts), plus the frame's attrs. Normalised only where a parquet round trip changes the
    frame -- the serial path hands assign.run the frame, a worker its re-read of
    _batch_ts.parquet, and both must give one digest: a string / list column comes back as
    its large_ twin, a list as an array, an object column of floats -- or of ints with None --
    as float64 (None as NaN), a RangeIndex as its integers, and None and NaN in a column of
    strings are both stored as null. So an object column of ints with None and a float64 column
    of the same numbers with NaN give ONE digest: parquet reads both back as that float64 column,
    and the digest must not change over the round trip (a merge-only result recorded on the
    serial path is served to a --jobs worker reading _batch_ts.parquet, and the other way round).
    Computed on every call (never cached by object: a frame changed in place is another
    frame)."""
    import numpy as np
    import pandas as pd
    h = hashlib.sha256()
    if isinstance(df, np.ndarray):
        h.update(b"ndarray" + str(df.dtype).encode() + str(df.shape).encode())
        if df.dtype.kind in "biufcmM":
            v = np.ascontiguousarray(df)
            if v.dtype.kind == "f":
                v = np.where(np.isnan(v), np.nan, v)
            h.update(v.tobytes())
        else:
            h.update(json.dumps([_tagged(x) for x in df.ravel().tolist()]).encode())
        return h.hexdigest()[:24]
    frame = df.to_frame() if isinstance(df, pd.Series) else df
    h.update(json.dumps({"columns": [_name_tag(c) for c in frame.columns],
                         "index": [_name_tag(n) for n in frame.index.names], "rows": len(frame)}).encode())
    for i in range(frame.index.nlevels):
        h.update(b"I")
        _digest_column(h, pd.Series(frame.index.get_level_values(i), copy=False).reset_index(drop=True))
    for j in range(frame.shape[1]):
        h.update(b"C")
        _digest_column(h, frame.iloc[:, j].reset_index(drop=True))
    h.update(_attrs_bytes(getattr(df, "attrs", {}) or {}))
    return h.hexdigest()[:24]


def _attrs_bytes(attrs: dict) -> bytes:
    """A frame's attrs as parquet keeps them: pandas writes them as JSON and reads that back
    (a tuple comes back a list, an int key a string; 2 and 2.0 stay apart). attrs JSON cannot
    hold (a frame in them) parquet drops: those are hashed whole (_digest_canon), so a record
    made by the serial path, which hands assign.run the frame with them, misses under --jobs
    (whose workers read them back empty) rather than being served for another frame."""
    if not attrs:
        return b"{}"
    try:
        back = json.loads(json.dumps(attrs))
        return b"J" + json.dumps(back, sort_keys=True, separators=(",", ":")).encode()
    except (TypeError, ValueError):
        return b"U" + json.dumps(_digest_canon(attrs), sort_keys=True, separators=(",", ":")).encode()


def _digest_canon(v):
    """canon() for a merge-only key, exact where canon() is loose: a number keeps its type
    (2 is not 2.0, -0.0 is not 0.0, True is not 1), a mapping's keys keep theirs (1 is not
    "1"), a function is named by its module, name and code; no place on disk (a Path, the
    fields of a reference list that name where it was read from: a checkout or a list
    directory may move), a reference list as what it holds (id, data version, full content
    hash), a table by its content digest. A string is kept as it is: only a path argument's
    value is blanked (_call_digest, _PATH_ARGS)."""
    try:
        import numpy as np
        import pandas as pd
        if isinstance(v, (pd.DataFrame, pd.Series, np.ndarray)):
            return {"frame": frame_digest(v)}
        if isinstance(v, np.generic):
            v = v.item()
    except ImportError:                          # pragma: no cover
        pass
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return {"int": str(int(v))}
    if isinstance(v, float):
        return {"float": repr(v)}
    if isinstance(v, Path):
        return "<path>"
    if type(v).__name__ == "ReferenceList" and dataclasses.is_dataclass(v):
        return {"list": [str(v.id), str(getattr(v, "data_version", "")), list_content_sha256(v)]}
    if isinstance(v, dict):
        items = [[_name_tag(k), _digest_canon(x)] for k, x in v.items()]
        return {"map": sorted(items, key=lambda kv: json.dumps(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_digest_canon(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((_digest_canon(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True))
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {"dataclass": type(v).__qualname__,
                "fields": {f.name: _digest_canon(getattr(v, f.name, None)) for f in dataclasses.fields(v)}}
    if inspect.isfunction(v) or inspect.ismethod(v):
        code = getattr(v, "__code__", None)
        return {"function": f"{v.__module__}.{v.__qualname__}",
                "code": hashlib.sha256(code.co_code).hexdigest()[:16] if code is not None else None,
                "consts": [c if isinstance(c, (int, float, str, bool, type(None))) else type(c).__name__
                           for c in getattr(code, "co_consts", ())]}
    if hasattr(v, "as_dict") and callable(v.as_dict):
        try:
            return {"as_dict": type(v).__qualname__, "value": _digest_canon(v.as_dict())}
        except Exception:                        # noqa: BLE001 -- not describable: by repr below
            pass
    return canon(v)


def list_content_sha256(L) -> str:
    """sha256 of everything a reference list (reflists.ReferenceList) holds -- its species,
    radicals, conditions and names, and its polarity, contexts, scope, always-active flag,
    roles, pin state, provenance -- but where it was read from (`directory`, `source_file`):
    the list in a merge-only key and in the lists record a replay compares (`content_sha256`)."""
    body = {f.name: _digest_canon(getattr(L, f.name, None)) for f in dataclasses.fields(L)
            if f.name not in _LIST_PATH_FIELDS}
    return _sha_json({"dataclass": type(L).__qualname__, "fields": body})


def _unreadable(exc: BaseException) -> dict:
    """What a merge-only key holds for a state input that could not be read: a value no other
    key holds (a fresh nonce), so a call whose input cannot be digested is a miss -- never served
    on the inputs that could be read."""
    import uuid
    return {"unreadable": type(exc).__name__, "nonce": uuid.uuid4().hex}


_ABSENT = object()


def _state_inputs(sample_id) -> dict:
    """The process state assign.run reads that the batch sets, not passed as an
    argument: the batch's m/z-axis correction of this sample and its edge carry, a
    scoring centre / isotope scoring it inherited (a stand-in), the batch's banded S/N
    verdict registered for it (io_mascope.batch_snr_verdict: the admission brightness
    and the scoring snapshot's S/N path read it) and the one a stand-in inherits with
    its measured sample's snapshot (io_mascope._inherited_batch_verdict), and the
    reagent profiles a --reagent-config added. An input that cannot be read is not
    left out: it enters as a value no key matches (_unreadable). A verdict enters only
    when there is one, so a key without any is the key it was before the verdict
    existed."""
    out: dict = {}
    IO = sys.modules.get("peaky.io.io_mascope")

    def put(name, read):
        try:
            v = read()
            if v is not _ABSENT:
                out[name] = _digest_canon(v)
        except Exception as exc:                 # noqa: BLE001 -- not readable: the call misses
            out[name] = _unreadable(exc)
    if IO is not None:
        sid = str(sample_id)
        put("axis", lambda: IO.axis_correction(sid))
        put("edge_carry", lambda: IO.axis_edge_carry(sid))
        if sid in getattr(IO, "_SCORING_TREND_INHERITED", ()):
            put("trend", lambda: IO._SCORING_TREND.get(sid))
        if sid in getattr(IO, "_ISO_SCORING_INHERITED", ()):
            put("iso_scoring", lambda: IO._ISO_SCORING.get(sid))

        def batch_snr():
            v = IO.batch_snr_verdict(sid)
            return _ABSENT if v is None else v

        def batch_snr_inherited():
            if sid not in getattr(IO, "_OFFLINE", {}):
                return _ABSENT
            v = IO._inherited_batch_verdict(IO._OFFLINE_SCORING.get(sid))
            return _ABSENT if v is None else v
        put("batch_snr", batch_snr)
        put("batch_snr_inherited", batch_snr_inherited)
    P = sys.modules.get("peaky.chem.profiles")
    if P is not None and hasattr(P, "registry_extras"):
        def extras():
            prof, alias = P.registry_extras()
            return {"profiles": {k: repr(v) for k, v in prof.items()}, "aliases": sorted(alias)}
        put("reagent_extras", extras)
    # the batch's HC0 worker state (halclusters.replay_state: the targets before the associated-line test,
    # the associated and held ones, the switches), only when one target existed before it: a batch with
    # none keys as before
    HCm = sys.modules.get("peaky.batch.halclusters")
    if HCm is not None and hasattr(HCm, "replay_state"):
        def halc():
            v = HCm.replay_state()
            return _ABSENT if v is None else v
        put("halclusters", halc)
    return out


def _call_digest(sample_id, args: tuple, kwargs: dict) -> str:
    """sha256 of what an assign.run call is handed: its arguments (the cfg, the
    context, the adducts, the target windows, the reference lists as id / version /
    content hash, the width model, the occurrence table and the series by their
    content) and the process state it reads (_state_inputs). No path is in it, so a
    record made in one checkout replays from another."""
    a = [_digest_canon(x) for x in args]
    kw = {k: ("<path>" if k in _PATH_ARGS and v is not None else _digest_canon(v))
          for k, v in kwargs.items() if k not in _RESULT_KEY_SKIP}
    return _sha_json({"args": a, "kwargs": kw, "state": _state_inputs(sample_id)})[:24]


_LEGACY_SAID: dict = {}


def legacy_merge_note(st: Store) -> str | None:
    """The note a (lenient) merge-only replay of an older record carries: format 1 keyed a
    file's result by its sample id, format 2 by a digest holding the recording checkout's
    paths, format 3 by a digest that read a reference list by id / version / species hash
    and a table loosely, format 4 by a digest that read a nullable dtype as its numpy twin;
    all are served by sample id, the call's arguments unchecked."""
    fmt = st.format()
    if fmt == "peaky-replay/1":
        return "format-1 record: file results served by sample id, arguments unchecked"
    if fmt == "peaky-replay/2":
        return ("format-2 record: file results served by sample id, arguments unchecked (its keys carry "
                "the recording checkout's paths)")
    if fmt == "peaky-replay/3":
        return ("format-3 record: file results served by sample id, arguments unchecked (its keys read a "
                "reference list by id / version / species hash and a table without its dtypes)")
    if fmt == "peaky-replay/4":
        return ("format-4 record: file results served by sample id, arguments unchecked (its keys read a "
                "nullable dtype as its numpy twin and 2 as 2.0)")
    return None


def legacy_merge_refusal(st: Store) -> str:
    """Why a strict merge-only replay refuses an older record."""
    return (f"{st.root} is a {st.format()} record: its file results cannot be checked against the call's "
            "arguments, so a strict merge-only replay cannot promise the recorded run's outputs. --lenient "
            "serves them by sample id and says so in batch_summary.json['replay']['notes']")


def recorded_result(call: str):
    """Decorator for assign.run(sample_id, ...): while recording, the part of its
    result the batch reads back (RESULT_KEYS: the file's ledger as the run
    returned it -- before the batch's pooled tier calibration, the merge and the
    post-merge rewrite of per_file/ -- its stats, plausibility audit, scoring
    record, pooled-calibration inputs and search windows) is kept in the record,
    gzipped, keyed by sample id AND a digest of the call's arguments; a MERGE-ONLY
    replay ($PEAKY_REPLAY_MERGE_ONLY) serves it instead of assigning the file
    again, and a call whose arguments changed misses. A sample handed in as a table
    (`peaks=`: an offline or trace-first sample) is always computed."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(sample_id, *args, **kwargs):
            if kwargs.get("peaks") is not None:
                return fn(sample_id, *args, **kwargs)
            norm = None
            if _truthy(os.environ.get(ENV_MERGE_ONLY)) and (os.environ.get(ENV_REPLAY) or "").strip():
                rt = replay_client_from_env()._rt
                legacy = legacy_merge_note(rt.store)
                if legacy:
                    if not rt.lenient:
                        raise ReplayRefused(legacy_merge_refusal(rt.store))
                    if not _LEGACY_SAID.get("merge"):
                        _LEGACY_SAID["merge"] = True
                        print(f"[replay] {legacy}", file=sys.stderr, flush=True)
                    if rt.store.format() == "peaky-replay/1":
                        return rt.serve(call, {"key": str(sample_id)})
                    had = rt.store.recorded_args(call, str(sample_id))
                    if len(had) != 1:
                        rt.check_stop(call)
                        return rt.miss(call, {"key": str(sample_id)},
                                       why=f"{sample_id}: {len(had)} recorded results in a format-2 record")
                    return rt.serve(call, {"key": str(sample_id), "args": had[0]})
                norm = {"key": str(sample_id), "args": _call_digest(sample_id, args, kwargs)}
                try:
                    rt.store.get(call, norm)
                except KeyError:
                    had = rt.store.recorded_args(call, str(sample_id))
                    why = (f"{norm} -- this file was recorded with other arguments {had}: the call "
                           "changed since the recording" if had else json.dumps(norm, sort_keys=True))
                    rt.check_stop(call)
                    return rt.miss(call, norm, why=why)
                return rt.serve(call, norm)
            run = None
            if recording_requested():
                run = _recording_run()            # RecordExists once this process's run has ended
                # the arguments as the call is MADE: assign.run stamps the cfg it is handed
                norm = {"key": str(sample_id), "args": _call_digest(sample_id, args, kwargs)}
            out = fn(sample_id, *args, **kwargs)
            st = _live(run) if run is not None else None
            if norm is not None and st is not None and isinstance(out, dict):
                st.put(call, norm, value={k: out[k] for k in RESULT_KEYS if k in out}, compress=True)
            return out
        return wrapper
    return deco


# --------------------------------------------------------------------------- #
# activation (io_mascope.connect, pipeline.run_batch, provenance.record_run)
# --------------------------------------------------------------------------- #
_RUNTIMES: dict = {}
_PENDING: dict = {}          # "args": the run's arguments (capture_args); "files": their input files' digests
_SESSION: dict = {}          # what `peaky replay` adds to the replay marker (source run, notes ...)
_OWN_STATE: dict = {}        # a state dir bind_run_dir created (removed by finish_run)
#: the process's runs. "record": its one recording run (_RecRun), open or ended -- a process records
#: at most one run; "replay": its one replay ({"owner", "entered", "ended", "key", "gen"}; owner
#: "replay_run", "entry" -- run_batch under $PEAKY_REPLAY_DIR -- or "connect", a connect() outside any
#: run) -- and replays at most one, on every route. ONE ROLE PER PROCESS: a process that recorded
#: never replays and one that replayed never records. Kept once ended, so a later attempt is refused
#: (RecordExists / ReplayRefused) rather than sharing state with the run before it. Only _reset_process_state_for_tests() clears them.
_PROC: dict = {}
_GLOBAL_LOCK = threading.Lock()
ONE_RUN = "a process records one run; start a new process"
ONE_REPLAY = "a process replays one run; start a new process"
ONE_ROLE_RECORDED = "a process that recorded does not replay; start a new process"
ONE_ROLE_REPLAYED = "a process that replayed does not record; start a new process"
_TOKEN_GEN = itertools.count(1)


def _role_refusal_recorded(run: "_RecRun") -> "ReplayRefused":
    return ReplayRefused(f"{ONE_ROLE_RECORDED}: this process recorded (into "
                         f"{run.store.root or 'an unbound `auto` record'}; it {run.ended or 'is running'}). "
                         "A replay serves only its record, so it runs in a process that never held a recording "
                         "client or the server data one read")


def _role_refusal_replayed(tok: dict) -> "RecordExists":
    return RecordExists(f"{ONE_ROLE_REPLAYED}: this process replayed ({tok['owner']}; "
                        f"{tok['ended'] or 'running'}). Record in a process of its own")


def _clear_module_caches() -> None:
    """A replay starts with io_mascope's per-sample module caches (scoring, trend, isotope scoring,
    self-centre) empty: whatever an earlier live read of this process left there is not the record's.
    What the replay fills them with afterwards is its own (ReplayGuardedCache)."""
    IO = sys.modules.get("peaky.io.io_mascope")
    clear = getattr(IO, "clear_replay_caches", None)
    if callable(clear):
        clear()


def _new_replay(owner: str) -> dict:
    """This process's one replay begins (under _GLOBAL_LOCK): its token, and empty module caches."""
    tok = _PROC["replay"] = {"owner": owner, "entered": owner == "entry", "ended": None, "key": None,
                             "gen": next(_TOKEN_GEN)}
    _clear_module_caches()
    return tok


def _one_replay_refusal(tok: dict, extra: str = "") -> "ReplayRefused":
    how = tok["ended"] or "running"
    via = {"connect": "a connect() replay", "entry": "a run_batch replay", "replay_run": "`peaky replay`"}
    return ReplayRefused(f"{ONE_REPLAY}: this process already ran a replay ({via.get(tok['owner'], tok['owner'])}"
                         f"{' of ' + str(tok['key'][0]) if tok.get('key') else ''}; {how}){extra}. `peaky replay` "
                         "starts one process per replay; from Python run each replay in its own process")


def _truthy(v) -> bool:
    return str(v or "").strip().lower() in ("1", "true", "yes", "on")


def replaying() -> bool:
    """True when $PEAKY_REPLAY_DIR switches this process to a record."""
    return bool((os.environ.get(ENV_REPLAY) or "").strip())


def replay_client_from_env():
    """A ReplayClient when $PEAKY_REPLAY_DIR is set (io_mascope.connect returns it
    and reads no .env), else None. The first one of a process checks the record's
    format and the steering environment / user list dir against the record's (a
    difference is a miss), and turns on the cache guard.

    It is part of the process's one replay: inside a run replay (run_batch, `peaky replay`) that run's;
    outside any run, a connect() begins the process's replay itself (owner "connect"), and a later
    run replay is refused, as is a connect() to another record or mode, or one after the replay
    ended (ReplayRefused) -- so no count of one replay leaks into another. A process that recorded
    is refused (ReplayRefused): one role per process."""
    root = (os.environ.get(ENV_REPLAY) or "").strip()
    if not root:
        return None
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isfile(os.path.join(root, "RECORD.json")):
        raise RuntimeError(f"${ENV_REPLAY}={root} holds no record (no RECORD.json)")
    lenient = _truthy(os.environ.get(ENV_LENIENT))
    k = (root, lenient)
    created = False
    with _GLOBAL_LOCK:
        run = _PROC.get("record")
        if run is not None:
            raise _role_refusal_recorded(run)
        tok = _PROC.get("replay")
        if tok is not None and tok["ended"] is not None:
            raise _one_replay_refusal(tok, ": its clients serve nothing more and a connect() starts no other")
        if tok is not None and tok.get("key") not in (None, k):
            raise _one_replay_refusal(tok, f": not {root} ({'lenient' if lenient else 'strict'}) as well")
        rt = _RUNTIMES.get(k)
        fresh = rt is None
        if fresh:
            if tok is None:
                tok = _new_replay("connect")
                created = True
            rt = _RUNTIMES[k] = _Runtime(root, lenient=lenient)
        tok["key"] = k
    if fresh:
        try:
            rt.store.format()
            failed = rt.store.header().get("failed")
            if failed:
                raise ReplayRefused(f"{root} holds the answers of a run that failed before its run folder existed "
                                    f"({failed}): no replay is served them, lenient or not")
        except BaseException:
            with _GLOBAL_LOCK:                    # refused before it served anything: the process is not spent
                _RUNTIMES.pop(k, None)
                if created and _PROC.get("replay") is tok:
                    _PROC.pop("replay", None)
                elif tok.get("key") == k:
                    tok["key"] = None
            raise
        guard_cache()
        diffs = environment_differences(rt.store)
        if diffs:
            rt.check_stop("environment")
            try:
                rt.miss("environment", {}, why="; ".join(diffs))
            except ReplayMissError:
                pass                              # lenient: counted, said, and the run goes on
    return ReplayClient(rt)


def recording_requested() -> bool:
    """Recording is OFF unless $PEAKY_RECORD_DIR is set (and no replay is on)."""
    return bool((os.environ.get(ENV_RECORD) or "").strip()) and not replaying()


def record_session() -> str:
    """This recording's session id ($PEAKY_RECORD_SESSION, made on first use; spawned
    workers inherit it): what RECORD.json names, so a worker adds to its run's record and
    a later run cannot."""
    sid = (os.environ.get(ENV_RECORD_SESSION) or "").strip()
    if not sid:
        import uuid
        sid = os.environ[ENV_RECORD_SESSION] = f"{os.getpid()}-{uuid.uuid4().hex}"
    return sid


def check_record_dir(root) -> None:
    """RecordExists when `root` already holds a record another recording made (a RECORD.json
    naming another session, or none), or record files with no RECORD.json."""
    p = os.path.join(os.path.abspath(os.path.expanduser(os.fspath(root))), "RECORD.json")
    if not os.path.exists(p):
        stray = [d for d in ("calls", "signatures", "attrs") if os.path.isdir(os.path.join(os.path.dirname(p), d))]
        if stray:
            raise RecordExists(f"{os.path.dirname(p)} holds record files ({', '.join(stray)}/) but no RECORD.json: "
                               "they are some other recording's, never added to -- record into a new DIR (or "
                               "`--record` with no DIR: the run folder's replay/)")
        return
    try:
        rec = json.loads(Path(p).read_bytes())
    except (OSError, ValueError):
        rec = {}
    mine = (os.environ.get(ENV_RECORD_SESSION) or "").strip()
    if not mine or rec.get("session") != mine:
        raise RecordExists(f"{os.path.dirname(p)} already holds a record (RECORD.json, made "
                           f"{rec.get('created_utc') or 'at an unknown time'}): a record is written by one run "
                           "only -- record into a new DIR (or `--record` with no DIR: the run folder's replay/)")


def _refuse_finished_record(root: str, *, run_flag: bool = True) -> None:
    """RecordExists when the record at `root` holds a failed run's answers (RECORD.json `failed`),
    or -- `run_flag`, as a run starts -- a run already made it (the run flag): a child that inherits
    $PEAKY_RECORD_SESSION does not start a second run in its parent's record. (Its pool workers,
    which add to the run in progress, connect with `run_flag` off.)"""
    p = os.path.join(root, "RECORD.json")
    if not os.path.exists(p):
        return
    try:
        head = json.loads(Path(p).read_bytes())
        run, failed = bool(head.get("run")), head.get("failed")
    except (OSError, ValueError, AttributeError):
        run, failed = True, None                  # a header that cannot be read is no place to add to
    if failed:
        raise RecordExists(f"{root} holds the answers of a run that failed before its run folder existed "
                           f"({failed}): a later run never records next to them -- record into a new DIR "
                           "(or `--record` with no DIR: the run folder's replay/)")
    if run and run_flag:
        raise RecordExists(f"{root} already holds a run's record: a record is written by one run only -- "
                           "record into a new DIR (or `--record` with no DIR: the run folder's replay/)")


def _one_run_refusal(run: "_RecRun") -> RecordExists:
    where = run.store.root or "an unbound `auto` record"
    return RecordExists(f"{ONE_RUN}: this process already recorded a run (into {where}; it {run.ended or 'is running'}). "
                        "The peaky CLI starts one process per run; from Python (an SDK script, a notebook, "
                        "a server) run each recorded batch in its own process")


def _recording_run(*, entry: bool = False) -> _RecRun:
    """This process's recording run, begun on its first use ($PEAKY_RECORD_DIR: `auto` -- an
    unbound store, bound by bind_run_dir -- or a DIR, checked: check_record_dir, and as a run
    starts _refuse_finished_record). A process records AT MOST ONE run: once it has ended
    (finished, failed or stopped), any attempt to record again -- a run starting, a connect(), a
    recorded assign.run -- is RecordExists. `entry`: called by the run entry (capture_args): a run
    already entered in this process is refused too; one a connect() began is adopted: run_batch
    enters that same run, so what the client read BEFORE run_batch (an SDK script's own reads) and
    what it reads during it are in run_batch's record -- under `auto` buffered until bind_run_dir
    writes them into the run folder's replay/ (docs/REPLAY.md, "A client made before the run is
    adopted"). A process that replayed records nothing (RecordExists: one role per process)."""
    spec = (os.environ.get(ENV_RECORD) or "").strip()
    with _GLOBAL_LOCK:
        tok = _PROC.get("replay")
        if tok is not None:
            raise _role_refusal_replayed(tok)     # one role per process
        run = _PROC.get("record")
        if run is not None:
            if run.ended is not None or (entry and run.entered):
                raise _one_run_refusal(run)
            if entry:
                run.entered = True
            return run
        if spec != RECORD_AUTO:
            spec = os.path.abspath(os.path.expanduser(spec))
            check_record_dir(spec)
            _refuse_finished_record(spec, run_flag=entry)
        record_session()
        run = _PROC["record"] = _RecRun(spec, Store(None if spec == RECORD_AUTO else spec), entry)
        return run


def _end_run(run: _RecRun, how: str) -> None:
    """The recording run ends (`finished`, `failed: ...`, `stopped: ...`): no client or node of it
    writes again (_live), and no later run of this process records (_recording_run). Its record
    takes no more writes from ANY process: its store is ended here (a call in flight now writes
    nothing when it returns), and RECORD.json gains `ended` = `how`, under the header's hash, which
    every store re-checks at write time (Store._refused: a child started after the run ended, a
    worker still reading, adds nothing). One that did not finish before its run folder existed
    leaves nothing for anyone: its pending arguments are dropped, under `auto` its buffer is never
    written, and a DIR that holds its files says so in RECORD.json (`failed` as well): a later run
    into it, from any process, is refused (RecordExists) and so is a replay of it, lenient or not
    (ReplayRefused)."""
    with _GLOBAL_LOCK:
        if run.ended is not None:
            return
        run.ended = how
        early = not run.bound and how != "finished"
        if early:
            _PENDING.pop("args", None)
            _PENDING.pop("files", None)
    st = run.store
    st.end(how)
    if st.root is None:
        return                                    # `auto`, never bound: nothing was written anywhere
    try:
        if not st._exists("RECORD.json"):
            return                                # nothing recorded: the DIR is as it was
        head = st.header()
        upd = {"ended": how}
        if early and run.spec != RECORD_AUTO and not head.get("run"):
            upd["failed"] = f"{how} before bind_run_dir"
        st._write("RECORD.json", _checked_json({**head, **upd}))
    except (OSError, ReplayCorrupt):
        pass                                      # not readable: _refuse_finished_record refuses it


def _begin_replay(owner: str) -> dict | None:
    """This process's replay run begins (`owner`: "replay_run", or "entry" -- run_batch under
    $PEAKY_REPLAY_DIR). A process replays AT MOST ONE run, on every route: ReplayRefused for any later
    one, whether the first finished or not, and after a connect() replay outside any run (the
    runtimes, their counts, the state dir and the replay marker are per process); and a process that
    recorded never replays. run_batch inside replay_run enters replay_run's own; returns the new
    token, or None when it entered one. A new replay starts with empty module caches."""
    with _GLOBAL_LOCK:
        run = _PROC.get("record")
        if run is not None:
            raise _role_refusal_recorded(run)
        tok = _PROC.get("replay")
        if tok is None:
            return _new_replay(owner)
        if owner == "entry" and tok["owner"] == "replay_run" and not tok["entered"] and tok["ended"] is None:
            tok["entered"] = True
            return None
    raise _one_replay_refusal(tok)


def _end_replay(tok: dict, how: str) -> None:
    """The replay run ends: its runtimes serve nothing more (a client kept from it misses)."""
    with _GLOBAL_LOCK:
        if tok["ended"] is not None:
            return
        tok["ended"] = how
        for rt in _RUNTIMES.values():
            rt.ended = how
        _RUNTIMES.clear()


def maybe_record(client):
    """`client` wrapped in a RecordingClient when $PEAKY_RECORD_DIR is set, else
    `client` itself (recording is off by default)."""
    if not recording_requested() or client is None or isinstance(client, (RecordingClient, ReplayClient)):
        return client
    return RecordingClient(client, _recording_run())      # RecordExists once this process's run ended


def capture_args(fn):
    """Decorator for the run entry point (pipeline.run_batch): while recording is
    on, the keyword arguments it is called with are kept, as they were GIVEN (a
    deep copy: the run stamps its cfg as it goes), for `bind_run_dir` to write into
    the record (`peaky replay` calls it again with them). The call is this process's one
    recording run (or its one replay run): a second is refused before it reads anything, and
    the run ends when the call returns or raises (finished / failed / stopped: _end_run)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        run = tok = None
        how = "finished"
        try:
            if replaying():
                tok = _begin_replay("entry")      # ReplayRefused: this process already replayed a run
                _PENDING["args"] = {"fn": f"{fn.__module__}.{fn.__qualname__}",
                                    "kwargs": {k: kwargs.get(k) for k in PATH_INPUT_ARGS if k in kwargs}}
                if "source_run" not in _SESSION:  # `peaky replay` built the call from the record itself
                    check_run_arguments(fn, args, kwargs)
            elif recording_requested():
                run = _recording_run(entry=True)  # RecordExists: this process already recorded a run
                kept = {}
                for k, v in kwargs.items():
                    if k in ("ts", "log"):
                        kept[k] = v
                        continue
                    try:
                        kept[k] = copy.deepcopy(v)
                    except Exception:            # noqa: BLE001 -- kept as is; bind_run_dir may drop it
                        kept[k] = v
                _PENDING["args"] = {"fn": f"{fn.__module__}.{fn.__qualname__}", "kwargs": kept}
            return fn(*args, **kwargs)
        except Exception as exc:
            how = f"failed: {type(exc).__name__}"
            raise
        except BaseException as exc:
            how = f"stopped: {type(exc).__name__}"
            raise
        finally:
            if run is not None:
                _end_run(run, how)
            if tok is not None:
                _end_replay(tok, how)
    return wrapper


#: run_batch arguments an env-route replay does not compare with the recorded ones: where the run
#: writes and how it is carried out (the process count, the PDF), the log sink, the run's time
#: stamp, and the files read by path (compared by content: input.files)
RUN_ARGS_NOT_COMPARED = frozenset({"log", "when", "base_out", "n_jobs", "do_report"}) | _PATH_ARGS


def _frame_of(ts):
    if isinstance(ts, (str, os.PathLike)):
        import pandas as pd
        return pd.read_parquet(os.path.expanduser(os.fspath(ts)))
    return ts


def check_run_arguments(fn, args: tuple, kwargs: dict) -> None:
    """An env-route replay ($PEAKY_REPLAY_DIR=<record> peaky batch ...): the call `fn` is made with
    is compared with the record's run arguments (input.run_args), each bound to `fn`'s defaults,
    all but RUN_ARGS_NOT_COMPARED and the files read by path; the series by its content. A
    difference, or a record that keeps no run arguments, is a miss (strict: the replay stops;
    lenient: counted and said). A record without a recorded environment (format 1) is refused
    unless lenient: nothing would check the switches and lists the call runs under."""
    rt = replay_client_from_env()._rt
    st = rt.store
    if not rt.lenient and _require_environment(st)[0] is None:
        raise ReplayRefused(f"{st.root} is a {st.format()} record without a recorded environment / reference "
                            "lists: a strict replay cannot run under the recorded switches. --lenient runs it "
                            "under this machine's and says so")
    rec = load_run_args(st.root)
    if rec is None:
        rt.check_stop("run arguments")
        try:
            rt.miss("run arguments", {}, why="the record keeps no run arguments: the call cannot be checked")
        except ReplayMissError:
            pass                                  # lenient: counted, said, and the run goes on
        return
    sig = inspect.signature(fn)
    var_kw = next((p.name for p in sig.parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD), None)

    def bound(a, kw):
        b = sig.bind_partial(*a, **kw)
        b.apply_defaults()
        out = dict(b.arguments)
        if var_kw and isinstance(out.get(var_kw), dict):
            # a file-input argument the call takes through **kwargs (run_batch's `corroborate`) is compared
            # on its own, by _input_arg_shape: not by its paths inside the catch-all
            extra = dict(out[var_kw])
            for k in PATH_INPUT_ARGS:
                if k in extra and k not in out:
                    out[k] = extra.pop(k)
            out[var_kw] = extra
        return out
    try:
        want, now = bound((), rec.get("kwargs") or {}), bound(args, kwargs)
    except TypeError as exc:
        want, now = {"record": str(exc)}, {}
    skip = RUN_ARGS_NOT_COMPARED | set(rec.get("dropped") or [])
    diffs, shown = [], {}
    for k in sorted(set(want) | set(now)):
        if k in skip:
            continue
        a, b = want.get(k), now.get(k)
        if k == "ts" and (a is not None or b is not None):
            same = a is not None and b is not None and frame_digest(_frame_of(a)) == frame_digest(_frame_of(b))
        elif k in PATH_INPUT_ARGS:
            # a file read by path: its place is not compared (its content is: input.files, bind_run_dir);
            # anything else it is given as (a set of formulas, a frame) is compared by value
            shown[k] = (_input_arg_shape(a), _input_arg_shape(b))
            same = _sha_json(shown[k][0]) == _sha_json(shown[k][1])
        else:
            same = _digest_canon(a) == _digest_canon(b)
        if not same:
            diffs.append(k)
    if rec.get("dropped"):
        print(f"[replay] recorded run arguments that could not be kept are not compared: {rec['dropped']}",
              file=sys.stderr, flush=True)
    if diffs:
        def show(v):
            r = repr(v)
            return r if len(r) <= 80 else r[:77] + "..."
        def pair(k):
            return shown.get(k) or (want.get(k), now.get(k))
        why = "; ".join(f"{k}: recorded {show(pair(k)[0])}, now {show(pair(k)[1])}" for k in diffs)
        rt.check_stop("run arguments")
        try:
            rt.miss("run arguments", {}, why=f"the call's arguments are not the recorded run's: {why}")
        except ReplayMissError:
            pass


def _render(v):
    if _json_exact(v):
        return v
    if isinstance(v, (list, tuple)):
        return [_render(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _render(x) for k, x in v.items()}
    return {"repr": re.sub(r" at 0x[0-9a-f]+", "", repr(v))[:2000]}


#: run_batch arguments that name files the run reads by path (their content is hashed into the record)
PATH_INPUT_ARGS = ("tier_calibration", "config", "corroborate")


def _file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _path_digest(p) -> str:
    """sha256 of a file the run reads, or of every regular file under a directory (by its
    relative path and content, linked subdirs read through once; a record dir inside it -- a
    dir holding RECORD.json, the source run's own replay/ -- left out); 'missing' when there is
    none."""
    p = os.path.expanduser(os.fspath(p))
    if os.path.isfile(p):
        return _file_sha(p)
    if os.path.isdir(p):
        h = hashlib.sha256()
        seen = {os.path.realpath(p)}
        # a linked subdir is read through (evidence.resolve_source reads through it), once
        for dirpath, dirnames, filenames in os.walk(p, followlinks=True):
            keep = []
            for d in sorted(dirnames):
                full = os.path.join(dirpath, d)
                real = os.path.realpath(full)
                if os.path.isfile(os.path.join(full, "RECORD.json")) or real in seen:
                    continue
                seen.add(real)
                keep.append(d)
            dirnames[:] = keep
            for n in sorted(filenames):
                f = os.path.join(dirpath, n)
                if os.path.isfile(f):                  # a link to a file by what it reads
                    h.update(os.path.relpath(f, p).encode() + b"\0")
                    h.update(_file_sha(f).encode())
        return h.hexdigest()
    return "missing"


def _is_path(x) -> bool:
    return isinstance(x, (str, os.PathLike))


def _input_paths(v) -> list:
    """The paths a file-input argument names, in the order given: a path, or a list / tuple holding
    paths (a `corroborate` list may hold frames too); a set is formulas (assign_batch.run), no path."""
    if _is_path(v):
        return [v]
    if isinstance(v, (list, tuple)):
        return [x for x in v if _is_path(x)]
    return []


def _input_arg_shape(v):
    """A file-input argument (PATH_INPUT_ARGS) as the run-argument check compares it: each path as
    '<path>' (where a file is is not compared; what it holds is, by input.files), every other form
    by value -- a set of formulas by its formulas, a frame by its content (_digest_canon). None and
    an empty list / tuple / set are one form, no source (assign_batch reads them alike)."""
    if v is None or (isinstance(v, (list, tuple, set, frozenset)) and not v):
        return None
    if _is_path(v):
        return "<path>"
    if isinstance(v, (set, frozenset)):
        return {"formulas": sorted(str(x) for x in v)}
    if isinstance(v, (list, tuple)):
        return [_input_arg_shape(x) for x in v]
    return _digest_canon(v)


def input_files(kwargs: dict) -> dict:
    """{argument: [content digest per path, in the order given]} of the files a run's
    arguments name (PATH_INPUT_ARGS); paths themselves left out (they move). What is not a
    path (a set of formulas, a frame) is no file: the run-argument check compares it by value."""
    out = {}
    for k in PATH_INPUT_ARGS:
        v = (kwargs or {}).get(k)
        if not v:
            continue
        paths = _input_paths(v)
        if paths:
            out[k] = [_path_digest(x) for x in paths]
    return out


_FINISHED: set = set()
#: a replay's state dir names the process that owns it, so a later replay can tell a dead one's
_OWNER_FILE = "OWNER.json"
_STATE_PREFIX = "peaky-replay-state-"
_SIGNAL: dict = {}           # the SIGTERM handler bind_run_dir put up: {"previous": handler, "runs": [run dirs]}


def _mark_stopped(run_dir: str, why: str) -> bool:
    try:
        if os.path.isdir(run_dir) and not os.path.exists(os.path.join(run_dir, STOPPED_MARKER)):
            with open(os.path.join(run_dir, STOPPED_MARKER), "a", encoding="utf-8") as fh:
                fh.write(f"replay stopped before it finished ({why})\nthis run folder is incomplete\n")
            return True
    except OSError:
        pass
    return False


def _abort_cleanup(run_dir: str, why: str = "an error ended the run") -> None:
    """At exit, a replay whose run never reached finish_run: its run folder is marked
    incomplete and the state dir the run made is removed."""
    if run_dir in _FINISHED:
        return
    _mark_stopped(run_dir, why)
    own = _OWN_STATE.pop("dir", None)
    if own:
        shutil.rmtree(own, ignore_errors=True)


def _proc_start(pid: int):
    """The process's start time (Linux: /proc/<pid>/stat field 22), or None: with the pid,
    it tells a process from a later one that reuses its pid."""
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="ascii", errors="replace") as fh:
            return int(fh.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid: int, start) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError, ValueError, TypeError):
        return True
    now = _proc_start(pid)
    return start is None or now is None or now == start


def _pid_namespace() -> str | None:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _write_owner(state: str, run_dir: str | None = None) -> None:
    """state/OWNER.json: this process (pid, start time, pid namespace) and the run folder it replays into."""
    try:
        p = Path(state) / _OWNER_FILE
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "start": _proc_start(os.getpid()), "pidns": _pid_namespace(),
                                   "run_dir": run_dir}))
        os.replace(tmp, p)
    except OSError:
        pass


def reap_dead_replays(tmpdir: str | None = None, log=None) -> list:
    """What a replay killed by SIGKILL (or the out-of-memory killer, or a MemoryMax stop)
    left: a state dir whose owner is no longer running, in `tmpdir` (default: this process's
    temp dir, and /tmp and /var/tmp). Its run folder gets REPLAY_STOPPED.txt and the state dir
    is removed. Returns the run folders marked. A SIGKILL cannot be caught; this is how it is
    found, at the next start. A state dir made in another pid namespace (its pid means nothing
    here), or under a temp dir this process does not look in (a unit's PrivateTmp, another
    $TMPDIR), is not seen."""
    roots = [Path(tmpdir)] if tmpdir else [Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp")]
    out = []
    cands, seen = [], set()
    for root in roots:
        try:
            for d in sorted(root.glob(_STATE_PREFIX + "*")):
                real = os.path.realpath(d)
                if real not in seen:
                    seen.add(real)
                    cands.append(d)
        except OSError:
            continue
    ns = _pid_namespace()
    for d in cands:
        try:
            own = json.loads((d / _OWNER_FILE).read_text())
        except (OSError, ValueError):
            continue                              # not a state dir that names its owner: not touched
        if not isinstance(own, dict) or own.get("pid") is None:
            continue
        if own.get("pidns") and ns and own["pidns"] != ns:
            continue                              # another pid namespace: its pid cannot be checked here
        if _alive(own["pid"], own.get("start")):
            continue
        _end_orphaned_workers(d)
        rd = own.get("run_dir")
        if rd and _mark_stopped(rd, "its process was killed (SIGKILL, or out of memory); found by a later "
                                    "replay"):
            out.append(rd)
            if callable(log):
                log(f"[replay] a replay killed before it finished left {rd}: marked {STOPPED_MARKER}")
        shutil.rmtree(d, ignore_errors=True)
    return out


_WORKERS_DIR = "workers"


def _end_orphaned_workers(state: Path) -> list:
    """The pool workers a dead replay's state dir names (workers/<pid>.json, pool_worker_init)
    that still run -- the same process: its pid AND start time match -- are killed. A worker
    tied to its parent (PR_SET_PDEATHSIG) is gone already; this ends one that was not (another
    platform, a worker started before the tie). Returns the pids killed."""
    import signal
    out = []
    try:
        entries = sorted((state / _WORKERS_DIR).glob("*.json"))
    except OSError:
        return out
    for f in entries:
        try:
            w = json.loads(f.read_text())
            pid, start = int(w["pid"]), w.get("start")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if start is None or pid == os.getpid() or _proc_start(pid) != start:
            continue                              # not provably the worker: another process has the pid
        try:
            os.kill(pid, signal.SIGKILL)
            out.append(pid)
        except OSError:
            pass
    return out


def pool_worker_init() -> None:
    """Called first in a batch pool worker (assign_batch._worker_init): the worker dies with
    its parent. On Linux the kernel sends it SIGKILL when the parent dies (PR_SET_PDEATHSIG),
    a SIGKILL of the parent included; elsewhere (or if prctl fails) a daemon thread checks the
    parent pid every second. A worker whose parent is already gone exits at once. In a replay
    the worker also names itself in the state dir (workers/<pid>.json), so the next start's
    reaping can end it should it outlive its parent all the same. Called in a process that is
    no multiprocessing child (a test calling the initializer in place), it does nothing."""
    import signal
    try:
        import multiprocessing as mp
        pp = mp.parent_process()
    except Exception:                            # noqa: BLE001 -- no multiprocessing here
        pp = None
    if pp is None or pp.pid is None:
        return                                    # not a pool worker: nothing to tie
    parent = pp.pid
    tied = False
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            tied = libc.prctl(1, int(signal.SIGKILL), 0, 0, 0) == 0        # 1 = PR_SET_PDEATHSIG
        except Exception:                        # noqa: BLE001 -- no prctl: the watch below
            tied = False
    if os.getppid() != parent:
        os._exit(1)                               # the parent died before the tie was made
    if not tied:
        def watch(ppid=parent):
            while True:
                time.sleep(1.0)
                if os.getppid() != ppid:
                    os._exit(1)
        threading.Thread(target=watch, name="peaky-parent-watch", daemon=True).start()
    st = _state_dir()
    if st is not None and st.is_dir():
        try:
            (st / _WORKERS_DIR).mkdir(exist_ok=True)
            p = st / _WORKERS_DIR / f"{os.getpid()}.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"pid": os.getpid(), "start": _proc_start(os.getpid()),
                                       "parent": parent}))
            os.replace(tmp, p)
        except OSError:
            pass


#: the default-fatal signals a replay catches (over the default action only): its run folder is
#: marked incomplete and its state dir removed before the process dies of the signal
CAUGHT_SIGNALS = ("SIGTERM", "SIGHUP")


def _on_sigterm(signum, frame):                   # noqa: ARG001 -- the signal handler's signature
    """SIGTERM (systemctl stop, a kill) or SIGHUP (the terminal closed): mark the replay's run
    folder incomplete and remove the state dir this process owns, then die of the signal as
    before (put up only over the default action)."""
    import signal
    try:
        name = signal.Signals(signum).name
    except ValueError:
        name = f"signal {signum}"
    _stop_children()
    for rd in list(_SIGNAL.get("runs") or []):
        _abort_cleanup(rd, f"stopped by {name}")
    for own in list(_SIGNAL.get("states") or []):     # a state dir made before the run folder existed
        shutil.rmtree(own, ignore_errors=True)
    st = _state_dir()
    try:
        if st is not None and json.loads((st / _OWNER_FILE).read_text()).get("pid") == os.getpid():
            shutil.rmtree(st, ignore_errors=True)
    except (OSError, ValueError):
        pass
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _stop_children() -> None:
    """Stop this process's multiprocessing children (a --jobs replay's pool workers): a parent
    that dies of SIGTERM alone would leave them orphaned, blocked on a queue no one reads."""
    try:
        import multiprocessing as mp
        kids = mp.active_children()
    except Exception:                            # noqa: BLE001 -- no children to stop
        return
    for p in kids:
        try:
            p.terminate()
        except Exception:                        # noqa: BLE001
            pass
    deadline = time.monotonic() + 5.0
    for p in kids:
        try:
            p.join(max(0.0, deadline - time.monotonic()))
            if p.is_alive():
                p.kill()
                p.join(1.0)
        except Exception:                        # noqa: BLE001
            pass


def _catch_sigterm(run_dir: str | None, state: str | None = None) -> None:
    """Put up the handler of CAUGHT_SIGNALS (each over its default action only) for the replay
    into `run_dir` (None: before the run folder exists) and the state dir `state` this process
    made."""
    import signal
    _SIGNAL.setdefault("runs", [])
    _SIGNAL.setdefault("states", [])
    if run_dir is not None and run_dir not in _SIGNAL["runs"]:
        _SIGNAL["runs"].append(run_dir)
    if state is not None and state not in _SIGNAL["states"]:
        _SIGNAL["states"].append(state)
    if "previous" in _SIGNAL or threading.current_thread() is not threading.main_thread():
        return
    _SIGNAL["previous"] = {}
    for name in CAUGHT_SIGNALS:
        sig = getattr(signal, name, None)
        if sig is None:
            continue                              # not on this platform
        try:
            if signal.getsignal(sig) is not signal.SIG_DFL:
                continue                          # the process handles it itself: left to it
            _SIGNAL["previous"][sig] = signal.signal(sig, _on_sigterm)
        except (ValueError, OSError):             # not the main thread / no signals here
            pass


def _release_sigterm() -> None:
    import signal
    for sig, prev in (_SIGNAL.get("previous") or {}).items():
        try:
            if signal.getsignal(sig) is _on_sigterm:
                signal.signal(sig, prev)
        except (ValueError, OSError, TypeError):
            pass
    _SIGNAL.clear()


def bind_run_dir(run_dir: str, log=print):
    """Called by pipeline.run_batch once the run folder exists.

    Recording: `auto` makes the record dir <run_dir>/replay/, writes there what was
    recorded before the folder existed, and sets $PEAKY_RECORD_DIR to it so every
    later connect() -- the spawned workers' included -- records there too; either
    way the run's arguments (capture_args), its steering environment and the user
    list dir are written into the record. Returns the record dir.

    Replaying: a state dir is made when none is given (so every process of this run
    reports its counts and misses, whatever route started it) and the run folder is
    named for a strict stop's marker. Returns the record dir. Else: nothing."""
    if replaying():
        guard_cache()
        reap_dead_replays(log=log)
        if not (os.environ.get(ENV_STATE) or "").strip():
            st = tempfile.mkdtemp(prefix=_STATE_PREFIX)
            os.environ[ENV_STATE] = st
            _OWN_STATE["dir"] = st
        run_dir = os.path.abspath(run_dir)
        os.environ[ENV_RUN_DIR] = run_dir
        _write_owner(os.environ[ENV_STATE], run_dir)
        atexit.register(_abort_cleanup, run_dir)
        _catch_sigterm(run_dir)
        rt = replay_client_from_env()._rt
        if is_run_record(rt.store) and rt.store.format() not in ("peaky-replay/1", "peaky-replay/2"):
            want = _recorded(rt.store, "input.files")       # format 3 on: the files read by path
            if not isinstance(want, dict):
                raise ReplayCorrupt(f"replay: {rt.store.root} is a run's record without calls/input.files")
            now = input_files((_PENDING.pop("args", None) or {}).get("kwargs") or {})
            if want != now:
                diff = "; ".join(f"{k}: recorded {want.get(k)}, now {now.get(k)}"
                                 for k in sorted(set(want) | set(now)) if want.get(k) != now.get(k))
                rt.check_stop("input files")
                try:
                    rt.miss("input files", {}, why=f"files the run reads by path changed: {diff}")
                except ReplayMissError:
                    pass                          # lenient: counted, said, and the run goes on
        return rt.store.root and str(rt.store.root)
    if not recording_requested():
        return None
    run = _recording_run()
    if run.bound:
        raise _one_run_refusal(run)               # a second run folder for this process's one run
    st = run.store
    if run.spec == RECORD_AUTO:
        root = os.path.abspath(os.path.join(run_dir, RUN_SUBDIR))
        st.bind(root)
        os.environ[ENV_RECORD] = root             # the spawned workers record there too
    else:
        root = run.spec
        if st._exists("RECORD.json") and st.header().get("run"):
            # a child inheriting the session binding a DIR its parent's run made
            raise RecordExists(f"{root} already holds a run's record: a record is written by one run only -- "
                               "record into a new DIR (or `--record` with no DIR: the run folder's replay/)")
    st._header()
    st.mark_run()                                 # a run made this record: its env / lists / args are in it
    run.bound = True                              # a failure from here on leaves a run's record (marked run)
    _PENDING["files"] = input_files(((_PENDING.get("args") or {}).get("kwargs")) or {})
    _record_environment(st)
    pend = _PENDING.pop("args", None)
    if pend is not None:
        kw = dict(pend["kwargs"])
        kw.pop("log", None)
        ts = kw.get("ts")
        if ts is not None:
            import pandas as pd
            frame = pd.read_parquet(os.path.expanduser(ts)) if isinstance(ts, str) else ts
            st.put("input.ts", {}, value=frame)
            kw["ts"] = {"replay_input": "input.ts", "given_as": ts if isinstance(ts, str) else "DataFrame"}
        dropped = []
        for k in list(kw):
            try:
                pickle.dumps(kw[k], protocol=4)
            except Exception:                    # noqa: BLE001 -- an argument that cannot be kept
                dropped.append(k)
                kw.pop(k)
        st.put("input.run_args", {}, value={"fn": pend["fn"], "kwargs": kw, "dropped": dropped})
        st._write("run_args.json", json.dumps(
            {"fn": pend["fn"], "kwargs": _render(kw), "dropped": dropped,
             "note": "readable copy (holds local paths); `peaky replay` reads the pickled answer "
                     "calls/input.run_args"},
            indent=1, default=str).encode())
    log(f"[replay] recording server answers into {root}")
    return root


def load_run_args(root) -> dict | None:
    """The run's arguments as recorded ({fn, kwargs, dropped}), the series given as
    a frame put back in place of its marker; None when the record has none."""
    st = Store(root)
    try:
        _, _, rec = st.get("input.run_args", {})
    except KeyError:
        return None
    rec = dict(rec)
    kw = dict(rec.get("kwargs") or {})
    ts = kw.get("ts")
    if isinstance(ts, dict) and ts.get("replay_input"):
        _, _, frame = st.get(ts["replay_input"], {})
        kw["ts"] = frame
    rec["kwargs"] = kw
    return rec


def collect_stats(state) -> dict:
    """{n_served, n_miss, misses} summed over every process that wrote into the
    replay's state dir."""
    out = {"n_served": 0, "n_miss": 0, "misses": []}
    p = Path(state)
    if not p.is_dir():
        return out
    for f in sorted(p.glob("counts-*.json")):
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out["n_served"] += int(rec.get("n_served") or 0)
        out["n_miss"] += int(rec.get("n_miss") or 0)
    for f in sorted(p.glob("misses-*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            try:
                out["misses"].append(json.loads(line))
            except ValueError:
                continue
    return out


def flush_all() -> None:
    """Write this process's replay counts now (the parent, before collect_stats)."""
    for rt in list(_RUNTIMES.values()):
        rt.flush()


def _lists_key(lists) -> list:
    """The activated lists as a replay compares them: id, version and the full content hash."""
    return sorted((str(x.get("id")), str(x.get("version")), str(x.get("content_sha256")))
                  for x in (lists or []) if isinstance(x, dict))


def _lists_comparison(source, replayed) -> tuple:
    """(match, differ, note) of the source run's activated lists against the replay's. A source
    run whose lists record holds no full content hash (made before it was recorded) cannot be
    checked: not a match, and said."""
    want, got = _lists_key(source), _lists_key(replayed)
    if any(isinstance(x, dict) and not x.get("content_sha256") for x in (source or [])):
        return (False, {"source": want, "replay": got, "why": "no content hash in the source run's lists record"},
                "the source run's lists record holds no full content hash (id / version / species hash only): "
                "the reference lists cannot be compared in full; not a match")
    if want != got:
        return False, {"source": want, "replay": got}, None
    return True, None, None


def finish_run(run_dir: str, log=print) -> dict | None:
    """Called by provenance.record_run, the run's last stage. Replaying (any
    route): the counts and misses of every process are summed, the reference lists
    the run activated are compared with the source run's when known, and
    batch_summary.json gains `replay`; returns the marker the run manifest and the
    registry row carry. Recording: returns {role: record, record_dir}. Else None."""
    if replaying():
        flush_all()
        st = _state_dir()
        if st is not None and st.is_dir():
            stats = collect_stats(st)
        else:
            stats = {"n_served": sum(r.n_served for r in _RUNTIMES.values()),
                     "n_miss": sum(r.n_miss for r in _RUNTIMES.values()),
                     "misses": [m for r in _RUNTIMES.values() for m in r.misses]}
        path = os.path.join(run_dir, "batch_summary.json")
        try:
            with open(path, encoding="utf-8") as fh:
                summ = json.load(fh)
        except (OSError, ValueError):
            summ = None
        merge_only = _truthy(os.environ.get(ENV_MERGE_ONLY))
        notes = list(_SESSION.get("notes") or [])
        try:
            st_ = Store(os.path.abspath(os.path.expanduser(os.environ[ENV_REPLAY])))
            legacy = legacy_merge_note(st_) if merge_only else None
            if legacy and legacy not in notes:
                notes.append(legacy)
            if _require_environment(st_)[0] is None and no_environment_note(st_) not in notes:
                notes.append(no_environment_note(st_))
            cn = code_note(st_.header(), merge_only)
            if cn and cn not in notes:
                notes.append(cn)
                print(f"[replay] {cn}", file=sys.stderr, flush=True)
        except ReplayCorrupt:
            pass
        compared = None
        if "source_lists" in _SESSION and summ is not None:
            compared = _lists_comparison(_SESSION["source_lists"], summ.get("lists"))
            if compared[2] and compared[2] not in notes:
                notes.append(compared[2])
        block = {"role": "replay", "mode": "lenient" if _truthy(os.environ.get(ENV_LENIENT)) else "strict",
                 "merge_only": merge_only,
                 "record_dir": os.path.abspath(os.path.expanduser(os.environ[ENV_REPLAY])),
                 "source_run": _SESSION.get("source_run"),
                 "n_served": stats["n_served"], "n_miss": stats["n_miss"], "misses": stats["misses"][:200],
                 "samples": _SESSION.get("samples"), "notes": notes}
        if compared is not None:
            block["lists_match"] = compared[0]
            if compared[1]:
                block["lists_differ"] = compared[1]
                print(f"[replay] the reference lists differ from the source run's (or cannot be compared): "
                      f"{compared[1]}", file=sys.stderr, flush=True)
        if summ is not None:
            summ["replay"] = block
            with open(path, "w") as fh:
                json.dump(summ, fh, indent=2, default=str)
        log(f"[replay] {block['mode']}: {block['n_served']} recorded answers served, {block['n_miss']} missed")
        own = _OWN_STATE.pop("dir", None)
        if own:
            shutil.rmtree(own, ignore_errors=True)
            if os.environ.get(ENV_STATE) == own:
                os.environ.pop(ENV_STATE, None)
        marker = {k: block[k] for k in ("role", "mode", "merge_only", "record_dir", "source_run",
                                        "n_served", "n_miss") if block.get(k) is not None}
        if notes:
            marker["notes"] = notes
        if block.get("lists_differ"):
            marker["lists_match"] = False
        return marker
    run = _PROC.get("record")
    if run is not None and run.ended is None:
        _end_run(run, "finished")                 # the run is done: nothing more is written into its record
        return {"role": "record", "record_dir": str(run.store.root) if run.store.root is not None else None}
    if recording_requested():
        spec = os.environ[ENV_RECORD].strip()     # a run that recorded nothing
        return {"role": "record",
                "record_dir": None if spec == RECORD_AUTO else os.path.abspath(os.path.expanduser(spec))}
    return None


def confirm_finished(run_dir: str) -> None:
    """Called by provenance.record_run once the run manifest and the registry row are written:
    only now is a replay's run folder finished (no marker at exit, the SIGTERM handler lifted)."""
    if replaying():
        _FINISHED.add(os.path.abspath(run_dir))
        _release_sigterm()


def fail_run(run_dir: str, why: str) -> None:
    """A replay whose outcome could not be written in full after finish_run (the manifest or the
    registry row): its batch_summary.json['replay'] says it stopped, and the folder is marked."""
    run_dir = os.path.abspath(run_dir)
    _FINISHED.discard(run_dir)
    path = os.path.join(run_dir, "batch_summary.json")
    try:
        with open(path, encoding="utf-8") as fh:
            summ = json.load(fh)
        if isinstance(summ, dict) and isinstance(summ.get("replay"), dict):
            summ["replay"]["stopped"] = why
            with open(path, "w") as fh:
                json.dump(summ, fh, indent=2, default=str)
    except (OSError, ValueError):
        pass
    _mark_stopped(run_dir, why)


def _reset_process_state_for_tests() -> None:
    """TESTS ONLY (the test fixtures; never the CLI, never a run): make this process as new -- its
    recording run and its replay run ended and forgotten (a client either made stays spent), every
    runtime and pending argument dropped, the session id and the cache guard lifted. A real
    process records one run and replays one; a new run is a new process."""
    with _GLOBAL_LOCK:
        run, tok = _PROC.pop("record", None), _PROC.pop("replay", None)
        if run is not None and run.ended is None:
            run.ended = "reset (tests)"
        if tok is not None and tok["ended"] is None:
            tok["ended"] = "reset (tests)"
        for rt in _RUNTIMES.values():
            rt.ended = rt.ended or "reset (tests)"
        _RUNTIMES.clear()
        _PENDING.clear()
        _SESSION.clear()
        _OWN_STATE.clear()
        _GUARD["roots"] = ()
    os.environ.pop(ENV_RECORD_SESSION, None)
    _release_sigterm()


# --------------------------------------------------------------------------- #
# `peaky replay <run_dir>`
# --------------------------------------------------------------------------- #
def _read_json(path) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def rebuild_run_args(manifest: dict, summary: dict) -> dict:
    """The batch arguments a run's own records state, for a record that holds no
    `input.run_args` (lenient replays only): the batch / dataset / reagent of
    run_manifest's `input`, a PassConfig from its `config` (the fields it can carry
    back: a value recorded as a repr is left at the default), and from
    batch_summary the selection's stop knobs, whether the residual / episode stages
    ran, the mass-axis mode, the episode evidence's mode and trace-first.
    Approximate by construction."""
    from peaky.assignment.passes import PassConfig
    inp = manifest.get("input") or {}
    kw: dict = {"batch": inp.get("batch_id") or inp.get("batch_name") or summary.get("batch_name"),
                "dataset": inp.get("dataset"),
                "reagent": inp.get("reagent") or summary.get("reagent") or "auto"}
    cfg = PassConfig()
    fields = {f.name for f in dataclasses.fields(PassConfig)}
    for k, v in (manifest.get("config") or {}).items():
        if k not in fields or k in PassConfig.RUNTIME_FIELDS:
            continue
        cur = getattr(cfg, k)
        if isinstance(v, str) and cur is not None and not isinstance(cur, str):
            continue                              # a repr ('frozenset()'): not carried back
        if isinstance(v, list) and isinstance(cur, tuple):
            v = tuple(v)
        elif isinstance(v, list) and isinstance(cur, (set, frozenset)):
            v = type(cur)(v)
        setattr(cfg, k, v)
    kw["cfg"] = cfg
    sel = summary.get("selection") or {}
    for k in ("k_min", "k_max", "min_gain"):
        if k in sel:
            kw[k] = sel[k]
    kw["residual"] = isinstance(sel.get("residual"), dict)
    kw["episodes"] = isinstance(sel.get("episodes"), dict)
    if (summary.get("mass_axis") or {}).get("mode"):
        kw["mass_axis"] = summary["mass_axis"]["mode"]
    if summary.get("episode_evidence_mode"):
        kw["episode_evidence"] = summary["episode_evidence_mode"]
    if summary.get("trace_first"):
        kw["trace_first"] = True
    return kw


def _accepted(kw: dict) -> tuple[dict, list]:
    """`kw` cut to what pipeline.run_batch, assign_batch.run (its **assign_kw) and
    assign.run (assign_batch.run's) accept today; the names dropped."""
    from peaky import pipeline as PL
    from peaky.assignment import assign as A
    from peaky.batch import assign_batch as AB
    names = set().union(*(inspect.signature(f).parameters for f in (PL.run_batch, AB.run, A.run)))
    names -= {"assign_kw", "kw", "kwargs"}
    keep = {k: v for k, v in kw.items() if k in names}
    return keep, sorted(set(kw) - set(keep))


def _apply_environment(st: Store, state: str, notes: list, lenient: bool | None = None) -> None:
    """Make this process's steering env and user list dir the record's: the recorded
    PEAKY_* switches set (the others unset), $PEAKY_LISTS_DIR pointed at the record's
    copy of the list dir (or at an empty dir when the run had none). A format-1
    record keeps neither (said in `notes`)."""
    env, lists = _require_environment(st, lenient)
    if not isinstance(env, dict):
        notes.append(no_environment_note(st))
        return
    want = env.get("steering") or {}
    for k in list(os.environ):
        if k.startswith("PEAKY_") and k not in OPS_ENV and k not in want:
            os.environ.pop(k)
    os.environ.update({k: v for k, v in want.items() if v != PRESENT})
    for k, v in sorted(want.items()):             # a secret-named switch: its value was never recorded
        if v == PRESENT and k not in os.environ:
            notes.append(f"${k} was set on the recorded run; its value is not in the record and it is not "
                         "set here")
    if lists.get("copied"):
        d = st.root / (LISTS_SUBDIR if st.format() != "peaky-replay/2" else "lists")
        got = lists_dir_state(str(d))
        if got["files"] != (lists.get("files") or {}):
            raise ReplayCorrupt(f"replay: the record's copy of the user reference lists ({d}) does not "
                                "match its recorded hashes")
        os.environ["PEAKY_LISTS_DIR"] = str(d)
    elif not lists.get("existed"):
        empty = os.path.join(state, "no-user-lists")
        os.makedirs(empty, exist_ok=True)
        os.environ["PEAKY_LISTS_DIR"] = empty
    else:
        if env.get("lists_dir_env"):
            os.environ["PEAKY_LISTS_DIR"] = env["lists_dir_env"]       # the dir the run named
        notes.append("the user reference-list dir was too large to copy; this machine's "
                     f"({_user_lists_dir()}) is compared with its recorded hashes")
    try:
        from peaky.assignment import reflists as RF
        RF.clear_catalog_cache()
    except Exception:                            # noqa: BLE001 -- a fresh process has none cached
        pass


def replay_run(run_dir: str, *, samples=None, jobs: int | None = None, lenient: bool = False,
               out_dir: str | None = None, record_dir: str | None = None, report: bool | None = None,
               merge_only: bool = False, log=print) -> dict:
    """Run a recorded batch again, offline: pipeline.run_batch with the arguments
    the record holds, every server answer served from `record_dir` (default
    <run_dir>/replay/), the recorded steering environment and user reference lists
    in force, into a new run folder under `out_dir` (default: beside `run_dir`).
    Never asks for credentials. A record without the run's arguments is a miss
    (lenient: rebuilt, approximately, from run_manifest + batch_summary).

    `samples` replays only those sample ids: the cover selection is not recomputed
    (batch_summary's `selection` is carried), the batch noise edge is preset from
    batch_summary (`noise_edge_batch_cps`: a subset's own median would move the
    TOF tier floor) and the residual stage is off. `merge_only` serves every
    file's recorded assign.run result instead of assigning it again (recorded_result):
    the batch stages around the files rerun on exactly the per-file results the run
    had. `jobs` overrides the recorded process count; `report` the recorded PDF switch.
    Strict (default) stops at the first miss (ReplayMiss); `lenient` counts misses
    that a handler takes (a miss no handler guards still stops the run). The new
    run's batch_summary.json gains `replay` = {mode, merge_only, n_served, n_miss,
    misses, lists_match ...}, its run_manifest.json and registry row a replay marker.
    Returns {run_dir, replay, result}."""
    run_dir = os.path.abspath(os.path.expanduser(run_dir))
    rec = os.path.abspath(os.path.expanduser(record_dir or os.path.join(run_dir, RUN_SUBDIR)))
    if not os.path.isfile(os.path.join(rec, "RECORD.json")):
        raise FileNotFoundError(f"no replay record at {rec} (record a run with `peaky batch --record`)")
    st = Store(rec)
    st.format()
    if merge_only and not lenient and legacy_merge_note(st):
        raise ReplayRefused(legacy_merge_refusal(st))
    manifest = _read_json(os.path.join(run_dir, "run_manifest.json"))
    summary = _read_json(os.path.join(run_dir, "batch_summary.json"))
    notes: list = []
    got = load_run_args(rec)
    if got is None:
        if not lenient:
            raise ReplayMiss("input.run_args", "the record keeps no run arguments", rec)
        kw = rebuild_run_args(manifest, summary)
        notes.append("arguments rebuilt from run_manifest + batch_summary (the record holds none)")
    else:
        kw = dict(got["kwargs"])
        if got.get("dropped"):
            notes.append(f"arguments not recorded (could not be kept): {got['dropped']}")
    inp = manifest.get("input") or {}
    if inp and kw.get("batch") not in (inp.get("batch_name"), inp.get("batch_id")):
        notes.append(f"the record's batch {kw.get('batch')!r} is not the manifest's "
                     f"{inp.get('batch_name')!r} / {inp.get('batch_id')!r}")
    kw.pop("when", None)
    kw.pop("log", None)
    kw["base_out"] = os.path.abspath(os.path.expanduser(out_dir)) if out_dir else os.path.dirname(run_dir)
    if jobs is not None:
        kw["n_jobs"] = int(jobs)
    if report is not None:
        kw["do_report"] = bool(report)
    subset = None
    if samples:
        subset = [str(s) for s in samples]
        known = [str(s) for s in (summary.get("sample_ids") or [])]
        unknown = [s for s in subset if known and s not in known]
        if unknown:
            notes.append(f"samples not in the recorded run's sample_ids: {unknown}")
        from peaky.assignment.passes import PassConfig
        cfg = copy.deepcopy(kw.get("cfg")) if kw.get("cfg") is not None else PassConfig()
        cfg.noise_edge_batch_cps = summary.get("noise_edge_batch_cps")
        kw.update(cfg=cfg, sample_ids=subset, selection_meta=dict(summary.get("selection") or {}),
                  residual=False)
        notes.append(f"subset of {len(subset)} sample(s): cover selection not recomputed (batch_summary's "
                     f"carried); batch noise edge preset to {cfg.noise_edge_batch_cps} cps from "
                     "batch_summary; residual stage off")
    kw, dropped = _accepted(kw)
    if dropped:
        if not lenient:
            raise ReplayRefused(f"the record's run arguments {dropped} are not taken by this code: a strict "
                                "replay cannot run the recorded call. --lenient drops them and says so")
        notes.append(f"recorded arguments this code no longer takes, dropped: {dropped}")
    if not lenient and _require_environment(st, lenient)[0] is None:
        raise ReplayRefused(f"{rec} is a {st.format()} record without a recorded environment / reference lists: "
                            "a strict replay cannot run under the recorded PEAKY_* switches and user lists. "
                            "--lenient runs it under this machine's and says so")
    if merge_only:
        notes.append("merge only: each file's recorded assignment result is served, not recomputed")
        if legacy_merge_note(st):
            notes.append(legacy_merge_note(st))
    if code_note(st.header(), merge_only):
        notes.append(code_note(st.header(), merge_only))
    tok = _begin_replay("replay_run")             # ReplayRefused: this process already replayed a run
    saved = {k: os.environ.get(k) for k in os.environ if k.startswith("PEAKY_")}
    saved.update({k: os.environ.get(k) for k in REPLAY_ENV})
    reap_dead_replays(log=log)
    state = tempfile.mkdtemp(prefix=_STATE_PREFIX)
    _write_owner(state)
    _catch_sigterm(None, state)                   # a SIGTERM from here on removes the state dir
    out = None
    how = "stopped"
    try:
        _apply_environment(st, state, notes, lenient)
        for n in notes:
            log(f"[replay] {n}")
        os.environ[ENV_REPLAY] = rec
        os.environ.pop(ENV_RECORD, None)
        os.environ[ENV_LENIENT] = "1" if lenient else "0"
        os.environ[ENV_STATE] = state
        os.environ[ENV_MERGE_ONLY] = "1" if merge_only else "0"
        _SESSION.clear()
        _SESSION.update(source_run=run_dir, samples=subset, notes=notes)
        if summary.get("lists") is not None and not subset:
            _SESSION["source_lists"] = summary.get("lists")
        log(f"[replay] {'lenient' if lenient else 'strict'} replay of {run_dir} from {rec}")
        guard_cache()
        from peaky import pipeline as PL
        res = PL.run_batch(log=log, **kw)
        out = res["ctx"].out_dir
        how = "finished"
    finally:
        flush_all()
        _end_replay(tok, how)
        started = os.environ.get(ENV_RUN_DIR)
        if started and out is None:
            _abort_cleanup(os.path.abspath(started))      # a run that stopped: its folder is marked
        for k in list(os.environ):
            if k.startswith("PEAKY_") and k not in saved:
                os.environ.pop(k)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _SESSION.clear()
        shutil.rmtree(state, ignore_errors=True)
        _release_sigterm()
    block = (_read_json(os.path.join(out, "batch_summary.json")).get("replay") or {})
    if isinstance(res.get("assign"), dict) and isinstance(res["assign"].get("summary"), dict):
        res["assign"]["summary"]["replay"] = block
    return {"run_dir": out, "replay": block, "result": res}


# a process started with $PEAKY_REPLAY_DIR (the CLI, a spawned worker) is guarded from its first
# import of this module, before it connects or touches anything
if replaying():
    guard_cache()
