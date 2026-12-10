# Record and replay

A batch run reads the server a few hundred times: the batch listing, the sample
roster, the time series, each sample's record and peak table, a few raw profile
windows, the ionization table. With recording on, every one of those answers is
written next to the run, and `peaky replay` can rerun the batch later with no
server and no credentials: to check that a code change leaves a run's ledgers
alone, to rerun a subset of files, or to rerun only the merge.

Code: `peaky/io/replay.py`. Tests: `tests/test_replay.py`. Only `peaky batch`
(`pipeline.run_batch`) records and replays; `peaky pool` and `peaky assign` do not.

## Recording

Recording is **off by default**. Turn it on for one run:

```bash
peaky batch --batch "<name>" --dataset "<dataset>" --reagent NO3 --record        # -> <run dir>/replay/
peaky batch --batch "<name>" --dataset "<dataset>" --reagent NO3 --record DIR    # -> DIR
```

or with the environment: `PEAKY_RECORD_DIR=auto` (the run folder's `replay/`) or
`PEAKY_RECORD_DIR=<dir>`. A record is written by one run: a `DIR` that already holds a record
(a `RECORD.json` another recording made) is refused (`RecordExists`; the CLI says so before
the run starts), never added to. `RECORD.json` names the recording's session
(`$PEAKY_RECORD_SESSION`), which the run's spawned workers inherit, so they add to their
own run's record and no later run can; a child that inherits the session does not start a
second run in it either (a run starting, or binding a run folder, refuses a `DIR` whose
`RECORD.json` says a run made it). A `DIR` holding record files (`calls/`, `signatures/`,
`attrs/`) but no `RECORD.json` is refused too; a recording writes `RECORD.json` before anything
else, so whatever a run leaves in a `DIR` sits under its header.

**A process records at most one run.** The first recording run of a process (the first
`pipeline.run_batch` while recording, or the first `connect()` that records) binds the
process's recording state; any later attempt to record in the same process -- another run,
another `connect()`, a recorded `assign.run`, into a new `DIR` or `auto` -- raises
`RecordExists` ("a process records one run; start a new process"), whether the first run
finished, failed or was stopped. The `peaky` CLI starts one process per run, so this never
bites there; from Python (an SDK script, a notebook, an MCP server running two batches) run
each recorded batch in its own process. Every recording client, and every resource it hands
out, is tied to the run that made it: once that run ends a call through it still reaches the
server, but what it reads is written nowhere (a client kept from a finished or failed run never
adds to any record), and under a replay a read through it is refused (`ReplayRefused`: a process
that recorded does not replay, below; the server is not asked).

**A client made before the run is adopted.** A recording `connect()` made before
`pipeline.run_batch` in the same process (an SDK script that connects, looks at the batch, then
calls `run_batch`) begins the process's one recording run without entering it; `run_batch`
then enters that same run instead of starting another, so what the client read before the run
-- and what it reads during it -- goes into `run_batch`'s record (under `auto`: buffered until the
run folder exists, then written into its `replay/`). It is not a second recording, and a second
`run_batch` after it is refused like any other. A `connect()` made after the run ended is a later
attempt to record and is refused (`RecordExists`).

**An ended run's record takes no more writes, from any process.** When the recording run ends
(finished, failed or stopped) its `RECORD.json` gains `ended` (how it ended, under the header's
hash), and every write into a record -- an answer, a signature, an attribute -- re-checks the
header at write time (one `stat()` per write; the header is read again only when its file
changes). A write into an ended run's record is dropped, never lands, and the process says so
once on stderr ("... holds a run that ended (...): ... is not written"). So a child process
started after the run ended (it inherits `$PEAKY_RECORD_DIR` and the session, so its
`connect()` still records) adds nothing, and nor does a call that was in flight on another
thread or a pool worker when the run ended: the check is made when its answer would be written,
not when the call began.
A run that fails (or is stopped) before its run folder exists leaves nothing behind for anyone:
under `auto` what it buffered is never written; a `DIR` that holds its files says so in
`RECORD.json` (`failed`, under the header's hash): a later run into it, from any process, is
refused (`RecordExists`) and so is a replay of it, lenient or not (`ReplayRefused`).
`auto` is bound when `pipeline.run_batch` creates the run folder; answers read before that (the
batch listing, the time series) are held in memory and written then (an answer that replaced a
transient failure, not the failure). Outside `peaky batch`, `auto` writes nothing.

What is recorded:

| call | what |
|---|---|
| `batches.list`, `datasets.list`, `samples.list` | the batch listing and the roster |
| `load_peaks` | the raw time series, as fetched (before the match collapse) |
| `fetch_peaks` | each sample's peak table, as the run read it (server or disk cache; the server's m/z, before any axis correction) |
| `samples.get` | each sample's record (instrument class) |
| `samples.get_spectrum` | the raw profile windows the width measurement reads (`io_mascope.fetch_spectrum`) |
| `fetch_axis_fingerprint` | each Orbitrap item's served axis fingerprint, or that none was served and why |
| `fetch_slice_peaks` | a long file's 30-min slice table (batch/slices.py), whole: keyed by the plan's sliced rows, `compute` and the axis correction registered for each sliced sample (the answer's `mz` carries it; another axis model, or none, is a miss); the slice cache, its lock and the time-series ledger under the global cache are never read on replay |
| `fetch_window_peaks`, `ensure_peak_timeseries`, `timeseries_status` | the slice fetchers called on their own: one time-ranged read (sample, t0, t1), the per-peak time-series record (sample, `retry_failed`), which peaks have a series (sample). Like every recorded call, the first answer of a key is the one kept within a run: `timeseries_status` before an `ensure_peak_timeseries` of the same sample records the series as they were, and a second `timeseries_status` of that sample after it would replay that first, stale status (no production caller asks in that order: fetch_slice_peaks calls `ensure_peak_timeseries` only) |
| `ionization.list` | the server's ionization table |
| any other client call | as made (`cheminfo.query_by_mz`, `matching.match_compounds` on the server scorer, ...) |
| `assign.run` | each file's assignment result (ledger before the pooled tier calibration and the merge, stats, audit, scoring record, search windows), gzipped, keyed by the sample AND a digest of what the call is handed: its arguments (cfg, context, adducts, target windows, width model, the reference lists by their whole content -- species, radicals, conditions, names, polarity, contexts, scope, the always-active flag, roles, pin state, provenance -- the occurrence table and the series by an exact content digest) and the batch state it reads (the sample's m/z-axis correction and edge carry, an inherited scoring centre, the batch's banded S/N verdict registered for the sample or inherited by a stand-in, the reagent profiles a config added; an input that cannot be read makes the call a miss). No place on disk is in it -- the value of `checkpoint_dir`, a `Path`, where a list was read from -- so a record made in one checkout replays from another; every other string is kept as it is: what `--merge-only` serves |
| `input.run_args` | the run's own arguments (and `input.ts`, a series handed in as a parquet) |
| `input.env` | the `PEAKY_*` switches that can change what the run computes: every `PEAKY_*` variable but the transport ones (`PEAKY_JOBS`, `PEAKY_MATCH_WORKERS`, `PEAKY_LOAD_WORKERS`, `PEAKY_OUTPUT_DIR`, `PEAKY_PROGRESS*`) -- `PEAKY_LOCAL_SCORING`, `PEAKY_LISTS` ..., and also one no code reads (a replay without it misses). By its presence only -- never its value, nor a hash of it -- a secret-named one (TOKEN, SECRET, PASS, PWD, KEY, BEARER, AUTH, CRED, COOKIE, SESSION, DSN, JWT, SIGNATURE or PRIVATE anywhere in the name past `PEAKY_`, or a name part that is or ends in PAT: `PEAKY_DBPASSWORD`, `PEAKY_APIKEYS`, `PEAKY_GHPAT`; name parts that only look like one -- PASSES, AUTHOR, KEYWORDS, COMPAT ... -- do not count) and one whose value the scrub would change (URL user-info, a URL, a host, a token, a `password=` item, a JWT) |
| `input.lists`, `user_lists/` | the user reference-list directory (`$PEAKY_LISTS_DIR`, else `~/.cache/peaky/lists`): its files' hashes and, up to 64 MB, a copy |
| `input.files` | the content hash of every file the run's arguments name by path: `--tier-calibration`, `--reagent-config`, each `--corroborate` source (a directory by every regular file in it, a record dir inside it -- one holding `RECORD.json` -- left out) |

A call that raised on the live run is recorded as that failure and raised again on
replay: as the SDK's own exception type where it can be rebuilt (so a recorded API
403 stays final, a connection failure stays a connection failure), else as a
`ReplayedError` with the same text and HTTP status.

**What a record holds.** No credential: a client attribute whose name says token,
key, url or host is withheld; everything else written from a failure or a log line
goes through one scrub (`replay.scrub`): URLs (URL-encoded ones too), host names
(scheme-less too, file names kept; in capitals when they end in a common network label,
`MYSERVER.LOCAL`; a single label named by keyword -- `host=`, `hostname`, `server=`,
`netloc=`, `addr=` -- or with a port, `myserver:8443`, or before `port N`; an IPv4 address
with its port, an IPv6 one bracketed or not), `user:password@host`, an e-mail address,
token-like values under any key that says token / secret / password / api key / session /
cookie / auth / bearer / dsn / jwt / signature / private or access key (`access-token`,
`x_access_token`, `X-Api-Key` ...; `key`, `pass`, `pw` as whole names): a query, form or
keyword value whatever the spacing around `=` (`token='...'`, `token = ...`, HTML `&#61;` and
JSON `\u003d` escapes, URL-encoded `access_token%3D...` too), a JSON or mapping item, a
header or YAML line (`Cookie: sid=...`, `token: ...`, `token : ...`), an Authorization value
(`Bearer`, `Basic`, `Token`, after a space, `=`, `:`, `%20` or `+`), a JWT, a PEM private key,
a token of a well-known shape (`ghp_`, `github_pat_`, `sk-`, `xoxb-`, `AKIA`). A `PEAKY_*`
variable that is secret-named or whose value the scrub would change is kept as set / not
set only. The scrub is a pattern list, so it can miss a form it does not know; error text
can also name local paths (a home directory). The record does hold local paths
(`run_args.json`: the output dir, a parquet or config path the run was handed), dataset and
batch names, and the batch's data. Share it as you would the run's inputs. Every record dir
(format 5) holds a `.gitignore` of `*`, so git ignores it wherever it is made, inside a
checkout too.

## Layout

```
replay/
  .gitignore                         '*': git ignores the record dir whole (format 5)
  RECORD.json                        format (peaky-replay/5), peaky version, code (version, source sha256), when, session, run (a run made it), its sha256
  calls/<call>/<key>.meta.json       call, normalised arguments, answer file, kind, sha256, bytes
  calls/<call>/<key>.parquet         a table (when parquet reads it back identical)
  calls/<call>/<key>.json            plain data (a sample record, a fingerprint)
  calls/<call>/<key>.pkl[.gz]        anything else, pickled (gzipped above 1 MB, and always for assign.run)
  calls/<call>/<key>.error.json      the failure a call raised (scrubbed text)
  signatures/<call>.json             the parameters the call's arguments were bound to (self-hashed)
  attrs/<path>.json                  what each client attribute the run touched was (self-hashed)
  user_lists/                        the copy of the user reference-list directory
  run_args.json                      the run's arguments, readable
  stats/<pid>.json                   what recording cost each process: answers, bytes, seconds
```

`<key>` is the sha256 of the call's name and its normalised arguments: positional
arguments bound to their parameter names, a value equal to the parameter's default
left out, integral floats as integers, tuples as lists, sets sorted, a dataclass as
its fields, a compiled pattern as its pattern and flags, and the transport knobs
(`max_workers`, `confirm_above`, `timeout`) dropped. So `get(sid)`,
`get(sample_id=sid)` and `get(sid, matches=True)` (True the default) are one answer.

Every answer, signature and attribute file, and `RECORD.json` itself (format 4 on), is
checked against its sha256 when read: a changed or unreadable one raises
`ReplayCorrupt`, and so does an unknown `RECORD.json` format, a `RECORD.json` that states an
older format than the answers under it (a header rewritten as an unhashed older format,
which would skip the header hash and the environment check), and a run's record that
lacks its recorded environment, lists or input files. Whether a run made the record
(so they must be there) is `RECORD.json`'s `run` flag, under the header's hash; a
format-3 record (no hash on its header) counts as a run's when it holds any input only a
run records; a format-2 record always does. A record dir is **trusted input** all the same: it may hold pickles,
and an answer edited together with its hash passes. Replay only records you made.

Older records still replay, within limits. Their merge-only keys are not this code's --
format 1 keyed a file's result by its sample id, format 2 by a digest carrying the
recording checkout's paths, format 3 by one that read a reference list by id / version /
species hash and a table without its dtypes, format 4 by one that read a nullable dtype as
its numpy twin and 2 as 2.0 -- so a **strict** merge-only replay of one is refused
(`ReplayRefused`, naming `--lenient`): it cannot check that a file's result belongs to the
call. **`--lenient`** serves each file's result by its sample id, the call's arguments
unchecked, and says so in `batch_summary.json["replay"]`'s `notes` and in the marker of its
manifest and registry row. A format-1 record holds no recorded environment or lists, and a
format-2 record without them, so a strict replay of one -- merge-only or not, either route --
is refused (`ReplayRefused`, naming `--lenient`): nothing would check the switches and lists
it runs under. Under `--lenient` this machine's are used, and the notes say so.

## Replaying

```bash
peaky replay <run dir>                         # the whole batch, offline, into a new run folder beside it
peaky replay <run dir> --jobs 3                # across 3 worker processes
peaky replay <run dir> --samples ID1 ID2       # only these files
peaky replay <run dir> --merge-only            # the files' recorded results; only the batch stages run
peaky replay <run dir> --lenient               # count misses a handler takes instead of stopping
peaky replay <run dir> --from DIR --out-dir OUT --no-report
```

`$PEAKY_REPLAY_DIR` is what switches a process to the record: `io_mascope.connect`
then returns a replay client, and the CLI's credential check and its `.env` read
(for the output dir) are skipped, so no `.env` is read and no token enters the
process. Spawned worker processes inherit the variable, so they replay too.
**A process replays at most one run**, on every route: a second `peaky replay` run
(`replay.replay_run`), a second `run_batch` under `$PEAKY_REPLAY_DIR`, or any later replay in the
same process raises `ReplayRefused` ("a process replays one run; start a new process"). A bare
`connect()` under `$PEAKY_REPLAY_DIR` outside any run (an SDK script replaying its own record) is
the process's replay too: a `run_batch` or `peaky replay` after it is refused, and so is a
`connect()` to another record or in the other mode (strict / lenient), or a `connect()` after a
run replay ended -- each would share or restart the per-process counts (the replay runtimes and
their counts, the state dir and the replay marker are per process: a second run's summary would
count the first's answers), so the rule is enforced rather than relied on. A replay refused
before it starts (an older merge-only record, a dropped argument, a failed run's record) does not
count. A client kept from an ended replay serves nothing more (`ReplayMiss`, lenient or not).
`peaky replay` starts one process per replay.

**One role per process.** A process that recorded (began a recording run: a recording
`connect()` or a recorded `run_batch`) never replays, and one that replayed never records:
`ReplayRefused` ("a process that recorded does not replay") and `RecordExists` ("a process that
replayed does not record"), whichever the route. A recording process holds the server's answers
in memory (its clients, io_mascope's caches), which a replay must not be able to read.

**io_mascope's module caches.** A replay starts with io_mascope's per-sample caches (the scoring
and its snapshot, the mass trend, the isotope scoring, the self-centre) empty
(`io_mascope.clear_replay_caches`, at the replay's start on every route), so nothing an earlier
live read of the process left there is served in place of the record; the axis correction and
the registered offline samples are a run's inputs and are kept. The cache guard covers them as
well: while `$PEAKY_REPLAY_DIR` is set, an entry the running replay did not put there (one from
before it began, read before its first `connect()`, or after it ended) raises
`ReplayCacheAccess`.
`peaky replay` sets it and never asks for credentials; `PEAKY_REPLAY_DIR=<record>
peaky batch ...` works too and reports the same way (below). On that route the call's
arguments are the command line's, not the record's: they are compared with the recorded
run's (`input.run_args`, both bound to `run_batch`'s defaults; the series by its content),
all but where the run writes (`base_out`), how it is carried out (`n_jobs`, `do_report`),
the log sink, the run's time stamp, and the files read by path (compared by content,
below). A file-input argument (`tier_calibration`, `config`, `corroborate` -- the last
taken through `**assign_kw`, compared on its own) is compared by its form: each path as a
path (where it is is not compared, what it holds is), every other form by value -- a
`corroborate` set of formulas by its formulas, a frame by its content; `None` and an empty
list, tuple or set are one form, no source (as `assign_batch` reads them). The set feeds the
merge vote in the parent, after each file's assignment, so it is in no merge-only key:
a merge-only replay recomputes the vote from it. A difference, or a record that keeps no
run arguments, is a miss: strict, the replay stops before it starts; lenient, it is
counted and named in the summary's misses.

**The list roles on that route.** A new run started without `--list-roles` runs `off`
(names only, [LISTS.md](LISTS.md)). Under `$PEAKY_REPLAY_DIR` the CLI does not apply
that default: without the flag, the record's own `$PEAKY_LIST_ROLES` is set when the
record holds one, and the variable is cleared when it holds none -- a run made before
the default, which ran with the lists acting -- so the steering switches match the
record's and the replay runs as the recorded run did. A `--list-roles` given on the
command line is applied and checked as on any run, then compared with the record's like
every steering switch: a different value is an environment miss. This holds for every
command that takes the flag (`peaky batch`, `peaky pool`, `peaky assign`).
`--universe`, `--universe-roles` and `--level-options` keep the command line's rule on
this route: a flag sets its variable (`$PEAKY_UNIVERSE`, `$PEAKY_UNIVERSE_ROLES`,
`$PEAKY_LEVEL_OPTIONS`), an absent flag clears it, and the comparison holds each to the
record's. `peaky replay` reads none of these flags: it applies the recorded switches,
`$PEAKY_LIST_ROLES` among them, as it applies every other.

The batch arguments come from the record (`input.run_args`, the arguments the run
was called with). A record without them is a miss; `--lenient` falls back to what
`run_manifest.json` and `batch_summary.json` state (batch, dataset, reagent, the
fingerprinted configuration, the selection knobs, the mass-axis mode), which is
approximate. Recorded arguments the current code no longer takes stop a strict replay
(`ReplayRefused`); `--lenient` drops them and names them in the notes.
Files an argument names by path (`--reagent-config`, `--tier-calibration`) are read
again from that path; a series handed in as a parquet (`--ts`) is in the record.

**The run's environment.** `peaky replay` applies the recorded `PEAKY_*` switches
(the others are unset for the run) and points `$PEAKY_LISTS_DIR` at the record's
copy of the user list directory (or at an empty one when the run had none; at the
directory the run named when it was too large to copy), so this machine's lists and
switches are not read. The files the arguments name by path are hashed again when
the run starts, by the process that binds the run folder (`pipeline.run_batch`'s parent:
`peaky replay`, or `peaky batch` under `$PEAKY_REPLAY_DIR`); a changed one is a miss.
Spawned workers do not hash them again (they read nothing by those paths); every
replaying process, workers included, compares the steering switches and the user list
dir with the record's when it first connects: a difference is a miss. A secret-named
switch is compared by presence only, and `peaky replay` keeps this machine's value of it
(the record has none; one not set here is noted and misses). After the run, `peaky
replay` compares the reference lists the replay activated with the source run's
`batch_summary.json["lists"]` by their full content (`content_sha256`: everything a list
holds but where it was read from); a difference is recorded (`lists_differ`) and,
strict, the command exits non-zero. A source run whose lists record has no
`content_sha256` (made before it was recorded) cannot be compared: not a match, with a
note.

**The disk cache.** Under a replay the global disk cache (`~/.mascope-assign-cache`)
is out of bounds: an audit hook refuses any Python-level open, listing, rename,
removal, directory creation or sqlite connection there, through a symlink to it too
(`ReplayCacheAccess`, in every mode). The parquet entry points are checked
themselves (`pandas.read_parquet`, `DataFrame.to_parquet`, and pyarrow.parquet's
`read_table`, `write_table`, `read_schema`, `read_metadata`, `ParquetFile`): pyarrow
may open a parquet path in its own file layer, which the audit hook does not see.
Only a single path handed to one of these entry points is checked; a list of
paths, a dataset or a writer object opened another way is not.
A process started with `$PEAKY_REPLAY_DIR` --
the CLI, a spawned worker -- is guarded from its first import of the replay module;
`peaky replay` and the run's bind put it up as soon as the replay is known. Every
io_mascope function that reads a disk cache must carry `@replay.recorded`, so its
answer is recorded past the cache and served on replay without the function
running; a cache function without it fails loudly under replay instead of reading
or rewriting this machine's cache. What the hook does not see, so a cache function
must not rely on it: file I/O done natively (pyarrow's own `pq.read_table` /
`write_table` / `memory_map`, `pd.read_parquet` of a directory), `os.stat` and its
family (`exists`, `is_file`, `getmtime` -- a function that decides from them alone
changes behaviour without being refused), and a child process that is not Python
or does not import peaky.

**Strict** (default): a call the record does not hold raises `ReplayMiss` and the
run stops; so does reading a client attribute the recorded run never read.
`ReplayMiss` is a `BaseException`, not an `Exception`, so every `except Exception`
on the server-call path (a sample record that cannot be read, a fingerprint that is
not served, a profile window that fails, `batch_noise_edge`'s per-file read) passes
it through instead of taking the fallback a live run takes for a real failure. In a
process pool the first miss also writes a stop flag, and every other worker stops
at its next call. A stopped run's folder gets `REPLAY_STOPPED.txt`: it is
incomplete. **Lenient**: a miss raises `ReplayMissError`, an ordinary error the
run's own handlers treat as the failed call it stands for (an attribute miss is an
AttributeError too, so `getattr(client, name, default)` answers the default; a
missing fingerprint reads as no document), and is counted. Its text names the call
only, so no digits in its arguments read as a transient server error that is
retried. A miss no handler takes -- a merge-only file result, the batch series --
still stops the run. Every miss, in either mode, is printed to stderr as it
happens.

**A subset** (`--samples`) does not recompute the cover (batch_summary's
`selection` is carried), presets the batch noise edge from batch_summary
(`noise_edge_batch_cps`: a subset's own median would move the TOF tier floor) and
turns the residual stage off. The command says so.

**Merge only** (`--merge-only`) serves each file's recorded `assign.run` result
instead of assigning it again; selection, the axis model, the pooled tier
calibration, the merge, the post-merge rewrite of `per_file/` and the figures run
on exactly the per-file results the recorded run had. A file whose call changed
(another cfg, context, target windows, occurrence table, axis correction ...) is a
miss naming the recorded digest, not a stale result. The key's table digest is exact
where parquet is: a column's arrow type and values (int64 is not float64, a naive time is
not a UTC one, a category's values and order count), what the pandas metadata keeps of
its dtype (Int64 is not int64, Float64 not float64, boolean not bool, the NA string dtype
not str), the index, the column names with their types, and the attrs as parquet keeps
them (JSON: a tuple and a list are one, an int key and its string are one, 2 and 2.0 are
not). Where a parquet round trip makes two frames one, the digest does too, because a
`--jobs` worker re-reads the series from `_batch_ts.parquet` and the serial path does not:
a RangeIndex and the same integers, None and NaN in a column of strings, an object column
of strings and a str column, an object column of ints with None and a float64 column of the
same numbers with NaN (parquet reads both back as that float64 column, so they must share a
digest for it not to change over the round trip), string[python] and string[pyarrow], a struct's integer field
and its float64 (a column of dicts). attrs JSON cannot hold (a frame in them) parquet drops:
they are hashed whole, so a serial record misses under `--jobs` rather than being served
for another frame. Every other argument keeps its type (2 is not 2.0, a key 1 is not "1",
a function is named by its module, name and code).

**The code is not in the key.** Merge-only exists to rerun the batch stages on changed
code over the files' recorded results, so what serves a file is its call, not the code
that computed it: a change to the per-file code (`assign.run` and what it calls) is not a
miss. The record names the code that made it (`RECORD.json` `code`: the peaky version and
the sha256 of every file of the installed package), and a replay on other code says so
in its notes, the marker and on stderr ("this is not the code that made the record ...:
each file's served result is the recorded code's"). A merge-only replay of a record that
does not name its code (format 4 and older) says that too. To check per-file code, replay
without `--merge-only`.

**The marker.** A replay's run, whatever route started it, says it is one:
`batch_summary.json` gets

```json
"replay": {"role": "replay", "mode": "strict", "merge_only": false, "record_dir": "...",
           "source_run": "...", "n_served": 812, "n_miss": 0, "misses": [], "samples": null,
           "notes": [], "lists_match": true}
```

and `run_manifest.json` and its `index.jsonl` row carry the same marker without the
miss list (with the notes when there are any; `source_run` is known to `peaky
replay` only). A recorded run's manifest says `{"role": "record", "record_dir":
...}`. Writing this marker -- `batch_summary.json`, the run manifest, the registry row -- is
part of a replay's outcome, and its folder is finished only once all three are written:
when one fails (`provenance.record_run`, best effort for a live run), a replay raises, its
folder is marked, `batch_summary.json["replay"]` gains `stopped` (why) when it was already
written, and the exit is non-zero; `peaky replay` never reports a run without it as done.

A replay that stops before it finishes -- strict or lenient, either route, an error,
SIGTERM (`systemctl stop`, or `kill -TERM` of the parent alone) or SIGHUP (its terminal
closed) -- leaves `REPLAY_STOPPED.txt` in its run folder and removes the state dir it made; it
catches SIGTERM and SIGHUP only over the default action (`peaky replay` from the moment it makes its state dir, the env route once
the run folder is bound), stops its multiprocessing children (a `--jobs` pool's workers,
which would otherwise be left orphaned and blocked), and then dies of it. A live run puts
up no handler: a SIGTERM to its parent alone still orphans its pool workers (`systemctl
stop` signals the whole group). **SIGKILL** (the out-of-memory killer, a `MemoryMax` stop,
`kill -9`) cannot be caught: the dead replay's folder is left unmarked and its state dir
stays. A batch pool worker (`--jobs`, live run or replay) dies with its parent: on Linux
the kernel kills it when the parent dies (`PR_SET_PDEATHSIG`, set as the worker starts),
elsewhere a thread in it checks the parent pid every second; a worker whose parent is gone
before that exits at once. Each state dir names its owner (`OWNER.json`: pid, start time,
pid namespace, run folder) and, in a replay, its pool workers (`workers/<pid>.json`: pid and
start time), and the next replay to start (`peaky replay`, or a run binding under
`$PEAKY_REPLAY_DIR`) marks the folder of any whose owner is gone, kills a worker it names
that still runs (pid AND start time match, so a reused pid is left alone) and removes the
state dir. Other default-fatal signals (SIGQUIT, SIGUSR1/2, SIGALRM ...) are not caught: they
leave the folder as a SIGKILL does, found the same way. The parent-death tie is to the
thread that started the worker (the pool starts its workers from the thread that submits,
the batch's main thread); a pool started from a thread that ends first loses its workers.
It looks in its own temp dir, `/tmp` and `/var/tmp`; a state dir under another `$TMPDIR` or
a unit's `PrivateTmp`, or one made in another pid namespace (its pid cannot be checked), is
not seen. Until then, an unmarked folder whose `batch_summary.json` has no `replay` block is
such a run.

## What differs between a run and its replay

Measured on a recorded 4-file TOF day: the per-file ledgers, the merged ledger and
every table but one are the same bytes, serially and with `--jobs 3`;
`batch_summary.json` differs in `elapsed_s`, `n_jobs` (when `--jobs` changes it)
and the added `replay` block; `run_manifest.json` in its run id, paths,
timestamps and the `replay` marker (its configuration and merged-ledger hash are
the same). The one table, `tables/reflist_matches_<tag>.csv`, holds the same rows
in another order: the report writes it in an order that changes from process to
process, a live rerun included.

## Size and cost

The same day (4 files, about 19 000 series rows), recorded at record format 2: the
record is 4.0 MB beside a 13.8 MB run folder -- the four files' assignment results
2.0 MB (what `--merge-only` needs), the peak tables 1.1 MB, the series 0.8 MB
(pickled and gzipped: its list-valued columns do not come back from parquet
exactly), the rest (roster, listing, sample records, profile windows, ionization
table, environment, lists state) under 0.1 MB. Recording took 0.5 s of a
27-minute run (`stats/<pid>.json`); peak memory 0.8 GB. The offline replay took 13
minutes with `--jobs 3` (1.2 GB over the four processes) and 26 minutes serially
(measured on the first record: 0.6 GB): a replay is not faster than the live run on
a CPU-bound batch, the server time it saves is small; `--jobs` and `--merge-only`
are what make it quick. The merge-only replay took 26 s (0.6 GB). Every one of
them gave the same bytes.

The merge-only key's table digest (`frame_digest`, every column and index level as
parquet stores it, computed on every call) costs about 0.05 s for the 19 400-row series
of a recorded TOF day (24 columns; 0.06 s for its 34-column stamped `_batch_ts.parquet`)
and about 1.2 s for 390 000 rows (format 5; measured 2026-11-16): it is computed only while
recording or replaying merge-only, once per table argument per file. The code identity a
record names (every file of the package hashed) costs about 10 ms, once per process.

## Known limits

Normal use is one
`peaky batch --record` process, then a separate `peaky replay` process (`--jobs` pools
included). No defect is known in that path except the first item
below. The other items need a Python process that does more than one run's work, or a
writer outside peaky's own processes.

- **Stats at exit.** A process writes its `stats/<pid>.json` (timings only) at exit, even
  into a record whose run has ended. It holds no answer and no replay reads it.
- **A child that starts its own run.** A child that shares the parent's recording session,
  connects, and then starts its own `run_batch` writes into the parent's open record. When it
  ends, it marks that record ended, so the parent's later answers are dropped. Keep one
  `run_batch` per process tree.
- **Check and write are not atomic.** `Store.put` checks the header, then writes. A write
  that passed its last check just before the run ended can still land.
- **A DIR run that ends before its first write** leaves no `RECORD.json`, and so no
  "ended" mark. A later child in the same session can still create a record in that
  directory.
- **Not exercised on real data yet:** a strict full (non-merge-only) replay, and a
  record made at the current format against a live server. The only real record checked so
  far is an older-format record (lenient merge-only replay, byte-identical outputs).
- **First answer per key within a run.** `timeseries_status` and `ensure_peak_timeseries`
  are keyed by the sample (and `retry_failed`) only, and a record keeps a key's first answer.
  A process that asks status, then ensures, then asks status again for one sample records the
  first status and replays it for both asks. No production caller does this.
- The cache-guard holes listed above (the stat family, native pyarrow I/O, non-Python
  children) and the signal limits (SIGKILL, signals other than SIGTERM and SIGHUP) still
  apply.
