"""THE EVIDENCE TOP-UP STAGE: each merged line gets the files its level test needs.

WHY. The per-file isotope tests of the evidence scale (levels.lines: test (a) on the committed
reading and on every competitor, test (b), the label-twin test (k), the isoline exclusion, the
matched-element vote) need a line testable in >= `levels.context.NMIN_FILES` files. A presence cover
reads a line in the few cover files that hold it; the episode and residual stages search only the
units they target, so a line a cover file already holds is never read again. On a campaign pool a
line stamped in 100+ files can be read in 2, keep a competitor no test can remove, and sit at 5a.

THE RULE. A line whose test is short of files is searched in the
pool files where THAT line is brightest, in descending order of the line's own measured signal, until
the test has its files or no further pool file holds the line. There is no file budget: the stop is
the evidence. A memory guard (`MemoryGuard`) may stop the stage as a crash guard only, and says so.

WHAT IS COUNTED -- the frozen level test, run on the files the stage can see (`plan`):

  * the pairs are the merged analyte rows; a pair's per-file observations are
    `levels.context.pairs_from_files` over the merge views (the per-file input the levels read);
  * the probe context is the levels' own (`context_of`, assign_batch: `levels.context.build_run_context`
    on the current merge views with the summary keys the levels read, and `levels.context.efficiency`):
    its width model, position-sigma window, measured element efficiency, spaces and calibrated windows;
  * the hypotheses are `levels.competitors.build_candidates`' -- the committed reading (its lines at
    its anchor shift) and every competitor the levels will enumerate (the run's space in the run's and
    each file's calibrated window, plus the engine's alternatives; D4 'uncounted' readings are none);
  * a file counts for a line when the frozen `levels.lines.eval_candidate` -- detection at DET_X /
    DET_X_MINOR x the file's height gate and DET_SNR on the predicted line S/N, the probe for an
    outcome (not shadowed, not occupied above the band, inside the scan) -- tests the line there.
    Read files are probed on their merge view (as the levels probe them), an unread pool file on its
    own peak list from the pool series (the stamped M0 row of the pair is the anchor);
  * a pair is SHORT when any hypothesis with a testable line has fewer than NMIN_FILES testable
    files on its best line; ``need`` is read on the weakest hypothesis.

Without a level context (`context_of` None or failing, said in the run log; summary `mode` 'proxy'
instead of 'level context') the stage counts on `ProbeCtx`: the readings' own frozen lines, the
engine's alternatives as competitors, EFF (0.9) for every element and the 1 ppm position window.

WHERE THIS DIFFERS FROM THE LEVELS (the stage runs before the batch checks and the levels):

  1. the isoline competitors (lines.isoline_competitors: the peak is another reading's isotope line)
     and q1_pass's unconfirmed-heteroatom rule (uncounted readings that then count) are not built;
     the post-level audit (tables/evidence_topup.csv `level_after`, `competitors_left_after`) shows
     what remained.
  2. the batch checks' vetoes are not known yet: no reading is 'refuted' in the probe (FileArr.refuted),
     and the isotope-line indexes (`prepare_indexes`) are not built.
  3. the context is the CURRENT files': a top-up file can later open a family (more competitors), move
     the efficiency, the position-sigma fit or the windows (run-wide couplings, below).
  4. roles in an unread file are unknown: every peak there is 'free' to the probe, so a peak a later
     reading would own ('occupied') is judged as the line's own.
  5. the gate of an unread file is `sampling.file_gate_cps` on its pool-series heights (no peak ids:
     the dedup is moot), the same definition as its run's PassConfig.height_cutoff.
  6. Orbitrap positive facts come from the whole stamped series (isoseries, no file minimum): the
     stage serves the refuting tests and the vote, never the series fact.

CANDIDATES. A pool file f is a candidate for pair P when the current stamp holds P's M0 line in f,
f does not read P, (P, f) was not tried in an earlier round, f was not run in full (a full search
already read f and said something else there: the vote's business) and, for a targeted file, P's
m/z is not inside what f's merge scope searched (a re-run would search it again). A targeted file
is a RE-RUN candidate: it is run again on the new targets only and spliced (`splice_rerun`): its
old merge-scope rows are kept as they were, only the new targets' scope rows are taken from the
re-run (their reading of their old targets cannot move).

ORDER. Candidates in descending order of P's stamped S/N in each file (the line's own signal, not
the file's TIC; height when the series carries no S/N), then height, then sample id. A candidate
the frozen test cannot use there (no short hypothesis gains a testable file) is passed over; once
the S/N of the next candidate puts every short hypothesis's best line under DET_SNR no later file
can count, and the pair is exhausted.

GROUPING. The picks of all short pairs are grouped per file: one targeted run per file whose targets
are the spans of every pair that picked it (`target_rows`), a span = the min..max m/z of the pair's
stamped M0 rows over the pool, its limits halfway to the neighbouring merged M0 line on each side
(merged lines, not the selection's unit territory: an unmerged unidentified neighbour can fall
inside a limit). `targeted.search_windows` widens every target by its isotope envelope and channel
partners, so the probed lines and the same-neutral partner rows sit in the search.

ROUNDS (assign_batch.run). A round plans on the current merge and stamp, runs its files, re-merges
once; the next round re-plans on the new readings (a pair a new reading created, a context shift).
It ends when no short pair has a candidate left. Each round tries at least one (pair, file) never
tried, so the loop is finite. Stops per pair: `reached`, `exhausted`, `unmerged`, `memory_guard`;
`skipped: <why>` when the stage did not run; the stage's `stop_reason` 'error' when it raised (the
run goes on with the files folded so far, re-merged once).

FOLLOW-UPS (inside a round, before its re-merge). A pick can fail to read its line (the engine reads
the peak otherwise, or not at all) or read it untestable. After the round's files run, each pair that
picked is re-counted on the files that read it (`read_check`: the pair's brightest M0 row in each new
merge view, as the levels read it) with the round's context; a pair still short walks its candidates
on (`follow_up`), and those files run at once. A failed read costs one more targeted file, never a
re-merge, a re-stamp and a context build (rounds[].n_followups, n_failed_reads).

THE NO-PROGRESS STOP. The follow-ups go on only while they shrink the
round's set of short lines: the first follow-up always runs (it retries the plan's failed reads), and
follow-up j+1 runs only when follow-up j's reads left fewer lines short than there were when j was
planned. When a follow-up does not shrink the set, the round's follow-ups stop and every line that
would have taken a further file is STALLED (stop `no_progress`): later rounds count it but pick no file
for it. Measured on a uronium 40-600 campaign pool: from the fourth follow-up the same 9 lines stayed
short while each follow-up added ~22 files, and the stage never ended. A backstop bounds the loops
whatever the data (MAX_FOLLOWUPS per round, MAX_ROUNDS; stop `cap`, the lines left marked the same
way); it is a loop guard, not a file budget, and the no-progress stop ends a run long before it. Both
are recorded: rounds[].followup_stop and rounds[].short_trace (the short count after the plan's reads
and after each follow-up's; followup_stop also names the memory guard when it stopped them), the
per-line stop in tables/evidence_topup.csv, n_no_progress / n_cap and stop_reason: `cap` when the
backstop stalled any line (a follow-up cap in any round, or MAX_ROUNDS), else `no_progress` when the
stage ended with a stalled line still short (exhausted lines may be short beside it). The two decisions
are the pure functions `short_after` and `follow_up_stop`.

UNNAMED PAIRS. A short pair that no read file's merge view names (its ion is read under another
pair's name, e.g. an [M+H]+ re-read of a pooled NH4 or urea-cluster pair) is not fed: a new file would
name the ion the same way, so no file can be counted for it (stop `unnamed`, n_unnamed). Measured on a
uronium 40-600 campaign pool: 10 of 11 stalled lines were such names, with 66 of 69 failed reads.

THE CRASH GUARD (`MemoryGuard`) checks twice per round and once per follow-up: before the plan (the
plan builds the levels' run context -- part of the levels term the guard projects -- and holds up to
FILEARR_CACHE unread files' peak arrays, projected per file at the levels' per-file bytes), and before
any files run. It projects to the levels peak; it never binds the stamp (one stamp at a time: the
re-merge builds the next stamp after the last reference to the old one is gone).

RECORDS. tables/evidence_topup.csv has one row per pair that was ever short (`round_short` = the round
it first was), with every file added for it; batch_summary selection.evidence_topup has the rounds,
one entry per re-run splice (`reruns`, per file `topup_rerun`: a file re-run twice keeps both), the
efficiency counted with (`eff_counted`) and the per-round wall times under `wall`. The guard readings
(`guard`, rounds[].guard) are readings of the environment, like the wall times: two identical runs
differ there. A top-up file's merged rows carry `stage` = residual (the merge's stage is cover or not
cover), and a re-run file's targeted record keeps its residual `n_targets`.

RUN-WIDE COUPLINGS (a comparison run reports their deltas). Added files also feed what the levels measure for
every pair: the element efficiency (>= NMIN files per pair: new pairs become eligible) and the 13C
band, the position-sigma fit, the 15N twin ratios, the families a file opens (FAMILY_MIN_FILES), the
batch checks over the level frames, and the same-neutral closure gives partner pairs extra files.
Each top-up file is a selected file: it raises n_files_selected and n_files_present in
tables/unidentified.csv for every unknown it holds, and it moves tables/jitter.csv and
predicted_satellites.csv (as a residual pick does).

Pure functions plus the `Planner` state (gates and series index cached across rounds); the wiring
lives in assign_batch.run.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict

import numpy as np
import pandas as pd

from peaky.assignment.levels import context as CX
from peaky.assignment.levels import lines as LN
from peaky.assignment.levels import space as SP

__version__ = "0.3.3"  # 0.3.3: evidence_topup.csv n_files_obs_after is a nullable integer column (blank, not 1.0, beside a row without a level); 0.3.2: a pair no read file names is not fed (stop unnamed); 0.3.1: short_after / follow_up_stop (the stop's decisions as pure functions); 0.3.0: the no-progress stop (stalled lines, stop no_progress) + loop backstop (stop cap); 0.2.0: in-round follow-ups, guard before the plan, records over rounds, pair= to the probe

POOL_DEFAULT = True           # `peaky pool`: on (campaign pools)
BATCH_DEFAULT = False         # `peaky batch`: off until its own comparison run (assign_batch module note, the stage)
EFF = 0.9                     # the element efficiency the stage predicts lines with (levels: measured, later)
MEM_GUARD_FRAC = 0.92         # the crash guard trips above this share of the cgroup limit
FILEARR_CACHE = 256           # unread files' peak arrays kept between candidates (LRU)
MEM_SAMPLE_FILES = 8          # files whose held frames the guard measures per round
TOPUP_ROLE = "topup"          # tables/selected_samples.csv role of a top-up pick
TOPUP_STAGE = "topup"         # per-file stats `stage` and n_files_by_stage key
STOP_REACHED, STOP_EXHAUSTED, STOP_GUARD = "reached", "exhausted", "memory_guard"
STOP_UNMERGED = "unmerged"     # the pair left the merged ledger (another reading won the vote)
STOP_NO_PROGRESS = "no_progress"   # a follow-up did not shrink the short set: the lines it would have fed stall
STOP_CAP = "cap"               # the loop backstop (MAX_FOLLOWUPS / MAX_ROUNDS) ended the walk
STOP_UNNAMED = "unnamed"       # no read file names the pair: its ion is read under another pair's name (e.g. an
                               # [M+H]+ re-read of a pooled NH4 / urea-cluster pair), so no file can be counted
MAX_FOLLOWUPS = 8              # follow-ups per round, backstop only (the no-progress stop ends them first)
MAX_ROUNDS = 8                 # rounds, backstop only
KIND_NEW, KIND_RERUN = "new", "rerun"
NOT_ASSESSED = "not assessed"   # `context_of`'s answer for a source the levels do not level (no run window)
STAGE_COLS = ["neutral_formula", "adduct", "mz", "tier", "round_short", "n_read_before", "limiting", "line",
              "line_ratio", "line_det_x", "n_testable_before", "need", "n_candidates", "added", "n_read_after",
              "n_testable_after", "stop", "round_stopped"]
TABLE_COLS = STAGE_COLS + ["level_after", "n_files_obs_after", "competitors_left_after", "committed_reasons_after"]


def nmin() -> int:
    """The levels' own file minimum, read at call time (`levels.context.NMIN_FILES`)."""
    return int(CX.NMIN_FILES)


def constants() -> dict:
    """The frozen level constants the stage counts with (recorded in the summary)."""
    return {"nmin": nmin(), "det_x": float(LN.DET_X), "det_x_minor": float(LN.DET_X_MINOR),
            "det_snr": float(LN.DET_SNR), "eff": float(EFF)}


# ---------------------------------------------------------------------------
# the probe context: what levels.lines.eval_candidate reads, built before the levels
# ---------------------------------------------------------------------------
class _Eff(dict):
    def get(self, k, default=None):   # every element at EFF (levels: context.efficiency)
        return EFF


class _Files(dict):
    """sid -> levels.context.FileArr, built on first use: a read file from its merge view (kept), an
    unread one from its pool-series rows (the last FILEARR_CACHE kept)."""

    def __init__(self, planner):
        super().__init__()
        self.p = planner
        self._unread: OrderedDict = OrderedDict()

    def __missing__(self, sid):
        fa = self.p._filearr(sid)
        self[sid] = fa
        if sid not in self.p.ledgers:
            self._unread[sid] = True
            while len(self._unread) > FILEARR_CACHE:
                k, _ = self._unread.popitem(last=False)
                self.pop(k, None)
        return fa


class ProbeCtx:
    """The attributes `levels.lines.eval_candidate` (and its 37Cl probe) read off a RunContext."""

    def __init__(self, planner, rp=None, tof_axis=None, purity: float | None = None):
        from peaky.chem import isotopes as ISO
        self.planner = planner
        self.rp = rp
        self.tof_axis = tof_axis
        self.purity = float(purity if purity is not None else ISO.LABEL_PURITY_15N)
        self.eff = _Eff()
        self.files = _Files(planner)
        self.gates = planner.gates
        self.labelled = False
        self.isolines: dict = {}
        self.cl37_flips = 0
        self.cl37_blend = 0

    def fwhm(self, mz) -> float:
        return float(self.rp.fwhm(mz)) if self.rp is not None else CX.DEFAULT_FWHM_DA

    def tol_da(self, mz, h_exp) -> float:
        if self.tof_axis is not None:
            return max(CX.ORBI_MIN_PPM * mz * 1e-6, CX.TOF_POS_FWHM * self.fwhm(mz))
        return CX.ORBI_MIN_PPM * mz * 1e-6

    def lines(self, counts: dict, fwhm: float, anchor_shift: float) -> list:
        out = LN.cand_lines(counts, fwhm, anchor_shift, self.purity)
        return LN.tof_lines(out) if self.tof_axis is not None else out


class _Gates(dict):
    def __init__(self, planner):
        super().__init__()
        self.p = planner

    def __missing__(self, sid):
        g = self.p._gate(sid)
        self[sid] = g
        return g


# ---------------------------------------------------------------------------
# the planner
# ---------------------------------------------------------------------------
def _pairkey(n, a) -> str:
    return f"{n}|{a}"


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


class Planner:
    """One run's top-up planner. `series` = the pool series with the current stamp's columns
    (sample_item_id, mz, height[, signal_to_noise], role, neutral_formula, adduct); `ledgers` = sid
    -> merge view; `read_gates` = sid -> the height gate the levels read for a read file
    (stats height_gate_cps, else noise_edge_cps); `full_run` = files run in full; `scopes` = sid ->
    the merge-scope intervals of a targeted file; `x_edge` / `gate_cps` = the gate of an unread file
    (sampling.file_gate_cps)."""

    def __init__(self, *, rp=None, tof_axis=None, purity=None, x_edge=None, gate_cps=None, context_of=None):
        self.rp, self.tof_axis = rp, tof_axis
        self.context_of = context_of         # (ledgers, facts) -> the levels' RunContext | None (module note)
        self.level_context = False
        self.not_assessed = False
        self.n_pairs_proxy = 0               # pairs whose levels' candidates could not be built (own lines used)
        self.x_edge, self.gate_cps = x_edge, gate_cps
        self.ledgers: dict = {}
        self.read_gates: dict = {}
        self.series_gate: dict = {}         # cached across rounds (once, not per round)
        self.gates = _Gates(self)
        self.ctx = ProbeCtx(self, rp=rp, tof_axis=tof_axis, purity=purity)
        self._ser = None
        self._starts = None
        self._sids = None
        self._cand = self._spans = self._recs = self._facts = None

    # -- per-round state ---------------------------------------------------------------
    def update(self, *, series: pd.DataFrame, ledgers: dict, read_gates: dict) -> None:
        """The current merge's views, gates and stamp (called once per round)."""
        self.ledgers = ledgers
        self.read_gates = dict(read_gates)
        # a read file's gate / peaks follow its current view; an unread file's stay cached
        for sid in list(self.gates):
            if sid in ledgers:
                del self.gates[sid]
        for sid in list(self.ctx.files):
            if sid in ledgers:
                del self.ctx.files[sid]
        # the stamp itself is referenced, never copied (a pool's series is millions of rows); the
        # per-file row index is one int32 order over the sample codes
        sid = series["sample_item_id"]
        if isinstance(sid.dtype, pd.CategoricalDtype):
            codes, uniq = sid.cat.codes.to_numpy(), sid.cat.categories
        else:
            codes, uniq = pd.factorize(sid, sort=False)
        order = np.argsort(codes, kind="mergesort").astype(np.int32)
        self._ser = series
        self._order = order
        sc = codes[order]
        self._sids = {str(u): i for i, u in enumerate(uniq)}
        self._starts = np.searchsorted(sc, np.arange(len(uniq) + 1), "left")
        del codes, sc

    def release(self) -> None:
        """Drop the references to this round's stamp (so the next merge can free it) and its plan's state."""
        self._ser = self._order = self._starts = self._sids = None
        self._cand = self._spans = self._recs = self._facts = None

    def n_series_files(self) -> int:
        """Files the current stamp holds (0 before `update` / after `release`)."""
        return len(self._sids) if self._sids is not None else 0

    def refresh(self, sids, read_gates: dict) -> None:
        """Files just run (or re-run) inside a round: their peak arrays and gates are rebuilt from their
        new merge views (the shared `ledgers` dict) on next use, at the gates their runs report."""
        self.read_gates.update({str(k): v for k, v in read_gates.items()})
        for sid in map(str, sids):
            self.ctx.files.pop(sid, None)
            getattr(self.ctx.files, "_unread", {}).pop(sid, None)
            self.gates.pop(sid, None)

    # -- the in-round follow-up ----------------------------------------------------------
    def read_check(self, picked: dict) -> dict:
        """pairkey -> (the pair's observations now: those it had at the plan, those of the files the
        follow-ups read it in before, and those of `picked[pairkey]`'s files that read it -- the brightest
        M0 row of the pair in each file's current merge view, as `levels.context.pairs_from_files` reads
        it), [the picked files that did not read it]."""
        keys = {self._recs[pk]["key"] for pk in picked}
        sids = sorted({s for v in picked.values() for s in v if s in self.ledgers})
        f = self._facts
        f = f[[(n, a) in keys for n, a in zip(f["neutral_formula"], f["adduct"])]]
        got = CX.pairs_from_files({s: self.ledgers[s] for s in sids}, f)
        out = {}
        for pk, ss in picked.items():
            rec = self._recs[pk]
            ss = set(map(str, ss))
            new = [o for o in (got.get(rec["key"]) or {}).get("obs", []) if o["sid"] in ss]
            have = {o["sid"] for o in new}
            rec["obs_now"] = [o for o in rec["obs_now"] if o["sid"] not in have] + new
            out[pk] = (list(rec["obs_now"]), sorted(ss - have))
        return out

    def follow_up(self, obs_of: dict, *, full_run=(), scopes=None, tried=frozenset()) -> dict:
        """THE IN-ROUND FOLLOW-UP: each pair of `obs_of` (pairkey -> its observations now, `read_check`)
        re-counted with this round's context on the files that read it; still short, its candidates are
        walked on in the order of its own signal (the tried ones skipped), as `plan` walks them. Returns
        {files: {sid: {kind, pairs, rows}}, picks: {pairkey: [(sid, kind, S/N)]}, short: [pairkey]} -- the
        files to run before the round's one re-merge, and the pairs of `obs_of` still short (with or without a
        candidate left: the no-progress stop counts them)."""
        nm = nmin()
        full_run = set(map(str, full_run))
        scopes = scopes or {}
        files: dict = {}
        picks: dict = {}
        short: list = []
        for pk, obs in obs_of.items():
            rec = self._recs[pk]
            counts = [count_testable(self.ctx, h, obs, pk, pair=rec.get("pair")) for h in rec["hyps"]]
            st = _state(rec["hyps"], counts, nm)
            if st is not None and st["short"]:
                short.append(pk)
            rows = self._cand.get(rec["key"])
            if st is None or not st["short"] or rows is None or not len(rows):
                continue
            sub = dict(rec, counts=counts, picks=[], n_candidates=0)
            self._take(sub, rows, {o["sid"] for o in obs}, full_run, scopes, tried, nm)
            rec["n_candidates"] += sub["n_candidates"]
            if sub["picks"]:
                picks[pk] = sub["picks"]
                for sid, kind, _sn in sub["picks"]:
                    files.setdefault(sid, {"kind": kind, "pairs": []})["pairs"].append(pk)
        for sid, f in files.items():
            f["rows"] = target_rows([self._spans[self._recs[pk]["key"]] for pk in f["pairs"]])
        return {"files": files, "picks": picks, "short": sorted(short)}

    def _rows_of(self, sid) -> pd.DataFrame:
        i = self._sids.get(str(sid))
        if i is None:
            return self._ser.iloc[0:0]
        cols = [c for c in ("sample_item_id", "mz", "height", "signal_to_noise") if c in self._ser.columns]
        return self._ser.iloc[self._order[self._starts[i]:self._starts[i + 1]]][cols]

    def _gate(self, sid) -> float:
        if sid in self.ledgers:
            g = self.read_gates.get(sid)
            if _finite(g) and float(g) > 0:
                return float(g)
            return float(self.ctx.files[sid].edge)
        if sid not in self.series_gate:
            from peaky.batch import sampling as SS
            rows = self._rows_of(sid)
            g = SS.file_gate_cps(rows, x_edge=self.x_edge, gate_cps=self.gate_cps).get(str(sid), np.nan)
            if not (_finite(g) and float(g) > 0):
                h = pd.to_numeric(rows["height"], errors="coerce").to_numpy(float)
                h = h[np.isfinite(h) & (h > 0)]
                g = float(np.percentile(h, CX.EDGE_PERCENTILE)) if len(h) else np.nan
            self.series_gate[sid] = float(g)
        return self.series_gate[sid]

    def _filearr(self, sid):
        if sid in self.ledgers:
            return CX.FileArr(self.ledgers[sid], self.read_gates.get(sid, np.nan))
        rows = self._rows_of(sid)
        led = pseudo_ledger(rows, sid)
        return CX.FileArr(led, self._gate(sid))

    # -- one round's plan --------------------------------------------------------------
    def plan(self, merged: pd.DataFrame, *, full_run=(), scopes=None, tried=frozenset(), stalled=None,
             log=None) -> dict:
        """Plan one round (module note): {pairs: {pairkey: record}, files: {sid: {kind, pairs, rows}},
        n_pairs, n_short, n_short_with_candidate, n_stalled}. `stalled` = pairkey -> stop (STOP_NO_PROGRESS /
        STOP_CAP) of the lines an earlier round stopped feeding: counted, never given a file."""
        stalled = stalled or {}
        nm = nmin()
        scopes = scopes or {}
        full_run = set(map(str, full_run))
        facts = merged_facts(merged)
        self._use_context(facts)
        if self.not_assessed:
            # the levels level no pair of this source (levels.source.no_run_window): no test to serve
            return {"pairs": {}, "files": {}, "n_pairs": 0, "n_short": 0, "n_short_with_candidate": 0,
                    "n_stalled": 0, "not_assessed": True}
        pairs = CX.pairs_from_files(self.ledgers, facts)
        tiers = {(n, a): t for n, a, t in zip(facts["neutral_formula"], facts["adduct"], facts["tier"])}
        recs: dict = {}
        short_keys = []
        for k, pr in pairs.items():
            try:
                hyps = hypotheses(self.ctx, pr)
            except ValueError:
                # the levels' enumeration refused this pair (a non-finite window): its own lines and the engine's
                # alternatives, counted
                hyps = hypotheses(self.ctx, pr, level_candidates=False)
                self.n_pairs_proxy += 1
            if not hyps:
                continue
            counts = [count_testable(self.ctx, h, pr["obs"], pr["pairkey"], pair=pr) for h in hyps]
            st = _state(hyps, counts, nm)
            if st is None:
                continue
            rec = dict(key=k, pairkey=pr["pairkey"], mz=pr["mz"], n_read=len(pr["obs"]), hyps=hyps, counts=counts,
                       before=st, after=st, picks=[], n_candidates=0, stop=None, tier=tiers.get(k), pair=pr,
                       obs_now=list(pr["obs"]))
            recs[pr["pairkey"]] = rec
            if st["short"]:
                short_keys.append(pr["pairkey"])
        n_stalled = 0
        for pk in short_keys:
            if pk in stalled:
                recs[pk]["stop"] = stalled[pk]
                n_stalled += 1
            elif not recs[pk]["n_read"]:
                # no read file's merge view names the pair (the merge reads the ion under another pair's name):
                # a new file would name it the same way, so no file can be counted for it
                recs[pk]["stop"] = STOP_UNNAMED
        cand = self._candidates({recs[k]["key"] for k in short_keys
                                 if k not in stalled and recs[k]["stop"] != STOP_UNNAMED})
        files: dict = {}
        for pk in short_keys:
            rec = recs[pk]
            if pk in stalled or rec["stop"] == STOP_UNNAMED:
                continue
            obs_sids = {o["sid"] for o in pairs[rec["key"]]["obs"]}
            rows = cand.get(rec["key"])
            if rows is None or not len(rows):
                rec["stop"] = STOP_EXHAUSTED
                rec["after"] = rec["before"]
                continue
            self._take(rec, rows, obs_sids, full_run, scopes, tried, nm)
            for sid, kind, _sn in rec["picks"]:
                f = files.setdefault(sid, {"kind": kind, "pairs": []})
                f["pairs"].append(pk)
        spans = pair_spans(cand, merged)
        for sid, f in files.items():
            f["rows"] = target_rows([spans[recs[pk]["key"]] for pk in f["pairs"]])
        # kept for this round's follow-ups (`read_check`, `follow_up`); dropped by `release`
        self._cand, self._spans, self._recs, self._facts = cand, spans, recs, facts
        n_short = len(short_keys)
        n_with = sum(1 for pk in short_keys if recs[pk]["picks"])
        return {"pairs": recs, "files": files, "n_pairs": len(recs), "n_short": n_short,
                "n_short_with_candidate": n_with, "n_stalled": n_stalled}

    def _use_context(self, facts) -> None:
        """This round's probe context: the levels' own RunContext on the current merge views when the
        caller builds one (`context_of`: competitors, element efficiency, position window and spaces as
        the levels read them), its files / gates extended to the unread pool files; else ProbeCtx."""
        rc = self.context_of(self.ledgers, facts) if self.context_of is not None else None
        self.not_assessed = isinstance(rc, str) and rc == NOT_ASSESSED
        if self.not_assessed:
            return
        if rc is None:
            self.ctx = ProbeCtx(self, rp=self.rp, tof_axis=self.tof_axis, purity=self.ctx.purity)
            self.level_context = False
            return
        files = _Files(self)
        files.update(rc.files)
        gates = _Gates(self)
        gates.update(rc.gates)
        rc.files, rc.gates = files, gates
        self.gates = gates
        self.ctx = rc
        self.level_context = True

    def _candidates(self, keys: set) -> dict:
        """(n, a) -> the stamped M0 rows of the short pairs (one per file: the tallest)."""
        s = self._ser
        if not keys or s is None or not len(s) or "neutral_formula" not in s.columns:
            return {}
        ns = {k[0] for k in keys}
        ads = {k[1] for k in keys}
        m = s["neutral_formula"].isin(ns).to_numpy(dtype=bool) & s["adduct"].isin(ads).to_numpy(dtype=bool)
        if "role" in s.columns:
            m = m & s["role"].eq("M0").to_numpy(dtype=bool, na_value=False)
        cols = [c for c in ("sample_item_id", "mz", "height", "signal_to_noise", "neutral_formula", "adduct")
                if c in s.columns]
        sub = s.loc[m, cols]
        out = {}
        if not len(sub):
            return out
        sub = sub.assign(h_=pd.to_numeric(sub["height"], errors="coerce"))
        sub = sub.sort_values("h_", ascending=False, kind="mergesort")
        for (n, a), g in sub.groupby(["neutral_formula", "adduct"], sort=False):
            if (n, a) in keys:
                out[(n, a)] = g.drop_duplicates("sample_item_id")
        return out

    def _take(self, rec, rows, obs_sids, full_run, scopes, tried, nm) -> None:
        """Walk P's candidate files in the order of P's own signal; take the ones the frozen test can use
        until no hypothesis is short (`reached`) or none is left (`exhausted`)."""
        sn = pd.to_numeric(rows["signal_to_noise"], errors="coerce") if "signal_to_noise" in rows.columns \
            else pd.Series(np.nan, index=rows.index)
        rank_sn = bool(np.isfinite(sn.to_numpy(float)).any())
        r = rows.assign(sn_=sn.fillna(-np.inf) if rank_sn else -np.inf,
                        sid_=rows["sample_item_id"].astype(str))
        r = r.sort_values(["sn_", "h_", "sid_"], ascending=[False, False, True], kind="mergesort")
        counts = [dict(c) for c in rec["counts"]]
        hyps = rec["hyps"]
        mz0 = rec["mz"]
        st = _state(hyps, counts, nm)
        n_cand = 0
        for row in r.itertuples(index=False):
            if not st["short"]:
                break
            sid = row.sid_
            if sid in obs_sids or (rec["pairkey"], sid) in tried or sid in full_run:
                continue
            kind = KIND_RERUN if sid in self.ledgers else KIND_NEW
            if kind == KIND_RERUN and _inside(scopes.get(sid), mz0):
                continue
            s_ = float(row.sn_) if rank_sn and np.isfinite(row.sn_) else np.nan
            if rank_sn and np.isfinite(s_) and not _snr_can_detect(hyps, counts, s_, nm, self.ctx):
                break           # the S/N of every later file is lower: none can detect a short line
            n_cand += 1
            o = anchor_obs(self, sid, row)
            gain = False
            for h, c in zip(hyps, counts):
                if not h["testable"] or max(c.values(), default=0) >= nm:
                    continue
                got = count_testable(self.ctx, h, [o], rec["pairkey"], pair=rec.get("pair"))
                for lab, v in got.items():
                    if v:
                        c[lab] = c.get(lab, 0) + v
                        gain = True
            if gain:
                rec["picks"].append((sid, kind, s_))
                st = _state(hyps, counts, nm)
        rec["n_candidates"] = n_cand
        rec["after"] = st
        rec["stop"] = STOP_REACHED if not st["short"] else (None if rec["picks"] else STOP_EXHAUSTED)


def _inside(intervals, mz) -> bool:
    if not intervals:
        return False
    return any(lo <= mz <= hi for lo, hi in intervals)


def _snr_can_detect(hyps, counts, sn, nm, ctx) -> bool:
    """Whether a file whose anchor S/N is `sn` can detect any line of a still-short hypothesis
    (DET_SNR on the predicted line S/N, EFF applied): False ends the walk (S/N only falls)."""
    for h, c in zip(hyps, counts):
        if not h["testable"] or max(c.values(), default=0) >= nm:
            continue
        for L in h["lines"]:
            if L["testable"] and sn * L["ratio"] * _eff(ctx, L) >= LN.DET_SNR:
                return True
    return False


def _eff(ctx, L) -> float:
    """The efficiency eval_candidate applies to line L (the minimum over its elements)."""
    return min([ctx.eff.get(e, 1.0) for e in L["elements"]] or [1.0])


def pseudo_ledger(rows: pd.DataFrame, sid) -> pd.DataFrame:
    """An unread file's peak list (pool-series rows) in the shape levels.context.FileArr reads:
    every peak role 'unsearched' (no reading known), its own synthetic peak id."""
    n = len(rows)
    return pd.DataFrame({"mz": pd.to_numeric(rows["mz"], errors="coerce").to_numpy(float),
                         "height": pd.to_numeric(rows["height"], errors="coerce").to_numpy(float),
                         "area": pd.to_numeric(rows["height"], errors="coerce").to_numpy(float),
                         "role": ["unsearched"] * n, "parent_peak_id": [None] * n,
                         "peak_id": [f"{sid}#{i}" for i in range(n)],
                         "neutral_formula": [None] * n, "adduct": [None] * n})


def anchor_obs(planner: Planner, sid, row) -> dict:
    """The observation of a pair in an unread (or re-run) file: its stamped M0 row, with the pseudo peak
    id of that row in the file's peak array."""
    fa = planner.ctx.files[sid]
    mz, h = float(row.mz), float(row.h_) if np.isfinite(row.h_) else 0.0
    if sid in planner.ledgers:
        lo, hi = fa.window(mz, max(1e-6 * mz, 1e-4))
        pid = str(fa.pid[lo + int(np.argmax(fa.h[lo:hi]))]) if hi > lo else ""
    else:
        j = int(np.argmin(np.abs(fa.mz - mz))) if len(fa.mz) else -1
        pid = str(fa.pid[j]) if j >= 0 else ""
    sn = getattr(row, "signal_to_noise", np.nan)
    return dict(sid=sid, mz=mz, h=h, area=h, pid=pid, snr=float(sn) if _finite(sn) else np.nan, ppm=np.nan)


def merged_facts(merged: pd.DataFrame) -> pd.DataFrame:
    """The merged analyte pairs as the facts frame `pairs_from_files` reads (one row per pair)."""
    if merged is None or not len(merged) or not {"neutral_formula", "adduct", "mz"} <= set(merged.columns):
        return pd.DataFrame(columns=["neutral_formula", "adduct", "mz", "ion", "ppm", "tier"])
    m = merged
    if "role" in m.columns:
        m = m[m["role"].astype(str) == "M0"]
    m = m[m["neutral_formula"].notna() & m["adduct"].notna()]
    m = m[(m["neutral_formula"].astype(str) != "") & (m["adduct"].astype(str) != "")]
    m = m.drop_duplicates(["neutral_formula", "adduct"])
    ion = m["ion_formula"] if "ion_formula" in m.columns else pd.Series(None, index=m.index)
    tier = m["tier"] if "tier" in m.columns else pd.Series(None, index=m.index)
    return pd.DataFrame({"neutral_formula": m["neutral_formula"].astype(str).to_numpy(),
                         "adduct": m["adduct"].astype(str).to_numpy(),
                         "mz": pd.to_numeric(m["mz"], errors="coerce").to_numpy(float),
                         "ion": ion.to_numpy(), "ppm": np.nan, "tier": tier.to_numpy()})


def hypotheses(ctx: ProbeCtx, pr: dict, level_candidates: bool = True) -> list:
    """The committed reading (its lines at the frozen anchor shift) and its competitors among the
    engine's alternatives of its M0 rows (another ion: the same element counts are one ion read
    another way); each with its frozen lines and whether any is testable."""
    n, a = pr["key"]
    counts0 = SP.ion_counts_of(n, a, pr.get("ion"))
    if not counts0:
        return []
    if level_candidates and getattr(ctx, "space", None) is not None:
        # the levels' own candidates (competitors.build_candidates: the run's space in the calibrated
        # windows plus the engine's alternatives; D4 'uncounted' readings are no competitors)
        from peaky.assignment.levels import competitors as CP
        cands = CP.build_candidates(ctx, pr)[0]
        out = [dict(name=c["name"], kind="committed" if c["kind"] == "committed" else "competitor",
                    lines=c["lines"]) for c in cands]
        for h in out:
            h["testable"] = any(L["testable"] for L in h["lines"])
        return out
    mz = pr["mz"]
    fw = ctx.fwhm(mz)
    ash = CX._anchor_shift(mz, n, a)
    out = [dict(name=f"{n} {a}", kind="committed", lines=ctx.lines(counts0, fw, ash))]
    seen = {tuple(sorted(counts0.items()))}
    for item in pr.get("alts", ()):
        alt = item[0]
        cnt = SP.ion_counts_of(alt["formula"], alt["adduct"])
        key = tuple(sorted(cnt.items()))
        if not cnt or key in seen:
            continue
        seen.add(key)
        out.append(dict(name=f"{alt['formula']} {alt['adduct']}", kind="competitor", lines=ctx.lines(cnt, fw, 0.0)))
    for h in out:
        h["testable"] = any(L["testable"] for L in h["lines"])
    return out


def count_testable(ctx: ProbeCtx, hyp: dict, obs: list, pairkey: str, pair=None) -> dict:
    """label -> files where the frozen eval_candidate tests the line (n_test), over `obs`. `pair` = the
    pair's record (`levels.context.pairs_from_files`): its `own_pk` (a [M+^NO3]- reading's 14N twin) is
    probed as free, as the levels probe it."""
    if not hyp["testable"] or not obs:
        return {L["label"]: 0 for L in hyp["lines"] if L["testable"]}
    recs = LN.eval_candidate(ctx, {"lines": hyp["lines"]}, obs, pairkey, pair=pair)
    return {r["L"]["label"]: int(r["n_test"]) for r in recs}


def _state(hyps, counts, nm):
    """{short, limiting, best, need, line} over the hypotheses with a testable line; None when none
    has one (no isotope test exists for the pair: never short)."""
    best = []
    for h, c in zip(hyps, counts):
        if not h["testable"] or not c:
            continue
        lab, v = max(c.items(), key=lambda kv: (kv[1], _ratio(h, kv[0]), kv[0]))
        best.append((v, h, lab))
    if not best:
        return None
    v, h, lab = min(best, key=lambda t: (t[0], t[1]["kind"] != "committed"))
    L = next(x for x in h["lines"] if x["label"] == lab)
    own = next((b[0] for b in best if b[1]["kind"] == "committed"), None)
    return {"short": v < nm, "limiting": h["name"], "limiting_kind": h["kind"], "best": int(v),
            "own_best": own, "need": max(0, nm - int(v)), "line": lab, "ratio": float(L["ratio"]),
            "det_x": float(L["det_x"])}


def _ratio(h, lab) -> float:
    return next((float(L["ratio"]) for L in h["lines"] if L["label"] == lab), 0.0)


def pair_spans(cand: dict, merged: pd.DataFrame) -> dict:
    """(n, a) -> [lo, hi, lo_lim, hi_lim]: the pair's stamped M0 rows' m/z span over the pool, its limits
    halfway to the neighbouring merged M0 line on each side."""
    f = merged_facts(merged)
    ms = np.sort(f["mz"].to_numpy(float))
    ms = ms[np.isfinite(ms)]
    out = {}
    for k, rows in cand.items():
        mz = pd.to_numeric(rows["mz"], errors="coerce").to_numpy(float)
        mz = mz[np.isfinite(mz)]
        if not len(mz):
            continue
        lo, hi = float(mz.min()), float(mz.max())
        c = 0.5 * (lo + hi)
        mine = f.loc[(f["neutral_formula"] == k[0]) & (f["adduct"] == k[1]), "mz"].to_numpy(float)
        own = float(mine[0]) if len(mine) and np.isfinite(mine[0]) else c
        below = ms[ms < own - 1e-9]
        above = ms[ms > own + 1e-9]
        lo_lim = 0.5 * (own + below[-1]) if len(below) else -np.inf
        hi_lim = 0.5 * (own + above[0]) if len(above) else np.inf
        out[k] = [min(lo, own), max(hi, own), min(lo_lim, lo), max(hi_lim, hi)]
    return out


def target_rows(spans: list) -> np.ndarray:
    """One file's targets as targeted._target_array's (n, 4) [lo, hi, lo_lim, hi_lim], in m/z order."""
    from peaky.assignment import targeted as TGT
    a = TGT._target_array(np.asarray(spans, dtype=float).reshape(-1, 4))
    return a[np.argsort(a[:, 0], kind="mergesort")]


# ---------------------------------------------------------------------------
# re-runs: the old scope kept, the new targets' scope spliced in
# ---------------------------------------------------------------------------
_LINKS = ("parent_peak_id", "host_peak_id", "ion_only_of")


def splice_rerun(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """A re-run targeted file's ledger: its OLD ledger with the NEW run's merge-scope rows taken in
    where the old scope does not reach (a new-scope row linked to an old-scope row stays out, with its
    whole link component: the old reading of that component stands). The merge scope becomes the
    union. Returns (ledger, {n_old_scope, n_taken, n_held_out, n_old_scope_read_otherwise})."""
    from peaky.assignment import targeted as TGT
    pid_o = old["peak_id"].astype(str)
    pid_n = new["peak_id"].astype(str)
    sc_o = old[TGT.MERGE_COL].map(TGT._truthy).to_numpy(bool) if TGT.MERGE_COL in old.columns \
        else np.ones(len(old), bool)
    sc_n = new[TGT.MERGE_COL].map(TGT._truthy).to_numpy(bool) if TGT.MERGE_COL in new.columns \
        else np.zeros(len(new), bool)
    old_ids = set(pid_o[sc_o])
    take = sc_n & ~pid_n.isin(old_ids).to_numpy()
    held = 0
    new_ids = set(pid_n)
    refs_n = {c: new[c].astype(object).where(new[c].notna(), None).to_numpy() for c in _LINKS if c in new.columns}
    refs_o = set()
    for c in _LINKS:
        if c in old.columns:
            refs_o |= {str(x) for x, k in zip(old[c], sc_o) if k and x is not None and not pd.isna(x) and str(x)}
    while True:
        tk = set(pid_n[take])
        bad = take & pid_n.isin(refs_o).to_numpy()          # an old-scope row points at it
        for r in refs_n.values():
            # it points at an old-scope row, or at a row of the re-run that is not taken
            bad |= take & np.array([x is not None and str(x) != "" and (str(x) in old_ids or
                                                                        (str(x) in new_ids and str(x) not in tk))
                                    for x in r], bool)
        if not bad.any():
            break
        held += int(bad.sum())
        take &= ~bad
    taken_ids = set(pid_n[take])
    # the old scope rows the re-run read otherwise (a diagnostic: those rows are not taken)
    # ... counted only where the re-run SEARCHED the row (an unsearched row read nothing)
    cmp_cols = [c for c in ("role", "neutral_formula", "adduct") if c in old.columns and c in new.columns]
    o_sc = old.loc[sc_o, ["peak_id", *cmp_cols]].assign(peak_id=lambda d: d["peak_id"].astype(str))
    srch = new[TGT.TARGET_COL].map(TGT._truthy).to_numpy(bool) if TGT.TARGET_COL in new.columns \
        else np.ones(len(new), bool)
    if "role" in new.columns:
        srch = srch & (new["role"].astype(str).to_numpy() != "unsearched")
    n_all = new.loc[srch, ["peak_id", *cmp_cols]].assign(peak_id=lambda d: d["peak_id"].astype(str))
    j = o_sc.merge(n_all, on="peak_id", how="inner", suffixes=("_o", "_n"))
    n_other = int(sum(any(str(r[f"{c}_o"]) != str(r[f"{c}_n"]) for c in cmp_cols) for _, r in j.iterrows())) \
        if len(j) and cmp_cols else 0
    keep_old = old[~pid_o.isin(taken_ids).to_numpy()]
    add = new[take].copy()
    pos = {p: i for i, p in enumerate(pid_o)}
    out = pd.concat([keep_old, add], ignore_index=False, sort=False)
    key = [pos.get(str(p), len(pos) + i) for i, p in enumerate(out["peak_id"].astype(str))]
    out = out.assign(_k=key).sort_values("_k", kind="mergesort").drop(columns="_k").reset_index(drop=True)
    in_new = out["peak_id"].astype(str).isin(taken_ids).to_numpy()
    in_old = out["peak_id"].astype(str).isin(old_ids).to_numpy()
    out[TGT.MERGE_COL] = in_new | in_old
    return out, {"n_old_scope": int(sc_o.sum()), "n_taken": int(take.sum()), "n_held_out": held,
                 "n_old_scope_read_otherwise": n_other, "taken_ids": sorted(taken_ids)}


# ---------------------------------------------------------------------------
# the crash guard
# ---------------------------------------------------------------------------
#: the figure the guard judged on (`cgroup_memory(basis=True)`): the memory the kernel cannot reclaim
#: without swap -- memory.stat anon + shmem (files on a RAM disk are charged there) + slab_unreclaimable
#: + kernel_stack + pagetables, each term where the file has it -- else memory.current minus the
#: reclaimable inactive file cache, else memory.current itself, which counts the page cache: a guard
#: on it trips on cache that the kernel would drop, and whether it trips then depends on the machine
MEM_UNRECLAIMABLE_KEYS = ("anon", "shmem", "slab_unreclaimable", "kernel_stack", "pagetables")
MEM_BASIS_ANON = "anon+unreclaimable"
MEM_BASIS_NO_INACTIVE_FILE = "current-inactive_file"
MEM_BASIS_CURRENT = "current"


def _memory_stat(path: str) -> dict:
    """memory.stat of the cgroup at `path` as {key: int}; {} when it cannot be read."""
    out: dict = {}
    try:
        with open(os.path.join(path, "memory.stat")) as fh:
            for ln in fh:
                parts = ln.split()
                if len(parts) == 2:
                    try:
                        out[parts[0]] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        return {}
    return out


def cgroup_memory(*, basis: bool = False, base: str = "/sys/fs/cgroup",
                  proc_cgroup: str = "/proc/self/cgroup") -> tuple | None:
    """(the memory this process's cgroup uses, the tightest memory.max on its path to the root) in
    bytes, or None outside a cgroup v2 limit. The use is the unreclaimable memory (the sum of the
    MEM_UNRECLAIMABLE_KEYS memory.stat holds, when it holds `anon`), else memory.current minus
    memory.stat `inactive_file`, else memory.current (the MEM_BASIS_* order); `basis=True` adds the
    name of the figure used as a third item."""
    try:
        with open(proc_cgroup) as fh:
            rel = next((ln.split("::", 1)[1].strip() for ln in fh if ln.startswith("0::")), None)
    except OSError:
        return None
    if rel is None:
        return None
    path = os.path.normpath(base + rel)
    try:
        with open(os.path.join(path, "memory.current")) as fh:
            cur = int(fh.read().strip())
    except (OSError, ValueError):
        return None
    stat = _memory_stat(path)
    if "anon" in stat:
        used, how = sum(stat[k] for k in MEM_UNRECLAIMABLE_KEYS if k in stat), MEM_BASIS_ANON
    elif "inactive_file" in stat:
        used, how = max(0, cur - stat["inactive_file"]), MEM_BASIS_NO_INACTIVE_FILE
    else:
        used, how = cur, MEM_BASIS_CURRENT
    lim = None
    p = path
    while p.startswith(base):
        try:
            with open(os.path.join(p, "memory.max")) as fh:
                v = fh.read().strip()
            if v != "max":
                lim = int(v) if lim is None else min(lim, int(v))
        except (OSError, ValueError):
            pass
        if p == base:
            break
        p = os.path.dirname(p)
    if not lim:
        return None
    return (used, lim, how) if basis else (used, lim)


def cgroup_memory_basis() -> tuple | None:
    """`cgroup_memory(basis=True)`: the guard's default reader."""
    return cgroup_memory(basis=True)


def frame_bytes(df) -> int:
    try:
        return int(df.memory_usage(deep=True, index=True).sum()) if df is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def filearr_bytes(fa) -> int:
    return int(sum(getattr(fa, a).nbytes for a in ("mz", "h", "a", "role", "art", "parent", "pid", "pk", "label")
                   if hasattr(getattr(fa, a, None), "nbytes")))


class MemoryGuard:
    """The crash guard (never the control). Before a round it projects the run's peak to the LEVELS,
    the run's largest step after the stage: memory.current now + per new file (its held per-file
    frames + its levels share) + the levels' own part for the files already read and for the series
    rows. Per-file terms are measured on this run's held frames (`measure`): the held frames of a
    read file (full ledger, merge view, level frame, vote rows) and the levels' per-file copy (the
    re-read merge view + its FileArr). The series term is one copy of the levels' series columns.
    Tripped above MEM_GUARD_FRAC x the tightest cgroup limit. `reader` () -> (used, limit[, basis]) |
    None; the record's `memory_basis` names the figure `used` is (MEM_BASIS_*; 'current' when the
    reader does not say)."""

    def __init__(self, reader=cgroup_memory_basis, frac: float = MEM_GUARD_FRAC):
        self.reader = reader
        self.frac = float(frac)
        self.last: dict | None = None

    def check(self, *, n_new: int, n_rerun: int, n_read: int, per_file_held: float, per_file_levels: float,
              series_bytes: float, extra_bytes: float = 0.0, at: str = "files") -> dict | None:
        """None = no limit known (no guard); else the projection record with `tripped`. `at` = the step
        checked: 'plan' (before a round's plan: `extra_bytes` = the unread files' peak arrays the plan may
        hold, the level context being part of the levels term) or 'files' (before its files run)."""
        if self.reader is None:
            return None
        got = self.reader()
        if not got:
            return None
        cur, lim = got[0], got[1]
        how = str(got[2]) if len(got) > 2 else MEM_BASIS_CURRENT
        levels_now = n_read * per_file_levels + series_bytes
        add = n_new * (per_file_held + per_file_levels) + n_rerun * per_file_held + float(extra_bytes)
        proj = float(cur) + levels_now + add
        rec = {"at": at, "current_bytes": int(cur), "memory_basis": how, "limit_bytes": int(lim), "frac": self.frac,
               "levels_part_bytes": int(levels_now), "added_bytes": int(add), "projected_bytes": int(proj),
               "per_file_held_bytes": int(per_file_held), "per_file_levels_bytes": int(per_file_levels),
               "tripped": bool(proj > self.frac * lim)}
        self.last = rec
        return rec


def measure_per_file(full_ledgers: dict, merge_ledgers: dict, level_frames: dict, per_file: dict,
                     sids: list, filearr_of=None) -> tuple[float, float]:
    """(held bytes per read file, the levels' bytes per file), the means over up to MEM_SAMPLE_FILES files
    spread over `sids`."""
    sids = list(sids)
    if not sids:
        return 0.0, 0.0
    pick = sids[:: max(1, len(sids) // MEM_SAMPLE_FILES)][:MEM_SAMPLE_FILES]
    held, lev = [], []
    for sid in pick:
        fl, mv = full_ledgers.get(sid), merge_ledgers.get(sid)
        b_mv = frame_bytes(mv) if mv is not fl else 0
        held.append(frame_bytes(fl) + b_mv + frame_bytes(level_frames.get(sid)) + frame_bytes(per_file.get(sid)))
        fa_b = 0
        if filearr_of is not None:
            try:
                fa_b = filearr_bytes(filearr_of(sid))
            except Exception:  # noqa: BLE001
                fa_b = 0
        lev.append(frame_bytes(mv if mv is not None else fl) + fa_b)
    return float(np.mean(held)), float(np.mean(lev))


# ---------------------------------------------------------------------------
# the no-progress stop (module note)
# ---------------------------------------------------------------------------
def short_after(short_round, checked, still_short) -> set:
    """The round's short set after one read check: a checked pair no longer short leaves it; a pair that left
    the follow-ups (no candidate left, so not checked) stays in it -- running out of files is no progress."""
    return set(short_round) - (set(checked) - set(still_short))


def follow_up_stop(n_short_now: int, n_short_planned, n_followups: int):
    """None when the next follow-up may run, else its stop: STOP_NO_PROGRESS when the last follow-up's reads did
    not shrink the short set below `n_short_planned` (its count when it was planned; None before the first
    follow-up, which always runs), STOP_CAP once `n_followups` reached MAX_FOLLOWUPS."""
    if n_short_planned is not None and n_short_now >= n_short_planned:
        return STOP_NO_PROGRESS
    if n_followups >= MAX_FOLLOWUPS:
        return STOP_CAP
    return None


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------
def table_rows(first: dict, last: dict, picks_by_pair: dict, round_of: dict, guard_left: set,
               round_short: dict | None = None, stalled: dict | None = None) -> list:
    """tables/evidence_topup.csv rows: one per pair that was ever short (`first` = pairkey -> its record at
    the first plan where it was short, `round_short` that round), with every file added for it
    (`sid:S/N:new|rerun:round`), its state after the last plan and its stop."""
    out = []
    round_short = round_short or {}
    stalled = stalled or {}
    for pk, rec in first.items():
        b = rec["before"]
        if not b["short"]:
            continue
        now = last.get(pk)
        a = (now or {}).get("before") or b
        n_after = (now or {}).get("n_read", 0)
        if now is None:
            stop = STOP_UNMERGED
        elif not a["short"]:
            stop = STOP_REACHED
        elif pk in guard_left:
            stop = STOP_GUARD
        elif now.get("stop") == STOP_UNNAMED:
            stop = STOP_UNNAMED
        elif pk in stalled:
            stop = stalled[pk]
        else:
            stop = STOP_EXHAUSTED
        added = picks_by_pair.get(pk, [])
        out.append({"neutral_formula": rec["key"][0], "adduct": rec["key"][1], "mz": round(float(rec["mz"]), 6),
                    "tier": rec.get("tier"), "round_short": int(round_short.get(pk, 1)),
                    "n_read_before": int(rec["n_read"]), "limiting": b["limiting"],
                    "line": b["line"], "line_ratio": round(b["ratio"], 4), "line_det_x": b["det_x"],
                    "n_testable_before": int(b["best"]), "need": int(b["need"]),
                    "n_candidates": int(rec["n_candidates"]),
                    "added": ";".join(f"{s}:{'' if not np.isfinite(sn) else round(sn, 1)}:{k}:{r}"
                                      for s, k, sn, r in added),
                    "n_read_after": int(n_after), "n_testable_after": int(a["best"]) if now is not None else 0,
                    "stop": stop,
                    "round_stopped": round_of.get(pk)})
    return out


def audit_table(rows: list, levels: pd.DataFrame) -> pd.DataFrame:
    """tables/evidence_topup.csv: the stage's rows with the level each line actually got (the post-level
    audit: `level_after`, `n_files_obs_after`, `competitors_left_after`, `committed_reasons_after` from
    the levels frame, by (neutral, adduct)). A `reached` line still short in the levels is the proxy's
    error (module note, WHERE THIS DIFFERS)."""
    t = pd.DataFrame(rows, columns=STAGE_COLS)
    want = {"evidence_level": "level_after", "n_files_obs": "n_files_obs_after",
            "competitors_left": "competitors_left_after", "committed_reasons": "committed_reasons_after"}
    if levels is not None and len(levels) and {"neutral_formula", "adduct"} <= set(levels.columns) and len(t):
        lv = levels[["neutral_formula", "adduct", *[c for c in want if c in levels.columns]]]
        lv = lv.drop_duplicates(["neutral_formula", "adduct"]).rename(columns=want)
        t = t.merge(lv, on=["neutral_formula", "adduct"], how="left")
    for c in want.values():
        if c not in t.columns:
            t[c] = np.nan
    t["n_files_obs_after"] = pd.to_numeric(t["n_files_obs_after"], errors="coerce").round().astype("Int64")
    return t[TABLE_COLS]


def audit_counts(table: pd.DataFrame) -> dict:
    """{stop: {level after: n}} over the audit table (batch_summary selection.evidence_topup.level_after)."""
    out: dict = {}
    for stop, lvl in zip(table["stop"], table["level_after"]):
        k = str(lvl) if isinstance(lvl, str) and lvl else "none"
        out.setdefault(str(stop), {}).setdefault(k, 0)
        out[str(stop)][k] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}
