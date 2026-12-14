"""A SOURCE of the evidence scale and the pipeline that levels it.

A source is one or more ledgers levelled together: a batch's pooled files
(``mode="run"``, every file-count minimum 3), one file alone (``"adapted"``:
the minima 1; ``"strict"``: the batch minima, so no isotope evidence on one
file), or one file inside a MAIN run's context (a decoy arm, a post-hoc
re-level): the main run's window, gate, line efficiency, position sigma,
carbon-count se model, 15N twin ratio, decomposition grid, context lists and
scan.

`level_source` runs the scale in order: the instrument-class gate (a source
whose width model does not resolve >= 50 000 at m/z 200, or that has none,
reads NA and nothing else is computed) -> the pair facts -> the run context ->
pass A (competitors and isotope tests) -> pass B -> the decision -> the record.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from peaky.assignment.levels import axis as AX
from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import context as CX
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import lists as LS
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import sameair as SA
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import split as SPL
from peaky.assignment.levels import universe as UV
from peaky.chem import chemistry as C
from peaky.chem import profiles as PR

__version__ = "0.10.6"  # 0.10.6: batch_c13_text reads a rule-C row of the single-spectrum form (PEAKY_ISO_SINGLE, batch/isosingle.py) under the same strict tolerance; 0.10.5: level_source gives the decision the MS2 release first (S.ms2_release) and levels.ms2 the label-alone pairs (level option label_alone_4b); 0.10.4: level_options_of reads the options in force through levels.universe.options_in_force (a refused $PEAKY_LEVEL_OPTIONS raises); 0.10.3: prepared records the HC0 table its levels read on the source (src.hc0_read; the relevel record reads it back, one load); 0.10.2: source_from_frames(hc0_table=) -- hc0_of returns the in-run HC0 table first
# 0.10.1: memory: RunInputs.ts without its pandas attrs (context.series_frame); no level moves
# 0.10.0: rule C's batch 13C fact: its carbon range (batch_c13_range / batch_c13_ranges); the label reads FACT_C13_OPEN unless the range is {nC}; 0.9.1: rule C's batch 13C fact reads '13C (+-2 C not excluded)' at nC >= 20; 0.9.0: level gradient: step 4 withdrawn (no carry-over fact); the step-5 route fact on Orbitrap only
# 0.8.0: level gradient step 5: the positive-mode route fact, run-calibrated per route pair
# 0.7.0: level gradient step 4: the carry-over of a sibling adduct's fact (withdrawn in 0.9.0)
# 0.6.0: level gradient step 2a: rule C's batch 13C reading as a 4a fact (batch_c13_fact)
# 0.5.0: test_set on every level row
# 0.4.0: RunInputs.ms2_facts applied after the record (levels.ms2); source_from_run_dir(ms2_facts=)
# 0.3.0: route_facts on every instrument, the arm takes c13_band; 0.2.1: the private hold vote_cross_hold is no scale fact (dropped like the trunk level)
# 0.2.0: orbi_beyond_reach / orbi_reach_why dropped with the 5a lock-reach cap
# 0.1.0: the orbi_* lock-reach columns (orbi_carry_check on every carried row); one-file contexts inherit it

MODES = ("run", "adapted", "strict")
# the pair-fact columns of the pooled facts table read as booleans / texts (NaN-safe)
BOOL_COLS = ["iso", "multiline", "carbon_ev", "chan2", "anchor", "branch", "reagent_only_iso", "ion_only", "tied",
             "below", "lead", "lead_lift", "lowconf", "saturated", "res_ok", "corroborated", "upair", "label_untie",
             "label_veto", "iso_veto", "cross", "neutral_backed", "f_ladder_lift"]
STR_COLS = ["known_fam", "multiline_elements", "resolvability", "reagent_halogen", "label_note", "iso_note",
            "lock_note", "iso_labels", "neutral_formula", "adduct", "ion"]
# the B-series LEVEL columns of the facts table: never part of the scale's output
SERIES_LEVEL_COLS = ("evidence_level", "evidence_axes", "level_reason", "n_plausible_structures", "claim", "cur",
                     "vote_cross_hold")
ARM_FILE_RE = re.compile(r"^(?P<fid>.+?)__(?P<arm>[A-Za-z0-9_-]+)\.csv(?:\.gz)?$")


def _ev():
    from peaky.assignment import evidence as EV
    return EV


@dataclasses.dataclass
class RunInputs:
    """What a source needs beyond its per-file ledgers: the batch summary
    (reagent, context, label, reflists_active [+ reflists_context], resolution,
    per_file stats [height gates, degeneracy_cal], amine_r_min), the merged
    ledger, the batch time series, the iso_checks / label_twins / neutral_pairs
    tables, the protected neutrals (None: from the per-file ledgers), the
    run's reference-list activation record (None: from the summary's
    ``reflists_context``) and the run's MS2 facts (``peaky.ms2.levelfacts``
    rows, `levels.ms2.read_facts`; None: no MS2 -- every level is MS1's)."""
    summary: dict
    merged: pd.DataFrame | None = None
    ts: pd.DataFrame | None = None
    iso_checks: pd.DataFrame | None = None
    label_twins: pd.DataFrame | None = None
    neutral_pairs: pd.DataFrame | None = None
    protected: set | None = None
    activation: dict | None = None
    ms2_facts: pd.DataFrame | None = None

    def __post_init__(self):
        # memory, no level moves: the series without its pandas attrs (context.series_frame), so the frames the
        # levels derive from it do not each deep-copy the batch's run record
        self.ts = CX.series_frame(self.ts)


class Source:
    """A source to level (see the module docstring). Build with
    `source_from_frames` / `source_from_run_dir`."""

    def __init__(self, per_file: dict, inputs: RunInputs, *, mode: str = "run", name: str = "", label: str = "",
                 main: "Source | None" = None, fid: str | None = None, arm: str | None = None,
                 wrong_adducts=(), control_ledger: pd.DataFrame | None = None):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        if main is not None and len(per_file) != 1:
            raise ValueError("a source in a main run's context holds exactly one file")
        self.per_file = dict(sorted(per_file.items()))
        self.inputs = inputs
        self.mode = mode
        self.name = name
        self.label = label or name
        self.main = main
        self.fid = fid if fid is not None else (next(iter(self.per_file)) if main is not None else None)
        self.arm = arm
        self.wrong_adducts = list(wrong_adducts or ())
        self.control_ledger = control_ledger
        # caches (set by the pipeline; the parity harness may preset facts / win / q1)
        self.facts: pd.DataFrame | None = None
        self.win: dict | None = None
        self.q1: dict | None = None
        self.ctx = None
        self.path = None                # the run directory a source was read from (source_from_run_dir)
        self.same_air = None            # sameair.SameAir: the TOF's other reagent channel (attach_same_air)
        self.same_air_record: dict = {}
        self._lists = None
        self._scan = None
        # the name universe (levels.universe / levels.naming): an injected Universe, None (no universe), or unset
        # (resolved per levels.universe.CONFIG); the roles and level options in force
        self.universe = UV.UNSET
        self.roles = None
        self.level_options = None

    # ---- the minima ----
    @property
    def nmin(self) -> int:
        return CX.NMIN_FILES_ARM if self.mode == "adapted" else CX.NMIN_FILES

    @property
    def one_file_minima(self) -> bool:
        """Route co-files / ladder files 1 and no partners (the adapted minima)."""
        return self.mode == "adapted"

    @property
    def summary(self) -> dict:
        return self.main.summary if self.main is not None else self.inputs.summary

    # ---- the instrument class ----
    def instrument(self) -> tuple[str | None, float]:
        """(class or None, R at m/z 200) of the source's width model (a main run's for an arm)."""
        res = self.summary.get("resolution")
        klass, _fw = _ev().instrument(res)
        if klass is None:
            return None, float("nan")
        from peaky.chem.resolution import Resolution
        return klass, float(Resolution.from_dict(res).r_at(200.0))


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
def source_from_frames(per_file: dict, *, run_inputs: RunInputs, mode: str = "run", name: str = "",
                       label: str = "", main: Source | None = None, arm: str | None = None, wrong_adducts=(),
                       control_ledger=None, hc0_table=None) -> Source:
    """A source from in-memory FULL ledgers ({sample_id: ledger}, every row;
    sorted by sample id) and the run's other inputs. ``hc0_table``: the run's in-run
    HC0 table (levels.hc0.load_in_run), read first by `hc0_of`."""
    src = Source(per_file, run_inputs, mode=mode, name=name, label=label, main=main, arm=arm,
                 wrong_adducts=wrong_adducts, control_ledger=control_ledger)
    src.hc0_table = hc0_table
    return src


def _read_csv(p, float_precision=None):
    return pd.read_csv(p, low_memory=False, float_precision=float_precision) if os.path.isfile(p) else None


def _activation_from_run(path: str, summary: dict):
    """The run's reference-list activation record: batch_summary's
    ``reflists_context`` when the run recorded it, else recomputed from the run
    manifest's batch / dataset names and the profile label (the texts the run's
    `RL.activate` read); None when neither exists."""
    rc = summary.get("reflists_context")
    if isinstance(rc, dict) and "matched" in rc:
        return rc
    mp = os.path.join(path, "run_manifest.json")
    if not os.path.isfile(mp):
        return None
    try:
        inp = (json.load(open(mp)) or {}).get("input") or {}
    except (OSError, ValueError):
        return None
    return LS.activation_record(batch=inp.get("batch_name") or summary.get("batch_name") or "",
                                dataset=inp.get("dataset") or "", label=summary.get("label") or "")


def source_from_run_dir(path, *, main=None, mode: str | None = None, name: str | None = None,
                        label: str | None = None, float_precision: str | None = None, ms2_facts=None) -> Source:
    """A source from disk. ``path`` = a batch run directory (merged_ledger.csv,
    per_file/*_ledger.csv, per_file/_batch_ts.parquet, batch_summary.json,
    tables/{iso_checks,label_twins,neutral_pairs}.csv) or ONE ledger CSV (.csv /
    .csv.gz). With ``main`` (a run dir or a Source) the file is levelled in the
    main run's context exactly as a decoy arm: a file named
    ``<sample id>__<arm>.csv[.gz]`` takes its sample id and arm from the name
    and, on the 'adducts' arm, the decoy manifest's wrong adducts. ``mode``:
    'run' for a run dir, 'adapted' (default) or 'strict' for one file. Every CSV
    is read with ``low_memory=False`` and pandas' default parser. ``ms2_facts``
    (a frame, or one or more `ms2 analyze` folders / ms2_level_facts.csv
    paths: `levels.ms2.read_facts`) gives a run directory its MS2 facts."""
    path = os.path.expanduser(str(path).rstrip("/"))
    if os.path.isdir(path):
        inp = CX.source_inputs_from_run_dir(path, float_precision=float_precision)
        np_tab = _read_csv(os.path.join(path, "tables", "neutral_pairs.csv"), float_precision)
        if ms2_facts is not None and not isinstance(ms2_facts, pd.DataFrame):
            from peaky.assignment.levels import ms2 as MS2
            ms2_facts = MS2.read_facts(ms2_facts)
        ri = RunInputs(summary=inp.summary, merged=inp.merged, ts=inp.ts, iso_checks=inp.iso_checks,
                       label_twins=inp.label_twins, neutral_pairs=np_tab,
                       activation=_activation_from_run(path, inp.summary), ms2_facts=ms2_facts)
        nm = name or os.path.basename(path)
        src = Source(inp.per_file, ri, mode=mode or "run", name=nm, label=label or nm)
        src.path = path
        return src
    led = pd.read_csv(path, low_memory=False, float_precision=float_precision)
    base = os.path.basename(path)
    m = ARM_FILE_RE.match(base)
    fid, arm = (m.group("fid"), m.group("arm")) if m else (re.sub(r"_ledger\.csv(\.gz)?$|\.csv(\.gz)?$", "", base), None)
    if main is not None and not isinstance(main, Source):
        main = source_from_run_dir(main)
    wrong, control = [], None
    if main is not None and arm is not None:
        mf = os.path.join(os.path.dirname(path), "manifest.json")
        man = json.load(open(mf)) if os.path.isfile(mf) else {}
        if arm == "adducts":
            wrong = list(man.get("wrong_adducts", []))
        cp = glob.glob(os.path.join(os.path.dirname(path), f"{fid}__control.csv*"))
        if cp and arm != "control":
            control = pd.read_csv(cp[0], low_memory=False, float_precision=float_precision)
        elif arm == "control":
            control = led
    summary = main.summary if main is not None else {}
    ri = RunInputs(summary=summary)
    nm = name or (f"{main.name}-{arm}-{mode or 'adapted'}" if main is not None else fid)
    return Source({fid: led}, ri, mode=mode or "adapted", name=nm, label=label or nm, main=main, fid=fid, arm=arm,
                  wrong_adducts=wrong, control_ledger=control)


# ---------------------------------------------------------------------------
# the pair facts and the context
# ---------------------------------------------------------------------------
def norm_facts(df: pd.DataFrame) -> pd.DataFrame:
    """The pair facts with NaN-safe booleans and texts, without the B-series level columns."""
    df = df.copy()
    truthy = _ev().truthy
    for c in BOOL_COLS:
        if c not in df.columns:
            df[c] = False
        df[c] = df[c].map(truthy).astype(bool)
    for c in STR_COLS:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].map(lambda v: "" if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))
                          or str(v).lower() in ("nan", "<na>") else str(v))
    for c in ("degeneracy", "height", "mz", "ppm"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop(columns=[c for c in SERIES_LEVEL_COLS if c in df.columns])


def reagent_halogen(summary: dict):
    """The reagent halogen a source's pair facts read (C43,
    `evidence.channel_halogen`): the one the run recorded (`reagent_halogen`:
    a batch's profile channels, a file's declared channels), else the declared
    channels of the run's reagent profile (`reagent`, a run made before the
    record), else `evidence.DETECT_HALOGEN` (count the committed clusters) for a
    source that names no profile."""
    EV = _ev()
    summary = summary or {}
    if "reagent_halogen" in summary:
        return summary["reagent_halogen"]
    name = summary.get("reagent")
    if name:
        try:
            return EV.channel_halogen(PR.resolve(str(name)).adducts)
        except Exception:  # noqa: BLE001 -- an unknown profile name: no declared channels
            pass
    return EV.DETECT_HALOGEN


def pair_facts(src: Source) -> pd.DataFrame:
    """The pair facts the scale's step 0 reads (iso_veto, label_veto, lowconf,
    below, ion_only, lead, tied, the pooled m/z ...): one row per committed
    (neutral, adduct). A batch: the per-file ledgers pooled (``tied`` /
    ``lowconf`` need ALL rows, ``below`` / ``lead`` ANY) with the batch checks'
    vetoes; one file: that file alone."""
    if src.facts is not None:
        return src.facts
    EV = _ev()
    if src.main is not None or len(src.per_file) == 1 and src.mode != "run":
        led = next(iter(src.per_file.values()))
        res = src.summary.get("resolution")
        rp = None
        if (res or {}).get("coef") is not None:
            from peaky.chem.resolution import Resolution
            rp = Resolution.from_dict(res)
        F = EV._level_pairs({"": led}, cross=None, resolution=rp, per_file=True,
                            halogen=reagent_halogen(src.summary))
    else:
        from peaky.batch import iso_checks as IC
        from peaky.batch import label_twins as LT
        from peaky.batch import neutral_pairs as NP
        ri = src.inputs
        F = EV._level_pairs({k: EV.trim(v) for k, v in src.per_file.items()}, cross=None, with_files=True,
                            upair=NP.neutrals(ri.neutral_pairs) if ri.neutral_pairs is not None else None,
                            label=LT.facts(ri.label_twins) if ri.label_twins is not None else None,
                            iso=IC.facts(ri.iso_checks) if ri.iso_checks is not None else None,
                            resolution=src.summary.get("resolution"), halogen=reagent_halogen(src.summary))
    src.facts = norm_facts(F)
    return src.facts


def _source_inputs(src: Source) -> CX.SourceInputs:
    ri = src.inputs
    return CX.SourceInputs(summary=ri.summary, per_file=src.per_file, merged=ri.merged, ts=ri.ts,
                           iso_checks=ri.iso_checks, label_twins=ri.label_twins)


def context_of(src: Source):
    """The source's run context (cached on the source)."""
    if src.ctx is not None:
        return src.ctx
    facts = pair_facts(src)
    if src.main is None:
        win = src.win if src.win is not None else CX.run_windows(src.summary, src.per_file)
        src.win = win
        src.ctx = CX.prepare_context(_source_inputs(src), facts, win=win, nmin=src.nmin, name=src.name)
        return src.ctx
    # one file in a main run's context (a decoy arm, a post-hoc re-level)
    ctx0 = context_of(src.main)
    fid, led = src.fid, src.per_file[src.fid]
    w = (ctx0.window_records or {}).get(fid, {})
    if w.get("fit"):
        win = w["fit"]
    else:
        cal = CX.file_cal(src.control_ledger) if src.control_ledger is not None else None
        if cal is not None:
            win = cal
        else:
            mu = w.get("mu_stamp", np.nan)
            win = (mu if np.isfinite(mu) else ctx0.run_window[0], ctx0.run_window[1])
    gate = ctx0.gates.get(fid)
    fa = CX.FileArr(led, gate if gate else np.nan)
    if not np.isfinite(fa.gate) or fa.gate <= 0:
        fa.gate = fa.edge
    arm_adducts = [a for a in led.loc[led["role"] == "M0", "adduct"].dropna().astype(str).unique()
                   if a in C.ADDUCT_SHIFTS and a not in SP.ION_ONLY]
    chans = list(ctx0.channels) + ([a for a in src.wrong_adducts + arm_adducts if a not in ctx0.channels]
                                   if src.arm == "adducts" else [])
    chans = list(dict.fromkeys(chans))
    # the file's own families, the level space's rule (D4): only those it holds real evidence for
    fams_open = CX.file_families(src.summary, led)
    fams = CX.evidenced_families(src.summary, led, fams_open)
    sp, shadow = CX.level_spaces(src.summary, fams, fams_open)
    dch = list(dict.fromkeys(list(ctx0.decomp_adducts) + chans))
    ctx = CX.RunContext(src.name, {fid: fa}, {fid: fa.gate}, {fid: win}, win, sp, ctx0.klass, ctx0.rp, ctx0.sig_fit,
                        ctx0.eff, src.nmin, chans, dch, ctx0.labelled, purity=ctx0.purity)
    ctx.engine_channels = list(ctx0.engine_channels)
    ctx.carryover = ctx0.carryover
    ctx.cse = ctx0.cse
    ctx.families = fams
    ctx.families_unevidenced = tuple(f for f in fams_open if f not in fams)
    ctx.space_shadow = shadow
    CX.prepare_indexes(ctx, {fid: led})
    ctx.twin_q = {fid: ctx0.twin_q[fid]} if fid in ctx0.twin_q else {}
    ctx.tof_axis = ctx0.tof_axis
    ctx.lock_reach = getattr(ctx0, "lock_reach", None)     # the main run's lock model, edge carry and its check
    ctx.c13_band = getattr(ctx0, "c13_band", None)         # the 13C gate: the main run's own 13C band
    ctx.c13 = {} if ctx.tof_axis is not None else \
        CX.carbon_counts(ctx, None, facts, {fid: led}, src.nmin, ctx0.space.adducts, 0.0)[0]
    ctx.alien = frozenset()
    src.ctx = ctx
    return ctx


def lists_of(src: Source) -> LS.ContextLists:
    if src.main is not None:
        return lists_of(src.main)
    if src._lists is None:
        s = src.summary
        ctx = context_of(src)
        src._lists = LS.ContextLists(_polarity(ctx), s.get("context"), s.get("reflists_active"),
                                     activation=src.inputs.activation or (s.get("reflists_context") or None))
    return src._lists


def universe_of(src: Source, formulas=None):
    """The universe a source is levelled with: an injected one (``src.universe``, a main run's for an arm), else
    levels.universe.CONFIG's (``--universe``; default the newest installed build); None = no universe."""
    if src.main is not None:
        return universe_of(src.main, formulas)
    if src.universe is not UV.UNSET:
        return src.universe
    return UV.configured(formulas, roles=src.roles)


def level_options_of(src: Source) -> dict:
    from peaky.assignment.levels import naming as NM
    if src.main is not None:
        return level_options_of(src.main)
    return NM.options({**(UV.options_in_force() or {}), **(src.level_options or {})})


def scan_of(src: Source):
    """(first, last) m/z of the source's peaks (a main run's for an arm)."""
    if src.main is not None:
        return scan_of(src.main)
    if src._scan is None:
        src._scan = SPL.scan_range(src.per_file)
    return src._scan


def _polarity(ctx) -> str:
    return "positive" if any(str(x).endswith("+") for x in ctx.engine_channels) else "negative"


def _lead_by(per_file: dict) -> dict:
    from peaky.assignment import evidence as EV
    acc: dict = {}
    for led in per_file.values():
        if "tentative_lead" not in led.columns:
            continue
        m = led[(led["role"] == "M0") & led["tentative_lead"].map(EV.truthy)]
        lb = m["lead_by"] if "lead_by" in m.columns else pd.Series("", index=m.index)
        for nn, aa, b in zip(m["neutral_formula"].astype(str), m["adduct"].astype(str), lb):
            t = DC._txt(b)
            acc.setdefault((nn, aa), set())
            if t:
                acc[(nn, aa)].add(t)
    return {k: ",".join(sorted(v)) for k, v in acc.items()}


def prepared(src: Source):
    """Pass A + pass B and the decision's view of the source (levels.decide.Prepared)."""
    facts = pair_facts(src)
    ctx = context_of(src)
    pairs = CP.pairs_from_files(src.per_file, facts)
    if getattr(ctx, "tof_axis", None) is not None:
        attach_ts_mz(pairs, src.inputs.merged)
        if src.same_air is not None and src.main is None:
            facts["tof_cross_fact"] = SA.cross_facts(
                list(zip(facts["neutral_formula"].astype(str), facts["adduct"].astype(str))),
                src.same_air_record.get("_series"), src.same_air_record.get("cluster", ""), src.same_air,
                src.same_air_record.get("_cal"))
    if src.q1 is None:
        src.q1 = CP.q1_pass(ctx, pairs, src.nmin)
    core, comps = CP.pass_b(ctx, facts, pairs, src.q1)
    P = facts.merge(core, on=["neutral_formula", "adduct"], how="left")
    ax = getattr(ctx, "tof_axis", None)
    if ax is not None:
        # a TOF pair whose pooled m/z lies on a self-calibrated stretch the levels do not trust reads at most 5a
        # (tof_extrapolated, decide.TOF_EXTRAPOLATED_REASON). Past the fitted span there is no ceiling on either side
        # (checks against reference identifications -- below the first anchor, tof_below_span: on the TOF gold set the ceiling broke
        # 11, fixed 1; above the last anchor, tof_above_span: on the surest set it broke 6, fixed 4): the pair keeps
        # its own tof_off_window test and the F2 note
        mzs = {k: pr.get("mz", np.nan) for k, pr in pairs.items()}
        pos = [mzs.get((str(n), str(a)), np.nan) for n, a in zip(P["neutral_formula"], P["adduct"])]
        P["tof_extrapolated"], P["tof_below_span"], P["tof_above_span"] = tof_span_flags(ax, pos)
    lr = getattr(ctx, "lock_reach", None)
    if lr is not None and ax is None:
        P = P.assign(**orbi_reach_facts(lr, P, pairs))
    groups = RT.ts_groups(src.inputs.ts) if src.main is None else None
    cmh = RT.LazyCM(groups)
    # the second ion route is one rule on both instruments -- the TOF test set's
    # run-calibrated route fact, a 4a fact that pins nothing
    P["route_fact"] = route_facts(src, ctx, P, groups, cmh)
    # the level gradient step 2a: rule C's batch 13C reading, an Orbitrap 4a fact
    # read after pass B (support only: never a competitor exclusion)
    P["batch_c13_fact"] = batch_c13_facts(src, ctx, P)
    P["batch_c13_range"] = batch_c13_ranges(src, ctx, P)
    if ax is not None:
        P["tof_silicon"] = tof_pair_facts(src, ctx, P, groups)
        P["tof_route_fact"] = P["route_fact"]           # its TOF name, kept for the TOF readers
        P["tof_window_sigma"], P["tof_off_window"] = tof_window_facts(ctx, P, pairs)
    pol = _polarity(ctx)
    main_ctx = context_of(src.main) if src.main is not None else ctx
    tol_ppm = CX.K_SIGMA * main_ctx.run_window[1]
    gate = None
    if pol == "positive":
        rec = src.summary.get("amine_r_min")          # the run's own value when it recorded one (0.0 included)
        r_min = SPL.AMINE_R_MIN if rec is None else float(rec)
        try:                                          # [M+NH4]+ is the reagent's own adduct (an NH4+ run)
            nh4_main = PR.resolve(str(src.summary.get("reagent") or "")).detect_adduct == "[M+NH4]+"
        except Exception:  # noqa: BLE001 -- an unknown or custom profile name: a side channel
            nh4_main = False
        prof = SPL.profile_name(ctx)                  # PAm: its own parents of Y and their word
        ri = src.inputs
        prot = ri.protected if (ri.protected is not None and src.main is None) else SPL.protected_neutrals(src.per_file)
        if src.main is None and ri.merged is not None:
            gate = SPL.AmineGate(ri.merged, ri.ts, prot, scan_of(src), per_file=src.per_file, r_min=r_min,
                                  nh4_main=nh4_main, profile=prof)
        else:
            gate = SPL.AmineGate(P, None, prot, scan_of(src), per_file=src.per_file, r_min=r_min,
                                  nh4_main=nh4_main, profile=prof)
    S = DC.Prepared(name=src.name, P=P, comps=comps, pf=src.per_file, ctx=ctx, lists=lists_of(src),
                    ts=groups, tol_ppm=tol_ppm, pol=pol,
                    run_classes=DC.run_classes_of(ctx.engine_channels), below=DC.below_classes(src.per_file),
                    alien=ctx.alien if src.main is None else frozenset(), arm=src.one_file_minima,
                    skip_m0=CP.skip_m0_of(src.q1), gate=gate, lead_by=_lead_by(src.per_file))
    S.roles = (src.main.roles if src.main is not None else src.roles) or UV.CONFIG.get("roles")
    S.level_options = level_options_of(src)
    S.uv = universe_of(src, P["neutral_formula"].astype(str))
    S.hc0 = hc0_of(src)
    # what these levels read as the HC0 table (a Table, or None: none): the relevel's record (calfile) reads it
    # back from the source, so the table is loaded once and the record is the table the levels used
    src.hc0_read = S.hc0
    return S


def hc0_of(src: Source):
    """The run's HC0 table for the per-row element opening (levels.hc0): ``src.hc0_dir`` (relevel
    --hc0-table) or the run dir's tables/; None when it has none (nothing opens). A table keyed to another run is
    an error (levels.hc0.HC0Error); an in-run table on a run without identity, or one never stamped, is refused with
    its reason and opens nothing (levels.hc0.Table)."""
    from peaky.assignment.levels import hc0 as HC0
    t = getattr(src, "hc0_table", None)
    if t is not None:                   # the batch's own in-run table (level_batch(hc0=)), before the run-key stamp
        return t
    if src.main is not None:
        return hc0_of(src.main)
    d = getattr(src, "hc0_dir", None)
    run_dir = src.path if (src.path and os.path.isdir(str(src.path))) else None
    if d is None and run_dir is None:
        return None
    from peaky.reporting import run_identity as RID
    try:
        key = RID.run_key(run_dir) if run_dir else None
    except RID.NoIdentity:
        key = None
    return HC0.load(run_dir, key, table_dir=d)


#: an Orbitrap pair's lock-reach record (levels.lockreach; a record only: no column caps a level)
ORBI_REACH_COLUMNS = ("orbi_axis_state", "orbi_carry_ppm", "orbi_carry_check")


def orbi_reach_facts(lr, P: pd.DataFrame, pairs: dict) -> dict:
    """{column: values} per row of P on an Orbitrap source whose batch applied a lock model (lockreach.LockReach),
    read at the pair's pooled m/z: `orbi_axis_state` (in_span / carried / outside; '' when the m/z is unknown),
    `orbi_carry_ppm` (the carry the window centre took; 0 when it took none) and `orbi_carry_check` (where the
    scorer carried the line: that side's check, passes / fails / not run, with its statistics). An `outside` pair
    is judged exactly as on the base."""
    st, chk = [], []
    for n, a in zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)):
        m = (pairs.get((n, a)) or {}).get("mz", np.nan)
        st.append(lr.state(m))
        chk.append(lr.check_text(m))
    return dict(zip(ORBI_REACH_COLUMNS, ([x[0] for x in st], [x[1] for x in st], chk)))


# the TOF test set's own pair facts (decide reads them; a TOF source only)
TOF_ROUTE_BASE = "[M-H]-"
TOF_ROUTE_TWIN_EL = frozenset({"N", "^N", "Br"})   # a neutral whose [M-H]- is also (M - HX).X-: no route fact
FORMATE_UNIT = {"C": 1, "H": 2, "O": 2}


def attach_ts_mz(pairs: dict, merged) -> None:
    """On a TOF: each pair's merged-ledger m/z (``ts_mz``, the batch time series' pooled position) beside its pooled
    per-file m/z, for `RunContext.pair_window` -- where the two disagree the position is that uncertain."""
    if merged is None or not len(merged) or not {"neutral_formula", "adduct", "mz"} <= set(merged.columns):
        return
    m = merged.assign(_mz=pd.to_numeric(merged["mz"], errors="coerce")).dropna(subset=["_mz"])
    if "role" in m.columns:
        m = m[m["role"].astype(str).isin(["M0", ""])]
    first = m.drop_duplicates(["neutral_formula", "adduct"]).set_index(["neutral_formula", "adduct"])["_mz"]
    for k, pr in pairs.items():
        v = first.get(k)
        if v is not None and np.isfinite(v):
            pr["ts_mz"] = float(v)


def tof_span_flags(ax, positions) -> tuple[list, list, list]:
    """(tof_extrapolated, tof_below_span, tof_above_span) per pooled pair m/z on a TOF axis. ``tof_extrapolated``
    (the 5a ceiling, decide.TOF_EXTRAPOLATED_REASON): the position is on a self-calibrated stretch the levels do not
    trust (`TofAxis.extrapolated` less both sides past the span). ``tof_below_span`` / ``tof_above_span``: below the
    first anchor (`TofAxis.below_span`) / above the last (`TofAxis.above_span`): no ceiling there, the F2 note only.
    The three are exclusive; a non-finite m/z is none of them."""
    ext, below, above = [], [], []
    for m in positions:
        m = float(m)
        ok = bool(np.isfinite(m))
        lo = ok and bool(ax.below_span(m))
        hi = ok and bool(ax.above_span(m))
        ext.append(ok and bool(ax.extrapolated(m)) and not lo and not hi)
        below.append(lo)
        above.append(hi)
    return ext, below, above


def tof_window_facts(ctx, P: pd.DataFrame, pairs: dict) -> tuple[list, list]:
    """(the pair's window sigma, ppm; committed reading off it) per row of P on a TOF source: the window is the axis's
    at the pooled m/z widened by the pair's own position uncertainty (context.pair_window) -- for its COMPETITORS; the
    committed reading itself must sit inside the axis's own window (unwidened: a position its records disagree on
    helps no reading to its level), and is off it when its mono ion's error at the pooled m/z lies beyond K_SIGMA of
    the centre -- its mass is then not in the calibrated window, and the reading reads at most 5a
    (decide.TOF_OFFWIN_REASON). A committed peak that is not its reading's mono line (>= ANCHOR_SHIFT_MIN_DA away) is
    not judged. A self-calibrant of a self-calibrated axis is judged at its leave-one-out error (TofAxis.self_delta),
    never at the zero the axis drew through it."""
    sig, off = [], []
    for n, a in zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)):
        pr = pairs.get((n, a)) or {}
        mz = float(pr.get("mz", np.nan))
        mu, sg = ctx.pair_window(mz, pr.get("obs", ()), pr.get("ts_mz"))
        sig.append(sg)
        sg = ctx.window_at(mz)[1]
        try:
            th = C.ion_mz(n, a)
        except Exception:  # noqa: BLE001 -- an adduct without an ion composition: not judged
            th = np.nan
        ok = np.isfinite(mz) and np.isfinite(th) and abs(mz - th) < CP.ANCHOR_SHIFT_MIN_DA
        # a self-calibrant of the batch's axis (batch.tofselfcal) is read at its leave-one-out error: the axis was
        # drawn through it, and its own zero is no evidence of its mass (0 for every other ion)
        own = ctx.tof_axis.self_delta(th) if ok and ctx.tof_axis is not None else 0.0
        off.append(bool(ok and abs((mz - th) / th * 1e6 + own - mu) > CX.K_SIGMA * sg))
    return sig, off


def tof_pair_facts(src, ctx, P: pd.DataFrame, groups) -> list:
    """The silicon ceiling per row of P on a TOF source: the committed neutral carries Si and is no member of a
    siloxane-step chain of >= FAMILY_SI_CHAIN_MIN Assigned Si readings (context.chain_members): a TOF tests no
    silicon line (29Si / 30Si sit inside the 13C / 18O lines' width), so the reading reads at most 5a
    (decide.TOF_SILICON_REASON). (The route fact moved to `route_facts`, every instrument.)"""
    keys = list(zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)))
    tier = P["tier"].astype(str) if "tier" in P.columns else pd.Series([""] * len(P))
    si = [nn for (nn, _a), t in zip(keys, tier) if t == "Assigned" and CX._has_el(nn, "Si")]
    members = CX.chain_members(si, CX.SILOXANE_STEP, "Si", CX.FAMILY_SI_CHAIN_MIN)

    def canon(nn):
        c = RT.fcounts(nn)
        return C.format_formula(c) if c else nn
    return [bool(CX._has_el(nn, "Si") and canon(nn) not in members) for nn, _a in keys]


#: the level gradient step 2a (checked against reference identifications with the strict
#: carbon tolerance): rule C's pooled 13C reading (batch/iso_checks.py: the stamped batch spectra where the 13C line is
#: predicted at S/N >= C_MIN_SNR13, >= C_NMIN of them) is a 13C fact only inside a STRICT tolerance -- both the area
#: and the height reading within max(C13_BATCH_TOL_ABS, C13_BATCH_TOL_REL x nC) of the claimed count. Rule C's own
#: 'agree' tolerance (max(1.5, 0.25 nC, 3 se)) is a veto bar, never a fact: a claimed count shifted by +-1 still
#: 'agrees' 99.7 % of the time there (57-65 % under the strict tolerance; +-2: 4-10 %; +-3: ~1 %)
C13_BATCH_TOL_ABS = 1.0
C13_BATCH_TOL_REL = 0.10


def batch_c13_resolved(n_c) -> bool:
    """Does rule C's strict tolerance exclude the carbon count n_c +- 2 by itself (the band-only check of scale 0.9.1,
    kept as a function)? A count nC' reads nC' carbons, so nC +- 2 passes |c - nC| <= max(C13_BATCH_TOL_ABS,
    C13_BATCH_TOL_REL x nC) exactly when that tolerance is >= 2. It no longer decides the label: the observed
    readings' carbon range does (`batch_c13_range`)."""
    return max(C13_BATCH_TOL_ABS, C13_BATCH_TOL_REL * float(n_c)) < 2.0


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def batch_c13_range(r) -> list:
    """The carbon counts nC' (sorted) rule C's two observed readings admit under the strict tolerance
    -- both the area reading c_area and the height reading c_height within max(C13_BATCH_TOL_ABS,
    C13_BATCH_TOL_REL x nC') of nC' -- the same test a formula of nC' carbons would have faced. [] where either
    reading is missing."""
    ca, ch = _num(r.get("c_area")), _num(r.get("c_height"))
    if not (np.isfinite(ca) and np.isfinite(ch)):
        return []
    top = int(np.ceil(max(ca, ch) * 1.25 + 2))
    return [k for k in range(1, max(top, 1) + 1)
            if abs(ca - k) <= max(C13_BATCH_TOL_ABS, C13_BATCH_TOL_REL * k)
            and abs(ch - k) <= max(C13_BATCH_TOL_ABS, C13_BATCH_TOL_REL * k)]


def batch_c13_text(r) -> str:
    """The 13C fact text of one rule-C row of tables/iso_checks.csv ('' = no fact): verdict 'agree' (so neither
    scan_edge nor exempt_14N), >= C_NMIN spectra used, 13C >= C_MIN_13C_SHARE of the +1 line, and both the area and
    the height reading within the strict tolerance of the ion's carbon count. The text opens with the fact's kind:
    '13C' where the readings' carbon range (`batch_c13_range`) is exactly {nC}, else scale.FACT_C13_OPEN."""
    from peaky.batch import iso_checks as IC

    def num(x):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return np.nan
        return v
    if str(r.get("check", "")) != "C" or str(r.get("verdict", "")) != "agree":
        return ""
    n_used, nC, ca, ch = num(r.get("n_used")), num(r.get("n_carbon")), num(r.get("c_area")), num(r.get("c_height"))
    from peaky.batch import isosingle as ISG
    # rule C's single-spectrum form (batch/isosingle.py): its 'agree' row reads under the same strict tolerance
    single = ISG.enabled() and str(r.get("note", "")).startswith(ISG.MARK) and np.isfinite(n_used) and n_used >= 1
    if not all(np.isfinite(x) for x in (n_used, nC, ca, ch)) or (n_used < IC.C_NMIN and not single) or nC < 1:
        return ""
    share = num(r.get("c13_share"))
    if not np.isfinite(share):
        share = IC.c13_share(IC._parse_ion(str(r.get("ion", ""))))[0] if str(r.get("ion", "")) else 1.0
    if share < IC.C_MIN_13C_SHARE:
        return ""
    tol = max(C13_BATCH_TOL_ABS, C13_BATCH_TOL_REL * nC)
    if abs(ca - nC) > tol or abs(ch - nC) > tol:
        return ""
    kind = "13C" if batch_c13_range(r) == [int(round(nC))] else SC.FACT_C13_OPEN
    form = f", {ISG.MARK}" if single else ""
    return f"{kind} (batch rule C, {int(n_used)} spectra at predicted S/N >= {IC.C_MIN_SNR13:g}{form})"


def batch_c13_facts(src, ctx, P: pd.DataFrame) -> list:
    """The batch 13C fact text per row of P ('' = none): on an Orbitrap-class run-level source with a rule-C table,
    the row's (neutral_formula, adduct) rule-C reading passes `batch_c13_text` and the neutral carries carbon. None
    on a TOF (it has no rule C) and none on a one-file source in a main run's context. The decision reads it as an
    own 13C line of a pinned pair (a 4a fact; it lifts one rung and enters no competitor exclusion)."""
    return [txt for txt, _rng in _batch_c13_rows(src, ctx, P)]


def batch_c13_ranges(src, ctx, P: pd.DataFrame) -> list:
    """The carbon range text (isoseries.c_range_text of `batch_c13_range`) per row of P where `batch_c13_facts` gives
    the row a fact, else ''."""
    return [rng for _txt, rng in _batch_c13_rows(src, ctx, P)]


def _batch_c13_rows(src, ctx, P: pd.DataFrame) -> list:
    """[(fact text, carbon range text)] per row of P (('', '') = no fact): `batch_c13_facts`' rule."""
    from peaky.assignment.levels import isoseries as IS
    keys = list(zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)))
    out = [("", "")] * len(keys)
    iso = src.inputs.iso_checks
    if getattr(ctx, "tof_axis", None) is not None or src.main is not None or iso is None or not len(iso) \
            or "check" not in iso.columns:
        return out
    t = iso[(iso["check"].astype(str) == "C") & (iso["verdict"].astype(str) == "agree")]
    by = {}
    for r in t.to_dict("records"):
        txt = batch_c13_text(r)
        if txt:
            by[(str(r["neutral_formula"]), str(r["adduct"]))] = (txt, IS.c_range_text(batch_c13_range(r)))
    return [by.get(k, ("", "")) if "C" in (RT.fcounts(k[0]) or {}) else ("", "") for k in keys]


def positive_route_facts(P: pd.DataFrame, cm) -> list:
    """The level gradient step 5 (checked against reference identifications): the route fact on a POSITIVE
    Orbitrap source (`route_facts` gives a positive TOF none). For every unordered pair {A, B} of the traced
    positive adducts with distinct route classes the run calibrates its own bar both ways
    (`routes.route_calibration` with A then B as the base: the CHO neutrals on the base, own = the same neutral on
    the other adduct, decoys = its BR_DELTAS formula neighbours there; the lowest r on ROUTE_FACT_GRID with >=
    ROUTE_FACT_MIN_OWN own and LR >= ROUTE_FACT_LR) and keeps the lower qualifying bar. A pair (n, a), a in {A, B},
    has the fact when the other route ion is traced and co-varies with it at `covary_cm` r >= the bar, n carries no
    N (an N neutral's [M+H]+ is also (M - NH3).NH4+ or the urea twin), and neither route ion's ion formula is the
    ion of another levelled neutral. A 4a fact; it pins no split. A route pair that does not calibrate (an NH4
    route, EasyIC's) gives no fact."""
    keys = list(zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)))
    out = [[] for _ in keys]
    if not cm:
        return [""] * len(keys)
    ion_of: dict = {}
    for nn, aa in keys:
        ik = RT.ion_key(nn, aa)
        if ik:
            ion_of.setdefault(ik, set()).add(nn)

    def shared(k):
        ik = RT.ion_key(k[0], k[1])
        return bool(ik) and len(ion_of.get(ik, ())) > 1
    ads = sorted({a for (_n, a) in cm if RT.route_class(a) is not None and a.rstrip(".").endswith("+")})
    for i, A in enumerate(ads):
        for B in ads[i + 1:]:
            if RT.route_class(A) == RT.route_class(B):
                continue
            cals = [c for c in (RT.route_calibration(cm, A, B), RT.route_calibration(cm, B, A)) if c["bar"] is not None]
            if not cals:
                continue
            cal = min(cals, key=lambda c: c["bar"])
            cal_txt = f"{RT.calibration_text(cal)}, calibrated {cal['base']} -> {cal['cluster']}, the lower of both ways"
            for j, (nn, aa) in enumerate(keys):
                if aa not in (A, B):
                    continue
                o = (nn, B if aa == A else A)
                c = RT.fcounts(nn)
                if not c or "N" in c or "^N" in c or shared((nn, aa)) or shared(o):
                    continue
                r, ns = RT.covary_cm(cm, (nn, aa), o)
                if np.isfinite(r) and r >= cal["bar"]:
                    out[j].append(f"two routes co-vary beyond the run's common trend: {aa} + {o[1]} r {r:.2f} "
                                  f"over {ns} spectra ({cal_txt})")
    return ["; ".join(x) for x in out]


def route_facts(src, ctx, P: pd.DataFrame, groups, cmh=None) -> list:
    """The route fact text per row of P (one rule on every instrument; '' = none): on a negative source
    whose reagent clusters as [M+NO3]- or [M+Br]-, the pair is one of a neutral's deprotonated and reagent-cluster
    routes and the two co-vary beyond the run's common trend at r >= the run's own bar (routes.route_calibration)
    over >= ROUTE_FACT_NMIN spectra. None for a neutral carrying N or Br (its [M-H]- is also (M - HNO3).NO3- /
    (M - HBr).Br-: the HNO3 / HBr twin) or with a committed formate alias (X - CH2O2 would explain both route
    ions), and none without the batch time series (a one-file source). A 4a fact; it pins no split. On a positive
    Orbitrap source: `positive_route_facts` (the level gradient step 5); none on a positive TOF."""
    keys = list(zip(P["neutral_formula"].astype(str), P["adduct"].astype(str)))
    route = [""] * len(keys)
    if cmh is None:
        cmh = RT.LazyCM(groups)
    if _polarity(ctx) == "positive":
        # the level gradient step 5: the positive-mode route fact, every route pair with its own calibrated bar --
        # on an Orbitrap only (the rule's reference check read positive Orbitrap runs; a positive TOF has none, as before)
        if getattr(ctx, "klass", None) != "orbitrap" or not groups:
            return route
        return positive_route_facts(P, cmh())
    try:
        cluster = PR.resolve(str(src.summary.get("reagent") or "")).detect_adduct
    except Exception:  # noqa: BLE001 -- an unknown or custom profile name: no route fact
        cluster = None
    if _polarity(ctx) != "negative" or cluster not in ("[M+NO3]-", "[M+Br]-") or not groups:
        return route
    cm = cmh()
    cal = RT.route_calibration(cm, TOF_ROUTE_BASE, cluster)
    if cal["bar"] is None:
        return route
    committed = {RT.fkey(c) for c in (RT.fcounts(nn) for nn, _a in keys) if c}
    cal_txt = RT.calibration_text(cal)
    for i, (nn, aa) in enumerate(keys):
        if aa not in (TOF_ROUTE_BASE, cluster):
            continue
        c = RT.fcounts(nn)
        if not c or TOF_ROUTE_TWIN_EL & set(c):
            continue
        r, ns = RT.covary_cm(cm, (nn, TOF_ROUTE_BASE), (nn, cluster))
        if not (np.isfinite(r) and r >= cal["bar"]):
            continue
        Y = RT.fsub(c, FORMATE_UNIT)
        if Y and RT.fkey(Y) in committed and SP.space_of(ctx, nn).plausible_neutral(Y)[0]:
            continue
        route[i] = (f"two routes co-vary beyond the run's common trend: {TOF_ROUTE_BASE} + {cluster} r {r:.2f} "
                    f"over {ns} spectra ({cal_txt})")
    return route


WINDOW_LEVELS = ("4c", "4b", "4a", "3b", "3c", "2c")   # 4c: the level gradient (the old 4b split by the pinned split)
WINDOW_SHOWN = 4
WINDOW_TAG_KIND = "ion unique only within the context window"


def window_disclosure(S, rec: pd.DataFrame) -> pd.DataFrame:
    """A TOF level that rests on the context WINDOW, said so: for every pair at 4b or above (not an ion-only
    channel), the readings the space with its Van Krevelen windows opened (`Space.open_window`) proposes inside the
    pair's calibrated window and the level space does not. Such a pair's ion is unique only within the context's
    declared H/C, O/C, N/C and DBE/C windows: the readings are named in ``window_outside`` and a tag (never a
    competitor -- the window is a declared rule of the context -- and never tested). Adds ``window_outside``."""
    ctx = S.ctx
    P = S.P
    out = [""] * len(rec)
    label = getattr(getattr(ctx.space, "ctx", None), "label", "context")
    for i in range(len(rec)):
        if rec.at[i, "evidence_level"] not in WINDOW_LEVELS or _ev().truthy(P.at[i, "ion_only_reading"]):
            continue
        n, a = str(rec.at[i, "neutral_formula"]), str(rec.at[i, "adduct"])
        mz = float(pd.to_numeric(P.at[i, "mz"], errors="coerce"))
        if not np.isfinite(mz):
            continue
        sp = SP.space_of(ctx, n)
        if sp.space_reason(n) is not None:
            sp = sp.relaxed(n) or sp
        mu, sg = ctx.window_at(mz)
        if "tof_window_sigma" in P.columns and np.isfinite(float(P.at[i, "tof_window_sigma"])):
            sg = float(P.at[i, "tof_window_sigma"])
        lo, hi = mu - CX.K_SIGMA * sg, mu + CX.K_SIGMA * sg
        chans = list(ctx.channels) + ([a] if a in C.ADDUCT_SHIFTS and a not in ctx.channels else [])
        base = sp.enumerate(mz, lo, hi, chans)
        key = sp.canon(n, a)
        extra = [(v[0], v[1], v[2]) for ion, v in sp.open_window().enumerate(mz, lo, hi, chans).items()
                 if ion not in base and ion != key]
        if not extra:
            continue
        extra.sort(key=lambda x: abs(x[2] - mu))
        names = [f"{x[0]} {x[1]}" for x in extra]
        out[i] = "; ".join(names)
        tag = (f"ion unique only within the {label} context window: {len(extra)} reading(s) outside its H/C, O/C, "
               f"N/C, DBE/C windows not counted (" + "; ".join(names[:WINDOW_SHOWN])
               + (f"; +{len(names) - WINDOW_SHOWN} more" if len(names) > WINDOW_SHOWN else "") + ")")
        tags = str(rec.at[i, "tags"] or "")
        rec.at[i, "tags"] = f"{tags} | {tag}" if tags else tag
        ev = str(rec.at[i, "evidence"])
        rec.at[i, "evidence"] = (ev.replace(" · tags: none", f" · tags: {tag}") if ev.endswith(" · tags: none")
                                 else f"{ev} | {tag}")
        kinds = [k for k in str(rec.at[i, "tag_kinds"] or "").split("|") if k] + [WINDOW_TAG_KIND]
        rec.at[i, "tag_kinds"] = "|".join(sorted(set(kinds)))
    rec["window_outside"] = out
    return rec


# ---------------------------------------------------------------------------
# levelling
# ---------------------------------------------------------------------------
def na_text(klass, r200) -> str:
    if klass is None:
        return "NA · not assessed on this instrument class (no width model: the instrument class is unknown)"
    return (f"NA · not assessed on this instrument class (width model R(200) = {r200:,.0f} < "
            f"{_ev().ORBITRAP_R200:,.0f})").replace(",", " ")


def committed_pairs(per_file: dict) -> list[tuple[str, str]]:
    """The sorted committed (neutral, adduct) pairs of the per-file M0 rows."""
    out = set()
    for led in per_file.values():
        m0 = led[led["role"].astype(str) == "M0"]
        out |= {(n, a) for n, a in zip(m0["neutral_formula"].fillna("").astype(str), m0["adduct"].fillna("").astype(str))
                if n and a}
    return sorted(out)


def na_frame(src: Source, *, facts: bool = True) -> pd.DataFrame:
    """The level frame of a source the scale does not assess (a TOF-class or
    class-less width model): every committed pair NA with the reason, then --
    ``facts`` -- the pair-fact table's columns (`pair_facts`: the cheap per-pair
    facts the vetoes and step 0 read, pooled as on an Orbitrap batch), so
    tables/evidence_levels.csv keeps the facts on every run (D17). No
    enumeration, no gate, no pass A. The per-file stage asks for the scale's
    columns only (``facts=False``: no fact work at all)."""
    klass, r200 = src.instrument()
    return _unlevelled_frame(src, "NA", na_text(klass, r200), SC.CLAIM_NA, facts=facts)


def no_run_window(src: Source) -> bool:
    """Whether an Orbitrap-class source has no run window: none of its files is
    calibrated (every persisted `degeneracy_cal` null, no refit), so there is
    no sigma to borrow and no window to enumerate competitors in."""
    return not np.isfinite(context_of(src).run_window[1])


def no_window_frame(src: Source) -> pd.DataFrame:
    """The level frame of a source with no run window (`no_run_window`): every
    committed pair without a level, claim tentative, the reason in `evidence`
    (`evidence.NO_RUN_WINDOW_TEXT`) and what would lift it in `would_lift`
    (`evidence.NO_RUN_WINDOW_LIFT`: a calibrated file), the pair facts beside
    it -- as the per-file stage writes for an uncalibrated file levelled alone."""
    out = _unlevelled_frame(src, "", _ev().NO_RUN_WINDOW_TEXT, SC.claim_class(""), facts=True)
    if len(out):
        out["would_lift"] = _ev().NO_RUN_WINDOW_LIFT
    return out


def _unlevelled_frame(src: Source, level: str, evidence: str, claim: str, *, facts: bool) -> pd.DataFrame:
    keys = committed_pairs(src.per_file)
    if not keys and facts:
        return empty_levels(src)          # no committed pair: the empty frame of every stage (a blank batch)
    out = pd.DataFrame({"neutral_formula": pd.Series([k[0] for k in keys], dtype=object),
                        "adduct": pd.Series([k[1] for k in keys], dtype=object)})
    for c in SC.COLUMNS:
        out[c] = ""
    out["evidence_level"] = level
    out["evidence"] = evidence
    out["claim"] = claim
    if facts:
        F = pair_facts(src)
        F = F[[c for c in F.columns if c not in out.columns or c in ("neutral_formula", "adduct")]]
        F = F.drop_duplicates(["neutral_formula", "adduct"])
        out = out.merge(F, on=["neutral_formula", "adduct"], how="left")
    return out


def empty_levels(src: Source) -> pd.DataFrame:
    """The level frame of a source with no committed pair: no row, the columns
    `level_source` writes (neutral_formula, adduct, the scale's COLUMNS, the
    step facts, pass B's and the pair-fact table's columns) -- so the per-file
    stage, the pooled stage and their tables see the same shape on a run that
    committed nothing (an empty decoy arm, a blank file)."""
    front = ["neutral_formula", "adduct", *SC.COLUMNS]
    from peaky.assignment.levels import naming as NM
    cols = front + [c for c in DC.RECORD_COLUMNS if c not in front] + list(NM.UNIVERSE_COLUMNS)
    facts = pair_facts(src)
    for c in [*facts.columns, *CP.PASS_B_COLUMNS]:
        if c not in cols:
            cols.append(c)
    return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})


def attach_same_air(src: Source, partner, *, axis_table=None, axis_fallback: bool = True) -> dict:
    """The TOF test set's same-air partner (sameair.py): the same instrument's other reagent channel. On a TOF-class
    source with a negative reagent cluster this calibrates the cross fact's bar on the source's own neutrals and, when
    a probe table is at hand (``axis_table``: a frame or CSV path; else the run directory's tables/tof_axis.csv or
    mass_axis.csv), refits the TOF axis with the partner's registration anchors (sameair.anchor_rows) -- the
    summary's mass_axis.tof_axis is replaced, with a ``registered`` record. ``axis_fallback`` False: no look in the
    run directory (a relevel hands exactly the table the batch had, or none, as the batch's frame source had no
    directory to look in). Returns the source's record (``same_air_record``; {} when nothing applies)."""
    klass, _r = src.instrument()
    try:
        cluster = PR.resolve(str(src.summary.get("reagent") or "")).detect_adduct
    except Exception:  # noqa: BLE001 -- an unknown profile: no same-air reading
        cluster = None
    if klass != "tof" or partner is None or cluster not in SA.CLUSTER.values() or src.main is not None:
        return {}
    series = SA.hourly_cm(src.inputs.ts)
    cal = SA.calibration(series or {}, cluster, partner)
    rec = dict(partner=partner.name, partner_cluster=partner.cluster, cluster=cluster, bar=cal["bar"],
               n_neutrals=cal["n"], calibration=SA.calibration_text(cal), _series=series, _cal=cal)
    table = axis_table
    if isinstance(table, str):
        table = pd.read_csv(table)
    if table is None and src.path and axis_fallback:
        for name in ("tof_axis.csv", "mass_axis.csv"):
            p = os.path.join(src.path, "tables", name)
            if os.path.exists(p):
                table = pd.read_csv(p)
                break
    applied = ((src.summary.get("mass_axis") or {}).get("tof_axis") or {}).get("applied")
    if table is not None and applied and "offset_ppm" in table.columns and "mz_theory" in table.columns:
        # the batch corrected its m/z by this axis: the probe table's offsets were read before -- move them onto the
        # corrected axis the per-file positions (the anchors') sit on
        from peaky.batch import tofaxis as _TA
        table = table.assign(offset_ppm=pd.to_numeric(table["offset_ppm"], errors="coerce")
                             - _TA.TofAxis.from_dict(applied).centre(pd.to_numeric(table["mz_theory"], errors="coerce")))
    if table is not None and cal["bar"] is not None:
        A = SA.anchor_rows(src.inputs.ts, src.per_file, series or {}, cluster, partner, cal["bar"])
        ax, t = SA.register_axis(table.drop(columns=[c for c in ("tof_axis_use", "tof_axis_kept", "tof_axis_resid_ppm")
                                                     if c in table.columns]), A)
        old = CX.tof_axis_of(src.summary)
        # a self-calibrated axis (batch.tofselfcal) already reaches past the reference span on the batch's own peaks
        # and carries the levels' 'self-calibrated' scope: a registration refit is rebuilt from the reference table
        # alone and would replace it with a reference-style record, the scope and every self-calibrant's
        # leave-one-out shift silently gone -- it stands
        from peaky.batch.tofaxis import SELF_SCOPE as _SELF_SCOPE
        selfcal = old is not None and old.scope == _SELF_SCOPE
        if ax is not None and not selfcal and (old is None or ax.last > old.last):
            used = t[(t.get("source") == SA.ANCHOR_SOURCE) & t["tof_axis_kept"].astype(bool)] if len(A) else t.iloc[0:0]
            reg = dict(partner=partner.name, n_anchors=int(len(A)), n_used=int(len(used)),
                       last_before=None if old is None else old.last, last_after=ax.last,
                       anchors="; ".join(f"{r.neutral} {r.channel}" for r in used.itertuples()))
            carry = CX.tof_carryover_of(src.summary)
            extrap = ((src.summary.get("mass_axis") or {}).get("tof_axis") or {}).get("extrap")
            src.inputs.summary.setdefault("mass_axis", {})["tof_axis"] = dict(
                {"fitted": True, **ax.as_dict(), "registered": reg}, **({"applied": applied} if applied else {}),
                **({"carryover": carry} if carry else {}), **({"extrap": extrap} if extrap else {}))
            rec["registered"] = reg
            rec["_table"] = t
        else:                           # nothing carries the span further: the axis stands as it was
            rec["registered"] = dict(partner=partner.name, n_anchors=int(len(A)), n_used=0,
                                     last_before=None if old is None else old.last,
                                     last_after=None if old is None else old.last,
                                     **({"why": "the self-calibrated axis stands"} if selfcal else {}))
    src.same_air = partner
    src.same_air_record = rec
    src.ctx = None                      # the context reads the axis: rebuild it
    return rec


def level_source(src: Source, *, partners=None, same_air=None, axis_table=None,
                 axis_fallback: bool = True) -> pd.DataFrame:
    """One row per pair: neutral_formula, adduct, the scale's COLUMNS, then the
    step facts (split, positive fact, named list, NH4 / window / chloride
    notes, tag kinds, the internal pass's level and why) and the pair / pass-B
    fact columns. ``partners`` = {neutral: {route class: [partner text]}}
    (`partners_from`; never on a one-file adapted source). ``same_air`` = a TOF's other reagent channel
    (sameair.SameAir; `attach_same_air`, with ``axis_table`` and ``axis_fallback``). A TOF batch source with a
    fitted axis also gets the F2 note's trailing columns (levels.axis.level_columns; no level reads them)."""
    if same_air is not None:
        attach_same_air(src, same_air, axis_table=axis_table, axis_fallback=axis_fallback)
    klass, _r = src.instrument()
    if klass != "orbitrap" and not (klass == "tof" and CX.tof_axis_of(src.summary) is not None):
        return na_frame(src)
    if not committed_pairs(src.per_file):
        return empty_levels(src)
    if no_run_window(src):
        return no_window_frame(src)
    S = prepared(src)
    if src.one_file_minima:
        partners = None
    ms2 = getattr(src.inputs, "ms2_facts", None)
    if ms2 is not None:
        # the level option label_alone_4b: an MS2 reagent release is another 4a fact of its pair, so the decision
        # knows it before the record (a label + release pair reads as with the option off)
        from peaky.assignment.levels import ms2 as MS2
        S.ms2_release = MS2.release_pairs(ms2)

    def decision():
        res = DC.inpass(S, partners)
        texts = DC.inpass_texts(S, res)
        lv = DC.relevel(S, res)
        rec = DC.records(S, res, texts, lv)
        if getattr(S.ctx, "tof_axis", None) is not None:
            rec = window_disclosure(S, rec)
        rec["claim"] = rec["evidence_level"].map(SC.claim_class)
        rec["test_set"] = SC.test_set_of(klass)      # the check this class's levels were validated on
        if ms2 is not None:
            # levels.ms2: after the decision and the record -- MS2 precedence over 5a / 5b, the release as a
            # 4a fact, the loss as the 3b fact; a pair's ion is its neutral + adduct. The pairs whose only 4a fact
            # is the 15N label under label_alone_4b (none when off) tell its precedence path not to count the label
            before = rec
            rec = MS2.apply(rec, ms2, tof=klass == "tof", opts=S.level_options, uv=DC.universe_of_prepared(S),
                            label_alone=DC.label_alone_pairs(S, res))
            # a urea cluster the partner rule did not settle whose split the MS2 release pinned: its cell says so
            from peaky.assignment.levels import clusterpartner as CPT
            rec = CPT.after_ms2(before, rec)
        return rec

    # the partner rule (level option cluster_partner; off: nothing runs): the partners' levels as the scale gives
    # them with the rule off -- one rule-off decision on the same prepared source first (levels.clusterpartner.attach)
    from peaky.assignment.levels import clusterpartner as CPT
    CPT.attach(S, decision)
    rec = decision()
    front = ["neutral_formula", "adduct", *SC.COLUMNS]
    rest = [c for c in rec.columns if c not in front]
    # pass B's in-memory columns (CP.PASS_B_INTERNAL) are the decision's, never the table's
    facts = S.P[[c for c in S.P.columns if c not in rec.columns and c not in CP.PASS_B_INTERNAL]]
    out = pd.concat([rec[front + rest], facts.reset_index(drop=True)], axis=1)
    # the F2 note (levels.axis): after the decision and the record, so no level reads it -- trailing columns only
    return AX.level_columns(src, S, out)
