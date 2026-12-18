"""Top-level orchestrator + CLI.

Wires the spine (chemistry, contexts, ledger), the oracle (io_mascope), the
prescan (isotopes), and the three-pass director (passes) into one run and
records a reproducibility manifest with every locked module version.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass, field

import pandas as pd

from peaky.assignment import acid_clusters
from peaky.assignment import admission
from peaky.assignment import blocked
from peaky.assignment import cleanup
from peaky.chem import chemistry as C
from peaky.chem import contexts
from peaky.assignment import degeneracy
from peaky.io import io_mascope
from peaky.io import replay as _replay
from peaky.io import netwait as _netwait
from peaky.chem import isotopes
from peaky.assignment import iso_response
from peaky.assignment import isoguard
from peaky.assignment import labeled
from peaky.assignment import ladders
from peaky.assignment import ledger
from peaky.assignment import masscal
from peaky.assignment import passes
from peaky.assignment import evidence
from peaky.assignment import plausibility
from peaky.chem import reagents
from peaky.chem import resolution as RES
from peaky.assignment import reflists
from peaky.assignment import resolvability
from peaky.assignment import selfcentre
from peaky.assignment import sidelobe_guard
from peaky.assignment import residual
from peaky.assignment import siloxane
from peaky.assignment import solvent_clusters
from peaky.assignment import targeted
from peaky.assignment import tiers
from peaky.assignment import tof_m1
from peaky.assignment import tof_error
from peaky.batch import timeseries
from peaky.batch import sampling as _sampling

__version__ = "0.8.4"  # 0.8.4: a profile-only channel ([M]-.) is no detected channel, no side channel and no carried channel; the stats record one the run opened (profile_channels); 0.8.3: run drops the batch series' attrs on its first line (after the replay wrapper digested them)
                       # 0.8.2: _safe lets a transient network error through inside a batch's per-file retry (io.netwait.propagates)
                       # 0.8.1: 0.7.6 + replay 0.8.0
                       # replay 0.8.0: run's result is kept in a recording and served by a merge-only replay (peaky/io/replay.py)
                       # 0.7.6: finalize stamps the merge scope (targeted.MERGE_COL) from the target units;
                       #   the search windows add the targets' series neighbourhood (pass 2's units, cfg.series_max_iter)
                       # 0.7.5: run(target_windows=): a TARGETED run (targeted.py) -- the later proposers search
                       #   the windows only, the ledger's other rows are 'unsearched'; stats["targeted"]
                       # 0.7.4: the brightness path of the admission gate: brightness_sn (sampling.ledger_brightness) stamped before
                       #   admission.stamp_admission
                       # 0.7.3: + the isotope-contradiction guard stage after `evidence` (isoguard.py, stats["isotope_guard"])
                       # 0.7.3: the TOF error model reaches the scorer and the grid (tof_error.search_ppm)
#                        0.7.2: + every unexplained row says why (blocked.py: blocked_reading / blocked_by);
#                        + cfg.width_model: the run's width model for every stage's commit contract
#                        0.7.1 the run profile into the tier stage (the NOx-skeleton cap, stats["nox_skeleton_gate"]); 0.7.0 the Orbitrap side-lobe guard before pass 0, the run's
#                        context profile (the NOx-skeleton switches) and the
#                        element_evidence stage (clears and locks a heteroatom
#                        reading the file's own lines contradict)
#                        0.6.1: the v2 fit (0.6.0) with main's solvent_clusters stage
#                        (0.5.2) under it: a run stamped 0.6.0 was scored before
#                        that stage existed, so the two are told apart.
#                        0.6.0: every candidate scored with the v2 fit at the
#                        sample's own mass width, so no run of this version is
#                        comparable with a 0.5.x one; it is what a published run
#                        stamps.
#                        0.5.2: + solvent_clusters stage (source-solvent cluster
#                        ladders, pass-0 slot)
#                        0.5.1: a batch defers the hydrocarbon-on-N-cluster
#                        re-read to its merged ledger (run(reagent_n_relabel=False))


def _parsed_version(path: "Path") -> str | None:
    """A module's ``__version__`` string, read from its AST -- never imported.

    Importing 38 modules just to read a string would drag matplotlib, the Mascope
    SDK and `pipeline` into every run, and `assign.py` cannot import the batch
    orchestrator that CALLS it without inverting the dependency. Parsing sidesteps
    both, and is why every module can be registered instead of the subset this
    file happens to import.
    """
    import ast

    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError):              # unreadable / not valid python
        return None
    for node in tree.body:                      # module scope only, like a reader
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "__version__" for t in targets):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value
    return None


def _scan_module_versions() -> dict:
    """Walk the package and collect every module `__version__`. Cached: the files
    cannot change mid-process, and `run()` asks once per SAMPLE (a 230-spectrum
    batch would otherwise re-parse the tree 230 times)."""
    from pathlib import Path

    from peaky import paths
    root = Path(paths.PKG_ROOT)
    out: dict[str, str] = {}
    for py in sorted(root.rglob("*.py")):
        if py.name == "__init__.py":
            if py.parent == root:
                continue        # peaky/__init__.py holds the PACKAGE version, which
                                # the manifest records as code.package_version
            name = py.parent.name              # a sub-package (assignment/passes)
        else:
            name = py.stem
        version = _parsed_version(py)
        if version is None:
            continue
        if name in out:         # two files share a stem -> keep BOTH, the second
            name = py.relative_to(root).with_suffix("").as_posix()   # keyed by path
        out[name] = version
    return out


_MODULE_VERSIONS_CACHE: dict | None = None


def module_versions() -> dict:
    """Every versioned peaky module, `name -> __version__`, for the run manifest.

    DERIVED, not declared. The hand-written dict this replaces listed only the
    modules `assign.py` imports at module level, so it had gone 17 modules stale
    -- `traces` and `pipeline`, carrying the newest per-peak admission and
    set-cover selection behaviour, reported `None` in every manifest. A registry
    read off the package tree cannot drift from it.

    Keys are module names (`assign`, `traces`), a sub-package taking its own name
    (`passes`); `code.module_hashes` pins the same files by sha1 under their
    package-relative paths. Returns a fresh dict -- the cache is not the caller's
    to mutate.
    """
    global _MODULE_VERSIONS_CACHE
    if _MODULE_VERSIONS_CACHE is None:
        _MODULE_VERSIONS_CACHE = _scan_module_versions()
    return dict(_MODULE_VERSIONS_CACHE)


def _degen_summary(led, channels=None, families=None) -> dict:
    """Compact manifest summary of the degeneracy audit: how many M0 rows it
    measured, how many it could only bound (the committed formula outside the
    run's space) or not measure, and the channels / opened families it counted."""
    m0 = led[led["role"] == ledger.ROLE_M0]
    note = m0["degeneracy_note"].astype(str) if "degeneracy_note" in m0.columns else pd.Series(dtype=str)
    out = {"not_measured": int(note.str.startswith("not measured").sum()),
           "lower_bound": int(note.str.contains("count is a lower bound", regex=False).sum())}
    if channels is not None:
        out["channels"] = list(channels)
    if families is not None:
        out["families"] = list(families)
    d = pd.to_numeric(m0["degeneracy_density"], errors="coerce").dropna() \
        if "degeneracy_density" in m0.columns else pd.Series(dtype=float)
    if not len(d):
        return {"measured": 0, **out}
    d = d.astype(int)
    return {"measured": int(len(d)), "degenerate_ge2": int((d >= 2).sum()),
            "max_density": int(d.max()), **out}


def _stage_degeneracy(st):
    """The honest mass-degeneracy count (degeneracy.py) over what THIS run could
    commit: its channels (the adducts it scored), the context's element budget
    widened by the contaminant families this file opened -- declared by the
    context, the reagent's organohalogen family, the GKA evidence pass 3 carried --
    and the curated formulas (the pass-0 registry, the active reference lists)."""
    curated = _curated(st)
    carry = st.series_carry or {}
    families = degeneracy.opened_families(
        st.profile if st.do_pass3 else None, st.reagent if st.do_pass3 else None,
        carry.get("evidence"), st.led)
    # the calibration the count's window is centred on (tiers._calibrate on the
    # ledger as it stands here; None = uncalibrated, the count is skipped) --
    # kept on the run state: the per-file evidence level's step-1 window is this
    # SAME (mu, sigma), and the run's stats persist it (`degeneracy_cal`)
    cal = tiers._calibrate(st.led[st.led["role"] == ledger.ROLE_M0],
                       st.led.loc[st.led["role"] == ledger.ROLE_ISO, "parent_peak_id"].value_counts(),
                       carry=getattr(st.cfg, "axis_edge_carry", None))
    st.degeneracy_cal = None if cal is None else (float(cal[0]), float(cal[1]))
    if cal is None and getattr(st, "keep_pool_inputs", False):
        # the ledger as the degeneracy and tier stages see it: a batch that lends
        # this file its pooled calibration re-runs both on it (calpool.apply_pool);
        # kept only when the caller asked for it (a batch's per-file run)
        st.at_tiers = st.led.copy(deep=True)
    degeneracy.apply_degeneracy(st.led, cal=cal, context=st.profile, adducts=st.adducts,
                                families=families, curated=curated, log=st.log)
    return _degen_summary(st.led, st.adducts, families)


def _pool_inputs(st):
    """calpool.PoolInputs of a run whose degeneracy stage ran uncalibrated: the
    ledger as that stage found it, the final cfg and profile, the channels, the
    families the stage opened, the curated formulas and the evidence stage's
    run inputs. None otherwise (a calibrated file, or the stage did not run)."""
    if getattr(st, "degeneracy_cal", "absent") is not None or getattr(st, "at_tiers", None) is None:
        return None
    from peaky.assignment import calpool
    fams = (st.summaries.get("degeneracy") or {}).get("families") or ()
    return calpool.PoolInputs(at_tiers=st.at_tiers, cfg=st.cfg, profile=st.profile, adducts=list(st.adducts or []),
                              families=tuple(fams), curated=_curated(st), level_inputs=st.level_inputs)


def _module_hashes() -> dict:
    """sha1 of each module file -- the manifest must pin the EXACT code of a
    run; static version strings are not bumped on every edit (v15-vs-v16
    lesson: two runs differed only via an un-versioned passes.py edit).

    Anchored at the package root and RECURSIVE (`rglob`) so it keeps pinning every
    module regardless of sub-package nesting; keys are package-relative POSIX paths
    (e.g. `chem/chemistry.py`) so they stay unique across sub-packages."""
    import hashlib
    from pathlib import Path

    from peaky import paths
    d = Path(paths.PKG_ROOT)
    return {p.relative_to(d).as_posix(): hashlib.sha1(p.read_bytes()).hexdigest()[:12]
            for p in sorted(d.rglob("*.py"))}


@dataclass
class _RunState:
    """Mutable run context threaded to every pipeline stage."""

    client: object
    sample_id: str
    led: object
    profile: object
    pre: object
    cfg: object
    adducts: list
    reagent: object
    has_halogen: bool
    do_pass2: bool
    do_pass3: bool
    do_pass4: bool
    do_pass5: bool
    do_pass_certified: bool
    reflists_active: object
    ts_peaks: object
    label_isotope: object
    label_max: int
    log: object
    checkpoint_dir: object
    # False on a batch: the hydrocarbon-on-N-cluster re-read is decided once on
    # the merged ledger (assign_batch.run), not per file -- its skip key is a
    # presence test that flips with each file's S/N.
    reagent_n_relabel: bool = True
    # GKA series evidence measured in the pass-3 CURATED phase and handed to the
    # late `pass3_series` stage (a DataFrame + member sets; never serialized).
    series_carry: object = None
    # the neutral formulas a --corroborate source holds: accepted for the
    # caller's record only -- the per-file evidence level takes no partners
    # (a batch's merge vote reads the cross set in the parent)
    corroborate: set = field(default_factory=set)
    # the peak-width model the `resolvability` stage reads (chem.resolution);
    # None = no model, the stage is skipped and its columns stay NA; it also
    # sets the evidence level's instrument class (no model: not assessed)
    resolving_power: object = None
    # the reagent halogen the evidence levels read (evidence.channel_halogen of
    # the declared channels, C43); DETECT_HALOGEN = count the committed clusters
    reagent_halogen: object = evidence.DETECT_HALOGEN
    # the reagent profile's NAME (chem.profiles; the evidence level's
    # enumeration space); None = found from the run's adducts
    reagent_profile: object = None
    # the degeneracy stage's calibration (mu, sigma) ppm; None = uncalibrated;
    # "absent" = the stage did not run (stats then record no `degeneracy_cal`)
    degeneracy_cal: object = "absent"
    # how the run's reference lists were activated (levels.lists.activation_record:
    # {tags, matched}); None = not recorded (the context source then says so)
    reflists_context: object = None
    # the active lists that act at assignment (reflists.acting: assign = never dropped; the --list-roles switch)
    reflists_acting: object = None
    # the sample's scoring snapshot (io_mascope.scoring_snapshot): its fitted
    # mass sigma and the scorer's match window size the TOF ion-M+2 test's
    # search window (tiers.apply_tof_m2); None = the scorer's TOF window alone
    scoring: object = None
    # the run inputs the `evidence` stage levelled the file with (a batch
    # re-levels an uncalibrated file in its pooled window: calpool.apply_pool)
    level_inputs: object = None
    # keep what a batch-pooled tier calibration re-applies (`run(keep_pool_inputs=)`):
    # a batch's per-file runs only; a single-sample run is never pooled
    keep_pool_inputs: bool = False
    # an uncalibrated file's ledger as the degeneracy stage found it (None on a
    # calibrated one, or when not kept): what a batch-pooled calibration re-tiers it on
    at_tiers: object = None
    # the acid-cluster side channel's gate verdict ({'record', 'state'}, acid_clusters.gate), set by pass 3;
    # None = no acid-cluster channel requested (or pass 3 off)
    acid_clusters: object = None
    summaries: dict = field(default_factory=dict)
    plaus_audit: list = field(default_factory=list)


@dataclass
class _Stage:
    """One pipeline step. ``fn(st)`` does the work; ``when(st)`` gates it; ``safe``
    wraps it so a failure can't lose prior work; ``store`` keeps its summary."""

    name: str
    fn: object
    when: object = (lambda st: True)
    safe: bool = True
    store: bool = True


def _checkpoint(st, tag):
    if st.checkpoint_dir:
        from pathlib import Path
        Path(st.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        st.led.to_csv(
            Path(st.checkpoint_dir) / f"{st.sample_id}_ledger_{tag}.csv", index=False)


def _safe(st, tag, fn):
    """Run a stage; a failure (e.g. a server 500) must not lose prior passes' work."""
    import time as _time

    t0 = _time.time()
    try:
        s = fn()
    except Exception as e:  # noqa: BLE001
        if _netwait.propagates(e):
            raise           # a dropped connection in a file the batch re-runs (io.netwait): not a stage failure
        st.log(f"[run] {tag} FAILED: {type(e).__name__}: {e}")
        s = {"committed": 0, "locked": 0, "iso_attached": 0, "error": str(e)}
    s["elapsed_s"] = round(_time.time() - t0, 1)
    st.log(f"[run] {tag} took {s['elapsed_s']}s")
    _checkpoint(st, tag)
    return s


def _stage_pass3_curated(st):
    """Pass 3, first half: cluster resolution + the profile's own families. The
    GKA-opened families are held back to `pass3_series` (see run_pass3.__doc__)."""
    late = getattr(st.cfg, "pass3_series_late", True)
    res = passes.run_pass3(
        st.client, st.sample_id, st.led, st.profile, st.pre, st.cfg, st.adducts,
        log=st.log, phase="curated" if late else "all", reagent=st.reagent)
    # only the curated phase emits a carry, so `pass3_series` self-disables when
    # the knob is off -- the stage's `when` needs no second condition.
    st.series_carry = res.pop("_carry", None)
    # the acid-cluster side channel's per-file gate and partners (acid_clusters.py):
    # the late `acid_clusters` stage relabels the same-ion organonitrate readings
    # with it, and the stats carry its record
    ac = res.pop("_acid_clusters", None)
    if ac is not None:
        st.acid_clusters = ac
    if st.acid_clusters is not None and st.acid_clusters.get("record") is not None:
        res["acid_clusters"] = {k: st.acid_clusters["record"][k]
                                for k in ("open", "acted", "obs", "decoy_mean", "spec", "committed")}
    return res


def _stage_acid_clusters(st):
    """Case (b) of the acid-cluster side channel (acid_clusters.relabel_partners): in a file whose gate opened on
    a TOF-class run, every committed same-ion organonitrate reading at an anchor's +HNO3 partner position --
    whichever pass committed it -- takes the cluster reading case (a) commits, so one file prints one reading
    for the ion. After every proposer and the element-evidence backstop, before degeneracy and tiers."""
    ac = st.acid_clusters or {}
    return acid_clusters.relabel_partners(st.led, ac.get("record"), ac.get("state"), log=st.log)


def _stage_pass3_series(st):
    """Pass 3, second half: the evidence-opened families, claiming from whatever
    passes 4/5/7 could not explain. Evidence comes from the curated phase."""
    return passes.run_pass3(
        st.client, st.sample_id, st.led, st.profile, st.pre, st.cfg, st.adducts,
        log=st.log, phase="series", carried=st.series_carry, reagent=st.reagent)


def _stage_composite(st):
    """Composite detection + de-blend. Halide-CIMS only -- in positive urea mode
    the even-shift residual is ordinary 13C2/18O/34S structure, not a co-component,
    so the test is skipped. split_composites appends rows, so rebind st.led."""
    if st.has_halogen:
        st.summaries["composite"] = _safe(
            st, "composite", lambda: passes.detect_composites(st.led, st.cfg, log=st.log))
        n_before = len(st.led)
        st.led = passes.split_composites(st.led, st.cfg, log=st.log)
        st.summaries["composite_split"] = {"split": len(st.led) - n_before}
    else:
        st.summaries["composite"] = {"flagged": 0, "skipped": "no halogen adduct"}
        st.summaries["composite_split"] = {"split": 0}
        st.log("[run] composite test skipped (no halogen adduct -- even-shift "
               "residual is isotope structure, not a co-component signature)")
    _checkpoint(st, "audit")


def _stage_reagent_post(st):
    """Final reagent sweep: catch cluster peaks the passes left unexplained, then
    AUTHORITATIVELY reclaim any reagent-cluster mass a pass committed an analyte M0
    onto (the urea `[R_n+H]+`/`[R_n+NH4]+` == `CHNO`/`CH4N2O` degeneracy)."""
    n = reagents.label_reagents(st.led, st.reagent, ppm=12.0)
    if n:
        st.log(f"[run] post-labeled {n} more reagent-cluster peaks")
    reagents.reclaim_reagent_clusters(st.led, st.reagent, ppm=12.0, log=st.log)
    # claim the bright ¹³C/¹⁵N (and halide heavy-isotope) satellites of the reagent
    # ions -- they otherwise dominate the unexplained residual (the urea-dimer ¹³C/¹⁵N
    # at 122.075/122.069 were the two biggest 'unexplained' peaks of the batch).
    reagents.label_reagent_isotopologues(st.led, log=st.log)


def _stage_timeseries(st):
    """Time-resolved disposition when a batch TS is supplied (runs last)."""
    ts_reagent_mzs = None
    if st.reagent in reagents._POSITIVE_REAGENTS or st.reagent == "EasyIC":
        ts_reagent_mzs = [m for (_l, m, _f) in reagents.build_library(st.reagent)]
    return timeseries.apply_timeseries(
        st.led, st.ts_peaks, reagent_mzs=ts_reagent_mzs, log=st.log)


def _stage_plausibility(st):
    """The shared-oracle demotes (O-monster, carbon cluster) and the element-budget
    demote: a commit whose neutral lies outside the run context's element budget
    (contexts.element_budget) and that no curated list names -- the pass-0
    registry for this polarity/context or an active reference list -- is
    Candidate + tentative_lead (plausibility.demote_off_budget), unless every
    over-budget Cl / Br / S shows its own isotope line (an Orbitrap-class run:
    the run's cfg)."""
    label = getattr(st.profile, "label", None)
    # the run's own profile (its run-level switches: the NOx skeleton reading)
    return plausibility.demote_implausible(
        st.led, audit=st.plaus_audit, log=st.log, context=st.profile if label else None,
        curated=_curated(st), cfg=st.cfg)


def _curated(st) -> frozenset:
    """The formulas a curated list stands behind for this run: the pass-0
    registry for its polarity/context and the acting reference lists' formulas,
    each half gated by the list roles (passes.curated_formulas)."""
    return passes.curated_formulas(getattr(st.profile, "polarity", "negative"),
                                   getattr(st.profile, "label", None),
                                   getattr(st.cfg, "reflist_formulas", None),
                                   roles=reflists.list_roles_of(st.cfg))


def _acting(st):
    """The active lists that act at assignment (assign.run's reflists.acting); a state built without it (a test)
    reads every active list."""
    a = getattr(st, "reflists_acting", None)
    return a if a is not None else st.reflists_active


def _universe_roles():
    """The universe roles in force (levels.universe.CONFIG; default the committed sources.toml)."""
    return reflists.roles_in_force()


def _tof_lines_record(cfg, model) -> dict:
    """The scorer's TOF minor-line record (io_mascope.set_tof_lines): the run's width model, its detection
    edge and its M+1 model (None: the prior)."""
    wm = getattr(cfg, "width_model", None)
    return {"resolution": wm.as_dict() if hasattr(wm, "as_dict") else wm,
            "edge": getattr(cfg, "noise_edge_cps", None), "m1": model}


def _iso_merge_record(cfg, width_model, log=None) -> dict | None:
    """The scorer's predicted-line merge record (io_mascope.set_iso_merge; local_scoring.merge_lines) when the run
    merges the lines one picked peak holds (PassConfig.iso_merge), else None: the run's width model (`as_dict`, the
    model the resolvability stage and the TOF minor-line judge read) or None, which the scorer reads as its
    conservative default width (local_scoring.MERGE_FALLBACK_R200), and which of the two it is.
    Only the local scorer reads the record: with PEAKY_LOCAL_SCORING=0 the server's match_compounds scores every
    predicted line on its own, so a run that asked for the merge is told (through `log`) that it has none."""
    if not getattr(cfg, "iso_merge", False):
        return None
    if log is not None and not io_mascope._local_scoring_enabled():
        log("[run] WARNING: --iso-merge (PassConfig.iso_merge) has no effect: PEAKY_LOCAL_SCORING=0 scores on the "
            "server (match_compounds), which matches every predicted isotope line on its own")
    wm = width_model.as_dict() if hasattr(width_model, "as_dict") else None
    return {"resolution": wm, "width_source": "model" if wm is not None else "default"}


def _iso_absence_records(cfg, width_model, log=None) -> tuple[dict | None, dict | None, dict, dict]:
    """The two optional readings of an absent predicted line (local_scoring module note), from the run's switches
    and its instrument class: (scorer record (a) or None, scorer record (b) or None, stats record (a) or None,
    stats record (b) or None). (a) PassConfig.iso_absence_pdet acts on an Orbitrap-class run only, (b)
    PassConfig.iso_absence_reagent_line on a TOF-class run only; a switch that is on elsewhere hands the scorer
    nothing and its stats record says "not applied". A switch that is off has no stats record (the per-file stats
    as before). Only the local scorer reads the records: with PEAKY_LOCAL_SCORING=0 a run that asked for either
    is told (through `log`) that it has none."""
    from peaky.io import local_scoring as LS
    cls = getattr(cfg, "instrument_class", None)
    rec_a = rec_b = st_a = st_b = None
    if getattr(cfg, "iso_absence_pdet", False):
        on = cls == "orbitrap"
        rec_a = {"S50": LS.PDET_S50, "beta": LS.PDET_BETA} if on else None
        st_a = {"mode": "on", "instrument": cls, "applied": on,
                "S50": LS.PDET_S50, "beta": LS.PDET_BETA, "share_source": LS.PDET_SHARE_SOURCE}
        if not on:
            st_a["note"] = "not applied (acts on an Orbitrap-class run only)"
    if getattr(cfg, "iso_absence_reagent_line", False):
        wm = width_model.as_dict() if hasattr(width_model, "as_dict") else None
        # the neighbour is looked for within the run's own width model; without one (the scorer's default width
        # is an Orbitrap's) the reading is not applied
        on = cls == "tof" and wm is not None
        rec_b = {"resolution": wm} if on else None
        st_b = {"mode": "on", "instrument": cls, "applied": on,
                "width_source": (LS.MERGE_WIDTH_MODEL if wm is not None else None),
                "fwhm_rule": LS.REAGENT_LINE_FWHM, "height_rule": f">= {LS.REAGENT_LINE_HEIGHT:g} x predicted",
                "merged_share_min": LS.REAGENT_LINE_MERGED_SHARE_MIN}
        # every reason that applies, in one note
        why = ((["acts on a TOF-class run only"] if cls != "tof" else [])
               + (["the run has no width model"] if wm is None else []))
        if why:
            st_b["note"] = f"not applied ({'; '.join(why)})"
    if log is not None and (st_a or st_b) and not io_mascope._local_scoring_enabled():
        log("[run] WARNING: --iso-absence-pdet / --iso-absence-reagent-line have no effect: PEAKY_LOCAL_SCORING=0 "
            "scores on the server (match_compounds), which charges every absent line as before")
    return rec_a, rec_b, st_a, st_b


def _stand_in_tof_lines(sample_id: str, *, before_stage: bool) -> dict | None:
    """A stand-in's (a decoy arm's) TOF minor-line record, on the measured sample's schedule. The snapshot it
    inherited holds the measured sample's FINAL record -- its fitted M+1 model -- but that sample read the
    prior in passes 1-3 and its model from the `tof_m1` stage on; judged otherwise, a decoy would face
    different ceilings in passes 1-3 than the real sample did. So: before the stage the record reads the
    prior (the inherited model kept aside under "m1_inherited", which the scorer ignores); at the stage it
    reads the inherited model (the prior's record where the snapshot holds none). Returns that model at the
    stage, None before it or without an inherited TOF record. A stand-in fits no model of its own, as it
    fits no isotope-line response."""
    rec = (io_mascope.iso_scoring(sample_id) or {}).get("tof")
    if not rec:
        return None
    kept = rec.get("m1_inherited", rec.get("m1"))
    if before_stage:
        io_mascope.set_tof_lines(sample_id, {**rec, "m1": None, "m1_inherited": kept})
        return None
    model = dict(kept) if isinstance(kept, dict) else tof_m1.prior_record()
    io_mascope.set_tof_lines(sample_id, {**rec, "m1": model, "m1_inherited": kept})
    return model


def _stage_tof_m1(st):
    """The TOF M+1 model (assignment/tof_m1.py), fitted ONCE per pass through the stages from the committed
    M0s -- after pass 3, before the envelope sweep and the pre-pass-4 carbon clamp (or, without pass 4,
    before the isotope audit), so no clamp or attach cap has shaped its population -- and handed to the
    scorer: passes 4 onward read their minor lines against it instead of the prior. A stand-in takes the
    measured sample's model instead (`_stand_in_tof_lines`), for its clamps as for its scorer."""
    if io_mascope.iso_scoring_inherited(st.sample_id):
        inherited = _stand_in_tof_lines(st.sample_id, before_stage=False)
        if inherited is not None:
            st.cfg.tof_m1_model = inherited
            st.log(f"[tof-m1] inherited with the stand-in's snapshot: {tof_m1.describe(inherited)}")
    model = tof_m1.model_for(st.led, st.cfg, log=st.log)
    if not io_mascope.iso_scoring_inherited(st.sample_id):
        io_mascope.set_tof_lines(st.sample_id, _tof_lines_record(st.cfg, model))
    return {"source": model["source"], "n": model["n"]}


def _stage_element_evidence(st):
    """The element-evidence gate (plausibility.gate_element_evidence): after
    every proposer, before degeneracy / tiers, CLEAR a non-curated commit whose
    heteroatom the file's own peak list contradicts -- an exact-offset 81Br /
    37Cl / 34S / 29Si / 30Si line the file's calibration says it would show is
    absent -- and a monoisotopic P / I a widened search put in a profile that
    budgets it at 0. The class-gated half reads cfg.instrument_class. On a
    context whose element budget is hard (ContextProfile.hard_element_budget)
    it then clears every commit outside the run's element spaces that no
    curated list names (plausibility.clear_off_hard_budget: the backstop behind
    passes 4, 6 and 7, which apply the budget at their source)."""
    out = plausibility.gate_element_evidence(
        st.led, profile=st.profile, curated=_curated(st), cfg=st.cfg,
        resolution=st.resolving_power, scoring=st.scoring, audit=st.plaus_audit, log=st.log)
    check = passes.hard_budget_check(st.profile, st.cfg, reagent=st.reagent)
    if check is not None:
        out.update(plausibility.clear_off_hard_budget(
            st.led, check=check, label=getattr(st.profile, "label", "?"), audit=st.plaus_audit, log=st.log))
    return out


def _profile_name_for(adducts) -> str | None:
    """The registered reagent profile whose analyte channels are exactly
    `adducts` (the run's forced or detected list, before the side channels
    join): its name, or None when no profile -- or more than one -- matches."""
    from peaky.chem import profiles as PR
    want = {str(a) for a in (adducts or ())}
    if not want:
        return None
    names = sorted({p.name for p in PR._BY_ALIAS.values() if set(p.adducts) == want})
    return names[0] if len(names) == 1 else None


def _reagent_name(reagent_profile, adducts) -> str | None:
    """The registered name of the run's reagent profile: the caller's (a
    ReagentProfile or any of its aliases), else the profile whose analyte
    channels are exactly `adducts`; None when neither names one."""
    from peaky.chem import profiles as PR
    name = getattr(reagent_profile, "name", None) or reagent_profile or _profile_name_for(adducts)
    if not name:
        return None
    try:
        return PR.resolve(str(name)).name
    except (KeyError, ValueError):
        return str(name)


def _stage_tiers(st) -> None:
    """The tier stage: tiers.apply_tiers with the run's profile (its NOx-skeleton
    cap), and the cap's record taken HERE, before later stages rewrite rows
    (tiers.nox_skeleton_summary; stats['nox_skeleton_gate'])."""
    tiers.apply_tiers(st.led, cfg=st.cfg, profile=st.profile)
    st.summaries["nox_skeleton_gate"] = tiers.nox_skeleton_summary(st.led, st.profile)


def adduct_polarity(adducts) -> str | None:
    """The polarity a run's analyte ``adducts`` read: "positive" when any is a
    cation form (ends "+"), "negative" otherwise, None when none is known -- the
    rule assign.run sets ``polarity`` by."""
    ads = [str(a).rstrip() for a in (adducts or ()) if str(a).strip()]
    if not ads:
        return None
    return "positive" if any(a.endswith("+") for a in ads) else "negative"


def run_context_profile(profile, *, reagent_profile, adducts, instrument_class,
                        trace_sample) -> "contexts.ContextProfile":
    """The context profile a run judges its formulas on (`contexts.run_profile`):
    ``profile`` (a ContextProfile or a context name) with the run-level switches
    its reagent (`_reagent_name` of ``reagent_profile`` / ``adducts``), its
    polarity (`adduct_polarity` of ``adducts``: channels that match no registered
    profile still say which ions the run reads), its instrument class and the
    trace-first flag turn on. assign.run and a batch's own record (assign_batch:
    the level summary, batch_summary.json) both call this, so the two cannot
    derive different switches from the same inputs."""
    return contexts.run_profile(
        contexts.as_profile(profile), reagent=_reagent_name(reagent_profile, adducts),
        instrument_class=instrument_class, trace_sample=bool(trace_sample),
        polarity=adduct_polarity(adducts))


def _stage_evidence(st):
    """The evidence level of every committed M0 row on the scale of peaky
    0.10.0 (docs/EVIDENCE_LEVELS.md), the file levelled ALONE in "adapted"
    mode (evidence.apply_levels): every file-count minimum 1, no time series,
    no merged ledger, no partners; the step-1 window is the degeneracy stage's
    own calibration, the height gate this run's resolved gate. The instrument
    class comes from the run's width model: without one (or a TOF-class one)
    every row reads NA. Runs after every tier and demote stage, the reflist
    rescue and the final envelope sweep, before `timeseries`; it changes no
    tier. The claim each level supports is stamped beside it and tallied on
    the log line. A batch's merged ledger is levelled again on the POOLED
    files (assign_batch.run); the per-file ledgers keep this per-file level."""
    try:
        gate = float(st.cfg.height_cutoff) if st.cfg is not None else None
    except Exception:  # noqa: BLE001 -- an unresolved gate falls back to the noise edge
        gate = None
    reagent = getattr(st, "reagent_profile", None) or _profile_name_for(getattr(st, "adducts", None))
    ri = evidence.file_run_inputs(
        sample_id=getattr(st, "sample_id", "") or "file", reagent=reagent,
        context=getattr(getattr(st, "profile", None), "label", None) or "ambient-air",
        context_flags=(contexts.profile_flags(st.profile)
                       if isinstance(getattr(st, "profile", None), contexts.ContextProfile) else None),
        resolution=getattr(st, "resolving_power", None),
        reflists_active=reflists.active_versions(getattr(st, "reflists_active", None)),
        height_gate_cps=gate, noise_edge_cps=getattr(st.cfg, "noise_edge_cps", None) if st.cfg is not None else None,
        degeneracy_cal=getattr(st, "degeneracy_cal", "absent"),
        activation=getattr(st, "reflists_context", None),
        reagent_halogen=getattr(st, "reagent_halogen", evidence.DETECT_HALOGEN))
    st.level_inputs = ri
    # the file's pair facts, kept for the isotope guard below (isoguard: it reads them, never recomputes)
    st.level_pairs = []
    s = evidence.apply_levels(st.led, cfg=st.cfg, run_inputs=ri, pairs_out=st.level_pairs)
    claims = s.get("claims") or {}
    inst = s.get("instrument") or {}
    st.log(f"[run] evidence levels {s['levels']} on {s['n_levelled']} M0 rows "
           f"({s['n_pairs']} neutral/adduct pairs; levelled alone, instrument class "
           f"{inst.get('class') or 'unknown'}); "
           "claims " + " | ".join(f"{k} {claims.get(k, 0)}" for k in evidence.CLAIM_KEYS))
    return s


def _stage_isotope_guard(st):
    """The per-file isotope-contradiction guard (isoguard.guard_ledger) on the
    facts the `evidence` stage computed for this file (`st.level_pairs`); a file
    the stage could not level has no facts and nothing is demoted. The mode is the run's
    (PassConfig.isotope_guard: 'note' by default, nothing moves a tier)."""
    pairs = (getattr(st, "level_pairs", None) or [None])[-1]
    s = isoguard.guard_ledger(st.led, pairs, mode=isoguard.mode_of(getattr(st, "cfg", None)), log=st.log)
    s["rows"] = s["rows"][:isoguard.ROWS_KEPT]
    s["held_rows"] = s["held_rows"][:isoguard.ROWS_KEPT]
    return s


def _stage_resolvability(st):
    """Nearest-neighbour separability of every M0 peak from the run's width
    model (assignment/resolvability.py): a tier input (a blended peak with no
    isotope / second-channel / series corroboration is capped at Candidate) and
    a fact of the merge vote's class. Skipped without a model, and
    when the ledger already carries the flag (the trace-first synthetic sample
    stamps its own at the trace build)."""
    return resolvability.stamp_resolvability(st.led, st.resolving_power, log=st.log)


def _width_model(resolving_power, client, sample_id, raw, log):
    """The peak-width model the `resolvability` stage reads (chem.resolution):
    None -> None; 'auto' -> measured from this sample's raw profile when a
    server is there, None offline; a number -> constant R; a Resolution as is.
    A measurement that cannot be made is a log line, never a failed run: the
    stage then skips and the level is computed without it."""
    if resolving_power is None:
        return None
    if isinstance(resolving_power, RES.Resolution):
        return resolving_power
    if isinstance(resolving_power, str):
        if resolving_power.strip().lower() == "none":
            return None
        if resolving_power.strip().lower() != "auto":
            return RES.Resolution.from_r(float(resolving_power))
        if client is None:
            log("[resolvability] no server to measure the peak width from (offline sample); "
                "pass resolving_power=<R> to declare one")
            return None
        from peaky.batch import tracefirst as TFT   # lazy: the batch package imports this module
        return TFT.measure_resolution(client, sample_id, peaks=raw, log=log)
    return RES.Resolution.coerce(resolving_power)


def instrument_class_of(instrument_type, width_model) -> str | None:
    """'orbitrap' / 'tof' / None: the instrument class a single-sample run gates
    its class-specific stages on (a batch hands its own, `cfg.instrument_class`).
    The scoring snapshot's type when it names one; else a MEASURED or server width
    model -- 'tof' when its dispersion says TOF, 'orbitrap' when it is m^1.5-like
    and resolves >= 50 000 at m/z 200. A declared scalar R is a guess, not
    evidence of the class: None, and the gated stages stay off."""
    kind = str(instrument_type or "").strip().lower()
    if kind in ("orbi", "orbitrap"):
        return "orbitrap"
    if kind in ("tof", "api"):
        return "tof"
    if width_model is None or getattr(width_model, "source", "declared") == "declared":
        return None
    if width_model.is_tof:
        return "tof"
    try:
        r200 = float(width_model.r_at(200.0))
    except Exception:  # noqa: BLE001
        return None
    return "orbitrap" if math.isfinite(r200) and r200 >= 50_000.0 else None


# The assignment pipeline AS DATA -- read top to bottom to see exactly what runs,
# in what order, under what condition. `safe` wraps a stage so a failure can't lose
# prior work; `store` keeps its summary. Authoritative stage table: ARCHITECTURE.md §4.
_STAGES = [
    _Stage("pass0", lambda st: passes.run_pass0_known(
        st.client, st.sample_id, st.led, st.profile, st.cfg, st.adducts, log=st.log),
        when=lambda st: reflists.list_roles_of(st.cfg).registry_commit),
    # Source-solvent CLUSTER ladders ([S_n+H]+ / [S_n-H]+ and their -H2O
    # condensation rung). Pass-0 style and in pass 0's slot -- offline (the ion
    # masses are exact and the evidence is the ladder, so no scorer is asked),
    # BEFORE pass 1 and locked, so the grid never re-reads a cluster mass as a
    # covalent molecule. Self-gating: a no-op unless the context declares source
    # solvents AND this spectrum shows their monomer ions.
    _Stage("solvent_clusters", lambda st: solvent_clusters.assign_solvent_clusters(
        st.led, st.profile, st.cfg, log=st.log),
           when=lambda st: bool(solvent_clusters.solvents_for(st.profile))),
    _Stage("pass1", lambda st: passes.run_pass1(
        st.client, st.sample_id, st.led, st.profile, st.pre, st.cfg, st.adducts, log=st.log)),
    # self-calibrate the mass gate on the pass-1 backbone, then re-grade pass-1's
    # pre-calibration confidence labels against the fitted center.
    _Stage("calibrate", lambda st: passes.calibrate(st.led, st.cfg, log=st.log),
           safe=False, store=False),
    _Stage("relabel", lambda st: passes.relabel_confidence(st.led, st.cfg, log=st.log),
           safe=False, store=False),
    _Stage("pass2", lambda st: passes.run_pass2(
        st.client, st.sample_id, st.led, st.profile, st.cfg, st.adducts, log=st.log),
           when=lambda st: st.do_pass2),
    _Stage("pass3", _stage_pass3_curated, when=lambda st: st.do_pass3),
    # the TOF M+1 model, from the committed M0s before any clamp or attach cap touches them (tof_m1.py)
    _Stage("tof_m1", _stage_tof_m1, safe=False, store=False,
           when=lambda st: st.cfg.instrument_class == "tof" and st.cfg.tof_m1_model is None),
    # claim each committed peak's full M+2/M+4 envelope BEFORE pass 4, then free the
    # bright low-carbon CHON mass-fits whose 13C contradicts the carbon count.
    _Stage("iso_env_pre4",
           lambda st: passes.complete_isotope_envelopes(st.led, st.cfg, log=st.log),
           when=lambda st: st.do_pass4),
    _Stage("carbon_clamp_pre4",
           lambda st: {"demoted": passes.demote_carbon_inconsistent(st.led, st.cfg, log=st.log)},
           when=lambda st: st.do_pass4),
    _Stage("pass4", lambda st: residual.explain_residual(
        st.client, st.sample_id, st.led, st.profile, st.pre, st.cfg, st.adducts,
        reagent=st.reagent, log=st.log), when=lambda st: st.do_pass4),
    _Stage("pass5", lambda st: passes.run_pass5_completion(
        st.client, st.sample_id, st.led, st.profile, st.cfg, st.adducts, log=st.log),
           when=lambda st: st.do_pass5),
    # Pass 7: certified-neutral discovery over the residual -- multi-channel /
    # cluster-ladder convergence licenses off-grid (P/S/Cl) formula space that
    # the per-peak grid forbids. The pass-5 INVERSE: from unknown peak groups
    # to a licensed neutral, not from known neutrals to their partners. Before
    # the audits so the calibrated mass gate judges its commits like any other.
    _Stage("pass_certified", lambda st: passes.run_pass_certified(
        st.client, st.sample_id, st.led, st.profile, st.cfg, st.adducts,
        reagent=st.reagent, ts_peaks=st.ts_peaks, resolving_power=st.resolving_power, log=st.log),
           when=lambda st: st.do_pass_certified),
    # Pass 3, LATE half: families opened by detected GKA series structure claim
    # only what passes 4/5/7 left behind. Ordering matters -- run before pass 3
    # these out-competed the better-evidenced passes for the same unexplained
    # peaks (2.0 % of their commits reached `Assigned` against a 41 % baseline).
    _Stage("pass3_series", _stage_pass3_series,
           when=lambda st: st.do_pass3 and st.series_carry is not None),
    # post-run audits: apply the calibrated mass gate to pre-calibration commits.
    _Stage("tof_m1_late", _stage_tof_m1, safe=False, store=False,
           when=lambda st: st.cfg.instrument_class == "tof" and st.cfg.tof_m1_model is None),
    _Stage("audit_iso", lambda st: passes.audit_isotopes(st.led, st.cfg, log=st.log), safe=False),
    _Stage("audit", lambda st: passes.audit_mass_gate(st.led, st.cfg, log=st.log), safe=False),
    _Stage("iso_env_post",
           lambda st: passes.complete_isotope_envelopes(st.led, st.cfg, log=st.log)),
    _Stage("composite", _stage_composite, safe=False, store=False),
    _Stage("reagent_post", _stage_reagent_post,
           when=lambda st: bool(st.reagent), safe=False, store=False),
    # Pass 6: anchored ladder gap-fill -- AFTER the audits so their gates don't clear
    # its pattern-evidenced completions. Then a 3rd envelope sweep for the di-bromide
    # SOA cores that commit only in pass 6.
    _Stage("pass6_ladder", lambda st: ladders.run_ladder_gapfill(
        st.client, st.sample_id, st.led, st.profile, st.cfg, st.adducts, log=st.log),
           when=lambda st: st.do_pass5),
    _Stage("iso_env_post6",
           lambda st: passes.complete_isotope_envelopes(st.led, st.cfg, log=st.log)),
    _Stage("cleanup", lambda st: cleanup.run_cleanup(
        st.client, st.sample_id, st.led, st.profile, st.cfg, log=st.log)),
    _Stage("siloxane", lambda st: siloxane.assign_siloxane_ladder(
        st.client, st.sample_id, st.led, st.profile, st.cfg, adducts=st.adducts, log=st.log)),
    # labelled-reagent covalent heavy-isotope rescue (e.g. 15N-organonitrate
    # products) -- runs BEFORE degeneracy/tiers so the filled/re-read peaks are
    # tiered normally. No-op unless the profile declares a label_isotope.
    _Stage("labeled_15n", lambda st: labeled.rescue_labeled(
        st.client, st.sample_id, st.led, st.profile, st.cfg, adducts=st.adducts,
        label_isotope=st.label_isotope, label_max=st.label_max, log=st.log),
        when=lambda st: bool(st.label_isotope)),
    # re-arbitrate off-calibration, uncorroborated aromatic-monster winners against
    # their stored on-cal plausible alternatives -- applies the tier engine's
    # calibration-sigma + corroboration gate AT WINNER-SELECTION (before degeneracy /
    # tiers see the committed formula), so a degenerate competitor the local scorer
    # over-ranked can't keep the M0 slot it will only ever be tier-demoted out of.
    _Stage("rearbitrate", lambda st: passes.rearbitrate_offcal_degenerate(
        st.led, st.cfg, log=st.log, profile=st.profile)),
    # the element-evidence gate: every proposer has run (passes 3/4/5/7, the late
    # series families, pass 6, cleanup, siloxane, the labelled rescue,
    # re-arbitration), so this is the last word on a widened search's heteroatom
    # before degeneracy and tiers read the commit -- a contradicted one is
    # CLEARED, its isotope children released (plausibility.gate_element_evidence).
    # Not `safe`: `safe` keeps a run going past a stage that calls the server
    # (a 500 must not lose prior passes); this one reads only the ledger, so a
    # failure is a bug -- and skipping it would let every widened search's
    # heteroatom through unchecked while the run looked normal (as `tiers` and
    # `plausibility`, it fails the file instead).
    _Stage("element_evidence", _stage_element_evidence, safe=False),
    # the acid-cluster side channel's case (b): in a file whose gate opened (pass 3,
    # acid_clusters.gate) on a TOF-class run, a committed same-ion organonitrate
    # reading at an anchor's +HNO3 partner is relabelled to the cluster reading pass
    # 3 commits -- after every proposer, so the reading never depends on which pass
    # reached the ion; before degeneracy / tiers, which read the relabelled row
    _Stage("acid_clusters", _stage_acid_clusters, safe=False,
           when=lambda st: bool(((st.acid_clusters or {}).get("record") or {}).get("acted"))),
    # separability of each M0 peak from its nearest picked neighbour -- MUST precede
    # tiers (a blended, uncorroborated peak is capped) and the merge vote's class (reads it).
    _Stage("resolvability", _stage_resolvability,
           when=lambda st: st.resolving_power is not None and not resolvability.already_stamped(st.led),
           safe=False),
    # honest mass-degeneracy measurement -- MUST precede tiers (the tier engine reads it).
    _Stage("degeneracy", _stage_degeneracy),
    # report tier, then the post-tier de-risking demotes (each gets the last word).
    _Stage("tiers", _stage_tiers, safe=False, store=False),
    _Stage("demote_fluorine",
           lambda st: cleanup.demote_unconfirmed_fluorine(st.led, cfg=st.cfg, log=st.log),
           safe=False, store=False),
    _Stage("demote_carbon",
           lambda st: cleanup.demote_implausible_carbon(st.led, log=st.log),
           safe=False, store=False),
    # relabel hydrocarbon FG-cluster anions (C6H6 [M+CO3]-) as radical anions M-.
    # of the closed-shell oxygenated neutral BEFORE the hydrocarbon demote, so a
    # real M-. (corroborated by [M-H]-/[M+Br]-) is shown as its true neutral.
    _Stage("relabel_radicals",
           lambda st: cleanup.relabel_radical_anions(st.led, log=st.log),
           safe=False, store=False),
    # positive-mode arbitration: a pure hydrocarbon via an N-carrying reagent
    # cluster ([M+NH4]+ / uronium) is re-read as [M+H]+ of an N-heterocycle.
    # Skipped on a batch (reagent_n_relabel=False): the rule's skip key -- does
    # the hydrocarbon show its own [M+H]+ -- is a presence test that flips with
    # each file's S/N, so per file it split one ion into two readings across the
    # batch; assign_batch.run applies the same rule ONCE to the merged ledger.
    _Stage("relabel_reagent_n",
           lambda st: cleanup.relabel_reagent_n_adducts(st.led, log=st.log),
           when=lambda st: bool(st.reagent_n_relabel),
           safe=False, store=False),
    # ¹⁵N-ammonium in-source DECLUSTERING cascade: [M+^NH4]+ -> [M+H]+ ->
    # [M+H-H2O]+, and [M+^NH4]+ -> [M+^NH4-H2O]+ (both product routes seen in
    # MS2 of the 2026-09-10 exploratory file). The dehydration ions are ion-
    # identical to the alkene/enone X-H2O on [M+H]+ / [M+^NH4]+; re-read them
    # onto the hydrate X when X is corroborated on its own labelled channel.
    _Stage("nh4_dehydration",
           lambda st: cleanup.relabel_ammonium_dehydration(st.led, log=st.log),
           when=lambda st: any("^NH4" in str(a) for a in st.adducts),
           safe=False, store=False),
    # EasyIC⁺ fragmentation ambiguity: relabel corroborated alcohol-dehydration
    # ions ([CnH2n+H]+ -> [CnH2n+2O+H-H2O]+) and stamp the MS1-irreducible
    # carbonyl-vs-alcohol / fragment-vs-intact / cluster-vs-covalent dual
    # readings into commentary. The cluster note is the complement of the
    # `solvent_clusters` stage above: that stage COMMITS a cluster reading when
    # the whole ladder is behind it, this one records the reading beside the
    # covalent one on the rows it could not take.
    # With a batch TS, the dehydration pair (ion and its +O hydride partner)
    # can ALSO be corroborated by time-correlation -- one spectrum cannot tell
    # butene+MEK from dehydrated butanol, but the batch can.
    _Stage("easyic_ambiguity",
           lambda st: cleanup.annotate_easyic_ambiguity(
               st.led, ts_peaks=st.ts_peaks, profile=st.profile, log=st.log),
           when=lambda st: getattr(st.profile, "label", "") == "easyic",
           safe=False, store=False),
    # ¹⁵N-nitrate isobar arbitration: a covalent organonitrate [Y−H]- whose cluster
    # parent X = Y−HNO₃ is independently detected is really the chamber-¹⁴NO₃ cluster
    # [X+NO₃]- (exact isobar; ¹⁴NO₃ is off the labelled scoring grid). Tier preserved.
    # No-op unless the run is the labelled-nitrate profile (label_isotope '^N').
    _Stage("relabel_nitrate_clusters",
           lambda st: cleanup.relabel_nitrate_clusters(st.led, log=st.log, profile=st.profile),
           when=lambda st: st.label_isotope == "^N", safe=False, store=False),
    _Stage("demote_ionization",
           lambda st: cleanup.demote_implausible_ionization(st.led, log=st.log),
           safe=False, store=False),
    _Stage("demote_speculative",
           lambda st: cleanup.demote_speculative_residual(st.led, st.cfg, log=st.log),
           safe=False, store=False),
    _Stage("plausibility", _stage_plausibility, safe=False),
    # rescue-verify the still-unexplained residual against active reference peaklists.
    _Stage("reflist_rescue", lambda st: reflists.rescue_unexplained_by_reflist(
        st.client, st.sample_id, st.led, st.profile, st.cfg, _acting(st),
        st.adducts, log=st.log), when=lambda st: bool(_acting(st)) and reflists.list_roles_of(st.cfg).rescue),
    # ION-ONLY rows: the +1.0078 Da electron-attachment line beside each committed
    # [M-H]- acid, committed as a Candidate "[M]-." whose composition is pinned
    # (exact mass, own 13C) while the ionization process and the neutral stay
    # open. Post-tier (it sets its own tier, like reflist_rescue), BEFORE the
    # final envelope sweep (which then claims the new row's own 13C), `evidence`
    # (which reads its channel as the ion only and never lets it corroborate
    # its parent) and `timeseries` (which stamps it). Only where the profile
    # opened the channel (cfg.ion_only_channels); not `safe`: a bucket that
    # cannot be filled is a bug, not a lost stage.
    _Stage("ion_only", lambda st: cleanup.commit_ion_only_electron_attachment(
        st.led, st.cfg, log=st.log),
           when=lambda st: bool(getattr(st.cfg, "ion_only_channels", None)), safe=False),
    # final envelope sweep: an M0 committed AFTER the three earlier sweeps (a pass-8
    # reflist rescue, or a parent whose earlier assignment was cleared and re-won,
    # orphaning its children) still owes its satellites -- without this its bright
    # 13C line sits in the residual (the NBBS urea-adduct M+1 was the single
    # brightest "unexplained" peak of a positive urea-CIMS ambient batch run).
    _Stage("iso_env_final",
           lambda st: passes.complete_isotope_envelopes(st.led, st.cfg, log=st.log)),
    # the ION's own M+2 line on a TOF (tiers.apply_tof_m2): an Assigned M0 whose
    # ion's Br / Cl line the file could show and does not is Candidate. The last
    # tier word: after the reference-list rescue (which stamps Assigned after the
    # tier pass) and after the speculative-residual demote (which sets the vote's
    # flags on Assigned rows only) -- demote-only, no flag. Off a TOF it is a no-op.
    _Stage("tof_m2", lambda st: tiers.apply_tof_m2(
        st.led, cfg=st.cfg, resolving_power=st.resolving_power, scoring=st.scoring, log=st.log),
           safe=False),
    # evidence levels -- not `safe`: a level that cannot be computed is a bug,
    # not a lost stage. The stage order above is the design (spec §6.1).
    _Stage("evidence", _stage_evidence, safe=False),
    # the isotope-contradiction guard (isoguard.py): an Assigned row whose own lines'
    # isotope facts -- the ones the `evidence` stage just computed (the 13C carbon count,
    # an absent own 34S / 37Cl line, a 34S / 37Cl line the reading cannot explain) --
    # contradict it is Candidate with the note. The last per-file tier word: after the
    # facts exist, before `timeseries`, the batch's vote and its sideband hold
    _Stage("isotope_guard", _stage_isotope_guard),
    _Stage("timeseries", _stage_timeseries,
           when=lambda st: st.ts_peaks is not None and len(st.ts_peaks)),
]


#: C42: the scoring trend is the calibration's own when the two would put a line
#: within this many ppm of each other anywhere either was fitted (masscal.trend_shift)
TREND_AGREE_PPM = 0.05
#: ... and the file is re-run at most this many times to get there
MAX_TREND_RERUNS = 2


def _trend_step(scoring_trend, fitted, *, local: bool, reruns: int) -> str:
    """What a run does after a calibrate stage (C42), given the trend the file
    is scored at (`scoring_trend`, None = the constant offset) and the trend
    this pass's calibration accepted (`fitted`, None = rejected):

    'rerun'     -- score at `fitted` and re-run from pass 0: no scoring trend
                   yet, or the fit moved more than TREND_AGREE_PPM since the
                   last one (the first fit misses the low masses the constant
                   offset left unexplained), while re-runs remain;
    'keep_gates'-- the file is scored at a trend this calibration rejects: the
                   gates take the scoring trend, so one centre judges the file;
    'network'   -- a trend was accepted but the network scorer judges one
                   constant offset: nothing to re-run (the gates use the fit);
    'done'      -- nothing to change."""
    if fitted is None:
        return "keep_gates" if scoring_trend is not None else "done"
    if not local:
        return "network"
    if reruns >= MAX_TREND_RERUNS:
        return "done"
    if scoring_trend is None or masscal.trend_shift(scoring_trend, fitted) > TREND_AGREE_PPM:
        return "rerun"
    return "done"


def _iso_mode(cfg, raw, local: bool) -> str:
    """The run's isotope-line scoring (PassConfig.iso_response): "auto" / "area" on an Orbitrap-class run
    scored locally whose peaks carry areas (>= 90 % finite, positive), else "off"."""
    mode = str(getattr(cfg, "iso_response", "off") or "off").lower()
    if mode not in ("auto", "area") or not local or getattr(cfg, "trace_sample", False):
        return "off"
    if getattr(cfg, "instrument_class", None) != "orbitrap":
        return "off"
    a = pd.to_numeric(raw["area"], errors="coerce") if raw is not None and "area" in raw else None
    if a is None or not len(a) or float(((a > 0) & a.notna()).mean()) < 0.9:
        return "off"
    return mode


def _committed_ions(led) -> list:
    """(mz, ion_formula) of every committed M0 row; iso_response.fit keeps the CHO / CHON ones of >= 4 carbons."""
    m = led[(led["role"] == ledger.ROLE_M0) & led["ion_formula"].notna()]
    return list(zip(pd.to_numeric(m["mz"], errors="coerce"), m["ion_formula"]))


def _series_without_attrs(ts):
    """The batch series as the run reads it: a shallow copy without its attrs (a loader's
    run record, megabytes on a large batch, which pandas deep-copies into every frame
    derived from it; nothing here reads it), or `ts` itself when it carries none. The
    caller's frame keeps them: the replay wrapper has digested them by then, and a batch
    hands every file the same frame."""
    if ts is None or not getattr(ts, "attrs", None):
        return ts
    out = ts.copy(deep=False)
    out.attrs = {}
    return out


@_replay.recorded_result("assign.run")
def run(sample_id: str, context: str = "ambient-air", *,
        cfg: passes.PassConfig | None = None, use_cache: bool = True,
        do_pass2: bool = True, do_pass3: bool = True, do_pass4: bool = True,
        do_pass5: bool = True, do_pass_certified: bool = True,
        ts_peaks=None, adducts=None, reflists_active=None,
        label_isotope=None, label_max=2, label_purity=None, occurrence=None,
        reagent_n_relabel: bool = True, peaks=None, corroborate=None,
        resolving_power=None, log=print, checkpoint_dir=None, scoring=None,
        reagent_profile=None, reflists_context=None, keep_pool_inputs: bool = False,
        target_windows=None) -> dict:
    """Assign one sample. `peaks` (a DataFrame in the shape fetch_peaks returns:
    peak_id, mz, height, area ...) makes the run OFFLINE: the table is served
    as `sample_id` from memory, no server is contacted, the local scorer does
    the mass and isotope maths, and only the given `adducts` are open. The
    trace-first batch path and the tests use it. `corroborate` (a set of neutral
    formulas) is accepted for the caller's record and read by nothing here: the
    per-file evidence level takes no other-source partners, and a batch's merge
    vote reads its cross set in the parent (`evidence.vote_cross_neutrals`).
    `reagent_profile` names the reagent profile (chem.profiles) whose adducts span
    the evidence level's enumeration space (None: the profile whose analyte
    channels are exactly the run's adducts); `reflists_context` is how the
    caller's reference lists were activated (`levels.lists.activation_record`),
    printed as the evidence level's context source.
    `resolving_power` is the peak-width model of the `resolvability` stage (and
    the evidence level's instrument class: without one every row reads NA): None =
    no stage (its columns stay NA), 'auto' = measure it from this sample's raw
    profile when a server is there (an offline run cannot), a number = a constant
    R, or a `chem.resolution.Resolution`; a batch measures ONE model and hands it
    to every file. `scoring` (offline runs only) is what the offline sample is
    judged at -- a measured sample's `pattern_scoring` snapshot, a
    `PatternScoring` or an instrument class (`io_mascope.register_offline_sample`);
    None leaves an offline sample at the forgiving class fallback.
    `keep_pool_inputs` (a batch's per-file runs): the result also carries
    `pool_inputs` -- for a file its own core could not calibrate, what a
    batch-pooled tier calibration re-applies (calpool.PoolInputs, with a copy of
    the ledger as the degeneracy stage found it), else None. Off, the result has
    no such key and no copy is taken.
    `target_windows` makes the run TARGETED (assignment/targeted.py): the
    target units' m/z spans ((n, 2) [lo, hi], a DataFrame with mz_lo / mz_hi, or
    m/z values). The run widens them into its SEARCH WINDOWS (each span +- the
    isotope envelope, the partners under the run's own channels) and, after the
    calibration, proposes formulas only for peaks inside them; pass 0, pass 1 and
    every scoring, isotope, competitor, cleanup, tier and level stage still read
    the whole file. The returned ledger keeps every peak: rows outside the
    searched set are role 'unsearched' with no reading; every row carries
    `targeted` and `in_target`; stats['targeted'] records the windows and the
    wall time. None (default): a full run, byte for byte as before."""
    ts_peaks = _series_without_attrs(ts_peaks)
    import time as _time
    _t_run = _time.time()
    cfg = cfg or passes.PassConfig()
    # the reagent bottle's isotopic purity (ReagentProfile.purity), published for
    # the two consumers that model a '^X' ion's unlabelled impurity line: the
    # local scorer's predict_isotopes call and this package's own envelope
    # predictor (isotopes.isotope_pattern). None restores the default.
    purity = isotopes.set_label_purity(label_purity)
    # reference-list selection prior: a candidate neutral on an active reference
    # peaklist wins a near-tie over a mass coincidence (arbitrate reads this set).
    # The manifest records which list versions built it (`reflists_active`).
    reflist_versions = reflists.active_versions(reflists_active)
    # the lists' assignment-time roles are one switch (cfg.list_roles: the library default
    # is 'on', the CLI / MCP default --list-roles off);
    # a list whose universe source has assign = never (the big inventories, CPDat, MCM, Kang) never acts
    list_roles = reflists.list_roles_of(cfg)
    cfg.list_roles = list_roles     # pinned on the run's cfg (design 6.1): every reader sees one switch
    reflists_acting, acting_rec = reflists.acting(reflists_active, _universe_roles(), list_roles.honour_never)
    if reflists_acting:
        cfg.reflist_formulas = reflists.prior_formulas(reflists_acting)
    profile = contexts.get_context(context)
    if scoring is not None and peaks is None:
        raise ValueError("scoring= is what an OFFLINE sample (peaks=) is judged at; a server sample is "
                         "judged at its own record and matches")
    if peaks is not None:
        if not io_mascope._local_scoring_enabled():
            raise RuntimeError("an offline sample (peaks=) needs the local scorer; "
                               "unset PEAKY_LOCAL_SCORING")
        io_mascope.register_offline_sample(sample_id, peaks, scoring=scoring)
        client = None
    else:
        client = io_mascope.connect()

    raw = io_mascope.fetch_peaks(client, sample_id, use_cache=use_cache)
    led = ledger.new_ledger(raw)
    width_model = _width_model(resolving_power, client, sample_id, raw, log)
    # every stage's commit contract reads the run's width model off the cfg
    # (satellites.LineGate: the blend guard's reach is one FWHM of THIS file)
    cfg.width_model = width_model
    # The sample's noise edge (p1 of its picked heights) anchors every height
    # gate in the passes (cfg.height_cutoff = x_edge * edge): absolute cps
    # thresholds do not transfer between instruments/modes (see passes.config).
    cfg.noise_edge_cps = passes.noise_edge(led["height"]) if "height" in led.columns else None
    if cfg.noise_edge_cps is None and cfg.height_cutoff_cps is None:
        # fail closed here, with the sample named, rather than deep inside the
        # first height-gated pass (PassConfig.height_cutoff raises when unresolved)
        raise RuntimeError(
            f"sample {sample_id!r} has no finite peak heights, so its noise edge cannot "
            "be measured and the height gate cannot be resolved -- pass "
            "PassConfig(height_cutoff_cps=...) to gate on an absolute value")
    log(f"[run] noise edge {cfg.noise_edge_cps if cfg.noise_edge_cps is None else round(cfg.noise_edge_cps, 3)} cps "
        f"-> height_cutoff {cfg.height_cutoff:.3g} cps "
        + ("(absolute override)" if cfg.height_cutoff_cps is not None
           else f"({cfg.height_cutoff_x_edge_resolved:g}x edge)"))
    # Admission gate: height OR brightness OR persistence (admission.admit_labels, the rule the
    # batch selection reads too). `brightness_sn` = the S/N the line scorer judges each row at, by
    # the selection's policy (sampling.ledger_brightness: the file's own S/N verdict, the batch's
    # banded verdict where the file cannot judge its column; a time slice carries the selection's).
    # `occurrence` is the batch's per-peak occurrence table (assign_batch computes it from the
    # batch time series); without it the persistence path is off (single-sample runs).
    _bv = io_mascope.batch_snr_verdict(sample_id)
    if _bv is None and isinstance(scoring, dict):
        _bv = io_mascope._inherited_batch_verdict(scoring)      # a stand-in judged as its measured sample
    led[admission.BRIGHTNESS_COL] = _sampling.ledger_brightness(led, batch_verdict=_bv)[0]
    adm = admission.stamp_admission(led, cfg, occurrence)
    _thr = adm.get("occurrence_threshold")
    log(f"[run] admission: {adm['height']} peaks by height, {adm['brightness']} by brightness only "
        f"(S/N >= {adm['bright_sn'] if adm['bright_sn'] is not None else 'off'}), {adm['occurrence']} by "
        f"persistence only ("
        + (f"bin occurrence >= {_thr:.2f} [{adm.get('occurrence_min')}] of "
           f"{occurrence.attrs.get('n_samples', '?')} spectra" if _thr is not None
           else ("persistence path off" if occurrence is not None else "no batch table"))
        + f"), {adm['rejected']} not eligible")
    # Adducts are normally detected from the sample's own server matches (the
    # SKILL design rule for mixed-reagent datasets). But a batch with a KNOWN
    # reagent can pass `adducts=` to force the analyte channels: per-sample match
    # detection is unreliable when a sample has few/no server matches (a positive
    # sample with no urea-channel match then falls back to [M-H]- and the whole
    # spectrum is mis-assigned in the wrong polarity). The explicit list wins.
    adducts_given = bool(adducts)
    adducts = list(adducts) if adducts_given else io_mascope.detect_adducts(raw)
    if not adducts_given and not [a for a in io_mascope.recognised_adducts(raw)
                                  if a not in io_mascope.PROFILE_ONLY_ADDUCTS]:
        # no channels given and none of the sample's own matches names one: the
        # [M-H]- detect_adducts returned is a DEFAULT, not a reading -- say so (the
        # CLI and MCP entry points stop before this; a library caller passes adducts=)
        log("[reagent] WARNING: no adducts given and no server match names a known "
            "channel; assuming [M-H]- (negative). Pass adducts= (or --reagent) for a "
            "positive or sparse-match sample.")
    analyte_adducts = list(adducts)     # before the side channels join (the profile match)
    # Polarity is read from the (detected or forced) adducts (cation forms end "+").
    polarity = adduct_polarity(adducts) or "negative"
    # SIDE CHANNELS: the adducts the reagent profile DECLARES beside its analyte
    # channels (ReagentProfile.side_channels: the uronium profile's [M+NH4]+), or
    # the caller's explicit set (`--side-channels`, PassConfig.side_channels),
    # scored only if the server has the mechanism registered (auto-selection
    # covers only the sample's own channels, so the ids must be passed
    # explicitly). Nothing is opened by polarity: a channel offered to every peak
    # doubles the alias space, and the polarity-wide set this replaced (carbonate
    # and di-bromide on every negative run, sodium and ammonium on every positive
    # one) read, on the measured batches, ions the run already held under another
    # reading or ions with no support of their own. Opt-in examples: [M+CO3]- on
    # a source with real CO3- chemistry (carbonyl.CO3- air ions), [M+Br2]- for
    # di-bromide clusters of analytes on a bromide source. NB: [M+Br3]- is a poor
    # choice -- as a blanket channel it lost 40 base M0s (incl. TFA) for 0 gains
    # (Br3- is the dominant reagent ion).
    # LABELLED-AMMONIUM run: the 14N [M+NH4]+ adduct is the reagent's ~2 % 14N
    # impurity satellite (-0.99703 Da, modelled by the scorer's ^N purity), not
    # an analyte channel -- enumerating it would only re-claim those satellites
    # as bogus M0s (see profiles.NH4_15N). ... and NO alkali channel either:
    # [X+Na]+ sits 0.2 mDa from [(X-O2+C2H4)+^NH4]+ (Na - ^NH4 = 3.9584 Da;
    # C2H4 - O2 = 3.9585 Da), so every ^NH4 adduct of an O>=2 neutral has a
    # Na-adduct hydrocarbon twin that the complexity prior then prefers. Both
    # stay closed on a labelled-ammonium run even when asked for.
    labelled_nh4 = any("^NH4" in str(a) for a in adducts)
    sign = "+" if polarity == "positive" else "-"
    requested = [str(a) for a in (getattr(cfg, "side_channels", None) or ())]
    side_refused = {}
    # ACID-CLUSTER side channels (chemistry.ACID_CLUSTER_CHANNELS: the nitrate
    # reagent's [M+HNO3+NO3]-) are decomposition aliases with no server
    # mechanism: their ion is scored on the base channel. They skip the
    # mechanism check, never enter `mechanism_ids` (nor the adducts every pass
    # scores), and go to pass 3 (cfg.acid_cluster_channels), which opens them
    # per file on the file's own evidence (assignment/acid_clusters.py).
    acid_channels = []
    for a in requested:
        if a in C.ACID_CLUSTER_CHANNELS and a not in adducts:
            base = C.ACID_CLUSTER_CHANNELS[a][1]
            if base not in adducts:
                side_refused[a] = f"base channel {base} not a run channel"
            elif not a.rstrip(".").endswith(sign):
                side_refused[a] = f"not a {polarity} channel"
            else:
                acid_channels.append(a)
    cfg.acid_cluster_channels = tuple(acid_channels)
    for a in requested:
        if a in adducts or a in acid_channels or a in side_refused:
            continue                                  # an analyte channel, or settled above
        if a not in io_mascope.ADDUCT_TO_MECH:
            side_refused[a] = "no server mechanism"
        elif a in io_mascope.PROFILE_ONLY_ADDUCTS:
            # [M]-. is an analyte channel only where a profile lists it (the
            # negative fluoranthene source); elsewhere it is the ion-only line
            side_refused[a] = "opens only as a profile's analyte channel"
        elif not a.rstrip(".").endswith(sign):
            side_refused[a] = f"not a {polarity} channel"
        elif labelled_nh4 and a in ("[M+NH4]+", "[M+Na]+"):
            side_refused[a] = "labelled-ammonium run"
    side = [a for a in requested if a not in adducts and a not in side_refused and a not in acid_channels]
    # CARRIED-OVER channels (the batch's tofaxis.carryover: another reagent's clusters in its own spectra):
    # scored in pass 0 only, for the readings the batch located -- resolved apart from
    # `mechanism_ids`, so no organic pass ever reads them
    carried = [str(a) for a in (getattr(cfg, "carried_channels", ()) or ())
               if str(a) not in adducts and str(a) not in side and str(a) in io_mascope.ADDUCT_TO_MECH
               and str(a) not in io_mascope.PROFILE_ONLY_ADDUCTS
               and str(a).rstrip(".").endswith(sign)]
    if peaks is not None:
        # an offline sample resolves only the channels it registers: its own and
        # the side channels this run opens -- so an offline run (and a decoy arm,
        # which stamps the side channels its run recorded) opens what the run did
        io_mascope.register_offline_sample(
            sample_id, peaks,
            [io_mascope.ADDUCT_TO_MECH[a] for a in adducts + side + carried if a in io_mascope.ADDUCT_TO_MECH],
            scoring=scoring)
    extra_channels = [a for a in side
                      if io_mascope.resolve_mechanism_ids(
                          client, [io_mascope.ADDUCT_TO_MECH[a]])]
    if requested or side_refused:
        _unres = [a for a in side if a not in extra_channels]
        log(f"[run] side channels: opened {extra_channels or 'none'}"
            + (f"; not resolved by the server {_unres}" if _unres else "")
            + (f"; acid cluster(s) {acid_channels} to pass 3 (opened per file on evidence)"
               if acid_channels else "")
            + "".join(f"; {a} skipped ({why})" for a, why in side_refused.items()))
    mech_names = [io_mascope.ADDUCT_TO_MECH[a]
                  for a in adducts + extra_channels
                  if a in io_mascope.ADDUCT_TO_MECH]
    mech_map = io_mascope.resolve_mechanism_ids(client, mech_names)
    # ABSTRACTION channels ([M-H]+, [M-CH3]+) have no deployment mechanism id, so
    # ADDUCT_TO_MECH cannot carry them and the loop above drops them. They ride
    # along as tagged tokens instead -- see io_mascope.LOCAL_MECH_PREFIX for why
    # this goes in mechanism_ids rather than a parallel argument.
    cfg.mechanism_ids = (list(mech_map.values())
                         + io_mascope.local_mechanism_tokens(adducts)) or None
    carried_map = io_mascope.resolve_mechanism_ids(client, [io_mascope.ADDUCT_TO_MECH[a] for a in carried]) \
        if carried else {}
    cfg.carried_mechanism_ids = [v for v in carried_map.values() if v not in (cfg.mechanism_ids or [])] or None
    carried_opened = carried if cfg.carried_mechanism_ids else []
    if carried:
        log(f"[run] carried-over channels: {carried_opened or 'none resolved'} (pass 0 only: the "
            f"{len(getattr(cfg, 'carried_readings', ()) or ())} located reading(s))")
    # the reagent halogen from the DECLARED channels, before the side channels
    # join: an [M+Br2]- side channel opened on a nitrate run does not make it a
    # bromide reagent
    reagent_halogen = evidence.channel_halogen(adducts)
    adducts = adducts + [a for a in extra_channels if a not in adducts]
    # ... and so is the composite (even-shift) de-blend's switch: it is the
    # halide reagents' test, so an opted-in [M+Br2]- side channel on a nitrate
    # run must not turn it on (a halogen side channel on a halide run changes
    # nothing: the declared channels already carry the halogen)
    has_halogen_adduct = any(h in str(a) for a in analyte_adducts
                             for h in ("Br", "Cl", "I"))
    # rough mass offset from the sample's own matches -> seeds the pre-calibration
    # pass-0 gate (the pass-1 self-calibration refines it). Without it a large
    # systematic offset is invisible to pass 0.
    prior = io_mascope.estimate_offset(raw)
    cfg.prior_offset = prior if prior is not None else 0.0
    # the batch axis model's edge carry (a sub-ppm lock model; io_mascope.axis_edge_carry):
    # every calibrated centre at a line just outside the model's scope adds the model's
    # correction at the nearer end (None: nothing carried). Before the C42 / isotope-
    # response snapshot below, so a re-run keeps it.
    cfg.axis_edge_carry = io_mascope.axis_edge_carry(sample_id)
    if cfg.axis_edge_carry:
        _ec = cfg.axis_edge_carry
        log(f"[run] axis edge carry: a line outside the batch axis model's scope within "
            f"{_ec['reach_da']:g} Da of m/z {_ec['below']['mz']:.1f} / {_ec['above']['mz']:.1f} is "
            f"judged at the centre {_ec['below']['ppm']:+.2f} / {_ec['above']['ppm']:+.2f} ppm off "
            "(peaks are not moved)")
    log(f"[run] {len(led)} unique peaks; context={profile.label}; "
        f"polarity={polarity}; prior_offset={cfg.prior_offset:+.2f} ppm; "
        f"adducts={adducts}; mechanisms={sorted(mech_map)}"
        + (f"; label purity={purity:.3f}" if any("^" in str(a) for a in adducts) else ""))
    # What every candidate of this sample is scored at, resolved once and cached
    # for the passes. Logged because a run's assignments cannot be read without
    # it: the same envelope scores differently at 0.3 ppm and at 3.
    # a trend a previous run of this sample left (same process) is that run's;
    # this run fits its own (C42). A stand-in's inherited trend stays.
    io_mascope.reset_scoring_trend(sample_id)
    io_mascope.reset_iso_scoring(sample_id)
    # ... and so is a self-centre (measured below, before pass 0)
    io_mascope.reset_self_centre(sample_id)
    scoring = io_mascope.scoring_for_sample(client, sample_id, raw)
    scoring_snapshot = io_mascope.scoring_snapshot(client, sample_id, raw)
    log(f"[run] scoring {io_mascope.describe_scoring(scoring)}"
        f" ({scoring_snapshot['sigma_source']}, {scoring_snapshot['fitted_anchors']}"
        " anchors)")
    # C46: the tier pass keys its counting-detector floor on the class, and a
    # run whose peak table's signal-to-noise was replaced says so once
    cfg.instrument_type = scoring_snapshot.get("instrument_type")
    # the class-gated stages' instrument class: the batch's own when it handed one
    if cfg.instrument_class is None:
        cfg.instrument_class = instrument_class_of(cfg.instrument_type, width_model)
    # a TOF-class run's grid reaches the file-to-file scatter of its weak lines (PassConfig.tof_search_ppm) -- and,
    # with the batch's error model (PassConfig.tof_error), every reading its band can accept (tof_error.search_ppm);
    # the scorer then judges each matched line's mass at the model's sigma for that line (io_mascope.set_tof_error)
    _tsp = getattr(cfg, "tof_search_ppm", None)
    _tem = getattr(cfg, "tof_error", None) if cfg.instrument_class == "tof" else None
    io_mascope.set_tof_error(sample_id, _tem)
    # the predicted isotope lines one picked peak holds are scored as one line (PassConfig.iso_merge), at this run's
    # width model (else the scorer's conservative default); off, the record is cleared and every line matched alone
    iso_merge_rec = _iso_merge_record(cfg, width_model, log)
    io_mascope.set_iso_merge(sample_id, iso_merge_rec)
    # the two optional readings of an absent predicted line (PassConfig.iso_absence_pdet: Orbitrap-class runs;
    # PassConfig.iso_absence_reagent_line: TOF-class runs); off, or on another class, the records are cleared
    _iso_abs_a, _iso_abs_b, iso_abs_st_a, iso_abs_st_b = _iso_absence_records(cfg, width_model, log)
    io_mascope.set_iso_absence_pdet(sample_id, _iso_abs_a)
    io_mascope.set_iso_absence_reagent_line(sample_id, _iso_abs_b)
    # the lines the two readings touch are counted afresh for this run (read when the stats are written)
    io_mascope.reset_iso_absence_counts(sample_id)
    if _tem and _tsp is not None:
        _tsp = max(float(_tsp), float(tof_error.search_ppm(_tem)))
    if cfg.instrument_class == "tof" and _tsp is not None and cfg.search_ppm < _tsp:
        log(f"[run] TOF-class axis: grid tolerance {cfg.search_ppm:g} -> {_tsp:g} ppm (a weak line's centroid moves "
            f"from file to file)")
        cfg.search_ppm = float(_tsp)
    # the run's own context profile: a nitrate-reagent run on an Orbitrap-class
    # axis reads the carbon skeleton of organonitrates / nitroaromatics and the
    # C3-C4 small-acid band, a negative-mode TOF or unknown-class run the band
    # strict (C3-C4 CHO only; contexts.run_profile); every consumer below -- the
    # grid filter, residual, cleanup, the labelled rescue, degeneracy, the
    # plausibility demotes and the evidence level's space -- sees THIS profile
    profile = run_context_profile(
        profile, reagent_profile=reagent_profile, adducts=analyte_adducts,
        instrument_class=cfg.instrument_class, trace_sample=getattr(cfg, "trace_sample", False))
    if contexts.profile_flags(profile):
        log(f"[run] context {profile.label}: {', '.join(sorted(contexts.profile_flags(profile)))} on "
            f"({'nitrate reagent' if profile.nox_skeleton else 'negative mode'}, "
            f"{cfg.instrument_class or 'unknown'}-class axis)")
    if scoring_snapshot.get("snr_source") == io_mascope.SNR_SOURCE_POISSON:
        _edge = scoring_snapshot.get("snr_edge")
        log(f"[run] signal-to-noise: the peak table's column does not track height "
            f"(Spearman {scoring_snapshot.get('snr_spearman')} over {scoring_snapshot.get('snr_n')} peaks)"
            f" -- lines judged at the counting-statistics SNR h/sqrt(h + edge^2), edge "
            f"{_edge if _edge is None else round(float(_edge), 4)} cps")
    _floor = tiers.tof_assign_floor(cfg)
    if _floor is not None:
        log(f"[run] tier floor (TOF): an M0 under {_floor:.3g} cps "
            f"({tiers.TOF_ASSIGN_FLOOR_X_EDGE:g}x the "
            + ("batch's typical" if cfg.noise_edge_batch_cps is not None else "file's own")
            + " detection edge) is Candidate")

    # The Orbitrap same-spectrum side-lobe guard: weak list entries a few line
    # widths beside a >= 50x brighter line of THIS file, narrower than a line or at
    # the lobe's offset, are not lines of the profile -- marked 'artifact' and
    # locked before any pass can give them a formula (and before the C42 re-run
    # snapshot below, so a re-run keeps them). Off unless the class is Orbitrap.
    sidelobe = sidelobe_guard.flag_orbitrap_sidelobes(led, width_model, cfg, log=log)

    pre = isotopes.prescan(led)
    log(f"[run] prescan {pre.as_dict()}")

    # Label reagent-ion clusters BEFORE the passes so they are never assignment
    # candidates (e.g. [Br3]-, [Br+HBr]-, BrO- in a Br-CIMS sample; [urea_n+H]+
    # in a uronium sample). The key is read from the DECLARED channels, like the
    # reagent halogen and the composite switch: an opted-in [M+Br2]- / [M+Cl]- /
    # [M+I2]- side channel on a halogen-free reagent must not load that halide's
    # cluster library or make it the arbitration's reagent element.
    reagent = reagents.reagent_for_adducts(analyte_adducts)
    # The arbitration complexity prior is kept on a NEUTRAL halogen only -- a
    # molecular positive reagent (urea) puts no halogen in the neutral, so it has
    # no reagent_element (its [urea_n+H]+ clusters are still labelled via
    # `reagent`). This also keeps _prefer_adduct_reading / the di-bromide iso-pair
    # logic inert in positive mode.
    cfg.reagent_element = reagent if reagent in ("Br", "Cl", "I") else None
    # the run's own analyte channels (the TOF nitrate-cluster relabel reads them)
    cfg.run_adducts = tuple(analyte_adducts)
    if reagent:
        n_reag = reagents.label_reagents(led, reagent, ppm=12.0)
        log(f"[run] pre-labeled {n_reag} reagent-cluster peaks ({reagent})")

    # TARGETED (assignment/targeted.py): the search windows from the target spans and the run's own
    # channels (analyte + the side channels it opened + the reagent-cluster orders + the ion-only
    # channels), stamped as the `in_target` admission column BEFORE the mass-trend / isotope-response
    # snapshot below, so every re-run keeps it. Pass 1 ignores it (the calibration backbone).
    target_rec = None
    if target_windows is not None:
        _windows = targeted.search_windows(target_windows, adducts=adducts, reagent=reagent,
                                           ion_only=tuple(getattr(cfg, "ion_only_channels", None) or ()),
                                           series=targeted.series_units(profile),
                                           series_depth=(targeted.SERIES_DEPTH if targeted.SERIES_DEPTH is not None
                                                         else int(getattr(cfg, "series_max_iter", 0) or 0)))
        target_rec = targeted.stamp(led, _windows)
        target_rec["n_targets"] = int(len(targeted.target_spans(target_windows)))
        log(f"[run] targeted: {target_rec['n_targets']} target span(s) -> {target_rec['n_windows']} search "
            f"window(s) holding {target_rec['n_in_target']} of {target_rec['n_peaks']} peaks; pass 0 / pass 1 "
            "search the whole file, the later proposers the windows only")

    # C42: the pass-1 commits are scored against the sample's ONE constant offset;
    # if calibrate() then accepts a 1/mz mass trend (fitted on the pattern-only,
    # isotope-tested backbone), the file is re-run from pass 0 -- from the state
    # the stages started from -- with every candidate line judged against the
    # trend's centre at its own m/z, until the trend it is scored at and its own
    # calibration's agree (_trend_step; at most MAX_TREND_RERUNS re-runs). A
    # stand-in that inherited its sample's trend (a decoy arm) is scored at it
    # from the start and never re-runs; with score_at_trend off a run fits none.
    led0, cfg0 = led.copy(deep=True), copy.deepcopy(cfg)
    inherited = io_mascope.scoring_trend(sample_id) is not None
    local = io_mascope._local_scoring_enabled()
    reruns = 0
    # isotope-line scoring (iso_response.py): an Orbitrap-class file reads its lines by area from pass 0;
    # with "auto" the response fitted after calibrate re-runs the file once, from pass 0, against it. A
    # stand-in registered with a measured sample's snapshot (a decoy arm) is read as that sample was, from
    # the start (by height where the snapshot records no isotope-line scoring), and fits none.
    iso_measured, iso_note = None, None
    if io_mascope.iso_scoring_inherited(sample_id):
        inh = io_mascope.iso_scoring(sample_id) or {}
        iso_mode, iso_fit, iso_tried = "inherited", inh.get("resp"), True
        iso_area, iso_note = inh.get("col") == "area", "inherited with the stand-in's snapshot"
        log(f"[run] isotope lines read by {inh.get('col') or 'height'} "
            f"({'against the inherited response' if iso_fit else 'no response'}; inherited)")
    else:
        iso_mode = _iso_mode(cfg, raw, local)
        iso_fit, iso_tried, iso_area = None, iso_mode != "auto", iso_mode in ("auto", "area")
        iso_note = {"off": "off (not an Orbitrap-class local run with areas, or switched off)",
                    "area": "by area, no response (iso_response 'area')"}.get(iso_mode)
        # recorded either way, so a stand-in judged at this run's snapshot reads its lines as this run did
        io_mascope.set_iso_scoring(sample_id, col="area" if iso_area else "height")
        if iso_area:
            log(f"[run] isotope lines read by area ({'response fitted after calibrate' if iso_mode == 'auto' else 'no response'})")
    # The SELF-CENTRE (assignment/selfcentre.py): an Orbitrap-class file with no centre
    # of its own (no anchors, no batch axis correction: `assumed_zero`) measures it once,
    # here, on a backbone chosen without the mass term, and every pass from pass 0 on --
    # the isotope-response re-run included: the centre lives in the io registry, which
    # the re-run's restore of led / cfg does not touch -- judges its lines against it,
    # until a mass trend this run's calibration accepts (C42) takes over the centre.
    # Reads the ledger, changes nothing in it or the cfg.
    self_centre = None
    why_not = selfcentre.eligibility(scoring_snapshot, cfg, inherited=inherited, local=local)
    if why_not is None:
        self_centre = selfcentre.measure(client, sample_id, led, profile, pre, cfg, adducts, log=log)
        if self_centre["applied"]:
            io_mascope.set_self_centre(sample_id, self_centre)
            scoring = io_mascope.scoring_for_sample(client, sample_id, raw)
            scoring_snapshot = io_mascope.scoring_snapshot(client, sample_id, raw)
            log(f"[run] scoring {io_mascope.describe_scoring(scoring)} (self-centre)")
    elif scoring_snapshot.get("mu_source") == "assumed_zero":
        self_centre = {"applied": False, "why": why_not}
    while True:
        cfg.iso_response_fit, cfg.iso_area = iso_fit, iso_area
        # a TOF-class run's minor lines (tof_m1.py): read against the PRIOR M+1 model until the run fits its
        # own (the `tof_m1` stage); a re-run starts from the prior again. A stand-in reads them on the
        # measured sample's schedule: the prior until the stage, then the measured sample's model
        if cfg.instrument_class == "tof":
            if not io_mascope.iso_scoring_inherited(sample_id):
                io_mascope.set_tof_lines(sample_id, _tof_lines_record(cfg, None))
            else:
                _stand_in_tof_lines(sample_id, before_stage=True)
        # the exits of THIS pass through the stages (a re-run starts afresh):
        # what each gate stopped, stamped on the unexplained rows at the end
        blocked_rec = blocked.start()
        # the two commit-stage switches' counts (passes.core; nothing is counted with both off): a
        # re-run starts afresh, so the record is the final pass's
        passes.core.switch_counts_start(cfg)
        st = _RunState(
            client=client, sample_id=sample_id, led=led, profile=profile, pre=pre,
            cfg=cfg, adducts=adducts, reagent=reagent, has_halogen=has_halogen_adduct,
            do_pass2=do_pass2, do_pass3=do_pass3, do_pass4=do_pass4, do_pass5=do_pass5,
            do_pass_certified=do_pass_certified,
            reflists_active=reflists_active, ts_peaks=ts_peaks, reflists_acting=reflists_acting,
            label_isotope=label_isotope, label_max=label_max, log=log,
            checkpoint_dir=checkpoint_dir, reagent_n_relabel=reagent_n_relabel,
            corroborate=set(corroborate or ()), resolving_power=width_model,
            reagent_halogen=reagent_halogen,
            reagent_profile=(getattr(reagent_profile, "name", None) or reagent_profile
                             or _profile_name_for(analyte_adducts)),
            reflists_context=reflists_context, scoring=scoring_snapshot,
            keep_pool_inputs=bool(keep_pool_inputs))
        restart = False
        for stg in _STAGES:
            if not stg.when(st):
                continue
            res = _safe(st, stg.name, (lambda s=stg: s.fn(st))) if stg.safe else stg.fn(st)
            if stg.store:
                st.summaries[stg.name] = res
            if stg.name == "calibrate" and not inherited and cfg.score_at_trend:
                fitted = (masscal.MassTrend(cfg.cal_a, cfg.cal_b, cfg.cal_sigma_trend,
                                            cfg.cal_trend_n or 0, cfg.cal_mz_lo, cfg.cal_mz_hi)
                          if cfg.cal_b is not None else None)
                current = io_mascope.scoring_trend(sample_id)
                step = _trend_step(current, fitted, local=local, reruns=reruns)
                if step == "rerun":
                    io_mascope.set_scoring_trend(sample_id, fitted)
                    log(f"[run] scoring centre -> the mass trend ppm = {fitted.a:+.3f} "
                        f"{fitted.b:+.3f}*1000/mz (m/z {fitted.mz_lo:.0f}-{fitted.mz_hi:.0f}); "
                        f"re-running from pass 0 at the per-line centre (re-run {reruns + 1})")
                    reruns += 1
                    restart = True
                    break
                if step == "keep_gates":
                    cfg.cal_a, cfg.cal_b = current.a, current.b
                    cfg.cal_sigma_trend, cfg.cal_trend_n = current.sigma, current.n
                    cfg.cal_mz_lo, cfg.cal_mz_hi = current.mz_lo, current.mz_hi
                    log("[run] this pass's calibration rejects the mass trend the file is "
                        "scored at; the gates keep the scoring trend")
                elif step == "network":
                    log("[run] mass trend accepted, but the network scorer judges one "
                        "constant offset: scored at it, the trend gates only")
                elif current is not None and fitted is not None:
                    log(f"[run] scoring trend and calibration agree within "
                        f"{masscal.trend_shift(current, fitted):.3f} ppm"
                        + ("" if masscal.trend_shift(current, fitted) <= TREND_AGREE_PPM
                           else f" (re-run limit {MAX_TREND_RERUNS} reached)"))
            if stg.name == "calibrate" and not restart and not iso_tried:
                iso_tried = True
                resp = iso_response.fit(io_mascope.peaks_for_scoring(sample_id, raw),
                                        _committed_ions(st.led), col="area")
                iso_measured = resp
                if resp is None:
                    iso_note = (f"fewer than {iso_response.MIN_POINTS} committed CHO/CHON 13C lines: "
                                f"by area against the natural abundance")
                    log(f"[run] isotope-line response: {iso_note}")
                elif not iso_response.is_material(resp):
                    iso_note = (f"not material (lowest point {min(resp['y']):.2f} >= {iso_response.MATERIAL}): "
                                f"by area against the natural abundance")
                    log(f"[run] isotope-line response {min(resp['y']):.2f}-{max(resp['y']):.2f} "
                        f"(n={resp['n']}): not material, no re-run")
                else:
                    iso_note = "applied: the file re-ran from pass 0 against it"
                    iso_fit = resp
                    io_mascope.set_iso_scoring(sample_id, col="area", resp=resp)
                    log(f"[run] isotope-line response "
                        + ", ".join(f"{10 ** x:.0f}:{y:.2f}" for x, y in zip(resp['x'], resp['y']))
                        + f" (expected line S/N: observed/predicted, n={resp['n']}); "
                        f"re-running from pass 0 against it")
                    restart = True
                    break
        if not restart:
            break
        led, cfg = led0.copy(deep=True), copy.deepcopy(cfg0)
    # the FINAL pass's state: its degeneracy calibration is the one the stats persist
    run_state = st
    switch_counts = passes.core.switch_counts_stop()
    led, summaries, plaus_audit = st.led, st.summaries, st.plaus_audit
    # why each unexplained row is unexplained: the best reading a gate stopped on
    # it and the gate (blocked.py) -- two columns appended after every other one,
    # NA on every row that is not unexplained; nothing else is read or changed.
    # A diagnostic: a failure is logged, never the file's run lost
    try:
        blocked.stamp(led, blocked_rec, client=client, sample_id=sample_id, cfg=cfg, log=log)
    except Exception as e:  # noqa: BLE001
        log(f"[blocked] WARNING the unexplained rows were not stamped: {type(e).__name__}: {e}")
    finally:
        blocked.stop()
    if target_rec is not None:
        # the targeted ledger names only what the run searched (targeted.finalize): the rows outside
        # the windows (closed over row links) become 'unsearched' peaks with no reading
        target_rec.update(targeted.finalize(led, peak_cols=list(raw.columns), targets=target_windows))
        _p7 = summaries.get("pass_certified") or {}
        target_rec["certificates"] = _p7.get("targeted_certificates")
        log(f"[run] targeted: {target_rec['n_searched']} rows searched, {target_rec['n_unsearched']} unsearched")
    # the record of what the candidates were scored at, the trend included
    scoring_snapshot = io_mascope.scoring_snapshot(client, sample_id, raw)
    tc = led.loc[led["role"] == ledger.ROLE_M0, "tier"].value_counts().to_dict()
    log(f"[run] tiers {tc}")

    problems = ledger.validate(led)
    if problems:
        log(f"[run] LEDGER VALIDATION PROBLEMS: {problems}")
    st = ledger.stats(led)
    st["noise_edge_cps"] = cfg.noise_edge_cps
    # the isotope-line scoring the file was judged at (iso_response.py): mode and the fitted response
    # (`fit` the one applied; `measured` what the file's committed rows gave, material or not; `note` why)
    st["iso_response"] = {"mode": iso_mode, "area": iso_area, "fit": iso_fit, "measured": iso_measured,
                          "note": iso_note}
    # committed halogen-free readings the cleanup re-read on an unexplained 37Cl / 81Br twin
    st["halogen_twin_swaps"] = (summaries.get("cleanup") or {}).get("halogen_twin_swaps", 0)
    # C46: the footing of the tier pass's counting-detector floor, the class it
    # keyed on, the floor in force (None off a TOF) and what SNR the lines were judged at
    st["noise_edge_batch_cps"] = getattr(cfg, "noise_edge_batch_cps", None)
    st["instrument_type"] = getattr(cfg, "instrument_type", None)
    st["tof_assign_floor_cps"] = tiers.tof_assign_floor(cfg)
    # the TOF ion-M+2 test's counts (tiers.apply_tof_m2; `skipped` says why it did not run)
    st["tof_m2"] = summaries.get("tof_m2")
    # the isotope-contradiction guard's record (isoguard.guard_ledger; absent when the stage did not run)
    st["isotope_guard"] = summaries.get("isotope_guard")
    # the TOF M+1 model the 13C clamps, the sweeper and the scorer read (tof_m1.py; None off a TOF)
    st["tof_m1"] = getattr(cfg, "tof_m1_model", None)
    st["snr_source"] = scoring_snapshot.get("snr_source")
    # the centre the file's mass errors were judged at and where it came from
    # ("fitted" anchors, the batch's "axis", the file's own "self"-centre, a "trend",
    # "inherited", "assumed_zero"); `self_centre` the self-centre's measurement, or why
    # it was not measured, on a file with no other centre (None elsewhere)
    st["mu_source"] = scoring_snapshot.get("mu_source")
    st["mu_ppm"] = scoring_snapshot.get("mu_ppm")
    st["self_centre"] = self_centre
    # the batch axis model's edge carry (a sub-ppm model only; no key otherwise): its reach
    # and the committed M0 rows it judged at the carried centre
    if cfg.axis_edge_carry:
        _m0 = led[led["role"] == ledger.ROLE_M0]
        st["axis_edge_carry"] = {
            "reach_da": cfg.axis_edge_carry["reach_da"],
            "m0_carried": int((masscal.edge_carry_at(
                cfg.axis_edge_carry, pd.to_numeric(_m0["mz"], errors="coerce").to_numpy(dtype=float)) != 0).sum())}
    st["height_gate_cps"] = cfg.height_cutoff     # RESOLVED gate (the knob is cfg.height_cutoff_cps)
    # the multiple the gate was resolved FROM (profile-supplied or the package
    # default) -- the gate in cps alone cannot be read back without it.
    st["height_cutoff_x_edge"] = cfg.height_cutoff_x_edge_resolved
    # the width model the resolvability stage used (None = not stamped) and its class counts
    st["resolution"] = width_model.as_dict() if width_model is not None else None
    # the predicted-line merge the scorer read (None: off, every predicted line matched on its own)
    st["iso_merge"] = iso_merge_rec
    # the distinct lines each reading touched over the file's scorer calls (0 on a "not applied" run)
    _iso_n = io_mascope.iso_absence_counts_of(sample_id) if (iso_abs_st_a or iso_abs_st_b) else None
    if iso_abs_st_a is not None:      # the detection-weighted absent-line charge (recorded only when on)
        st["iso_absence_pdet"] = dict(iso_abs_st_a, n_applied=_iso_n["applied"], n_below_half=_iso_n["below_half"])
    if iso_abs_st_b is not None:      # the reagent halogen line left out under a taller neighbour (only when on)
        st["iso_absence_reagent_line"] = dict(iso_abs_st_b, n_examined=_iso_n["examined"],
                                              n_relieved=_iso_n["relieved"])
    st["resolvability"] = (summaries.get("resolvability") or {}).get("counts")
    # the pre-pass Orbitrap side-lobe guard: how many rows it marked, or why it skipped
    st["sidelobe_guard"] = sidelobe
    if getattr(cfg, "iso_child_owner", False):     # the isotope-child owner test (recorded only when on)
        st["iso_child_owner"] = True
        # the children it did not attach, by reason, summed over the file's commit_winners calls
        st["iso_child_owner_counts"] = switch_counts.get(
            "iso_child_owner_counts", dict.fromkeys(passes.core.ISO_CHILD_OWNER_KEYS, 0))
    if getattr(cfg, "stable_ties", False):         # the stable tie order (recorded only when on)
        st["stable_ties"] = True
        # the rows in an exact eff_score tie, per sort, summed over the file
        st["stable_ties_counts"] = switch_counts.get(
            "stable_ties_counts", dict.fromkeys(passes.core.STABLE_TIES_KEYS, 0))
    # the NOx-skeleton tier cap: the rows it made Candidate / noted, as the tier
    # stage left them (None when the run reads no skeletons, or never tiered)
    st["nox_skeleton_gate"] = summaries.get("nox_skeleton_gate")
    # the degeneracy stage's own calibration (mu, sigma) ppm -- the step-1 window
    # of the evidence level, per file and pooled; null = uncalibrated (no key
    # when the stage did not run)
    if run_state.degeneracy_cal != "absent":
        cal = run_state.degeneracy_cal
        st["degeneracy_cal"] = None if cal is None else {"mu": float(cal[0]), "sigma": float(cal[1])}
        # where the tier engine's calibration came from: the file's own core, or
        # none (a batch may then lend it the pooled one: calpool, 'pooled')
        st["tier_calibration"] = tiers.CAL_SOURCE_NONE if cal is None else tiers.CAL_SOURCE_PER_FILE
    # the reagent halogen of the declared channels (C43) this file's evidence
    # read: a batch's merge vote computes the file's class in the parent with it
    st["reagent_halogen"] = reagent_halogen
    # the side channels this file OPENED (asked for and resolved by the server;
    # [] = none): two runs of one sample that differ here differ for this reason
    # ... and an acid-cluster side channel (acid_clusters.py) where this file's
    # gate opened and acted on it (a TOF-class run); its full record -- open or
    # not, acted or not -- is `acid_clusters` (None: not requested)
    _ac = (run_state.acid_clusters or {}).get("record")
    st["side_channels"] = list(extra_channels) + ([_ac["channel"]] if _ac and _ac.get("acted") else [])
    st["acid_clusters"] = acid_clusters.public(_ac, led)
    st["carried_channels"] = list(carried_opened)
    # the profile-only channels (io_mascope.PROFILE_ONLY_ADDUCTS: [M]-.) this run
    # opened as its own analyte channels -- what `peaky publish` reads before it
    # resolves their mechanism (publish.profile_channels_of). No key on any other run.
    _pc = [a for a in analyte_adducts if a in io_mascope.PROFILE_ONLY_ADDUCTS]
    if _pc:
        st["profile_channels"] = _pc
    st["admitted"] = {"height": adm["height"], "brightness": adm["brightness"],
                      "occurrence": adm["occurrence"], "rejected": adm["rejected"]}
    st["admit_bright_sn"] = adm["bright_sn"]     # the brightness path's bar (None: off)
    # the run-level switches of the context profile this file was judged on
    # ({} = the named context as is): a batch checks its own record against them
    st["context_flags"] = contexts.profile_flags(profile)
    if target_rec is not None:
        # a targeted run's record (no key on a full run): its targets, windows, searched rows, the
        # pass-7 certificates it scored and its wall time
        st["targeted"] = dict(target_rec, wall_s=round(_time.time() - _t_run, 1))
    log(f"[run] stats {json.dumps(st)}")
    return {"ledger": led, "stats": st, "summaries": summaries,
            "prescan": pre.as_dict(), "problems": problems,
            "plausibility_audit": plaus_audit,
            "module_versions": module_versions(),
            "module_hashes": _module_hashes(), "context": profile.label,
            "context_flags": contexts.profile_flags(profile),
            "reflists_active": reflist_versions,     # [(id, data_version), ...]
            "list_roles": dict(list_roles.record(), acting=acting_rec),
            # the pinned record of each list (id, version, sha256, roles, pinned,
            # how activated): the single-sample manifest's `lists` block
            "lists": reflists.lists_record(reflists_active, reflists_context),
            # What this sample's candidates were scored at. A run's assignments
            # cannot be read without it: the same envelope scores differently at
            # 0.3 ppm and at 3, and a published run carries it into the store.
            "pattern_scoring": scoring_snapshot,
            "sample_id": sample_id,
            # a batch's per-file run (keep_pool_inputs) of an uncalibrated file:
            # what the steps a batch-pooled calibration re-applies read
            # (calpool.apply_pool); None on a calibrated one; no key otherwise
            **({"pool_inputs": _pool_inputs(run_state)} if keep_pool_inputs else {}),
            # a targeted run's search windows ([lo, hi] m/z, merged): what it searched, for the batch's
            # merge (a file is counted where it searched); no key on a full run
            **({"search_windows": _windows.tolist()} if target_rec is not None else {})}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mascope multi-pass peak assignment")
    ap.add_argument("--sample-id", required=True)
    ap.add_argument("--context", default="ambient-air")
    ap.add_argument("--ppm", type=float, default=1.0)
    ap.add_argument("--search-ppm", type=float, default=3.0)
    ap.add_argument("--height-cutoff", type=float, default=None,
                    help="absolute cps override; default = a multiple of the "
                         "sample's own noise edge")
    ap.add_argument("--height-cutoff-x-edge", type=float, default=None,
                    help="height gate as a multiple of the sample's own noise edge "
                         "(1.0 = keep every picked peak but the bottom 1%%); "
                         "default: the reagent profile's own multiple, else the "
                         "package default; ignored when --height-cutoff is given")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-pass2", action="store_true")
    ap.add_argument("--no-pass3", action="store_true")
    ap.add_argument("--output-dir", default=".")
    args = ap.parse_args(argv)

    # no --reagent here (this entry point takes a context, not a profile), so the
    # resolution is the flag if given, else the package default.
    from peaky.chem import profiles as PR

    cfg = passes.PassConfig(ppm=args.ppm, search_ppm=args.search_ppm,
                            height_cutoff_cps=args.height_cutoff)
    PR.apply_height_cutoff_x_edge(cfg, None, explicit=args.height_cutoff_x_edge,
                                  log=print)
    PR.apply_ion_only_channels(cfg, None)        # no profile here: the bucket stays off
    PR.apply_side_channels(cfg, None)            # ... and so does every side channel
    out = run(args.sample_id, args.context, cfg=cfg, use_cache=not args.no_cache,
              do_pass2=not args.no_pass2, do_pass3=not args.no_pass3)
    # report.py will own file outputs; for now write the ledger + manifest
    from pathlib import Path
    od = Path(args.output_dir)
    od.mkdir(parents=True, exist_ok=True)
    out["ledger"].to_csv(od / f"{args.sample_id}_ledger.csv", index=False)
    manifest = {k: v for k, v in out.items() if k != "ledger"}
    (od / f"{args.sample_id}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {args.sample_id}_ledger.csv + manifest")


if __name__ == "__main__":
    main()
